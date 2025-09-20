#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import random
import json
import torch
from PIL import Image
import numpy as np
from tqdm import tqdm
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks, storePly, fetchPly, getNeRFppNorm
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from scene.dataset import PanopticDataset
from scene.colmap_loader import read_points3D_binary, read_points3D_text
from skimage import measure

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0], ply_path=None):
        """
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        
        ### panoptic dataset ###
        self.train_panoptic_dataset = PanopticDataset(args, split="train")
        self.test_panoptic_dataset = PanopticDataset(args, split="test")
        
        self.gaussians.set_appearance(len(self.train_panoptic_dataset))
        
        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
                
            print("Loading trained model at iteration {}".format(self.loaded_iter))
        
        self.cameras_extent = getNeRFppNorm(self.train_panoptic_dataset.get_camera_centers)["radius"]

        if self.gaussians.load_semantic:
            semantic_pcd = torch.from_numpy(
                np.load(os.path.join(args.source_path, args.semantic_pcd_path, "semantic_pcd.npy"))
            )
            self.gaussians.create_from_semantic_pcd(semantic_pcd, self.cameras_extent)
        elif self.loaded_iter:
            self.gaussians.load_ply_sparse_gaussian(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
            self.gaussians.load_mlp_checkpoints(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter)))
        else:
            raise ValueError("No valid initialization method for the gaussian model")
        
    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
        self.gaussians.save_mlp_checkpoints(point_cloud_path)
    
    def generate_pseudo_labels(self, 
                               renderFunc,
                               prefilterFunc,
                               iteration,
                               pipeline_params,
                               background,
                               retain_grad,
                               segment_conf_threshold : float = 0.8,
                               warmup : bool = False,
                               tb_writer = None):
        num_train_views = len(self.train_panoptic_dataset)
        file_names = self.train_panoptic_dataset.index_list
        pseudo_output_path = os.path.join(self.model_path, f"pseudo_labels/iteration_{iteration}")
        os.makedirs(pseudo_output_path, exist_ok=True)
        
        # record accuracy
        accuracy_conf = 0.0
        select_rate = 0.0
        recall = 0.0
        gt_sem_num = 0
        for idx in tqdm(range(num_train_views), desc=f"generating pseudo labels at {iteration} iteration"):
            batch = self.train_panoptic_dataset[idx]
            viewpoint_cam = batch["viewpoint_camera"]
            m2f_semantic = batch["semantic"]
            gt_semantic = batch["rs_semantic"]
            warped_confidence_map = batch["warped_confidence_map"]
            
            visible_mask = prefilterFunc(viewpoint_cam, self.gaussians, pipeline_params, background)
            render_pkg = renderFunc(viewpoint_cam, self.gaussians, pipeline_params, background, 
                                    visible_mask=visible_mask, retain_grad=retain_grad, warmup=warmup)
            
            # get rendered semantic in shape (sem_labels, H, W), prob for warmup, logits if not warmup
            rendered_semantic = render_pkg["rendered_semantic"]
            probabilties = rendered_semantic if warmup else torch.nn.functional.softmax(rendered_semantic, dim=0)
            rendered_mask_w_conf = torch.argmax(probabilties, dim=0)
            
            # generate segments from m2f semantic map
            if warped_confidence_map is not None:
                m2f_semantic[~warped_confidence_map] = -1
                visible_labels = torch.unique(m2f_semantic)
                m2f_segments = []
                for label in visible_labels:
                    if label == -1:
                        continue
                    m2f_segments.append((m2f_semantic == label).to(rendered_semantic.device).bool())
            else:
                visible_labels = torch.unique(m2f_semantic)
                m2f_segments = []
                for label in visible_labels:
                    if label == 0:
                        continue
                    m2f_mask = (m2f_semantic == label).cpu().numpy().astype(np.uint8)
                    regions, num = measure.label(m2f_mask, connectivity=2, return_num=True)
                    for i in range(1, num+1):
                        if (regions == i).sum() > 100:
                            m2f_segments.append(torch.from_numpy(regions == i).to(rendered_mask_w_conf.device).bool())
            
            # generate pseudo labels via voting
            pseudo_label = torch.ones_like(rendered_mask_w_conf).to(rendered_semantic.device) * -1
            for segment in m2f_segments:
                rendered_segment = rendered_mask_w_conf[segment]
                if (rendered_segment != -1).any():
                    segment_label = torch.mode(rendered_segment[rendered_segment != -1])[0]
                    segment_conf = (rendered_segment == segment_label).sum() / (rendered_segment != -1).sum()
                    if segment_conf > segment_conf_threshold:
                        pseudo_label[segment] = segment_label
            
            pseudo_valid_mask = pseudo_label != -1
            
            img_H, img_W = pseudo_label.shape[:2]
            gt_semantic = gt_semantic.reshape(img_H, img_W).cuda()
            accuracy_conf += (pseudo_label[pseudo_valid_mask] == gt_semantic[pseudo_valid_mask]).float().mean() if pseudo_valid_mask.sum() > 0 else 0.0
            select_rate += pseudo_valid_mask.float().mean()
            for sem in range(self.gaussians.sem_labels):
                gt_mask = gt_semantic[pseudo_valid_mask] == sem
                if gt_mask.sum() > 0:
                    gt_sem_num += 1
                    pseudo_mask = pseudo_label[pseudo_valid_mask] == sem
                    recall += (pseudo_mask & gt_mask).float().sum() / gt_mask.float().sum()
            
            Image.fromarray(pseudo_label.cpu().numpy().astype(np.uint8)).save(os.path.join(pseudo_output_path, f"{file_names[idx]}.png"))
        
        accuracy_conf /= num_train_views
        select_rate /= num_train_views
        recall /= gt_sem_num
        tqdm.write(f"Accuracy for confident predictions: {accuracy_conf:.4f}, Recall: {recall:.4f}, Select rate: {select_rate:.4f}")
        if tb_writer:
            tb_writer.add_scalar("pseudo_label/accuracy_conf", accuracy_conf, iteration)
            tb_writer.add_scalar("pseudo_label/select_rate", select_rate, iteration)
            tb_writer.add_scalar("pseudo_label/recall", recall, iteration)
        
        # change the intput semantic path to pseudo labels
        self.train_panoptic_dataset.set_pseudo_path(pseudo_output_path)