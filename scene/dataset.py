import torch
import os
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import random
import pickle
import json
from pathlib import Path
from typing import NamedTuple
from utils.general_utils import create_segmentation_data_panopli
from utils.graphics_utils import getProjectionMatrix, focal2fov

class Camera(NamedTuple):
    uid: int
    image_name: str
    
    FoVx: float
    FoVy: float
    
    image_width: int
    image_height: int
    
    world_view_transform: torch.Tensor
    full_proj_transform: torch.Tensor
    camera_center: torch.Tensor

class PanopticDataset(Dataset):
    def __init__(self, args, split="train") -> None:
        super().__init__()
        self.split = split
        self.data_path = args.source_path
        self.image_path = os.path.join(self.data_path, args.image_path)
        self.semantic_path = os.path.join(self.data_path, args.semantic_path)
        self.instance_path = os.path.join(self.data_path, args.instance_path)
        self.warped_confidence_path = os.path.join(self.data_path, args.warped_confidence_path) if args.warped_confidence_path is not None else None
        self.unproject_semantic_path = os.path.join(self.data_path, args.unproject_semantic_path)
        self.unproject_instance_path = os.path.join(self.data_path, args.unproject_instance_path)
        self.depth_path = os.path.join(self.data_path, args.depth_path)
        self.segment_path = os.path.join(self.data_path, args.segment_path)
        self.intrinsic_path = os.path.join(self.data_path, args.intrinsic_path)
        self.pose_path = os.path.join(self.data_path, args.pose_path)
        self.rs_semantic_path = os.path.join(self.data_path, args.rs_semantic_path)
        self.rs_instance_path = os.path.join(self.data_path, args.rs_instance_path)
        self.faulty_classes = [0]
        self.is_thing = get_thing_semantics()
        self.prob_path = os.path.join(self.data_path, args.prob_path)
        self.resolution_scale = args.resolution if args.resolution > 0 else 1
        self.instance_to_semantic_key = args.instance_to_semantic_key
        self.max_instances = args.max_instances
        self.total_classes = 0
        
        self.img_H = args.img_H
        self.img_W = args.img_W
        
        self.load_pseudo = False
        self.index_list = []
        
        # file names without suffix
        self.file_names = [name.split('.')[0] for name in sorted(os.listdir(self.image_path), key=lambda x: int(x.split('.')[0]))]
        self.setup_data()
        
        # camera info loading
        if "scannet" in self.data_path:
            intrinsic = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(f"{self.data_path}/intrinsic/intrinsic_depth.txt").read_text().splitlines() if x != '']))
        else:
            intrinsic = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(f"{self.data_path}/intrinsic/intrinsic_color.txt").read_text().splitlines() if x != '']))
        self.focal_x = intrinsic[0, 0]
        self.focal_y = intrinsic[1, 1]
        self.znear = 0.01
        self.zfar = 100.0
        
        self.is_training = True if self.split == "train" else False
        self.pseudo_path = self.semantic_path
        
    def setup_data(self):
        pkl_segmentation_data = pickle.load(open(os.path.join(self.data_path, 'segmentation_data.pkl'), 'rb'))
        self.segmentation_data = create_segmentation_data_panopli(self.instance_to_semantic_key, pkl_segmentation_data)
        self.total_classes = len(self.segmentation_data.fg_classes) + len(self.segmentation_data.bg_classes)

        split_json = os.path.join(self.data_path, 'splits.json')
        assert os.path.exists(split_json) == True, "Please provide a splits.json file in the dataset folder."
        with open(os.path.join(self.data_path, 'splits.json')) as f:
            splits_dict = json.load(f)
            self.index_list = splits_dict['train'] if self.split == 'train' else splits_dict['test']
    
    def __len__(self):
        return len(self.index_list)
    
    @property
    def things_filtered(self):
        return set([i for i in range(len(self.is_thing)) if self.is_thing[i]]) - set(self.faulty_classes)

    @property
    def stuff_filtered(self):
        return set([i for i in range(len(self.is_thing)) if not self.is_thing[i]]) - set(self.faulty_classes)
    
    @property
    def get_camera_centers(self):
        camera_center_list = []
        for index in self.index_list:
            c2w = torch.from_numpy(
                np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(self.pose_path + f"/{index}.txt").read_text().splitlines() if x != ''])).float()
            camera_center_list.append(c2w[:3, -1:])
        return camera_center_list
    
    def set_pseudo_path(self, pseudo_path):
        self.is_training = True
        self.load_pseudo = True
        self.pseudo_path = pseudo_path
    
    def __getitem__(self, index):
        file_name = self.index_list[index]
        
        image = Image.open(os.path.join(self.image_path, file_name + ".jpg"))
        depth = Image.open(os.path.join(self.depth_path, file_name + ".png"))
        if self.is_training and self.load_pseudo:
            semantic = Image.open(os.path.join(self.pseudo_path, file_name + ".png"))
        else:
            semantic = Image.open(os.path.join(self.semantic_path, file_name + ".png"))
        instance = Image.open(os.path.join(self.instance_path, file_name + ".png"))
        m2f_semantic = Image.open(os.path.join(self.semantic_path, file_name + ".png"))
        
        orig_W, orig_H = depth.size
        
        # if not self.load_pseudo:
        #     unproject_semantic = Image.open(os.path.join(self.unproject_semantic_path, file_name + ".png"))
        # else:
        #     unproject_semantic = None
            
        unproject_semantic = Image.open(os.path.join(self.unproject_semantic_path, file_name + ".png"))
        
        unproject_instance = Image.open(os.path.join(self.unproject_instance_path, file_name + ".png"))
        
        if self.warped_confidence_path is not None:
            warped_confidence_map = Image.open(os.path.join(self.warped_confidence_path, file_name + ".png")).convert('L')
        
        # scale image
        resolution = (round(self.img_W / self.resolution_scale), round(self.img_H / self.resolution_scale))
        
        resized_image_rgb = torch.from_numpy(np.array(image.resize(resolution, Image.BILINEAR)) / 255.0).clamp(0.0, 1.0)
        
        resized_image_semantics = torch.from_numpy(np.array(semantic.resize(resolution, Image.NEAREST)).astype(np.int64)).long()
        
        resized_image_instances = torch.from_numpy(np.array(instance.resize(resolution, Image.NEAREST)).astype(np.int64)).long()
        
        resized_warped_confidence = torch.from_numpy(np.array(warped_confidence_map.resize(resolution, Image.NEAREST)) / 255.0).bool() if self.warped_confidence_path is not None else None
        
        resized_unproject_semantics = torch.from_numpy(np.array(unproject_semantic.resize(resolution, Image.NEAREST)).astype(np.int64)).long()
        
        resized_m2f_semantics = torch.from_numpy(np.array(m2f_semantic.resize(resolution, Image.NEAREST)).astype(np.int64)).long()
        semantic_valid_mask = (resized_m2f_semantics == resized_unproject_semantics).bool()
        
        resized_unproject_instances = torch.from_numpy(np.array(unproject_instance.resize(resolution, Image.NEAREST)).astype(np.int64)).long()
        
        rs_semantics = torch.from_numpy(np.array(Image.open(os.path.join(self.rs_semantic_path, file_name + ".png")).resize(resolution, Image.NEAREST)).astype(np.int64)).long().reshape(-1)
        rs_instances = torch.from_numpy(np.array(Image.open(os.path.join(self.rs_instance_path, file_name + ".png")).resize(resolution, Image.NEAREST)).astype(np.int64)).long().reshape(-1)
        
        c2w = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(self.pose_path + f"/{file_name}.txt").read_text().splitlines() if x != ''])).float()
        c2w = c2w.cuda()
        w2c = torch.inverse(c2w).float().t()
        
        scale_x = self.img_W / orig_W
        scale_y = self.img_H / orig_H
        FovX = focal2fov(self.focal_x * scale_x, self.img_W)
        FovY = focal2fov(self.focal_y * scale_y, self.img_H)
        projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=FovX, fovY=FovY).transpose(0, 1).float().cuda()
        full_proj_transform = w2c @ projection_matrix
        camera_center = c2w[:3, 3]
        viewpoint_camera = Camera(
            uid=index+1,
            image_name=file_name,
            FoVx=FovX,
            FoVy=FovY,
            image_width=self.img_W,
            image_height=self.img_H,
            world_view_transform=w2c,
            full_proj_transform=full_proj_transform,
            camera_center=camera_center
        )
        
        # output shape: [H, W, C] or [H, W], only segment in shape [N]
        sample = {
                "image": resized_image_rgb,
                "semantic": resized_image_semantics,
                "instance": resized_image_instances,
                "rs_semantic": rs_semantics,
                "rs_instance": rs_instances,
                "unproject_semantic": resized_unproject_semantics,
                "semantic_valid_mask": semantic_valid_mask,
                "unproject_instance": resized_unproject_instances,
                "warped_confidence_map": resized_warped_confidence,
                "viewpoint_camera": viewpoint_camera
            }

        return sample
        
def get_thing_semantics(sc_classes='reduced'):
    thing_semantics = [False]
    for cllist in [x.strip().split(',') for x in Path(f"resources/scannet_{sc_classes}_things.csv").read_text().strip().splitlines()]:
        thing_semantics.append(bool(int(cllist[1])))
    return thing_semantics
