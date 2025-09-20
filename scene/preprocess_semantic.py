import numpy as np
from PIL import Image
import torch
import os
import math
from pathlib import Path
import torch.nn.functional as F
import torchvision
from tqdm import tqdm
from sklearn.cluster import KMeans
import faiss
from utils.semantic_utils import DistinctColors
from utils.general_utils import Logger
from utils.graphics_utils import getProjectionMatrix, focal2fov
from argparse import ArgumentParser
import sys
import json

def set_random_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    
def create_grid(height, width):
    xs = torch.linspace(0, width - 1, width)
    ys = torch.linspace(0, height - 1, height)
    i, j = torch.meshgrid(xs, ys, indexing='ij')
    return i.t(), j.t()

def ndc2Pix(v, S):
    return ((v + 1.0) * S - 1.0) / 2.0

def unprojection(height, width, depth, intrinsic, extrinsic):
    """ Unproject depth image to 3D point cloud.
    Args:
        depth: depth image, [H, W]
        intrinsic: camera intrinsic matrix, [3, 3]
        extrinsic: camera extrinsic matrix, [4, 4]
    Returns:
        point_cloud: point cloud, [H, W, 3]
    """
    i, j = create_grid(height, width)
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    camera_center = torch.zeros(3).to(depth.device)
    directions = torch.stack([
        (i - width / 2) / fx, (j - height / 2) / fy, torch.ones_like(i)
    ], -1).to(depth.device)
    camera_coords = camera_center + directions * depth.unsqueeze(-1)
    point_cloud = (torch.cat([camera_coords, torch.ones_like(camera_coords[..., :1], device=camera_coords.device)], dim=-1) @ extrinsic.t())[..., :3]
    
    return point_cloud

def generate_wapred_confidence_map(
    img_H, img_W,
    file_names,
    m2f_semantic_path,
    rs_semantic_path,
    pose_path,
    depth_path,
    save_path,
    intrinsic,
    project_invalid,
    window_size=9
):
    assert window_size % 2 == 1, "batch size should be odd number"
    
    os.makedirs(save_path, exist_ok=True)
    
    depth_files = [os.path.join(depth_path, f"{file}.png") for file in file_names]
    m2f_semantic_files = [os.path.join(m2f_semantic_path, f"{file}.png") for file in file_names]
    rs_semantic_files = [os.path.join(rs_semantic_path, f"{file}.png") for file in file_names]
    
    # basic information
    intrinsic = intrinsic[:3, :3]
    orig_H, orig_W = torch.from_numpy(np.array(Image.open(depth_files[0])).astype(np.int32)).shape[:2]
    scale_x = img_W / orig_W
    scale_y = img_H / orig_H
    intrinsic = torch.tensor([[intrinsic[0, 0] * scale_x, 0, img_W / 2], [0, intrinsic[1, 1] * scale_y, img_H / 2], [0, 0, 1]])
    num_files = len(file_names)
    
    # calculate point cloud and neighbor index of each view in world coordinate
    point_clouds = []
    neighbors = []
    print("preprocess point cloud and neighbor index")
    for i in range(num_files):
        # calculate point cloud
        depth = torch.from_numpy(np.array(Image.open(depth_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64) / 1000.0).cuda()
        c2w = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(pose_path + f"/{file_names[i]}.txt").read_text().splitlines() if x != '']) ).cuda()
        point_cloud = unprojection(img_H, img_W, depth, intrinsic, c2w)
        point_clouds.append(point_cloud)
        
        # calculate neighbor index
        if i < int(window_size / 2):
            infered_neighbors = list(range(window_size))
        elif i >= num_files - int(window_size / 2):
            infered_neighbors = list(range(num_files-window_size, num_files))
        else:
            infered_neighbors = list(range(i-int(window_size/2), i+int(window_size/2)+1))
        infered_neighbors.remove(i)
        neighbors.append(infered_neighbors)
    point_clouds = torch.stack(point_clouds, dim=0)
    
    selected_rate = torch.zeros(num_files)
    accuracy_rate = torch.zeros(num_files)
    for infer_idx in tqdm(range(num_files), desc="Generating warped confidence map"):
        
        infer_m2f_semantic = torch.from_numpy(np.array(Image.open(m2f_semantic_files[infer_idx]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).cuda()
        infer_rs_semantic = torch.from_numpy(np.array(Image.open(rs_semantic_files[infer_idx]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).cuda()
        infer_c2w = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(pose_path + f"/{file_names[infer_idx]}.txt").read_text().splitlines() if x != '']) ).cuda()
        infer_w2c = torch.inverse(infer_c2w)
        
        neighbor_list = neighbors[infer_idx]
        warped_mask_list = []
        for neighbor in neighbor_list:
            # read neighbor informations
            neighbor_m2f_semantic = torch.from_numpy(np.array(Image.open(m2f_semantic_files[neighbor]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).long().cuda()

            neighbor_m2f_semantic = neighbor_m2f_semantic.reshape(-1)
            
            pts_world = point_clouds[neighbor, ...].reshape(-1, 3)
            pts_camera = (torch.cat([pts_world, torch.ones_like(pts_world[..., :1], device=pts_world.device)], dim=-1) @ infer_w2c.t())[..., :3]
            pts_zval = pts_camera[:, -1]
            sorted_idx = torch.argsort(pts_zval)
            pts_camera = pts_camera[sorted_idx]
            neighbor_m2f_semantic = neighbor_m2f_semantic[sorted_idx]
            
            warped_mask = torch.ones(img_H, img_W, dtype=torch.long, device=pts_camera.device) * -1
            
            pts_img = pts_camera @ intrinsic.t().cuda()
            pts_img = (pts_img[:, :2] / pts_img[:, 2].unsqueeze(-1)).long()
            unique_pts_img, unique_inverse_indices = torch.unique(pts_img, dim=0, return_inverse=True)
            unique_indices = torch.scatter_reduce(
                torch.full(size=[unique_pts_img.size(0)], fill_value=unique_inverse_indices.size(0), dtype=torch.int64),
                index=unique_inverse_indices.cpu(),
                src=torch.arange(unique_inverse_indices.size(0), dtype=torch.int64),
                dim=0,
                reduce="amin",
            ).to(unique_pts_img.device)
            unique_semantic = neighbor_m2f_semantic[unique_indices]
            
            valid_mask = (unique_pts_img[:, 0] >= 0) & (unique_pts_img[:, 0] < img_W) & (unique_pts_img[:, 1] >= 0) & (unique_pts_img[:, 1] < img_H)
            warped_mask[unique_pts_img[valid_mask][:, 1], unique_pts_img[valid_mask][:, 0]] = unique_semantic[valid_mask]
            
            warped_mask_list.append(warped_mask)
        
        confidence_map = torch.zeros(img_H, img_W, device=pts_camera.device)
        for idx in range(len(neighbor_list)):
            confidence_map += (warped_mask_list[idx] == infer_m2f_semantic).float()
        
        confidence_map = (confidence_map == (window_size - 1)).bool()
        if not project_invalid:
            sem_valid_mask = (infer_m2f_semantic != 0)
            confidence_map = confidence_map & sem_valid_mask
        
        selected_rate[infer_idx] = torch.sum(confidence_map) / confidence_map.numel()
        if confidence_map.any():
            accuracy_rate[infer_idx] = torch.sum(confidence_map & (infer_rs_semantic == infer_m2f_semantic)) / torch.sum(confidence_map)
        else:
            accuracy_rate[infer_idx] = 0
        selected_rate[selected_rate.isnan()] = 0
        accuracy_rate[accuracy_rate.isnan()] = 0
        
        os.makedirs(save_path, exist_ok=True)
        torchvision.utils.save_image(confidence_map.float().unsqueeze(0), os.path.join(save_path, f"{file_names[infer_idx]}.png"))
          
    average_selected_rate = torch.sum(selected_rate) / num_files
    average_accuracy_rate = torch.sum(accuracy_rate) / num_files
    print(f"Average info: selected rate {average_selected_rate:.02f}, accuracy rate {average_accuracy_rate:.02f}")
    print(f"Min info: selected rate {torch.min(selected_rate).item():.02f}, accuracy rate {torch.min(accuracy_rate).item():.02f}")
    print(f"Max info: selected rate {torch.max(selected_rate).item():.02f}, accuracy rate {torch.max(accuracy_rate).item():.02f}")

def create_semantic_pcd(
    img_H, img_W,
    file_names,
    semantic_path,
    rs_semantic_path,
    pose_path,
    depth_path,
    semantic_pcd_save_path,
    intrinsic,
    project_invalid,
    warped_confidence_path=None,
    cluster_rate=0.01,
    cluster_pts_num=50,
    max_cluster_num=1_000_000,
    view_select_rate=0.8,
    pixel_select_rate=0.1
):  
    depth_files = [f"{depth_path}/{file_name}.png" for file_name in file_names]
    semantic_files = [f"{semantic_path}/{file_name}.png" for file_name in file_names]
    rs_semantic_files = [f"{rs_semantic_path}/{file_name}.png" for file_name in file_names]
    if warped_confidence_path is not None:
        warped_confidence_files = [f"{warped_confidence_path}/{file_name}.png" for file_name in file_names]
    else:
        warped_confidence_files = None  
    orig_H, orig_W = torch.from_numpy(np.array(Image.open(depth_files[0])).astype(np.int32)).shape[:2]
    scale_x, scale_y = img_W / orig_W, img_H / orig_H
    
    intrinsic = intrinsic[:3, :3]
    intrinsic = torch.tensor([[intrinsic[0, 0] * scale_x, 0, img_W / 2], [0, intrinsic[1, 1] * scale_y, img_H / 2], [0, 0, 1]])
    num_files = len(file_names)
    
    semantic_pcds = []
    original_pcds = []
    
    print(f"--- Start creating semantic point cloud ---")
    select_view_list = np.random.choice(num_files, int(num_files * view_select_rate), replace=False)
    
    # select_view_list = list(range(num_files)) 
    for i in tqdm(select_view_list, desc="Creating semantic point cloud"):
        ### read files ###
        depth = torch.from_numpy(np.array(Image.open(depth_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64) / 1000.0).cuda()
        c2w = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(pose_path + f"/{file_names[i]}.txt").read_text().splitlines() if x != ''])).cuda()
        semantics = torch.from_numpy(np.array(Image.open(semantic_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).reshape(-1).cuda()
        valid_mask = (depth != 0).reshape(-1).bool()
        if not project_invalid:
            valid_mask &= (semantics != 0).bool()
        if warped_confidence_files is not None:
            warped_confidence = torch.from_numpy(np.array(Image.open(warped_confidence_files[i]).convert('L').resize((img_W, img_H), Image.NEAREST)).astype(np.int32) / 255).bool().reshape(-1).cuda()
            valid_mask &= warped_confidence
            
        point_cloud = unprojection(img_H, img_W, depth, intrinsic, c2w).reshape(-1, 3)
        original_pcds.append(point_cloud)
        semantic_pcd = torch.cat([point_cloud, semantics.unsqueeze(-1).float()], dim=-1)[valid_mask]
        selected_pts_idx = torch.randperm(semantic_pcd.size(0))[:int(semantic_pcd.size(0) * pixel_select_rate)]
        semantic_pcd = semantic_pcd[selected_pts_idx]
        
        semantic_pcds.append(semantic_pcd)
        
    semantic_pcds = torch.cat(semantic_pcds, dim=0)
    cluster_num = min(int(semantic_pcds.size(0) * cluster_rate), max_cluster_num)
    
    ### start kmeans clustering ###
    print("--- Start kmeans clustering ---")
    pts = semantic_pcds[..., :3].cpu()
    semantic_labels = semantic_pcds[..., -1].cpu()
    del semantic_pcds
    torch.cuda.empty_cache()
    num_iters = 20
    dimension = pts.size(1)
    kmeans = faiss.Kmeans(dimension, cluster_num, niter=num_iters, verbose=True, gpu=True)
    kmeans.train(pts.numpy().astype(np.float32))
    centroids = kmeans.centroids
    
    ### start searching for nearest cluster ###
    print("--- Start searching for nearest cluster ---")
    index_flat = faiss.IndexFlatL2(dimension)
    gpu_index_flat = faiss.index_cpu_to_all_gpus(index_flat)
    gpu_index_flat.add(pts.numpy().astype(np.float32))
    
    _, indices = gpu_index_flat.search(centroids.astype(np.float32), cluster_pts_num)
    cluster_labels = torch.mode(semantic_labels[indices.reshape(-1)].reshape(cluster_num, -1), dim=-1).values
    semantic_cluster_pcds = torch.cat([torch.from_numpy(centroids), cluster_labels.unsqueeze(-1).float()], dim=-1)
    
    os.makedirs(f"{semantic_pcd_save_path}", exist_ok=True)
    np.save(f"{semantic_pcd_save_path}/semantic_pcd.npy", semantic_cluster_pcds.cpu().numpy())
    distinct_colors = DistinctColors()
    semantic_labels = semantic_cluster_pcds[:, -1].long()
    img_semantic = distinct_colors.apply_colors_fast_torch(semantic_labels.reshape(-1))
    colored_semantic_pcd = torch.cat([semantic_cluster_pcds[:, :3], img_semantic], dim=-1)
    np.savetxt(f"{semantic_pcd_save_path}/colored_semantic_pcd.txt", colored_semantic_pcd.cpu().numpy())
    print("--- Finish creating semantic point cloud ---")
    
def create_unproject_sem_masks(
    img_H, img_W,
    file_names,
    semantic_path,
    rs_semantic_path,
    pose_path,
    depth_path,
    semantic_pcd_save_path,
    unproject_semantic_save_path,
    intrinsic,
    num_sem,
    num_cluster=10,
    lambda_cluster=0.1
):  
    depth_files = [f"{depth_path}/{file_name}.png" for file_name in file_names]
    semantic_files = [f"{semantic_path}/{file_name}.png" for file_name in file_names]
    rs_semantic_files = [f"{rs_semantic_path}/{file_name}.png" for file_name in file_names]

    orig_H, orig_W = torch.from_numpy(np.array(Image.open(depth_files[0])).astype(np.int32)).shape[:2]
    scale_x, scale_y = img_W / orig_W, img_H / orig_H
    
    intrinsic = intrinsic[:3, :3]
    intrinsic = torch.tensor([[intrinsic[0, 0] * scale_x, 0, img_W / 2], [0, intrinsic[1, 1] * scale_y, img_H / 2], [0, 0, 1]])
    num_files = len(file_names)
    
    semantic_pcds = torch.from_numpy(np.load(f"{semantic_pcd_save_path}/semantic_pcd.npy"))
    
    print("--- Start creating unproject semantic masks ---")
    dimension = 3
    index_flat = faiss.IndexFlatL2(dimension)
    gpu_index_flat = faiss.index_cpu_to_all_gpus(index_flat)
    gpu_index_flat.add(semantic_pcds[:, :3].cpu().numpy().astype(np.float32))
    accuracy_rate = torch.zeros(num_files)
    os.makedirs(f"{unproject_semantic_save_path}", exist_ok=True)
    for i in tqdm(range(num_files), desc="Creating confidence map"):
        ### read files ###
        depth = torch.from_numpy(np.array(Image.open(depth_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64) / 1000.0).cuda()
        m2f_semantic = torch.from_numpy(np.array(Image.open(semantic_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).cuda().reshape(-1)
        c2w = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(pose_path + f"/{file_names[i]}.txt").read_text().splitlines() if x != ''])).cuda()
            
        point_cloud = unprojection(img_H, img_W, depth, intrinsic, c2w).reshape(-1, 3)
        
        _, indices = gpu_index_flat.search(point_cloud.cpu().numpy().astype(np.float32), num_cluster)  # [N, num_cluster]
        cluster_sem = semantic_pcds[indices.reshape(-1), -1].reshape(-1, num_cluster)
        cluster_sem = torch.mode(cluster_sem, dim=-1).values
        unproject_semantic_mask = cluster_sem.long().cuda()
        
        depth = depth.reshape(-1)
        if (depth == 0).any():
            unproject_semantic_mask[depth==0] = m2f_semantic[depth==0]
        
        Image.fromarray(unproject_semantic_mask.reshape(img_H, img_W).cpu().numpy().astype(np.uint8)).save(os.path.join(unproject_semantic_save_path, f"{file_names[i]}.png"))

def main():
    parser = ArgumentParser(description="Preprocess Data Parameters")
    parser.add_argument("--dataset", type=str, help="Name of dataset", default="replica", required=False)
    parser.add_argument("--img_H", type=int, help="Height of the image", default=480, required=False)
    parser.add_argument("--img_W", type=int, help="Width of the image", default=640, required=False)
    parser.add_argument("--max_cluster_num", type=int, help="Maximum number of clusters", default=500_000, required=False)
    # introduce random selection for robustness and compute efficiency
    parser.add_argument("--view_select_rate", type=float, help="Rate of selected views", default=0.8, required=False)
    parser.add_argument("--pixel_select_rate", type=float, help="Rate of selected pixels", default=0.8, required=False)
    parser.add_argument("--cluster_pts_num", type=int, help="Number of points in each cluster", default=50, required=False)
    parser.add_argument("--cluster_rate", type=float, help="Rate of clusters", default=0.01, required=False)
    parser.add_argument("--window_size", type=list, nargs="+", help="Size of the window", default=[7], required=False)
    parser.add_argument("--num_sem", type=int, help="Number of semantics", default=22, required=False)
    parser.add_argument("--project_invalid", type=bool, help="whether to unproject invalid labels", default=False, required=False)
    args = parser.parse_args()
    
    sys.stdout = Logger(os.path.join("logs", f"preprocess_data_{args.dataset}.log"))
    
    if args.dataset == "replica":
        # dataset_list = ["replica/office_0", "replica/office_2", "replica/office_3", "replica/office_4", "replica/room_0", "replica/room_1", "replica/room_2"]
        # dataset_list = ["replica/office_2", "replica/office_3"]
        dataset_list = ["replica/office_3"]
        args.window_size = [9]
        args.view_select_rate = 0.72
        args.pixel_select_rate = 0.7
    elif args.dataset == "hypersim":
        dataset_list = ["hypersim/ai_001_003", "hypersim/ai_001_008", "hypersim/ai_001_010", "hypersim/ai_008_004", "hypersim/ai_010_005", "hypersim/ai_035_001"]
        args.view_select_rate = 1
        args.pixel_select_rate = 1
    elif args.dataset == "scannet":
        dataset_list = ["scannet/scene0050_02", "scannet/scene0144_01", "scannet/scene0221_01", "scannet/scene0300_01", "scannet/scene0354_00", "scannet/scene0389_00", \
                        "scannet/scene0423_02", "scannet/scene0427_00", "scannet/scene0494_00", "scannet/scene0616_00", "scannet/scene0645_02", "scannet/scene0693_00"]
        args.window_size = [9]
        args.view_select_rate = 0.8
        args.pixel_select_rate = 0.7
    
    for idx, dataset in enumerate(dataset_list):
        
        data_path = f"data/{dataset}"
        file_names = sorted([file_name.split('.')[0] for file_name in os.listdir(f"{data_path}/color")], key=lambda x: int(x))
        m2f_semantic_path = f"data/{dataset}/m2f_semantics"
        rs_semantic_path = f"data/{dataset}/rs_semantics"
        depth_path = f"data/{dataset}/depth"
        pose_path = f"data/{dataset}/pose"
        save_path = f"data/{dataset}"
        semantic_pcd_save_path = f"data/{dataset}/semantic_pcd"
        unproject_semantic_save_path = f"data/{dataset}/unproject_semantic"
        intrinsic_path = f"data/{dataset}/intrinsic"
        warped_confidence_save_path = None
        
        if "scannet" in dataset:
            intrinsic = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(intrinsic_path + "/intrinsic_depth.txt").read_text().splitlines() if x != '']))
        else:
            intrinsic = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(intrinsic_path + "/intrinsic_color.txt").read_text().splitlines() if x != '']))   
        
        # if "scannet" in dataset or "replica" in dataset:
        #     print(f"Generating warped confidence map for {dataset}")
        #     for window_size in args.window_size:
        #         warped_confidence_save_path = f"{save_path}/warped_confidence_map/windowsize_{window_size}"
        #         generate_wapred_confidence_map(
        #             args.img_H, args.img_W,
        #             file_names,
        #             m2f_semantic_path,
        #             rs_semantic_path,
        #             pose_path,
        #             depth_path,
        #             warped_confidence_save_path,
        #             intrinsic,
        #             project_invalid=args.project_invalid,
        #             window_size=window_size
        #         )
        #     print(f"Warped confidence map for {dataset} has been generated")
        
        # print(f"Creating Semantic Point Cloud for {dataset}")
        
        # create_semantic_pcd(
        #     args.img_H, args.img_W,
        #     file_names,
        #     m2f_semantic_path,
        #     rs_semantic_path,
        #     pose_path,
        #     depth_path,
        #     semantic_pcd_save_path,
        #     intrinsic,
        #     project_invalid=args.project_invalid,
        #     warped_confidence_path=warped_confidence_save_path,
        #     cluster_rate=args.cluster_rate,
        #     cluster_pts_num=args.cluster_pts_num,
        #     max_cluster_num=args.max_cluster_num,
        #     view_select_rate=args.view_select_rate,
        #     pixel_select_rate=args.pixel_select_rate
        # )
            
            
        create_unproject_sem_masks(
            args.img_H, args.img_W,
            file_names,
            m2f_semantic_path,
            rs_semantic_path,
            pose_path,
            depth_path,
            semantic_pcd_save_path,
            unproject_semantic_save_path,
            intrinsic,
            args.num_sem
        )
            
            
    
if __name__ == "__main__":
    main()