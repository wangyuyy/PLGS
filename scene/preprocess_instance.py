import torch
import numpy as np
from PIL import Image
import os
import sys
from pathlib import Path
from sklearn.decomposition import PCA
from utils.graphics_utils import *
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
import faiss
from utils.semantic_utils import DistinctColors
from utils.loss_utils import ConfusionMatrix, panoptic_quality
from argparse import ArgumentParser
from utils.general_utils import Logger
import torchvision

def get_thing_semantics(sc_classes='reduced'):
    thing_semantics = [False]
    for cllist in [x.strip().split(',') for x in Path(f"resources/scannet_{sc_classes}_things.csv").read_text().strip().splitlines()]:
        thing_semantics.append(bool(int(cllist[1])))
    return thing_semantics

def save_visualized_pcd(pcd, insID, save_path):
    if pcd.shape[0] > 100_000:
        index = np.random.choice(pcd.shape[0], 100_000, replace=False)
        pcd = pcd[index]
        insID = insID[index]
    pcd_tensor = torch.from_numpy(pcd)
    insID_tensor = torch.from_numpy(insID).long()
    distinct_colors = DistinctColors()
    color_ins = distinct_colors.apply_colors_fast_torch(insID_tensor)
    color_pcd = torch.cat([pcd_tensor, color_ins], dim=-1)
    np.savetxt(save_path, color_pcd.numpy())
    
def save_bbox_to_obj(vertices, filename):
    """
    Save bounding box vertices to an OBJ file.
    Args:
    vertices (torch.tensor): An array of shape (8, 3) containing the vertices of the bounding box.
    filename (str): The name of the file to save the OBJ data.
    """
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom edges
        [4, 5], [5, 6], [6, 7], [7, 4],  # Top edges
        [0, 4], [1, 5], [2, 6], [3, 7]   # Side edges
    ]
    
    with open(filename, 'w') as f:
        for vertex in vertices:
            f.write(f"v {vertex[0]} {vertex[1]} {vertex[2]}\n")
        for edge in edges:
            f.write(f"l {edge[0] + 1} {edge[1] + 1}\n")
       
def generate_instance_pcd(
    img_H, img_W,
    file_names,
    m2f_sem_path,
    proj_sem_path,
    ins_path,
    depth_path,
    pose_path,
    save_path,
    intrinsic,
    matching_strategy = "binary_matching",
    local_bbox_filter_rate = 98,
    global_bbox_filter_rate = 98,
    valid_threshold = 0.1,
    cluster_rate = 0.001,
    cluster_pts_num = 50,
    max_cluster_num = 500_000
):
    depth_files = [f"{depth_path}/{file_name}.png" for file_name in file_names]
    m2f_sem_files = [f"{m2f_sem_path}/{file_name}.png" for file_name in file_names]
    proj_sem_files = [f"{proj_sem_path}/{file_name}.png" for file_name in file_names]
    instance_files = [f"{ins_path}/{file_name}.png" for file_name in file_names]
    
    orig_H, orig_W = torch.from_numpy(np.array(Image.open(depth_files[0])).astype(np.int32)).shape[:2]
    scale_x, scale_y = img_W / orig_W, img_H / orig_H
    
    intrinsic = intrinsic[:3, :3]
    intrinsic = torch.tensor([[intrinsic[0, 0] * scale_x, 0, img_W / 2], [0, intrinsic[1, 1] * scale_y, img_H / 2], [0, 0, 1]])
    
    file_list = list(range(len(file_names)))
    if 'scene0645_02' in depth_path:
        file_list = file_list[335:] + file_list[:335]
    
    global_pcd = []
    global_obbox = []
    global_insID = []
    
    for i in tqdm(file_list, desc="Matching instances"):
        depth = torch.from_numpy(np.array(Image.open(depth_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64) / 1000.0).cuda()
        pose = torch.from_numpy(
            np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(pose_path + f"/{file_names[i]}.txt").read_text().splitlines() if x != ''])).float().cuda()
        m2f_sem = torch.from_numpy(np.array(Image.open(m2f_sem_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int32)).long()
        proj_sem = torch.from_numpy(np.array(Image.open(proj_sem_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int32)).long()
        instances = torch.from_numpy(np.array(Image.open(instance_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int32)).long()
        
        valid_ins_mask = (m2f_sem == proj_sem) & (depth > 0).cpu()
        instances[~valid_ins_mask] = 0
        
        uni_ins = torch.unique(instances)
        local_obbox = []
        local_pcd = []
        for ins in uni_ins:
            if ins == 0:
                continue
            ins_mask = ins == instances
            pcd = unprojection(img_H, img_W, depth, intrinsic, pose, mask=ins_mask)
            if len(global_obbox) == 0:
                filtered_pcd, obbox = generate_obbox(pcd, obbox_type="local", filter_percent=98)
            else:
                filtered_pcd, obbox = generate_obbox(pcd, obbox_type="local", filter_percent=local_bbox_filter_rate)
            if obbox is None:
                continue
            
            local_pcd.append(filtered_pcd)
            local_obbox.append(obbox)
        
        if len(local_obbox) == 0:
            continue
        
        if len(global_obbox) == 0:
            global_obbox = local_obbox
            global_pcd = local_pcd
            for idx, pcd in enumerate(global_pcd):
                global_insID.append(torch.ones(pcd.shape[0]).to(pcd.device) * (idx+1))
        else:
            local_obbox_tensor = torch.stack(local_obbox)
            global_obbox_tensor = torch.stack(global_obbox)
            obboxIoU, obboxIoM = get_obboxIoU_IoM(global_obbox_tensor, local_obbox_tensor)
            valid_mask = (obboxIoU.max(dim=0).values + obboxIoM.max(dim=0).values) > valid_threshold
            new_indices = (~valid_mask).nonzero()
            
            # match the valid local obbox to the global obbox
            if matching_strategy == "binary_matching" or matching_strategy == "threshold_binary":
                cost_matrix = - obboxIoU[:, valid_mask] - obboxIoM[:, valid_mask]
                global_ind, local_ind = linear_sum_assignment(cost_matrix)
                cost_values = cost_matrix[global_ind, local_ind]
                if matching_strategy == "threshold_binary":
                    invalid_matching = (cost_values > - 0.8).cpu().numpy()
                    global_ind = global_ind[~invalid_matching]
                    local_ind = local_ind[~invalid_matching]
            elif matching_strategy == "direct_matching":
                cost_matrix = obboxIoU[:, valid_mask] + obboxIoM[:, valid_mask]
                global_ind = cost_matrix.argmax(dim=0).cpu()
                local_ind = torch.arange(cost_matrix.shape[1])
            
            # add local pcd into global pcd, and update global obbox and global instance ID
            if len(new_indices) > 0:
                local_list = list(range(len(local_pcd)))
                for new_idx in new_indices:
                    local_list.remove(new_idx)
            for row, col in zip(global_ind, local_ind):
                if len(new_indices) > 0:
                    col = local_list[col]
                global_pcd[row] = torch.cat([global_pcd[row], local_pcd[col]], dim=0)
                _, global_obbox[row] = generate_obbox(global_pcd[row], obbox_type="global", filter_percent=global_bbox_filter_rate)
                global_insID[row] = torch.ones(global_pcd[row].shape[0]).to(global_pcd[row].device) * (row+1)

            # add new instance into global pcd, global obbox and global instance ID
            # new_idx = (~valid_mask).nonzero()
            if len(new_indices) > 0:
                print(f"add new instance cluster: {len(new_indices)} instances in {file_names[i]}")
                temp_path = f"temp/scene005002/pcd"
                os.makedirs(temp_path, exist_ok=True)
                local_insID = [torch.ones(pcd.shape[0]).to(pcd.device) * (idx+1) for idx, pcd in enumerate(local_pcd)]
                save_visualized_pcd(torch.cat(global_pcd, dim=0).cpu().numpy(), torch.cat(global_insID, dim=0).cpu().numpy(), f"{temp_path}/global_pcd_{i}.txt")
                save_visualized_pcd(torch.cat(local_pcd, dim=0).cpu().numpy(), torch.cat(local_insID, dim=0).cpu().numpy(), f"{temp_path}/local_pcd_{i}.txt")
            for idx in new_indices:
                global_pcd.append(local_pcd[idx])
                global_obbox.append(local_obbox[idx])
                global_insID.append(torch.ones(local_pcd[idx].shape[0]).to(local_pcd[idx].device) * (len(global_pcd)))

    ### end of the matching process, start generating instance pcd ###
    
    #TODO: prevent the num of instance exceed the max_cluster_num
    global_pcd = torch.cat(global_pcd, dim=0)
    global_insID = torch.cat(global_insID, dim=0)
    if global_pcd.shape[0] > 1e8:
        print(f"--- too many instances, reduce the number of instances from {global_pcd.shape[0]} to {100 * max_cluster_num} ---")
        index = torch.randint(0, global_pcd.shape[0], (max_cluster_num * 100, ))
        global_pcd = global_pcd[index]
        global_insID = global_insID[index]
    print(f"--- end of matching process with total instances {len(torch.unique(global_insID))}, start generating instance pcd ---")
    
    torch.cuda.empty_cache()
    
    print("--- Start Kmeans clustering ---")
    clustered_num = min(int(cluster_rate * global_pcd.shape[0]), max_cluster_num)
    dimension = global_pcd.shape[1]
    num_iters = 20
    kmeans = faiss.Kmeans(dimension, clustered_num, niter=num_iters, verbose=True, gpu=True)
    kmeans.train(global_pcd.cpu().numpy().astype(np.float32))
    centroids = torch.from_numpy(kmeans.centroids).to(global_pcd.device).float()

    print("--- Start searching for nearest cluster ---")
    index_flat = faiss.IndexFlatL2(dimension)
    gpu_index_flat = faiss.index_cpu_to_all_gpus(index_flat)
    gpu_index_flat.add(global_pcd.cpu().numpy().astype(np.float32))
    _, indices = gpu_index_flat.search(centroids.cpu().numpy().astype(np.float32), cluster_pts_num)
    cluster_insID = torch.mode(global_insID[indices.reshape(-1)].reshape(clustered_num, -1), dim=-1).values
    instance_cluster_pcd = torch.cat([centroids, cluster_insID[:, None]], dim=-1)
    
    print("--- Save instance pcd and the visualization of the pcd ---")
    os.makedirs(save_path, exist_ok=True)
    np.save(os.path.join(save_path, "instance_pcd.npy"), instance_cluster_pcd.cpu().numpy())
    
    instance_labels = instance_cluster_pcd[:, -1].long()
    distinct_colors = DistinctColors()
    color_ins = distinct_colors.apply_colors_fast_torch(instance_labels)
    color_pcd = torch.cat([instance_cluster_pcd[:, :-1].cpu(), color_ins.cpu()], dim=-1)
    np.savetxt(os.path.join(save_path, "colored_instance_pcd.txt"), color_pcd.cpu().numpy())

def create_unproject_ins_masks(
    img_H, img_W,
    file_names,
    proj_sem_path,
    pose_path,
    depth_path,
    instance_pcd_path,
    unproject_instance_save_path,
    visual_proj_ins_save_path,
    intrinsic,
    things,
    num_cluster
):
    depth_files = [f"{depth_path}/{file_name}.png" for file_name in file_names]
    proj_sem_files = [f"{proj_sem_path}/{file_name}.png" for file_name in file_names]
    
    orig_H, orig_W = torch.from_numpy(np.array(Image.open(depth_files[0])).astype(np.int32)).shape[:2]
    scale_x, scale_y = img_W / orig_W, img_H / orig_H
    
    intrinsic = intrinsic[:3, :3]
    intrinsic = torch.tensor([[intrinsic[0, 0] * scale_x, 0, img_W / 2], [0, intrinsic[1, 1] * scale_y, img_H / 2], [0, 0, 1]]).float()
    
    num_files = len(file_names)
    
    instance_pcds = torch.from_numpy(np.load(f"{instance_pcd_path}/instance_pcd.npy"))
    
    print("--- Start creating unprojected instance masks ---")
    dimension = 3
    index_flat = faiss.IndexFlatL2(dimension)
    gpu_index_flat = faiss.index_cpu_to_all_gpus(index_flat)
    gpu_index_flat.add(instance_pcds[:, :3].cpu().numpy().astype(np.float32))
    instance_labels = instance_pcds[:, -1].long()
    distinct_colors = DistinctColors()
    os.makedirs(f"{unproject_instance_save_path}", exist_ok=True)
    os.makedirs(f"{visual_proj_ins_save_path}", exist_ok=True)
    for i in tqdm(range(num_files), desc="Creating unprojected instance masks"):
        depth = torch.from_numpy(np.array(Image.open(depth_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64) / 1000.0).cuda()
        c2w = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(pose_path + f"/{file_names[i]}.txt").read_text().splitlines() if x != ''])).float().cuda()
        proj_sem = torch.from_numpy(np.array(Image.open(proj_sem_files[i]).resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).long().cuda().reshape(-1)
        things_mask = torch.zeros_like(proj_sem)
        unproject_instance_mask = torch.zeros_like(proj_sem)
        for thing in things:
            things_mask[proj_sem == thing] = 1
        things_mask = things_mask.bool()
        
        things_pcd = unprojection(img_H, img_W, depth, intrinsic, c2w, mask=things_mask.reshape(img_H, img_W).bool())
        if things_pcd.shape[0] == 0:
            Image.fromarray(unproject_instance_mask.reshape(img_H, img_W).cpu().numpy().astype(np.uint8)).save(f"{unproject_instance_save_path}/{file_names[i]}.png")
            continue
        num_points = things_pcd.shape[0]
        
        _, indices = gpu_index_flat.search(things_pcd.cpu().numpy().astype(np.float32), num_cluster)
        unproject_instance_label = torch.mode(instance_labels[indices.reshape(-1)].reshape(num_points, -1), dim=-1).values
        unproject_instance_mask[things_mask] = unproject_instance_label.cuda()
        unproject_instance_mask = unproject_instance_mask.reshape(img_H, img_W)
        Image.fromarray(unproject_instance_mask.cpu().numpy().astype(np.uint8)).save(f"{unproject_instance_save_path}/{file_names[i]}.png")
        
        color_instance = distinct_colors.apply_colors_fast_torch(unproject_instance_mask)
        torchvision.utils.save_image(color_instance.permute(2, 0, 1), f"{visual_proj_ins_save_path}/{file_names[i]}_color.png")
   
def evaluate_unproject_mask(
    img_H, img_W,
    file_names,
    gt_semantic_path,
    gt_instance_path,
    unproject_semantic_path,
    unproject_instance_path,
    is_thing,
    num_sem = 25,
):
    things = set([i for i in range(len(is_thing)) if is_thing[i]])
    stuff = set([i for i in range(len(is_thing)) if not is_thing[i]])
    iou_cm = ConfusionMatrix(num_classes=num_sem, ignore_class=[])
    pred = []
    target = []
    
    file_names = file_names[::4]
    for file_name in file_names:
        gt_semantic = torch.from_numpy(np.array(Image.open(f"{gt_semantic_path}/{file_name}.png").resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).long().reshape(-1)
        gt_instance = torch.from_numpy(np.array(Image.open(f"{gt_instance_path}/{file_name}.png").resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).long().reshape(-1)
        unproject_semantic = torch.from_numpy(np.array(Image.open(f"{unproject_semantic_path}/{file_name}.png").resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).long().reshape(-1)
        unproject_instance = torch.from_numpy(np.array(Image.open(f"{unproject_instance_path}/{file_name}.png").resize((img_W, img_H), Image.NEAREST)).astype(np.int64)).long().reshape(-1)
        
        valid_mask = gt_semantic != 0
        iou_cm.add_batch(unproject_semantic[valid_mask].numpy(), gt_semantic[valid_mask].numpy(), return_miou=False)
        pred_ = torch.cat([unproject_semantic[valid_mask].unsqueeze(-1), unproject_instance[valid_mask].unsqueeze(-1)], dim=-1).cuda()
        target_ = torch.cat([gt_semantic[valid_mask].unsqueeze(-1), gt_instance[valid_mask].unsqueeze(-1)], dim=-1).cuda()
        pred.append(pred_)
        target.append(target_)
        
    iou = iou_cm.get_miou()
    pq, sq, rq = panoptic_quality(torch.cat(pred, dim=0), torch.cat(target, dim=0), things, stuff, allow_unknown_preds_category=True)
    
    print("evaluation results:")
    print(f"mIoU: {iou}")
    print(f"PQ: {pq}, SQ: {sq}, RQ: {rq}")
    
    
def main():
    parser = ArgumentParser(description="Preprocess Data Parameters")
    parser.add_argument("--dataset", type=str, help="Name of dataset", default="replica", required=False)
    parser.add_argument("--img_H", type=int, help="Height of the image", default=480, required=False)
    parser.add_argument("--img_W", type=int, help="Width of the image", default=640, required=False)
    parser.add_argument("--max_cluster_num", type=int, help="Maximum number of clusters", default=500_000, required=False)
    parser.add_argument("--cluster_pts_num", type=int, help="Number of points in each cluster", default=50, required=False)
    parser.add_argument("--cluster_rate", type=float, help="Rate of clusters", default=0.001, required=False)
    parser.add_argument("--valid_threshold", type=float, help="Threshold for valid matching", default=0.1, required=False)
    parser.add_argument("--match_strategy", type=str, help="Strategy for matching instances", default="threshold_binary", required=False)
    parser.add_argument("--testing", action="store_true", help="Whether to test the code", required=False)
    parser.add_argument("--num_ins", type=int, help="Number of semantics", default=25, required=False)
    args = parser.parse_args()
    
    sys.stdout = Logger(os.path.join("logs", f"preprocess_data_{args.dataset}.log"))
    
    if args.dataset == "replica":
        # dataset_list = ["replica/office_0", "replica/office_2", "replica/office_3", "replica/office_4", "replica/room_0", "replica/room_1", "replica/room_2"]
        # local_rate = [99, 99, 87, 99, 99, 94, 99] 
        # local_rate = [99, 99, 94, 99, 99, 99, 87]
        # global_rate = [99.5, 99.5, 88, 99.5, 99.5, 96, 99.5]
        # global_rate = [99.5, 99.5, 96, 99.5, 99.5, 99.5, 88]
        dataset_list = ["replica/office_3", "replica/room_1", "replica/room_2"]
        local_rate = [94, 99, 87]
        global_rate = [96, 99.5, 88]
    elif args.dataset == "hypersim":
        dataset_list = ["hypersim/ai_001_003", "hypersim/ai_001_008", "hypersim/ai_001_010", "hypersim/ai_008_004", "hypersim/ai_010_005", "hypersim/ai_035_001"]
        local_rate = [95, 95, 95, 95, 95, 95]
        global_rate = [99, 99, 99, 99, 99, 99]
    elif args.dataset == "scannet":
        dataset_list = ["scannet/scene0050_02", "scannet/scene0144_01", "scannet/scene0221_01", "scannet/scene0300_01", "scannet/scene0354_00", "scannet/scene0389_00", \
                        "scannet/scene0423_02", "scannet/scene0427_00", "scannet/scene0494_00", "scannet/scene0616_00", "scannet/scene0645_02", "scannet/scene0693_00"]
        local_rate = [95, 95, 95, 95, 95, 95, 98, 95, 95, 95, 95, 95]
        global_rate = [98, 98, 98, 98, 98, 98, 100, 98, 98, 98, 98, 98]
        
    for idx, dataset in enumerate(dataset_list):
        print(f"Processing {dataset}")
        
        data_path = f"data/{dataset}"
        file_names = sorted([file_name.split('.')[0] for file_name in os.listdir(f"{data_path}/color")], key=lambda x: int(x))
        m2f_semantic_path = f"data/{dataset}/m2f_semantics"
        m2f_instance_path = f"data/{dataset}/m2f_instance"
        depth_path = f"data/{dataset}/depth"
        pose_path = f"data/{dataset}/pose"
        intrinsic_path = f"data/{dataset}/intrinsic"
        proj_sem_path = f"data/{dataset}/unproject_semantic"
        instance_pcd_save_path = f"data/{dataset}/instance_pcd/threshold_binary"
        proj_ins_save_path = f"data/{dataset}/unproject_instance/threshold_binary"
        visual_proj_ins_save_path = f"data/{dataset}/visual_unproject_instance/threshold_binary"
        
        if "scannet" in dataset:
            intrinsic = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(intrinsic_path + "/intrinsic_depth.txt").read_text().splitlines() if x != '']))
        else:
            intrinsic = torch.from_numpy(np.array([[float(y.strip()) for y in x.strip().split()] for x in Path(intrinsic_path + "/intrinsic_color.txt").read_text().splitlines() if x != '']))
   
        generate_instance_pcd(
            img_H=args.img_H, img_W=args.img_W,
            file_names=file_names,
            m2f_sem_path=m2f_semantic_path,
            proj_sem_path=proj_sem_path,
            ins_path=m2f_instance_path,
            depth_path=depth_path,
            pose_path=pose_path,
            save_path=instance_pcd_save_path,
            intrinsic=intrinsic,
            matching_strategy=args.match_strategy,
            valid_threshold=args.valid_threshold,
            local_bbox_filter_rate=local_rate[idx],
            global_bbox_filter_rate=global_rate[idx],
            max_cluster_num=args.max_cluster_num,
        )
        
        is_thing = get_thing_semantics()
        things = [i for i, thing in enumerate(is_thing) if thing]
        create_unproject_ins_masks(
            img_H=args.img_H, img_W=args.img_W,
            file_names=file_names,
            proj_sem_path=proj_sem_path,
            pose_path=pose_path,
            depth_path=depth_path,
            instance_pcd_path=instance_pcd_save_path,
            unproject_instance_save_path=proj_ins_save_path,
            visual_proj_ins_save_path=visual_proj_ins_save_path,
            intrinsic=intrinsic,
            things=things,
            num_cluster=20
        )
        
        evaluate_unproject_mask(
            img_H=args.img_H, img_W=args.img_W,
            file_names=file_names,
            gt_semantic_path=f"data/{dataset}/rs_semantics",
            gt_instance_path=f"data/{dataset}/rs_instance",
            unproject_semantic_path=proj_sem_path,
            unproject_instance_path=proj_ins_save_path,
            is_thing=is_thing,
        )
        
if __name__ == "__main__":
    main()