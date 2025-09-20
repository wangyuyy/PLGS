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

import torch
import math
import numpy as np
from typing import NamedTuple
from sklearn.decomposition import PCA
from utils.general_utils import PCA_cuda

class BasicPointCloud(NamedTuple):
    points : np.array
    colors : np.array
    normals : np.array

def geom_transform_points(points, transf_matrix):
    P, _ = points.shape
    ones = torch.ones(P, 1, dtype=points.dtype, device=points.device)
    points_hom = torch.cat([points, ones], dim=1)
    points_out = torch.matmul(points_hom, transf_matrix.unsqueeze(0))

    denom = points_out[..., 3:] + 0.0000001
    return (points_out[..., :3] / denom).squeeze(dim=0)

def getWorld2View(R, t):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return np.float32(Rt)

def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    C2W = np.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center
    Rt = np.linalg.inv(C2W)
    return np.float32(Rt)

def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))

def focal2fov(focal, pixels):
    return 2*math.atan(pixels/(2*focal))

def create_grid(height, width):
    xs = torch.linspace(0, width - 1, width)
    ys = torch.linspace(0, height - 1, height)
    i, j = torch.meshgrid(xs, ys, indexing='ij')
    return i.t(), j.t()

def unprojection(height, width, depth, intrinsic, extrinsic, mask=None):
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
    if mask is not None:
        directions = directions[mask]
        depth = depth[mask]
    camera_coords = (camera_center + directions * depth.unsqueeze(-1)).float()
    point_cloud = (torch.cat([camera_coords, torch.ones_like(camera_coords[..., :1], device=camera_coords.device)], dim=-1) @ extrinsic.t())[..., :3]
    
    return point_cloud

def filter_pts_by_percentage(points: torch.Tensor, percentage: int = 90):
    """Filter out noisy points by percentage with CUDA

    Args:
        points (torch.tensor): input points with shape (N, 3)
        percentage (int): main percentage of points to keep
    """
    # points = torch.from_numpy(points).float().to(device)
    center = points.mean(dim=0)
    centered_points = points - center
    distance = torch.norm(centered_points, dim=1)
    threshold = torch.quantile(distance, percentage * 0.01)
    filtered_points = points[distance < threshold]
    
    return filtered_points

def generate_obbox(points: torch.Tensor, 
                   max_points: int = 1_000_000, 
                   min_points: int = 100, 
                   obbox_type: str = "local",
                   filter_percent: int = 99):
    """generate oritented bounding box for points
    Assume the obbox is only rotated around z-axis
    The opperation is done on CPU, cause the used PCA method is not supported by CUDA

    Args:
        points (torch.tensor): shape (N, 3) with corresponding x, y, z
    Output:
        obbox: shape (N, 8, 3) with 8 points for each obbox
    """
    
    assert len(points.shape) == 2 and points.shape[-1] == 3
    
    # filter out noisy points
    if points.shape[0] < min_points and obbox_type == "local":
        return None, None
    if points.shape[0] > max_points and obbox_type == "global":
        index = torch.randint(0, points.shape[0], (max_points, ))
        points = points[index]
    filtered_points = filter_pts_by_percentage(points, filter_percent)
    
    center = torch.mean(filtered_points, dim=0)
    centered_points = filtered_points - center

    pca = PCA_cuda(n_components=1)  
    pca.fit(centered_points[:, :2])
    main_direction = pca.components[0]
    angle = torch.arctan2(main_direction[1], main_direction[0])
    R = torch.tensor([[torch.cos(angle), -torch.sin(angle)], [torch.sin(angle), torch.cos(angle)]]).to(points)

    rotated_points = centered_points.clone()
    rotated_points[:, :2] = centered_points[:, :2] @ R

    min_pt = torch.min(rotated_points, dim=0).values
    max_pt = torch.max(rotated_points, dim=0).values

    bbox_vertices = torch.tensor([
        [min_pt[0], min_pt[1], min_pt[2]],
        [max_pt[0], min_pt[1], min_pt[2]],
        [max_pt[0], max_pt[1], min_pt[2]],
        [min_pt[0], max_pt[1], min_pt[2]],
        [min_pt[0], min_pt[1], max_pt[2]],
        [max_pt[0], min_pt[1], max_pt[2]],
        [max_pt[0], max_pt[1], max_pt[2]],
        [min_pt[0], max_pt[1], max_pt[2]]
    ]).to(points)

    bbox_vertices[:, :2] = bbox_vertices[:, :2] @ R.T
    bbox_vertices += center
    
    return filtered_points, bbox_vertices

def helper_inside(cp1: torch.Tensor, cp2: torch.Tensor, p: torch.Tensor):
    ineq = (cp2[0] - cp1[0]) * (p[1] - cp1[1]) > (cp2[1] - cp1[1]) * (p[0] - cp1[0])
    return ineq.item()

def helper_computeIntersection(
    cp1: torch.Tensor, cp2: torch.Tensor, s: torch.Tensor, e: torch.Tensor
):
    dc = [cp1[0] - cp2[0], cp1[1] - cp2[1]]
    dp = [s[0] - e[0], s[1] - e[1]]
    n1 = cp1[0] * cp2[1] - cp1[1] * cp2[0]
    n2 = s[0] * e[1] - s[1] * e[0]
    n3 = 1.0 / (dc[0] * dp[1] - dc[1] * dp[0])
    # return [(n1*dp[0] - n2*dc[0]) * n3, (n1*dp[1] - n2*dc[1]) * n3]
    return torch.stack([(n1 * dp[0] - n2 * dc[0]) * n3, (n1 * dp[1] - n2 * dc[1]) * n3])

def polygon_clip_unnest(subjectPolygon: torch.Tensor, clipPolygon: torch.Tensor):
    """Clip a polygon with another polygon.

    Ref: https://rosettacode.org/wiki/Sutherland-Hodgman_polygon_clipping#Python

    Args:
      subjectPolygon: a list of (x,y) 2d points, any polygon.
      clipPolygon: a list of (x,y) 2d points, has to be *convex*
    Note:
      **points have to be counter-clockwise ordered**

    Return:
      a list of (x,y) vertex point for the intersection polygon.
    """
    outputList = [subjectPolygon[x] for x in range(subjectPolygon.shape[0])]
    cp1 = clipPolygon[-1]

    for clipVertex in clipPolygon:
        cp2 = clipVertex
        inputList = outputList.copy()
        outputList.clear()
        s = inputList[-1]

        for subjectVertex in inputList:
            e = subjectVertex
            if helper_inside(cp1, cp2, e):
                if not helper_inside(cp1, cp2, s):
                    outputList.append(helper_computeIntersection(cp1, cp2, s, e))
                outputList.append(e)
            elif helper_inside(cp1, cp2, s):
                outputList.append(helper_computeIntersection(cp1, cp2, s, e))
            s = e
        cp1 = cp2
        if len(outputList) == 0:
            # return None
            break
    return outputList

def get_3Dbox_volume(vertices):
    """Calculate volume of 3D boxes.

    Args:
        vertices (torch.Tensor): (N, 8, 3)

    Returns:
        volumes: (N, 1)
    """
    EPS = 1e-6
    assert len(vertices.shape) == 3 and vertices.shape[1] == 8 and vertices.shape[2] == 3
    a = torch.sqrt(
        (vertices[:, 0, :] - vertices[:, 1, :]).pow(2).sum(dim=1).clamp(min=EPS)
    )
    b = torch.sqrt(
        (vertices[:, 1, :] - vertices[:, 2, :]).pow(2).sum(dim=1).clamp(min=EPS)
    )
    c = torch.sqrt(
        (vertices[:, 0, :] - vertices[:, 4, :]).pow(2).sum(dim=1).clamp(min=EPS)
    )
    vols = a * b * c
    return vols

def get_intersect_volume(vertices1, vertices2):
    """Calculate the intersect volume between two oriented bounding boxes
       Only consider rotation around z-axis

    Args:
        vertices1 (torch.tensor): (8, 3)
        vertices2 (torch.tensor): (8, 3)
    """
    
    zmin_max1 = torch.Tensor([torch.min(vertices1[:, 2]), torch.max(vertices1[:, 2])])
    zmin_max2 = torch.Tensor([torch.min(vertices2[:, 2]), torch.max(vertices2[:, 2])])
    zmean = torch.tensor([zmin_max1.mean(), zmin_max2.mean()])
    if zmean[0] < zmean[1]:
        if zmin_max1[0] > zmin_max2[1]:
            return 0
        height = zmin_max2[1] - zmin_max1[0]
    if zmean[0] > zmean[1]:
        if zmin_max2[0] > zmin_max1[1]:
            return 0
        height = zmin_max1[1] - zmin_max2[0]
    
    inter_vertices = polygon_clip_unnest(vertices1[:4, :2], vertices2[:4, :2])
    if len(inter_vertices) == 0:
        return 0
    xs = torch.stack([x[0] for x in inter_vertices])
    ys = torch.stack([x[1] for x in inter_vertices])
    inter_area = 0.5 * torch.abs(
        torch.dot(xs, torch.roll(ys, 1)) - torch.dot(ys, torch.roll(xs, 1))
    )
    return inter_area * height

def get_obboxIoU_IoM(vertices1: torch.Tensor, vertices2: torch.Tensor):
    """Calculate 3D IoU between two oriented bounding boxes
       Only consider rotation around z-axis

    Args:
        vertices1 (torch.Tensor): shape (N1, 8, 3) with 8 vertices for each obbox
            idx: from min to max follow the order of xyz with counterclockwise direction
        vertices2 (torch.Tensor): shape (N2, 8, 3)
    
    Returns:
        iou (torch.Tensor): shape (N1, N2) with IoU between each pair of obboxes
    """
    assert len(vertices1.shape) == 3 and vertices1.shape[-1] == 3 and vertices1.shape[1] == 8
    assert len(vertices2.shape) == 3 and vertices2.shape[-1] == 3 and vertices2.shape[1] == 8
    N1 = vertices1.shape[0]
    N2 = vertices2.shape[0]
    
    volume1 = get_3Dbox_volume(vertices1)
    volume2 = get_3Dbox_volume(vertices2)
    
    obboxIoU = torch.zeros((N1, N2))
    obboxIoM = torch.zeros((N1, N2))    
    for i in range(N1):
        for j in range(N2):
            inter_volume = get_intersect_volume(vertices1[i], vertices2[j])
            obboxIoU[i, j] = inter_volume / (volume1[i] + volume2[j] - inter_volume)
            obboxIoM[i, j] = torch.max(torch.tensor([inter_volume / volume1[i], inter_volume / volume2[j]]))
    
    return obboxIoU.clamp(0, 1), obboxIoM.clamp(0, 1)

def save_bbox_to_obj(vertices, filename):
    """
    Save bounding box vertices to an OBJ file.
    Args:
    vertices (numpy.ndarray): An array of shape (8, 3) containing the vertices of the bounding box.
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