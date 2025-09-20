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
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
import numpy as np
import scipy
from typing import Any, Dict, List, Set, Tuple

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)
    
### IoU and Panoptic Quality metrics

def get_non_robust_classes_for_image(pred_sem, target_sem, robustness_thres=0.005):
    pred_unique, pred_counts = pred_sem.unique(return_counts=True)
    target_unique, target_counts = target_sem.unique(return_counts=True)
    pred_perc = pred_counts / pred_counts.sum()
    target_perc = target_counts / target_counts.sum()
    return set(pred_unique[pred_perc < robustness_thres].tolist() + target_unique[target_perc < robustness_thres].tolist())      
  
def get_non_robust_classes(confusion_matrix, robustness_thres):
    axis_0 = np.sum(confusion_matrix, axis=0)
    axis_1 = np.sum(confusion_matrix, axis=1)
    total_labels = axis_0.sum()
    non_robust_0 = axis_0 / total_labels < robustness_thres
    non_robust_1 = axis_1 / total_labels < robustness_thres
    return np.where(np.logical_and(non_robust_0, non_robust_1))[0].tolist()

def calculate_miou(confusion_matrix, ignore_class=None, robust=0.005):
    MIoU = np.divide(np.diag(confusion_matrix), (np.sum(confusion_matrix, axis=1) + np.sum(confusion_matrix, axis=0) - np.diag(confusion_matrix)))
    if ignore_class is not None:
        ignore_class += get_non_robust_classes(confusion_matrix, robust)
        for i in ignore_class:
            MIoU[i] = float('nan')
    MIoU = np.nanmean(MIoU)
    return MIoU
  

def _validate_categories(things: Set[int], stuff: Set[int]) -> None:
    """Validate metric arguments `things` and `stuff`."""
    if not _is_set_int(things):
        raise ValueError("Expected argument `things` to be of type `Set[int]`")
    if not _is_set_int(stuff):
        raise ValueError("Expected argument `stuff` to be of type `Set[int]`")
    if stuff & things:
        raise ValueError("Expected arguments `things` and `stuffs` to have distinct keys.")

def _is_set_int(value: Any) -> bool:
    """Check wheter value is a `Set[int]`"""
    return isinstance(value, Set) and set(map(type, value)).issubset({int})

def _validate_inputs(preds: torch.Tensor, target: torch.Tensor) -> None:
    """Validate predictions and target have the correct shape."""
    if not isinstance(preds, torch.Tensor):
        raise ValueError("Expected argument `preds` to be of type `torch.Tensor`")
    if not isinstance(target, torch.Tensor):
        raise ValueError("Expected argument `target` to be of type `torch.Tensor`")
    if preds.shape != target.shape:
        raise ValueError("Expected argument `preds` and `target` to have the same shape")


def _get_void_color(things: Set[int], stuff: Set[int]) -> Tuple[int, int]:
    unused_category_id = 1 + max([0] + list(things) + list(stuff))
    return unused_category_id, 0

def _get_category_id_to_continous_id(things: Set[int], stuff: Set[int]) -> Dict[int, int]:
    # things metrics are stored with a continous id in [0, len(things)[,
    thing_id_to_continuous_id = {thing_id: idx for idx, thing_id in enumerate(things)}
    # stuff metrics are stored with a continous id in [len(things), len(things) + len(stuffs)[
    stuff_id_to_continuous_id = {stuff_id: idx + len(things) for idx, stuff_id in enumerate(stuff)}
    cat_id_to_continuous_id = {}
    cat_id_to_continuous_id.update(thing_id_to_continuous_id)
    cat_id_to_continuous_id.update(stuff_id_to_continuous_id)
    return cat_id_to_continuous_id

def _isin(arr: torch.tensor, values: List) -> torch.Tensor:
    """basic implementation of torch.isin to support pre 0.10 version."""
    return (arr[..., None] == arr.new(values)).any(-1)

def _prepocess_image(
    things: Set[int],
    stuff: Set[int],
    img: torch.Tensor,
    void_color: Tuple[int, int],
    allow_unknown_category: bool,
) -> torch.Tensor:  # flatten the height*width dimensions
    img = torch.flatten(img, 0, -2)
    stuff_pixels = _isin(img[:, 0], list(stuff))
    things_pixels = _isin(img[:, 0], list(things))
    # reset instance ids of stuffs
    img[stuff_pixels, 1] = 0
    if not allow_unknown_category and not torch.all(things_pixels | stuff_pixels):
        raise ValueError("Unknown categories found in preds")
    # set unknown categories to void color
    img[~(things_pixels | stuff_pixels)] = img.new(void_color)
    return img

def _nested_tuple(nested_list: List) -> Tuple:
    """Construct a nested tuple from a nested list."""
    return tuple(map(_nested_tuple, nested_list)) if isinstance(nested_list, list) else nested_list

def _totuple(t: torch.Tensor) -> Tuple:
    """Convert a tensor into a nested tuple."""
    return _nested_tuple(t.tolist())

def _get_color_areas(img: torch.Tensor) -> Dict[Tuple, torch.Tensor]:
    """Calculate a dictionary {pixel_color: area}."""
    unique_keys, unique_keys_area = torch.unique(img, dim=0, return_counts=True)
    # dictionary indexed by color tuples
    return dict(zip(_totuple(unique_keys), unique_keys_area))

def _panoptic_quality_update(
    flatten_preds: torch.Tensor,
    flatten_target: torch.Tensor,
    cat_id_to_continuous_id: Dict[int, int],
    void_color: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    Returns stat scores (iou sum, true positives, false positives, false negatives) required
    to compute accuracy.
    """
    device = flatten_preds.device
    n_categories = len(cat_id_to_continuous_id)
    iou_sum = torch.zeros(n_categories, dtype=torch.double, device=device)
    true_positives = torch.zeros(n_categories, dtype=torch.int, device=device)
    false_positives = torch.zeros(n_categories, dtype=torch.int, device=device)
    false_negatives = torch.zeros(n_categories, dtype=torch.int, device=device)

    # calculate the area of each prediction, ground truth and pairwise intersection
    pred_areas = _get_color_areas(flatten_preds)
    target_areas = _get_color_areas(flatten_target)
    # intersection matrix of shape [height, width, 2, 2]
    intersection_matrix = torch.transpose(torch.stack((flatten_preds, flatten_target), -1), -1, -2)
    intersection_areas = _get_color_areas(intersection_matrix)

    # select intersection of things of same category with iou > 0.5
    pred_segment_matched = set()
    target_segment_matched = set()
    for (pred_color, target_color), intersection in intersection_areas.items():
        # test only non void, matching category
        if target_color == void_color:
            continue
        if pred_color[0] != target_color[0]:
            continue
        continuous_id = cat_id_to_continuous_id[pred_color[0]]
        pred_area = pred_areas[pred_color]
        target_area = target_areas[target_color]
        pred_void_area = intersection_areas.get((pred_color, void_color), 0)
        void_target_area = intersection_areas.get((void_color, target_color), 0)
        union = pred_area - pred_void_area + target_area - void_target_area - intersection
        iou = intersection / union

        if iou > 0.5:
            pred_segment_matched.add(pred_color)
            target_segment_matched.add(target_color)
            iou_sum[continuous_id] += iou
            true_positives[continuous_id] += 1

    # count false negative: ground truth but not matched
    # areas that are mostly void in the prediction are ignored
    false_negative_colors = set(target_areas.keys()).difference(target_segment_matched)
    false_negative_colors.discard(void_color)
    for target_color in false_negative_colors:
        void_target_area = intersection_areas.get((void_color, target_color), 0)
        if void_target_area / target_areas[target_color] > 0.5:
            continue
        continuous_id = cat_id_to_continuous_id[target_color[0]]
        false_negatives[continuous_id] += 1

    # count false positive: predicted but not matched
    # areas that are mostly void in the target are ignored
    false_positive_colors = set(pred_areas.keys()).difference(pred_segment_matched)
    false_positive_colors.discard(void_color)
    for pred_color in false_positive_colors:
        pred_void_area = intersection_areas.get((pred_color, void_color), 0)
        if pred_void_area / pred_areas[pred_color] > 0.5:
            continue
        continuous_id = cat_id_to_continuous_id[pred_color[0]]
        false_positives[continuous_id] += 1

    return iou_sum, true_positives, false_positives, false_negatives

def _panoptic_quality_compute(
    things: Set[int],
    stuff: Set[int],
    iou_sum: torch.Tensor,
    true_positives: torch.Tensor,
    false_positives: torch.Tensor,
    false_negatives: torch.Tensor,
) -> Dict:
    # TODO: exclude from mean categories that are never seen ?
    # TODO: per class metrics

    # per category calculation
    denominator = (true_positives + 0.5 * false_positives + 0.5 * false_negatives).double()
    panoptic_quality = torch.where(denominator > 0.0, iou_sum / denominator, 0.0)
    segmentation_quality = torch.where(true_positives > 0.0, iou_sum / true_positives, 0.0)
    recognition_quality = torch.where(denominator > 0.0, true_positives / denominator, 0.0)

    metrics = dict(
        all=dict(
            pq=torch.mean(panoptic_quality),
            rq=torch.mean(recognition_quality),
            sq=torch.mean(segmentation_quality),
            n=len(things) + len(stuff),
        ),
        things=dict(
            pq=torch.mean(panoptic_quality[: len(things)]),
            rq=torch.mean(recognition_quality[: len(things)]),
            sq=torch.mean(segmentation_quality[: len(things)]),
            n=len(things),
        ),
        stuff=dict(
            pq=torch.mean(panoptic_quality[len(things) :]),
            rq=torch.mean(recognition_quality[len(things) :]),
            sq=torch.mean(segmentation_quality[len(things) :]),
            n=len(stuff),
        ),
    )
    return metrics

class ConfusionMatrix:

    def __init__(self, num_classes, ignore_class=None, robust=0.005):
        np.seterr(divide='ignore', invalid='ignore')
        self.num_class = num_classes
        self.ignore_class = ignore_class
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.robust = robust

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class**2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image, return_miou=False):
        assert gt_image.shape == pre_image.shape
        confusion_matrix = self._generate_matrix(gt_image, pre_image)
        self.confusion_matrix += confusion_matrix
        if return_miou:
            return calculate_miou(confusion_matrix, self.ignore_class, self.robust)

    def get_miou(self):
        return calculate_miou(self.confusion_matrix, self.ignore_class, self.robust)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)

def calculate_instance_clustering_loss(labels_gt, instance_features):
    labels_gt = labels_gt.reshape(-1)
    virtual_gt_labels = create_virtual_gt_with_linear_assignment(labels_gt, instance_features)
    predicted_labels = instance_features.argmax(dim=-1)
    loss_instances_cluster = torch.nn.CrossEntropyLoss(reduction='none')
    if torch.any(virtual_gt_labels != predicted_labels):  # should never reinforce correct labels
        return loss_instances_cluster(instance_features, virtual_gt_labels).mean()
    return torch.zeros(1, device=labels_gt.device, requires_grad=True)

@torch.no_grad()
def create_virtual_gt_with_linear_assignment(labels_gt, predicted_scores):
    labels = sorted(torch.unique(labels_gt).cpu().tolist())[:predicted_scores.shape[-1]]
    predicted_probabilities = torch.softmax(predicted_scores, dim=-1)
    cost_matrix = np.zeros([len(labels), predicted_probabilities.shape[-1]])
    for lidx, label in enumerate(labels):
        cost_matrix[lidx, :] = -(predicted_probabilities[labels_gt == label, :].sum(dim=0) / ((labels_gt == label).sum() + 1e-4)).cpu().numpy()
    assignment = scipy.optimize.linear_sum_assignment(np.nan_to_num(cost_matrix))
    new_labels = torch.zeros_like(labels_gt)
    for aidx, lidx in enumerate(assignment[0]):
        new_labels[labels_gt == labels[lidx]] = assignment[1][aidx]
    return new_labels

def panoptic_quality(
    preds: torch.Tensor,
    target: torch.Tensor,
    things,
    stuff,
    allow_unknown_preds_category: bool = False,
    robust: float = 0.005
):
    unused_classes = things.union(stuff) - set(preds[..., 0].unique().tolist() + target[..., 0].unique().tolist())
    non_robust_classes = get_non_robust_classes_for_image(preds[..., 0], target[..., 0], robust)
    things = things - unused_classes - non_robust_classes
    stuff = stuff - unused_classes - non_robust_classes
    _validate_categories(things, stuff)
    _validate_inputs(preds, target)
    void_color = _get_void_color(things, stuff)
    cat_id_to_continuous_id = _get_category_id_to_continous_id(things, stuff)
    flatten_preds = _prepocess_image(things, stuff, preds, void_color, allow_unknown_preds_category)
    flatten_target = _prepocess_image(things, stuff, target, void_color, True)
    iou_sum, true_positives, false_positives, false_negatives = _panoptic_quality_update(
        flatten_preds, flatten_target, cat_id_to_continuous_id, void_color
    )
    results = _panoptic_quality_compute(things, stuff, iou_sum, true_positives, false_positives, false_negatives)
    return results["all"]["pq"], results["all"]["sq"], results["all"]["rq"]

def evaluate_metrics(semantic_map, instance_map, gt_semantic, gt_instance, dataset):
    # the shape of the input tensor should be NxC
    num_classes = semantic_map.shape[-1]
    val_cm = ConfusionMatrix(num_classes=num_classes, ignore_class=[0])
    semantic_eval = semantic_map.detach().argmax(dim=-1)
    semantic_eval[gt_semantic == 0] = 0
    metric_iou = val_cm.add_batch(semantic_eval.cpu().numpy(), gt_semantic.cpu().numpy(), return_miou=True)
    pano_pred = torch.cat([semantic_eval.unsqueeze(1), instance_map.argmax(dim=1).unsqueeze(1)], dim=1)
    pano_target = torch.cat([gt_semantic.unsqueeze(1), gt_instance.unsqueeze(1)], dim=1)
    metric_pq, metric_sq, metric_rq = panoptic_quality(pano_pred, 
                                                       pano_target, 
                                                       dataset.things_filtered,
                                                       dataset.stuff_filtered,
                                                       allow_unknown_preds_category=True)
    return {"iou": metric_iou,
            "pq": metric_pq,
            "sq": metric_sq,
            "rq": metric_rq}