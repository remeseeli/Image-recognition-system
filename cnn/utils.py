"""Shared helper utilities for the CNN pipeline.

Márton Magyar
"""

import torch

def compute_iou(pred_boxes, target_boxes, eps=1e-6):
    """Compute Intersection over Union (IoU) for a batch of bounding boxes.

    Explanation:
    0.0 - full miss
    0.5 - partial overlap
    0.8+ - good overlap
    1.0 - perfect match

        Args:
        pred_boxes:   FloatTensor of shape (B, 4) as normalized [x1, y1, x2, y2] in [0, 1].
        target_boxes: FloatTensor of shape (B, 4) as normalized [x1, y1, x2, y2] in [0, 1].
        eps:          Small number to avoid division by zero.

    Returns:
        FloatTensor of shape (B,) with IoU scores in [0, 1] for each image.
    """

    # Safely order predicted corners in case early predictions have x1 > x2 or y1 > y2
    px1 = torch.minimum(pred_boxes[:, 0], pred_boxes[:, 2])
    py1 = torch.minimum(pred_boxes[:, 1], pred_boxes[:, 3])
    px2 = torch.maximum(pred_boxes[:, 0], pred_boxes[:, 2])
    py2 = torch.maximum(pred_boxes[:, 1], pred_boxes[:, 3])

    # Ground-truth box corners
    tx1 = target_boxes[:, 0]
    ty1 = target_boxes[:, 1]
    tx2 = target_boxes[:, 2]
    ty2 = target_boxes[:, 3]

    # Overlap (intersection) rectangle coordinates
    inter_x1 = torch.maximum(px1, tx1)
    inter_y1 = torch.maximum(py1, ty1)
    inter_x2 = torch.minimum(px2, tx2)
    inter_y2 = torch.minimum(py2, ty2)

    # Overlap area (0 if boxes do not touch)
    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    # Union area = Area(pred) + Area(target) - Area(overlap)
    pred_area = (px2 - px1).clamp(min=0.0) * (py2 - py1).clamp(min=0.0)
    target_area = (tx2 - tx1).clamp(min=0.0) * (ty2 - ty1).clamp(min=0.0)
    union_area = pred_area + target_area - inter_area + eps

    iou = inter_area / union_area

    return iou