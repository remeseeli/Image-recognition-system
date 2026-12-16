"""CNN + MLP multi-task architecture with RoI Align for CCPD2019 license plate recognition.

Combines a custom Convolutional Neural Network (CNN) backbone, RoI Align plate
zooming, and a 2-hidden-layer Multi-Layer Perceptron (MLP) neck:
    1. Shared CNN stem extracts a high-resolution feature map (stride 4, e.g. 64x64).
    2. Localization branch predicts the normalized plate bounding box [x1, y1, x2, y2].
    3. `torchvision.ops.roi_align` crops and pools the plate region from the high-res
       feature map into a wide (4x14) strip (2 horizontal bins per character).
       - During training, ground-truth `bbox` can be passed (teacher forcing).
       - During validation/test/GUI inference (`bbox=None`), `pred_bbox.detach()` is used.
    4. Plate conv + 2-layer MLP neck + 7 character classification heads predict the plate.

100% custom PyTorch layers (no pretrained models). Keeps the backward-compatible
`model(x) -> (pred_bbox, pred_chars)` interface for evaluation and the GUI.

Eeli Remes
"""
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torchvision.ops import roi_align

# Ensure repo root is importable whether run as `python -m cnn_mlp.model`
# or directly as `python cnn_mlp/model.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decode import NUM_CLASSES


class ConvBlock(nn.Module):
    """Basic CNN building block: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d.

    Halves spatial height and width while projecting to `out_channels`.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        return self.block(x)


class CNNMLPNet(nn.Module):
    """Custom CNN + RoI Align + MLP network for joint plate localization & recognition.

    Architecture (for 256x256 input; scales cleanly to any input size like 384x384):
        Shared CNN stem:
            ConvBlock(3 -> 32)    -> (B, 32, H/2, W/2)
            ConvBlock(32 -> 64)   -> (B, 64, H/4, W/4)   [high-res feature map for RoI Align]
        Localization branch:
            ConvBlock(64 -> 128)  -> (B, 128, H/8, W/8)
            ConvBlock(128 -> 256) -> (B, 256, H/16, W/16)
            AdaptiveAvgPool2d(4)  -> (B, 256, 4, 4) -> Flatten (4096)
            bbox_head: Linear(4096 -> 256) -> BN -> ReLU -> Dropout -> Linear(256 -> 4) + Sigmoid
        Recognition branch (RoI zoomed plate -> MLP -> 7 character heads):
            roi_align(feat_hi, boxes, output_size=(4, 14)) -> (B, 64, 4, 14)
            plate_conv: Conv2d(64 -> 128, 3x3) -> BN -> ReLU -> MaxPool2d((2, 1)) -> (B, 128, 2, 14)
            Flatten -> (B, 3584)
            MLP neck:
                Linear(3584 -> 512) -> BatchNorm1d -> ReLU -> Dropout
                Linear(512 -> 256)  -> BatchNorm1d -> ReLU -> Dropout
            char_heads: 7x Linear(256 -> NUM_CLASSES[i]) -> list of 7 (B, C_i) tensors
    """

    ROI_OUTPUT_SIZE = (4, 14)  # (height, width): 2 horizontal bins per character

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        self.num_classes = list(num_classes)

        # 1. Shared early CNN stem (stride 4 -> 64x64 for 256x256 input, 96x96 for 384x384)
        self.stem = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
        )

        # 2. Deeper localization backbone & bounding-box regression head
        self.loc_backbone = nn.Sequential(
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.loc_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.flatten = nn.Flatten()
        self.bbox_head = nn.Sequential(
            nn.Linear(256 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 4),
        )

        # 3. Plate feature extractor on the RoI-aligned (4x14) strip
        # Pools height 4 -> 2 while preserving all 14 horizontal columns
        self.plate_conv = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        plate_flat_dim = 128 * (self.ROI_OUTPUT_SIZE[0] // 2) * self.ROI_OUTPUT_SIZE[1]  # 3584

        # 4. Added MLP neck (learns deeper non-linear combinations of plate features)
        self.mlp = nn.Sequential(
            nn.Linear(plate_flat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # 5. Seven character classification heads (province, letter, 5x alphanumeric)
        self.char_heads = nn.ModuleList(
            [nn.Linear(256, n_cls) for n_cls in self.num_classes]
        )

    @staticmethod
    def _build_rois(norm_boxes, feat_h, feat_w):
        """Sanitize normalized [x1, y1, x2, y2] boxes and convert to RoI Align format.

        Ensures corners are ordered (x1 < x2, y1 < y2), clamped to [0, 1],
        non-degenerate, and formatted as (B, 5) FP32 tensor [batch_idx, x1, y1, x2, y2]
        in feature-map pixel coordinates.
        """
        boxes = norm_boxes.float()
        x1 = torch.minimum(boxes[:, 0], boxes[:, 2]).clamp(0.0, 1.0)
        y1 = torch.minimum(boxes[:, 1], boxes[:, 3]).clamp(0.0, 1.0)
        x2 = torch.maximum(boxes[:, 0], boxes[:, 2]).clamp(0.0, 1.0)
        y2 = torch.maximum(boxes[:, 1], boxes[:, 3]).clamp(0.0, 1.0)

        # Prevent zero-width or zero-height boxes early in training
        eps = 1e-3
        x2 = torch.maximum(x2, (x1 + eps).clamp(max=1.0))
        y2 = torch.maximum(y2, (y1 + eps).clamp(max=1.0))
        x1 = torch.minimum(x1, (x2 - eps).clamp(min=0.0))
        y1 = torch.minimum(y1, (y2 - eps).clamp(min=0.0))

        batch_ids = torch.arange(boxes.size(0), device=boxes.device, dtype=torch.float32)
        return torch.stack(
            [batch_ids, x1 * feat_w, y1 * feat_h, x2 * feat_w, y2 * feat_h],
            dim=1,
        )

    def forward(self, x, bbox=None):
        """Forward pass.

        Args:
            x (FloatTensor): Batch of vehicle images, shape (B, 3, H, W).
            bbox (FloatTensor, optional): Ground-truth normalized [x1, y1, x2, y2]
                boxes of shape (B, 4) for teacher-forced RoI Align during training.
                When None (validation/test/inference), uses `pred_bbox.detach()`.

        Returns:
            pred_bbox (FloatTensor): Predicted normalized [x1, y1, x2, y2], shape (B, 4).
            pred_chars (list[FloatTensor]): 7 logit tensors of shape (B, NUM_CLASSES[i]).
        """
        # High-resolution shared feature map
        feat_hi = self.stem(x)

        # Localization branch -> normalized [x1, y1, x2, y2] in [0, 1]
        loc_feat = self.loc_backbone(feat_hi)
        loc_flat = self.flatten(self.loc_pool(loc_feat))
        pred_bbox = torch.sigmoid(self.bbox_head(loc_flat))

        # Crop & pool zoomed plate region in FP32 for CUDA AMP safety
        crop_boxes = bbox if bbox is not None else pred_bbox.detach()
        feat_h, feat_w = feat_hi.shape[-2], feat_hi.shape[-1]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            rois = self._build_rois(crop_boxes, feat_h, feat_w)
            plate_roi = roi_align(
                feat_hi.float(),
                rois,
                output_size=self.ROI_OUTPUT_SIZE,
                spatial_scale=1.0,
                aligned=True,
            )

        # Recognition branch -> plate conv -> MLP neck -> 7 character heads
        plate_feat = self.plate_conv(plate_roi)
        embedding = self.mlp(self.flatten(plate_feat))
        pred_chars = [head(embedding) for head in self.char_heads]
        return pred_bbox, pred_chars


def count_parameters(model):
    """Return the number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Smoke test: verify forward pass shapes (both teacher-forced and end-to-end)
if __name__ == "__main__":
    from decode import decode_logits

    model = CNNMLPNet()
    dummy_images = torch.randn(4, 3, 256, 256)
    dummy_boxes = torch.tensor(
        [
            [0.2, 0.4, 0.6, 0.55],
            [0.3, 0.5, 0.7, 0.65],
            [0.1, 0.3, 0.5, 0.45],
            [0.25, 0.45, 0.65, 0.6],
        ],
        dtype=torch.float32,
    )

    # End-to-end inference mode (bbox=None)
    pred_bbox, pred_chars = model(dummy_images)
    # Teacher-forced training mode (bbox=dummy_boxes)
    pred_bbox_tf, pred_chars_tf = model(dummy_images, bbox=dummy_boxes)

    print(f"Trainable parameters: {count_parameters(model):,}")
    print("Input shape:", tuple(dummy_images.shape))
    print(
        "Pred bbox shape:",
        tuple(pred_bbox.shape),
        "range:",
        (pred_bbox.min().item(), pred_bbox.max().item()),
    )
    print("Pred char head shapes:", [tuple(logits.shape) for logits in pred_chars])
    print("Teacher-forced char head shapes:", [tuple(logits.shape) for logits in pred_chars_tf])
    print("Sample decoded predictions (untrained):", decode_logits(pred_chars))
