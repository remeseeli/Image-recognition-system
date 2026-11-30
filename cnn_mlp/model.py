"""CNN + MLP multi-task architecture for CCPD2019 license plate recognition.

Combines a custom 4-block Convolutional Neural Network (CNN) feature extractor
with a 2-hidden-layer Multi-Layer Perceptron (MLP) before branching into:
    1. A bounding-box regression head (4 normalized coordinates in [0, 1])
    2. Seven character classification heads (one per license plate position)

Designed to share the exact same input/output interface as the base CNN model
in cnn/ so both models can be compared fairly on the same splits and metrics.

Eeli Remes
"""
from pathlib import Path
import sys

import torch
import torch.nn as nn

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
    """Custom CNN + MLP network for joint plate localization and recognition.

    Architecture:
        Input: (B, 3, 256, 256)
        CNN backbone:
            ConvBlock(3 -> 32)    -> (B, 32, 128, 128)
            ConvBlock(32 -> 64)   -> (B, 64, 64, 64)
            ConvBlock(64 -> 128)  -> (B, 128, 32, 32)
            ConvBlock(128 -> 256) -> (B, 256, 16, 16)
            AdaptiveAvgPool2d(4)  -> (B, 256, 4, 4)  [preserves coarse 4x4 layout]
            Flatten               -> (B, 4096)
        MLP neck (added compared to the base CNN):
            Linear(4096 -> 512) -> BatchNorm1d -> ReLU -> Dropout
            Linear(512 -> 256)  -> BatchNorm1d -> ReLU -> Dropout
        Output heads:
            bbox_head:  Linear(256 -> 4) + Sigmoid -> (B, 4) in [0, 1]
            char_heads: 7x Linear(256 -> NUM_CLASSES[i]) -> list of 7 (B, C_i) tensors
    """

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        self.num_classes = list(num_classes)

        # 1. CNN feature extractor (extracts visual features & edges/characters)
        self.backbone = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )

        # Keep a 4x4 spatial grid instead of 1x1 so position info (where the plate
        # is located and left-to-right character order) is not averaged away.
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.flatten = nn.Flatten()
        flat_dim = 256 * 4 * 4  # 4096

        # 2. MLP neck (learns deeper non-linear combinations of spatial features)
        self.mlp = nn.Sequential(
            nn.Linear(flat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # 3. Multi-task output heads
        # Bounding box regression head: [x1, y1, x2, y2] normalized to [0, 1]
        self.bbox_head = nn.Linear(256, 4)

        # Seven character classification heads (province, letter, 5x alphanumeric)
        self.char_heads = nn.ModuleList(
            [nn.Linear(256, n_cls) for n_cls in self.num_classes]
        )

    def forward(self, x):
        """Forward pass.

        Args:
            x (FloatTensor): Batch of vehicle images, shape (B, 3, H, W).

        Returns:
            pred_bbox (FloatTensor): Predicted normalized [x1, y1, x2, y2], shape (B, 4).
            pred_chars (list[FloatTensor]): 7 logit tensors of shape (B, NUM_CLASSES[i]).
        """
        features = self.backbone(x)
        features = self.pool(features)
        features = self.flatten(features)
        embedding = self.mlp(features)

        pred_bbox = torch.sigmoid(self.bbox_head(embedding))
        pred_chars = [head(embedding) for head in self.char_heads]
        return pred_bbox, pred_chars


def count_parameters(model):
    """Return the number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Smoke test: verify forward pass shapes and compatibility with dataset.py & decode.py
if __name__ == "__main__":
    from decode import decode_logits

    model = CNNMLPNet()
    dummy_images = torch.randn(4, 3, 256, 256)
    pred_bbox, pred_chars = model(dummy_images)

    print(f"Trainable parameters: {count_parameters(model):,}")
    print("Input shape:", tuple(dummy_images.shape))
    print("Pred bbox shape:", tuple(pred_bbox.shape), "range:", (pred_bbox.min().item(), pred_bbox.max().item()))
    print("Pred char head shapes:", [tuple(logits.shape) for logits in pred_chars])
    print("Sample decoded predictions (untrained):", decode_logits(pred_chars))
