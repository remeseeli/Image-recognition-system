""" Licence Plate Locator
The model predicts the normalized bounding box [x1, y1, x2, y2] (the location of the licence plate) in [0, 1] of a license plate
from a full-vehicle RGB image of size (3, 256, 256) produced by dataset.py.

Márton Magyar
"""

import torch
import torch.nn as nn

class PlateLocator(nn.Module):
    """Lightweight CNN for license plate localization. (365,668 parameters) = layers: 4 conv + 2 linear.
    (Antigravity suggested this lighweight arhitecture)

    Input:
        x: FloatTensor of shape (B, 3, 256, 256), pixel values normalized to [-1, 1].

    Output:
        FloatTensor of shape (B, 4), normalized [x1, y1, x2, y2] in [0, 1].

    """

    def __init__(self, dropout=0.3):
        super().__init__()

        # Convolutional feature extractor:
        # Progressively downsamples 256x256 -> 8x8 while learning edges, plate shape,
        # and color/texture cues.
        self.features = nn.Sequential(
            # Block 1: (B, 3, 256, 256) -> stride=2 conv -> (B, 16, 128, 128) -> pool -> (B, 16, 64, 64)
            # Stride-2 in the first layer cuts compute ~4x for fast CPU training.
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 2: (B, 16, 64, 64) -> (B, 32, 32, 32)
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 3: (B, 32, 32, 32) -> (B, 64, 16, 16)
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 4: (B, 64, 16, 16) -> (B, 128, 8, 8)
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # 1x1 channel compression: (B, 128, 8, 8) -> (B, 32, 8, 8)
            # Keeps the 8x8 spatial grid intact (instead of global avg pooling)
            # so the linear layers still know WHERE the plate sits in the image.
            nn.Conv2d(in_channels=128, out_channels=32, kernel_size=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Fully connected regression head: maps spatial features -> 4 box coordinates
        self.regressor = nn.Sequential(
            nn.Flatten(),                 # (B, 32, 8, 8) -> (B, 2048)
            nn.Linear(32 * 8 * 8, 128),   # hidden layer
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),        # regularization against overfitting
            nn.Linear(128, 4),            # raw outputs for [x1, y1, x2, y2]
            nn.Sigmoid(),                 # squashes outputs into [0, 1] to match dataset.py target_bbox
        )

    # Forward pass: (B, 3, 256, 256) vehicle images -> (B, 4) normalized [x1, y1, x2, y2] boxes
    def forward(self, x):
        # Extract spatial feature map from the vehicle image
        x = self.features(x)
        # Regress normalized bounding box coordinates [x1, y1, x2, y2]
        bbox = self.regressor(x)
        return bbox

# Quick test to verify input/output shapes without training
if __name__ == "__main__":
    model = PlateLocator()
    dummy_batch = torch.randn(4, 3, 256, 256)  # fake batch of 4 images matching dataset.py
    output = model(dummy_batch)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")
    print(f"Input shape:  {tuple(dummy_batch.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Sample pred:  {output[0].tolist()}")   