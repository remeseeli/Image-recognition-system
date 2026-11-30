"""xxxx

Eeli Remes & Aarni Viljanen
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

from dataset import get_dataloaders

# Source: https://www.geeksforgeeks.org/machine-learning/introduction-convolution-neural-network/

# Load the datasets
train_loader, val_loader, test_loader = get_dataloaders()

# Get one batch of training data
images, bboxes, chars = next(iter(train_loader))

# Define Laplacian edge detection kernel
kernel = torch.tensor([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
], dtype=torch.float32)

# Reshape to [out_channels, in_channels, height, width]
kernel = kernel.view(1, 1, 3, 3)

# Convulation layer
conv_output = torch.nn.conv2d(
    input=images,
    filters=kernel,
    strides=[1, 1, 1, 1],
    padding='SAME'
)
