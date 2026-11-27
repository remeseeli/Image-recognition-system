"""Dataset loader file
Loads the CCPD2019 dataset from DATA/
Used for both cnn/cnn.py + cnn_mlp/ models 

Eeli Remes
"""
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


class CCPDDataset(Dataset):
    def __init__(self, root_dir, split_file, transform=None, max_samples=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        # Read the list of image paths for this split (train/ val / test)
        with open(self.root_dir / "splits" / split_file, "r", encoding="utf-8") as f:
            lines = []
            for line in f:
                cleaned = line.strip() # removes leading/trailing spaces and \n newline
                if cleaned: # skips empty lines ("" is False)
                    lines.append(cleaned)

        if max_samples is not None: # If max_samples is defined, slice dataset to e.g. 5000 entries. Useful for fast testing
            lines = lines[:max_samples]

        # Gets the image paths (train / val / test) as pathlib.Path objects, in format: WindowsPath('DATA/CCPD2019/ccpd_base/009... .13jpg') 
        self.image_paths = [self.root_dir / line for line in lines]

    def __len__(self):
        return len(self.image_paths) # Will equal to max_samples if it's defined

    # Gets items from image_paths
    def __getitem__(self, idx): 
        img_path = self.image_paths[idx]

        # X: Full vehicle image (only pixels go into NN)
        img = Image.open(img.path).convert("RGB") # Make sure
        orig_w, orig_h = img.size # Save image size, important later for bounding box coordinates (divide by orig_w, orig_h to get coordinates as percentages [0,1])
        if self.transform is not None: # Check if transform pipeline was passed into CCPDDataset correctly
            img = self.transform(img) # Run transformation pipeline - resize, augment, tensor convertion, normalize pixel values

        # y: Ground-truth annotations stored in CCPD's annotation format
        # (used ONLY for loss calculation and accuracy evaluation, never fed to model)
        fields = img_path.stem.split("-")
        p1, p2 = fields[2].split("_")
        x1, y1, 

        