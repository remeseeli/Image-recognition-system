"""Dataset loader, preprocessor + augmentor
Handles CCPD2019 dataset loading, annotation parsing, image preprocessing/augmentation,
and reproducible train/validation/test DataLoader creation for both models (cnn/ + cnn_mlp/).

Eeli Remes
"""
from pathlib import Path
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# Default variables
DEFAULT_IMG_SIZE = (256, 256) # Default img size for resizing
DEFAULT_MAX_TRAIN = 7000 # Splits
DEFAULT_MAX_VAL   = 1500
DEFAULT_MAX_TEST  = 1500
DEFAULT_BATCH_SIZE = 32 # Batch size
# Absolute path to DATA/CCPD2019 anchored to repo root so we don't get errors in subfolders
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "DATA" / "CCPD2019"

  

class CCPDDataset(Dataset):
    """PyTorch Dataset for CCPD2019 full-vehicle images

    Each item returns:
        img (FloatTensor): shape (3, H, W), normalized to [-1, 1]
        target_bbox (FloatTensor): shape (4,), normalized [x1, y1, x2, y2] in [0,1]
        target_chars (LongTensor): shape (7,), integer class IDs for the 7 plate characters
    """
    def __init__(self, root_dir, split_file, transform=None, max_samples=None, seeded_subsample=True, seed=42):
        self.root_dir = Path(root_dir)
        self.transform = transform

        # Read the list of image paths for this split (train/ val / test)
        with open(self.root_dir / "splits" / split_file, "r", encoding="utf-8") as f:
            lines = []
            for line in f:
                cleaned = line.strip() # removes leading/trailing spaces and \n newline
                if cleaned: # skips empty lines ("" is False)
                    lines.append(cleaned)

        if max_samples is not None and max_samples < len(lines): # Deterministic shuffle before slicing so subsamples cover all CCPD subsets
            if seeded_subsample:
                rng = random.Random(seed)
                rng.shuffle(lines)
            lines = lines[:max_samples]

        # Gets the image paths (train / val / test) as pathlib.Path objects, in format: WindowsPath('DATA/CCPD2019/ccpd_base/009... -13.jpg') 
        self.image_paths = [self.root_dir / line for line in lines]

    def __len__(self):
        return len(self.image_paths) # Will equal to max_samples if it's defined

    # Gets items from image_paths
    def __getitem__(self, idx): 
        img_path = self.image_paths[idx]

        # X: Full vehicle image (only pixels go into NN)
        with Image.open(img_path) as raw_img: # Memory-safe image-operations
            img = raw_img.convert("RGB") # Ensure 3-channel RGB format
            orig_w, orig_h = img.size # Important later for bbox coordinates (divide by orig_w, orig_h to get coordinates as percentages [0,1])
        if self.transform is not None: # Check if transform pipeline was passed into CCPDDataset correctly
            img = self.transform(img) # Run transformation pipeline - resize, augment, tensor conversion, normalize pixel values

        # y: Ground-truth annotations stored in CCPD's annotation format (saved in image filename)
        # (used ONLY for loss calculation and accuracy evaluation, never fed to model)
        # AKA used for weight updates via backpropagation
        fields = img_path.stem.split("-")
        p1, p2 = fields[2].split("_")
        x1, y1 = map(int, p1.split("&"))
        x2, y2 = map(int, p2.split("&"))

        target_bbox = torch.tensor(
            [x1 / orig_w, y1 / orig_h, x2 / orig_w, y2 / orig_h],
            dtype=torch.float32,
        )
        target_chars = torch.tensor(
            [int(c) for c in fields[4].split("_")],
            dtype=torch.long,
        )

        return img, target_bbox, target_chars

def get_transforms(img_size=DEFAULT_IMG_SIZE):
    """Return (train_transform, eval_transform).

    Data augmentation is applied ONLY to the training set.
    ColorJitter is safe for bounding-box targets because it does not move pixels.
    """
    train_tf = transforms.Compose([
        transforms.Resize(img_size), # Resize is necessary for NN to have the same img dimensions
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # Randomly shifts brightness etc. to avoid overfitting
        transforms.ToTensor(), # Transforms pixels into range [0.0, 1.0]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), # Normalize pixel values into range [-1.0, 1.0] (x_norm = (x - mean) / std), 1st tuple is mean,  2nd std.
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    return train_tf, eval_tf

def get_dataloaders(
    root_dir=DEFAULT_DATA_DIR,
    img_size=DEFAULT_IMG_SIZE,
    batch_size=DEFAULT_BATCH_SIZE,
    max_train=DEFAULT_MAX_TRAIN,
    max_val=DEFAULT_MAX_VAL,
    max_test=DEFAULT_MAX_TEST,
    seeded_subsample=True,
    num_workers=0,
    pin_memory=False,
    seed=42, # Set seed for reproducibility
):
    """Build train, validation and test DataLoaders from the CCPD splits."""
    train_tf, eval_tf = get_transforms(img_size)
    train_ds = CCPDDataset(root_dir, "train.txt", transform=train_tf, max_samples=max_train, seeded_subsample=seeded_subsample, seed=seed)
    val_ds = CCPDDataset(root_dir, "val.txt", transform=eval_tf, max_samples=max_val, seeded_subsample=seeded_subsample, seed=seed)
    test_ds = CCPDDataset(root_dir, "test.txt", transform=eval_tf, max_samples=max_test, seeded_subsample=seeded_subsample, seed=seed)

    # Set generator with seed
    gen = torch.Generator().manual_seed(seed)
    use_persistent = num_workers > 0  # PyTorch requires num_workers > 0 when persistent_workers=True
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=use_persistent,
    ) # Shuffle to avoid overfitting or learning because of sorted attributes
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=use_persistent,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=use_persistent,
    )

    return train_loader, val_loader, test_loader

# Test dataset.py itself with small parameters
if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders(
        max_train=100, max_val=20, max_test=20, batch_size=8
    )
    images, bboxes, chars = next(iter(train_loader))
    print("Images shape:", images.shape)
    print("BBoxes shape:", bboxes.shape)
    print("Chars shape:", chars.shape)
    print("Sample bbox:", bboxes[0].tolist())
    print("Sample char indices:", chars[0].tolist())