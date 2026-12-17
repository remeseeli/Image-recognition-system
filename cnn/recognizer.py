r"""Stage 2 License Plate Character Recognizer (Column-Aware Custom CNN).

Part of the Two-Stage License Plate Recognition (LPR) pipeline:
    Stage 1 (cnn/locator.py)    -> Predicts plate bounding box [x1, y1, x2, y2]
    Stage 2 (cnn/recognizer.py) -> Crops the plate region and classifies all 7
                                   license plate characters simultaneously.

Why a dedicated cropped-plate recognizer?
    Full CCPD2019 vehicle images have resolution 720x1160 where the license plate
    occupies only ~1-3% of the image area. Downscaling the entire vehicle image to
    256x256 shrinks individual characters (including complex multi-stroke Chinese
    province characters) to ~7x10 pixels. By cropping the localized plate region
    from the original image and standardizing it to (H=48, W=168), every character
    retains ~24x40 pixels of crisp stroke detail.

Architecture Summary (PlateRecognizerCNN - Option 4A: Column-Aware Sequence CNN):
    Built strictly from core PyTorch primitives (no pre-trained or model-zoo models):
    - Input: RGB plate crop of shape (B, 3, 48, 168)
    - Block 1: Conv2d(3->32, 3x3) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2)   => (B, 32, 24, 84)
    - Block 2: Conv2d(32->64, 3x3) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2)  => (B, 64, 12, 42)
    - Block 3: 2x [Conv2d(->128, 3x3) -> BatchNorm2d -> ReLU] -> MaxPool2d(2x2) => (B, 128, 6, 21)
    - Block 4: 2x [Conv2d(->256, 3x3) -> BatchNorm2d -> ReLU] -> MaxPool2d(2x1) => (B, 256, 3, 21)
      (Asymmetric (2, 1) pooling shrinks height while preserving horizontal width=21
       so adjacent characters are not blurred together along the horizontal axis.)
    - Column Bridge: AdaptiveAvgPool2d((1, 7)) (mathematically equivalent to
      AvgPool2d(kernel_size=(3, 3), stride=(3, 3)) on (3, 21)) => (B, 256, 1, 7)
      Partitions the feature map into 7 ordered left-to-right column vectors.
    - 7 Position-Specific Classification Heads (sized via decode.NUM_CLASSES):
        * Head 0 (Province):      Dropout -> Linear(256->128) -> ReLU -> Linear(128->34)
        * Head 1 (City letter):   Dropout -> Linear(256->128) -> ReLU -> Linear(128->25)
        * Heads 2-6 (Alphanum.):  Dropout -> Linear(256->128) -> ReLU -> Linear(128->35)

Experimental Integrity & Anti-Leakage Guarantees:
    1. Uses the official CCPD splits (train.txt, val.txt, test.txt) with deterministic
       seeded subsampling (Option 3B) or wraps existing CCPDDataset instances directly
       so both team models share identical image splits.
    2. Data augmentation (bounding-box crop jitter + ColorJitter) is applied ONLY to
       the training set; validation and test sets use clean, un-jittered crops.
    3. Supports both fixed [-1, 1] scaling and training-set-only fitted per-channel
       (mean, std) statistics (never computed on validation or test data).
    4. Model checkpoints and learning-rate schedules are driven strictly by validation
       performance; the test set is isolated for final evaluation only.

       Bator Lang

       For a quick smoke test:
       .\.venv\Scripts\python.exe -m cnn.recognizer --smoke-test

       For Test Training-Set Fitted Normalization:
       .\.venv\Scripts\python.exe -m cnn.recognizer --smoke-test --fit-norm

       2-Epoch End-to-End Learning Check:
       .\.venv\Scripts\python.exe -m cnn.recognizer --max-train 128 --max-val 32 --max-test 32 --batch-size 16 --epochs 2
       After running this test, make sure to delete the generated 'artifacts' folder, to avoid test checkpoints.

       Full-Dataset Training (Google Colab Pro / Multi-Worker CUDA):
       python -m cnn.recognizer --data-dir /content/CCPD2019 --output-dir "/content/drive/MyDrive/LPR_recognizer_full" --full-splits --epochs 15 --batch-size 256 --num-workers 8 --amp --eval-test
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
matplotlib.use("Agg")  # Headless backend for safe plotting on Colab / servers / Windows
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Ensure repository root is importable whether invoked as `python -m cnn.recognizer`
# from repo root or directly as `python cnn/recognizer.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decode import (  #noqa: E402
    ADS,
    ALPHABETS,
    NUM_CLASSES,
    POSITION_VOCABS,
    PROVINCES,
    decode_batch,
    decode_logits,
    decode_plate,
)

# Optional torchvision import: uses torchvision.transforms + dataset.py defaults when
# installed, and falls back cleanly to equivalent PIL/PyTorch transforms if torchvision
# has not yet been installed in the active virtual environment.
try:
    import torchvision.transforms as tv_transforms  # type: ignore

    HAS_TORCHVISION = True
except ImportError:
    tv_transforms = None
    HAS_TORCHVISION = False

try:
    from dataset import (  # type: ignore
        DEFAULT_BATCH_SIZE,
        DEFAULT_DATA_DIR,
        DEFAULT_MAX_TEST,
        DEFAULT_MAX_TRAIN,
        DEFAULT_MAX_VAL,
    )
except ImportError:
    DEFAULT_MAX_TRAIN = 7000
    DEFAULT_MAX_VAL = 1500
    DEFAULT_MAX_TEST = 1500
    DEFAULT_BATCH_SIZE = 32
    DEFAULT_DATA_DIR = REPO_ROOT / "DATA" / "CCPD2019"


# ---------------------------------------------------------------------------
# Default Hyperparameters & Constants
# ---------------------------------------------------------------------------

# (Height, Width) = (48, 168) preserves a ~1:3.5 aspect ratio matching Chinese plates
# and divides cleanly by powers of 2 and 7:
#   Height: 48 -> 24 -> 12 -> 6 -> 3 -> 1
#   Width:  168 -> 84 -> 42 -> 21 -> 21 -> 7 (exactly 3 feature columns per character)
DEFAULT_PLATE_SIZE: tuple[int, int] = (48, 168)

# Default [-1, 1] normalization constants (matches root dataset.py).
# Can be switched to training-set fitted statistics via `fit_norm_on_train=True`.
DEFAULT_NORM_MEAN: tuple[float, float, float] = (0.5, 0.5, 0.5)
DEFAULT_NORM_STD: tuple[float, float, float] = (0.5, 0.5, 0.5)

# Small symmetric margin added around tight plate bounding boxes so outer character
# strokes are not clipped on the boundary.
DEFAULT_CROP_PAD_RATIO: float = 0.02

# Training-only random bounding-box edge jitter (as a fraction of plate width/height)
# so Stage 2 generalizes smoothly to slightly imperfect boxes predicted by Stage 1.
DEFAULT_TRAIN_BBOX_JITTER: float = 0.06

DEFAULT_ARTIFACTS_DIR: Path = Path(__file__).resolve().parent / "artifacts"


# ---------------------------------------------------------------------------
# Reproducibility & Preprocessing Helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible splits and training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_ccpd_filename(
    img_path: Path, orig_size: tuple[int, int]
) -> tuple[list[float], list[int]]:
    """Parse normalized plate bounding box and 7 character indices from a CCPD filename.

    CCPD embeds annotations in the image stem separated by '-':
        field[0]: area ratio
        field[1]: horizontal & vertical tilt degrees
        field[2]: top-left and bottom-right bounding box `x1&y1_x2&y2`
        field[3]: four exact corner vertices
        field[4]: 7 character class indices `c0_c1_c2_c3_c4_c5_c6`
        field[5]: brightness
        field[6]: blurriness

    Args:
        img_path: Path to a CCPD `.jpg` image file.
        orig_size: `(orig_width, orig_height)` of the loaded image in pixels.

    Returns:
        bbox_norm: `[x1_norm, y1_norm, x2_norm, y2_norm]` in `[0.0, 1.0]`.
        char_indices: List of 7 integer target class IDs matching `decode.NUM_CLASSES`.
    """
    orig_w, orig_h = orig_size
    fields = img_path.stem.split("-")
    p1, p2 = fields[2].split("_")
    x1, y1 = map(int, p1.split("&"))
    x2, y2 = map(int, p2.split("&"))

    bbox_norm = [x1 / orig_w, y1 / orig_h, x2 / orig_w, y2 / orig_h]
    char_indices = [int(c) for c in fields[4].split("_")]
    return bbox_norm, char_indices


def crop_plate_region(
    img: Image.Image,
    bbox_norm: Sequence[float] | torch.Tensor,
    pad_ratio: float = DEFAULT_CROP_PAD_RATIO,
    jitter_ratio: float = 0.0,
    rng: random.Random | None = None,
) -> Image.Image:
    """Crop a license plate patch from a full vehicle PIL image using normalized coords.

    Shared by both `PlateCropDataset` (ground-truth boxes during Stage 2 training) and
    `cnn/pipeline.py` (predicted boxes from `cnn/locator.py` during end-to-end inference).
    Includes safety guards against out-of-bounds or inverted predicted coordinates.

    Args:
        img: Full-resolution RGB PIL Image of size `(orig_w, orig_h)`.
        bbox_norm: Normalized `[x1, y1, x2, y2]` coordinates in `[0, 1]`.
        pad_ratio: Extra border padding around the plate as a fraction of plate W/H.
        jitter_ratio: Random per-edge perturbation fraction (MUST be `0.0` for val/test).
        rng: Optional `random.Random` instance for deterministic jitter.

    Returns:
        Cropped RGB PIL Image containing the license plate region.
    """
    if hasattr(bbox_norm, "tolist"):
        bbox_norm = bbox_norm.tolist()

    orig_w, orig_h = img.size
    raw_x1 = float(bbox_norm[0]) * orig_w
    raw_y1 = float(bbox_norm[1]) * orig_h
    raw_x2 = float(bbox_norm[2]) * orig_w
    raw_y2 = float(bbox_norm[3]) * orig_h

    # Ensure proper ordering even if an untrained/early locator predicts inverted coords
    x1, x2 = min(raw_x1, raw_x2), max(raw_x1, raw_x2)
    y1, y2 = min(raw_y1, raw_y2), max(raw_y1, raw_y2)

    box_w = max(x2 - x1, 4.0)
    box_h = max(y2 - y1, 4.0)

    # Symmetric context padding around the plate edges
    pad_x = box_w * pad_ratio
    pad_y = box_h * pad_ratio
    x1 -= pad_x
    x2 += pad_x
    y1 -= pad_y
    y2 += pad_y

    # Training-only random bounding-box perturbation for localization robustness
    if jitter_ratio > 0.0:
        rand = rng if rng is not None else random
        x1 += rand.uniform(-jitter_ratio, jitter_ratio) * box_w
        x2 += rand.uniform(-jitter_ratio, jitter_ratio) * box_w
        y1 += rand.uniform(-jitter_ratio, jitter_ratio) * box_h
        y2 += rand.uniform(-jitter_ratio, jitter_ratio) * box_h

    # Clamp safely to image boundaries and guarantee at least a 2x2 pixel crop
    x1 = max(0.0, min(x1, orig_w - 2.0))
    y1 = max(0.0, min(y1, orig_h - 2.0))
    x2 = max(x1 + 2.0, min(x2, float(orig_w)))
    y2 = max(y1 + 2.0, min(y2, float(orig_h)))

    return img.crop((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL image to a float32 Tensor of shape `(3, H, W)` in `[0.0, 1.0]`."""
    w, h = img.size
    byte_tensor = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    return byte_tensor.view(h, w, 3).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)


class _FallbackPlateTransform:
    """Equivalent PIL/PyTorch plate transform used only if `torchvision` is unavailable."""

    def __init__(
        self,
        plate_size: tuple[int, int],
        mean: Sequence[float],
        std: Sequence[float],
        color_jitter: bool = False,
        challenge_aug: bool = False,
    ) -> None:
        self.plate_h, self.plate_w = plate_size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.color_jitter = color_jitter
        self.challenge_aug = challenge_aug

    def __call__(self, img: Image.Image) -> torch.Tensor:
        if self.challenge_aug:
            angle = random.uniform(-5.0, 5.0)
            img = img.rotate(angle, resample=Image.Resampling.BILINEAR)
        # PIL.Image.resize expects (width, height) whereas PyTorch uses (height, width)
        img = img.resize((self.plate_w, self.plate_h), Image.Resampling.BILINEAR)
        if self.color_jitter:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
            img = ImageEnhance.Color(img).enhance(random.uniform(0.8, 1.2))
        if self.challenge_aug and random.random() < 0.25:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))
        tensor = _pil_to_tensor(img)
        return (tensor - self.mean) / self.std


def get_plate_transforms(
    plate_size: tuple[int, int] = DEFAULT_PLATE_SIZE,
    norm_mean: Sequence[float] = DEFAULT_NORM_MEAN,
    norm_std: Sequence[float] = DEFAULT_NORM_STD,
    challenge_aug: bool = True,
):
    """Build `(train_transform, eval_transform)` for cropped license plate patches.

    Strict Anti-Leakage Rule:
        Augmentations (`ColorJitter`, plus optional mild rotation & `GaussianBlur` for
        CCPD blur/tilt/rotate robustness) are applied ONLY in `train_transform`.
        `eval_transform` performs deterministic resizing and normalization only.
    """
    if HAS_TORCHVISION and tv_transforms is not None:
        train_ops: list[object] = []
        if challenge_aug:
            # Mild +-5 deg tilt invariance before resizing to (48, 168); small enough to
            # keep all 7 characters aligned within their column-pooling slots.
            train_ops.append(
                tv_transforms.RandomRotation(
                    degrees=5.0,
                    interpolation=tv_transforms.InterpolationMode.BILINEAR,
                )
            )
        train_ops.extend([
            tv_transforms.Resize(plate_size),
            tv_transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ])
        if challenge_aug:
            # Mild blur on 25% of training crops so a model trained on clean ccpd_base
            # generalizes to ccpd_blur / ccpd_fn in the locked test split.
            train_ops.append(
                tv_transforms.RandomApply(
                    [tv_transforms.GaussianBlur(kernel_size=3, sigma=(0.3, 1.4))],
                    p=0.25,
                )
            )
        train_ops.extend([
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(tuple(norm_mean), tuple(norm_std)),
        ])
        train_tf = tv_transforms.Compose(train_ops)
        eval_tf = tv_transforms.Compose([
            tv_transforms.Resize(plate_size),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(tuple(norm_mean), tuple(norm_std)),
        ])
        return train_tf, eval_tf

    return (
        _FallbackPlateTransform(
            plate_size, norm_mean, norm_std, color_jitter=True, challenge_aug=challenge_aug
        ),
        _FallbackPlateTransform(
            plate_size, norm_mean, norm_std, color_jitter=False, challenge_aug=False
        ),
    )


def load_split_image_paths(
    root_dir: Path,
    split_file: str,
    max_samples: int | None = None,
    seeded_subsample: bool = True,
    seed: int = 42,
) -> list[Path]:
    """Load CCPD split paths with optional seeded shuffling before subsampling (Option 3B).

    Why `seeded_subsample=True` matters:
        In CCPD2019, `splits/test.txt` concatenates 6 challenge folders sequentially
        starting with 20,611 `ccpd_blur` images. Slicing `lines[:1500]` without a
        deterministic shuffle yields a 100% blur test set. Shuffling with a fixed seed
        before slicing draws proportionally across all challenge categories while
        remaining 100% reproducible across runs and models.
    """
    split_path = Path(root_dir) / "splits" / split_file
    with open(split_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Treat max_samples <= 0 the same as None (use 100% of the split file)
    if max_samples is not None and max_samples <= 0:
        max_samples = None

    if max_samples is not None and max_samples < len(lines):
        if seeded_subsample:
            rng = random.Random(seed)
            lines = lines.copy()
            rng.shuffle(lines)
        lines = lines[:max_samples]

    return [Path(root_dir) / rel_path for rel_path in lines]


# ---------------------------------------------------------------------------
# Cropped-Plate Dataset & DataLoader Factory
# ---------------------------------------------------------------------------


class PlateCropDataset(Dataset):
    """PyTorch Dataset yielding standardized cropped license plates and 7 char labels.

    Each item returns:
        plate_img (FloatTensor): Cropped plate tensor of shape `(3, H, W)`.
        target_chars (LongTensor): Shape `(7,)`, integer class IDs for positions `0..6`.
    """

    def __init__(
        self,
        image_paths: Sequence[Path],
        transform=None,
        is_train: bool = False,
        pad_ratio: float = DEFAULT_CROP_PAD_RATIO,
        bbox_jitter: float = DEFAULT_TRAIN_BBOX_JITTER,
    ) -> None:
        self.image_paths = [Path(p) for p in image_paths]
        self.transform = transform
        self.is_train = is_train
        self.pad_ratio = pad_ratio
        # Enforce zero bbox jitter whenever is_train=False (validation & test sets)
        self.bbox_jitter = bbox_jitter if is_train else 0.0

    @classmethod
    def from_ccpd_dataset(
        cls,
        ccpd_dataset,
        transform=None,
        is_train: bool = False,
        pad_ratio: float = DEFAULT_CROP_PAD_RATIO,
        bbox_jitter: float = DEFAULT_TRAIN_BBOX_JITTER,
    ) -> "PlateCropDataset":
        """Construct a `PlateCropDataset` sharing exact `image_paths` with `CCPDDataset`."""
        return cls(
            image_paths=ccpd_dataset.image_paths,
            transform=transform,
            is_train=is_train,
            pad_ratio=pad_ratio,
            bbox_jitter=bbox_jitter,
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]

        with Image.open(img_path) as raw_img:
            full_img = raw_img.convert("RGB")
            orig_size = full_img.size
            bbox_norm, char_indices = parse_ccpd_filename(img_path, orig_size)
            plate_crop = crop_plate_region(
                full_img,
                bbox_norm=bbox_norm,
                pad_ratio=self.pad_ratio,
                jitter_ratio=self.bbox_jitter,
            )

        if self.transform is not None:
            plate_tensor = self.transform(plate_crop)
        else:
            plate_tensor = _pil_to_tensor(plate_crop)

        target_chars = torch.tensor(char_indices, dtype=torch.long)
        return plate_tensor, target_chars


def compute_train_norm_stats(
    train_image_paths: Sequence[Path],
    plate_size: tuple[int, int] = DEFAULT_PLATE_SIZE,
    pad_ratio: float = DEFAULT_CROP_PAD_RATIO,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute per-channel RGB `(mean, std)` strictly on un-augmented TRAINING crops.

    Satisfies Mandatory Comparison Rule #5: learned preprocessing statistics are fitted
    exclusively on the training split and reused unchanged for validation and test sets.
    """
    if HAS_TORCHVISION and tv_transforms is not None:
        raw_tf = tv_transforms.Compose([
            tv_transforms.Resize(plate_size),
            tv_transforms.ToTensor(),
        ])
    else:
        raw_tf = _FallbackPlateTransform(
            plate_size, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), color_jitter=False
        )

    stats_ds = PlateCropDataset(
        train_image_paths, transform=raw_tf, is_train=False, pad_ratio=pad_ratio
    )
    stats_loader = DataLoader(
        stats_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0

    for imgs, _ in stats_loader:
        imgs64 = imgs.to(dtype=torch.float64)
        b, _, h, w = imgs64.shape
        channel_sum += imgs64.sum(dim=(0, 2, 3))
        channel_sq_sum += (imgs64 ** 2).sum(dim=(0, 2, 3))
        total_pixels += b * h * w

    mean = channel_sum / max(total_pixels, 1)
    var = (channel_sq_sum / max(total_pixels, 1)) - (mean ** 2)
    std = torch.sqrt(torch.clamp(var, min=1e-8))

    mean_tuple = (float(mean[0]), float(mean[1]), float(mean[2]))
    std_tuple = (float(std[0]), float(std[1]), float(std[2]))
    return mean_tuple, std_tuple


def get_recognizer_dataloaders(
    root_dir: Path = DEFAULT_DATA_DIR,
    plate_size: tuple[int, int] = DEFAULT_PLATE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_train: int | None = DEFAULT_MAX_TRAIN,
    max_val: int | None = DEFAULT_MAX_VAL,
    max_test: int | None = DEFAULT_MAX_TEST,
    seeded_subsample: bool = True,
    fit_norm_on_train: bool = False,
    bbox_jitter: float = DEFAULT_TRAIN_BBOX_JITTER,
    num_workers: int = 0,
    seed: int = 42,
    challenge_aug: bool = True,
):
    """Build reproducible `(train_loader, val_loader, test_loader, norm_stats)` for Stage 2.

    Args:
        root_dir: Path to `DATA/CCPD2019`.
        plate_size: Standardized `(H, W)` crop dimensions (default `(48, 168)`).
        batch_size: Mini-batch size.
        max_train / max_val / max_test: Sample caps (`None` or `<= 0` uses the entire split file).
        seeded_subsample: If `True` (Option 3B), shuffles split lines deterministically
            with `seed` before slicing `[:max_samples]` so `test.txt` covers all 6 CCPD
            challenge subsets proportionally instead of only `ccpd_blur`.
        fit_norm_on_train: If `True`, computes per-channel `(mean, std)` on the training
            crops and applies them to train/val/test. If `False`, uses fixed `(0.5, 0.5, 0.5)`.
        bbox_jitter: Training-only bounding-box perturbation fraction.
        num_workers: PyTorch `DataLoader` worker processes (`4`–`8` recommended on Colab/CUDA).
        seed: Random seed for reproducible shuffling.
        challenge_aug: Apply mild training-only blur & +-5 deg rotation for challenge robustness.

    Returns:
        Tuple `(train_loader, val_loader, test_loader, norm_stats)` where `norm_stats`
        is `{"mean": norm_mean, "std": norm_std}`.
    """
    train_paths = load_split_image_paths(
        root_dir, "train.txt", max_samples=max_train, seeded_subsample=seeded_subsample, seed=seed
    )
    val_paths = load_split_image_paths(
        root_dir, "val.txt", max_samples=max_val, seeded_subsample=seeded_subsample, seed=seed
    )
    test_paths = load_split_image_paths(
        root_dir, "test.txt", max_samples=max_test, seeded_subsample=seeded_subsample, seed=seed
    )

    if fit_norm_on_train:
        norm_mean, norm_std = compute_train_norm_stats(
            train_paths,
            plate_size=plate_size,
            batch_size=batch_size,
            num_workers=num_workers,
        )
    else:
        norm_mean, norm_std = DEFAULT_NORM_MEAN, DEFAULT_NORM_STD

    train_tf, eval_tf = get_plate_transforms(
        plate_size, norm_mean, norm_std, challenge_aug=challenge_aug
    )

    train_ds = PlateCropDataset(
        train_paths, transform=train_tf, is_train=True, bbox_jitter=bbox_jitter
    )
    val_ds = PlateCropDataset(val_paths, transform=eval_tf, is_train=False)
    test_ds = PlateCropDataset(test_paths, transform=eval_tf, is_train=False)

    gen = torch.Generator().manual_seed(seed)
    pin_mem = torch.cuda.is_available()
    keep_workers = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=keep_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=keep_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    norm_stats = {"mean": list(norm_mean), "std": list(norm_std)}
    return train_loader, val_loader, test_loader, norm_stats


# ---------------------------------------------------------------------------
# Custom CNN Architecture (Option 4A: Column-Aware Sequence CNN)
# ---------------------------------------------------------------------------


class ConvBlock(nn.Module):
    """Custom convolutional building block constructed from core PyTorch primitives.

    Applies one or two `(Conv2d -> BatchNorm2d -> ReLU)` layers followed by `MaxPool2d`
    and optional spatial `Dropout2d` regularization.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_convs: int = 1,
        pool_kernel: tuple[int, int] = (2, 2),
        dropout2d: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        curr_in = in_channels
        for _ in range(num_convs):
            layers.extend([
                nn.Conv2d(curr_in, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
            curr_in = out_channels

        layers.append(nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_kernel))
        if dropout2d > 0.0:
            layers.append(nn.Dropout2d(p=dropout2d))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PlateRecognizerCNN(nn.Module):
    """Custom Column-Aware Sequence CNN for 7-character license plate recognition.

    Instead of flattening the entire spatial feature map into one huge dense layer
    (which mixes spatial positions and inflates parameter count), this network:
        1. Extracts hierarchical stroke/character features via 4 custom `ConvBlock`s
           while keeping horizontal resolution high (`W=21`) via asymmetric pooling in
           Block 4.
        2. Pools vertical height to `1` and partitions horizontal width into `7` ordered
           columns (`(B, 256, 1, 7)`) corresponding to left-to-right plate slots `0..6`.
        3. Feeds column `i` into Head `i`, whose output layer size matches the exact
           allowed character vocabulary for that position (`[34, 25, 35, 35, 35, 35, 35]`).
    """

    def __init__(
        self,
        num_classes_per_pos: Sequence[int] = NUM_CLASSES,
        head_hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_positions = len(num_classes_per_pos)
        self.num_classes_per_pos = list(num_classes_per_pos)

        # Hierarchical convolutional feature extractor:
        #   Input:   (B,   3, 48, 168)
        #   Block 1: (B,  32, 24,  84) -> edges, color & contrast transitions
        #   Block 2: (B,  64, 12,  42) -> basic strokes, curves, corners
        #   Block 3: (B, 128,  6,  21) -> character sub-parts & Chinese radicals
        #   Block 4: (B, 256,  3,  21) -> full character context (asymmetric (2, 1) pool)
        self.features = nn.Sequential(
            ConvBlock(3, 32, num_convs=1, pool_kernel=(2, 2), dropout2d=0.0),
            ConvBlock(32, 64, num_convs=1, pool_kernel=(2, 2), dropout2d=0.05),
            ConvBlock(64, 128, num_convs=2, pool_kernel=(2, 2), dropout2d=0.10),
            ConvBlock(128, 256, num_convs=2, pool_kernel=(2, 1), dropout2d=0.10),
        )

        # Column-aware spatial pooling: collapses height (3 -> 1) and partitions width
        # (21 -> 7) into 7 ordered 256-D column representations (3 columns averaged per slot).
        self.column_pool = nn.AdaptiveAvgPool2d((1, self.num_positions))

        # 7 position-specific classification heads:
        #   Head 0 -> 34 Chinese provinces
        #   Head 1 -> 25 city letters (A-Z excl. I, O + placeholder)
        #   Heads 2..6 -> 35 alphanumeric characters each
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(256, head_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout * 0.5),
                nn.Linear(head_hidden_dim, n_classes),
            )
            for n_classes in self.num_classes_per_pos
        ])

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Apply Kaiming normal initialization for ReLU conv/linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Run forward propagation on a batch of cropped plates.

        Args:
            x: FloatTensor of shape `(B, 3, H, W)` (standard `(B, 3, 48, 168)`).

        Returns:
            List of 7 logit tensors `[logits_0, ..., logits_6]` where `logits_i` has
            shape `(B, NUM_CLASSES[i])` — directly compatible with `decode.decode_logits`.
        """
        feat_map = self.features(x)               # (B, 256, 3, 21)
        col_feats = self.column_pool(feat_map)    # (B, 256, 1, 7)
        col_feats = col_feats.squeeze(2)          # (B, 256, 7)

        char_logits = [
            head(col_feats[:, :, pos]) for pos, head in enumerate(self.heads)
        ]
        return char_logits


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for complexity comparison in the report."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


# ---------------------------------------------------------------------------
# Multi-Head Loss & Comprehensive Evaluation Metrics
# ---------------------------------------------------------------------------


def compute_multihead_loss(
    char_logits: Sequence[torch.Tensor],
    target_chars: torch.Tensor,
    criteria: Sequence[nn.Module],
) -> torch.Tensor:
    """Compute mean Cross-Entropy loss across all 7 license plate character positions."""
    losses = [
        criteria[pos](char_logits[pos], target_chars[:, pos])
        for pos in range(len(char_logits))
    ]
    return torch.stack(losses).mean()


def _confusion_matrix_np(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    """Build a `(num_classes, num_classes)` integer confusion matrix using pure NumPy."""
    idx = y_true.astype(np.int64) * num_classes + y_pred.astype(np.int64)
    counts = np.bincount(idx, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def _macro_prf1_from_cm(cm: np.ndarray) -> dict[str, float]:
    """Compute macro-averaged Precision, Recall, and F1 over classes present in `y_true`.

    Why filter to `support > 0`?
        CCPD was collected primarily in Hefei (Anhui), so several rare provinces may have
        zero occurrences in a 1,500-sample subset. Averaging over classes with ground-truth
        support (`support > 0`, `zero_division=0`) avoids penalizing models for classes
        that never appeared in the evaluation split, while still giving equal weight to
        every rare and common class that *does* appear.
    """
    tp = np.diag(cm).astype(np.float64)
    pred_pos = cm.sum(axis=0).astype(np.float64)  # TP + FP
    support = cm.sum(axis=1).astype(np.float64)   # TP + FN

    active = support > 0
    if not np.any(active):
        return {"macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0, "active_classes": 0}

    precision_per_cls = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    recall_per_cls = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision_per_cls + recall_per_cls
    f1_per_cls = np.divide(
        2.0 * precision_per_cls * recall_per_cls,
        denom,
        out=np.zeros_like(tp),
        where=denom > 0,
    )

    return {
        "macro_precision": float(precision_per_cls[active].mean()),
        "macro_recall": float(recall_per_cls[active].mean()),
        "macro_f1": float(f1_per_cls[active].mean()),
        "active_classes": int(active.sum()),
    }


def _top_confusions(
    cm: np.ndarray, vocab: Sequence[str], top_k: int = 8
) -> list[dict[str, object]]:
    """Extract the `top_k` most frequent off-diagonal `(true -> predicted)` confusions."""
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    flat_indices = np.argsort(off_diag.ravel())[::-1]

    confusions: list[dict[str, object]] = []
    n_cls = cm.shape[0]
    for flat_idx in flat_indices:
        count = int(off_diag.ravel()[flat_idx])
        if count <= 0 or len(confusions) >= top_k:
            break
        true_idx, pred_idx = divmod(int(flat_idx), n_cls)
        confusions.append({
            "true_char": vocab[true_idx],
            "pred_char": vocab[pred_idx],
            "count": count,
        })
    return confusions


@torch.no_grad()
def evaluate_recognizer(
    model: nn.Module,
    loader: DataLoader,
    criteria: Sequence[nn.Module],
    device: torch.device,
    detailed: bool = False,
    use_amp: bool = False,
) -> dict[str, object]:
    """Evaluate `PlateRecognizerCNN` on a validation or locked test `DataLoader`.

    Computes:
        - Mean multi-head Cross-Entropy loss
        - Overall character accuracy (across all `7 * N` characters)
        - Exact complete-plate accuracy (`7/7` characters right simultaneously)
        - Near-exact accuracy (`>= 6/7` characters right)
        - Per-position accuracy for each slot `0..6`
        - Average inference latency (`ms_per_plate`)
        - When `detailed=True` (for final test / validation summary):
            * Macro Precision, Macro Recall, Macro F1 (per vocabulary group & overall)
            * Confusion matrices and top confused character pairs
    """
    model.eval()
    amp_enabled = use_amp and (device.type == "cuda")

    total_loss = 0.0
    total_plates = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    for plate_imgs, target_chars in loader:
        plate_imgs = plate_imgs.to(device, non_blocking=True)
        target_chars = target_chars.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            char_logits = model(plate_imgs)
            loss = compute_multihead_loss(char_logits, target_chars, criteria)

        batch_sz = target_chars.size(0)
        total_loss += loss.item() * batch_sz
        total_plates += batch_sz

        # Stack predictions across the 7 heads -> shape (B, 7)
        preds = torch.stack([head.argmax(dim=-1) for head in char_logits], dim=1)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(target_chars.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = max(time.perf_counter() - start_time, 1e-9)

    preds_np = np.concatenate(all_preds, axis=0)      # (N, 7)
    targets_np = np.concatenate(all_targets, axis=0)  # (N, 7)

    correct_matrix = preds_np == targets_np           # (N, 7) boolean
    correct_per_plate = correct_matrix.sum(axis=1)    # (N,) in 0..7

    char_acc = float(correct_matrix.mean())
    plate_acc = float((correct_per_plate == 7).mean())
    plate_6of7_acc = float((correct_per_plate >= 6).mean())
    pos_acc = [float(correct_matrix[:, pos].mean()) for pos in range(7)]

    results: dict[str, object] = {
        "loss": total_loss / max(total_plates, 1),
        "char_accuracy": char_acc,
        "plate_accuracy": plate_acc,
        "plate_6of7_accuracy": plate_6of7_acc,
        "position_accuracies": pos_acc,
        "num_samples": total_plates,
        "ms_per_plate": (elapsed_sec * 1000.0) / max(total_plates, 1),
    }

    if detailed:
        # 1. Position 0: Chinese Provinces (34 classes)
        cm_prov = _confusion_matrix_np(targets_np[:, 0], preds_np[:, 0], len(PROVINCES))
        prf_prov = _macro_prf1_from_cm(cm_prov)

        # 2. Position 1: City Letters (25 classes)
        cm_alpha = _confusion_matrix_np(targets_np[:, 1], preds_np[:, 1], len(ALPHABETS))
        prf_alpha = _macro_prf1_from_cm(cm_alpha)

        # 3. Positions 2-6: Alphanumeric characters pooled across all 5 slots (35 classes)
        cm_ads = _confusion_matrix_np(
            targets_np[:, 2:].ravel(), preds_np[:, 2:].ravel(), len(ADS)
        )
        prf_ads = _macro_prf1_from_cm(cm_ads)

        # 4. Macro-average across all 7 character heads (unweighted mean of per-head macro metrics)
        per_head_prf = [
            _macro_prf1_from_cm(
                _confusion_matrix_np(targets_np[:, pos], preds_np[:, pos], NUM_CLASSES[pos])
            )
            for pos in range(7)
        ]
        overall_macro_precision = float(
            np.mean([m["macro_precision"] for m in per_head_prf])
        )
        overall_macro_recall = float(np.mean([m["macro_recall"] for m in per_head_prf]))
        overall_macro_f1 = float(np.mean([m["macro_f1"] for m in per_head_prf]))

        results.update({
            "macro_precision": overall_macro_precision,
            "macro_recall": overall_macro_recall,
            "macro_f1": overall_macro_f1,
            "province_pos0_metrics": prf_prov,
            "alphabet_pos1_metrics": prf_alpha,
            "alphanumeric_pos2_6_metrics": prf_ads,
            "top_confusions_province": _top_confusions(cm_prov, PROVINCES, top_k=5),
            "top_confusions_alphabet": _top_confusions(cm_alpha, ALPHABETS, top_k=5),
            "top_confusions_alphanumeric": _top_confusions(cm_ads, ADS, top_k=10),
            "confusion_matrices": {
                "province_pos0": cm_prov,
                "alphabet_pos1": cm_alpha,
                "alphanumeric_pos2_6": cm_ads,
            },
        })

    return results


# ---------------------------------------------------------------------------
# Plotting & Artifact Persistence Helpers (For Final Report)
# ---------------------------------------------------------------------------


def save_training_curves(history: Sequence[dict[str, object]], out_path: Path) -> None:
    """Plot and save Training vs. Validation Loss and Accuracy curves across epochs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    train_char_acc = [float(row["train_char_acc"]) * 100.0 for row in history]
    val_char_acc = [float(row["val_char_acc"]) * 100.0 for row in history]
    train_plate_acc = [float(row["train_plate_acc"]) * 100.0 for row in history]
    val_plate_acc = [float(row["val_plate_acc"]) * 100.0 for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Cross-Entropy Loss
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Validation Loss")
    axes[0].set_title("Recognizer Multi-Head Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Right panel: Character Accuracy & Complete-Plate (7/7) Accuracy
    axes[1].plot(epochs, train_char_acc, linestyle="--", marker="o", label="Train Char Acc (%)")
    axes[1].plot(epochs, val_char_acc, linestyle="--", marker="s", label="Val Char Acc (%)")
    axes[1].plot(epochs, train_plate_acc, marker="^", label="Train Full-Plate Acc (%)")
    axes[1].plot(epochs, val_plate_acc, marker="D", label="Val Full-Plate Acc (%)")
    axes[1].set_title("Recognizer Character & Complete-Plate Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0.0, 102.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_alphanumeric_confusion_matrix(cm_ads: np.ndarray, out_path: Path) -> None:
    """Save a row-normalized confusion matrix heatmap for the 34 active `ADS` characters."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclude the trailing unused placeholder 'O' if it has 0 support & 0 predictions
    n_display = len(ADS) - 1 if cm_ads[-1].sum() == 0 and cm_ads[:, -1].sum() == 0 else len(ADS)
    cm_sub = cm_ads[:n_display, :n_display].astype(np.float64)
    labels = ADS[:n_display]

    row_sums = cm_sub.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_sub, row_sums, out=np.zeros_like(cm_sub), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall / Row Proportion")

    ax.set_xticks(np.arange(n_display))
    ax.set_yticks(np.arange(n_display))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Character")
    ax.set_ylabel("True Character")
    ax.set_title("Positions 2-6 Alphanumeric Confusion Matrix (Row-Normalized)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_history_csv(history: Sequence[dict[str, object]], csv_path: Path) -> None:
    """Write epoch-by-epoch training & validation metrics to CSV."""
    if not history:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


# ---------------------------------------------------------------------------
# Training Loop & Checkpoint Management
# ---------------------------------------------------------------------------


def train_recognizer(
    model: PlateRecognizerCNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    norm_stats: dict[str, list[float]],
    plate_size: tuple[int, int] = DEFAULT_PLATE_SIZE,
    num_epochs: int = 20,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
    output_dir: Path = DEFAULT_ARTIFACTS_DIR,
    device: torch.device | None = None,
    use_amp: bool = False,
    log_interval: int = 200,
) -> tuple[Path, list[dict[str, object]]]:
    """Train `PlateRecognizerCNN` and select the best checkpoint strictly on validation accuracy.

    Note on Experimental Integrity:
        `test_loader` is intentionally NOT passed into this function so hyperparameter
        tuning, learning-rate scheduling, and checkpoint selection can never leak test
        set information.

    Returns:
        best_ckpt_path: Path to the saved best validation checkpoint (`best_recognizer.pth`).
        history: List of per-epoch training and validation metric dictionaries.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    amp_enabled = use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / "best_recognizer.pth"

    model = model.to(device)

    # One CrossEntropyLoss per head; slight label smoothing prevents overconfident logits
    # on heavily imbalanced positions (e.g., >90% '皖A' in Hefei parking captures).
    train_criteria = [
        nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        for _ in range(model.num_positions)
    ]
    eval_criteria = [nn.CrossEntropyLoss() for _ in range(model.num_positions)]

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    param_info = count_parameters(model)
    print(
        f"[Recognizer] Device: {device} (AMP: {amp_enabled}) | Plate size: {plate_size} | "
        f"Train/Val samples: {len(train_loader.dataset):,}/{len(val_loader.dataset):,} | "
        f"Trainable params: {param_info['trainable_params']:,}",
        flush=True,
    )
    print(
        f"[Recognizer] Normalization mean={norm_stats['mean']}, std={norm_stats['std']}",
        flush=True,
    )

    best_val_plate_acc = -1.0
    best_val_loss = float("inf")
    history: list[dict[str, object]] = []
    train_start = time.perf_counter()
    num_batches = len(train_loader)

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()

        running_loss = 0.0
        total_samples = 0
        correct_chars = 0
        correct_plates = 0

        for step, (plate_imgs, target_chars) in enumerate(train_loader, start=1):
            plate_imgs = plate_imgs.to(device, non_blocking=True)
            target_chars = target_chars.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                char_logits = model(plate_imgs)
                loss = compute_multihead_loss(char_logits, target_chars, train_criteria)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # Mild gradient clipping guards against occasional noisy crop outliers
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            batch_sz = target_chars.size(0)
            running_loss += loss.item() * batch_sz
            total_samples += batch_sz

            with torch.no_grad():
                preds = torch.stack([h.argmax(dim=-1) for h in char_logits], dim=1)
                matches = preds == target_chars
                correct_chars += int(matches.sum().item())
                correct_plates += int(matches.all(dim=1).sum().item())

            if log_interval > 0 and (step % log_interval == 0 or step == num_batches):
                elapsed = time.perf_counter() - epoch_start
                imgs_per_sec = total_samples / max(elapsed, 1e-6)
                print(
                    f"  Epoch [{epoch:02d}/{num_epochs:02d}] | "
                    f"Batch [{step:04d}/{num_batches:04d}] | "
                    f"Batch Loss: {loss.item():.4f} | "
                    f"Speed: {imgs_per_sec:.0f} img/s",
                    flush=True,
                )

        train_loss = running_loss / max(total_samples, 1)
        train_char_acc = correct_chars / max(total_samples * model.num_positions, 1)
        train_plate_acc = correct_plates / max(total_samples, 1)

        val_metrics = evaluate_recognizer(
            model, val_loader, eval_criteria, device=device, detailed=False, use_amp=amp_enabled
        )
        val_loss = float(val_metrics["loss"])
        val_char_acc = float(val_metrics["char_accuracy"])
        val_plate_acc = float(val_metrics["plate_accuracy"])

        scheduler.step(val_plate_acc)
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_sec = time.perf_counter() - epoch_start

        # Select best model strictly on validation complete-plate accuracy (tie-break: val_loss)
        improved = (val_plate_acc > best_val_plate_acc) or (
            val_plate_acc == best_val_plate_acc and val_loss < best_val_loss
        )
        if improved:
            best_val_plate_acc = val_plate_acc
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "num_classes_per_pos": model.num_classes_per_pos,
                    "plate_size": list(plate_size),
                    "norm_mean": norm_stats["mean"],
                    "norm_std": norm_stats["std"],
                    "val_plate_accuracy": val_plate_acc,
                    "val_char_accuracy": val_char_acc,
                    "val_loss": val_loss,
                    "trainable_params": param_info["trainable_params"],
                },
                best_ckpt_path,
            )

        row: dict[str, object] = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_char_acc": round(train_char_acc, 5),
            "val_char_acc": round(val_char_acc, 5),
            "train_plate_acc": round(train_plate_acc, 5),
            "val_plate_acc": round(val_plate_acc, 5),
            "epoch_seconds": round(epoch_sec, 2),
        }
        history.append(row)

        marker = " *best*" if improved else ""
        print(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] ({epoch_sec:5.1f}s, lr={current_lr:.1e}) | "
            f"Loss: {train_loss:.4f} / {val_loss:.4f} | "
            f"Char Acc: {train_char_acc * 100:5.2f}% / {val_char_acc * 100:5.2f}% | "
            f"Plate Acc: {train_plate_acc * 100:5.2f}% / {val_plate_acc * 100:5.2f}%{marker}",
            flush=True,
        )
        # Update CSV & curves incrementally each epoch so Drive output_dir always has latest progress
        save_history_csv(history, output_dir / "recognizer_history.csv")

    total_train_sec = time.perf_counter() - train_start
    print(
        f"[Recognizer] Training complete in {total_train_sec:.1f}s. "
        f"Best Val Complete-Plate Acc: {best_val_plate_acc * 100:.2f}% -> {best_ckpt_path}",
        flush=True,
    )

    save_history_csv(history, output_dir / "recognizer_history.csv")
    save_training_curves(history, output_dir / "recognizer_curves.png")
    return best_ckpt_path, history


# ---------------------------------------------------------------------------
# Checkpoint Loading & Inference Interface (For pipeline.py and GUI/)
# ---------------------------------------------------------------------------


def load_recognizer_checkpoint(
    checkpoint_path: Path = DEFAULT_ARTIFACTS_DIR / "best_recognizer.pth",
    device: torch.device | None = None,
) -> tuple[PlateRecognizerCNN, dict[str, object]]:
    """Load a trained `PlateRecognizerCNN` and its saved preprocessing metadata."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    num_classes = ckpt.get("num_classes_per_pos", NUM_CLASSES)

    model = PlateRecognizerCNN(num_classes_per_pos=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    meta = {
        "plate_size": tuple(ckpt.get("plate_size", DEFAULT_PLATE_SIZE)),
        "norm_mean": tuple(ckpt.get("norm_mean", DEFAULT_NORM_MEAN)),
        "norm_std": tuple(ckpt.get("norm_std", DEFAULT_NORM_STD)),
        "epoch": ckpt.get("epoch"),
        "val_plate_accuracy": ckpt.get("val_plate_accuracy"),
        "val_char_accuracy": ckpt.get("val_char_accuracy"),
    }
    return model, meta


@torch.no_grad()
def predict_plates(
    model: PlateRecognizerCNN,
    plate_inputs: torch.Tensor | Iterable[Image.Image],
    device: torch.device | None = None,
    plate_size: tuple[int, int] = DEFAULT_PLATE_SIZE,
    norm_mean: Sequence[float] = DEFAULT_NORM_MEAN,
    norm_std: Sequence[float] = DEFAULT_NORM_STD,
) -> dict[str, object]:
    """Run Stage 2 inference on cropped plate PIL images or pre-normalized tensors.

    Designed to be called directly by `cnn/pipeline.py` (after `cnn/locator.py` predicts
    bounding boxes and `crop_plate_region` extracts the plate patches) and by `GUI/`.

    Returns:
        Dictionary containing:
            - `plate_strings` (list[str]): Decoded 7-character strings (e.g. `["皖AG2T56"]`).
            - `pred_indices` (Tensor): Shape `(B, 7)` predicted integer class IDs.
            - `char_confidences` (Tensor): Shape `(B, 7)` softmax probability per slot.
            - `plate_confidences` (Tensor): Shape `(B,)` joint confidence across 7 slots.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    if isinstance(plate_inputs, torch.Tensor):
        batch_tensor = plate_inputs.to(device)
    else:
        _, eval_tf = get_plate_transforms(plate_size, norm_mean, norm_std)
        tensors = [eval_tf(img.convert("RGB")) for img in plate_inputs]
        batch_tensor = torch.stack(tensors, dim=0).to(device)

    char_logits = model(batch_tensor)
    plate_strings = decode_logits(char_logits)

    probs_per_pos = [torch.softmax(head, dim=-1) for head in char_logits]
    max_probs, max_indices = zip(*[p.max(dim=-1) for p in probs_per_pos])

    pred_indices = torch.stack(max_indices, dim=1).cpu()       # (B, 7)
    char_confidences = torch.stack(max_probs, dim=1).cpu()     # (B, 7)
    # Joint plate probability under conditional independence across the 7 heads
    plate_confidences = char_confidences.prod(dim=1)           # (B,)

    return {
        "plate_strings": plate_strings,
        "pred_indices": pred_indices,
        "char_confidences": char_confidences,
        "plate_confidences": plate_confidences,
    }


def evaluate_saved_checkpoint(
    checkpoint_path: Path,
    eval_loader: DataLoader,
    split_name: str = "test",
    output_dir: Path = DEFAULT_ARTIFACTS_DIR,
    device: torch.device | None = None,
    use_amp: bool = False,
) -> dict[str, object]:
    """Run full classification & LPR report metrics on a locked evaluation split."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, meta = load_recognizer_checkpoint(checkpoint_path, device=device)
    criteria = [nn.CrossEntropyLoss() for _ in range(model.num_positions)]
    metrics = evaluate_recognizer(
        model, eval_loader, criteria, device=device, detailed=True, use_amp=use_amp
    )

    ckpt_size_mb = Path(checkpoint_path).stat().st_size / (1024.0 * 1024.0)
    param_info = count_parameters(model)

    # Extract NumPy confusion matrices before serializing summary JSON
    cms = metrics.pop("confusion_matrices")
    save_alphanumeric_confusion_matrix(
        cms["alphanumeric_pos2_6"],
        Path(output_dir) / f"recognizer_{split_name}_confusion_matrix.png",
    )

    summary = {
        "split": split_name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_size_mb": round(ckpt_size_mb, 3),
        **param_info,
        **meta,
        **metrics,
    }

    json_path = Path(output_dir) / f"recognizer_{split_name}_metrics.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== Recognizer Final Evaluation ({split_name.upper()} split) ===")
    print(f"Samples evaluated       : {summary['num_samples']}")
    print(f"Character accuracy      : {float(summary['char_accuracy']) * 100:.2f}%")
    print(f"Complete-plate (7/7) acc: {float(summary['plate_accuracy']) * 100:.2f}%")
    print(f"Near-exact (>=6/7) acc  : {float(summary['plate_6of7_accuracy']) * 100:.2f}%")
    print(
        f"Macro Precision / Recall / F1: "
        f"{float(summary['macro_precision']) * 100:.2f}% / "
        f"{float(summary['macro_recall']) * 100:.2f}% / "
        f"{float(summary['macro_f1']) * 100:.2f}%"
    )
    pos_str = ", ".join(
        f"P{i}:{acc * 100:.1f}%" for i, acc in enumerate(summary["position_accuracies"])
    )
    print(f"Per-position accuracy   : {pos_str}")
    print(
        f"Inference speed         : {float(summary['ms_per_plate']):.2f} ms/plate | "
        f"Model size: {ckpt_size_mb:.2f} MB ({param_info['trainable_params']:,} params)"
    )
    print(f"Saved metrics & matrix  : {json_path}")
    return summary


# ---------------------------------------------------------------------------
# Command-Line Entry Point & Quick Verification
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    default_workers = 4 if (torch.cuda.is_available() and sys.platform != "win32") else 0
    parser = argparse.ArgumentParser(
        description="Train or evaluate the Stage 2 Custom CNN License Plate Recognizer."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-train", type=int, default=DEFAULT_MAX_TRAIN)
    parser.add_argument("--max-val", type=int, default=DEFAULT_MAX_VAL)
    parser.add_argument("--max-test", type=int, default=DEFAULT_MAX_TEST)
    parser.add_argument(
        "--full-splits",
        action="store_true",
        help="Use 100%% of official CCPD splits (100k train / 100k val / 142k test), ignoring --max-* caps.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_workers,
        help="Parallel DataLoader worker processes (default: 4 on Linux/Colab CUDA, 0 on Windows).",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable CUDA Automatic Mixed Precision (FP16) for faster GPU training and evaluation.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=200,
        help="Print live batch loss & throughput every N batches (0 to disable).",
    )
    parser.add_argument(
        "--no-challenge-aug",
        action="store_true",
        help="Disable mild training-only GaussianBlur & +-5 deg rotation augmentations.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fit-norm",
        action="store_true",
        help="Fit per-channel (mean, std) strictly on training crops instead of fixed (0.5, 0.5, 0.5).",
    )
    parser.add_argument(
        "--no-shuffle-splits",
        action="store_true",
        help="Disable Option 3B seeded shuffling before slicing split files.",
    )
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Evaluate the best validation checkpoint on the locked test split after training.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate an existing best_recognizer.pth in --output-dir.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast sanity check on a tiny batch to verify data loading, shapes, and decoding.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    set_seed(args.seed)
    challenge_aug = not args.no_challenge_aug

    if args.smoke_test:
        train_loader, val_loader, _, norm_stats = get_recognizer_dataloaders(
            root_dir=args.data_dir,
            batch_size=8,
            max_train=16,
            max_val=8,
            max_test=8,
            seeded_subsample=not args.no_shuffle_splits,
            fit_norm_on_train=args.fit_norm,
            num_workers=0,
            seed=args.seed,
            challenge_aug=challenge_aug,
        )
        plates, targets = next(iter(train_loader))
        model = PlateRecognizerCNN()
        logits = model(plates)
        pred_strings = decode_logits(logits)
        true_strings = decode_batch(targets)

        print("Plate crop batch shape :", tuple(plates.shape))
        print("Target chars shape     :", tuple(targets.shape))
        print("7 head logit shapes    :", [tuple(h.shape) for h in logits])
        print("Parameter summary      :", count_parameters(model))
        print("Normalization stats    :", norm_stats)
        print("Sample ground-truth[0] :", decode_plate(targets[0]), "<-", targets[0].tolist())
        print("Untrained pred[0]      :", pred_strings[0], "| GT batch[:3]:", true_strings[:3])
        return

    max_train = None if args.full_splits else args.max_train
    max_val = None if args.full_splits else args.max_val
    max_test = None if args.full_splits else args.max_test

    train_loader, val_loader, test_loader, norm_stats = get_recognizer_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        max_train=max_train,
        max_val=max_val,
        max_test=max_test,
        seeded_subsample=not args.no_shuffle_splits,
        fit_norm_on_train=args.fit_norm,
        num_workers=args.num_workers,
        seed=args.seed,
        challenge_aug=challenge_aug,
    )

    best_ckpt = Path(args.output_dir) / "best_recognizer.pth"
    if not args.eval_only:
        model = PlateRecognizerCNN()
        best_ckpt, _ = train_recognizer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            norm_stats=norm_stats,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            output_dir=args.output_dir,
            use_amp=args.amp,
            log_interval=args.log_interval,
        )

    # Always save detailed validation metrics; evaluate locked test set ONLY when explicitly requested
    evaluate_saved_checkpoint(
        best_ckpt,
        val_loader,
        split_name="val",
        output_dir=args.output_dir,
        use_amp=args.amp,
    )
    if args.eval_test:
        evaluate_saved_checkpoint(
            best_ckpt,
            test_loader,
            split_name="test",
            output_dir=args.output_dir,
            use_amp=args.amp,
        )


if __name__ == "__main__":
    main()
