"""End-to-End Two-Stage CNN License Plate Recognition Pipeline.

Márto nMagyar, Bátor Lang

Stages:
    1 (locator.py)    -> Finds normalized plate box [x1, y1, x2, y2]
    2 (recognizer.py) -> Crops full-res plate and reads all 7 characters
"""

import sys
import time
from pathlib import Path

from PIL import Image
import torch

# Make repo root importable whether running `python cnn/pipeline.py` or `python -m cnn.pipeline`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset import DEFAULT_DATA_DIR, DEFAULT_IMG_SIZE, get_transforms
from decode import decode_plate
from cnn.locator import PlateLocator
from cnn.utils import compute_iou
from cnn.recognizer import (
    crop_plate_region,
    load_recognizer_checkpoint,
    load_split_image_paths,
    parse_ccpd_filename,
    predict_plates,
)

# Change the .pth files if a new training run is ready
CNN_DIR = Path(__file__).resolve().parent
DEFAULT_LOCATOR_CKPT = CNN_DIR / "locator.pth"
DEFAULT_RECOGNIZER_CKPT = CNN_DIR / "recognizer.pth"


class LPRPipeline:
    """Two-stage License Plate Recognition pipeline (Locator + Recognizer)."""

    def __init__(
        self,
        locator_path=DEFAULT_LOCATOR_CKPT,
        recognizer_path=DEFAULT_RECOGNIZER_CKPT,
        pad_ratio=0.04,
        device=None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pad_ratio = pad_ratio

        # Load Stage 1
        self.locator = PlateLocator().to(self.device)
        self.locator.load_state_dict(
            torch.load(locator_path, map_location=self.device, weights_only=True)
        )
        self.locator.eval()
        _, self.locator_tf = get_transforms(DEFAULT_IMG_SIZE)

        # Load Stage 2
        self.recognizer, self.rec_meta = load_recognizer_checkpoint(
            recognizer_path, device=self.device
        )

    @torch.no_grad()
    def predict(self, image_or_path):
        """Run full LPR on a single vehicle image (file path or PIL Image).

        Returns a dict ready for evaluation or GUI/:
            - plate_text (str):       Predicted 7-character string
            - bbox_norm (list[float]): Normalized [x1, y1, x2, y2] in [0, 1]
            - bbox_pixels (list[int]): Pixel [x1, y1, x2, y2] on the original image
            - pred_indices (list[int]): 7 predicted class IDs
            - plate_confidence (float): Overall confidence in [0, 1]
            - plate_crop (PIL.Image):  Cropped plate patch
        """
        if isinstance(image_or_path, (str, Path)):
            with Image.open(image_or_path) as raw_img:
                full_img = raw_img.convert("RGB")
        else:
            full_img = image_or_path.convert("RGB")

        orig_w, orig_h = full_img.size

        # Stage 1 locates the plate on a 256x256 copy
        loc_input = self.locator_tf(full_img).unsqueeze(0).to(self.device)  # (1, 3, 256, 256)
        pred_bbox_tensor = self.locator(loc_input)[0].cpu()                 # (4,)
        bbox_norm = pred_bbox_tensor.tolist()

        # Crop from the original full-resolution image
        plate_crop = crop_plate_region(
            full_img, bbox_norm=bbox_norm, pad_ratio=self.pad_ratio, jitter_ratio=0.0
        )

        # Stage 2 reads the 7 characters from the cropped plate
        rec_out = predict_plates(
            self.recognizer,
            [plate_crop],
            device=self.device,
            plate_size=self.rec_meta["plate_size"],
            norm_mean=self.rec_meta["norm_mean"],
            norm_std=self.rec_meta["norm_std"],
        )

        # Convert normalized box to pixel coordinates for drawing in GUI
        x1, x2 = sorted([bbox_norm[0] * orig_w, bbox_norm[2] * orig_w])
        y1, y2 = sorted([bbox_norm[1] * orig_h, bbox_norm[3] * orig_h])

        return {
            "plate_text": rec_out["plate_strings"][0],
            "bbox_norm": bbox_norm,
            "bbox_pixels": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
            "pred_indices": rec_out["pred_indices"][0].tolist(),
            "plate_confidence": float(rec_out["plate_confidences"][0].item()),
            "plate_crop": plate_crop,
            "char_confidences": rec_out["char_confidences"][0].tolist(),
        }


def evaluate_pipeline(pipeline, split_file="val.txt", max_samples=100, seeded_subsample=True, seed=42):
    """Evaluate the combined Stage 1 + Stage 2 pipeline end-to-end."""
    image_paths = load_split_image_paths(
        DEFAULT_DATA_DIR, split_file, max_samples=max_samples,
        seeded_subsample=seeded_subsample, seed=seed
    )

    total_iou = 0.0
    iou_50_hits = 0
    correct_chars = 0
    exact_plates = 0
    near_exact_plates = 0

    t0 = time.perf_counter()

    for idx, img_path in enumerate(image_paths, start=1):
        with Image.open(img_path) as raw_img:
            full_img = raw_img.convert("RGB")
            true_bbox, true_chars = parse_ccpd_filename(img_path, full_img.size)

        result = pipeline.predict(full_img)

        # Stage 1 metric (IoU)
        iou = compute_iou(
            torch.tensor([result["bbox_norm"]], dtype=torch.float32),
            torch.tensor([true_bbox], dtype=torch.float32),
        ).item()
        total_iou += iou
        if iou >= 0.5:
            iou_50_hits += 1

        # End-to-end Stage 2 metrics (character & full-plate accuracy using predicted box!)
        matches = sum(p == t for p, t in zip(result["pred_indices"], true_chars))
        correct_chars += matches
        if matches == 7:
            exact_plates += 1
        if matches >= 6:
            near_exact_plates += 1

        # Print first 5 sample predictions so you can inspect them visually
        if idx <= 5:
            true_text = decode_plate(true_chars)
            print(
                f"  Sample {idx}: True={true_text} | Pred={result['plate_text']} | "
                f"IoU={iou:.3f} | Conf={result['plate_confidence']:.2f}"
            )

    elapsed = time.perf_counter() - t0
    n = len(image_paths)

    print(f"\n=== End-to-End Pipeline Results ({split_file}, {n} images) ===")
    print(f"Stage 1 Mean IoU        : {total_iou / n:.4f}")
    print(f"Stage 1 IoU >= 0.5      : {iou_50_hits / n * 100:.2f}%")
    print(f"End-to-End Char Acc     : {correct_chars / (n * 7) * 100:.2f}%")
    print(f"End-to-End Plate (7/7)  : {exact_plates / n * 100:.2f}%")
    print(f"End-to-End Near (>=6/7) : {near_exact_plates / n * 100:.2f}%")
    print(f"Total Speed             : {elapsed / n * 1000:.2f} ms/image")


if __name__ == "__main__":
    pipe = LPRPipeline()
    # Quick end-to-end check on 100 validation images (~4-5 seconds on CPU)
    evaluate_pipeline(pipe, split_file="val.txt", max_samples=100)