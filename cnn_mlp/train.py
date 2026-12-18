"""Training and validation pipeline for the CNN + MLP license plate model.

Trains CNNMLPNet on CCPD2019 using the shared train/val DataLoaders from
dataset.py (keeping the test set completely untouched for final evaluation).

Outputs saved to `cnn_mlp/outputs/` (configurable via --output-dir):
    - best_model.pth:       Model weights + metadata from the best validation epoch
    - history.json:         Per-epoch train/val losses, IoU, char & plate accuracies
    - training_curves.png:  Train vs. validation loss, accuracy, and IoU plots

Usage:
    python -m cnn_mlp.train
    python -m cnn_mlp.train --epochs 20 --batch-size 32 --lr 0.001

Eeli Remes
"""
import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")  # Headless backend so plots save cleanly without blocking
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision.ops import generalized_box_iou_loss

# Ensure repo root is importable whether run as `python -m cnn_mlp.train`
# or directly as `python cnn_mlp/train.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMG_SIZE,
    DEFAULT_MAX_TEST,
    DEFAULT_MAX_TRAIN,
    DEFAULT_MAX_VAL,
    get_dataloaders,
)
from decode import decode_batch, decode_logits
from cnn_mlp.model import CNNMLPNet, count_parameters

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def compute_batch_iou(pred_bbox, target_bbox):
    """Compute per-sample Intersection over Union (IoU) for normalized boxes.

    Args:
        pred_bbox (Tensor): Shape (B, 4) as [x1, y1, x2, y2] in [0, 1].
        target_bbox (Tensor): Shape (B, 4) as [x1, y1, x2, y2] in [0, 1].

    Returns:
        Tensor: Per-sample IoU values of shape (B,).
    """
    # Ensure corners are ordered even early in training before the model learns x1 < x2
    px1 = torch.minimum(pred_bbox[:, 0], pred_bbox[:, 2])
    py1 = torch.minimum(pred_bbox[:, 1], pred_bbox[:, 3])
    px2 = torch.maximum(pred_bbox[:, 0], pred_bbox[:, 2])
    py2 = torch.maximum(pred_bbox[:, 1], pred_bbox[:, 3])

    tx1, ty1, tx2, ty2 = (
        target_bbox[:, 0],
        target_bbox[:, 1],
        target_bbox[:, 2],
        target_bbox[:, 3],
    )

    inter_x1 = torch.maximum(px1, tx1)
    inter_y1 = torch.maximum(py1, ty1)
    inter_x2 = torch.minimum(px2, tx2)
    inter_y2 = torch.minimum(py2, ty2)

    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    pred_area = (px2 - px1).clamp(min=0.0) * (py2 - py1).clamp(min=0.0)
    target_area = (tx2 - tx1).clamp(min=0.0) * (ty2 - ty1).clamp(min=0.0)
    union_area = pred_area + target_area - inter_area

    return inter_area / (union_area + 1e-6)


def jitter_boxes(boxes, jitter=0.05, eps=1e-3):
    """Apply small random shift/scale jitter to normalized boxes [x1, y1, x2, y2].

    Used ONLY during training teacher-forcing so the RoI-aligned recognition head
    learns to tolerate slightly imperfect predicted boxes at inference time.
    """
    if jitter <= 0.0:
        return boxes

    x1, y1, x2, y2 = boxes.unbind(dim=1)
    w = (x2 - x1).clamp(min=eps)
    h = (y2 - y1).clamp(min=eps)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    # Uniform random shift and scale perturbation in [-jitter, +jitter]
    dx = (torch.rand_like(cx) * 2.0 - 1.0) * jitter * w
    dy = (torch.rand_like(cy) * 2.0 - 1.0) * jitter * h
    sw = 1.0 + (torch.rand_like(w) * 2.0 - 1.0) * jitter
    sh = 1.0 + (torch.rand_like(h) * 2.0 - 1.0) * jitter

    new_w = (w * sw).clamp(min=eps)
    new_h = (h * sh).clamp(min=eps)
    new_x1 = (cx + dx - 0.5 * new_w).clamp(0.0, 1.0 - eps)
    new_y1 = (cy + dy - 0.5 * new_h).clamp(0.0, 1.0 - eps)
    new_x2 = torch.maximum(new_x1 + eps, (new_x1 + new_w).clamp(max=1.0))
    new_y2 = torch.maximum(new_y1 + eps, (new_y1 + new_h).clamp(max=1.0))
    return torch.stack([new_x1, new_y1, new_x2, new_y2], dim=1)


def compute_multitask_loss(
    pred_bbox,
    pred_chars,
    target_bbox,
    target_chars,
    bbox_criterion,
    char_criterion,
    bbox_weight,
    giou_weight=0.0,
):
    """Compute combined localization (SmoothL1 + optional GIoU) + 7-char loss."""
    bbox_loss = bbox_criterion(pred_bbox, target_bbox)
    if giou_weight > 0.0:
        # Order corners in FP32 before GIoU loss to guarantee x1 <= x2, y1 <= y2
        pb = pred_bbox.float()
        ordered_pred = torch.stack(
            [
                torch.minimum(pb[:, 0], pb[:, 2]),
                torch.minimum(pb[:, 1], pb[:, 3]),
                torch.maximum(pb[:, 0], pb[:, 2]),
                torch.maximum(pb[:, 1], pb[:, 3]),
            ],
            dim=1,
        )
        giou_loss = generalized_box_iou_loss(ordered_pred, target_bbox.float(), reduction="mean")
    else:
        giou_loss = pred_bbox.new_zeros(())

    char_loss = sum(
        char_criterion(head_logits, target_chars[:, pos])
        for pos, head_logits in enumerate(pred_chars)
    ) / len(pred_chars)
    total_loss = char_loss + bbox_weight * bbox_loss + giou_weight * giou_loss
    return total_loss, bbox_loss, char_loss


def compute_selection_score(val_metrics, select_by="score"):
    """Compute the scalar validation metric maximized for checkpoint selection."""
    if select_by == "plate_acc":
        return val_metrics["plate_acc"]
    if select_by == "loss":
        return -val_metrics["loss"]
    # Default: accuracy-weighted composite (75% Full-Plate Acc + 25% Mean IoU)
    return 0.75 * val_metrics["plate_acc"] + 0.25 * val_metrics["mean_iou"]


def run_epoch(
    model,
    loader,
    device,
    bbox_criterion,
    char_criterion,
    bbox_weight,
    giou_weight=0.0,
    box_jitter=0.0,
    optimizer=None,
    scaler=None,
    use_amp=False,
):
    """Run one training or validation epoch and return aggregated metrics."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    non_blocking = device.type == "cuda"

    total_samples = 0
    sum_loss = 0.0
    sum_bbox_loss = 0.0
    sum_char_loss = 0.0
    sum_iou = 0.0
    correct_chars = 0
    total_chars = 0
    correct_plates = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, target_bbox, target_chars in loader:
            images = images.to(device, non_blocking=non_blocking)
            target_bbox = target_bbox.to(device, non_blocking=non_blocking)
            target_chars = target_chars.to(device, non_blocking=non_blocking)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                # Teacher-force RoI Align with (optionally jittered) GT boxes during training;
                # use predicted boxes (bbox=None) during validation for true end-to-end metrics
                roi_bbox = jitter_boxes(target_bbox, box_jitter) if is_train else None
                pred_bbox, pred_chars = model(images, bbox=roi_bbox)
                loss, bbox_loss, char_loss = compute_multitask_loss(
                    pred_bbox,
                    pred_chars,
                    target_bbox,
                    target_chars,
                    bbox_criterion,
                    char_criterion,
                    bbox_weight,
                    giou_weight=giou_weight,
                )

            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = images.size(0)
            total_samples += batch_size
            sum_loss += loss.item() * batch_size
            sum_bbox_loss += bbox_loss.item() * batch_size
            sum_char_loss += char_loss.item() * batch_size

            # Localization metric: mean IoU (cast to FP32 to avoid FP16 precision issues)
            sum_iou += compute_batch_iou(pred_bbox.detach().float(), target_bbox).sum().item()

            # Recognition metrics: character accuracy & complete-plate accuracy
            pred_ids = torch.stack(
                [head.argmax(dim=-1) for head in pred_chars], dim=1
            )  # shape: (B, 7)
            char_matches = pred_ids == target_chars
            correct_chars += char_matches.sum().item()
            total_chars += char_matches.numel()
            correct_plates += char_matches.all(dim=1).sum().item()

    return {
        "loss": sum_loss / total_samples,
        "bbox_loss": sum_bbox_loss / total_samples,
        "char_loss": sum_char_loss / total_samples,
        "mean_iou": sum_iou / total_samples,
        "char_acc": correct_chars / total_chars,
        "plate_acc": correct_plates / total_samples,
    }


def save_training_curves(history, save_path):
    """Plot and save train vs. validation loss, character accuracy, and IoU curves."""
    epochs = range(1, len(history["train"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Total Loss
    axes[0].plot(epochs, [m["loss"] for m in history["train"]], label="Train Loss")
    axes[0].plot(epochs, [m["loss"] for m in history["val"]], label="Val Loss")
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Character & Plate Accuracy
    axes[1].plot(epochs, [m["char_acc"] * 100 for m in history["train"]], label="Train Char Acc")
    axes[1].plot(epochs, [m["char_acc"] * 100 for m in history["val"]], label="Val Char Acc")
    axes[1].plot(
        epochs,
        [m["plate_acc"] * 100 for m in history["val"]],
        linestyle="--",
        label="Val Plate Acc",
    )
    axes[1].set_title("Recognition Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 3. Bounding Box Mean IoU
    axes[2].plot(epochs, [m["mean_iou"] for m in history["train"]], label="Train IoU")
    axes[2].plot(epochs, [m["mean_iou"] for m in history["val"]], label="Val IoU")
    axes[2].set_title("Localization Mean IoU")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("IoU")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def preview_val_predictions(model, val_loader, device, num_samples=5):
    """Print a few ground-truth vs. predicted plates from the validation set."""
    model.eval()
    images, _, target_chars = next(iter(val_loader))
    with torch.no_grad():
        _, pred_chars = model(images[:num_samples].to(device))

    gt_plates = decode_batch(target_chars[:num_samples])
    pred_plates = decode_logits(pred_chars)

    print("\nSample validation predictions:")
    for gt, pred in zip(gt_plates, pred_plates):
        print(f"  GT: {gt}  |  Pred: {pred}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train CNN+MLP license plate model")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument(
        "--img-size",
        type=int,
        default=DEFAULT_IMG_SIZE[0],
        help="Square input image resolution (e.g. 256 or 384)",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Adam weight decay")
    parser.add_argument("--dropout", type=float, default=0.3, help="MLP dropout rate")
    parser.add_argument(
        "--bbox-weight",
        type=float,
        default=10.0,
        help="Weight multiplier for bounding-box SmoothL1Loss",
    )
    parser.add_argument(
        "--giou-weight",
        type=float,
        default=0.5,
        help="Weight multiplier for bounding-box Generalized IoU (GIoU) loss (0 to disable)",
    )
    parser.add_argument(
        "--box-jitter",
        type=float,
        default=0.05,
        help="Relative shift/scale jitter applied to GT boxes during training teacher-forcing",
    )
    parser.add_argument(
        "--scheduler",
        choices=["cosine", "plateau"],
        default="cosine",
        help="LR scheduler: cosine (CosineAnnealingLR) or plateau (ReduceLROnPlateau)",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=1e-5,
        help="Minimum learning rate for CosineAnnealingLR",
    )
    parser.add_argument(
        "--select-by",
        choices=["score", "plate_acc", "loss"],
        default="score",
        help="Validation metric for saving best_model.pth: score (0.75*plate_acc + 0.25*iou), plate_acc, or loss",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to an existing checkpoint (.pth) to resume/fine-tune from",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=DEFAULT_MAX_TRAIN,
        help="Max train samples (<= 0 uses full split)",
    )
    parser.add_argument(
        "--max-val",
        type=int,
        default=DEFAULT_MAX_VAL,
        help="Max val samples (<= 0 uses full split)",
    )
    parser.add_argument(
        "--full-splits",
        action="store_true",
        help="Use 100%% of train.txt and val.txt (ignores --max-train / --max-val)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader worker processes (0 for single-process loading)",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision (FP16)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save checkpoints, history, and curves",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # Faster conv kernels for fixed 256x256 inputs

    max_train = None if (args.full_splits or args.max_train <= 0) else args.max_train
    max_val = None if (args.full_splits or args.max_val <= 0) else args.max_val
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load ONLY train and validation splits (test split stays untouched until final eval)
    img_size = (args.img_size, args.img_size)
    train_loader, val_loader, _ = get_dataloaders(
        img_size=img_size,
        batch_size=args.batch_size,
        max_train=max_train,
        max_val=max_val,
        max_test=DEFAULT_MAX_TEST,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        seed=args.seed,
    )

    model = CNNMLPNet(dropout=args.dropout).to(device)
    best_score = float("-inf")
    best_val_loss = float("inf")
    best_epoch = 0

    if args.resume is not None:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        state_dict = (
            resume_ckpt["model_state_dict"]
            if isinstance(resume_ckpt, dict) and "model_state_dict" in resume_ckpt
            else resume_ckpt
        )
        model.load_state_dict(state_dict)
        print(f"Resumed model weights from: {args.resume}")
        if isinstance(resume_ckpt, dict) and "val_metrics" in resume_ckpt:
            prev_val = resume_ckpt["val_metrics"]
            prev_score = compute_selection_score(prev_val, args.select_by)
            print(
                f"  Previous best (epoch {resume_ckpt.get('epoch', '?')}): "
                f"PlateAcc={prev_val.get('plate_acc', 0)*100:.2f}%, "
                f"CharAcc={prev_val.get('char_acc', 0)*100:.2f}%, "
                f"IoU={prev_val.get('mean_iou', 0):.3f}, "
                f"SelectScore={prev_score:.4f}"
            )

    bbox_criterion = nn.SmoothL1Loss()
    char_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.min_lr
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Device: {device} (AMP: {use_amp}, workers: {args.num_workers})")
    print(f"Model: CNNMLPNet ({count_parameters(model):,} trainable parameters)")
    print(
        f"Samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)} "
        f"| img_size={args.img_size}x{args.img_size}, epochs={args.epochs}, "
        f"batch_size={args.batch_size}, lr={args.lr}, scheduler={args.scheduler}, "
        f"giou_weight={args.giou_weight}, box_jitter={args.box_jitter}, select_by={args.select_by}"
    )

    history = {"train": [], "val": [], "lr": [], "epoch_seconds": []}
    best_ckpt_path = args.output_dir / "best_model.pth"
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            bbox_criterion,
            char_criterion,
            args.bbox_weight,
            giou_weight=args.giou_weight,
            box_jitter=args.box_jitter,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            device,
            bbox_criterion,
            char_criterion,
            args.bbox_weight,
            giou_weight=args.giou_weight,
            box_jitter=0.0,
            optimizer=None,
            scaler=None,
            use_amp=use_amp,
        )

        if args.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_metrics["loss"])
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_sec = time.perf_counter() - epoch_start

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        history["lr"].append(current_lr)
        history["epoch_seconds"].append(epoch_sec)

        val_score = compute_selection_score(val_metrics, args.select_by)
        saved_marker = ""
        if val_score > best_score or (
            val_score == best_score and val_metrics["loss"] < best_val_loss
        ):
            best_score = val_score
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "dropout": args.dropout,
                    "val_metrics": val_metrics,
                    "selection_metric": args.select_by,
                    "selection_score": val_score,
                    "hyperparameters": {
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "img_size": args.img_size,
                        "lr": args.lr,
                        "min_lr": args.min_lr,
                        "scheduler": args.scheduler,
                        "weight_decay": args.weight_decay,
                        "bbox_weight": args.bbox_weight,
                        "giou_weight": args.giou_weight,
                        "box_jitter": args.box_jitter,
                        "select_by": args.select_by,
                        "resumed_from": str(args.resume) if args.resume else None,
                        "max_train": max_train,
                        "max_val": max_val,
                        "num_workers": args.num_workers,
                        "use_amp": use_amp,
                        "seed": args.seed,
                    },
                },
                best_ckpt_path,
            )
            saved_marker = " *saved*"

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] ({epoch_sec:.1f}s) | "
            f"LR: {current_lr:.2e} | "
            f"Train Loss: {train_metrics['loss']:.4f} "
            f"(CharAcc: {train_metrics['char_acc']*100:5.1f}%, IoU: {train_metrics['mean_iou']:.3f}) | "
            f"Val Loss: {val_metrics['loss']:.4f} "
            f"(CharAcc: {val_metrics['char_acc']*100:5.1f}%, "
            f"PlateAcc: {val_metrics['plate_acc']*100:5.1f}%, "
            f"IoU: {val_metrics['mean_iou']:.3f}){saved_marker}"
        )

    total_train_sec = time.perf_counter() - train_start
    history["total_training_seconds"] = total_train_sec
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_val_loss
    history["best_selection_metric"] = args.select_by
    history["best_selection_score"] = best_score

    history_path = args.output_dir / "history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    curves_path = args.output_dir / "training_curves.png"
    save_training_curves(history, curves_path)

    print(
        f"\nFinished in {total_train_sec:.1f}s. Best {args.select_by}: {best_score:.4f} "
        f"(Val Loss: {best_val_loss:.4f}, epoch {best_epoch})"
    )
    print(f"Saved checkpoint: {best_ckpt_path}")
    print(f"Saved history:    {history_path}")
    print(f"Saved curves:     {curves_path}")

    # Load best checkpoint and preview a few validation predictions
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    preview_val_predictions(model, val_loader, device, num_samples=5)


if __name__ == "__main__":
    main()
