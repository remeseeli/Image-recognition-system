"""Training script for the plate locator.

Trains on a small subset (1000 / 200 / 200) so you can run it on a laptop CPU
in ~6-10 minutes. On a stronger machine later, just raise MAX_TRAIN/VAL/TEST
to 7000 / 1500 / 1500 and NUM_EPOCHS to 20-30.

!!!SEED = 42

Márton Magyar
"""

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import random
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader

# Add the repo root to sys.path so Python can find dataset.py and the cnn/ package
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset import get_dataloaders
from cnn.locator import PlateLocator
from cnn.utils import compute_iou



# Hyperparameters, optimized for Google Colab GPU (split is set to None since this script uses the full dataset)
MAX_TRAIN = None      # number of training images (~32 batches per epoch)
MAX_VAL   = None      # number of validation images
MAX_TEST  = None      # number of test images

NUM_EPOCHS    = 15    # how many full passes through the training images
BATCH_SIZE    = 128    # how many images the model looks at per weight update
LEARNING_RATE = 1e-3  # step size for weight updates (0.001 is standard for Adam)
DROPOUT       = 0.1   # dropout rate passed into PlateLocator
SEED          = 42    # fixes randomness so runs are reproducible


# Loss function
def bbox_loss(pred_boxes, target_boxes):
    """Score how wrong the predicted boxes are (the lower is better)."""
    # SmoothL1 measures coordinate error on [x1, y1, x2, y2]
    smooth_l1 = F.smooth_l1_loss(pred_boxes, target_boxes)
    # (1 - IoU) directly rewards higher box overlap
    iou_loss = 1.0 - compute_iou(pred_boxes, target_boxes).mean()
    return smooth_l1 + 1.0 * iou_loss


# 3. Evaluation loop for validation and test
def evaluate(model, loader, device):
    """Measure Loss, Mean IoU, and % of boxes with IoU >= 0.5 without updating weights."""
    model.eval()  # switch to evaluation mode (turns Dropout OFF)
    total_loss = 0.0
    total_iou = 0.0
    hits_50 = 0
    n_samples = 0

    with torch.no_grad():  # disable gradient tracking -> faster and uses less RAM
        for images, target_bboxes, _ in loader:  # '_' ignores target_chars
            images = images.to(device)
            target_bboxes = target_bboxes.to(device)

            pred_bboxes = model(images)
            loss = bbox_loss(pred_bboxes, target_bboxes)
            ious = compute_iou(pred_bboxes, target_bboxes)

            bs = images.size(0)
            total_loss += loss.item() * bs
            total_iou += ious.sum().item()
            hits_50 += (ious >= 0.5).sum().item()
            n_samples += bs

    return {
        "loss": total_loss / n_samples,
        "mean_iou": total_iou / n_samples,
        "acc_iou50": hits_50 / n_samples,
    }


# Main training script
def main():
    # Set seed and pick GPU if available, otherwise CPU
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Split: {MAX_TRAIN}/{MAX_VAL}/{MAX_TEST} | Epochs: {NUM_EPOCHS}")

    # Load the dataset splits from dataset.py
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE,
        max_train=MAX_TRAIN,
        max_val=MAX_VAL,
        max_test=MAX_TEST,
        seed=SEED,
    )

    # Speeds up image loading on Google Colab GPU (num_workers=4: 4 CPU threads for loading images in parallel)
    if device.type == "cuda":
      gen = torch.Generator().manual_seed(SEED)
      train_loader = DataLoader(
          train_loader.dataset, batch_size=BATCH_SIZE, shuffle=True,
          generator=gen, num_workers=4, pin_memory=True, persistent_workers=True
      )
      val_loader = DataLoader(
          val_loader.dataset, batch_size=BATCH_SIZE, shuffle=False,
          num_workers=4, pin_memory=True, persistent_workers=True
      )
      test_loader = DataLoader(
          test_loader.dataset, batch_size=BATCH_SIZE, shuffle=False,
          num_workers=4, pin_memory=True
      )

    # Build the model + Adam optimizer + learning-rate scheduler
    model = PlateLocator(dropout=DROPOUT).to(device)
    # Load the old weights for fine tuning
    #old_weights = Path(__file__).resolve().parent / "locator.pth"
    #model.load_state_dict(torch.load(old_weights, map_location=device, weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4) #It upddates the weights of the model
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    # Save the best practice weights and training logs
    cnn_dir = Path(__file__).resolve().parent
    weights_path = cnn_dir / "locator_full.pth"
    history_path = cnn_dir / "locatorhistory_full.json"

    best_val_iou = -1.0
    history = {"train_loss": [], "val_loss": [], "val_mean_iou": [], "val_acc_iou50": []}
    total_start = time.perf_counter()

    # Training loop (repeat for NUM_EPOCHS)
    for epoch in range(1, NUM_EPOCHS + 1):
        ep_start = time.perf_counter()
        model.train()  # switch to training mode (turns Dropout ON)
        running_loss = 0.0
        n_train = 0

        for step, (images, target_bboxes, _) in enumerate(train_loader, start=1):

            images = images.to(device)
            target_bboxes = target_bboxes.to(device)

            # Randomly blur 35% of training batches so the model handles ccpd_blur test images
            if random.random() < 0.35:
                images = TF.gaussian_blur(images, kernel_size=random.choice([3, 5, 7]))
            
            images = images.to(device)
            target_bboxes = target_bboxes.to(device)
 
            optimizer.zero_grad()                        # 1. Clear old gradients
            pred_bboxes = model(images)                  # 2. Forward pass (guess boxes)
            loss = bbox_loss(pred_bboxes, target_bboxes) # 3. Compute error
            loss.backward()                              # 4. Backpropagation
            optimizer.step()                             # 5. Update weights

            bs = images.size(0)
            running_loss += loss.item() * bs
            n_train += bs

            # Print live progress every 10 batches with their loss for tracking
            if step % 200 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch:02d} | Batch {step:02d}/{len(train_loader)} | "
                    f"Batch Loss: {loss.item():.4f}"
                )

        # Check how well the model performs on validation images
        train_loss = running_loss / n_train
        val = evaluate(model, val_loader, device)
        scheduler.step(val["mean_iou"])  # lower LR if val IoU stops improving

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["val_mean_iou"].append(val["mean_iou"])
        history["val_acc_iou50"].append(val["acc_iou50"])

        ep_sec = time.perf_counter() - ep_start
        print(
            f"==> Epoch {epoch:02d}/{NUM_EPOCHS} done in {ep_sec:.1f}s | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val['loss']:.4f} | "
            f"Val Mean IoU: {val['mean_iou']:.4f} | "
            f"Val IoU>=0.5: {val['acc_iou50'] * 100:.1f}%"
        )

        # Save weights only when validation IoU sets a new personal best
        if val["mean_iou"] > best_val_iou:
            best_val_iou = val["mean_iou"]
            torch.save(model.state_dict(), weights_path)
            print(f"    * Saved new best checkpoint (Val IoU: {best_val_iou:.4f})")

    total_min = (time.perf_counter() - total_start) / 60.0
    print(f"\nTraining finished in {total_min:.1f} min | Best Val Mean IoU: {best_val_iou:.4f}")

    # Save loss & IoU history
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Load the best saved checkpoint and run on the test set
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    t0 = time.perf_counter()
    test = evaluate(model, test_loader, device)
    ms_per_img = ((time.perf_counter() - t0) / len(test_loader.dataset)) * 1000.0

    print(
        f"Test Results -> Loss: {test['loss']:.4f} | "
        f"Mean IoU: {test['mean_iou']:.4f} | "
        f"IoU>=0.5: {test['acc_iou50'] * 100:.1f}% | "
        f"Speed: {ms_per_img:.2f} ms/img"
    )


if __name__ == "__main__":
    main()