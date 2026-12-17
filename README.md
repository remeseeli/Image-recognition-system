# Vehicle License Plate Recognition System

A deep learning system for **Chinese Vehicle License Plate Detection and Recognition** built on the **CCPD2019** dataset. The project implements and compares two 100% custom PyTorch architectures on the exact same dataset splits:

1. **Two-Stage Base CNN (`cnn/`)** — dedicated bounding-box locator (`PlateLocator`) + cropped-plate column-aware character recognizer (`PlateRecognizerCNN`).
2. **End-to-End CNN + MLP (`cnn_mlp/`)** — single unified network (`CNNMLPNet`) combining a shared CNN backbone, bounding-box regression head, `roi_align` plate feature extraction, a 2-layer MLP neck, and 7 character classification heads.

A **Streamlit GUI** (`GUI/app.py`) and an automated **GitHub Actions Windows executable build** are included for easy demonstration.

---


## Setup & Installation

Python **3.11+** is recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

> **Note:** For GPU training, install the CUDA-enabled PyTorch build matching your system from [pytorch.org](https://pytorch.org/get-started/locally/). For inference or the GUI, CPU-only PyTorch is sufficient.

---


## Dataset (CCPD2019)

This project uses the **Chinese City Parking Dataset (CCPD2019)**, where every image filename encodes the ground-truth bounding box and all 7 license plate character indices.

Place the extracted dataset under `DATA/CCPD2019/` with the official split files:

```text
DATA/
└── CCPD2019/
    ├── ccpd_base/
    ├── ccpd_blur/
    ├── ccpd_challenge/
    ├── ccpd_db/
    ├── ccpd_fn/
    ├── ccpd_np/
    ├── ccpd_rotate/
    ├── ccpd_tilt/
    ├── ccpd_weather/
    └── splits/
        ├── train.txt   (100,000 images)
        ├── val.txt     (99,996 images)
        └── test.txt    (141,982 images)
```

Both models share the same data loading, preprocessing, and character decoding utilities:
- [`dataset.py`](dataset.py): `CCPDDataset`, `get_transforms()`, and `get_dataloaders()` with deterministic seeded subsampling (`seed=42`) and training-only data augmentation.
- [`decode.py`](decode.py): Official CCPD2019 vocabularies (`34` provinces, `25` city letters, `35` alphanumeric characters) and helper functions (`decode_plate`, `decode_batch`, `decode_logits`).

---

## Repository Structure

```text
Image-recognition-system/
├── dataset.py                      # Shared CCPD2019 Dataset & DataLoaders
├── decode.py                       # Shared license plate character vocabularies & decoders
├── requirements.txt                # Python dependencies
├── cnn/                            # Two-stage Base CNN pipeline
│   ├── locator.py                  # Stage 1: PlateLocator CNN (2.05M params)
│   ├── train_locator.py            # Stage 1 locator training script
│   ├── recognizer.py               # Stage 2: PlateRecognizerCNN (column-aware CNN)
│   ├── pipeline.py                 # Combined two-stage inference pipeline
│   └── utils.py                    # Shared IoU & helper utilities
├── cnn_mlp/                        # End-to-end CNN + MLP model
│   ├── model.py                    # CNNMLPNet with RoIAlign + MLP neck (3.54M params)
│   ├── train.py                    # Training loop (CUDA AMP + CPU support)
│   └── outputs/
│       ├── best_model.pth          # Trained checkpoint (384x384, full splits)
│       ├── history.json            # Per-epoch training & validation metrics
│       └── training_curves.png     # Loss, accuracy, and IoU plots
├── GUI/
│   ├── app.py                      # Streamlit interactive demo application
│   └── launcher.py                 # Entry point for PyInstaller executable packaging
└── .github/workflows/
    └── build-gui.yml               # GitHub Actions workflow to build Windows .exe bundle
```

---

## Model Architectures

Both models are built strictly from core PyTorch layers (`Conv2d`, `BatchNorm2d`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Linear`, `Dropout`, etc.) with zero pretrained weights.

### 1. Two-Stage Base CNN (`cnn/`)
- **Stage 1 — `PlateLocator` (`cnn/locator.py`, ~2.05M params):** 5 convolutional downsampling blocks (`256×256 → 8×8`), `1×1` channel compression, and fully connected regressor predicting normalized `[x1, y1, x2, y2]` coordinates in `[0, 1]`.
- **Stage 2 — `PlateRecognizerCNN` (`cnn/recognizer.py`):** Crops the detected plate from the original image, resizes it to `48×168`, extracts features through 4 convolutional blocks (with asymmetric `(2, 1)` pooling to preserve horizontal character separation), pools into 7 ordered columns via `AdaptiveAvgPool2d((1, 7))`, and classifies each position with 7 dedicated heads.

### 2. End-to-End CNN + MLP (`cnn_mlp/`)
- **`CNNMLPNet` (`cnn_mlp/model.py`, 3,541,774 params):**
  - **Shared CNN Stem:** Stride-4 feature extractor (`3 → 32 → 64` channels) producing a high-resolution feature map (`96×96` at `384×384` input).
  - **Localization Branch:** Deeper conv blocks (`64 → 128 → 256`), `AdaptiveAvgPool2d((4, 4))`, and bounding-box regression head with `Sigmoid` output.
  - **Plate RoI Extraction:** `torchvision.ops.roi_align` crops and pools the predicted plate region (or ground-truth box via teacher forcing during training) from the high-resolution stem feature map into a `4×14` plate strip.
  - **MLP Neck & Classification Heads:** Plate conv + vertical pooling (`128 × 2 × 14 = 3,584` features) → 2-layer MLP (`3584 → 512 → 256` with `BatchNorm1d` and `Dropout(0.3)`) → 7 position-specific linear heads (`34, 25, 35, 35, 35, 35, 35`).

---

## Training

### CNN + MLP (`cnn_mlp/train.py`)

Quick CPU smoke test (small seeded subset):
```bash
python -m cnn_mlp.train --epochs 5 --batch-size 16 --max-train 500 --max-val 150 --num-workers 0
```

Full official CCPD2019 splits on GPU (e.g., Google Colab):
```bash
python -m cnn_mlp.train --full-splits --img-size 384 --epochs 25 --batch-size 128 --num-workers 8 --seed 42
```

### Two-Stage Base CNN (`cnn/`)

Stage 1 (Locator):
```bash
python -m cnn.train_locator
```

Stage 2 (Recognizer — quick smoke test / full GPU run):
```bash
# Quick smoke test
python -m cnn.recognizer --smoke-test

# Full official splits on GPU
python -m cnn.recognizer --full-splits --epochs 15 --batch-size 256 --num-workers 8 --amp --eval-test
```

---

## Results & Training Curves

### Validation Performance Summary

| Model | Input Resolution | Parameters | Val Mean IoU | Val Char Accuracy | Val Full-Plate Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN + MLP (`CNNMLPNet`)** | `384 × 384` | `3,541,774` | `76.42%` | `95.55%` | `88.32%` |
| **Two-Stage Base CNN (`cnn/`)** | `256 × 256` + `48 × 168` | *TBD (combined)* | *Pending final eval* | *Pending final eval* | *Pending final eval* |

*`CNNMLPNet` metrics are from the best validation checkpoint (Epoch 19) trained on the full official CCPD2019 training split (`100,000` train / `99,996` val images).*

### CNN + MLP Training Curves

![CNN + MLP Training Curves](cnn_mlp/outputs/training_curves.png)

---

## Interactive GUI & Windows Executable

### Run Locally with Streamlit
```bash
streamlit run GUI/app.py
```

The app allows uploading any vehicle image, runs license plate localization and 7-character recognition, displays the bounding box and cropped plate side by side, shows per-character confidence scores, and presents model metadata and training curves.

### Prebuilt Windows Executable (GitHub Actions)
The workflow in [`.github/workflows/build-gui.yml`](.github/workflows/build-gui.yml) automatically builds a standalone Windows bundle (`LicensePlateGUI-windows.zip`) containing Python, CPU-only PyTorch, Streamlit, and the trained weights (`cnn_mlp/outputs/best_model.pth`).

To run the prebuilt bundle on Windows (no Python installation required):
1. Download `LicensePlateGUI-windows.zip` from the repository's **Actions** tab (or **Releases** when tagged with `v*`).
2. Extract the archive and double-click `LicensePlateGUI.exe`.
3. The Streamlit web interface opens automatically in your browser.

---

## Team

- **Eeli Remes** — Shared data pipeline (`dataset.py`, `decode.py`), `CNN + MLP` architecture & training (`cnn_mlp/`), GUI integration, executable packaging & managing repository
- **Márton Magyar** — Stage 1 `PlateLocator` CNN (`cnn/locator.py`, `cnn/train_locator.py`) & two-stage pipeline (`cnn/pipeline.py`)
- **Bátor Lang** — Stage 2 `PlateRecognizerCNN` (`cnn/recognizer.py`) & two-stage pipeline (`cnn/pipeline.py`)
- **Aarni Viljanen** — Streamlit GUI (`GUI/app.py`) , design + report coordination

---

## Acknowledgements

This project uses the **CCPD (Chinese City Parking Dataset)** created by Zhenbo Xu et al. As requested by the dataset authors ([detectRecog/CCPD](https://github.com/detectRecog/CCPD)), please cite their ECCV 2018 paper when using the dataset:

> Zhenbo Xu, Wei Yang, Ajin Meng, Nanxue Lu, Huan Huang, Changchun Ying, and Liusheng Huang, *"Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline"*, Proceedings of the European Conference on Computer Vision (ECCV), 2018.

```bibtex
@inproceedings{xu2018towards,
  title={Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline},
  author={Xu, Zhenbo and Yang, Wei and Meng, Ajin and Lu, Nanxue and Huang, Huan and Ying, Changchun and Huang, Liusheng},
  booktitle={Proceedings of the European Conference on Computer Vision (ECCV)},
  pages={255--271},
  year={2018}
}
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
