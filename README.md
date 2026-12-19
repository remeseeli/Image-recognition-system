# Vehicle License Plate Recognition System

A deep learning system for **Chinese Vehicle License Plate Detection and Recognition** built on the **CCPD2019** dataset. The project implements and compares two 100% custom PyTorch architectures trained from scratch on the exact same dataset splits:

1. **Two-Stage Base CNN (`cnn/`)** — dedicated bounding-box locator (`PlateLocator`) + full-resolution plate cropper + column-aware character recognizer (`PlateRecognizerCNN`) combined in `LPRPipeline`.
2. **End-to-End CNN + MLP (`cnn_mlp/`)** — single unified network (`CNNMLPNet`) combining a shared CNN backbone, bounding-box regression head, `roi_align` plate feature extraction, a 2-layer MLP neck, and 7 character classification heads.

An interactive **Streamlit GUI** (`GUI/app.py`) supporting live switching between both models and an automated **GitHub Actions Windows executable build** are included for easy demonstration.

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

> **Note:** For GPU training, install the CUDA-enabled PyTorch build matching your system from [pytorch.org](https://pytorch.org/get-started/locally/). For inference or running the GUI, CPU-only PyTorch is sufficient, and downloading the dataset is **not** required to run the GUI because trained weights for both models are included in the repository.

---

## Dataset (CCPD2019)

This project uses the **Chinese City Parking Dataset (CCPD2019)** ([detectRecog/CCPD](https://github.com/detectRecog/CCPD)), where every image filename encodes the ground-truth bounding box and all 7 license plate character indices.

> **Step-by-Step Dataset Guide:** See [**Dataset_Setup_Guide.pdf**](Dataset_Setup_Guide.pdf) for complete instructions on downloading, extracting, organizing, and verifying CCPD2019 (including local setup and Google Colab setup).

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
├── dataset.py                              # Shared CCPD2019 Dataset & DataLoaders
├── decode.py                               # Shared license plate vocabularies & decoders
├── requirements.txt                        # Python dependencies
├── Dataset_Setup_Guide.pdf                 # Standalone dataset download & setup guide
├── cnn/                                    # Two-stage Base CNN pipeline
│   ├── locator.py                          # Stage 1: PlateLocator CNN (2,046,404 params)
│   ├── train_locator.py                    # Stage 1 locator training script
│   ├── locator.pth                         # Trained Stage 1 locator weights
│   ├── recognizer.py                       # Stage 2: PlateRecognizerCNN (1,387,402 params)
│   ├── recognizer.pth                      # Trained Stage 2 recognizer weights
│   ├── pipeline.py                         # Combined two-stage inference & evaluation pipeline
│   ├── utils.py                            # Shared IoU & helper utilities
│   ├── locator_training_histories/         # Locator training history JSON files
│   └── done_recognizer_model/              # Recognizer metrics, curves & confusion matrices
├── cnn_mlp/                                # End-to-end CNN + MLP model
│   ├── model.py                            # CNNMLPNet with RoIAlign + MLP neck (3,541,774 params)
│   ├── train.py                            # Training & fine-tuning script (CUDA AMP + CPU)
│   └── outputs/
│       ├── best_model.pth                  # Trained checkpoint (384x384, fine-tuned Epoch 9)
│       ├── history.json                    # Per-epoch training & validation metrics
│       └── training_curves.png             # Loss, accuracy, and IoU plots
├── GUI/
│   ├── app.py                              # Streamlit interactive demo (both models)
│   └── launcher.py                         # Entry point for PyInstaller executable packaging
└── .github/workflows/
    └── build-gui.yml                       # GitHub Actions workflow to build Windows .exe bundle
```

---

## Model Architectures

Both models are built strictly from core PyTorch layers (`Conv2d`, `BatchNorm2d`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Linear`, `Dropout`, etc.) with zero pretrained weights.

### 1. Two-Stage Base CNN (`cnn/`)
- **Stage 1 — `PlateLocator` (`cnn/locator.py`, 2,046,404 params):** 5 convolutional downsampling blocks (`256×256 → 8×8`), `1×1` channel compression, and fully connected regressor (`4096 → 256 → 4`) with `Sigmoid` output predicting normalized `[x1, y1, x2, y2]` coordinates in `[0, 1]`.
- **Stage 2 — `PlateRecognizerCNN` (`cnn/recognizer.py`, 1,387,402 params):** `LPRPipeline` crops the detected plate from the original full-resolution image (with 4% padding), resizes it to `48×168`, extracts features through 4 convolutional blocks (with asymmetric `(2, 1)` pooling to preserve horizontal character separation), pools into 7 ordered columns via `AdaptiveAvgPool2d((1, 7))`, and classifies each position with 7 dedicated heads.
- **Total Combined Parameters:** `3,433,806`

### 2. End-to-End CNN + MLP (`cnn_mlp/`)
- **`CNNMLPNet` (`cnn_mlp/model.py`, 3,541,774 params):**
  - **Shared CNN Stem:** Stride-4 feature extractor (`3 → 32 → 64` channels) producing a high-resolution feature map (`96×96` at `384×384` input).
  - **Localization Branch:** Deeper conv blocks (`64 → 128 → 256`), `AdaptiveAvgPool2d((4, 4))`, and bounding-box regression head with `Sigmoid` output.
  - **Plate RoI Extraction:** `torchvision.ops.roi_align` crops and pools the predicted plate region (or jittered ground-truth box via teacher forcing during training) from the high-resolution stem feature map into a `4×14` plate strip.
  - **MLP Neck & Classification Heads:** Plate conv + vertical pooling (`128 × 2 × 14 = 3,584` features) → 2-layer MLP (`3584 → 512 → 256` with `BatchNorm1d` and `Dropout(0.3)`) → 7 position-specific linear heads (`34, 25, 35, 35, 35, 35, 35`).

---

## Training & Evaluation

### End-to-End CNN + MLP (`cnn_mlp/train.py`)

Quick CPU smoke test (small seeded subset):
```bash
python -m cnn_mlp.train --epochs 5 --batch-size 16 --max-train 500 --max-val 150 --num-workers 0
```

Full official CCPD2019 training on GPU (e.g., Google Colab):
```bash
python -m cnn_mlp.train --full-splits --img-size 384 --epochs 25 --batch-size 128 --num-workers 8 --seed 42
```

Cosine annealing fine-tuning with GIoU loss, RoI box jitter, and accuracy/IoU-weighted checkpoint selection (used to produce the final `cnn_mlp/outputs/best_model.pth`):
```bash
python -m cnn_mlp.train --resume cnn_mlp/outputs/best_model.pth --full-splits --img-size 384 --epochs 10 --batch-size 128 --lr 0.0001 --min-lr 0.00001 --scheduler cosine --giou-weight 0.5 --box-jitter 0.05 --select-by score --num-workers 8 --seed 42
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

Combined Two-Stage Pipeline evaluation (100 seeded validation images):
```bash
python -m cnn.pipeline
```

---

## Results & Training Curves

### Validation Performance Summary (`val.txt`, 99,996 images)

| Model | Input Resolution | Parameters | Val Mean IoU | Val Char Accuracy | Val Full-Plate Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **End-to-End CNN + MLP (`CNNMLPNet`)** | `384 × 384` | `3,541,774` | `80.59%` | `97.87%` | `93.83%` |
| **Two-Stage Base CNN (`cnn/`)**\* | `256 × 256` + `48 × 168` | `3,433,806` | `85.91%` | `99.95%`\* | `99.65%`\* |

*\*Notes:*
- *`CNNMLPNet` metrics are end-to-end validation results (using predicted bounding boxes) from the fine-tuned Epoch 9 checkpoint trained on the full official CCPD2019 training split (`100,000` train / `99,996` val images).*
- *Two-Stage Base CNN metrics report each stage's best validation checkpoint (`PlateLocator` Epoch 15: `85.91%` Mean IoU; `PlateRecognizerCNN` Epoch 14: `99.95%` char / `99.65%` full-plate accuracy evaluated on ground-truth crops, and `89.92%` char / `59.18%` full-plate accuracy on the challenging `test.txt` split).*

### Training Curves

#### End-to-End CNN + MLP
![CNN + MLP Training Curves](cnn_mlp/outputs/training_curves.png)

#### Two-Stage Base CNN (Stage 2 Recognizer)
![Two-Stage CNN Recognizer Curves](cnn/done_recognizer_model/recognizer_curves.png)

---

## Interactive GUI & Windows Executable

### Run Locally with Streamlit
```bash
streamlit run GUI/app.py
```

The GUI includes three pages:
- **Image Recognition:** Switch live between **CNN-MLP** and **Two-Stage CNN** in the sidebar, upload any vehicle image, and view the detected bounding box, cropped license plate, predicted 7-character plate banner, inference latency, and per-position character confidence bars.
- **Model Comparison:** Side-by-side checkpoint metadata, parameter counts, saved validation metrics, and training curves for both models.
- **About:** Overview of both architectures and loaded checkpoint details.

### Prebuilt Windows Executable (GitHub Actions)
The workflow in [`.github/workflows/build-gui.yml`](.github/workflows/build-gui.yml) automatically builds a standalone Windows bundle (`LicensePlateGUI-windows.zip`) containing Python, CPU-only PyTorch, Streamlit, and the trained weights for **both** models (`cnn_mlp/outputs/best_model.pth`, `cnn/locator.pth`, and `cnn/recognizer.pth`) along with their metrics and training curves.

To run the prebuilt bundle on Windows (no Python installation or dataset required):
1. Download `LicensePlateGUI-windows.zip` from the repository's **Actions** tab (or **Releases** when tagged with `v*`).
2. Extract the archive and double-click `LicensePlateGUI.exe`.
3. The Streamlit web interface opens automatically in your browser.

---

## Team

- **Eeli Remes** — Shared data pipeline (`dataset.py`, `decode.py`), `CNN + MLP` architecture & training (`cnn_mlp/`), GUI integration, executable packaging & repository management
- **Márton Magyar** — Stage 1 `PlateLocator` CNN (`cnn/locator.py`, `cnn/train_locator.py`) & two-stage pipeline (`cnn/pipeline.py`)
- **Bátor Lang** — Stage 2 `PlateRecognizerCNN` (`cnn/recognizer.py`) & two-stage pipeline (`cnn/pipeline.py`)
- **Aarni Viljanen** — Streamlit GUI (`GUI/app.py`), UI design & report coordination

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
