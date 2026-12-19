"""Streamlit GUI for the Vehicle License Plate Recognition System.

Supports both custom PyTorch architectures:
    - CNN-MLP (`cnn_mlp/outputs/best_model.pth`)
    - Two-Stage CNN (`cnn/locator.pth` + `cnn/recognizer.pth`)

Reuses shared preprocessing from `dataset.py` and decoding from `decode.py`.

Aarni Viljanen
"""
import json
import sys
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageDraw

# ============================================================
# PROJECT PATH & IMPORTS
# ============================================================

PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cnn.pipeline import LPRPipeline
from cnn_mlp.model import CNNMLPNet, count_parameters
from dataset import get_transforms
from decode import decode_logits

# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUTS_DIR = PROJECT_ROOT / "cnn_mlp" / "outputs"
CHECKPOINT_PATH = OUTPUTS_DIR / "best_model.pth"
TRAINING_CURVES_PATH = OUTPUTS_DIR / "training_curves.png"
DEFAULT_IMG_SIZE = 384
DEFAULT_DROPOUT = 0.3

CNN_DIR = PROJECT_ROOT / "cnn"
CNN_LOCATOR_PATH = CNN_DIR / "locator.pth"
CNN_RECOGNIZER_PATH = CNN_DIR / "recognizer.pth"
CNN_RECOGNIZER_DIR = CNN_DIR / "done_recognizer_model"
CNN_RECOGNIZER_CURVES_PATH = CNN_RECOGNIZER_DIR / "recognizer_curves.png"
CNN_RECOGNIZER_VAL_METRICS_PATH = CNN_RECOGNIZER_DIR / "recognizer_val_metrics.json"
CNN_LOCATOR_HISTORY_PATH = CNN_DIR / "locator_training_histories" / "locatorhistory_full.json"

MODEL_CNN_MLP = "CNN-MLP"
MODEL_TWO_STAGE_CNN = "Two-Stage CNN"

POSITION_LABELS = (
    "Province",
    "City Letter",
    "Char 3",
    "Char 4",
    "Char 5",
    "Char 6",
    "Char 7",
)


# ============================================================
# MODEL LOADING & INFERENCE HELPERS
# ============================================================


def load_checkpoint_bundle(checkpoint_path=CHECKPOINT_PATH, device=DEVICE):
    """Load CNNMLPNet, its matching eval transform, and checkpoint metadata.

    Reads `img_size` and `dropout` directly from the saved checkpoint so
    inference preprocessing always stays in sync with training.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        hparams = checkpoint.get("hyperparameters", {}) or {}
        val_metrics = checkpoint.get("val_metrics", {}) or {}
        img_size = int(hparams.get("img_size", DEFAULT_IMG_SIZE))
        dropout = float(checkpoint.get("dropout", DEFAULT_DROPOUT))
        epoch = checkpoint.get("epoch")
        total_epochs = hparams.get("epochs")
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        hparams = {}
        val_metrics = {}
        img_size = DEFAULT_IMG_SIZE
        dropout = DEFAULT_DROPOUT
        epoch = None
        total_epochs = None
    else:
        state_dict = checkpoint
        hparams = {}
        val_metrics = {}
        img_size = DEFAULT_IMG_SIZE
        dropout = DEFAULT_DROPOUT
        epoch = None
        total_epochs = None

    model = CNNMLPNet(dropout=dropout)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    _, eval_transform = get_transforms((img_size, img_size))

    metadata = {
        "checkpoint_path": str(checkpoint_path),
        "img_size": img_size,
        "dropout": dropout,
        "num_parameters": count_parameters(model),
        "epoch": epoch,
        "total_epochs": total_epochs,
        "val_metrics": val_metrics,
        "hyperparameters": hparams,
    }
    return model, eval_transform, metadata


@st.cache_resource
def get_cached_model_bundle():
    """Cached wrapper around `load_checkpoint_bundle` for Streamlit."""
    return load_checkpoint_bundle(CHECKPOINT_PATH, DEVICE)


def load_cnn_pipeline_bundle(
    locator_path=CNN_LOCATOR_PATH,
    recognizer_path=CNN_RECOGNIZER_PATH,
    device=DEVICE,
):
    """Load the Two-Stage CNN (`LPRPipeline`) and its saved metadata."""
    locator_path = Path(locator_path)
    recognizer_path = Path(recognizer_path)
    if not locator_path.exists():
        raise FileNotFoundError(f"Locator checkpoint not found: {locator_path}")
    if not recognizer_path.exists():
        raise FileNotFoundError(f"Recognizer checkpoint not found: {recognizer_path}")

    pipeline = LPRPipeline(
        locator_path=locator_path,
        recognizer_path=recognizer_path,
        device=device,
    )

    locator_params = sum(p.numel() for p in pipeline.locator.parameters() if p.requires_grad)
    recognizer_params = sum(p.numel() for p in pipeline.recognizer.parameters() if p.requires_grad)

    val_metrics = {}
    if CNN_LOCATOR_HISTORY_PATH.exists():
        try:
            with open(CNN_LOCATOR_HISTORY_PATH, "r", encoding="utf-8") as f:
                loc_hist = json.load(f)
            ious = loc_hist.get("val_mean_iou") or []
            if ious:
                val_metrics["mean_iou"] = max(ious)
                val_metrics["locator_best_epoch"] = ious.index(max(ious)) + 1
                val_metrics["locator_total_epochs"] = len(ious)
        except Exception:
            pass

    if CNN_RECOGNIZER_VAL_METRICS_PATH.exists():
        try:
            with open(CNN_RECOGNIZER_VAL_METRICS_PATH, "r", encoding="utf-8") as f:
                rec_val = json.load(f)
            if "char_accuracy" in rec_val:
                val_metrics["char_acc"] = float(rec_val["char_accuracy"])
            if "plate_accuracy" in rec_val:
                val_metrics["plate_acc"] = float(rec_val["plate_accuracy"])
        except Exception:
            pass

    if "char_acc" not in val_metrics and pipeline.rec_meta.get("val_char_accuracy") is not None:
        val_metrics["char_acc"] = float(pipeline.rec_meta["val_char_accuracy"])
    if "plate_acc" not in val_metrics and pipeline.rec_meta.get("val_plate_accuracy") is not None:
        val_metrics["plate_acc"] = float(pipeline.rec_meta["val_plate_accuracy"])

    plate_h, plate_w = pipeline.rec_meta.get("plate_size", (48, 168))
    metadata = {
        "locator_path": str(locator_path),
        "recognizer_path": str(recognizer_path),
        "locator_params": locator_params,
        "recognizer_params": recognizer_params,
        "num_parameters": locator_params + recognizer_params,
        "input_resolution": f"256 x 256 / {plate_h} x {plate_w}",
        "recognizer_epoch": pipeline.rec_meta.get("epoch"),
        "val_metrics": val_metrics,
    }
    return pipeline, metadata


@st.cache_resource
def get_cached_cnn_bundle():
    """Cached wrapper around `load_cnn_pipeline_bundle` for Streamlit."""
    return load_cnn_pipeline_bundle(CNN_LOCATOR_PATH, CNN_RECOGNIZER_PATH, DEVICE)


def recognize_image_cnn(image, pipeline):
    """Run Two-Stage CNN (`LPRPipeline`) inference and format output for the GUI."""
    image = image.convert("RGB")
    original_width, original_height = image.size

    start_time = time.perf_counter()
    pred = pipeline.predict(image)
    inference_time = time.perf_counter() - start_time

    raw_x1, raw_y1, raw_x2, raw_y2 = pred["bbox_norm"]
    norm_x1, norm_x2 = min(raw_x1, raw_x2), max(raw_x1, raw_x2)
    norm_y1, norm_y2 = min(raw_y1, raw_y2), max(raw_y1, raw_y2)
    norm_x1 = max(0.0, min(norm_x1, 1.0))
    norm_y1 = max(0.0, min(norm_y1, 1.0))
    norm_x2 = max(0.0, min(norm_x2, 1.0))
    norm_y2 = max(0.0, min(norm_y2, 1.0))

    left, top, right, bottom = pred["bbox_pixels"]
    left = max(0, min(left, original_width - 1))
    top = max(0, min(top, original_height - 1))
    right = max(left + 1, min(right, original_width))
    bottom = max(top + 1, min(bottom, original_height))
    bbox_pixels = (left, top, right, bottom)

    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)
    line_width = max(3, min(original_width, original_height) // 200)
    draw.rectangle(bbox_pixels, outline="#e53935", width=line_width)

    char_confs = pred.get("char_confidences") or [pred["plate_confidence"]] * len(pred["plate_text"])

    return {
        "plate_text": pred["plate_text"],
        "confidence": sum(char_confs) / len(char_confs),
        "character_confidences": char_confs,
        "inference_time": inference_time,
        "bbox": bbox_pixels,
        "bbox_norm": (norm_x1, norm_y1, norm_x2, norm_y2),
        "plate_crop": pred["plate_crop"],
        "annotated_image": annotated_image,
    }


def recognize_image(image, model, eval_transform, device=DEVICE):
    """Run license plate localization and character recognition on a PIL image."""
    image = image.convert("RGB")
    original_width, original_height = image.size

    input_tensor = eval_transform(image).unsqueeze(0).to(device)

    start_time = time.perf_counter()
    with torch.inference_mode():
        pred_bbox, pred_chars = model(input_tensor)
        plate_text = decode_logits(pred_chars)[0]
        character_confidences = [
            torch.softmax(logits, dim=1).max(dim=1).values.item()
            for logits in pred_chars
        ]
    inference_time = time.perf_counter() - start_time

    # Order predicted box corners before converting to pixel coordinates
    raw_x1, raw_y1, raw_x2, raw_y2 = pred_bbox[0].detach().cpu().tolist()
    norm_x1, norm_x2 = min(raw_x1, raw_x2), max(raw_x1, raw_x2)
    norm_y1, norm_y2 = min(raw_y1, raw_y2), max(raw_y1, raw_y2)

    norm_x1 = max(0.0, min(norm_x1, 1.0))
    norm_y1 = max(0.0, min(norm_y1, 1.0))
    norm_x2 = max(0.0, min(norm_x2, 1.0))
    norm_y2 = max(0.0, min(norm_y2, 1.0))

    left = int(round(norm_x1 * original_width))
    top = int(round(norm_y1 * original_height))
    right = int(round(norm_x2 * original_width))
    bottom = int(round(norm_y2 * original_height))

    # Clamp to valid non-empty crop bounds
    left = max(0, min(left, original_width - 1))
    top = max(0, min(top, original_height - 1))
    right = max(left + 1, min(right, original_width))
    bottom = max(top + 1, min(bottom, original_height))
    bbox_pixels = (left, top, right, bottom)

    plate_crop = image.crop(bbox_pixels)

    # Draw only a clean bounding box (PIL's default font cannot render Chinese text)
    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)
    line_width = max(3, min(original_width, original_height) // 200)
    draw.rectangle(bbox_pixels, outline="#e53935", width=line_width)

    return {
        "plate_text": plate_text,
        "confidence": sum(character_confidences) / len(character_confidences),
        "character_confidences": character_confidences,
        "inference_time": inference_time,
        "bbox": bbox_pixels,
        "bbox_norm": (norm_x1, norm_y1, norm_x2, norm_y2),
        "plate_crop": plate_crop,
        "annotated_image": annotated_image,
    }


# ============================================================
# STREAMLIT UI
# ============================================================


def render_recognition_page(active_model, mlp_bundle, mlp_error, cnn_bundle, cnn_error):
    st.title("Vehicle License Plate Recognition")
    st.caption(
        f"Active model: **{active_model}** — Upload a vehicle image to localize the license plate and recognize all 7 characters."
    )

    if active_model == MODEL_CNN_MLP:
        if mlp_error is not None:
            st.error(f"Could not load CNN-MLP checkpoint: {mlp_error}")
            return
        model, eval_transform, metadata = mlp_bundle
        res_caption = f"{metadata['img_size']} x {metadata['img_size']}"
    else:
        if cnn_error is not None:
            st.error(f"Could not load Two-Stage CNN checkpoints: {cnn_error}")
            return
        cnn_pipeline, cnn_meta = cnn_bundle
        res_caption = cnn_meta["input_resolution"]

    uploaded_file = st.file_uploader(
        "Upload vehicle image",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    if uploaded_file is None:
        st.info("Select a vehicle image above to run license plate recognition.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    run_key = f"{uploaded_file.name}_{uploaded_file.size}_{active_model}"

    # Clear stale results when a different image or model is selected
    if st.session_state.get("last_file_key") != run_key:
        st.session_state["last_file_key"] = run_key
        st.session_state["last_results"] = None

    run_clicked = st.button("Recognize License Plate", type="primary")
    if run_clicked:
        with st.spinner(f"Running {active_model} inference..."):
            if active_model == MODEL_CNN_MLP:
                st.session_state["last_results"] = recognize_image(
                    image, model, eval_transform, DEVICE
                )
            else:
                st.session_state["last_results"] = recognize_image_cnn(
                    image, cnn_pipeline
                )

    results = st.session_state.get("last_results")

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        if results is not None:
            st.subheader("Detected License Plate")
            st.image(results["annotated_image"], use_container_width=True)
            with st.expander("Bounding Box Details"):
                st.write(f"Pixel coordinates (left, top, right, bottom): `{results['bbox']}`")
                nx1, ny1, nx2, ny2 = results["bbox_norm"]
                st.write(
                    f"Normalized coordinates: `({nx1:.4f}, {ny1:.4f}, {nx2:.4f}, {ny2:.4f})`"
                )
        else:
            st.subheader("Input Image")
            st.image(image, use_container_width=True)

    with right_col:
        if results is None:
            st.subheader("Recognition Output")
            st.info(
                "Click **Recognize License Plate** to detect the plate and decode its characters."
            )
            st.caption(
                f"Model input resolution: {res_caption} | "
                f"Device: {DEVICE}"
            )
            return

        st.subheader("Recognition Result")
        st.markdown(
            f"""
            <div style="
                background-color: #edf7ed;
                border: 1px solid #c8e6c9;
                padding: 16px 20px;
                border-radius: 8px;
                text-align: center;
                margin-bottom: 12px;
            ">
                <div style="font-size: 2rem; font-weight: 700; color: #1b5e20; letter-spacing: 0.08em;">
                    {results["plate_text"]}
                </div>
                <div style="font-size: 0.85rem; color: #2e7d32; margin-top: 4px;">
                    Recognized License Plate
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.image(
            results["plate_crop"],
            caption="Cropped license plate region",
            use_container_width=True,
        )

        m1, m2 = st.columns(2)
        with m1:
            st.metric("Avg. Character Confidence", f"{results['confidence'] * 100:.2f}%")
        with m2:
            st.metric("Inference Time", f"{results['inference_time'] * 1000:.1f} ms")

        st.subheader("Per-Position Confidence")
        for idx, (char, conf) in enumerate(
            zip(results["plate_text"], results["character_confidences"])
        ):
            pos_label = POSITION_LABELS[idx] if idx < len(POSITION_LABELS) else f"Char {idx + 1}"
            st.write(f"Position {idx + 1} - {pos_label} (`{char}`): **{conf * 100:.1f}%**")
            st.progress(float(min(max(conf, 0.0), 1.0)))


def render_comparison_page(mlp_bundle, mlp_error, cnn_bundle, cnn_error):
    st.title("Model Comparison")
    st.caption(
        "Compare the custom CNN-MLP model against the Two-Stage CNN model on the CCPD2019 dataset."
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("CNN-MLP (RoI Align + MLP)")
        if mlp_error is not None:
            st.error(f"Checkpoint unavailable: {mlp_error}")
        else:
            _, _, metadata = mlp_bundle
            val_metrics = metadata["val_metrics"]
            st.success("Loaded from checkpoint")

            epoch_str = (
                f"{metadata['epoch']} / {metadata['total_epochs']}"
                if metadata["epoch"] is not None and metadata["total_epochs"] is not None
                else str(metadata["epoch"] or "N/A")
            )
            st.markdown(
                f"""
                - **Best Epoch:** {epoch_str}
                - **Input Resolution:** {metadata['img_size']} x {metadata['img_size']}
                - **Trainable Parameters:** {metadata['num_parameters']:,}
                - **MLP Dropout:** {metadata['dropout']}
                """
            )

            if val_metrics:
                st.markdown("**Saved Validation Metrics**")
                v1, v2, v3 = st.columns(3)
                with v1:
                    st.metric("Mean IoU", f"{val_metrics.get('mean_iou', 0.0) * 100:.2f}%")
                with v2:
                    st.metric("Char Acc.", f"{val_metrics.get('char_acc', 0.0) * 100:.2f}%")
                with v3:
                    st.metric("Full-Plate Acc.", f"{val_metrics.get('plate_acc', 0.0) * 100:.2f}%")

    with col2:
        st.subheader("Two-Stage CNN (Locator + Column-Aware CNN)")
        if cnn_error is not None:
            st.error(f"Checkpoints unavailable: {cnn_error}")
        else:
            _, cnn_meta = cnn_bundle
            cnn_val = cnn_meta["val_metrics"]
            st.success("Loaded from checkpoints")

            loc_ep = (
                f"{cnn_val['locator_best_epoch']} / {cnn_val['locator_total_epochs']}"
                if "locator_best_epoch" in cnn_val
                else "N/A"
            )
            rec_ep = str(cnn_meta.get("recognizer_epoch") or "N/A")
            st.markdown(
                f"""
                - **Best Epoch:** Locator {loc_ep}, Recognizer {rec_ep}
                - **Input Resolution:** {cnn_meta['input_resolution']}
                - **Trainable Parameters:** {cnn_meta['num_parameters']:,}
                - **Crop Padding:** 4%
                """
            )

            if cnn_val:
                st.markdown("**Saved Validation Metrics**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    iou_val = cnn_val.get("mean_iou")
                    st.metric("Mean IoU", f"{iou_val * 100:.2f}%" if iou_val is not None else "N/A")
                with c2:
                    char_val = cnn_val.get("char_acc")
                    st.metric("Char Acc.", f"{char_val * 100:.2f}%" if char_val is not None else "N/A")
                with c3:
                    plate_val = cnn_val.get("plate_acc")
                    st.metric("Full-Plate Acc.", f"{plate_val * 100:.2f}%" if plate_val is not None else "N/A")

    curves_available = TRAINING_CURVES_PATH.exists() or CNN_RECOGNIZER_CURVES_PATH.exists()
    if curves_available:
        st.divider()
        st.subheader("Training Curves")
        curve_col1, curve_col2 = st.columns(2, gap="large")
        with curve_col1:
            if TRAINING_CURVES_PATH.exists():
                st.image(
                    str(TRAINING_CURVES_PATH),
                    caption="CNN-MLP: training vs. validation loss, accuracy, and IoU",
                    use_container_width=True,
                )
        with curve_col2:
            if CNN_RECOGNIZER_CURVES_PATH.exists():
                st.image(
                    str(CNN_RECOGNIZER_CURVES_PATH),
                    caption="Two-Stage CNN (Stage 2 Recognizer): loss and accuracy curves",
                    use_container_width=True,
                )

    st.divider()
    st.info(
        "Switch between **CNN-MLP** and **Two-Stage CNN** in the sidebar on the **Image Recognition** "
        "page to test both models live on the same uploaded vehicle image."
    )


def render_info_page(mlp_bundle, mlp_error, cnn_bundle, cnn_error):
    st.title("About the Project")

    st.subheader("Overview")
    st.write(
        "This application demonstrates an end-to-end vehicle license plate recognition system "
        "trained from scratch on CCPD2019 using two custom PyTorch architectures: **CNN-MLP** and "
        "**Two-Stage CNN**. All preprocessing and character decoding are shared via dataset.py and decode.py."
    )

    st.divider()

    st.subheader("Model 1: CNN-MLP Architecture")
    st.markdown(
        """
        - **Shared CNN Stem:** Two convolutional blocks extracting a stride-4 high-resolution feature map.
        - **Localization Branch:** Two deeper convolutional blocks, 4x4 adaptive pooling, and a bounding-box regression head predicting normalized [x1, y1, x2, y2] coordinates.
        - **RoI Align Zooming:** Crops and pools the predicted plate region from the high-resolution feature map into a 4 x 14 strip (two horizontal bins per character).
        - **Plate Conv & 2-Layer MLP Neck:** Refines the zoomed plate features and maps them through a 3584 to 512 to 256 MLP with BatchNorm and Dropout.
        - **Seven Character Heads & Decoder:** Predicts each plate position independently (province, city letter, and five alphanumeric characters) and decodes logits into text via decode.py.
        """
    )

    st.subheader("Model 2: Two-Stage CNN Architecture")
    st.markdown(
        """
        - **Stage 1 (PlateLocator):** 6-layer convolutional backbone (32, 64, 128, 256, 256 channels plus 1x1 compression preserving an 8 x 8 spatial grid) followed by a 4096 to 256 to 4 Sigmoid regression head predicting [x1, y1, x2, y2].
        - **Full-Resolution Plate Cropping (LPRPipeline):** Maps the predicted normalized box back onto the original vehicle image with 4% padding so characters retain sharp stroke detail.
        - **Stage 2 (PlateRecognizerCNN):** Custom Column-Aware Sequence CNN on 48 x 168 crops using asymmetric (2, 1) pooling and AdaptiveAvgPool2d(1, 7) to split the plate into 7 left-to-right column slots, each feeding a position-specific classification head decoded via decode.py.
        """
    )

    st.divider()
    st.subheader("Loaded Checkpoint Details")
    if mlp_error is None:
        _, _, metadata = mlp_bundle
        st.markdown(
            f"""
            **CNN-MLP**
            - **Checkpoint:** cnn_mlp/outputs/best_model.pth
            - **Input Resolution:** {metadata['img_size']} x {metadata['img_size']}
            - **Trainable Parameters:** {metadata['num_parameters']:,}
            """
        )
    if cnn_error is None:
        _, cnn_meta = cnn_bundle
        st.markdown(
            f"""
            **Two-Stage CNN**
            - **Checkpoints:** cnn/locator.pth and cnn/recognizer.pth
            - **Input Resolution:** {cnn_meta['input_resolution']}
            - **Trainable Parameters:** {cnn_meta['num_parameters']:,}
            """
        )
    st.markdown(f"- **Inference Device:** {DEVICE}")

    st.divider()
    st.caption("Vehicle License Plate Recognition System | Custom PyTorch CNN-MLP & Two-Stage CNN")


def main():
    st.set_page_config(
        page_title="License Plate Recognition System",
        layout="wide",
    )

    mlp_bundle, mlp_error = None, None
    try:
        mlp_bundle = get_cached_model_bundle()
    except Exception as exc:
        mlp_error = exc

    cnn_bundle, cnn_error = None, None
    try:
        cnn_bundle = get_cached_cnn_bundle()
    except Exception as exc:
        cnn_error = exc

    st.sidebar.title("License Plate Recognition")
    page = st.sidebar.radio(
        "Navigation",
        ["Image Recognition", "Model Comparison", "About"],
    )

    st.sidebar.divider()
    active_model = st.sidebar.selectbox(
        "Active Model",
        [MODEL_CNN_MLP, MODEL_TWO_STAGE_CNN],
    )
    st.sidebar.write(f"**Device:** {DEVICE}")

    if active_model == MODEL_CNN_MLP:
        if mlp_bundle is not None:
            _, _, metadata = mlp_bundle
            st.sidebar.write(f"**Input Size:** {metadata['img_size']} x {metadata['img_size']}")
            st.sidebar.write(f"**Parameters:** {metadata['num_parameters']:,}")
        else:
            st.sidebar.write("**Status:** Checkpoint not loaded")
    else:
        if cnn_bundle is not None:
            _, cnn_meta = cnn_bundle
            st.sidebar.write(f"**Input Size:** {cnn_meta['input_resolution']}")
            st.sidebar.write(f"**Parameters:** {cnn_meta['num_parameters']:,}")
        else:
            st.sidebar.write("**Status:** Checkpoints not loaded")

    if page == "Image Recognition":
        render_recognition_page(active_model, mlp_bundle, mlp_error, cnn_bundle, cnn_error)
    elif page == "Model Comparison":
        render_comparison_page(mlp_bundle, mlp_error, cnn_bundle, cnn_error)
    else:
        render_info_page(mlp_bundle, mlp_error, cnn_bundle, cnn_error)


if __name__ == "__main__":
    main()
