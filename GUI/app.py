"""Streamlit GUI for the Vehicle License Plate Recognition System.

Loads the trained CNN-MLP checkpoint from `cnn_mlp/outputs/best_model.pth`,
reuses the exact evaluation preprocessing from `dataset.py`, and decodes
predictions with `decode.py`.
"""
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


def render_recognition_page(bundle, load_error):
    st.title("Vehicle License Plate Recognition")
    st.caption(
        "Upload a vehicle image to localize the license plate and recognize all 7 characters."
    )

    if load_error is not None:
        st.error(f"Could not load CNN-MLP checkpoint: {load_error}")
        return

    model, eval_transform, metadata = bundle

    uploaded_file = st.file_uploader(
        "Upload vehicle image",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    if uploaded_file is None:
        st.info("Select a vehicle image above to run license plate recognition.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    file_key = f"{uploaded_file.name}_{uploaded_file.size}"

    # Clear stale results when a different image is uploaded
    if st.session_state.get("last_file_key") != file_key:
        st.session_state["last_file_key"] = file_key
        st.session_state["last_results"] = None

    run_clicked = st.button("Recognize License Plate", type="primary")
    if run_clicked:
        with st.spinner("Running inference..."):
            st.session_state["last_results"] = recognize_image(
                image, model, eval_transform, DEVICE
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
                f"Model input resolution: {metadata['img_size']} x {metadata['img_size']} | "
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


def render_comparison_page(bundle, load_error):
    st.title("Model Comparison")
    st.caption(
        "Compare the custom CNN-MLP model against the base CNN model on the CCPD2019 dataset."
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("CNN-MLP (RoI Align + MLP)")
        if load_error is not None:
            st.error(f"Checkpoint unavailable: {load_error}")
        else:
            _, _, metadata = bundle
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
        st.subheader("Base CNN")
        st.warning("Pending integration")
        st.write(
            "The base CNN model will be connected here once trained on the same CCPD2019 "
            "splits so both models can be compared side by side on the untouched test set."
        )

    if TRAINING_CURVES_PATH.exists():
        st.divider()
        st.subheader("CNN-MLP Training Curves")
        st.image(
            str(TRAINING_CURVES_PATH),
            caption="Training vs. validation loss, character/plate accuracy, and localization IoU",
            use_container_width=True,
        )

    st.divider()
    st.info(
        "Head-to-head test set comparison (Mean IoU, Character Accuracy, Full-Plate Accuracy, "
        "and inference speed) will be populated once both models are evaluated on the shared test split."
    )


def render_info_page(bundle, load_error):
    st.title("About the Project")

    st.subheader("Overview")
    st.write(
        "This application demonstrates an end-to-end vehicle license plate recognition system "
        "trained from scratch on CCPD2019 using custom PyTorch architectures. All preprocessing "
        "and character decoding are shared directly with `dataset.py` and `decode.py`."
    )

    st.divider()

    st.subheader("CNN-MLP Architecture")
    st.markdown(
        """
        - **Shared CNN Stem:** Two convolutional blocks extracting a stride-4 high-resolution feature map.
        - **Localization Branch:** Two deeper convolutional blocks, 4x4 adaptive pooling, and a bounding-box regression head predicting normalized `[x1, y1, x2, y2]` coordinates.
        - **RoI Align Zooming:** Crops and pools the predicted plate region from the high-resolution feature map into a `4 x 14` strip (two horizontal bins per character).
        - **Plate Conv & 2-Layer MLP Neck:** Refines the zoomed plate features and maps them through a `3584 -> 512 -> 256` MLP with BatchNorm and Dropout.
        - **Seven Character Heads & Decoder:** Predicts each plate position independently (province, city letter, and five alphanumeric characters) and decodes logits into text via `decode.py`.
        """
    )

    if load_error is None:
        _, _, metadata = bundle
        st.divider()
        st.subheader("Loaded Checkpoint Details")
        st.markdown(
            f"""
            - **Checkpoint:** `cnn_mlp/outputs/best_model.pth`
            - **Input Resolution:** `{metadata['img_size']} x {metadata['img_size']}` (normalized with mean `0.5`, std `0.5`)
            - **Trainable Parameters:** `{metadata['num_parameters']:,}`
            - **Inference Device:** `{DEVICE}`
            """
        )

    st.divider()
    st.caption("Vehicle License Plate Recognition System | Custom PyTorch CNN-MLP")


def main():
    st.set_page_config(
        page_title="License Plate Recognition System",
        layout="wide",
    )

    bundle = None
    load_error = None
    try:
        bundle = get_cached_model_bundle()
    except Exception as exc:
        load_error = exc

    st.sidebar.title("License Plate Recognition")
    page = st.sidebar.radio(
        "Navigation",
        ["Image Recognition", "Model Comparison", "About"],
    )

    st.sidebar.divider()
    st.sidebar.write("**Active Model:** CNN-MLP")
    st.sidebar.write(f"**Device:** {DEVICE}")
    if bundle is not None:
        _, _, metadata = bundle
        st.sidebar.write(f"**Input Size:** {metadata['img_size']} x {metadata['img_size']}")
        st.sidebar.write(f"**Parameters:** {metadata['num_parameters']:,}")
    else:
        st.sidebar.write("**Status:** Checkpoint not loaded")

    if page == "Image Recognition":
        render_recognition_page(bundle, load_error)
    elif page == "Model Comparison":
        render_comparison_page(bundle, load_error)
    else:
        render_info_page(bundle, load_error)


if __name__ == "__main__":
    main()
