
import sys
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT MODEL AND DECODER
# ============================================================

from cnn_mlp.model import CNNMLPNet
from decode import decode_logits


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = PROJECT_ROOT / "cnn_mlp" / "outputs" / "best_model.pth"

IMAGE_SIZE = 256

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="License Plate Recognition System",
    layout="wide"
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = CNNMLPNet()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# IMAGE RECOGNITION
# ============================================================

def recognize_image(image, model):

    image = image.convert("RGB")

    original_width, original_height = image.size

    # Preprocess image
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # Model inference
    start_time = time.perf_counter()

    with torch.inference_mode():

        pred_bbox, pred_chars = model(input_tensor)

        # Decode seven character predictions
        plate_text = decode_logits(pred_chars)[0]

        # Calculate character confidence
        character_confidences = [
            torch.softmax(logits, dim=1)
            .max(dim=1)[0]
            .item()
            for logits in pred_chars
        ]

    inference_time = time.perf_counter() - start_time

    # Convert normalized bounding box to original image coordinates
    bbox = pred_bbox[0].detach().cpu().tolist()

    x1, y1, x2, y2 = bbox

    left = int(x1 * original_width)
    top = int(y1 * original_height)
    right = int(x2 * original_width)
    bottom = int(y2 * original_height)

    # Clamp coordinates
    left = max(0, min(left, original_width - 1))
    top = max(0, min(top, original_height - 1))
    right = max(left + 1, min(right, original_width))
    bottom = max(top + 1, min(bottom, original_height))

    bbox_pixels = (left, top, right, bottom)

    # Crop license plate
    plate_crop = image.crop(bbox_pixels)

    # Draw bounding box
    annotated_image = image.copy()

    draw = ImageDraw.Draw(annotated_image)

    draw.rectangle(
        bbox_pixels,
        outline="red",
        width=4
    )

    draw.text(
        (left, max(0, top - 25)),
        plate_text,
        fill="red"
    )

    return {
        "plate_text": plate_text,
        "confidence": sum(character_confidences) / len(character_confidences),
        "character_confidences": character_confidences,
        "inference_time": inference_time,
        "bbox": bbox_pixels,
        "plate_crop": plate_crop,
        "annotated_image": annotated_image
    }


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🚗 License Plate Recognition")

page = st.sidebar.radio(
    "Navigation",
    [
        "Image Recognition",
        "Model Comparison",
        "Information"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Current model:** CNN-MLP")
st.sidebar.write(f"**Device:** {DEVICE}")


# ============================================================
# IMAGE RECOGNITION PAGE
# ============================================================

if page == "Image Recognition":

    st.title("🚘 Vehicle License Plate Recognition")

    st.write(
        "Upload a vehicle image to detect and recognize "
        "its license plate using the CNN-MLP model."
    )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Input image",
            use_container_width=True
        )

        if st.button(
            "Recognize License Plate",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner("Recognizing license plate..."):

                    model = load_model()

                    results = recognize_image(image, model)

                st.success("Recognition completed!")

                st.divider()

                # Recognition result
                st.subheader("Recognition Result")

                st.markdown(
                    f"""
                    <div style="
                        background-color: #e8f5e9;
                        padding: 20px;
                        border-radius: 10px;
                        text-align: center;
                    ">
                        <h2 style="color: #1b5e20;">
                            {results["plate_text"]}
                        </h2>
                        <p style="color: #333;">
                            Recognized License Plate
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write("")

                # Metrics
                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Average Character Confidence",
                        f'{results["confidence"] * 100:.2f}%'
                    )

                with col2:

                    st.metric(
                        "Inference Time",
                        f'{results["inference_time"] * 1000:.2f} ms'
                    )

                st.divider()

                # Detection results
                st.subheader("Detection Results")

                col1, col2 = st.columns(2)

                with col1:

                    st.write("**Detected License Plate**")

                    st.image(
                        results["annotated_image"],
                        use_container_width=True
                    )

                with col2:

                    st.write("**License Plate Crop**")

                    if results["plate_crop"] is not None:

                        st.image(
                            results["plate_crop"],
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "The model did not return a valid bounding box."
                        )

                st.divider()

                # Character confidence
                st.subheader("Character Confidence")

                for i, confidence in enumerate(
                    results["character_confidences"]
                ):

                    st.write(
                        f"Character {i + 1}: "
                        f"{confidence * 100:.2f}%"
                    )

                    st.progress(float(confidence))

                # Bounding box details
                with st.expander("Bounding Box Details"):

                    st.write(
                        "Coordinates (left, top, right, bottom):"
                    )

                    st.write(results["bbox"])

            except Exception as e:

                st.error(f"Recognition failed: {e}")

                st.info(
                    "Check your checkpoint path, model architecture, "
                    "checkpoint format, and preprocessing configuration."
                )


# ============================================================
# MODEL COMPARISON PAGE
# ============================================================

elif page == "Model Comparison":

    st.title("📊 Model Comparison")

    st.write(
        "Compare the performance of different license plate "
        "recognition models."
    )

    st.subheader("Available Models")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### CNN-MLP")

        st.success("Connected")

        st.write(
            "The CNN-MLP model is currently integrated "
            "into the application."
        )

    with col2:

        st.markdown("### CNN")

        st.warning("Not connected yet")

        st.write(
            "The CNN model will be integrated later."
        )

    st.divider()

    st.subheader("Performance Comparison")

    st.info(
        "Performance comparison will be available after "
        "both models have been connected and evaluated "
        "using the same test dataset."
    )


# ============================================================
# INFORMATION PAGE
# ============================================================

elif page == "Information":

    st.title("ℹ️ About the Project")

    st.subheader("Vehicle License Plate Recognition")

    st.write(
        """
        This application performs vehicle license plate
        recognition using deep learning.

        The application uses a CNN-MLP architecture to
        locate license plates and recognize their characters.

        All model architecture and decoding operations are
        imported from model.py and decode.py.
        """
    )

    st.divider()

    st.subheader("CNN-MLP Model")

    st.write(
        """
        The CNN-MLP model consists of:

        - **CNN feature extractor:** Extracts visual features.
        - **Localization branch:** Predicts the license plate bounding box.
        - **RoI Align:** Extracts features from the predicted plate region.
        - **MLP recognition heads:** Predict the seven license plate characters.
        - **Decoder:** Converts model predictions into the final license plate text.
        """
    )

    st.divider()

    st.subheader("Application Features")

    st.markdown(
        """
        - Upload vehicle images.
        - Recognize license plate characters.
        - Display predicted license plate text.
        - Display predicted bounding boxes.
        - Display cropped license plates.
        - Show character confidence scores.
        - Measure inference time.
        """
    )

    st.divider()

    st.caption(
        "Vehicle License Plate Recognition Project | CNN-MLP"
    )
