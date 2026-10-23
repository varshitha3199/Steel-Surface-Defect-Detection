import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent

MODEL_PATH = APP_DIR / "mobilenetv2_defect_model.keras"
CLASS_NAMES_PATH = APP_DIR / "class_names.json"


# --------------------------------------------------
# PROFESSIONAL APPLICATION STYLE
# No background image required.
# --------------------------------------------------

def set_background():
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(
                135deg,
                #101b2a 0%,
                #24384b 50%,
                #172536 100%
            );
            background-attachment: fixed;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        .block-container {
            max-width: 1100px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3 {
            color: #ffffff !important;
            letter-spacing: -0.02em;
        }

        p, label, li,
        [data-testid="stCaptionContainer"] {
            color: #e2eaf2;
        }

        div[data-testid="stFileUploader"] {
            padding: 1rem;
            border-radius: 16px;
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }

        div[data-testid="stFileUploader"] section {
            background: transparent;
        }

        div[data-testid="stButton"] > button {
            width: 100%;
            min-height: 3rem;
            border-radius: 12px;
            color: white;
            font-weight: 700;
            background: linear-gradient(
                100deg,
                #b64f76,
                #d77e9e
            );
            border: none;
            transition: 0.2s ease;
        }

        div[data-testid="stButton"] > button:hover {
            color: white;
            background: linear-gradient(
                100deg,
                #963c60,
                #c8668b
            );
            border: 1px solid #ffffff;
        }

        div[data-testid="stProgress"] > div > div {
            background-color: #d77e9e;
        }

        div[data-testid="stImage"] img {
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.18);
        }

        [data-testid="stAlert"] {
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


# --------------------------------------------------
# PREPROCESS IMAGE
# --------------------------------------------------

def prepare_image(image):
    image = image.convert("L").resize((160, 160))

    pixels = np.asarray(
        image,
        dtype=np.float32
    )

    pixels = np.repeat(
        pixels[:, :, np.newaxis],
        3,
        axis=2
    )

    pixels = tf.keras.applications.mobilenet_v2.preprocess_input(
        pixels
    )

    return pixels[np.newaxis, ...]


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    # Page configuration must come first.
    st.set_page_config(
        page_title="Steel Surface Defect Detection",
        page_icon="🔍",
        layout="wide"
    )

    # Apply the CSS theme.
    set_background()

    # Application heading.
    st.title("Steel Surface Defect Detection")

    st.write(
        "AI-powered steel inspection using MobileNetV2. "
        "Upload a steel surface image to identify its defect category."
    )

    st.divider()

    # Load class names and model.
    try:
        with open(
            CLASS_NAMES_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            class_names = json.load(file)

        model = get_model()

    except Exception as error:
        st.error(
            "Could not load the model or class names. "
            "Make sure mobilenetv2_defect_model.keras and "
            "class_names.json are in the same folder as app.py.\n\n"
            f"Details: {error}"
        )
        return

    # Image upload.
    st.subheader("Upload Steel Image")

    uploaded_file = st.file_uploader(
        "Choose a steel surface image",
        type=["png", "jpg", "jpeg", "bmp"],
        key="steel_defect_image_uploader"
    )

    if uploaded_file is None:
        st.info("Upload an image to begin defect detection.")
        return

    # Read uploaded image.
    try:
        image = Image.open(uploaded_file).convert("RGB")

    except Exception as error:
        st.error(f"Could not open the uploaded image: {error}")
        return

    st.image(
        image,
        caption="Uploaded steel surface image",
        use_container_width=True
    )

    st.divider()

    # Detection button.
    detect_clicked = st.button("✦ Detect Defect")

    if not detect_clicked:
        return

    # Perform prediction.
    try:
        with st.spinner("Analyzing the steel surface..."):

            image_array = prepare_image(image)

            # Warm up the model.
            model(
                image_array,
                training=False
            ).numpy()

            # Measure inference latency.
            timings = []

            for _ in range(10):
                start = time.perf_counter()

                model(
                    image_array,
                    training=False
                ).numpy()

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                timings.append(elapsed)

            # Get prediction scores.
            scores = model(
                image_array,
                training=False
            ).numpy()[0]

            best_index = int(np.argmax(scores))

        # Show prediction results.
        st.success("Prediction completed!")

        st.subheader("Prediction Result")

        st.write(
            "**Predicted defect:**",
            class_names[best_index]
        )

        st.write(
            f"**Model confidence:** "
            f"{scores[best_index] * 100:.2f}%"
        )

        st.write(
            f"**Median inference time:** "
            f"{np.median(timings):.2f} ms"
        )

        # Display all six class scores.
        st.subheader("Class-wise Scores")

        for name, score in zip(class_names, scores):

            st.write(
                f"{name.replace('_', ' ')}: "
                f"{score * 100:.2f}%"
            )

            st.progress(
                float(np.clip(score, 0.0, 1.0))
            )

        st.caption(
            "This model recognizes six defect categories and "
            "has not been trained to recognize normal steel surfaces."
        )

    except Exception as error:
        st.error(f"Detection failed: {error}")


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    main()