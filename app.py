
import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from ultralytics import YOLO


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent

CLASSIFIER_PATH = APP_DIR / "mobilenetv2_defect_model.keras"
CLASS_NAMES_PATH = APP_DIR / "class_names.json"
DETECTOR_PATH = APP_DIR / "best.pt"


# --------------------------------------------------
# PROFESSIONAL APPLICATION STYLE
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
        }

        p, label, li,
        [data-testid="stCaptionContainer"] {
            color: #e2eaf2;
        }

        div[data-testid="stFileUploader"] {
            padding: 1rem;
            border-radius: 16px;
            background: rgba(255,255,255,0.07);
            border: 1px solid rgba(255,255,255,0.18);
        }

        div[data-testid="stButton"] > button {
            width: 100%;
            min-height: 3rem;
            border-radius: 12px;
            color: white;
            font-weight: 700;
            background: #2878b5;
            border: none;
        }

        div[data-testid="stButton"] > button:hover {
            background: #1e6094;
            color: white;
        }

        div[data-testid="stImage"] img {
            border-radius: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# LOAD MOBILE NET V2 CLASSIFIER
# --------------------------------------------------

@st.cache_resource
def get_classifier():

    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Classifier not found: {CLASSIFIER_PATH}"
        )

    return tf.keras.models.load_model(CLASSIFIER_PATH)


# --------------------------------------------------
# LOAD YOLOV8 DETECTOR
# --------------------------------------------------

@st.cache_resource
def get_detector():

    if not DETECTOR_PATH.exists():
        raise FileNotFoundError(
            f"YOLOv8 model not found: {DETECTOR_PATH}"
        )

    return YOLO(str(DETECTOR_PATH))


# --------------------------------------------------
# CLASSIFIER PREPROCESSING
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
# MOBILE NET V2 PREDICTION
# --------------------------------------------------

def classify_image(model, image):

    image_array = prepare_image(image)

    # Warm-up
    model(image_array, training=False).numpy()

    timings = []

    for _ in range(5):

        start = time.perf_counter()

        scores = model(
            image_array,
            training=False
        ).numpy()[0]

        timings.append(
            (time.perf_counter() - start) * 1000
        )

    best_index = int(np.argmax(scores))

    return (
        scores,
        best_index,
        float(np.median(timings))
    )


# --------------------------------------------------
# YOLOV8 DETECTION
# --------------------------------------------------


def detect_objects(model, image, confidence):

    start = time.perf_counter()

    results = model.predict(
        source=image,
        conf=confidence,
        iou=0.45,
        imgsz=640,
        verbose=False
    )

    elapsed = (time.perf_counter() - start) * 1000

    result = results[0]

    # Generate image with bounding boxes
    plotted_image = result.plot()

    # Convert BGR to RGB
    annotated_image = np.ascontiguousarray(
        plotted_image[:, :, ::-1]
    )

    detections = []

    for box in result.boxes:

        class_id = int(box.cls[0])
        score = float(box.conf[0])

        coordinates = [
            round(float(value), 2)
            for value in box.xyxy[0].tolist()
        ]

        detections.append({
            "class": model.names[class_id],
            "confidence": score,
            "coordinates": coordinates
        })

    return annotated_image, detections, elapsed



# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    st.set_page_config(
        page_title="Steel Surface Defect Detection",
        page_icon="🔍",
        layout="wide"
    )

    set_background()

    st.title("Steel Surface Defect Detection")

    st.write(
        "AI-powered steel inspection using "
        "MobileNetV2 classification and YOLOv8 "
        "object detection."
    )

    st.divider()

    # Load models and class names.

    try:

        with open(
            CLASS_NAMES_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            class_names = json.load(file)

        classifier = get_classifier()
        detector = get_detector()

    except Exception as error:

        st.error(f"Model loading failed: {error}")
        return

    # Upload image.

    st.subheader("Upload Steel Image")

    uploaded_file = st.file_uploader(
        "Choose a steel surface image",
        type=["png", "jpg", "jpeg", "bmp"]
    )

    if uploaded_file is None:

        st.info("Upload an image to begin inspection.")
        return

    try:

        image = Image.open(uploaded_file).convert("RGB")

    except Exception as error:

        st.error(f"Could not open image: {error}")
        return
    st.write("Image shape:", annotated_image.shape)
    st.write("Number of detections:", len(detections))
    st.image(
        image,
        caption="Uploaded steel surface image",
        use_container_width=True
    )

    st.divider()

    # Detection confidence.

    st.subheader("Detection Settings")

    confidence = st.slider(
        "YOLOv8 confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    if not st.button("Detect Defect"):

        return

    try:

        with st.spinner("Analyzing steel surface..."):

            # MobileNetV2 classification.

            scores, best_index, classifier_time = (
                classify_image(classifier, image)
            )

            # YOLOv8 detection.

            annotated_image, detections, detector_time = (
                detect_objects(
                    detector,
                    image,
                    confidence
                )
            )
            st.write("YOLO detection count:", len(detections))

        # --------------------------------------------------
        # CLASSIFICATION RESULTS
        # --------------------------------------------------

        st.success("Inspection completed!")

        st.divider()

        st.header("1. Defect Classification")

        st.write(
            "**Predicted defect:**",
            class_names[best_index].replace("_", " ")
        )

        st.write(
            f"**Classification confidence:** "
            f"{scores[best_index] * 100:.2f}%"
        )

        st.write(
            f"**Median classification time:** "
            f"{classifier_time:.2f} ms"
        )

        st.subheader("Class-wise Scores")

        for name, score in zip(class_names, scores):

            st.write(
                f"{name.replace('_', ' ')}: "
                f"{score * 100:.2f}%"
            )

            st.progress(
                float(np.clip(score, 0, 1))
            )

        # --------------------------------------------------
        # OBJECT DETECTION RESULTS
        # --------------------------------------------------

        st.divider()

        st.header("2. YOLOv8 Defect Detection")

        if detections:

            st.image(
                annotated_image,
                caption="Detected steel defects with bounding boxes",
                use_container_width=True
            )

            st.write(
                f"**Total detected boxes:** {len(detections)}"
            )

            for index, detection in enumerate(detections, 1):

                st.write(
                    f"**Detection {index}:** "
                    f"{detection['class'].replace('_', ' ')}"
                )

                st.write(
                    f"Confidence: "
                    f"{detection['confidence'] * 100:.2f}%"
                )

                st.caption(
                    f"Bounding-box coordinates (x1, y1, x2, y2): "
                    f"{detection['coordinates']}"
                )

        else:

            st.info(
                "YOLOv8 did not detect any defects "
                "above the selected confidence threshold."
            )

            st.image(
                image,
                caption="Original image - no boxes detected",
                use_container_width=True
            )

        st.write(
            f"**YOLOv8 inference time:** "
            f"{detector_time:.2f} ms"
        )

        st.divider()

        st.caption(
            "MobileNetV2 performs image classification, while "
            "YOLOv8 performs object detection and localization. "
            "Both models provide independent predictions. "
            "The classifier has not been trained to recognize "
            "normal steel surfaces."
        )

    except Exception as error:

        st.error(f"Inspection failed: {error}")


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    main()
