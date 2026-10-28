"""
Image Preprocessing Pipeline for Steel Surface Defect Classification.

Follows the exact specification:
1. Converts the uploaded image to grayscale.
2. Resizes it to 160 x 160 pixels.
3. Converts it back to 3 channels (RGB).
4. Applies MobileNetV2 preprocessing (scaled to [-1, 1]) or Custom CNN normalization ([0, 1]).
"""

import os
# Ensure Keras config/cache directory is local to prevent permission issues
keras_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".keras_home")
os.makedirs(keras_dir, exist_ok=True)
os.environ["KERAS_HOME"] = keras_dir

import numpy as np
from PIL import Image
import tensorflow as tf

TARGET_SIZE = (160, 160)

def preprocess_image(image_input, model_type="mobilenet_v2"):
    """
    Preprocess an input image for defect classification.

    Parameters:
        image_input: PIL.Image, numpy.ndarray, or file-like object
        model_type: 'mobilenet_v2' or 'custom_cnn'

    Returns:
        tuple: (preprocessed_tensor, display_rgb_image, grayscale_array)
    """
    # 1. Convert to PIL Image if necessary
    if isinstance(image_input, (str, bytes, os.PathLike)):
        pil_img = Image.open(image_input)
    elif isinstance(image_input, np.ndarray):
        pil_img = Image.fromarray(image_input.astype('uint8'))
    elif hasattr(image_input, 'read'):
        image_input.seek(0)
        pil_img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        pil_img = image_input
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    # 2. Convert to grayscale (L mode)
    gray_img = pil_img.convert("L")

    # 3. Resize to 160 x 160 pixels
    gray_resized = gray_img.resize(TARGET_SIZE, Image.Resampling.BILINEAR)
    gray_array = np.array(gray_resized, dtype=np.float32)

    # 4. Convert grayscale to 3 channels (duplicate across channels)
    rgb_array = np.stack([gray_array, gray_array, gray_array], axis=-1)

    # Keep a copy for UI display
    display_img = Image.fromarray(rgb_array.astype(np.uint8))

    # 5. Apply Model-Specific Preprocessing
    batch_array = np.expand_dims(rgb_array.copy(), axis=0)  # Shape: (1, 160, 160, 3)

    if model_type.lower() in ["mobilenet_v2", "mobilenetv2"]:
        # MobileNetV2 preprocessing maps [0, 255] -> [-1, 1]
        preprocessed_tensor = tf.keras.applications.mobilenet_v2.preprocess_input(batch_array)
    else:
        # Standard custom CNN normalization maps [0, 255] -> [0, 1]
        preprocessed_tensor = batch_array / 255.0

    return preprocessed_tensor, display_img, gray_array
