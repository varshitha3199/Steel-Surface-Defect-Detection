"""
Grad-CAM Saliency and Variable Defect Boundary Extraction Pipeline.

Extracts:
1. Grad-CAM Class Activation Maps showing neural network attention.
2. Irregular, adaptive variable boundary contours around detected steel surface defects.
3. Geometric metrics: Defect Area, Perimeter, Center of Mass, Surface Coverage %.
"""

import os
# Ensure Keras config/cache directory is local to prevent permission issues
keras_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".keras_home")
os.makedirs(keras_dir, exist_ok=True)
os.environ["KERAS_HOME"] = keras_dir

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf

from utils.defect_info import DEFECT_CLASSES, DEFECT_METADATA

def compute_gradcam(model, image_tensor, class_index=None, last_conv_layer_name=None):
    """
    Computes Grad-CAM heatmap for a given input tensor and model.
    
    Parameters:
        model: tf.keras.Model
        image_tensor: shape (1, 160, 160, 3)
        class_index: target class index (defaults to argmax prediction)
        last_conv_layer_name: target conv layer name (auto-detected if None)
    
    Returns:
        tuple: (heatmap_2d [0, 1], predicted_class_idx, class_probabilities)
    """
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                last_conv_layer_name = layer.name
                break
            if "relu" in layer.name.lower() or "conv" in layer.name.lower():
                try:
                    if len(layer.output.shape) == 4:
                        last_conv_layer_name = layer.name
                        break
                except Exception:
                    pass

    if last_conv_layer_name is None:
        last_conv_layer_name = "custom_target_conv" if "Custom" in model.name else "Conv_1"

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_index]

    # Gradients of the target class score w.r.t. the conv feature maps
    grads = tape.gradient(loss, conv_outputs)
    
    # Global average pooling over gradients to get feature weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight feature maps by pooled gradients
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # Apply ReLU to keep only features that positively influence the prediction
    heatmap = tf.maximum(heatmap, 0.0).numpy()

    # Normalize heatmap between 0 and 1
    max_val = np.max(heatmap)
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = np.zeros_like(heatmap)

    probs = predictions[0].numpy()
    return heatmap, class_index, probs

def extract_variable_boundary(
    gray_image,
    gradcam_heatmap,
    predicted_class,
    threshold=0.35,
    min_area=15,
    smooth_epsilon=1.2
):
    """
    Extracts irregular, variable boundary contours wrapping the detected defect(s).
    
    Parameters:
        gray_image: 2D numpy array (160, 160), uint8 or float32 [0, 255]
        gradcam_heatmap: 2D numpy array (H_cam, W_cam) normalized [0, 1]
        predicted_class: string name of defect class
        threshold: sensitivity threshold for saliency mask [0.1, 0.9]
        min_area: minimum contour area in pixels to filter out noise
        smooth_epsilon: polygon approximation precision
    
    Returns:
        dict: {
            'contours': list of numpy arrays (boundary points),
            'defect_mask': 2D binary numpy array (160, 160),
            'metrics': list of dicts with geometric properties per defect island,
            'total_defect_area': int,
            'coverage_percent': float
        }
    """
    h, w = 160, 160
    gray_u8 = np.clip(gray_image, 0, 255).astype(np.uint8)

    # 1. Resize Grad-CAM to image dimensions
    cam_resized = cv2.resize(gradcam_heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    # 2. Extract localized surface gradient / texture contrast
    # Steel defects are characterized by high localized intensity variance
    blur = cv2.GaussianBlur(gray_u8, (5, 5), 0)
    sobelx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(sobelx**2 + sobely**2)
    grad_norm = gradient_mag / (np.max(gradient_mag) + 1e-6)

    # Deviation from mean surface background
    mean_surface = np.mean(blur)
    contrast_diff = np.abs(blur.astype(np.float32) - mean_surface)
    contrast_norm = contrast_diff / (np.max(contrast_diff) + 1e-6)

    # 3. Fuse deep semantic Grad-CAM attention with localized high-res morphology
    combined_saliency = 0.60 * cam_resized + 0.25 * contrast_norm + 0.15 * grad_norm

    # 4. Generate defect binary mask using adaptive threshold
    binary_mask = (combined_saliency >= threshold).astype(np.uint8) * 255

    # Morphological refinement: close micro-gaps, remove tiny noise specs
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, morph_kernel, iterations=1)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, morph_kernel, iterations=1)

    # 5. Extract irregular variable contours
    raw_contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    valid_contours = []
    island_metrics = []
    total_area = 0

    for idx, cnt in enumerate(raw_contours):
        area = cv2.contourArea(cnt)
        if area >= min_area:
            # Smooth contour polygon to create a clean variable boundary
            smooth_cnt = cv2.approxPolyDP(cnt, smooth_epsilon, closed=True)
            valid_contours.append(smooth_cnt)
            total_area += area

            # Calculate contour moments for centroid
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = int(cnt[0][0][0]), int(cnt[0][0][1])

            perimeter = cv2.arcLength(cnt, True)
            rect = cv2.boundingRect(smooth_cnt)  # (x, y, w, h)

            island_metrics.append({
                "island_id": idx + 1,
                "area_px": int(area),
                "perimeter_px": round(float(perimeter), 1),
                "centroid": (cx, cy),
                "bounding_rect": rect,
                "circularity": round(float(4 * np.pi * area / (perimeter**2 + 1e-6)), 3)
            })

    total_pixels = h * w
    coverage_pct = round((total_area / total_pixels) * 100, 2)

    return {
        "contours": valid_contours,
        "defect_mask": cleaned_mask,
        "metrics": island_metrics,
        "total_defect_area": int(total_area),
        "coverage_percent": coverage_pct,
        "cam_resized": cam_resized
    }

def draw_variable_boundary_overlay(
    display_image_rgb,
    boundary_results,
    defect_name,
    confidence_score=None,
    fill_opacity=0.30,
    outline_thickness=2
):
    """
    Renders high-visibility variable boundary contours, semi-transparent highlight fill,
    and centroid annotations onto the steel surface image.
    """
    img_bgr = cv2.cvtColor(np.array(display_image_rgb), cv2.COLOR_RGB2BGR)
    overlay = img_bgr.copy()

    meta = DEFECT_METADATA.get(defect_name, {
        "contour_rgb": (56, 189, 248),
        "badge_color": "#38bdf8"
    })
    # OpenCV uses BGR
    r, g, b = meta["contour_rgb"]
    color_bgr = (int(b), int(g), int(r))

    contours = boundary_results["contours"]
    metrics = boundary_results["metrics"]

    # 1. Fill polygon masks with semi-transparent tint
    if len(contours) > 0 and fill_opacity > 0:
        cv2.drawContours(overlay, contours, -1, color_bgr, -1)
        cv2.addWeighted(overlay, fill_opacity, img_bgr, 1 - fill_opacity, 0, img_bgr)

    # 2. Draw sharp glowing variable boundary outlines
    cv2.drawContours(img_bgr, contours, -1, color_bgr, outline_thickness, lineType=cv2.LINE_AA)

    # 3. Mark defect centers & island tags
    for island in metrics:
        cx, cy = island["centroid"]
        cv2.circle(img_bgr, (cx, cy), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(img_bgr, (cx, cy), 5, color_bgr, 1, lineType=cv2.LINE_AA)

    result_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(result_rgb)

def generate_heatmap_overlay(display_image_rgb, cam_resized, colormap=cv2.COLORMAP_JET, alpha=0.55):
    """
    Creates a thermal Grad-CAM overlay blended on top of the steel surface.
    """
    base_bgr = cv2.cvtColor(np.array(display_image_rgb), cv2.COLOR_RGB2BGR)
    cam_u8 = (cam_resized * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(cam_u8, colormap)
    blended = cv2.addWeighted(heatmap_colored, alpha, base_bgr, 1 - alpha, 0)
    return Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
