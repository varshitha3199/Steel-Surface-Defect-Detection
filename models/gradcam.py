"""
Grad-CAM Saliency, Exact Defect Boundary Extraction, and Spatial Localization Pipeline.

Provides:
1. compute_gradcam:
   Extracts deep convolutional class activation maps showing neural attention.
2. extract_exact_defect_boundary (aliased as extract_variable_boundary):
   Extracts pixel-accurate boundary contours hugging the EXACT physical shape of steel surface defects.
   Extracts exact spatial location: Centroid (X, Y), Bounding Box [Xmin, Ymin, Xmax, Ymax],
   dimensions, area, perimeter, circularity, and surface zone.
3. draw_exact_defect_overlay (aliased as draw_variable_boundary_overlay):
   Renders exact defect boundaries, semi-transparent highlight fill, centroid crosshairs,
   bounding box frames, and coordinate badges onto the steel image.
4. generate_heatmap_overlay:
   Blends a thermal jet colormap with the original surface image.
"""

import os
# Ensure Keras config/cache directory is local to prevent permission issues
keras_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".keras_home")
os.makedirs(keras_dir, exist_ok=True)
os.environ["KERAS_HOME"] = keras_dir

import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

from utils.defect_info import DEFECT_CLASSES, DEFECT_METADATA


def _get_gradcam_layer_name(model):
    """
    Selects the best Grad-CAM target layer for a model.
    For MobileNetV2: uses block_12_depthwise_relu (10x10) for good spatial resolution.
    For Custom CNN: uses custom_target_conv (20x20).
    Falls back to auto-detection scanning for the largest spatial feature map.
    """
    model_name = model.name.lower()

    # MobileNetV2: prefer mid-to-late blocks with 10x10 spatial maps for rich attention
    if "mobilenet" in model_name:
        preferred_layers = [
            "block_12_depthwise_relu",   # 10x10, 576 ch - best tradeoff
            "block_11_depthwise_relu",   # 10x10, 576 ch
            "block_9_depthwise_relu",    # 10x10, 384 ch
            "block_6_depthwise_relu",    # 10x10, 192 ch
            "Conv_1",                    # fallback: 5x5
        ]
        for name in preferred_layers:
            try:
                layer = model.get_layer(name)
                if len(layer.output.shape) == 4:
                    return name
            except (ValueError, AttributeError):
                continue

    # Custom CNN: use the named target conv (20x20)
    if "custom" in model_name:
        try:
            model.get_layer("custom_target_conv")
            return "custom_target_conv"
        except (ValueError, AttributeError):
            pass

    # Generic fallback: pick the layer with largest spatial area
    best_layer = None
    best_area = 0
    for layer in model.layers:
        try:
            shape = layer.output.shape
            if len(shape) == 4 and shape[1] is not None and shape[2] is not None:
                area = shape[1] * shape[2]
                if area > best_area and "input" not in layer.name.lower():
                    best_area = area
                    best_layer = layer.name
        except Exception:
            continue

    return best_layer or "Conv_1"


def _single_gradcam(model, image_tensor, class_index, layer_name):
    """
    Computes a single Grad-CAM heatmap for one conv layer.
    Returns normalized 2D heatmap [0, 1] and class probabilities.
    """
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    weighted = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)
    heatmap = tf.maximum(weighted, 0.0).numpy()

    max_val = np.max(heatmap)
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = np.zeros_like(heatmap)

    return heatmap, predictions[0].numpy(), class_index


def compute_gradcam(model, image_tensor, class_index=None, last_conv_layer_name=None):
    """
    Computes a multi-scale Grad-CAM heatmap for a given input tensor and model.
    Combines the primary target layer with a higher-resolution intermediate layer
    to produce a spatially richer attention map that better guides defect boundary
    extraction.

    Parameters:
        model: tf.keras.Model
        image_tensor: shape (1, 160, 160, 3)
        class_index: target class index (defaults to argmax prediction)
        last_conv_layer_name: override target conv layer name (auto-detected if None)

    Returns:
        tuple: (heatmap_2d [0, 1], predicted_class_idx, class_probabilities)
    """
    primary_layer = last_conv_layer_name or _get_gradcam_layer_name(model)

    # Primary Grad-CAM at best semantic layer
    heatmap_primary, probs, class_index = _single_gradcam(
        model, image_tensor, class_index, primary_layer
    )

    # Optional secondary layer for higher spatial detail (one resolution step up)
    # For MobileNetV2 we try block_6_depthwise_relu (10x10 as well) or block_3 (20x20)
    secondary_heatmap = None
    secondary_candidates = {
        "block_12_depthwise_relu": "block_6_depthwise_relu",
        "block_11_depthwise_relu": "block_6_depthwise_relu",
        "block_9_depthwise_relu":  "block_3_depthwise_relu",
        "block_6_depthwise_relu":  "block_3_depthwise_relu",
        "custom_target_conv":      "conv3_2",
    }
    secondary_layer = secondary_candidates.get(primary_layer)
    if secondary_layer:
        try:
            model.get_layer(secondary_layer)
            sec_hm, _, _ = _single_gradcam(
                model, image_tensor, class_index, secondary_layer
            )
            secondary_heatmap = sec_hm
        except Exception:
            secondary_heatmap = None

    # Merge: upscale both to a common size (primary's native size) then blend
    if secondary_heatmap is not None:
        h_p, w_p = heatmap_primary.shape
        h_s, w_s = secondary_heatmap.shape
        # Upscale secondary to primary resolution if needed
        if (h_s, w_s) != (h_p, w_p):
            secondary_heatmap = cv2.resize(
                secondary_heatmap, (w_p, h_p), interpolation=cv2.INTER_LINEAR
            )
        # Weighted combination: primary carries more semantic weight
        merged = 0.65 * heatmap_primary + 0.35 * secondary_heatmap
        max_m = np.max(merged)
        if max_m > 1e-8:
            merged = merged / max_m
        heatmap_primary = merged

    return heatmap_primary, class_index, probs


def extract_exact_defect_boundary(
    gray_image,
    gradcam_heatmap=None,
    predicted_class="Scratches",
    threshold=0.40,
    min_area=15,
    smooth_epsilon=0.8
):
    """
    Extracts high-precision, pixel-accurate boundaries hugging the EXACT physical shape
    of detected steel surface defects, and pinpoints their spatial location.

    Parameters:
        gray_image: 2D numpy array (H, W), uint8 or float32 [0, 255]
        gradcam_heatmap: Optional 2D numpy array normalized [0, 1]
        predicted_class: Name of the detected defect class
        threshold: Sensitivity control [0.15, 0.85] (higher = tighter core, lower = broader)
        min_area: Minimum pixel area to filter out camera noise / micro-specs
        smooth_epsilon: approxPolyDP precision (lower = exact pixel shape preservation)

    Returns:
        dict: {
            'contours': list of numpy arrays (exact boundary polygon points),
            'defect_mask': 2D binary numpy array (H, W) [0, 255],
            'anomaly_map': 2D numpy array (H, W) [0, 255],
            'metrics': list of dicts with geometric properties per defect island,
            'total_defect_area': int (pixels),
            'coverage_percent': float (percentage of strip covered),
            'defect_count': int,
            'primary_location': dict or None,
            'cam_resized': 2D numpy array (H, W) [0, 1]
        }
    """
    gray_u8 = np.clip(gray_image, 0, 255).astype(np.uint8)
    h, w = gray_u8.shape

    # 1. Illumination Normalization & Local Contrast Enhancement
    # CLAHE enhances subtle defect edges while preserving surface texture
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_u8)

    # Background surface estimation: steel strip has low-frequency rolling illumination
    bg_smooth = cv2.GaussianBlur(enhanced, (35, 35), 0)
    
    # Dark anomaly: steel defects are typically fissures, cavities, oxidized scale, or grooves
    dark_anomaly = cv2.subtract(bg_smooth, enhanced).astype(np.float32)
    # Bright anomaly: reflective metallic burrs along scratches or crater rims
    bright_anomaly = cv2.subtract(enhanced, bg_smooth).astype(np.float32)

    # 2. Defect-Specific Physical Morphological Extractors
    # -------------------------------------------------------------------------
    if predicted_class == "Scratches":
        # Scratches: sharp directional grooves with high contrast & bright burrs
        k_line_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
        k_line_h = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
        blackhat_v = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, k_line_v).astype(np.float32)
        blackhat_h = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, k_line_h).astype(np.float32)
        line_response = np.maximum(blackhat_v, blackhat_h)

        sobelx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(sobelx**2 + sobely**2)
        grad_norm = grad_mag / (np.max(grad_mag) + 1e-6)

        anomaly_map = (
            0.50 * dark_anomaly +
            0.25 * bright_anomaly +
            0.35 * line_response +
            0.20 * grad_norm * 255.0
        )
        morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    elif predicted_class == "Inclusion":
        # Inclusions: isolated dark particulate impurities (slag, oxides)
        k_dot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, k_dot).astype(np.float32)

        laplacian = np.abs(cv2.Laplacian(enhanced, cv2.CV_32F, ksize=3))
        lap_norm = laplacian / (np.max(laplacian) + 1e-6)

        anomaly_map = (
            0.65 * dark_anomaly +
            0.45 * blackhat +
            0.15 * lap_norm * 255.0
        )
        morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    elif predicted_class == "Pitted surface":
        # Pitted surface: micro-cavities and crater depressions with reflective rims
        k_pit = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, k_pit).astype(np.float32)
        tophat = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, k_pit).astype(np.float32)

        anomaly_map = (
            0.60 * blackhat +
            0.50 * dark_anomaly +
            0.30 * tophat
        )
        morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))

    elif predicted_class == "Rolled-in scale":
        # Rolled-in scale: elongated jagged scale bands pressed in rolling direction
        k_scale = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 15))
        blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, k_scale).astype(np.float32)
        
        sobelx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(sobelx**2 + sobely**2)

        anomaly_map = (
            0.65 * dark_anomaly +
            0.40 * blackhat +
            0.25 * grad_mag
        )
        morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))

    elif predicted_class == "Patches":
        # Patches: large irregular flaky oxidized scale areas with mottled texture
        bg_large = cv2.GaussianBlur(gray_u8, (51, 51), 0).astype(np.float32)
        patch_diff = np.abs(gray_u8.astype(np.float32) - bg_large)
        
        mean_local = cv2.blur(gray_u8.astype(np.float32), (9, 9))
        sq_mean = cv2.blur((gray_u8.astype(np.float32))**2, (9, 9))
        texture_var = np.sqrt(np.maximum(sq_mean - mean_local**2, 0.0))

        anomaly_map = (
            0.60 * patch_diff +
            0.30 * dark_anomaly +
            0.30 * texture_var
        )
        morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    elif predicted_class == "Crazing":
        # Crazing: spiderweb network of fine thermal micro-cracks
        k_crack = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, k_crack).astype(np.float32)

        laplacian = np.abs(cv2.Laplacian(enhanced, cv2.CV_32F, ksize=3))
        anomaly_map = (
            0.55 * blackhat +
            0.45 * dark_anomaly +
            0.30 * laplacian
        )
        morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))

    else:
        anomaly_map = dark_anomaly + 0.3 * bright_anomaly
        morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # 3. Neural Attention Gating via Grad-CAM (robust multi-level fusion)
    cam_resized = np.zeros((h, w), dtype=np.float32)
    if gradcam_heatmap is not None:
        # Upsample heatmap to image resolution with bicubic interpolation for smoother gradients
        cam_resized = cv2.resize(gradcam_heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)

        # Apply CLAHE-like histogram stretching to amplify weak but spatially consistent Grad-CAM responses.
        # This rescues tiny (5x5 or 10x10) heatmaps that have low std but valid spatial structure.
        cam_min = np.min(cam_resized)
        cam_max = np.max(cam_resized)
        if cam_max - cam_min > 1e-6:
            cam_stretched = (cam_resized - cam_min) / (cam_max - cam_min)
        else:
            cam_stretched = cam_resized

        # Sharpen the stretched CAM to concentrate attention on the hottest areas
        cam_sharp = cam_stretched ** 0.6  # gamma < 1 lifts mid-tones for broader attention

        # Adaptive gating: always apply, but strength is calibrated to CAM quality.
        # When std is low (weak/flat CAM), use lighter gating (mostly image-driven).
        # When std is high (focused CAM), apply stronger gating.
        cam_std = float(np.std(cam_stretched))
        if cam_std > 0.15:
            # Strong Grad-CAM signal: tight localized gating
            gate = 0.40 + 0.60 * cam_sharp
        elif cam_std > 0.05:
            # Moderate Grad-CAM: balanced gating
            gate = 0.60 + 0.40 * cam_sharp
        else:
            # Weak/flat Grad-CAM (e.g. tiny 5x5 heatmap): very soft gating, trust image more
            gate = 0.75 + 0.25 * cam_sharp

        anomaly_map = anomaly_map * gate

    # 4. Adaptive Multi-Otsu Dynamic Thresholding
    max_anomaly = np.max(anomaly_map)
    if max_anomaly > 1e-6:
        anomaly_u8 = np.clip((anomaly_map / max_anomaly) * 255.0, 0, 255).astype(np.uint8)
    else:
        anomaly_u8 = np.zeros((h, w), dtype=np.uint8)

    # Base Otsu threshold calculated on significant anomaly pixels
    base_thresh, _ = cv2.threshold(anomaly_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Threshold parameter scaling:
    # default threshold ~0.40 -> multiplier ~1.0
    thresh_multiplier = 1.45 - (float(threshold) * 1.1)
    effective_thresh = np.clip(base_thresh * thresh_multiplier, 20, 230)

    _, binary_mask = cv2.threshold(anomaly_u8, int(effective_thresh), 255, cv2.THRESH_BINARY)

    # 5. Morphological Defect Refinement
    # Remove tiny 1-pixel salt noise specs
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    cleaned = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, open_kernel)
    # Bridge micro-fissures within the exact defect boundary
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, morph_close_kernel)

    # 6. Extract Exact Contours & Compute Spatial Locations
    # cv2.CHAIN_APPROX_NONE records every single perimeter pixel for exact shape tracing
    raw_contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    valid_contours = []
    location_metrics = []
    total_area = 0

    filtered_contours = [c for c in raw_contours if cv2.contourArea(c) >= min_area]
    # Sort largest defects first
    filtered_contours.sort(key=lambda c: cv2.contourArea(c), reverse=True)

    for idx, cnt in enumerate(filtered_contours):
        area = cv2.contourArea(cnt)
        # Approximate polygon slightly to remove pixel staircases while preserving exact shape
        smooth_cnt = cv2.approxPolyDP(cnt, smooth_epsilon, closed=True)
        valid_contours.append(smooth_cnt)
        total_area += area

        # Defect Location: Centroid Coordinates (cx, cy)
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(round(M["m10"] / M["m00"]))
            cy = int(round(M["m01"] / M["m00"]))
        else:
            cx, cy = int(cnt[0][0][0]), int(cnt[0][0][1])

        # Defect Location: Bounding Box
        x, y, bw, bh = cv2.boundingRect(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = float(4 * np.pi * area / (perimeter**2 + 1e-6))
        aspect_ratio = float(bw / (bh + 1e-6))

        # Spatial Zone Classification on the steel strip surface (3x3 grid)
        col_pos = "Left" if cx < w / 3 else "Center" if cx < 2 * w / 3 else "Right"
        row_pos = "Top" if cy < h / 3 else "Middle" if cy < 2 * h / 3 else "Bottom"
        zone = f"{row_pos}-{col_pos}" if f"{row_pos}-{col_pos}" != "Middle-Center" else "Center"

        location_metrics.append({
            "defect_id": idx + 1,
            "centroid": (cx, cy),
            "centroid_str": f"X: {cx}, Y: {cy}",
            "centroid_norm": (round(cx / w, 3), round(cy / h, 3)),
            "bounding_box": (x, y, bw, bh),
            "box_coords": [x, y, x + bw, y + bh],
            "box_str": f"[{x}, {y}, {x + bw}, {y + bh}]",
            "width_height": f"{bw} × {bh} px",
            "width_px": bw,
            "height_px": bh,
            "area_px": int(round(area)),
            "perimeter_px": round(float(perimeter), 1),
            "circularity": round(circularity, 3),
            "aspect_ratio": round(aspect_ratio, 2),
            "zone": zone,
            "location_summary": f"Centroid (X={cx}, Y={cy}) in {zone} zone | Size: {bw}×{bh} px"
        })

    total_strip_pixels = h * w
    coverage_pct = round((total_area / total_strip_pixels) * 100, 2)
    primary_location = location_metrics[0] if len(location_metrics) > 0 else None

    return {
        "contours": valid_contours,
        "defect_mask": cleaned,
        "anomaly_map": anomaly_u8,
        "metrics": location_metrics,
        "total_defect_area": int(round(total_area)),
        "coverage_percent": coverage_pct,
        "defect_count": len(valid_contours),
        "primary_location": primary_location,
        "cam_resized": cam_resized
    }


# Maintain backward compatibility alias
extract_variable_boundary = extract_exact_defect_boundary


def draw_exact_defect_overlay(
    display_image_rgb,
    boundary_results,
    defect_name,
    confidence_score=None,
    fill_opacity=0.25,
    outline_thickness=2,
    show_location_markers=True,
    show_bounding_boxes=True,
    show_labels=True,
    upscale_factor=3
):
    """
    Renders high-visibility exact defect boundary contours, semi-transparent highlight
    fill, centroid crosshair markers, bounding boxes, and coordinate badges onto the
    steel image.  The image is upscaled by `upscale_factor` before drawing so contours
    and markers remain sharp and clearly visible even on small (160×160) inputs.

    Parameters:
        display_image_rgb: PIL.Image or numpy.ndarray (RGB)
        boundary_results: dict output from extract_exact_defect_boundary
        defect_name: string name of defect class
        confidence_score: optional float percentage
        fill_opacity: float [0.0, 1.0] for semi-transparent defect fill
        outline_thickness: int line width for exact contour outline (applied AFTER upscale)
        show_location_markers: bool whether to draw centroid target crosshairs
        show_bounding_boxes: bool whether to draw bounding boxes framing defects
        show_labels: bool whether to draw coordinate badges (#ID X,Y)
        upscale_factor: int multiplier (default 3) — draws on a 480×480 canvas from 160×160

    Returns:
        PIL.Image: Annotated RGB steel surface image (upscaled resolution)
    """
    base_rgb = np.array(display_image_rgb)
    orig_h, orig_w = base_rgb.shape[:2]

    # ── Upscale base image for high-resolution rendering ──────────────────────
    scale = int(upscale_factor)
    new_w, new_h = orig_w * scale, orig_h * scale
    img_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
    img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    overlay = img_bgr.copy()

    # ── Color palette ──────────────────────────────────────────────────────────
    meta = DEFECT_METADATA.get(defect_name, {
        "contour_rgb": (56, 189, 248),
        "badge_color": "#38bdf8"
    })
    r, g, b = meta["contour_rgb"]
    color_bgr = (int(b), int(g), int(r))
    box_color_bgr = (255, 200, 50)    # cyan-gold bounding boxes
    marker_color_bgr = (0, 255, 255)  # bright yellow for centroid crosshair

    # Scale up contours and metrics to match upscaled canvas
    raw_contours = boundary_results.get("contours", [])
    metrics = boundary_results.get("metrics", [])

    scaled_contours = [(cnt * scale).astype(np.int32) for cnt in raw_contours]

    # ── 1. Semi-transparent defect fill ───────────────────────────────────────
    if len(scaled_contours) > 0 and fill_opacity > 0:
        cv2.drawContours(overlay, scaled_contours, -1, color_bgr, -1)
        cv2.addWeighted(overlay, fill_opacity, img_bgr, 1 - fill_opacity, 0, img_bgr)

    # ── 2. Exact boundary contour lines ───────────────────────────────────────
    # Scale thickness proportionally but ensure minimum 2px on upscaled canvas
    scaled_thickness = max(2, outline_thickness * scale // 2)
    if len(scaled_contours) > 0:
        # Outer dark halo for contrast against any background
        cv2.drawContours(
            img_bgr, scaled_contours, -1, (0, 0, 0),
            scaled_thickness + 2, lineType=cv2.LINE_AA
        )
        # Inner colored contour (the exact defect boundary)
        cv2.drawContours(
            img_bgr, scaled_contours, -1, color_bgr,
            scaled_thickness, lineType=cv2.LINE_AA
        )

    # ── 3. Location markers, bounding boxes, coordinate labels ───────────────
    for item in metrics:
        cx_orig, cy_orig = item["centroid"]
        x_orig, y_orig, bw_orig, bh_orig = item["bounding_box"]
        defect_id = item["defect_id"]

        # Scale spatial coords to upscaled canvas
        cx, cy = cx_orig * scale, cy_orig * scale
        x, y   = x_orig * scale, y_orig * scale
        bw, bh = bw_orig * scale, bh_orig * scale

        # Bounding box
        if show_bounding_boxes:
            # Dark shadow border
            cv2.rectangle(img_bgr, (x - 1, y - 1), (x + bw + 1, y + bh + 1),
                          (0, 0, 0), 2, lineType=cv2.LINE_AA)
            # Colored box
            cv2.rectangle(img_bgr, (x, y), (x + bw, y + bh),
                          box_color_bgr, 2, lineType=cv2.LINE_AA)
            # Corner tick marks for professional look
            tick = max(6, bw // 6)
            for corner_x, corner_y in [(x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh)]:
                dx = tick if corner_x == x else -tick
                dy = tick if corner_y == y else -tick
                cv2.line(img_bgr, (corner_x, corner_y),
                         (corner_x + dx, corner_y), box_color_bgr, 3, lineType=cv2.LINE_AA)
                cv2.line(img_bgr, (corner_x, corner_y),
                         (corner_x, corner_y + dy), box_color_bgr, 3, lineType=cv2.LINE_AA)

        # Centroid crosshair / location pin
        if show_location_markers:
            cross_r = max(8, 6 * scale // 2)
            # Outer dark shadow ring
            cv2.circle(img_bgr, (cx, cy), cross_r + 2, (0, 0, 0), -1, lineType=cv2.LINE_AA)
            # Colored filled circle
            cv2.circle(img_bgr, (cx, cy), cross_r + 1, color_bgr, -1, lineType=cv2.LINE_AA)
            # White inner dot
            cv2.circle(img_bgr, (cx, cy), max(3, cross_r // 2), (255, 255, 255), -1, lineType=cv2.LINE_AA)
            # Outer ring
            cv2.circle(img_bgr, (cx, cy), cross_r + 3, marker_color_bgr, 2, lineType=cv2.LINE_AA)
            # Crosshair lines
            arm = cross_r * 3
            cv2.line(img_bgr, (cx - arm, cy), (cx - cross_r - 2, cy),
                     marker_color_bgr, 2, lineType=cv2.LINE_AA)
            cv2.line(img_bgr, (cx + cross_r + 2, cy), (cx + arm, cy),
                     marker_color_bgr, 2, lineType=cv2.LINE_AA)
            cv2.line(img_bgr, (cx, cy - arm), (cx, cy - cross_r - 2),
                     marker_color_bgr, 2, lineType=cv2.LINE_AA)
            cv2.line(img_bgr, (cx, cy + cross_r + 2), (cx, cy + arm),
                     marker_color_bgr, 2, lineType=cv2.LINE_AA)

        # Coordinate label badge
        if show_labels and len(metrics) <= 15:
            label_text = f"#{defect_id}  ({cx_orig},{cy_orig})"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.45, 0.35 * scale / 2)
            thickness = max(1, scale // 2)
            (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

            pad = 5
            tag_x = int(np.clip(cx - text_w // 2, pad, new_w - text_w - pad))
            tag_y = cy - cross_r - 8 if cy - cross_r - 8 - text_h > pad else cy + cross_r + text_h + 10

            # Dark pill background
            cv2.rectangle(
                img_bgr,
                (tag_x - pad, tag_y - text_h - pad),
                (tag_x + text_w + pad, tag_y + baseline + 2),
                (10, 18, 35), -1
            )
            # Colored border
            cv2.rectangle(
                img_bgr,
                (tag_x - pad, tag_y - text_h - pad),
                (tag_x + text_w + pad, tag_y + baseline + 2),
                marker_color_bgr, 1
            )
            cv2.putText(
                img_bgr, label_text, (tag_x, tag_y),
                font, font_scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA
            )

    result_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(result_rgb)


# Maintain backward compatibility alias
draw_variable_boundary_overlay = draw_exact_defect_overlay


def generate_heatmap_overlay(display_image_rgb, cam_resized, colormap=cv2.COLORMAP_JET, alpha=0.55, upscale_factor=3):
    """
    Creates a thermal Grad-CAM overlay blended on top of the steel surface.
    The image is upscaled by `upscale_factor` to match the boundary overlay resolution.
    """
    base_bgr = cv2.cvtColor(np.array(display_image_rgb), cv2.COLOR_RGB2BGR)
    orig_h, orig_w = base_bgr.shape[:2]

    # Upscale for high-resolution display
    scale = int(upscale_factor)
    new_w, new_h = orig_w * scale, orig_h * scale
    base_bgr = cv2.resize(base_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Resize Grad-CAM heatmap to full display resolution with bicubic smoothing
    cam_full = cv2.resize(np.clip(cam_resized, 0.0, 1.0), (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # Histogram-stretch the CAM so even flat heatmaps show meaningful structure
    cam_min, cam_max = cam_full.min(), cam_full.max()
    if cam_max - cam_min > 1e-6:
        cam_full = (cam_full - cam_min) / (cam_max - cam_min)

    cam_u8 = (cam_full * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(cam_u8, colormap)
    blended = cv2.addWeighted(heatmap_colored, alpha, base_bgr, 1 - alpha, 0)
    return Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
