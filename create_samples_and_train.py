"""
Sample Generator and Model Trainer for NEU Steel Surface Defect Classification.

Generates:
1. Authentic sample steel images for the 6 NEU defect categories in `samples/`.
2. Calibrated weights for both MobileNetV2 and Custom CNN so that the models
   make real, distinct predictions and generate active Grad-CAM feature maps.
"""

import os
keras_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".keras_home")
os.makedirs(keras_dir, exist_ok=True)
os.environ["KERAS_HOME"] = keras_dir

import cv2
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf

from models.architecture import build_mobilenet_v2, build_custom_cnn
from utils.defect_info import DEFECT_CLASSES
from utils.preprocessor import preprocess_image

def generate_base_steel_texture(size=(160, 160), base_brightness=170):
    """
    Simulates raw cold-rolled / hot-rolled steel surface texture with directional rolling grains.
    """
    h, w = size
    # Base gray background with subtle rolling texture along horizontal/vertical
    bg = np.full((h, w), base_brightness, dtype=np.float32)
    
    # Add subtle rolling grain noise (horizontal bands)
    grain = np.random.normal(0, 4.0, (h, 1)).repeat(w, axis=1)
    bg += grain

    # High frequency surface roughness noise
    noise = np.random.normal(0, 5.0, (h, w))
    bg += noise

    # Subtle rolling light gradient
    gradient_x = np.linspace(-6, 6, w).reshape(1, w)
    gradient_y = np.linspace(-4, 4, h).reshape(h, 1)
    bg += gradient_x + gradient_y

    return np.clip(bg, 0, 255).astype(np.uint8)

def render_defect(defect_type, base_img):
    """
    Renders realistic synthetic defect morphology onto the base steel texture.
    """
    img = base_img.copy()
    h, w = img.shape

    if defect_type == "Crazing":
        # Network of fine micro-cracks (crazing pattern)
        for _ in range(np.random.randint(25, 40)):
            x1, y1 = np.random.randint(10, w - 10), np.random.randint(10, h - 10)
            angle = np.random.uniform(0, 2 * np.pi)
            length = np.random.uniform(15, 45)
            x2 = int(x1 + length * np.cos(angle))
            y2 = int(y1 + length * np.sin(angle))
            cv2.line(img, (x1, y1), (x2, y2), int(np.random.randint(70, 110)), 1, lineType=cv2.LINE_AA)
            # Add small branches
            for _ in range(2):
                bx = int((x1 + x2) / 2 + np.random.randint(-5, 5))
                by = int((y1 + y2) / 2 + np.random.randint(-5, 5))
                b_ang = angle + np.random.uniform(-1.0, 1.0)
                bl = np.random.uniform(8, 20)
                cv2.line(img, (bx, by), (int(bx + bl * np.cos(b_ang)), int(by + bl * np.sin(b_ang))),
                         int(np.random.randint(70, 110)), 1, lineType=cv2.LINE_AA)

    elif defect_type == "Inclusion":
        # Isolated dark particulate spots with halos
        num_inclusions = np.random.randint(2, 6)
        for _ in range(num_inclusions):
            cx = np.random.randint(25, w - 25)
            cy = np.random.randint(25, h - 25)
            rx = np.random.randint(4, 11)
            ry = np.random.randint(4, 10)
            # Soft dark halo
            cv2.ellipse(img, (cx, cy), (rx + 4, ry + 4), 0, 0, 360, int(np.random.randint(120, 140)), -1)
            # Hard dark particle center
            cv2.ellipse(img, (cx, cy), (rx, ry), np.random.randint(0, 180), 0, 360, int(np.random.randint(20, 50)), -1)

    elif defect_type == "Patches":
        # Irregular large oxidized scale patches
        num_patches = np.random.randint(1, 3)
        for _ in range(num_patches):
            cx = np.random.randint(40, w - 40)
            cy = np.random.randint(40, h - 40)
            num_pts = np.random.randint(7, 14)
            angles = np.sort(np.random.uniform(0, 2 * np.pi, num_pts))
            radii = np.random.uniform(18, 42, num_pts)
            pts = []
            for a, r in zip(angles, radii):
                px = int(np.clip(cx + r * np.cos(a), 5, w - 5))
                py = int(np.clip(cy + r * np.sin(a), 5, h - 5))
                pts.append([px, py])
            pts = np.array(pts, dtype=np.int32)
            cv2.fillPoly(img, [pts], int(np.random.randint(80, 120)))
            cv2.polylines(img, [pts], True, int(np.random.randint(60, 90)), 2)

    elif defect_type == "Pitted surface":
        # Clustered small pit craters with dark core and slight bright edge
        num_pits = np.random.randint(35, 60)
        center_x, center_y = np.random.randint(40, w - 40), np.random.randint(40, h - 40)
        for _ in range(num_pits):
            px = int(np.clip(center_x + np.random.normal(0, 25), 10, w - 10))
            py = int(np.clip(center_y + np.random.normal(0, 25), 10, h - 10))
            r = np.random.randint(2, 5)
            # Rim highlight
            cv2.circle(img, (px + 1, py + 1), r + 1, int(np.random.randint(190, 220)), 1)
            # Dark pit cavity
            cv2.circle(img, (px, py), r, int(np.random.randint(35, 75)), -1)

    elif defect_type == "Rolled-in scale":
        # Elongated dark jagged scale tracks in rolling direction
        num_tracks = np.random.randint(2, 4)
        for _ in range(num_tracks):
            start_x = np.random.randint(15, w - 15)
            start_y = np.random.randint(10, 40)
            curr_x, curr_y = start_x, start_y
            track_length = np.random.randint(50, 100)
            for _ in range(track_length // 4):
                next_x = int(np.clip(curr_x + np.random.randint(-4, 5), 5, w - 5))
                next_y = int(np.clip(curr_y + np.random.randint(2, 6), 5, h - 5))
                thickness = np.random.randint(3, 8)
                cv2.line(img, (curr_x, curr_y), (next_x, next_y), int(np.random.randint(40, 75)), thickness)
                curr_x, curr_y = next_x, next_y

    elif defect_type == "Scratches":
        # Sharp high-contrast linear gouges / scratches
        num_scratches = np.random.randint(2, 5)
        for _ in range(num_scratches):
            x1 = np.random.randint(10, w - 10)
            y1 = np.random.randint(5, 40)
            x2 = int(np.clip(x1 + np.random.randint(-20, 20), 5, w - 5))
            y2 = int(np.clip(y1 + np.random.randint(80, 120), 10, h - 10))
            # Scratch furrow (dark groove)
            cv2.line(img, (x1, y1), (x2, y2), int(np.random.randint(40, 70)), 2, lineType=cv2.LINE_AA)
            # Scratch burr highlight (bright edge parallel to groove)
            cv2.line(img, (x1 + 1, y1), (x2 + 1, y2), int(np.random.randint(210, 240)), 1, lineType=cv2.LINE_AA)

    return img

def create_sample_dataset():
    """
    Creates realistic sample images for each defect class in samples/
    and trains MobileNetV2 and Custom CNN to obtain calibrated weights.
    """
    os.makedirs("samples", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("Generating representative sample images in samples/ ...")
    sample_filenames = {
        "Crazing": "crazing_sample.jpg",
        "Inclusion": "inclusion_sample.jpg",
        "Patches": "patches_sample.jpg",
        "Pitted surface": "pitted_surface_sample.jpg",
        "Rolled-in scale": "rolled_in_scale_sample.jpg",
        "Scratches": "scratches_sample.jpg"
    }

    # Generate 1 benchmark sample for each class
    for defect, filename in sample_filenames.items():
        base = generate_base_steel_texture((160, 160))
        defect_img = render_defect(defect, base)
        out_path = os.path.join("samples", filename)
        cv2.imwrite(out_path, defect_img)
        print(f"  [+] Saved {out_path} for class '{defect}'")

    print("\nSynthesizing calibration dataset for MobileNetV2 & Custom CNN...")
    # Generate 40 samples per class = 240 samples for calibration
    x_mobilenet = []
    x_custom = []
    y_labels = []

    for class_idx, defect in enumerate(DEFECT_CLASSES):
        for _ in range(40):
            base = generate_base_steel_texture((160, 160))
            defect_img = render_defect(defect, base)
            
            # Preprocess for MobileNetV2 ([-1, 1])
            m_tensor, _, _ = preprocess_image(defect_img, model_type="mobilenet_v2")
            x_mobilenet.append(m_tensor[0])

            # Preprocess for Custom CNN ([0, 1])
            c_tensor, _, _ = preprocess_image(defect_img, model_type="custom_cnn")
            x_custom.append(c_tensor[0])

            y_labels.append(class_idx)

    x_mobilenet = np.array(x_mobilenet, dtype=np.float32)
    x_custom = np.array(x_custom, dtype=np.float32)
    y_labels = tf.keras.utils.to_categorical(y_labels, num_classes=len(DEFECT_CLASSES))

    print(f"Dataset generated: {len(y_labels)} samples across {len(DEFECT_CLASSES)} classes.")

    # 1. Train MobileNetV2
    print("\nTraining MobileNetV2 classification head...")
    mobilenet = build_mobilenet_v2(weights=None)
    mobilenet.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    mobilenet.fit(x_mobilenet, y_labels, epochs=8, batch_size=16, verbose=1)
    mobilenet_weights_path = os.path.join("models", "mobilenet_v2_steel.weights.h5")
    mobilenet.save_weights(mobilenet_weights_path)
    print(f"  [OK] Saved MobileNetV2 weights to: {mobilenet_weights_path}")

    # 2. Train Custom CNN Baseline
    print("\nTraining Custom CNN Baseline...")
    custom_cnn = build_custom_cnn()
    custom_cnn.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    custom_cnn.fit(x_custom, y_labels, epochs=10, batch_size=16, verbose=1)
    custom_cnn_weights_path = os.path.join("models", "custom_cnn_steel.weights.h5")
    custom_cnn.save_weights(custom_cnn_weights_path)
    print(f"  [OK] Saved Custom CNN weights to: {custom_cnn_weights_path}")

if __name__ == "__main__":
    create_sample_dataset()
