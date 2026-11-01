# 🔬 Steel Surface Defect Classification, Exact Boundary Shape & Spatial Localization

An industrial-grade computer vision application for detecting, classifying, segmenting, and spatially locating surface defects on hot-rolled and cold-rolled steel strips. Powered by **MobileNetV2** (transfer learning) and a **Custom CNN** baseline, trained and benchmarked on the **NEU Surface Defect Database**.

---

## 🌟 Key Highlights

- **6 Industrial Defect Classes**:
  - `Crazing (Cr)`: Fine micro-cracks and web-like surface fissures.
  - `Inclusion (In)`: Non-metallic impurities and slag particles embedded in the matrix.
  - `Patches (Pa)`: Irregular flaky oxide layers with texture anomalies.
  - `Pitted Surface (PS)`: Localized cavities, crater depressions, and pinholes.
  - `Rolled-in Scale (RS)`: Elongated dark mill scale tracks pressed during rolling.
  - `Scratches (Sc)`: Sharp linear abrasions and transverse gouges.
- **Exact Shape Boundary Delineation**:
  - Rather than generic circular blobs or loose bounding boxes, the system extracts **pixel-accurate polygonal contours hugging the EXACT physical geometry** of every defect (e.g. following fine crack networks, linear scratch furrows, flaky patch perimeters, or crater cavities).
  - Uses defect-specific physical morphology (directional line filters, black-hat / top-hat transforms, multi-scale illumination correction, and adaptive Otsu thresholding).
- **Comprehensive Spatial Defect Localization**:
  - Pinpoints the **exact location coordinates** of every detected defect island:
    - **Centroid**: $(X, Y)$ in pixel and normalized coordinates.
    - **Bounding Box**: $[X_{min}, Y_{min}, X_{max}, Y_{max}]$ framing the defect.
    - **Defect Dimensions**: Width $\times$ Height in pixels.
    - **Plate Surface Zone**: Quadrant position on the strip (`Center`, `Top-Left`, `Middle-Right`, etc.).
  - Visual target pins / crosshairs and coordinate badges on the inspection overlay.
  - Interactive CSV coordinate export and annotated image download.
- **Dual Deep Learning Models**:
  - **MobileNetV2**: Inverted residual depthwise separable architecture fine-tuned for high throughput and sub-50ms inference.
  - **Custom CNN**: 4-block baseline architecture for benchmark comparison.
- **Standardized Preprocessing**:
  - Converts input images to grayscale, resizes to **160 × 160 pixels**, replicates across 3 channels, and applies model-specific preprocessing.
- **Real-Time Performance Metrology**:
  - Millisecond-level inference latency measurement.
  - High-precision confidence scores & Altair horizontal class-wise probability distribution.
  - Defect cluster geometry: area ($px^2$), perimeter, centroid coordinates $(c_x, c_y)$, circularity, and plate coverage percentage.
- **Metallurgical Engineering Diagnostics**:
  - Detailed root causes, structural fatigue risks, and shop-floor mitigation guidelines for each defect.
- **Modern User Experience**:
  - Deep blue gradient background with glassmorphic cards and glowing neon detection button.
  - 6 built-in benchmark samples for instant 1-click testing.

---

## 📁 Repository Structure

```text
Steel Defect Detection/
├── .streamlit/
│   └── config.toml               # Streamlit theme (dark blue gradient palette)
├── models/
│   ├── __init__.py
│   ├── architecture.py           # MobileNetV2 & Custom CNN model builders
│   ├── gradcam.py                # Grad-CAM heatmap & variable boundary contour generator
│   ├── mobilenet_v2_steel.weights.h5 # Trained MobileNetV2 weights
│   └── custom_cnn_steel.weights.h5   # Trained Custom CNN weights
├── utils/
│   ├── __init__.py
│   ├── preprocessor.py           # Grayscale -> 160x160 -> 3ch -> model normalization
│   ├── defect_info.py            # Defect metadata, metallurgical causes & styling
│   └── visualizer.py             # Altair probability charts & visual cards
├── samples/                      # 6 representative test samples (one per defect class)
│   ├── crazing_sample.jpg
│   ├── inclusion_sample.jpg
│   ├── patches_sample.jpg
│   ├── pitted_surface_sample.jpg
│   ├── rolled_in_scale_sample.jpg
│   └── scratches_sample.jpg
├── app.py                        # Streamlit web application dashboard
├── train.py                      # Standalone training & evaluation pipeline
├── create_samples_and_train.py   # Benchmark sample & weight synthesizer
├── requirements.txt              # Production dependencies for cloud deployment
├── .gitignore
└── README.md
```

---

## 🚀 Quickstart & Local Installation

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/steel-defect-detection.git
cd steel-defect-detection
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🔬 Image Preprocessing & Boundary Extraction Pipeline

```
                       ┌────────────────────────┐
                       │  Uploaded Steel Image  │
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │ Convert to Grayscale   │
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │   Resize (160 × 160)   │
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │  Convert to 3 Channels │
                       └───────────┬────────────┘
                                   │
               ┌───────────────────┴───────────────────┐
               ▼                                       ▼
    ┌──────────────────────┐               ┌──────────────────────┐
    │ MobileNetV2 Norm     │               │ Custom CNN Norm      │
    │ [-1.0, +1.0]         │               │ [0.0, 1.0]           │
    └──────────┬───────────┘               └──────────┬───────────┘
               └───────────────────┬───────────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │     Model Forward      │
                       │ Softmax Classification │
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │   Grad-CAM Saliency    │
                       │ Last Conv Feature Map  │
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │ Local Contrast Fusion  │
                       │ & Adaptive Threshold   │
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │   Variable Boundary    │
                       │  Contour Extraction    │
                       └────────────────────────┘
```

---

## 🏋️ Training on Full NEU Surface Defect Database

To train or fine-tune both models on the complete NEU-CLS dataset:

1. Download the NEU Surface Defect Database from [NEU Surface Defect Database](http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html) or Kaggle.
2. Structure your dataset:
   ```text
   data/NEU-CLS/
   ├── Crazing/
   ├── Inclusion/
   ├── Patches/
   ├── Pitted surface/
   ├── Rolled-in scale/
   └── Scratches/
   ```
3. Run the training script:
   ```bash
   python train.py --data_dir data/NEU-CLS --model both --epochs 25 --batch_size 32
   ```

---

## 🌐 Streamlit Community Cloud Deployment

Follow these simple steps to deploy your application online for free:

1. **Push your code to GitHub**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Steel surface defect classification app"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/steel-defect-detection.git
   git push -u origin main
   ```
2. Navigate to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **"New app"**.
4. Select your repository: `steel-defect-detection`.
5. Set **Main file path** to: `app.py`.
6. Click **"Deploy!"**.
   Streamlit Cloud will automatically install packages from `requirements.txt` and launch your live application with a public URL!

---

## 📜 License
This project is licensed under the MIT License.
