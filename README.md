# ROAD DAMAGE DETECTION AND SEVERITY ANALYSIS USING DIGITAL IMAGE PROCESSING

A robust, transparent, classical Computer Vision system for detecting and assessing road surface damage candidates (potholes and cracks) from photographs and video clips.

Built entirely using deterministic Digital Image Processing (DIP) techniques: **No deep learning, no pretrained models, no external APIs**.

---

## ⚠️ Mandatory Scientific & Ethical Disclaimer

> **"Results are unverified candidate regions and estimated relative severity from classical image processing. They may include false positives (shadows, patches, stains) or miss real damage. Depth and real-world size cannot be measured reliably without calibration. Manual inspection is required."**

---

## Tech Stack (Strictly Classical DIP)

- **Python**: 3.10+
- **OpenCV**: `opencv-python-headless` (deterministic spatial filtering, morphological operations, contours, transforms)
- **NumPy**: Matrix computations, vectorized thinning, and metric aggregations
- **Streamlit**: Interactive web dashboard
- **Pillow**: Image formatting and container conversions
- **Matplotlib**: Headless technical charts and diagnostic grids

No TensorFlow, PyTorch, YOLO, external inference engines, or cloud APIs are utilized.

---

## Architecture & Project Structure

```text
road_damage_severity_analysis/
├── app.py                     # Professional Streamlit web dashboard
├── config.py                  # All thresholds, sensitivity presets, severity weights
├── requirements.txt           # Verified dependencies
├── README.md                  # Comprehensive technical documentation
├── .gitignore                 # Standard clean Git exclusions
├── modules/
│   ├── __init__.py
│   ├── validators.py          # File integrity, byte decode, codec & error handling
│   ├── preprocessing.py       # Modular DIP pipeline functions (blur, CLAHE, Canny, etc.)
│   ├── detection.py           # Contour extraction & geometric shape classification
│   ├── severity.py            # Mathematical severity scoring & Road Surface Damage Index
│   ├── tracker.py             # Multi-frame object tracking & video deduplication
│   ├── visualization.py       # High-contrast annotation & Matplotlib plots
│   ├── image_processor.py     # End-to-end photo processing pipeline
│   ├── video_processor.py     # End-to-end video processing pipeline & codec fallback
│   └── report.py              # Exportable reports (TXT, CSV, JSON)
├── tests/
│   ├── test_preprocessing.py  # Unit tests for preprocessing operators
│   ├── test_detection.py      # Unit tests for shape metrics & classification
│   ├── test_severity.py       # Unit tests for skeletonization, width & severity
│   ├── test_tracker.py        # Unit tests for IoU, tracking & deduplication
│   └── test_validators.py     # Unit tests for file validation & error safety
└── sample_data/
    ├── generate_samples.py    # Synthetic road data generator
    ├── sample_pothole.jpg     # Test photo with candidate pothole
    ├── sample_crack.jpg       # Test photo with candidate crack
    ├── sample_combined.png    # Test photo with multiple defects
    └── sample_road_clip.mp4   # Test video simulating roadway progression
```

---

## Core Features

### 1. Photo Analysis (JPG, JPEG, PNG)
- Segments candidate potholes and cracks using edge gradients, local luminance valleys, and morphological closing.
- Highlights candidates with color-coded bounding boxes, semi-transparent contour overlays, and severity badges:
  - 🟠 **Orange**: Candidate Pothole
  - 🔵 **Cyan**: Candidate Crack
  - 🟢 **Green / 🟠 Amber / 🔴 Red**: Low, Moderate, High severity level
- Side-by-side comparison of original and annotated image.
- Intermediate diagnostic grid showing all 6 DIP pipeline stages.

### 2. Video Analysis & Tracking Deduplication (MP4, AVI, MOV)
- Reads video streams frame-by-frame with configurable frame-skipping (1 to 8 frames) for optimal processing throughput.
- **Avoids Double-Counting**: Implements multi-object tracking (`RegionTracker`) using Euclidean centroid distance ($\le 65\text{px}$) and bounding box IoU ($\ge 0.15$) with a 5-frame missed tolerance.
- Reports both **Total Raw Detections** and **Unique Tracked Candidates**.
- For each unique tracked defect, calculates representative severity using the **median score across its observation lifetime**, eliminating single-frame lighting flicker.
- Writes annotated video output with browser-compatible H.264 fallback (`avc1` $\rightarrow$ `H264` $\rightarrow$ `mp4v`), notifying the user if local player playback is recommended.

### 3. Transparent Severity Analysis & Physical Measurements
All severity ratings are calculated deterministically from real 2D physical measurements (0 to 100):

#### Candidate Potholes:
$$\text{Score}_{\text{pothole}} = 0.35 S_{\text{area}} + 0.25 S_{\text{contrast}} + 0.20 S_{\text{edges}} + 0.20 S_{\text{irreg}}$$
1. **Relative Area ($35\%$)**: Percentage of analyzed road surface occupied by the depression.
2. **Intensity Contrast ($25\%$)**: Mean photometric difference between cavity interior and surrounding pavement ring.
3. **Internal Edge Density ($20\%$)**: Concentration of high-frequency Canny gradient edges inside the cavity (indicating rough rubble/fracture).
4. **Irregularity ($20\%$)**: Composite penalty combining non-circularity $(1 - \text{Circularity})$ and non-solidity $(1 - \text{Solidity})$.

#### Candidate Cracks:
$$\text{Score}_{\text{crack}} = 0.35 S_{\text{len}} + 0.25 S_{\text{width}} + 0.20 S_{\text{density}} + 0.20 S_{\text{spread}}$$
1. **Skeleton Length ($35\%$)**: 1-pixel medial axis length derived via vectorized Zhang-Suen morphological thinning.
2. **Estimated Average Width ($25\%$)**: Transverse width computed via Euclidean Distance Transform along the medial axis.
3. **Crack Density ($20\%$)**: Ratio of crack pixels to bounding envelope area.
4. **Branching & Spatial Spread ($20\%$)**: Topological junction fork count and diagonal spatial span across the pavement.

#### Road Surface Damage Index (RSDI):
$$\text{RSDI} = 0.50 \times \min(100, \text{Damage Area \%} \times 4.0) + 0.50 \times \text{Mean Severity}$$
- **0.0 – 25.0**: Good (Candidate minor wear)
- **25.1 – 50.0**: Fair (Candidate moderate wear)
- **50.1 – 75.0**: Poor (Candidate substantial damage)
- **75.1 – 100.0**: Critical (Candidate severe degradation)

### 4. Real-World Scale Calibration
- By default, all metrics are reported in **pixels and percentages**.
- Users can optionally enter a ground scale ($\text{cm per pixel}$) in the sidebar.
- Only then are approximate real-world measurements ($\text{cm}^2$, $\text{cm}$, $\text{mm}$) rendered, explicitly labeled *"approximate, depends on user-supplied scale"*.

### 5. Multi-Format Technical Reports
- **TXT**: Technical inspection report with full metadata, parameters, counts, per-region table, formula breakdown, and disclaimer.
- **CSV**: Spreadsheet-ready table with bounding coordinates, geometric metrics, severity, and confidence.
- **JSON**: Machine-readable structured payload.

---

## Installation & Quickstart

### 1. Prerequisites
Ensure Python 3.10 or higher is installed on your system.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Unit Test Suite
```bash
python -m unittest discover -s tests
```
*All 28 automated unit tests verify preprocessing, detection, severity math, tracking deduplication, and input validators.*

### 4. Generate Sample Test Media (Optional)
```bash
python sample_data/generate_samples.py
```

### 5. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Open your web browser at `http://localhost:8501`.

---

## Honesty & Limitations Rules

1. **No Fake Results**: Every number, contour, and score is computed in real time from deterministic pixel matrices.
2. **Candidate Regions Only**: Classical 2D computer vision segments contrast and gradient anomalies. It cannot guarantee discrimination between actual asphalt fractures and shadows, oil stains, pavement patches, manhole covers, or paint markings.
3. **Depth Impossibility**: Depth cannot be measured from a single monocular 2D photograph.
4. **Confidence Rating**: Classical DIP cannot achieve certified confidence; all regions are classified as **Medium** or **Low** confidence based on geometric consistency.
