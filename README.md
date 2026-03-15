# 🦺 ConstructionGuard-AI — Real-Time Helmet Detection for Construction Sites

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?style=flat-square&logo=pytorch)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=flat-square&logo=opencv)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

**AI-powered PPE compliance detection system that identifies construction workers with and without safety helmets in real time.**

[Demo](#demo) · [Results](#results) · [Installation](#installation) · [Usage](#usage) · [Dataset](#dataset)

</div>

---

## 📌 Overview

ConstructionGuard-AI is a computer vision safety system built on **YOLOv8s** that detects PPE (Personal Protective Equipment) compliance on construction sites. The system processes video feeds and automatically flags workers not wearing safety helmets, enabling real-time enforcement of workplace safety regulations.

**Key capabilities:**
- Detects `helmet` ✅ (compliant) and `head` ❌ (violation) in real time
- Processes video files and outputs fully annotated results
- Generates a live analytics overlay with per-frame and cumulative counts
- Produces a detailed compliance report with violation timestamps
- Issues automatic safety verdicts: 🟢 Compliant / 🟡 Moderate Risk / 🔴 High Risk

---

## 🎯 Demo

| Helmet Detected ✅ | Violation Detected ❌ |
|---|---|
| Green bounding box + label | Red bounding box + WARNING banner |

**Output video features:**
- Real-time helmet and violation counters on HUD
- Cumulative detection totals (top-right)
- Live analytics chart (bottom-right) — last 120 frames
- Progress bar and FPS counter
- Flashing red violation alert banner when workers without helmets are detected

---

## 📊 Results

Trained on a merged dataset of **12,542 images** from two sources.

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| **helmet** | 0.943 | 0.867 | **93.1%** | 64.4% |
| **head (no helmet)** | 0.776 | 0.899 | **85.8%** | 56.7% |
| Overall | 0.576 | 0.589 | 59.9%* | 40.5% |

> *Overall mAP is dragged down by the `person` class which was intentionally minimized during training. The two safety-critical classes (helmet and head) achieve strong results.

**Training summary:**
- Architecture: YOLOv8s (pretrained on COCO)
- Image size: 640 × 640
- Epochs: 77 (early stopping at patience=20)
- Best epoch: 57
- Model size: 22.5 MB

---

## 🗂️ Project Structure

```
ConstructionGuard-AI/
├── best.pt                   # Trained YOLOv8s weights
├── inference_video.py        # Video inference script (CLI)
├── notebooks/
│   ├── training.ipynb        # Full training pipeline (Kaggle)
│   └── inference_video.ipynb # Inference notebook (Kaggle)
├── input/                    # Sample input videos
├── inference results/        # Output annotated videos
├── model results/            # Training curves, confusion matrix, eval plots
│   ├── training_curves.png
│   ├── evaluation_plots.png
│   └── dataset_statistics.png
└── tools/                    # Utility scripts
```

---

## 📦 Dataset

Two datasets merged and balanced for training:

| Source | Images | Classes | Format |
|---|---|---|---|
| [Hard Hat Detection](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection) (Kaggle) | 5,000 | helmet, head, person | Pascal VOC XML |
| [SHWD](https://universe.roboflow.com/zayed-uddin-chowdhury-ghymx/safety-helmet-wearing-dataset) (Roboflow) | 7,542 | hat, person | YOLO TXT |
| **Merged + Balanced** | **12,542** | helmet, head, person | YOLO TXT |

**Class schema after merge:**
- `0` = `helmet` — worker wearing safety helmet ✅
- `1` = `head` — worker NOT wearing helmet ❌ (violation)
- `2` = `person` — full body detection 👷

**Balancing strategy:** SHWD `person` annotations stripped (dominated at 74%), `head` class oversampled 3× to address 4.7:1 imbalance. Final ratio: helmet 63.7% / head 34.3% / person 2.1%.

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/QadeerDev/ConstructionGuard-AI.git
cd ConstructionGuard-AI

# Install dependencies
pip install ultralytics opencv-python torch
```

**Requirements:**
- Python 3.10+
- PyTorch 2.0+
- Ultralytics 8.x
- OpenCV 4.x

---

## 🚀 Usage

### Video Inference (CLI)

```bash
python inference_video.py \
    --model best.pt \
    --video input/construction_site.mp4 \
    --output inference_results/output_annotated.mp4 \
    --conf 0.40 \
    --iou 0.45
```

**Arguments:**

| Argument | Default | Description |
|---|---|---|
| `--model` | required | Path to `best.pt` weights |
| `--video` | required | Path to input `.mp4` video |
| `--output` | auto | Output video path (optional) |
| `--conf` | `0.40` | Confidence threshold |
| `--iou` | `0.45` | NMS IOU threshold |
| `--show` | False | Display video while processing |

### Python API

```python
from inference_video import run_inference

results = run_inference(
    model_path  = 'best.pt',
    video_path  = 'input/construction_site.mp4',
    output_path = 'output_annotated.mp4',
    conf        = 0.40,
)

print(f"Compliance rate : {results['compliance_rate']:.1f}%")
print(f"Total violations: {results['total_head']}")
```

### Sample Output

```
============================================================
  ConstructionGuard-AI — Helmet Detection Inference
============================================================
✅ Model loaded  : YOLOv8s
✅ Device        : CUDA
✅ Conf threshold: 0.4

🎬 Input video   : construction_site.mp4
✅ Resolution    : 1920x1080
✅ Source FPS    : 30.0
✅ Total frames  : 900

  [100.0%] Frame   900/ 900  |  Helmets: 11  Violations: 0  |  FPS: 24.3

============================================================
  📋 DETECTION REPORT — ConstructionGuard-AI
============================================================
  ✅ Total helmets detected   : 7,335
  ❌ Total violations detected: 89
  📊 Compliance rate  : 98.8%
  ⚠️  Violation rate   : 1.2%
  🚨 Frames with violations: 89/607 (14.7%)

  🟢 VERDICT: SITE COMPLIANT — Helmet usage > 90%
============================================================
```

---

## 🏗️ Training Pipeline

The full training pipeline is available in `notebooks/training.ipynb`. Key steps:

1. **Dataset download** — Kaggle (mounted) + SHWD via Roboflow API
2. **Format conversion** — Pascal VOC XML → YOLO TXT
3. **Dataset inspection** — class distribution, imbalance detection, label verification
4. **Merge & balance** — unified class schema, SHWD person stripping, head 3× oversampling
5. **Train YOLOv8s** — 100 epochs, cosine LR, mosaic augmentation, early stopping
6. **Evaluation** — confusion matrix, PR curve, per-class mAP on held-out test set

---

## 📈 Training Curves

Training converged at epoch 57 with best mAP@50 of **59.9%** overall (**93.1% helmet, 85.8% head**). Both box loss and class loss show smooth, consistent descent — no overfitting observed.

---

## 🔧 Configuration

Key parameters in `inference_video.py`:

```python
CONF_THRESHOLD = 0.40   # Lower = more detections, higher = fewer false positives
IOU_THRESHOLD  = 0.45   # NMS overlap threshold
SKIP_PERSON    = True   # Skip person class (not relevant for safety enforcement)
```

---

## 👤 Author

**Muhammad Qadeer** — AI/ML Engineer  
[![GitHub](https://img.shields.io/badge/GitHub-QadeerDev-black?style=flat-square&logo=github)](https://github.com/QadeerDev)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-qadeerjutt-blue?style=flat-square&logo=linkedin)](https://linkedin.com/in/qadeerjutt)

---

## 📄 License

This project is licensed under the MIT License.
