# ScanSureAI 🧠

**AI-powered brain tumor detection and classification system**

[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://tensorflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react)](https://react.dev)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

> ⚠️ **Medical Disclaimer:** This project is for research and educational purposes only. It is not a certified medical device and must not be used as a substitute for professional clinical diagnosis.

---

## Overview

ScanSureAI is a full-stack AI diagnostic system that classifies brain MRI scans into four categories using a fine-tuned EfficientNetB0 deep learning model. It provides instant predictions, confidence scores, probability breakdowns, and Grad-CAM saliency maps to visualize which regions of the MRI influenced the model's decision.

---

## Features

- 🔍 **4-Class MRI Classification** — Glioma, Meningioma, Pituitary Tumor, No Tumor
- 📊 **Confidence Scores** — Animated probability bars for all classes
- 🔥 **Grad-CAM Heatmaps** — Visual saliency maps highlighting tumor regions
- 🖼️ **Drag & Drop Upload** — Supports JPEG, PNG, BMP, TIFF, WebP
- 📋 **Clinical Report UI** — Risk level, AI explanation, clinical recommendations
- ⚡ **FastAPI Backend** — REST API with CORS, file validation, singleton model loading
- 🎨 **React + Tailwind Frontend** — Dark clinical dashboard with Framer Motion animations

---

## Model Performance

| Class       | Accuracy | Risk Level |
|-------------|----------|------------|
| Glioma      | 79.5%    | High       |
| Meningioma  | 93.8%    | Medium     |
| No Tumor    | 99.0%    | Low        |
| Pituitary   | 99.5%    | Medium     |
| **Overall** | **92.94%** | —        |

- **Architecture:** EfficientNetB0 (ImageNet pretrained)
- **Training:** Two-phase fine-tuning — frozen base (5 epochs) + top-50 layers unfrozen (30 epochs)
- **Dataset:** 5,712 MRI scans (augmented)
- **Input:** 224 × 224 RGB

---

## Tech Stack

| Layer     | Technology                          |
|-----------|-------------------------------------|
| Model     | TensorFlow / Keras, EfficientNetB0  |
| Backend   | FastAPI, Uvicorn, OpenCV            |
| Frontend  | React 19, Tailwind CSS, Framer Motion, Axios |
| Grad-CAM  | TensorFlow GradientTape + OpenCV JET colormap |

---

## Project Structure

```
ScanSureAI/
├── brain_tumor_api/          # FastAPI backend
│   ├── app.py                # API routes (/predict, /gradcam)
│   ├── model.py              # Model loader + EfficientNetPreprocess layer
│   ├── predict.py            # Inference pipeline
│   ├── gradcam.py            # Grad-CAM heatmap generation
│   ├── utils.py              # Image preprocessing helpers
│   └── requirements.txt
├── frontend-v2/              # React + Tailwind frontend
│   ├── src/
│   │   ├── App.jsx
│   │   └── components/
│   │       ├── HomePage.jsx
│   │       ├── DiagnosePage.jsx
│   │       ├── DiagnosisReport.jsx
│   │       ├── ConfidenceBars.jsx
│   │       ├── RiskBadge.jsx
│   │       ├── UploadBox.jsx
│   │       └── AnalysisSteps.jsx
│   ├── tailwind.config.js
│   └── package.json
├── train_clf.py              # Two-phase training script
├── predict_clf.py            # CLI inference
├── model_clf.py              # Model architecture
├── data_loader_clf.py        # Dataset utilities
└── checkpoints/              # Saved model weights (not tracked by git)
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/yskashi2006-ai/scansure.git
cd scansure
```

### 2. Install Python dependencies

```bash
pip install -r brain_tumor_api/requirements.txt
pip install opencv-python-headless
```

### 3. Download model checkpoint

Place `brain_tumor_clf_v2.h5` in the `checkpoints/` directory.  
*(Model weights are not tracked by git due to file size)*

### 4. Start the FastAPI backend

```bash
cd brain_tumor_api
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

API will be available at `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

### 5. Start the React frontend

```bash
cd frontend-v2
npm install
npm run dev
```

Frontend will be available at `http://localhost:5173`

---

## API Endpoints

| Method | Endpoint   | Description                              |
|--------|------------|------------------------------------------|
| GET    | `/`        | Health check                             |
| POST   | `/predict` | Classify MRI → `{prediction, confidence, probabilities}` |
| POST   | `/gradcam` | Grad-CAM → `{class, confidence, heatmap, overlay}` |

### Example

```bash
curl -X POST http://localhost:8000/predict \
     -F "file=@brain_mri.jpg"
```

```json
{
  "prediction": "glioma",
  "confidence": 0.9209,
  "probabilities": {
    "glioma": 0.9209,
    "meningioma": 0.0058,
    "notumor": 0.0001,
    "pituitary": 0.0732
  }
}
```

---

## Training

To retrain the model on your own dataset:

```bash
python train_clf.py \
  --train_dir "path/to/Training" \
  --test_dir  "path/to/Testing" \
  --epochs 30
```

Dataset structure expected:
```
Training/
├── glioma/
├── meningioma/
├── notumor/
└── pituitary/
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built with ❤️ for research and education. Not for clinical use.*
