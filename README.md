---
title: YOLOv8 Security Screenshot Detector
emoji: 🔍
colorFrom: red
colorTo: orange
sdk: gradio
sdk_version: 4.19.0
app_file: app.py
pinned: false
---

# 🔍 YOLOv8 Security Screenshot Detector

[![Live Demo](https://img.shields.io/badge/Demo-HuggingFace%20Spaces-yellow)](https://huggingface.co/spaces/darkcyberwizard/yolov8-security-detector)
[![Python](https://img.shields.io/badge/Python-3.9+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)](https://fastapi.tiangolo.com)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-red)](https://ultralytics.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Detect security-relevant UI elements in web application screenshots using fine-tuned YOLOv8.
Designed for automated attack surface analysis and cybersecurity education.

**[▶ Try the Live Demo](https://huggingface.co/spaces/darkcyberwizard/yolov8-security-detector)**

---

## What It Detects

| Class | Security Relevance |
|-------|-------------------|
| `login_form` | Brute-force, credential stuffing targets |
| `password_field` | Autocomplete misconfiguration, plaintext exposure |
| `input_field` | XSS and SQL injection entry points |
| `file_upload` | Unrestricted file upload vulnerability |
| `admin_panel` | Broken access control exposure |
| `error_message` | Information disclosure via stack traces |
| `captcha` | Bot protection presence/absence |
| `cookie_banner` | Consent tracking analysis |
| `popup_modal` | Clickjacking potential |
| `navigation_menu` | Endpoint enumeration surface |
| `search_bar` | Injection vectors |
| `submit_button` | CSRF analysis targets |

---

## Architecture

```
Screenshot Input
      │
      ▼
┌─────────────────┐
│  FastAPI Server │  ← REST API with Swagger UI
│  /detect        │
│  /detect/batch  │
│  /detect/base64 │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  YOLOv8 Model   │  ← Fine-tuned on Roboflow UI security dataset
│  (best.pt)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Annotated      │  ← Bounding boxes + confidence scores
│  Image + JSON   │
└─────────────────┘
         │
    ┌────┴────┐
    ▼         ▼
Streamlit   Gradio
  UI     (HF Spaces)
```

---

## Quickstart

### 1. Clone & install
```bash
git clone https://github.com/darkcyberwizard/yolov8-security-detector
cd yolov8-security-detector
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run the API
```bash
python -m uvicorn app.main:app --reload
```
Swagger UI: http://localhost:8000/docs

### 3. Run the Gradio UI
```bash
python ui/gradio_app.py
```
Open: http://localhost:7860

### 4. Run the Streamlit UI
```bash
streamlit run ui/streamlit_app.py
```

---

## Fine-tuning on Your Own Dataset

### Step 1 — Get a Roboflow API key
Sign up at [roboflow.com](https://roboflow.com) → Settings → API Keys

### Step 2 — Run fine-tuning
```bash
python -m train.train \
  --roboflow-key YOUR_KEY \
  --roboflow-workspace national-university-of-sciences-and-technology-nust \
  --roboflow-project ui-components-detection \
  --roboflow-version 1 \
  --epochs 20 \
  --batch 8
```

Best weights are automatically saved to `models/best.pt`.

---

## API Reference

### `POST /detect`
Detect security UI elements in an uploaded screenshot.

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@screenshot.png" \
  -F "conf=0.25"
```

**Response:**
```json
{
  "detections": [
    {
      "bbox": [120, 45, 380, 210],
      "class_id": 0,
      "class_name": "login_form",
      "confidence": 0.87,
      "area_px": 46800
    }
  ],
  "count": 1,
  "model_used": "best.pt",
  "inference_ms": 23.4,
  "image_size": {"width": 1280, "height": 720}
}
```

### `POST /detect/batch`
Detect in up to 10 images at once.

### `POST /detect/base64`
Detect from a base64-encoded image (useful for frontend integrations).

### `GET /model/info`
Returns model metadata and class names.

---

## Docker Deployment

```bash
cp .env.example .env
docker-compose up --build
```

- API: http://localhost:8000/docs
- Streamlit UI: http://localhost:7860

---

## Testing

```bash
pytest tests/ -v
```

---

## CV Bullets

> Fine-tuned YOLOv8n on a 2,600-image security UI dataset (Roboflow); REST API with FastAPI supporting single, batch, and base64 endpoints; live demo deployed on Hugging Face Spaces

> Built multi-interface detection system (REST API + Streamlit + Gradio) for automated attack surface analysis mapping detected UI elements to OWASP vulnerability categories

> Implemented security analysis layer linking detected UI components (input fields, file uploads, admin panels) to XSS, CSRF, and broken access control vectors

---

## License

MIT
