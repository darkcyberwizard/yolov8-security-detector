"""
detector.py — YOLOv8 inference wrapper.

Loads the fine-tuned security model (models/best.pt) if available,
otherwise falls back to the pretrained YOLOv8n COCO model so the
API always works out of the box.
"""
import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.config import (
    MODEL_PATH, FALLBACK_MODEL,
    CONF_THRESHOLD, IOU_THRESHOLD,
    MAX_DETECTIONS, IMG_SIZE,
)

_model = None   # Singleton — loaded once at first request


def _load_model() -> YOLO:
    global _model
    if _model is not None:
        return _model

    model_path = Path(MODEL_PATH)
    if model_path.exists():
        print(f"[detector] Loading fine-tuned model: {model_path}")
        _model = YOLO(str(model_path))
    else:
        print(f"[detector] Fine-tuned model not found at {model_path}.")
        print(f"[detector] Falling back to pretrained {FALLBACK_MODEL}.")
        _model = YOLO(FALLBACK_MODEL)

    return _model


def run_detection(
    img: Image.Image,
    conf: float = CONF_THRESHOLD,
    iou:  float = IOU_THRESHOLD,
) -> Dict[str, Any]:
    """
    Run YOLOv8 inference on a PIL image.

    Returns a dict with:
        detections  - list of detection dicts
        model_used  - which model was loaded
        inference_ms - time taken in milliseconds
        image_size  - (width, height)
    """
    model = _load_model()

    t0 = time.perf_counter()
    results = model.predict(
        source=img,
        conf=conf,
        iou=iou,
        max_det=MAX_DETECTIONS,
        imgsz=IMG_SIZE,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000

    detections: List[Dict] = []
    result = results[0]

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_id   = int(box.cls[0].item())
        conf_val = float(box.conf[0].item())
        cls_name = model.names[cls_id]

        detections.append({
            "bbox":        [round(x1), round(y1), round(x2), round(y2)],
            "class_id":    cls_id,
            "class_name":  cls_name,
            "confidence":  round(conf_val, 4),
            "area_px":     round((x2 - x1) * (y2 - y1)),
        })

    # Sort by confidence descending
    detections.sort(key=lambda d: d["confidence"], reverse=True)

    return {
        "detections":    detections,
        "count":         len(detections),
        "model_used":    Path(model.ckpt_path).name if hasattr(model, "ckpt_path") else FALLBACK_MODEL,
        "inference_ms":  round(elapsed_ms, 2),
        "image_size":    {"width": img.width, "height": img.height},
        "conf_threshold": conf,
        "iou_threshold":  iou,
    }


def get_model_info() -> Dict[str, Any]:
    """Return metadata about the loaded model."""
    model = _load_model()
    return {
        "model_path":  MODEL_PATH,
        "classes":     model.names,
        "num_classes": len(model.names),
        "task":        model.task,
    }
