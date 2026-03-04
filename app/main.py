"""
main.py — FastAPI application for YOLOv8 Security Screenshot Detector.

Endpoints:
    GET  /health          — liveness check
    GET  /model/info      — model metadata
    POST /detect          — detect objects in uploaded image
    POST /detect/batch    — detect objects in multiple images
    POST /detect/base64   — detect from base64-encoded image
"""
import io
import base64
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.config import MAX_IMAGE_SIZE, CONF_THRESHOLD, IOU_THRESHOLD
from app.detector import run_detection, get_model_info
from app.utils import load_image_from_bytes, draw_detections, image_to_base64

app = FastAPI(
    title="YOLOv8 Security Screenshot Detector",
    description=(
        "Detects security-relevant UI elements in screenshots using YOLOv8. "
        "Fine-tuned for cybersecurity education and attack surface analysis."
    ),
    version="1.0.0",
)


# ── Schemas ────────────────────────────────────────────────────────────────────

class DetectionResult(BaseModel):
    detections:     list
    count:          int
    model_used:     str
    inference_ms:   float
    image_size:     dict
    conf_threshold: float
    iou_threshold:  float

class DetectionWithImageResult(DetectionResult):
    annotated_image_b64: str   # JPEG base64 of annotated image

class Base64Request(BaseModel):
    image_b64:  str
    conf:       Optional[float] = CONF_THRESHOLD
    iou:        Optional[float] = IOU_THRESHOLD
    annotate:   Optional[bool]  = False


# ── Helpers ────────────────────────────────────────────────────────────────────

def _validate_and_load(data: bytes):
    if len(data) > MAX_IMAGE_SIZE:
        raise HTTPException(413, f"Image exceeds {MAX_IMAGE_SIZE // (1024*1024)}MB limit.")
    try:
        return load_image_from_bytes(data)
    except Exception:
        raise HTTPException(400, "Could not decode image. Supported formats: JPEG, PNG, WebP, BMP.")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model/info")
def model_info():
    return get_model_info()


@app.post("/detect", response_model=DetectionWithImageResult)
async def detect(
    file: UploadFile = File(..., description="Image file (JPEG/PNG/WebP/BMP)"),
    conf: float = Query(CONF_THRESHOLD, ge=0.01, le=1.0, description="Confidence threshold"),
    iou:  float = Query(IOU_THRESHOLD,  ge=0.01, le=1.0, description="IoU threshold"),
):
    """
    Detect security UI elements in an uploaded image.
    Returns JSON detections + base64-encoded annotated image.
    """
    data  = await file.read()
    img   = _validate_and_load(data)
    result = run_detection(img, conf=conf, iou=iou)

    annotated = draw_detections(img, result["detections"], [])
    result["annotated_image_b64"] = image_to_base64(annotated)
    return result


@app.post("/detect/batch")
async def detect_batch(
    files: List[UploadFile] = File(..., description="Multiple image files"),
    conf:  float = Query(CONF_THRESHOLD, ge=0.01, le=1.0),
    iou:   float = Query(IOU_THRESHOLD,  ge=0.01, le=1.0),
):
    """
    Detect objects in multiple images at once.
    Returns a list of detection results (without annotated images for efficiency).
    """
    if len(files) > 10:
        raise HTTPException(400, "Maximum 10 images per batch request.")

    results = []
    for f in files:
        data = await f.read()
        img  = _validate_and_load(data)
        res  = run_detection(img, conf=conf, iou=iou)
        res["filename"] = f.filename
        results.append(res)

    return {"batch_results": results, "total_images": len(results)}


@app.post("/detect/base64", response_model=DetectionWithImageResult)
async def detect_base64(req: Base64Request):
    """
    Detect objects in a base64-encoded image.
    Useful for frontend integrations that can't send multipart form data.
    """
    try:
        data = base64.b64decode(req.image_b64)
    except Exception:
        raise HTTPException(400, "Invalid base64 encoding.")

    img    = _validate_and_load(data)
    result = run_detection(img, conf=req.conf, iou=req.iou)

    if req.annotate:
        annotated = draw_detections(img, result["detections"], [])
        result["annotated_image_b64"] = image_to_base64(annotated)
    else:
        result["annotated_image_b64"] = ""

    return result
