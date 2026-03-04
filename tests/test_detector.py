"""
test_detector.py — Unit tests for the YOLOv8 security detector.
"""
import io
import json
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app
from app.utils import draw_detections, load_image_from_bytes, image_to_base64

client = TestClient(app)


def _make_image(width=640, height=480, colour=(255, 255, 255)) -> bytes:
    """Create a blank test image as bytes."""
    img = Image.new("RGB", (width, height), colour)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


# ── Health check ───────────────────────────────────────────────────────────────

def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ── Model info ─────────────────────────────────────────────────────────────────

def test_model_info():
    resp = client.get("/model/info")
    assert resp.status_code == 200
    data = resp.json()
    assert "classes" in data
    assert "num_classes" in data
    assert data["num_classes"] > 0


# ── Single detection ───────────────────────────────────────────────────────────

def test_detect_returns_valid_structure():
    img_bytes = _make_image()
    resp = client.post(
        "/detect",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "detections" in data
    assert "count" in data
    assert "inference_ms" in data
    assert "annotated_image_b64" in data
    assert isinstance(data["detections"], list)
    assert data["count"] == len(data["detections"])


def test_detect_confidence_threshold():
    """High confidence threshold should return fewer or equal detections."""
    img_bytes = _make_image()

    resp_low = client.post("/detect?conf=0.1",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")})
    resp_high = client.post("/detect?conf=0.9",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")})

    assert resp_low.status_code == 200
    assert resp_high.status_code == 200
    assert resp_low.json()["count"] >= resp_high.json()["count"]


def test_detect_invalid_file():
    resp = client.post(
        "/detect",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert resp.status_code == 400


def test_detect_large_file():
    """Files over 10MB should be rejected."""
    big = b"x" * (11 * 1024 * 1024)
    resp = client.post(
        "/detect",
        files={"file": ("big.jpg", big, "image/jpeg")},
    )
    assert resp.status_code == 413


# ── Batch detection ────────────────────────────────────────────────────────────

def test_batch_detect():
    imgs = [_make_image(colour=(i * 20, 100, 100)) for i in range(3)]
    files = [("files", (f"img{i}.jpg", img, "image/jpeg")) for i, img in enumerate(imgs)]
    resp = client.post("/detect/batch", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_images"] == 3
    assert len(data["batch_results"]) == 3


def test_batch_too_many_files():
    imgs = [_make_image() for _ in range(11)]
    files = [("files", (f"img{i}.jpg", img, "image/jpeg")) for i, img in enumerate(imgs)]
    resp = client.post("/detect/batch", files=files)
    assert resp.status_code == 400


# ── Base64 detection ───────────────────────────────────────────────────────────

def test_detect_base64():
    import base64
    img_bytes = _make_image()
    b64 = base64.b64encode(img_bytes).decode("utf-8")
    resp = client.post("/detect/base64", json={"image_b64": b64, "annotate": True})
    assert resp.status_code == 200
    data = resp.json()
    assert "detections" in data


def test_detect_base64_invalid():
    resp = client.post("/detect/base64", json={"image_b64": "not-valid-base64!!!"})
    assert resp.status_code == 400


# ── Utility functions ──────────────────────────────────────────────────────────

def test_draw_detections():
    img = Image.new("RGB", (640, 480), (255, 255, 255))
    detections = [{
        "bbox": [100, 100, 300, 200],
        "class_id": 0,
        "class_name": "login_form",
        "confidence": 0.85,
        "area_px": 20000,
    }]
    out = draw_detections(img, detections, [])
    assert out.size == img.size


def test_image_to_base64_roundtrip():
    img = Image.new("RGB", (100, 100), (128, 64, 32))
    b64 = image_to_base64(img)
    assert isinstance(b64, str)
    assert len(b64) > 0
    # Decode back
    import base64
    decoded = base64.b64decode(b64)
    recovered = Image.open(io.BytesIO(decoded))
    assert recovered.size == img.size
