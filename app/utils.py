import io
import base64
from typing import Tuple
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# Colour palette for bounding boxes (one per class index)
COLOURS = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
    "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#85C1E9",
    "#F0B27A", "#82E0AA",
]

def load_image_from_bytes(data: bytes) -> Image.Image:
    """Load a PIL image from raw bytes."""
    return Image.open(io.BytesIO(data)).convert("RGB")

def image_to_base64(img: Image.Image, fmt: str = "JPEG") -> str:
    """Encode a PIL image to a base64 string."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def draw_detections(
    img: Image.Image,
    detections: list,
    class_names: list,
) -> Image.Image:
    """
    Draw bounding boxes and labels on the image.

    detections: list of dicts with keys:
        bbox   - [x1, y1, x2, y2] in pixel coords
        class_id  - int
        class_name - str
        confidence - float
    """
    out = img.copy()
    draw = ImageDraw.Draw(out)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cls_id  = det["class_id"] % len(COLOURS)
        colour  = COLOURS[cls_id]
        label   = f"{det['class_name']} {det['confidence']:.2f}"

        # Box
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=3)

        # Label background
        text_bbox = draw.textbbox((x1, y1 - 20), label, font=font)
        draw.rectangle(text_bbox, fill=colour)
        draw.text((x1, y1 - 20), label, fill="white", font=font)

    return out

def resize_for_display(img: Image.Image, max_dim: int = 800) -> Image.Image:
    """Resize image so neither dimension exceeds max_dim."""
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
