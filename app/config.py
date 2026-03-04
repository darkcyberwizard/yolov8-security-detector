import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

# Model settings
MODEL_PATH       = os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "best.pt"))
FALLBACK_MODEL   = "yolov8n.pt"          # Used if best.pt not found
CONF_THRESHOLD   = float(os.getenv("CONF_THRESHOLD", "0.25"))
IOU_THRESHOLD    = float(os.getenv("IOU_THRESHOLD", "0.45"))
MAX_DETECTIONS   = int(os.getenv("MAX_DETECTIONS", "100"))
IMG_SIZE         = int(os.getenv("IMG_SIZE", "640"))

# API settings
API_HOST         = os.getenv("API_HOST", "0.0.0.0")
API_PORT         = int(os.getenv("API_PORT", "8000"))
MAX_IMAGE_SIZE   = 10 * 1024 * 1024     # 10MB

# Security UI classes (for fine-tuned model)
# Falls back to COCO classes if using pretrained model
SECURITY_CLASSES = [
    "login_form",
    "password_field",
    "input_field",
    "submit_button",
    "file_upload",
    "admin_panel",
    "error_message",
    "captcha",
    "cookie_banner",
    "popup_modal",
    "navigation_menu",
    "search_bar",
]
