"""
gradio_app.py — Gradio UI for HuggingFace Spaces deployment.
Runs inference directly (no FastAPI needed) for zero-dependency Spaces deploy.
"""
import io
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import gradio as gr
from PIL import Image

from app.detector import run_detection, get_model_info
from app.utils import draw_detections


def detect(image: Image.Image, conf: float, iou: float):
    if image is None:
        return None, "Please upload an image.", ""

    result = run_detection(image, conf=conf, iou=iou)
    annotated = draw_detections(image, result["detections"], [])

    # Build summary text
    lines = [
        f"**{result['count']} object(s) detected** in {result['inference_ms']} ms",
        f"Model: `{result['model_used']}`",
        "",
    ]

    if result["detections"]:
        lines.append("| Class | Confidence | BBox |")
        lines.append("|-------|-----------|------|")
        for d in result["detections"]:
            lines.append(f"| {d['class_name']} | {d['confidence']:.2%} | {d['bbox']} |")

        # Security analysis
        lines += ["", "### 🛡️ Security Analysis"]
        classes_found = {d["class_name"] for d in result["detections"]}
        risk_map = {
            "password_field": "⚠️ Password field — check for autocomplete=off",
            "file_upload":    "⚠️ File upload — potential unrestricted upload vulnerability",
            "admin_panel":    "🚨 Admin panel — verify access controls",
            "login_form":     "ℹ️ Login form — check for brute-force protection",
            "error_message":  "ℹ️ Error message — may leak system information",
            "input_field":    "ℹ️ Input fields — check for XSS/injection vectors",
        }
        findings = [v for k, v in risk_map.items() if k in classes_found]
        if findings:
            lines += findings
        else:
            lines.append("✅ No high-risk elements detected at current threshold.")
    else:
        lines.append("No detections above threshold. Try lowering the confidence slider.")

    summary = "\n".join(lines)
    json_out = str(result["detections"])

    return annotated, summary, json_out


# ── Example images ─────────────────────────────────────────────────────────────
examples = [
    ["data/examples/login.png",  0.25, 0.45],
    ["data/examples/admin.png",  0.25, 0.45],
] if Path("data/examples").exists() else []


# ── Build UI ───────────────────────────────────────────────────────────────────
with gr.Blocks(title="YOLOv8 Security Detector", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
# 🔍 YOLOv8 Security Screenshot Detector
Detect security-relevant UI elements (login forms, password fields, admin panels, file uploads, etc.)
in screenshots for automated attack surface analysis.

> Built by [Nipuna Weeratunge](https://www.linkedin.com/in/nipunaw) |
> [GitHub](https://github.com/darkcyberwizard/yolov8-security-detector)
""")

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="Upload Screenshot")
            conf_slider = gr.Slider(0.1, 1.0, value=0.25, step=0.05, label="Confidence Threshold")
            iou_slider  = gr.Slider(0.1, 1.0, value=0.45, step=0.05, label="IoU Threshold")
            run_btn = gr.Button("🔍 Detect", variant="primary")

        with gr.Column(scale=1):
            img_output  = gr.Image(type="pil", label="Annotated Output")
            summary_out = gr.Markdown(label="Detection Summary")

    json_out = gr.Textbox(label="Raw JSON Detections", lines=5)

    run_btn.click(
        fn=detect,
        inputs=[img_input, conf_slider, iou_slider],
        outputs=[img_output, summary_out, json_out],
    )

    if examples:
        gr.Examples(examples=examples, inputs=[img_input, conf_slider, iou_slider])

    gr.Markdown("""
---
### How to use
1. Upload a website screenshot or UI image
2. Adjust confidence threshold (lower = more detections)
3. Click **Detect**
4. Review the annotated image and security analysis

### About
This model is fine-tuned on a security UI dataset from Roboflow to detect
elements relevant to web application security testing and cybersecurity education.
""")


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
