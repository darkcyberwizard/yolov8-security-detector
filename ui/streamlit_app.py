"""
streamlit_app.py — Streamlit UI for YOLOv8 Security Screenshot Detector.
Runs against the FastAPI backend on localhost:8000.
"""
import io
import base64
import requests
import streamlit as st
from PIL import Image

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Security Screenshot Detector",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 YOLOv8 Security Screenshot Detector")
st.caption("Detect security-relevant UI elements in screenshots for attack surface analysis.")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Detection Settings")
    conf = st.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05,
                     help="Minimum confidence to show a detection")
    iou  = st.slider("IoU Threshold", 0.1, 1.0, 0.45, 0.05,
                     help="Non-maximum suppression IoU threshold")

    st.divider()
    st.header("ℹ️ Model Info")
    try:
        info = requests.get(f"{API_BASE}/model/info", timeout=3).json()
        st.write(f"**Classes:** {info['num_classes']}")
        st.write(f"**Task:** {info['task']}")
        with st.expander("All classes"):
            for i, name in info["classes"].items():
                st.write(f"`{i}`: {name}")
    except Exception:
        st.warning("API not reachable. Start the FastAPI server first.")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📸 Single Image", "📦 Batch Upload", "🔗 API Demo"])

# ── Single Image Tab ───────────────────────────────────────────────────────────
with tab1:
    uploaded = st.file_uploader(
        "Upload a screenshot to analyse",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

    if uploaded:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(uploaded, use_column_width=True)

        with st.spinner("Running detection..."):
            resp = requests.post(
                f"{API_BASE}/detect",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                params={"conf": conf, "iou": iou},
                timeout=30,
            )

        if resp.status_code == 200:
            data = resp.json()
            with col2:
                st.subheader(f"Detections ({data['count']} found)")
                ann_bytes = base64.b64decode(data["annotated_image_b64"])
                st.image(Image.open(io.BytesIO(ann_bytes)), use_column_width=True)

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Objects Found",   data["count"])
            m2.metric("Inference Time",  f"{data['inference_ms']} ms")
            m3.metric("Model",           data["model_used"])
            m4.metric("Image Size",      f"{data['image_size']['width']}×{data['image_size']['height']}")

            if data["detections"]:
                st.subheader("Detection Details")
                st.dataframe(
                    [
                        {
                            "Class":      d["class_name"],
                            "Confidence": f"{d['confidence']:.2%}",
                            "BBox":       str(d["bbox"]),
                            "Area (px²)": d["area_px"],
                        }
                        for d in data["detections"]
                    ],
                    use_container_width=True,
                )

                # Security risk summary
                st.subheader("🛡️ Security Analysis")
                classes_found = {d["class_name"] for d in data["detections"]}
                risk_map = {
                    "password_field": "⚠️ Password field detected — check for autocomplete=off",
                    "file_upload":    "⚠️ File upload detected — potential unrestricted upload vulnerability",
                    "admin_panel":    "🚨 Admin panel detected — verify access controls",
                    "login_form":     "ℹ️ Login form detected — check for brute-force protection",
                    "error_message":  "ℹ️ Error message detected — may leak system information",
                    "input_field":    "ℹ️ Input fields detected — check for XSS/injection vectors",
                }
                findings = [v for k, v in risk_map.items() if k in classes_found]
                if findings:
                    for f in findings:
                        st.write(f)
                else:
                    st.success("No high-risk elements detected with current settings.")
        else:
            st.error(f"API error {resp.status_code}: {resp.text}")

# ── Batch Upload Tab ───────────────────────────────────────────────────────────
with tab2:
    st.subheader("Batch Detection")
    st.write("Upload up to 10 screenshots at once for bulk analysis.")

    batch_files = st.file_uploader(
        "Upload screenshots",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
    )

    if batch_files and st.button("Run Batch Detection", type="primary"):
        with st.spinner(f"Analysing {len(batch_files)} images..."):
            files = [
                ("files", (f.name, f.getvalue(), f.type))
                for f in batch_files
            ]
            resp = requests.post(
                f"{API_BASE}/detect/batch",
                files=files,
                params={"conf": conf, "iou": iou},
                timeout=60,
            )

        if resp.status_code == 200:
            data = resp.json()
            st.success(f"Analysed {data['total_images']} images")
            for res in data["batch_results"]:
                with st.expander(f"📄 {res['filename']} — {res['count']} detections ({res['inference_ms']} ms)"):
                    if res["detections"]:
                        st.dataframe(
                            [{"Class": d["class_name"], "Confidence": f"{d['confidence']:.2%}"} for d in res["detections"]],
                            use_container_width=True,
                        )
                    else:
                        st.write("No detections above threshold.")
        else:
            st.error(f"API error {resp.status_code}: {resp.text}")

# ── API Demo Tab ───────────────────────────────────────────────────────────────
with tab3:
    st.subheader("API Usage Examples")
    st.write("Copy these curl commands to use the API directly.")

    st.code("""# Single image detection
curl -X POST http://localhost:8000/detect \\
  -F "file=@screenshot.png" \\
  -F "conf=0.25"

# Batch detection
curl -X POST http://localhost:8000/detect/batch \\
  -F "files=@img1.png" \\
  -F "files=@img2.png"

# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/model/info
""", language="bash")

    st.write("Interactive API docs available at: http://localhost:8000/docs")
