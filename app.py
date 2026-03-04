"""
app.py — Hugging Face Spaces entry point.
Launches the Gradio UI directly.
"""
from ui.gradio_app import demo

if __name__ == "__main__":
    demo.launch()
