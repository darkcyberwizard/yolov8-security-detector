"""
train.py — Fine-tune YOLOv8 on a Roboflow security UI dataset.

Usage:
    python -m train.train --epochs 50 --batch 16
    python -m train.train --roboflow-key YOUR_KEY --epochs 100

The script will:
1. Download the dataset from Roboflow (or use a local dataset.yaml)
2. Fine-tune YOLOv8n (or specified model)
3. Save the best weights to models/best.pt
4. Print evaluation metrics
"""
import argparse
import shutil
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune YOLOv8 on security UI dataset")
    p.add_argument("--roboflow-key",  default=None,       help="Roboflow API key")
    p.add_argument("--roboflow-workspace", default="security-ui-detection")
    p.add_argument("--roboflow-project",   default="web-ui-security-elements")
    p.add_argument("--roboflow-version",   type=int, default=1)
    p.add_argument("--model",   default="yolov8n.pt", help="Base model to fine-tune")
    p.add_argument("--epochs",  type=int, default=50)
    p.add_argument("--batch",   type=int, default=16)
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--data",    default=None, help="Path to dataset.yaml (skip Roboflow download)")
    p.add_argument("--output",  default="models/best.pt", help="Where to save best weights")
    p.add_argument("--name",    default="security-detector", help="Run name for experiment tracking")
    return p.parse_args()


def download_roboflow_dataset(key: str, workspace: str, project: str, version: int) -> str:
    """Download dataset from Roboflow and return path to dataset.yaml."""
    try:
        from roboflow import Roboflow
    except ImportError:
        raise ImportError("Install roboflow: pip install roboflow")

    rf      = Roboflow(api_key=key)
    proj    = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download("yolov8")
    yaml_path = str(Path(dataset.location) / "data.yaml")
    print(f"[train] Dataset downloaded to: {dataset.location}")
    return yaml_path


def train(args):
    from ultralytics import YOLO

    # ── Get dataset ────────────────────────────────────────────────────────────
    if args.data:
        data_yaml = args.data
        print(f"[train] Using local dataset: {data_yaml}")
    elif args.roboflow_key:
        data_yaml = download_roboflow_dataset(
            args.roboflow_key,
            args.roboflow_workspace,
            args.roboflow_project,
            args.roboflow_version,
        )
    else:
        # Use the bundled dataset.yaml as a template
        data_yaml = "train/dataset.yaml"
        print(f"[train] No Roboflow key provided. Using {data_yaml}.")
        print("[train] To download a real dataset, pass --roboflow-key YOUR_KEY")

    # ── Train ──────────────────────────────────────────────────────────────────
    print(f"\n[train] Starting fine-tuning: {args.model} for {args.epochs} epochs")
    model = YOLO(args.model)

    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        name=args.name,
        patience=20,            # Early stopping
        save=True,
        plots=True,             # Save training plots
        val=True,
        augment=True,
        degrees=10.0,           # Rotation augmentation
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )

    # ── Save best weights ──────────────────────────────────────────────────────
    best_src = Path(f"runs/detect/{args.name}/weights/best.pt")
    if best_src.exists():
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_src, output)
        print(f"\n[train] ✅ Best weights saved to: {output}")
    else:
        print(f"[train] ⚠️  Could not find best.pt at {best_src}")

    # ── Evaluate ───────────────────────────────────────────────────────────────
    print("\n[train] Running validation on best weights...")
    val_results = model.val()
    print(f"[train] mAP50:    {val_results.box.map50:.4f}")
    print(f"[train] mAP50-95: {val_results.box.map:.4f}")
    print(f"[train] Precision: {val_results.box.mp:.4f}")
    print(f"[train] Recall:    {val_results.box.mr:.4f}")

    return results


if __name__ == "__main__":
    args = parse_args()
    train(args)
