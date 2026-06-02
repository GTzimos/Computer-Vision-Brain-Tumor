"""Run inference on one or more images with the best trained model."""

import argparse
from pathlib import Path

from ultralytics import YOLO

from src.brain_tumor.utils import find_best_model


def predict(source: str, model_path: str | None = None, conf: float = 0.25) -> None:
    if model_path is None:
        best = find_best_model()
        if best is None:
            raise RuntimeError("No trained models found. Run train.py first.")
        model_path = str(best["path"])

    model = YOLO(model_path)
    results = model.predict(source=source, conf=conf, save=True)

    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            print(f"{r.path}: no detections")
            continue
        for box in boxes:
            cls_id = int(box.cls)
            label = model.names[cls_id]
            confidence = float(box.conf)
            print(f"{r.path}: {label} ({confidence:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brain tumor detection inference")
    parser.add_argument("source", help="Image path, directory, or glob pattern")
    parser.add_argument("--model", default=None, help="Path to model weights (default: best run)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()
    predict(args.source, args.model, args.conf)
