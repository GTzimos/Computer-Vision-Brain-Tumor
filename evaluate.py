"""Standalone evaluation of the best trained model on the test set."""

import argparse
import logging

from ultralytics import YOLO

from src.brain_tumor.config import TrainConfig
from src.brain_tumor.utils import find_best_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate(model_path: str | None = None, split: str = "test") -> None:
    cfg = TrainConfig()

    if model_path is None:
        best = find_best_model()
        if best is None:
            raise RuntimeError("No trained models found. Run train.py first.")
        model_path = str(best["path"])
        logger.info("Using best model: %s (mAP50=%.4f)", best["name"], best["mAP50"])

    model = YOLO(model_path)
    results = model.val(
        data=str(cfg.data),
        split=split,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        device=cfg.device,
        workers=cfg.workers,
    )

    m = results.results_dict
    logger.info("====== %s SET METRICS ======", split.upper())
    logger.info("Precision : %.4f", m["metrics/precision(B)"])
    logger.info("Recall    : %.4f", m["metrics/recall(B)"])
    logger.info("mAP50     : %.4f", m["metrics/mAP50(B)"])
    logger.info("mAP50-95  : %.4f", m["metrics/mAP50-95(B)"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate brain tumor detection model")
    parser.add_argument("--model", default=None, help="Path to model weights (default: best run)")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Dataset split")
    args = parser.parse_args()
    evaluate(args.model, args.split)
