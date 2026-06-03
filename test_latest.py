"""Run validation only on the most recent training run's weights.

Usage: python test_latest.py
"""
import logging
from pathlib import Path

from ultralytics import YOLO

from src.brain_tumor.config import TrainConfig
from src.brain_tumor.utils import find_latest_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    cfg = TrainConfig()
    latest = find_latest_model()
    if not latest:
        logger.error("No recent training run with weights found under runs/detect")
        return 1

    weights_path = latest["path"]
    logger.info("Using weights from latest run: %s (%s)", latest["name"], weights_path)

    model = YOLO(str(weights_path))

    logger.info("Running validation on test split...")
    results = model.val(
        data=str(cfg.data),
        split="test",
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        device=cfg.device,
        workers=cfg.workers,
        name=f"{latest['name']}_test",
    )

    m = results.results_dict
    logger.info("====== TEST SET METRICS for %s ======", latest["name"])
    logger.info("Precision : %.4f", m["metrics/precision(B)"])
    logger.info("Recall    : %.4f", m["metrics/recall(B)"])
    logger.info("mAP50     : %.4f", m["metrics/mAP50(B)"])
    logger.info("mAP50-95  : %.4f", m["metrics/mAP50-95(B)"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
