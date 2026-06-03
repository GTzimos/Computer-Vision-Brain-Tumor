"""Run validation only on the most recent training run's weights.

Usage: python test_latest.py
"""
import logging
from pathlib import Path

import torch
from ultralytics import YOLO

from src.brain_tumor.config import TrainConfig
from src.brain_tumor.utils import find_latest_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _resolve_device(device: str | int | None) -> str | int:
    if not torch.cuda.is_available():
        return "cpu"
    if device is not None:
        return device
    return 0


def main(device: str | int | None = None):
    cfg = TrainConfig()
    eval_device = _resolve_device(device)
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
        device=eval_device,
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
