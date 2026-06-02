"""Main training entry point for brain tumor detection."""

import logging
import multiprocessing as mp

from ultralytics import YOLO

from src.brain_tumor.config import TrainConfig
from src.brain_tumor.utils import find_best_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train(cfg: TrainConfig | None = None) -> None:
    if cfg is None:
        cfg = TrainConfig()

    cfg.validate()

    best = find_best_model()
    if best:
        logger.info(f"Resuming from best previous run: {best['name']}")
        logger.info(f"  mAP@50: {best['mAP50']:.4f} | mAP@50-95: {best['mAP50-95']:.4f}")
        model_path = best["path"]
    else:
        logger.warning("No prior runs found, starting from baseline %s", cfg.baseline_model)
        model_path = cfg.baseline_model

    model = YOLO(model_path)

    logger.info("Starting training...")
    model.train(
        data=str(cfg.data),
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        optimizer=cfg.optimizer,
        lr0=cfg.lr0,
        box=cfg.box,
        cls=cfg.cls,
        mosaic=cfg.mosaic,
        device=cfg.device,
        workers=cfg.workers,
        patience=cfg.patience,
        name=cfg.run_name,
    )

    logger.info("Evaluating on test set...")
    test_results = model.val(
        data=str(cfg.data),
        split="test",
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        device=cfg.device,
        workers=cfg.workers,
        name=f"{cfg.run_name}_test",
    )

    m = test_results.results_dict
    logger.info("====== TEST SET METRICS ======")
    logger.info("Precision : %.4f", m["metrics/precision(B)"])
    logger.info("Recall    : %.4f", m["metrics/recall(B)"])
    logger.info("mAP50     : %.4f", m["metrics/mAP50(B)"])
    logger.info("mAP50-95  : %.4f", m["metrics/mAP50-95(B)"])


if __name__ == "__main__":
    mp.freeze_support()
    train()
