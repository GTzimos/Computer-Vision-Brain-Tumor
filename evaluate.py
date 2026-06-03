"""Standalone evaluation of the best trained model on the test set."""

import argparse
import logging
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from src.brain_tumor.config import TrainConfig
from src.brain_tumor.utils import find_best_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PLOTS_DIR = Path("results/plots")


def _resolve_device(device: str | int | None) -> str | int:
    if not torch.cuda.is_available():
        return "cpu"
    if device is not None:
        return device
    return 0


def evaluate(
    model_path: str | None = None,
    split: str = "test",
    device: str | int | None = None,
) -> None:
    cfg = TrainConfig()
    run_name: str
    eval_device = _resolve_device(device)

    if model_path is None:
        best = find_best_model()
        if best is None:
            raise RuntimeError("No trained models found. Run train.py first.")
        model_path = str(best["path"])
        run_name = best["name"]
        logger.info("Using best model: %s (mAP50=%.4f)", run_name, best["mAP50"])
    else:
        run_name = Path(model_path).parent.parent.name

    eval_run_name = f"eval-{run_name}-{split}"

    model = YOLO(model_path)
    results = model.val(
        data=str(cfg.data),
        split=split,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        device=eval_device,
        workers=cfg.workers,
        plots=True,
        save=True,
        name=eval_run_name,
    )

    m = results.results_dict
    logger.info("====== %s SET METRICS ======", split.upper())
    logger.info("Precision : %.4f", m["metrics/precision(B)"])
    logger.info("Recall    : %.4f", m["metrics/recall(B)"])
    logger.info("mAP50     : %.4f", m["metrics/mAP50(B)"])
    logger.info("mAP50-95  : %.4f", m["metrics/mAP50-95(B)"])

    # Copy confusion matrices to results/plots/ for central access
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_dir = Path("runs/detect") / eval_run_name
    for cm_file in ["confusion_matrix.png", "confusion_matrix_normalized.png"]:
        src = eval_dir / cm_file
        if src.exists():
            dst = PLOTS_DIR / f"confusion_matrix_{run_name}_{split}.png" if cm_file == "confusion_matrix.png" \
                else PLOTS_DIR / f"confusion_matrix_{run_name}_{split}_normalized.png"
            shutil.copy2(src, dst)
            logger.info("Confusion matrix saved → %s", dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate brain tumor detection model")
    parser.add_argument("--model", default=None, help="Path to model weights (default: best run)")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Dataset split")
    parser.add_argument("--device", default=None, help="Device to run evaluation on (default: auto)")
    args = parser.parse_args()
    evaluate(args.model, args.split, args.device)
