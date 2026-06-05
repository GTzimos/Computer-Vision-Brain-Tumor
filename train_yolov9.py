"""YOLOv9 training from scratch — 150 epochs, max 2 hours."""

import logging
import multiprocessing as mp
import shutil
from pathlib import Path

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_YAML    = Path("BrainTumor/BrainTumorYolov9/data.yaml")
MODEL        = "yolov9c.pt"   # downloads pretrained weights; trains from scratch via pretrain=True (transfer)
RUN_NAME     = "train-yolov9-run-1"
EPOCHS       = 150
TIME_LIMIT   = 2.0            # hours — ultralytics stops cleanly when reached
IMGSZ        = 512
BATCH        = 16
WORKERS      = 2
DEVICE       = 0
PATIENCE     = 9999           # disable early stopping
LR0          = 0.0001
OPTIMIZER    = "AdamW"
BOX          = 10.0
CLS          = 1.0
MOSAIC       = 0.0


def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml not found: {DATA_YAML}")

    logger.info("Loading YOLOv9 model: %s", MODEL)
    model = YOLO(MODEL)

    logger.info("Starting training — %d epochs, %.1f h time limit", EPOCHS, TIME_LIMIT)
    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        time=TIME_LIMIT,
        imgsz=IMGSZ,
        batch=BATCH,
        optimizer=OPTIMIZER,
        lr0=LR0,
        box=BOX,
        cls=CLS,
        mosaic=MOSAIC,
        device=DEVICE,
        workers=WORKERS,
        patience=PATIENCE,
        resume=False,
        name=RUN_NAME,
    )

    logger.info("Evaluating on test set...")
    test_results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        plots=True,
        save=True,
        name=f"{RUN_NAME}_test",
    )

    m = test_results.results_dict
    logger.info("====== TEST SET METRICS ======")
    logger.info("Precision : %.4f", m["metrics/precision(B)"])
    logger.info("Recall    : %.4f", m["metrics/recall(B)"])
    logger.info("mAP50     : %.4f", m["metrics/mAP50(B)"])
    logger.info("mAP50-95  : %.4f", m["metrics/mAP50-95(B)"])

    # Copy confusion matrices centrally
    plots_dir = Path("results/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = Path("runs/detect") / f"{RUN_NAME}_test"
    for cm_file, suffix in [
        ("confusion_matrix.png", ""),
        ("confusion_matrix_normalized.png", "_normalized"),
    ]:
        src = eval_dir / cm_file
        if src.exists():
            dst = plots_dir / f"confusion_matrix_{RUN_NAME}_test{suffix}.png"
            shutil.copy2(src, dst)
            logger.info("Confusion matrix → %s", dst)


if __name__ == "__main__":
    mp.freeze_support()
    main()
