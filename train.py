import csv
import logging
import multiprocessing as mp
import shutil
from datetime import datetime
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import pandas as pd
from ultralytics import YOLO

from src.brain_tumor.config import TrainConfig
from src.brain_tumor.utils import find_best_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
METRICS_CSV  = RESULTS_DIR / "test_metrics_history.csv"
PLOTS_DIR    = RESULTS_DIR / "plots"

METRIC_KEYS = [
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
]


def save_metrics_csv(run_name: str, m: dict) -> None:
    """Προσθέτει τα test metrics αυτού του run στο ιστορικό CSV."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not METRICS_CSV.exists()

    with open(METRICS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "run", "precision", "recall", "mAP50", "mAP50-95"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            run_name,
            f"{m['metrics/precision(B)']:.4f}",
            f"{m['metrics/recall(B)']:.4f}",
            f"{m['metrics/mAP50(B)']:.4f}",
            f"{m['metrics/mAP50-95(B)']:.4f}",
        ])

    logger.info("Metrics saved → %s", METRICS_CSV)


def plot_test_metrics(run_name: str, m: dict) -> None:
    """Δύο γραφήματα: bar chart τρέχοντος run + γραμμικό γράφημα ιστορικού."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    metric_labels  = ["Precision", "Recall", "mAP@50", "mAP@50-95"]
    metric_values  = [
        m["metrics/precision(B)"],
        m["metrics/recall(B)"],
        m["metrics/mAP50(B)"],
        m["metrics/mAP50-95(B)"],
    ]
    bar_colors = ["#457b9d", "#f4a261", "#e63946", "#2a9d8f"]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(f"Test Set Metrics — {run_name}", fontsize=13, fontweight="bold")

    bars = ax.bar(metric_labels, metric_values, color=bar_colors,
                  width=0.5, edgecolor="white")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.axhline(1.0, color="#aaaaaa", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bar, val in zip(bars, metric_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    out = PLOTS_DIR / f"test_metrics_{run_name}.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Bar chart saved → %s", out)

    if not METRICS_CSV.exists():
        return

    df = pd.read_csv(METRICS_CSV)
    if len(df) < 2:
        return  # χρειάζονται τουλάχιστον 2 runs για γραμμικό γράφημα

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Test Metrics History (all runs)", fontsize=13, fontweight="bold")

    cols   = ["precision", "recall", "mAP50", "mAP50-95"]
    colors = ["#457b9d", "#f4a261", "#e63946", "#2a9d8f"]
    x = range(len(df))

    for col, color in zip(cols, colors):
        ax.plot(x, df[col], marker="o", color=color, linewidth=2, label=col)

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["run"], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3, linestyle="--")

    out_hist = PLOTS_DIR / "test_metrics_history.png"
    fig.tight_layout()
    fig.savefig(out_hist, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("History chart saved → %s", out_hist)


def make_glioma_callback(class_idx: int, pos_weight: float):
    def _on_train_start(trainer) -> None:
        try:
            nc: int = trainer.model.nc
            pw = torch.ones(nc, device=trainer.device)
            pw[class_idx] = pos_weight
            trainer.criterion.bce_cls = torch.nn.BCEWithLogitsLoss(
                pos_weight=pw, reduction="none"
            )
            logger.info(
                "[glioma-focus] BCE pos_weight → class %d (glioma) = %.1f  "
                "(all others = 1.0)",
                class_idx,
                pos_weight,
            )
        except Exception as exc:
            logger.warning("[glioma-focus] Could not inject class weight: %s", exc)

    return _on_train_start


def train(cfg: TrainConfig | None = None) -> None:
    if cfg is None:
        cfg = TrainConfig()

    cfg.validate()

    if cfg.fast_mode:
        logger.info("Fast mode enabled: applying speed-oriented overrides")
        cfg.imgsz = min(cfg.imgsz, 512)
        cfg.batch = max(cfg.batch, 16)
        cfg.workers = max(cfg.workers, 8)
        cfg.patience = min(cfg.patience, 10)
        cfg.epochs = min(cfg.epochs, 300)

    if cfg.resume_from_best:
        best = find_best_model()
        if best:
            logger.info("Resuming from best previous run: %s", best["name"])
            logger.info("  mAP@50: %.4f | mAP@50-95: %.4f", best["mAP50"], best["mAP50-95"]) 
            model_path = best["path"]
        else:
            logger.warning("No prior runs found, starting from baseline %s", cfg.baseline_model)
            model_path = cfg.baseline_model
    else:
        logger.info("Starting training from baseline model (no resume): %s", cfg.baseline_model)
        model_path = cfg.baseline_model

    model = YOLO(model_path)

    if cfg.glioma_pos_weight != 1.0:
        model.add_callback(
            "on_train_start",
            make_glioma_callback(cfg.glioma_class_idx, cfg.glioma_pos_weight),
        )
        logger.info(
            "Glioma-focus enabled: class %d pos_weight=%.1f",
            cfg.glioma_class_idx,
            cfg.glioma_pos_weight,
        )

    logger.info("Starting training...")
    model.train(
        data=str(cfg.data),
        epochs=cfg.epochs,
        time=cfg.time,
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
        plots=True,
        save=True,
        name=f"{cfg.run_name}_test",
    )

    m = test_results.results_dict
    logger.info("====== TEST SET METRICS ======")
    logger.info("Precision : %.4f", m["metrics/precision(B)"])
    logger.info("Recall    : %.4f", m["metrics/recall(B)"])
    logger.info("mAP50     : %.4f", m["metrics/mAP50(B)"])
    logger.info("mAP50-95  : %.4f", m["metrics/mAP50-95(B)"])

    save_metrics_csv(cfg.run_name, m)
    plot_test_metrics(cfg.run_name, m)

    # Αντιγραφή confusion matrices στο results/plots/
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_dir = Path("runs/detect") / f"{cfg.run_name}_test"
    for cm_file, suffix in [
        ("confusion_matrix.png", ""),
        ("confusion_matrix_normalized.png", "_normalized"),
    ]:
        src = eval_dir / cm_file
        if src.exists():
            dst = PLOTS_DIR / f"confusion_matrix_{cfg.run_name}_test{suffix}.png"
            shutil.copy2(src, dst)
            logger.info("Confusion matrix saved → %s", dst)


if __name__ == "__main__":
    mp.freeze_support()
    train()
