"""Generate result plots for brain tumor detection experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

RUNS_DIR = Path("runs/detect")
OUT_DIR = Path("results/plots")
BEST_RUN = "train-018-glioma-strict-BEST"
CLASSES = ["glioma", "meningioma", "pituitary"]

# Runs με αρκετά epochs για ουσιαστική σύγκριση
COMPARE_RUNS = [
    "train-001-nano-baseline",
    "train-003-nano-30ep",
    "train-004-nano-100ep",
    "train-017-glioma-focus",
    "train-018-glioma-strict-BEST",
    "train-005-medium-scratch",
    "train-011-finetune-nano",
    "train-012-finetune-nano-v2",
]

COLORS = {
    "train-018-glioma-strict-BEST": "#e63946",
    "train-011-finetune-nano":      "#457b9d",
    "train-004-nano-100ep":         "#2a9d8f",
    "train-003-nano-30ep":          "#e9c46a",
    "train-017-glioma-focus":       "#f4a261",
    "train-005-medium-scratch":     "#a8dadc",
    "train-012-finetune-nano-v2":   "#8ecae6",
    "train-001-nano-baseline":      "#b5b5b5",
}

plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def load_run(name: str) -> pd.DataFrame | None:
    csv = RUNS_DIR / name / "results.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    df.columns = df.columns.str.strip()
    return df


def get_best_metrics(df: pd.DataFrame) -> dict:
    idx = df["metrics/mAP50(B)"].idxmax()
    row = df.loc[idx]
    return {
        "mAP50":     float(row["metrics/mAP50(B)"]),
        "mAP50-95":  float(row["metrics/mAP50-95(B)"]),
        "precision": float(row["metrics/precision(B)"]),
        "recall":    float(row["metrics/recall(B)"]),
        "epoch":     int(row["epoch"]),
        "total_epochs": len(df),
    }


# ─────────────────────────────────────────────
# 1. Training curves — best run
# ─────────────────────────────────────────────
def plot_training_curves() -> None:
    df = load_run(BEST_RUN)
    epochs = df["epoch"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f"Training Curves — {BEST_RUN}", fontsize=14, fontweight="bold", y=1.01)

    best_epoch = df["metrics/mAP50(B)"].idxmax()
    best_e = df.loc[best_epoch, "epoch"]

    def _vline(ax):
        ax.axvline(best_e, color="#e63946", linestyle=":", alpha=0.7, label=f"best (ep {best_e})")

    # Train losses
    ax = axes[0, 0]
    ax.plot(epochs, df["train/box_loss"], color="#2a9d8f", label="box")
    ax.plot(epochs, df["train/cls_loss"], color="#e9c46a", label="cls")
    ax.plot(epochs, df["train/dfl_loss"], color="#457b9d", label="dfl")
    _vline(ax)
    ax.set_title("Train Loss")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)

    # Val losses
    ax = axes[0, 1]
    ax.plot(epochs, df["val/box_loss"], color="#2a9d8f", label="box")
    ax.plot(epochs, df["val/cls_loss"], color="#e9c46a", label="cls")
    ax.plot(epochs, df["val/dfl_loss"], color="#457b9d", label="dfl")
    _vline(ax)
    ax.set_title("Validation Loss")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)

    # Train vs Val box loss
    ax = axes[0, 2]
    ax.plot(epochs, df["train/box_loss"], color="#2a9d8f", label="train box")
    ax.plot(epochs, df["val/box_loss"],   color="#e63946", label="val box")
    _vline(ax)
    ax.set_title("Box Loss: Train vs Val")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)

    # mAP50
    ax = axes[1, 0]
    ax.plot(epochs, df["metrics/mAP50(B)"], color="#e63946", linewidth=2)
    _vline(ax)
    ax.set_title("mAP@50")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1)

    # Precision & Recall
    ax = axes[1, 1]
    ax.plot(epochs, df["metrics/precision(B)"], color="#457b9d", label="Precision")
    ax.plot(epochs, df["metrics/recall(B)"],    color="#f4a261", label="Recall")
    _vline(ax)
    ax.set_title("Precision & Recall")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)

    # mAP50-95
    ax = axes[1, 2]
    ax.plot(epochs, df["metrics/mAP50-95(B)"], color="#2a9d8f", linewidth=2)
    _vline(ax)
    ax.set_title("mAP@50-95")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1)

    fig.tight_layout()
    out = OUT_DIR / "training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# 2. All runs comparison — horizontal bar chart
# ─────────────────────────────────────────────
def plot_runs_comparison() -> None:
    records = []
    for name in COMPARE_RUNS:
        df = load_run(name)
        if df is None:
            continue
        m = get_best_metrics(df)
        records.append({"name": name, **m})

    records.sort(key=lambda x: x["mAP50"])
    names   = [r["name"] for r in records]
    map50   = [r["mAP50"] for r in records]
    map5095 = [r["mAP50-95"] for r in records]
    colors  = [COLORS.get(n, "#aaaaaa") for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("All Runs — Best mAP Comparison", fontsize=14, fontweight="bold")

    y = np.arange(len(names))
    h = 0.6

    for ax, values, title, xlim in [
        (axes[0], map50,   "mAP@50",    (0.6, 1.0)),
        (axes[1], map5095, "mAP@50-95", (0.4, 0.8)),
    ]:
        bars = ax.barh(y, values, height=h, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel(title, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlim(*xlim)
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=8)
        # highlight best
        best_idx = values.index(max(values))
        bars[best_idx].set_edgecolor("#e63946")
        bars[best_idx].set_linewidth(2)

    fig.tight_layout()
    out = OUT_DIR / "runs_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# 3. Metrics dashboard — best run summary
# ─────────────────────────────────────────────
def plot_metrics_dashboard() -> None:
    df = load_run(BEST_RUN)
    m  = get_best_metrics(df)

    fig = plt.figure(figsize=(14, 9))
    fig.suptitle(f"Results Dashboard — {BEST_RUN}", fontsize=15, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    epochs = df["epoch"]
    best_e = m["epoch"]

    def _vline(ax):
        ax.axvline(best_e, color="#e63946", linestyle=":", alpha=0.7)

    # mAP50 curve
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.fill_between(epochs, df["metrics/mAP50(B)"], alpha=0.15, color="#e63946")
    ax1.plot(epochs, df["metrics/mAP50(B)"], color="#e63946", linewidth=2, label="mAP@50")
    ax1.plot(epochs, df["metrics/mAP50-95(B)"], color="#457b9d", linewidth=2, label="mAP@50-95")
    _vline(ax1)
    ax1.set_title("mAP over Training", fontsize=11)
    ax1.set_xlabel("Epoch")
    ax1.set_ylim(0, 1)
    ax1.legend(fontsize=9)

    # Final metrics gauge
    ax2 = fig.add_subplot(gs[0, 2])
    metric_names  = ["Precision", "Recall", "mAP@50", "mAP@50-95"]
    metric_values = [m["precision"], m["recall"], m["mAP50"], m["mAP50-95"]]
    bar_colors    = ["#457b9d", "#f4a261", "#e63946", "#2a9d8f"]
    bars = ax2.barh(metric_names, metric_values, color=bar_colors, height=0.5, edgecolor="white")
    ax2.set_xlim(0, 1)
    ax2.set_title("Final Metrics (best epoch)", fontsize=11)
    for bar, val in zip(bars, metric_values):
        ax2.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{val:.4f}", va="center", fontsize=9, fontweight="bold")

    # Precision & Recall curves
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(epochs, df["metrics/precision(B)"], color="#457b9d", linewidth=2, label="Precision")
    ax3.plot(epochs, df["metrics/recall(B)"],    color="#f4a261", linewidth=2, label="Recall")
    _vline(ax3)
    ax3.set_title("Precision & Recall", fontsize=11)
    ax3.set_xlabel("Epoch")
    ax3.set_ylim(0, 1)
    ax3.legend(fontsize=9)

    # Train vs Val loss
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(epochs, df["train/box_loss"], color="#2a9d8f", label="train box")
    ax4.plot(epochs, df["val/box_loss"],   color="#e63946", label="val box", linestyle="--")
    _vline(ax4)
    ax4.set_title("Box Loss: Train vs Val", fontsize=11)
    ax4.set_xlabel("Epoch")
    ax4.legend(fontsize=9)

    # Learning rate schedule
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(epochs, df["lr/pg0"], color="#a8dadc", linewidth=2)
    ax5.set_title("Learning Rate Schedule", fontsize=11)
    ax5.set_xlabel("Epoch")
    ax5.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    fig.tight_layout()
    out = OUT_DIR / "metrics_dashboard.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# 4. Radar chart — best runs head-to-head
# ─────────────────────────────────────────────
def plot_radar_comparison() -> None:
    top_runs = ["train-018-glioma-strict-BEST", "train-011-finetune-nano", "train-004-nano-100ep", "train-003-nano-30ep"]
    metric_labels = ["Precision", "Recall", "mAP@50", "mAP@50-95 (×1.4)"]
    N = len(metric_labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    fig.suptitle("Top Runs — Radar Comparison", fontsize=13, fontweight="bold")

    for name in top_runs:
        df = load_run(name)
        if df is None:
            continue
        m = get_best_metrics(df)
        values = [
            m["precision"],
            m["recall"],
            m["mAP50"],
            min(m["mAP50-95"] * 1.4, 1.0),  # scale to make visible on same axes
        ]
        values += values[:1]
        color = COLORS.get(name, "#aaaaaa")
        ax.plot(angles, values, color=color, linewidth=2, label=name)
        ax.fill(angles, values, color=color, alpha=0.07)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.5, 0.7, 0.85, 1.0])
    ax.set_yticklabels(["0.50", "0.70", "0.85", "1.00"], fontsize=8)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)

    out = OUT_DIR / "radar_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# 5. Convergence speed — mAP50 across runs
# ─────────────────────────────────────────────
def plot_convergence() -> None:
    main_runs = ["train-001-nano-baseline", "train-005-medium-scratch", "train-017-glioma-focus",
                 "train-018-glioma-strict-BEST", "train-011-finetune-nano", "train-004-nano-100ep"]

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.suptitle("mAP@50 Convergence Across Runs", fontsize=13, fontweight="bold")

    for name in main_runs:
        df = load_run(name)
        if df is None:
            continue
        color = COLORS.get(name, "#aaaaaa")
        lw = 2.5 if name == BEST_RUN else 1.5
        ax.plot(df["epoch"], df["metrics/mAP50(B)"],
                color=color, linewidth=lw, label=name,
                alpha=1.0 if name == BEST_RUN else 0.75)

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("mAP@50", fontsize=11)
    ax.set_ylim(0.3, 1.0)
    ax.axhline(0.9298, color="#e63946", linestyle=":", alpha=0.5, linewidth=1)
    ax.text(1, 0.932, "best: 0.9298", color="#e63946", fontsize=9)
    ax.legend(fontsize=9, loc="lower right")

    out = OUT_DIR / "convergence.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating plots...")

    plot_training_curves()
    plot_runs_comparison()
    plot_metrics_dashboard()
    plot_radar_comparison()
    plot_convergence()

    print(f"\nAll plots saved to: {OUT_DIR}/")
    print("  training_curves.png   — loss & metrics over epochs (best run)")
    print("  runs_comparison.png   — all runs ranked by mAP")
    print("  metrics_dashboard.png — complete summary dashboard")
    print("  radar_comparison.png  — top 4 runs head-to-head")
    print("  convergence.png       — mAP convergence across runs")


if __name__ == "__main__":
    main()
