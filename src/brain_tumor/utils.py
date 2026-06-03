from pathlib import Path

import pandas as pd


REQUIRED_METRICS = {
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
}


def find_best_model(runs_dir: Path = Path("runs/detect")) -> dict | None:
    """Return info dict for the training run with the highest mAP50, or None."""
    best: dict | None = None

    if not runs_dir.exists():
        return None

    for results_csv in sorted(runs_dir.glob("train*/results.csv")):
        try:
            df = pd.read_csv(results_csv)
            df.columns = df.columns.str.strip()
        except Exception:
            continue

        if not REQUIRED_METRICS.issubset(df.columns):
            continue

        best_row = df.loc[df["metrics/mAP50(B)"].idxmax()]
        map50 = float(best_row["metrics/mAP50(B)"])

        if best is None or map50 > best["mAP50"]:
            train_folder = results_csv.parent
            weights = train_folder / "weights" / "best.pt"
            if not weights.exists():
                continue
            best = {
                "name": train_folder.name,
                "path": weights,
                "epoch": int(best_row["epoch"]),
                "precision": float(best_row["metrics/precision(B)"]),
                "recall": float(best_row["metrics/recall(B)"]),
                "mAP50": map50,
                "mAP50-95": float(best_row["metrics/mAP50-95(B)"]),
            }

    return best


def find_latest_model(runs_dir: Path = Path("runs/detect")) -> dict | None:
    """Return info dict for the most recently modified training run with weights.

    Looks for folders matching `train*` under `runs/detect`, sorts by
    modification time (newest first) and returns the first run that contains
    a weights file (prefers `last.pt`, then `best.pt`, then any `.pt`).
    """
    if not runs_dir.exists():
        return None

    candidates = [p for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith("train")]
    if not candidates:
        return None

    # sort by modification time, newest first
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    for train_folder in candidates:
        weights_dir = train_folder / "weights"
        if not weights_dir.exists():
            continue

        # prefer last.pt, then best.pt, then any .pt
        last = weights_dir / "last.pt"
        best = weights_dir / "best.pt"
        chosen = None
        if last.exists():
            chosen = last
        elif best.exists():
            chosen = best
        else:
            pts = sorted(weights_dir.glob("*.pt"))
            if pts:
                chosen = pts[-1]

        if chosen:
            return {
                "name": train_folder.name,
                "path": chosen,
                "folder": train_folder,
            }

    return None
