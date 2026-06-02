from pathlib import Path

import pandas as pd


def find_best_model() -> dict[str, object] | None:
    runs_dir = Path("runs/detect")
    best_model: dict[str, object] | None = None

    for results_csv in sorted(runs_dir.glob("train*/results.csv")):
        df = pd.read_csv(results_csv)

        required_columns = {
            "metrics/precision(B)",
            "metrics/recall(B)",
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)",
        }
        if not required_columns.issubset(df.columns):
            continue

        best_row = df.loc[df["metrics/mAP50(B)"].idxmax()]
        map50 = float(best_row["metrics/mAP50(B)"])

        if best_model is None or map50 > best_model["mAP50"]:
            train_folder = results_csv.parent
            best_model = {
                "name": train_folder.name,
                "path": train_folder / "weights" / "best.pt",
                "epoch": int(best_row["epoch"]),
                "precision": float(best_row["metrics/precision(B)"]),
                "recall": float(best_row["metrics/recall(B)"]),
                "mAP50": map50,
                "mAP50-95": float(best_row["metrics/mAP50-95(B)"]),
            }

    return best_model


if __name__ == "__main__":
    best = find_best_model()

    if best is None:
        print("Δεν βρέθηκαν trained models με results.csv.")
    else:
        print(f"Καλύτερο model: {best['name']}")
        print(f"best.pt: {best['path']}")
        print(f"epoch: {best['epoch']}")
        print(f"precision: {best['precision']:.4f}")
        print(f"recall: {best['recall']:.4f}")
        print(f"mAP50: {best['mAP50']:.4f}")
        print(f"mAP50-95: {best['mAP50-95']:.4f}")
