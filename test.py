from ultralytics import YOLO
from pathlib import Path
import logging
import pandas as pd
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def find_best_model():
    """Βρίσκει το καλύτερο trained model από όλα τα runs"""
    runs_dir = Path("runs/detect")
    best_model_info = None
    best_map = -1

    if not runs_dir.exists():
        return None

    for train_folder in sorted(runs_dir.glob("train*")):
        results_csv = train_folder / "results.csv"

        if results_csv.exists():
            try:
                df = pd.read_csv(results_csv)

                # Καθαρισμός κενών από τα ονόματα των στηλών αν υπάρχουν
                df.columns = df.columns.str.strip()

                best_row = df.loc[df["metrics/mAP50(B)"].idxmax()]
                map_value = best_row["metrics/mAP50(B)"]

                if map_value > best_map:
                    best_map = map_value
                    best_model_path = train_folder / "weights" / "best.pt"

                    best_model_info = {
                        "name": train_folder.name,
                        "path": str(best_model_path),
                        "map50": map_value,
                        "map5095": best_row["metrics/mAP50-95(B)"],
                    }

            except Exception as e:
                logger.warning(f"Σφάλμα διαβάσματος {train_folder}: {e}")
                continue

    return best_model_info


def main() -> None:
    # 1. Εύρεση του καλύτερου μοντέλου
    best_info = find_best_model()

    if best_info:
        logger.info(f"✅ Χρησιμοποιώ το καλύτερο προηγούμενο model: {best_info['name']}")
        logger.info(f"   Validation mAP@50: {best_info['map50']:.4f}")
        logger.info(f"   Validation mAP@50:95: {best_info['map5095']:.4f}")
        model_path = best_info["path"]
    else:
        logger.error("Δεν βρέθηκε trained model μέσα στο runs/detect.")
        return

    data_path = Path("BrainTumor/BrainTumorYolov11/data.yaml")

    if not Path(model_path).exists():
        logger.error(f"Model file not found: {model_path}")
        return

    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        return

    # 2. Φόρτωση του καλύτερου trained model
    model = YOLO(model_path)

    # 3. Εκτέλεση ΜΟΝΟ test set
    logger.info("🔍 Ξεκινάει η τελική αξιολόγηση στο TEST SET...")

    test_results = model.val(
        data=str(data_path),
        split="test",
        imgsz=768,
        batch=12,
        device=0,
        workers=4,
        name="test_evaluation",
        plots=True,
        save=True
    )

    # 4. Παίρνουμε τα τελικά test metrics
    precision = test_results.results_dict["metrics/precision(B)"]
    recall = test_results.results_dict["metrics/recall(B)"]
    map50 = test_results.results_dict["metrics/mAP50(B)"]
    map5095 = test_results.results_dict["metrics/mAP50-95(B)"]

    logger.info("====== ΤΕΛΙΚΑ METRICS ΣΤΟ TEST SET ======")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall (Sensitivity): {recall:.4f}")
    logger.info(f"mAP50: {map50:.4f}")
    logger.info(f"mAP50-95: {map5095:.4f}")

    # 5. Δημιουργία φακέλου για δικά μας αποτελέσματα
    output_dir = Path("test_results")
    output_dir.mkdir(exist_ok=True)

    # 6. Αποθήκευση σε CSV
    test_metrics_df = pd.DataFrame([{
        "model_name": best_info["name"],
        "model_path": model_path,
        "validation_mAP50": best_info["map50"],
        "validation_mAP50-95": best_info["map5095"],
        "test_precision": precision,
        "test_recall": recall,
        "test_mAP50": map50,
        "test_mAP50-95": map5095
    }])

    csv_path = output_dir / "test_metrics.csv"
    test_metrics_df.to_csv(csv_path, index=False)

    logger.info(f"✅ Τα test metrics αποθηκεύτηκαν στο CSV: {csv_path}")

    # 7. Δημιουργία plot
    metric_names = ["Precision", "Recall", "mAP50", "mAP50-95"]
    metric_values = [precision, recall, map50, map5095]

    plt.figure(figsize=(8, 5))
    plt.bar(metric_names, metric_values)
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Test Set Metrics")

    for i, value in enumerate(metric_values):
        plt.text(i, value + 0.01, f"{value:.4f}", ha="center")

    plt.tight_layout()

    plot_path = output_dir / "test_metrics_plot.png"
    plt.savefig(plot_path, dpi=300)
    plt.show()

    logger.info(f"✅ Το plot αποθηκεύτηκε στο: {plot_path}")

    logger.info("✅ Ολοκληρώθηκε το test χωρίς νέο training.")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()