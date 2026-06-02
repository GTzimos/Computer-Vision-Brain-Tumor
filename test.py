from ultralytics import YOLO
from pathlib import Path
import logging
import pandas as pd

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
        logger.info(f"   mAP@50: {best_info['map50']:.4f} | mAP@50:95: {best_info['map5095']:.4f}")
        model_path = best_info['path']
    else:
        logger.warning("Δεν βρέθηκαν trained models, χρησιμοποιώ το baseline yolo11m.pt")
        model_path = "yolo11m.pt"
    
    data_path = Path("BrainTumor/BrainTumorYolov11/data.yaml")
    
    if not Path(model_path).exists() and model_path != "yolo11m.pt":
        logger.error(f"Model file not found: {model_path}")
        return
    
    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        return
    
    # Φόρτωση μοντέλου
    model = YOLO(model_path)
    
    # 2. ΣΤΑΔΙΟ TRAIN
    logger.info("🚀 Ξεκινάει η εκπαίδευση...")
    results = model.train(
        data=str(data_path),
        epochs=50,
        imgsz=768,
        batch=12,
        
        # 1. Κλειδώνεις τον Optimizer και το Learning Rate χειροκίνητα
        optimizer='AdamW',      # Το δηλώνεις ρητά για να μην μπει το 'auto'
        lr0=0.0001,             # Τώρα θα εφαρμόσει κανονικά το μικρό LR
        
        # 2. Ενισχύεις την προσοχή στα bounding boxes (ιδανικό για γλοιώματα)
        box=10.0,               # Αυξάνεις το βάρος του box loss (default είναι 7.5)
        cls=1.0,                # Αυξάνεις το βάρος του class loss (default είναι 0.5)
        
        mosaic=0.0,             # Κλειστό το mosaic
        device=0,
        workers=4,
        patience=20,            # Δώσε του 20 εποχές περιθώριο
        name="train-glioma-strict",
    )
    
    # 3. ΣΤΑΔΙΟ TEST (Η Προσθήκη!)
    # Αφού τελειώσει το train, το αντικείμενο `model` κρατάει αυτόματα 
    # στα βάρη του το ΚΑΛΥΤΕΡΟ (best.pt) μοντέλο αυτού του run.
    logger.info("🔍 Ξεκινάει η τελική αξιολόγηση στο TEST SET...")
    
    test_results = model.val(
        data=str(data_path),
        split='test',          # <--- Εδώ του λέμε να κοιτάξει το 'test' path του data.yaml
        imgsz=768,
        batch=12,
        device=0,
        workers=4,
        name="test_evaluation"
    )
    
    # Εκτύπωση των τελικών αποτελεσμάτων για τον όγκο
    logger.info("====== ΤΕΛΙΚΑ METRICS ΣΤΟ TEST SET ======")
    logger.info(f"Precision: {test_results.results_dict['metrics/precision(B)']:.4f}")
    logger.info(f"Recall (Sensitivity): {test_results.results_dict['metrics/recall(B)']:.4f}")
    logger.info(f"mAP50: {test_results.results_dict['metrics/mAP50(B)']:.4f}")
    logger.info(f"mAP50-95: {test_results.results_dict['metrics/mAP50-95(B)']:.4f}")

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()