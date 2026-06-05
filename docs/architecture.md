# Αρχιτεκτονική Project

## Επισκόπηση

Το project υποστηρίζει δύο αρχιτεκτονικές YOLO:

```
┌─────────────────────────────────────────────────────────────────┐
│                    Entry Points (root)                          │
│  train.py  │  train_yolov9.py  │  evaluate.py  │  predict.py  │  test_latest.py  │
└──────────────────────┬──────────────────────────────────────────┘
                       │ import
┌──────────────────────▼──────────────────────────────────────────┐
│                 src/brain_tumor/ (package)                      │
│           config.py             │           utils.py            │
└──────────────────────┬──────────────────────────────────────────┘
                       │ uses
┌──────────────────────▼──────────────────────────────────────────┐
│                 Ultralytics YOLO (external)                     │
│    YOLO.train()  │  YOLO.val()  │  YOLO.predict()              │
│    ── YOLOv11 ──────────────── YOLOv9 ──                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Modules

### `src/brain_tumor/config.py`

**Σκοπός:** Κεντρικό σημείο για όλα τα hyperparameters YOLOv11. Αλλάζεις εδώ — πουθενά αλλού.

```python
@dataclass
class TrainConfig:
    # Data
    data: Path              # Path στο data.yaml
    baseline_model: str     # Αρχικό model αν δεν υπάρχουν runs
    run_name: str           # Όνομα output folder στο runs/detect/

    # Training
    epochs: int             # Max epochs (default: 50)
    imgsz: int              # Image size σε pixels (default: 768)
    batch: int              # Batch size (default: 12)
    patience: int           # Early stopping patience (default: 20)
    device: int             # GPU index (default: 0)
    workers: int            # DataLoader workers (default: 4)

    # Optimizer
    optimizer: str          # AdamW (explicit, αποφεύγει το auto)
    lr0: float              # Learning rate (default: 0.0001)

    # Loss weights
    box: float              # Box regression loss weight (default: 10.0)
    cls: float              # Classification loss weight (default: 1.0)

    # Augmentation
    mosaic: float           # Mosaic augmentation 0.0=off (default: 0.0)
```

**`validate()`:** Ελέγχει ότι το data.yaml υπάρχει και τα numerics είναι λογικά. Καλείται πάντα πριν το training.

---

### `src/brain_tumor/utils.py`

**Σκοπός:** Εύρεση του καλύτερου trained model από όλα τα runs.

```python
def find_best_model(runs_dir: Path = Path("runs/detect")) -> dict | None
```

**Λογική:**
1. Σκανάρει όλα τα `runs/detect/train*/results.csv`
2. Για κάθε run βρίσκει τη γραμμή με το μέγιστο `metrics/mAP50(B)`
3. Ελέγχει ότι υπάρχει το αντίστοιχο `weights/best.pt`
4. Επιστρέφει το run με το παγκόσμιο μέγιστο mAP50

**Return value:**
```python
{
    "name":    str,    # π.χ. "train-run-9"
    "path":    Path,   # runs/detect/train-run-9/weights/best.pt
    "epoch":   int,    # epoch στο οποίο επιτεύχθηκε το best
    "precision": float,
    "recall":  float,
    "mAP50":   float,
    "mAP50-95": float,
}
```

**Edge cases που χειρίζεται:**
- `runs/detect/` δεν υπάρχει → `None`
- `results.csv` χωρίς τις expected στήλες → skip
- `best.pt` δεν υπάρχει → skip (damaged run)
- `results.csv` unreadable → skip

> Σημ.: Runs χωρίς `results.csv` (π.χ. train-run, train-glioma-strict-*) δεν εντοπίζονται από αυτή τη συνάρτηση.

---

### `train.py`

**Σκοπός:** Κύριο entry point για εκπαίδευση **YOLOv11**.

**Ροή εκτέλεσης:**
```
train()
  ├── TrainConfig() + validate()
  ├── find_best_model()
  │     ├── Βρέθηκε → φορτώνει best.pt (fine-tuning)
  │     └── Δεν βρέθηκε → φορτώνει yolo11m.pt (από scratch)
  ├── YOLO(model_path).train(...)   ← training loop
  └── model.val(split='test', ...)  ← τελική αξιολόγηση
```

**Γιατί φορτώνει το best από προηγούμενα runs:**
Κάθε νέο run ξεκινάει από το καλύτερο checkpoint που έχει ήδη βρεθεί, άρα δεν χάνεται η προηγούμενη δουλειά.

---

### `train_yolov9.py`

**Σκοπός:** Entry point για εκπαίδευση **YOLOv9c** — standalone script χωρίς dependency στο `src/brain_tumor/`.

**Βασικές διαφορές από `train.py`:**

| Παράμετρος | train.py (YOLOv11) | train_yolov9.py (YOLOv9) |
|-----------|-------------------|--------------------------|
| Model | yolo11m.pt | yolov9c.pt |
| Dataset | BrainTumorYolov11/data.yaml | BrainTumorYolov9/data.yaml |
| Time limit | Κανένα | 2 ώρες (`time=2.0`) |
| patience | 20 (early stop) | 9999 (disabled) |
| imgsz | 768 | 512 |
| Auto-resume | Ναι (find_best_model) | Όχι (fixed start) |

**Ροή εκτέλεσης:**
```
main()
  ├── DATA_YAML validation
  ├── YOLO("yolov9c.pt").train(...)  ← 150 epochs, max 2h
  └── model.val(split="test", ...)   ← αξιολόγηση test set
```

---

### `evaluate.py`

**Σκοπός:** Standalone αξιολόγηση — δεν κάνει training.

```bash
python evaluate.py                          # best model, test split
python evaluate.py --model path/best.pt     # συγκεκριμένο model
python evaluate.py --split val              # validation set
```

---

### `predict.py`

**Σκοπός:** Inference σε νέες εικόνες που δεν ανήκουν στο dataset.

```bash
python predict.py image.jpg               # μία εικόνα
python predict.py folder/                 # φάκελος
python predict.py image.jpg --conf 0.4   # custom confidence
```

**Output:** Εκτυπώνει class + confidence για κάθε detection. Αποθηκεύει annotated εικόνες στο `runs/detect/predict*/`.

---

### `find_best_model.py`

Thin CLI wrapper — καλεί `src.brain_tumor.utils.find_best_model()` και εκτυπώνει τα αποτελέσματα.

---

## Data Flow (Training)

```
BrainTumor/BrainTumorYolov11/     BrainTumor/BrainTumorYolov9/
    train/images/  ─────────────┐      train/images/  ─────────────┐
    train/labels/  ─────────────┤      (ίδιες εικόνες, v9 format)  │
    data.yaml      ─→ train.py  │      data.yaml  ─→ train_yolov9  │
                       │        │                      │            │
               runs/detect/<run>/             runs/detect/<run>/    │
                   weights/best.pt ←──────────────────────────────┘
                   weights/last.pt
                   results.csv      ← metrics per epoch
                   confusion_matrix.png
                   BoxPR_curve.png
```

---

## Hyperparameter Αποφάσεις

| Parameter | Τιμή | Γιατί |
|-----------|------|-------|
| `imgsz=512` (train-run-9) | 512px | Ισορροπία ταχύτητας/ακρίβειας — GPU-friendly |
| `imgsz=768` (παλαιότερα) | 768px | Υψηλή ανάλυση για MRI λεπτομέρεια |
| `optimizer=AdamW` | AdamW | Explicit δήλωση αποτρέπει το YOLO auto-select |
| `lr0=0.0001` | 0.0001 | Μικρό LR για fine-tuning — αποφεύγει catastrophic forgetting |
| `box=10.0` | 10.0 | Αυξημένο από default 7.5 — έμφαση στο localization |
| `cls=1.0` | 1.0 | Αυξημένο από default 0.5 — βελτιώνει class discrimination |
| `mosaic=0.0` | off | Το mosaic distorts medical images — απενεργοποιημένο |
| `patience=20` | 20 | 20 epochs περιθώριο πριν early stop (YOLOv11) |
| `time=2.0` | 2h | Time limit για YOLOv9 — αντί για patience |

---

## Tests

```
tests/
├── test_config.py    ← TrainConfig unit tests (6 tests)
│     validate() με missing file, bad epochs, bad batch, bad lr
├── test_utils.py     ← find_best_model unit tests (7 tests)
│     empty dir, single run, multiple runs, missing weights, bad csv
└── test_data.py      ← Dataset integrity (11 tests)
      data.yaml exists, nc=3, class names, images per split,
      label-image pairing, polygon format validation
```

Τα tests χρησιμοποιούν `tmp_path` (pytest fixture) για isolated temp directories — δεν αγγίζουν ποτέ τα πραγματικά runs.

```bash
pytest                             # run all
pytest --tb=short -q               # σύντομη έξοδος
pytest --cov=src/brain_tumor       # με coverage
```
