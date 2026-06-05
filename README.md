# Brain Tumor Detection — YOLOv11 & YOLOv9

Σύστημα ανίχνευσης και εντοπισμού όγκων εγκεφάλου σε MRI εικόνες με χρήση αρχιτεκτονικών YOLO. Ανιχνεύει τρία είδη όγκων (glioma, meningioma, pituitary) μέσω polygon segmentation masks.

**Καλύτερα αποτελέσματα:** mAP@50 = **0.9344** | mAP@50-95 = **0.7001** *(YOLOv11m, 125 epochs)*

---

## Περιεχόμενα

- [Δομή Project](#δομή-project)
- [Εγκατάσταση](#εγκατάσταση)
- [Dataset](#dataset)
- [Χρήση](#χρήση)
- [Αποτελέσματα](#αποτελέσματα)
- [Tests](#tests)
- [Τεκμηρίωση](#τεκμηρίωση)

---

## Δομή Project

```
Brain Test/
├── src/brain_tumor/
│   ├── config.py                 # TrainConfig — hyperparameters
│   └── utils.py                  # find_best_model, find_latest_model
│
├── tests/
│   ├── test_config.py
│   ├── test_utils.py
│   └── test_data.py
│
├── docs/
│   ├── architecture.md
│   ├── dataset.md
│   ├── experiments.md
│   └── yolo_pipeline.md
│
├── BrainTumor/
│   ├── BrainTumorYolov11/        # 3,064 MRI εικόνες — YOLOv11 format
│   │   ├── train/images|labels/  # 2,144 εικόνες
│   │   ├── valid/images|labels/  # 612 εικόνες
│   │   ├── test/images|labels/   # 308 εικόνες
│   │   └── data.yaml
│   └── BrainTumorYolov9/         # Ίδιες εικόνες — YOLOv9 format
│       └── data.yaml
│
├── runs/detect/                  # Output κάθε training run
│   └── <run-name>/
│       ├── weights/best.pt
│       ├── weights/last.pt
│       └── results.csv
│
├── train.py                      # Εκπαίδευση YOLOv11
├── train_yolov9.py               # Εκπαίδευση YOLOv9
├── evaluate.py                   # Αξιολόγηση σε val/test set
├── predict.py                    # Inference σε νέες εικόνες
├── test_latest.py                # Γρήγορη αξιολόγηση τελευταίου run
├── find_best_model.py            # Εμφανίζει το καλύτερο run
│
├── yolo11m.pt                    # Pretrained YOLOv11 medium
├── yolo11n.pt                    # Pretrained YOLOv11 nano
└── pyproject.toml
```

---

## Εγκατάσταση

**Απαιτήσεις:** Python 3.12+, NVIDIA GPU (συνιστάται)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / Mac
source .venv/bin/activate

pip install ultralytics torch pandas pyyaml matplotlib
pip install pytest pytest-cov  # για tests
```

---

## Dataset

| Split | Εικόνες | Ποσοστό |
|-------|---------|---------|
| Train | 2,144   | 70%     |
| Valid | 612     | 20%     |
| Test  | 308     | 10%     |
| **Σύνολο** | **3,064** | — |

**Κλάσεις:** `glioma` (0) · `meningioma` (1) · `pituitary` (2)

**Annotation format:** YOLO segmentation — polygon masks (`class_id x1 y1 x2 y2 ... xn yn`, normalized στο [0,1])

Αναλυτικά: [docs/dataset.md](docs/dataset.md)

---

## Χρήση

### Εκπαίδευση

```bash
# YOLOv11
python train.py

# YOLOv9 (150 epochs, max 2 ώρες)
python train_yolov9.py
```

Hyperparameters στο `src/brain_tumor/config.py`.

### Αξιολόγηση

```bash
# Καλύτερο model στο test set
python evaluate.py

# Συγκεκριμένο model ή split
python evaluate.py --model runs/detect/train-run-9/weights/best.pt --split val
```

### Inference

```bash
python predict.py path/to/image.jpg
python predict.py path/to/folder/
python predict.py path/to/image.jpg --conf 0.4
```

### Εύρεση καλύτερου model

```bash
python find_best_model.py
```

---

## Αποτελέσματα

| Run | Model | Epochs | mAP@50 | mAP@50-95 | Best Epoch |
|-----|-------|--------|--------|-----------|------------|
| **train-run-9** ⭐ | YOLOv11m | 125 | **0.9344** | **0.7001** | 69 |
| train-yolov9-run-1 | YOLOv9c | 80* | 0.9243 | 0.6939 | 43 |

*Σταμάτησε στο 2-ωρο time limit (150 epochs στόχος)

Αναλυτική σύγκριση και πλήρης ιστορία runs: [docs/experiments.md](docs/experiments.md)

---

## Tests

```bash
pytest
pytest --cov=src/brain_tumor --cov-report=term-missing
pytest tests/test_data.py -v
```

| Test file | Τι ελέγχει |
|-----------|------------|
| `test_config.py` | TrainConfig — defaults, validation |
| `test_utils.py`  | find_best_model — edge cases, επιλογή καλύτερου run |
| `test_data.py`   | Dataset — ύπαρξη αρχείων, format labels, polygon validity |

---

## Τεκμηρίωση

| Αρχείο | Περιεχόμενο |
|--------|------------|
| [docs/architecture.md](docs/architecture.md) | Modules, data flow, hyperparameter αποφάσεις |
| [docs/dataset.md](docs/dataset.md) | Dataset, annotation format, splits |
| [docs/experiments.md](docs/experiments.md) | Πλήρες ιστορικό runs & metrics ανά epoch |
| [docs/yolo_pipeline.md](docs/yolo_pipeline.md) | YOLO αρχιτεκτονική, training & inference pipeline |
