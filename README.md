# Brain Tumor Detection — YOLOv11 & YOLOv9

Σύστημα ανίχνευσης και εντοπισμού όγκων εγκεφάλου σε MRI εικόνες. Υποστηρίζει **YOLOv11** (Ultralytics) και **YOLOv9**. Ανιχνεύει τρία είδη όγκων (glioma, meningioma, pituitary) με polygon segmentation masks.

**Καλύτερα αποτελέσματα:** mAP@50 = **0.9344** | mAP@50-95 = **0.7001** *(train-run-9, YOLOv11m)*

---

## Περιεχόμενα

- [Δομή Project](#δομή-project)
- [Εγκατάσταση](#εγκατάσταση)
- [Dataset](#dataset)
- [Γρήγορη Χρήση](#γρήγορη-χρήση)
- [Αποτελέσματα Training](#αποτελέσματα-training)
- [Tests](#tests)
- [Documentation](#documentation)
- [Git Workflow](#git-workflow)

---

## Δομή Project

```
Brain Test/
├── src/brain_tumor/              # Βασικό Python package
│   ├── config.py                 # TrainConfig — όλα τα hyperparameters εδώ
│   └── utils.py                  # find_best_model() utility
│
├── tests/                        # Test suite — 24 tests
│   ├── test_config.py            # Unit tests για TrainConfig
│   ├── test_utils.py             # Unit tests για find_best_model
│   └── test_data.py              # Dataset integrity checks
│
├── docs/                         # Τεκμηρίωση
│   ├── architecture.md           # Αρχιτεκτονική & κώδικας
│   ├── dataset.md                # Dataset, format, κλάσεις
│   └── experiments.md           # Ιστορικό experiments & αποτελέσματα
│
├── BrainTumor/
│   ├── BrainTumorYolov11/        # Dataset YOLOv11 (3,064 MRI εικόνες)
│   │   ├── train/images|labels/  # 2,144 εικόνες
│   │   ├── valid/images|labels/  # 612 εικόνες
│   │   ├── test/images|labels/   # 308 εικόνες
│   │   └── data.yaml
│   └── BrainTumorYolov9/         # Dataset YOLOv9 (ίδιες εικόνες, v9 format)
│       └── data.yaml
│
├── runs/detect/                  # Output από κάθε training run
│   └── <run-name>/
│       ├── weights/best.pt       # Καλύτερα βάρη
│       ├── weights/last.pt       # Τελευταία βάρη
│       └── results.csv           # Metrics ανά epoch
│
├── train.py                      # ▶ Εκπαίδευση YOLOv11
├── train_yolov9.py               # ▶ Εκπαίδευση YOLOv9
├── evaluate.py                   # ▶ Αξιολόγηση σε val/test set
├── predict.py                    # ▶ Inference σε νέες εικόνες
├── find_best_model.py            # ▶ CLI — εμφανίζει καλύτερο run
│
├── yolo11m.pt                    # Pretrained YOLOv11 medium
├── yolo11n.pt                    # Pretrained YOLOv11 nano
├── yolo26n.pt                    # Pretrained weights (variant)
└── pyproject.toml                # Dependencies & pytest config
```

---

## Εγκατάσταση

**Απαιτήσεις:** Python 3.12+, NVIDIA GPU (συνιστάται)

```bash
# 1. Δημιουργία virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / Mac
source .venv/bin/activate

# 2. Εγκατάσταση dependencies
pip install ultralytics torch pandas pyyaml

# 3. Dev dependencies (για tests)
pip install pytest pytest-cov
```

> Εναλλακτικά με Poetry: `source ./dev_env.sh` (Linux/Mac) ή `poetry install` (Windows).

---

## Dataset

| Split | Εικόνες | Ποσοστό |
|-------|---------|---------|
| Train | 2,144   | 70%     |
| Valid | 612     | 20%     |
| Test  | 308     | 10%     |
| **Σύνολο** | **3,064** | — |

**Κλάσεις:** `glioma` · `meningioma` · `pituitary`

**Annotation format:** YOLO segmentation (polygon — `class_id x1 y1 x2 y2 ... xn yn`)

Αναλυτικά: [docs/dataset.md](docs/dataset.md)

---

## Γρήγορη Χρήση

### Εκπαίδευση

```bash
# YOLOv11 — φορτώνει αυτόματα το καλύτερο προηγούμενο run ως σημείο εκκίνησης
python train.py

# YOLOv9 — 150 epochs, max 2 ώρες
python train_yolov9.py
```

Για να αλλάξεις hyperparameters YOLOv11, επεξεργάσου το `src/brain_tumor/config.py`.

### Αξιολόγηση

```bash
# Test set με το καλύτερο model
python evaluate.py

# Συγκεκριμένο model / split
python evaluate.py --model runs/detect/train-run-9/weights/best.pt --split val
```

### Inference σε νέες εικόνες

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

## Αποτελέσματα Training

| Run | Model | Epochs | mAP@50 | mAP@50-95 | Best Epoch |
|-----|-------|--------|--------|-----------|-----------|
| **train-run-9** ⭐ | YOLOv11m | 125 | **0.9344** | **0.7001** | 69 |
| train-yolov9-run-1 | YOLOv9c | 80 | 0.9243 | 0.6939 | 43 |
| train-run-8 | YOLOv11m | 1 (abort) | — | — | — |
| train-run, train-run-2, train-run-3, train-run-6 | YOLOv11 | — | — | — | — |
| train-glioma-strict-2/3/4 | YOLOv11 | — | — | — | — |

> Τα runs χωρίς metrics δεν έχουν `results.csv` — έχουν weights αλλά δεν αξιολογήθηκαν μέσω `find_best_model()`.

Αναλυτική ανάλυση όλων των experiments: [docs/experiments.md](docs/experiments.md)

---

## Tests

```bash
# Όλα τα tests
pytest

# Με coverage report
pytest --cov=src/brain_tumor --cov-report=term-missing

# Συγκεκριμένο αρχείο
pytest tests/test_data.py -v
```

| Test file | Τι ελέγχει |
|-----------|-----------|
| `test_config.py` | TrainConfig defaults, validation errors |
| `test_utils.py` | find_best_model — edge cases, επιλογή best run |
| `test_data.py` | Dataset ακεραιότητα — εικόνες, labels, format |

---

## Documentation

| Αρχείο | Περιεχόμενο |
|--------|------------|
| [docs/architecture.md](docs/architecture.md) | Κώδικας, modules, data flow, αρχιτεκτονική |
| [docs/dataset.md](docs/dataset.md) | Dataset, annotation format, splits, κλάσεις |
| [docs/experiments.md](docs/experiments.md) | Ιστορικό runs, hyperparameters, αποτελέσματα |

---

## Git Workflow

```
master   ← Production-ready κώδικας
```

### Καθημερινή διαδικασία

```bash
# 1. Κάνεις αλλαγές και commit
git add <files>
git commit -m "feat: my change"

# 2. Ανεβάζεις στο GitHub
git push origin master
```
