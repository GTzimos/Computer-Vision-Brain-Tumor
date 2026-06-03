# Brain Tumor Detection — YOLOv11

Σύστημα ανίχνευσης και εντοπισμού όγκων εγκεφάλου σε MRI εικόνες, βασισμένο στο **YOLOv11** της Ultralytics. Ανιχνεύει τρία είδη όγκων (glioma, meningioma, pituitary) με polygon segmentation masks.

**Καλύτερα αποτελέσματα:** mAP@50 = **0.9298** | mAP@50-95 = **0.6951**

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
│   └── BrainTumorYolov11/        # Dataset (3,064 MRI εικόνες)
│       ├── train/images|labels/  # 2,144 εικόνες
│       ├── valid/images|labels/  # 612 εικόνες
│       ├── test/images|labels/   # 308 εικόνες
│       └── data.yaml             # Dataset config (3 κλάσεις)
│
├── runs/detect/                  # Output από κάθε training run
│   └── <run-name>/
│       ├── weights/best.pt       # Καλύτερα βάρη
│       ├── weights/last.pt       # Τελευταία βάρη
│       └── results.csv           # Metrics ανά epoch
│
├── train.py                      # ▶ Εκπαίδευση μοντέλου
├── evaluate.py                   # ▶ Αξιολόγηση σε val/test set
├── predict.py                    # ▶ Inference σε νέες εικόνες
├── find_best_model.py            # ▶ CLI — εμφανίζει καλύτερο run
│
├── yolo11m.pt                    # Pretrained baseline (medium, 38.8 MB)
├── yolo11n.pt                    # Pretrained baseline (nano, 5.4 MB)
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
# Φορτώνει αυτόματα το καλύτερο προηγούμενο run ως σημείο εκκίνησης
python train.py
```

Για να αλλάξεις hyperparameters, επεξεργάσου το `src/brain_tumor/config.py`.

### Αξιολόγηση
```bash
# Test set με το καλύτερο model
python evaluate.py

# Συγκεκριμένο model / split
python evaluate.py --model runs/detect/train-018-glioma-strict-BEST/weights/best.pt --split val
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

| Run | Epochs | mAP@50 | mAP@50-95 |
|-----|--------|--------|-----------|
| **train-018-glioma-strict-BEST** ⭐ | 29 | **0.9298** | 0.6951 |
| train-011-finetune-nano | 75 | 0.9273 | 0.6962 |
| train-004-nano-100ep | 100 | 0.9221 | 0.6974 |
| train-003-nano-30ep | 30 | 0.9168 | 0.6962 |
| train-017-glioma-focus | 16 | 0.9139 | 0.6764 |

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
master   ← Production-ready κώδικας (μόνο μέσω PR από main)
main     ← Integration branch (daily merges από feature branches)
feature/ ← Ένα branch ανά task
```

### Καθημερινή διαδικασία

```bash
# 1. Ξεκινάς από main
git switch main
git pull origin main

# 2. Φτιάχνεις feature branch
git switch -c feature/my-task

# 3. Κάνεις αλλαγές και commit
git add .
git commit -m "feat: my change"

# 4. Ανεβάζεις και ανοίγεις PR
git push -u origin feature/my-task
# → Άνοιξε PR στο GitHub: feature/my-task → main
```

### Release (main → master)

```bash
git switch master
git pull origin master
git merge --ff-only origin/main
git push origin master
```

### Flowchart

```mermaid
flowchart TD
    A[Ενημερωμένο main] --> B[Create feature branch]
    B --> C[Αλλαγές & commits]
    C --> D[Push στο GitHub]
    D --> E[Open Pull Request → main]
    E --> F[Code Review]
    F --> G{Εγκρίθηκε;}
    G -- Ναι --> H[Merge στο main]
    G -- Όχι --> C
    H --> I[Delete feature branch]
    I --> B
```
