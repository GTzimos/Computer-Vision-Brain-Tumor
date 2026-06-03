# Experiments & Αποτελέσματα

## Σύνοψη Όλων των Runs

| Run | Epochs | mAP@50 | mAP@50-95 | Σημείωση |
|-----|--------|--------|-----------|----------|
| **train-018-glioma-strict-BEST** ⭐ | 29 | **0.9298** | 0.6951 | Καλύτερο overall |
| train-011-finetune-nano | 75 | 0.9273 | 0.6962 | Υψηλότερο mAP50-95 |
| train-004-nano-100ep | 100 | 0.9221 | **0.6974** | Υψηλότερο mAP50-95 |
| train-003-nano-30ep | 30 | 0.9168 | 0.6962 | — |
| train-013-glioma-tuned-v1 / train-015-glioma-tuned-v2 / train-016-glioma-tuned-v3 | 21 | 0.9152 | 0.6690 | Ίδια config, ίδια αποτελέσματα |
| train-017-glioma-focus | 16 | 0.9139 | 0.6764 | Early stop γρήγορα |
| train-014-glioma-tuned-abort | 1 | 0.9116 | 0.6791 | Crash/abort μετά από 1 epoch |
| train-012-finetune-nano-v2 | 21 | 0.9097 | 0.6474 | — |
| train-005-medium-scratch | 31 | 0.8388 | 0.6107 | Χαμηλότερο LR setup |
| train-001-nano-baseline | 9 | 0.7703 | 0.5424 | Πρώιμο run |
| train-002-nano-abort | 1 | 0.3882 | 0.2375 | Abort |
| train-006-medium-abort | 1 | 0.2854 | 0.1666 | Abort |

---

## Χρονολογική Σειρά Runs

### Φάση 1 — Nano baseline (yolo11n.pt)
| Run | Παλιό Όνομα | Περιγραφή |
|-----|------------|-----------|
| train-001-nano-baseline | train-3 | Πρώτο surviving nano run |
| train-002-nano-abort | train-6 | Abort μετά από 1 epoch |
| train-003-nano-30ep | train-7 | Nano, 30 epochs, καλά αποτελέσματα |
| train-004-nano-100ep | train-8 | Nano, 100 epochs — best nano |

### Φάση 2 — Medium από μηδέν (yolo11m.pt)
| Run | Παλιό Όνομα | Περιγραφή |
|-----|------------|-----------|
| train-005-medium-scratch | train-improved | Medium model, χαμηλό LR |
| train-006-medium-abort | train-improved-3 | Abort μετά από 1 epoch |
| train-007-medium-v2 | train-run-3 | Medium v2 |
| train-008-medium-v3 | train-run-4 | Medium v3 |
| train-009-medium-v4 | train-run-5 | Medium v4 |
| train-010-medium-v5 | train-run-6 | Medium v5 |

### Φάση 3 — Fine-tuning από nano best (train-004/weights/best.pt)
| Run | Παλιό Όνομα | Περιγραφή |
|-----|------------|-----------|
| train-011-finetune-nano | train-improved-4 | Fine-tune από nano best → mAP=0.9273 |
| train-012-finetune-nano-v2 | train-from-best | Εναλλακτικό fine-tune |

### Φάση 4 — Experiments από train-011 weights
| Run | Παλιό Όνομα | Περιγραφή |
|-----|------------|-----------|
| train-013-glioma-tuned-v1 | train-improved-5 | mAP=0.9152 |
| train-014-glioma-tuned-abort | train-improved-6 | Abort μετά από 1 epoch |
| train-015-glioma-tuned-v2 | train-improved-8 | mAP=0.9152 |
| train-016-glioma-tuned-v3 | train-improved-9 | mAP=0.9152 |
| train-017-glioma-focus | train-glioma-focus | Glioma-focused config |
| **train-018-glioma-strict-BEST** ⭐ | train-glioma-strict | **BEST — mAP=0.9298** |

### Φάση 5 — Επέκταση από best run
| Run | Παλιό Όνομα | Περιγραφή |
|-----|------------|-----------|
| train-019-glioma-strict-v2 | train-glioma-strict-2 | Από train-018/best.pt |
| train-020-glioma-strict-v3 | train-glioma-strict-3 | Από train-019/best.pt |
| train-021-glioma-strict-v4 | train-glioma-strict-4 | Από train-019/best.pt |

### Φάση 6 — Late experiments (από train-021 weights)
| Run | Παλιό Όνομα | Περιγραφή |
|-----|------------|-----------|
| train-022-resume-strict4-50ep | train-run | 50 epochs |
| train-023-resume-strict4-300ep | train-run-2 | 300 epochs |

### Evaluations (test set)
| Run | Παλιό Όνομα | Περιγραφή |
|-----|------------|-----------|
| eval-001-test-run | train-run_test | Test evaluation |
| eval-002-test-run-v2 | train-run_test-2 | Test evaluation v2 |
| eval-003-test-run10 | train-run-6_test | Test run10 evaluation |
| eval-004-final | test_evaluation | Final evaluation |
| eval-005-final-v2 | test_evaluation-2 | Final evaluation v2 |

---

## Καλύτερο Run: `train-018-glioma-strict-BEST`

**Model:** `runs/detect/train-018-glioma-strict-BEST/weights/best.pt`

### Hyperparameters

```python
epochs    = 50       # έτρεξε 29 (early stop)
imgsz     = 768
batch     = 12
optimizer = AdamW
lr0       = 0.0001
box       = 10.0     # αυξημένο από default 7.5
cls       = 1.0      # αυξημένο από default 0.5
mosaic    = 0.0
patience  = 20
```

### Metrics (best epoch = 9)

| Metric | Τιμή |
|--------|------|
| Precision | 0.9167 |
| Recall | 0.8909 |
| mAP@50 | **0.9298** |
| mAP@50-95 | 0.6951 |

### Πορεία Εκπαίδευσης

Το run τερμάτισε στο epoch 29 λόγω early stopping (patience=20):
- Best epoch: **9** (mAP50 = 0.9298)
- Epochs 10–29: καμία βελτίωση πάνω από 0.9298

---

## Παρατηρήσεις από τα Experiments

### Τι λειτουργεί

- **`box=10.0`** (vs default 7.5): Βελτιώνει σημαντικά το localization — ιδιαίτερα για glioma που έχει ακανόνιστο σχήμα
- **`cls=1.0`** (vs default 0.5): Βοηθάει στη διάκριση μεταξύ meningioma και pituitary
- **`lr0=0.0001`**: Χαμηλό LR για fine-tuning από pretrained — αποφεύγει catastrophic forgetting
- **`mosaic=0.0`**: Το κλείσιμο του mosaic βελτιώνει την ποιότητα για medical images

### Early Stopping Παρατήρηση

Τα περισσότερα runs σταματάνε νωρίς (20-30 epochs) παρά τον ορισμό 50 epochs. Αυτό υποδηλώνει ότι:
1. Το μοντέλο μαθαίνει γρήγορα με fine-tuning από yolo11m.pt
2. Αυξάνοντας το `patience` δεν θα βοηθήσει πολύ

### mAP@50 vs mAP@50-95

Το χάσμα μεταξύ mAP@50 (0.93) και mAP@50-95 (0.70) είναι αναμενόμενο:
- mAP@50: ακρίβεια στο threshold IoU=0.5 (αρκετά χαλαρό)
- mAP@50-95: μέσος όρος IoU 0.50→0.95 (αυστηρό — αξιολογεί precision of polygon shape)

Για βελτίωση του mAP@50-95 χρειάζεται καλύτερο polygon fitting, πιθανώς με περισσότερα training data ή augmentation.

---

## Επόμενα Βήματα (Προτάσεις)

| Ιδέα | Αναμενόμενο Όφελος | Δυσκολία |
|------|-------------------|----------|
| Test set evaluation με `evaluate.py` | Επίσημα metrics | Χαμηλή |
| `cls=2.0` — focus σε classification | Καλύτερο precision per class | Χαμηλή |
| Augmentation: `degrees=10, flipud=0.5` | Robustness | Χαμηλή |
| Περισσότερα data για meningioma | Βελτίωση recall | Υψηλή |
| Ensemble best.pt + last.pt | +1-2% mAP | Μέτρια |
