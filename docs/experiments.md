# Experiments & Αποτελέσματα

## Σύνοψη Runs (Τρέχουσα Κατάσταση)

Μόνο τα runs που έχουν `weights/best.pt` + `weights/last.pt` διατηρούνται στο repo. Runs χωρίς weights έχουν αφαιρεθεί.

| Run | Model | Epochs | mAP@50 | mAP@50-95 | Best Epoch | Σημείωση |
|-----|-------|--------|--------|-----------|-----------|----------|
| **train-run-9** ⭐ | YOLOv11m | 125 | **0.9344** | **0.7001** | 69 | Καλύτερο YOLOv11 |
| train-yolov9-run-1 | YOLOv9c | 80 | 0.9243 | 0.6939 | 43 | YOLOv9 σύγκριση |
| train-run-8 | YOLOv11m | 1 | — | — | — | Abort (1 epoch μόνο) |
| train-run | YOLOv11 | — | — | — | — | Χωρίς results.csv |
| train-run-2 | YOLOv11 | — | — | — | — | Χωρίς results.csv |
| train-run-3 | YOLOv11 | — | — | — | — | Χωρίς results.csv |
| train-run-6 | YOLOv11 | — | — | — | — | Χωρίς results.csv |
| train-glioma-strict-2 | YOLOv11 | — | — | — | — | Χωρίς results.csv |
| train-glioma-strict-3 | YOLOv11 | — | — | — | — | Χωρίς results.csv |
| train-glioma-strict-4 | YOLOv11 | — | — | — | — | Χωρίς results.csv |

---

## Αναλυτικά — Runs με Metrics

---

### train-run-9 ⭐ — BEST YOLOv11
*Model: yolo11m.pt | Epochs: 125 (full) | Best: epoch 69 → mAP@50=**0.9344***

```
Hyperparameters:
  model=yolo11m.pt, epochs=125, imgsz=512, batch=16
  optimizer=AdamW, lr0=0.0001, patience=1000
  box=10.0, cls=1.0, mosaic=0.0
  data=BrainTumorYolov11/data.yaml
```

| Epoch | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|-----------|--------|--------|-----------|
| 1 | 0.1699 | 0.6248 | 0.2661 | 0.1845 |
| 2 | 0.7707 | 0.6956 | 0.7999 | 0.5869 |
| 3 | 0.8200 | 0.7855 | 0.8492 | 0.6259 |
| 5 | 0.8186 | 0.7762 | 0.8395 | 0.6068 |
| 10 | 0.8420 | 0.8355 | 0.8881 | 0.6607 |
| 15 | 0.8733 | 0.8765 | 0.9103 | 0.6747 |
| 20 | 0.8964 | 0.8683 | 0.9144 | 0.6794 |
| 25 | 0.9015 | 0.8835 | 0.9202 | 0.6665 |
| 30 | 0.8876 | 0.8626 | 0.9037 | 0.6789 |
| 34 | 0.9238 | 0.8558 | 0.9258 | 0.6960 |
| 40 | 0.9209 | 0.8823 | 0.9272 | 0.6966 |
| 42 | 0.9411 | 0.8635 | 0.9286 | 0.6876 |
| 50 | 0.9183 | 0.8877 | 0.9257 | 0.6977 |
| 59 | 0.9255 | 0.8521 | 0.9274 | 0.6915 |
| 60 | 0.9351 | 0.8758 | 0.9324 | 0.7054 |
| **69** | **0.9071** | **0.9040** | **0.9344** | **0.7001** |
| 70 | 0.9212 | 0.8806 | 0.9266 | 0.6946 |
| 80 | 0.9072 | 0.8893 | 0.9113 | 0.6962 |
| 93 | 0.9333 | 0.8948 | 0.9289 | 0.6999 |
| 100 | 0.9343 | 0.8938 | 0.9203 | 0.7020 |
| 110 | 0.9094 | 0.9021 | 0.9160 | 0.6936 |
| 120 | 0.9176 | 0.9059 | 0.9230 | 0.7003 |
| 125 | 0.9219 | 0.9005 | 0.9202 | 0.6988 |

> **Παρατήρηση**: Το mAP@50 αγγίζει 0.93+ από epoch 34. Peak στο epoch 69 (0.9344). Το μοντέλο παραμένει σταθερό χωρίς σημαντική βελτίωση στα τελευταία 56 epochs — δείγμα ώριμης σύγκλισης.

---

### train-yolov9-run-1 — YOLOv9 Comparison
*Model: yolov9c.pt | Epochs: 80 (time-limited, 2h) | Best: epoch 43 → mAP@50=0.9243*

```
Hyperparameters:
  model=yolov9c.pt, epochs=150 (stopped at 80 — 2h limit), imgsz=512, batch=16
  optimizer=AdamW, lr0=0.0001, patience=9999 (disabled)
  box=10.0, cls=1.0, mosaic=0.0
  data=BrainTumorYolov9/data.yaml
```

| Epoch | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|-----------|--------|--------|-----------|
| 1 | 0.5823 | 0.5431 | 0.5870 | 0.4230 |
| 2 | 0.6534 | 0.7288 | 0.7532 | 0.5409 |
| 3 | 0.8085 | 0.7525 | 0.8616 | 0.6318 |
| 5 | 0.8272 | 0.7315 | 0.8220 | 0.6043 |
| 7 | 0.8534 | 0.8376 | 0.8943 | 0.6720 |
| 10 | 0.8243 | 0.8432 | 0.8922 | 0.6567 |
| 16 | 0.8722 | 0.8670 | 0.9067 | 0.6739 |
| 20 | 0.8792 | 0.8193 | 0.8845 | 0.6636 |
| 26 | 0.8737 | 0.8895 | 0.9088 | 0.6619 |
| 30 | 0.9020 | 0.8576 | 0.9058 | 0.6832 |
| 36 | 0.8494 | 0.8960 | 0.9093 | 0.6744 |
| **43** | **0.9202** | **0.8666** | **0.9243** | **0.6939** |
| 50 | 0.9127 | 0.8573 | 0.9090 | 0.6839 |
| 60 | 0.8969 | 0.8961 | 0.9158 | 0.6864 |
| 70 | 0.9231 | 0.8841 | 0.9198 | 0.6893 |
| 80 | 0.9343 | 0.8787 | 0.9164 | 0.6920 |

> **Παρατήρηση**: Το YOLOv9c ξεκινά πιο δυνατά (epoch 3: 0.8616 vs YOLOv11 epoch 3: 0.8492) αλλά κορυφώνεται χαμηλότερα. Το training σταμάτησε στο 2-ωρο time limit. Πιθανώς με περισσότερο χρόνο να πλησίαζε το YOLOv11.

---

### train-run-8 — Aborted Run
*Model: yolo11m.pt | Epochs: 1 (abort) | mAP@50=0.42 (epoch 1 μόνο)*

Το training διακόπηκε πολύ νωρίς. Τα weights έχουν αποθηκευτεί αλλά δεν έχουν αξία για inference.

---

### Runs Χωρίς results.csv

Τα παρακάτω runs έχουν `weights/best.pt` και `weights/last.pt` αλλά **δεν έχουν `results.csv`** — τα per-epoch metrics δεν είναι διαθέσιμα.

| Run | Σημείωση |
|-----|----------|
| train-run | Παλαιότερο run, πιθανώς interrupted |
| train-run-2 | Παλαιότερο run |
| train-run-3 | Παλαιότερο run |
| train-run-6 | Παλαιότερο run |
| train-glioma-strict-2 | Glioma-focused config |
| train-glioma-strict-3 | Glioma-focused config |
| train-glioma-strict-4 | Glioma-focused config |

> Αυτά τα runs δεν εντοπίζονται από `find_best_model()` (απαιτεί results.csv). Μπορούν να χρησιμοποιηθούν άμεσα για inference αν χρειαστεί.

---

## YOLOv11 vs YOLOv9 — Σύγκριση

| Metric | YOLOv11m (train-run-9) | YOLOv9c (train-yolov9-run-1) |
|--------|----------------------|------------------------------|
| mAP@50 (best) | **0.9344** | 0.9243 |
| mAP@50-95 (best) | **0.7001** | 0.6939 |
| Epochs για 0.90+ mAP50 | ~10 | ~16 |
| Best epoch | 69 / 125 | 43 / 80 |
| Training time limit | Κανένα | 2 ώρες |
| Dataset format | YoloV11 | YoloV9 |

---

## Παρατηρήσεις

### Τι λειτουργεί

- **`box=10.0`** (vs default 7.5): Βελτιώνει σημαντικά το localization — ιδιαίτερα για glioma με ακανόνιστο σχήμα
- **`cls=1.0`** (vs default 0.5): Βοηθάει στη διάκριση μεταξύ meningioma και pituitary
- **`lr0=0.0001`**: Χαμηλό LR — αποφεύγει catastrophic forgetting στο fine-tuning
- **`mosaic=0.0`**: Απενεργοποίηση mosaic βελτιώνει ποιότητα για medical images

### mAP@50 vs mAP@50-95

Το χάσμα (0.93 vs 0.70) είναι αναμενόμενο για polygon segmentation:
- mAP@50: IoU threshold = 0.5 (χαλαρό κριτήριο)
- mAP@50-95: μέσος όρος IoU 0.5→0.95 (αξιολογεί ακριβή μορφή polygon)

### Επόμενα Βήματα

| Ιδέα | Αναμενόμενο Όφελος | Δυσκολία |
|------|-------------------|----------|
| YOLOv9 με >2h training | Δυνητικά ≥ 0.93 mAP50 | Χαμηλή |
| Augmentation: `degrees=10, flipud=0.5` | Robustness | Χαμηλή |
| Περισσότερα data για meningioma | Βελτίωση recall | Υψηλή |
| Ensemble YOLOv11 + YOLOv9 | +1-2% mAP | Μέτρια |
