# Experiments & Αποτελέσματα

## Σύνοψη Όλων των Runs

| Run | Epochs | mAP@50 | mAP@50-95 | Σημείωση |
|-----|--------|--------|-----------|----------|
| **train-glioma-strict** ⭐ | 29 | **0.9298** | 0.6951 | Καλύτερο overall |
| train-improved-4 | 75 | 0.9273 | 0.6962 | Υψηλότερο mAP50-95 |
| train-8 | 100 | 0.9221 | **0.6974** | Υψηλότερο mAP50-95 |
| train-7 | 30 | 0.9168 | 0.6962 | — |
| train-improved-5/8/9 | 21 | 0.9152 | 0.6690 | Ίδια config, ίδια αποτελέσματα |
| train-glioma-focus | 16 | 0.9139 | 0.6764 | Early stop γρήγορα |
| train-improved-6 | 1 | 0.9116 | 0.6791 | Crash/abort μετά από 1 epoch |
| train-from-best | 21 | 0.9097 | 0.6474 | — |
| train-improved | 31 | 0.8388 | 0.6107 | Χαμηλότερο LR setup |
| train-3 | 9 | 0.7703 | 0.5424 | Πρώιμο run |
| train-6 | 1 | 0.3882 | 0.2375 | Abort |
| train-improved-3 | 1 | 0.2854 | 0.1666 | Abort |

---

## Καλύτερο Run: `train-glioma-strict`

**Model:** `runs/detect/train-glioma-strict/weights/best.pt`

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

Αυτό σημαίνει ότι το μοντέλο συγκλίνει γρήγορα με αυτό το learning rate (0.0001).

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
