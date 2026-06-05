# Πώς Δουλεύει το YOLO — Training & Testing Pipeline

## Επισκόπηση

Το YOLO (You Only Look Once) είναι αλγόριθμος ανίχνευσης αντικειμένων που βλέπει μία φορά ολόκληρη την εικόνα και επιστρέφει ταυτόχρονα **πού** βρίσκονται τα αντικείμενα και **τι** είναι. Σε αντίθεση με παλαιότερες μεθόδους που σκανάρουν την εικόνα σε πολλαπλά παράθυρα, το YOLO κάνει ένα μόνο forward pass — εξ ου και το "only once".

---

## Μέρος 1: Αρχιτεκτονική YOLO

Κάθε μοντέλο YOLO αποτελείται από τρία στρώματα:

```
┌─────────────────────────────────────────────────────────┐
│                   Εικόνα Εισόδου (MRI)                  │
│                   512×512 pixels, 3 channels             │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                    1. BACKBONE                          │
│  Εξάγει χαρακτηριστικά (features) από την εικόνα       │
│  YOLOv11: C3k2 blocks + SPPF + C2PSA attention         │
│  YOLOv9:  GELAN blocks + PGI gradient flow             │
│                                                         │
│  Εξάγει feature maps 3 κλιμάκων:                       │
│    • 64×64  → μεγάλα αντικείμενα                       │
│    • 32×32  → μεσαία αντικείμενα                       │
│    • 16×16  → μικρά αντικείμενα (π.χ. pituitary)       │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                    2. NECK (FPN/PAN)                    │
│  Συνδυάζει τις 3 κλίμακες feature maps                 │
│  Feature Pyramid Network: top-down + bottom-up paths    │
│  Επιτρέπει ανίχνευση σε διαφορετικά μεγέθη ταυτόχρονα │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                    3. HEAD (Detection)                  │
│  Για κάθε θέση στα feature maps προβλέπει:             │
│    • Bounding box / polygon coordinates                 │
│    • Objectness score (υπάρχει αντικείμενο εδώ;)       │
│    • Class probabilities [glioma, meningioma, pituitary]│
└─────────────────────────────────────────────────────────┘
```

### Πλέγμα Ανίχνευσης (Grid)

Η εικόνα 512×512 χωρίζεται σε πλέγμα. Για feature map 64×64:
- Κάθε κελί 8×8 pixels της αρχικής εικόνας αντιστοιχεί σε 1 κελί του feature map
- Κάθε κελί **υπεύθυνο** για αντικείμενα που το κέντρο τους πέφτει σε αυτό
- Κάθε κελί προβλέπει: `[x, y, w, h, confidence, p_glioma, p_meningioma, p_pituitary]`

---

## Μέρος 2: Training Pipeline — Βήμα-Βήμα

### Βήμα 0: Φόρτωση Pre-trained Weights (Transfer Learning)

Πριν ξεκινήσει το training, το μοντέλο φορτώνεται με βάρη που έχουν ήδη εκπαιδευτεί στο **COCO dataset** (120.000 εικόνες, 80 κατηγορίες).

```
yolo11m.pt (pre-trained COCO)
    ↓
Backbone layers: ΠΑΓΩΝΟΥΝ μερικώς — κρατάνε τη γνώση για ακμές, υφές, σχήματα
Head layers:    ΞΕΚΙΝΑΟΥΝ εκ νέου — πρέπει να μάθουν τις 3 νέες κλάσεις
```

**Γιατί αυτό βοηθά:** Αντί το μοντέλο να μαθαίνει από μηδέν τι είναι μια καμπύλη ή μια σκούρα περιοχή, ξεκινά ήδη με αυτή τη γνώση και εξειδικεύεται στους όγκους. Εξ ου και το mAP@50 στο **epoch 2 είναι ήδη 0.80** — πολύ καλύτερο από random.

---

### Βήμα 1: Φόρτωση Batch Εικόνων

```
Dataset train/ (2.144 εικόνες)
    ↓
DataLoader: παίρνει batch_size=16 εικόνες τυχαία
    ↓
Preprocessing:
  • Resize σε 512×512
  • Κανονικοποίηση pixel values: [0,255] → [0.0, 1.0]
  • mosaic=0.0 → ΔΕΝ γίνεται συνδυασμός εικόνων (κρίσιμο για MRI)
```

**Γιατί mosaic=0.0 για MRI:** Το mosaic θα έκοβε και συνδύαζε 4 MRI εικόνες μαζί — παράγοντας εικόνες με "μισό εγκέφαλο" δίπλα σε "μισό άλλο εγκέφαλο". Αυτό δεν υπάρχει στην πραγματικότητα και μπερδεύει το μοντέλο.

---

### Βήμα 2: Forward Pass

Η εικόνα περνά μέσα από το δίκτυο:

```
Εικόνα 512×512×3
     ↓ Backbone (C3k2, SPPF, C2PSA)
Feature Maps: [64×64×256], [32×32×512], [16×16×1024]
     ↓ Neck (FPN + PAN)
Combined Features: [64×64×128], [32×32×256], [16×16×512]
     ↓ Head
Predictions per scale:
  64×64 grid → 4096 boxes  (για μεγάλους όγκους)
  32×32 grid → 1024 boxes  (για μεσαίους)
  16×16 grid →  256 boxes  (για μικρούς — pituitary)
  
Σύνολο: ~5376 candidate detections ανά εικόνα
```

Κάθε detection είναι: `[x_center, y_center, width, height, conf, p_glioma, p_meningioma, p_pituitary]`

---

### Βήμα 3: Υπολογισμός Loss

Εδώ το μοντέλο **μαθαίνει** — συγκρίνει τις προβλέψεις του με τα πραγματικά labels και υπολογίζει πόσο λάθεσε.

#### 3α. Box/Polygon Loss (βάρος: `box=10.0`)

Μετρά πόσο ακριβής είναι η θέση και το σχήμα του προβλεπόμενου polygon.

```
Χρησιμοποιεί: CIoU Loss (Complete Intersection over Union)

IoU = Εμβαδόν Τομής / Εμβαδόν Ένωσης

   Πραγματικό polygon:   ████████
   Προβλεπόμενο:           ████████
   Τομή:                   █████
   
   IoU = 5/11 = 0.45  → κακό (θέλουμε κοντά στο 1.0)
   
CIoU προσθέτει ποινές για: κέντρο, aspect ratio, overlap
```

**Γιατί box=10.0 (vs default 7.5):** Τα MRI εικόνες έχουν πολύ συγκεκριμένη ανατομία. Ένα polygon που δεν ταιριάζει ακριβώς στον όγκο έχει κλινική σημασία. Αυξάνοντας το weight, λέμε στο μοντέλο: "Η ακριβής θέση μετράει πολύ".

#### 3β. Classification Loss (βάρος: `cls=1.0`)

Μετρά αν το μοντέλο ταξινόμησε σωστά τον τύπο του όγκου.

```
Χρησιμοποιεί: Binary Cross-Entropy per class

Πραγματικό:     [glioma=1, meningioma=0, pituitary=0]
Πρόβλεψη:       [glioma=0.7, meningioma=0.2, pituitary=0.1]

Loss = -log(0.7) + (-log(1-0.2)) + (-log(1-0.1))
     = 0.357 + 0.097 + 0.046 = 0.50
```

**Γιατί cls=1.0 (vs default 0.5):** Meningioma και pituitary μπορεί να μοιάζουν στο MRI. Διπλασιάζοντας το classification weight, ενισχύουμε την ικανότητα διάκρισης κλάσεων.

#### 3γ. DFL Loss (Distribution Focal Loss)

Μετρά την αβεβαιότητα στις συντεταγμένες — βοηθά το μοντέλο να είναι "σίγουρο" για τα όρια του polygon.

#### Συνολικό Loss

```
Total Loss = (box × Box_Loss) + (cls × Cls_Loss) + (dfl × DFL_Loss)
           = (10.0 × 1.28)   + (1.0 × 1.10)     + (1.5 × 1.32)
           = 12.80 + 1.10 + 1.98
           = 15.88
```

*Παράδειγμα τιμών από epoch 69 του train-run-9*

---

### Βήμα 4: Backpropagation & Gradient Descent

Το loss "ταξιδεύει" αντίστροφα μέσα στο δίκτυο — η αλυσιδωτή παράγωγος υπολογίζει πόσο συνέβαλε κάθε βάρος στο λάθος.

```
Total Loss
    ↓ ∂Loss/∂weights  (backprop)
Gradients για κάθε παράμετρο
    ↓ AdamW Optimizer
Νέα weights = Παλιά weights - lr × gradient

lr (learning rate) = 0.0001 → πολύ μικρό βήμα
```

**Γιατί lr=0.0001:** Με μεγάλο LR (π.χ. 0.01) το μοντέλο θα "ξεχνούσε" αυτά που έμαθε από το COCO pre-training (catastrophic forgetting). Το μικρό LR επιτρέπει λεπτές διορθώσεις.

**AdamW:** Adaptive Moment Estimation + Weight Decay. Κρατά "μνήμη" από προηγούμενα gradients (momentum) — βοηθά να μην παγιδεύεται σε τοπικά ελάχιστα.

---

### Βήμα 5: Warmup Period (πρώτα 3 epochs)

```
Epoch 1: lr = 0.000033 (1/3 του τελικού)
Epoch 2: lr = 0.000066 (2/3 του τελικού)
Epoch 3: lr = 0.000099 (πλήρες)
```

Ξεκινώντας με μικρό LR αποφεύγουμε ασταθή gradients στην αρχή όταν το head είναι ακόμα μη εκπαιδευμένο.

---

### Βήμα 6: Επανάληψη ανά Epoch

```
Epoch = 1 πλήρης διέλευση ΟΛΟΥ του training set (2.144 εικόνες)

Κάθε epoch:
  2144 / 16 (batch_size) = 134 batches
  134 × forward pass + backward pass
  ↓
  Μετά κάθε epoch: Validation ───→ Υπολογισμός mAP@50
```

---

### Βήμα 7: Validation ανά Epoch

Μετά από κάθε epoch, το μοντέλο αξιολογείται στο **validation set** (612 εικόνες) χωρίς gradient updates:

```
Validation set (612 εικόνες)
    ↓ Forward pass (inference mode — χωρίς dropout/augmentation)
Predictions
    ↓ Non-Maximum Suppression (NMS)
Filtered predictions
    ↓ Σύγκριση με ground truth labels
Metrics: Precision, Recall, mAP@50, mAP@50-95
```

---

### Βήμα 8: Learning Rate Scheduling (Cosine Decay)

```
LR

0.0001 ┤          ╭─────╮
       │        ╭╯       ╰──╮
0.00001┤      ╭╯             ╰──────────────────╮
       │    ╭╯                                    ╰─
0.000001─────────────────────────────────────────────▶ epochs
       1    3                                       125
```

Το LR μειώνεται ομαλά (cosine schedule), επιτρέποντας λεπτή βελτίωση στα τελευταία epochs.

---

### Βήμα 9: Early Stopping & Best Model Saving

```
Κάθε epoch → αν mAP@50 > προηγούμενο best:
    → Αποθήκευση ως best.pt ✓
    → patience_counter = 0

Αν mAP@50 ≤ best για N συνεχόμενα epochs:
    → patience_counter += 1
    → Αν patience_counter ≥ patience: STOP

train-run-9:  patience=1000 → ουσιαστικά ΧΩΡΙΣ early stop
train-yolov9: patience=9999 → χωρίς early stop, stop από time limit (2h)
```

**Αποθηκεύονται:**
- `best.pt` → το checkpoint με το υψηλότερο mAP@50 (χρησιμοποιείται για inference)
- `last.pt` → το checkpoint του τελευταίου epoch

---

## Μέρος 3: Τι Έγινε στα Δικά Μας Runs

### train-run-9 (YOLOv11m) — Παρατηρούμενη Συμπεριφορά

```
Epoch  1: mAP@50 = 0.266  ← Warmup, μόλις ξεκίνησε το head
Epoch  2: mAP@50 = 0.800  ← ΑΛΜΑ +0.534 — Transfer learning "ξυπνά"
Epoch  3: mAP@50 = 0.849  ← Συνεχής βελτίωση
Epoch 10: mAP@50 = 0.888  ← Εδραίωση
Epoch 20: mAP@50 = 0.914  ← Πέρασε το 0.90
Epoch 34: mAP@50 = 0.926  ← Σταδιακή βελτίωση
Epoch 60: mAP@50 = 0.932  ← Πλησιάζει plateau
Epoch 69: mAP@50 = 0.934  ← ★ PEAK (best.pt αποθηκεύτηκε)
Epoch 100: mAP@50 = 0.920 ← Ελαφρά πτώση — LR πολύ μικρό
Epoch 125: mAP@50 = 0.920 ← Σταθεροποίηση
```

**Γιατί το peak στο epoch 69 και όχι αργότερα;**
Το μοντέλο έχει ήδη συγκλίνει. Το χαμηλό LR (cosine decay) στα τελευταία epochs δεν επαρκεί για ουσιαστική βελτίωση, και μικρές διακυμάνσεις στο validation set κάνουν το mAP@50 να κυμαίνεται ±0.01.

---

### train-yolov9-run-1 (YOLOv9c) — Παρατηρούμενη Συμπεριφορά

```
Epoch  1: mAP@50 = 0.587  ← Πιο ψηλό start από YOLOv11 (0.266)
Epoch  3: mAP@50 = 0.862  ← Πολύ γρήγορη ανάκαμψη
Epoch  7: mAP@50 = 0.894  ← Σχεδόν 0.90 ήδη
Epoch 16: mAP@50 = 0.907  ← Πέρασε το 0.90
Epoch 30: mAP@50 = 0.906  ← Μικρή στασιμότητα
Epoch 43: mAP@50 = 0.924  ← ★ PEAK
Epoch 60: mAP@50 = 0.916  ← Μικρή πτώση
Epoch 80: mAP@50 = 0.916  ← Stop (time limit)
```

**Παρατήρηση:** Το YOLOv9 ξεκίνησε υψηλότερα στο epoch 1 (0.587 vs 0.266), πιθανώς λόγω της PGI αρχιτεκτονικής που βελτιώνει τη ροή των gradients από την αρχή. Ωστόσο, κορυφώθηκε χαμηλότερα (0.924 vs 0.934).

---

## Μέρος 4: Testing/Inference Pipeline

### Βήμα 1: Φόρτωση best.pt

```python
model = YOLO("runs/detect/train-run-9/weights/best.pt")
```

Το `best.pt` περιέχει:
- Τα τελικά βάρη (όλα τα layers)
- Τη δομή του μοντέλου
- Τα ονόματα κλάσεων [glioma, meningioma, pituitary]

---

### Βήμα 2: Forward Pass (Inference Mode)

```
Εικόνα MRI
    ↓ Resize 512×512, normalize
    ↓ Backbone + Neck + Head
~5376 candidate detections
```

Διαφορά από training:
- **Κανένα gradient computation** (torch.no_grad())
- **Κανένα augmentation**
- **Batch Normalization** σε eval mode (χρησιμοποιεί running statistics, όχι batch statistics)

---

### Βήμα 3: Non-Maximum Suppression (NMS)

Το μοντέλο παράγει χιλιάδες πιθανά detections — οι περισσότερες επικαλύπτονται. Το NMS τα φιλτράρει:

```
Αρχικά detections: 5376 candidate boxes
    ↓ Φίλτρο 1: confidence < 0.25 → απόρριψη
Detections: ~20-50
    ↓ Φίλτρο 2: IoU > 0.7 μεταξύ overlapping boxes → κρατά μόνο το καλύτερο
Τελικές Detections: 1-5 ανά εικόνα
```

**Παράδειγμα NMS:**
```
Box A: glioma, conf=0.92, [100,150,200,250]
Box B: glioma, conf=0.87, [105,148,198,252]  ← IoU(A,B)=0.89 > 0.7 → ΑΠΟΡΡΙΠΤΕΤΑΙ
Box C: pituitary, conf=0.78, [300,200,340,240] ← διαφορετική περιοχή → ΚΡΑΤΙΕΤΑΙ
```

---

### Βήμα 4: Polygon Decoding

Το μοντέλο έχει εκπαιδευτεί για segmentation — εκτός από bounding box, επιστρέφει και τα σημεία του polygon:

```
Raw output: [x_center, y_center, w, h] + [σ1, σ2, ..., σ32] (polygon offsets)
    ↓ Decode
Polygon: [(x1,y1), (x2,y2), ..., (x8,y8)]  → normalized [0,1]
    ↓ Denormalize
Pixel coordinates: [(52,76), (67,81), ...]  → για εικόνα 512×512
```

---

### Βήμα 5: Υπολογισμός Metrics (Evaluation)

Κατά το `evaluate.py` ή τη **validation** ανά epoch, οι metrics υπολογίζονται ως εξής:

#### Precision και Recall

```
Για κάθε detection, ορίζεται ως:
  • True Positive (TP): IoU(predicted, ground_truth) ≥ 0.50 ΚΑΙ σωστή κλάση
  • False Positive (FP): IoU < 0.50 Ή λάθος κλάση (phantom detection)
  • False Negative (FN): ground_truth χωρίς αντίστοιχο prediction

Precision = TP / (TP + FP)
           "Από όσα βρήκε, πόσα ήταν σωστά;"

Recall    = TP / (TP + FN)
           "Από όσα υπήρχαν, πόσα βρήκε;"
```

**Παράδειγμα από train-run-9, epoch 69:**
```
Precision = 0.9071  → 90.7% των detections ήταν σωστά
Recall    = 0.9040  → βρέθηκε το 90.4% των πραγματικών όγκων
```

#### mAP@50 (Mean Average Precision at IoU=0.50)

```
Βήμα 1: Για κάθε κλάση ξεχωριστά, ταξινομεί τα detections κατά confidence
Βήμα 2: Υπολογίζει Precision-Recall curve
Βήμα 3: Average Precision (AP) = εμβαδόν κάτω από P-R curve
Βήμα 4: mAP = μέσος όρος AP για όλες τις κλάσεις

          AP_glioma + AP_meningioma + AP_pituitary
mAP@50 = ────────────────────────────────────────
                           3
```

**Η P-R curve:**
```
Precision
1.0 ┤ ●────────────╮
    │              ╰──╮
0.8 ┤                 ╰──╮
    │                    ╰──●
0.6 ┤
    └────────────────────────── Recall
    0       0.5             1.0

AP = εμβαδόν = ~0.934 (για glioma, epoch 69)
```

#### mAP@50-95

Ίδια διαδικασία, αλλά επαναλαμβάνεται για 10 διαφορετικά IoU thresholds:

```
IoU thresholds: [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

mAP@50-95 = μέσος όρος των AP σε όλα τα thresholds

Γιατί μειώνεται: Στο IoU=0.95, ο predicted polygon πρέπει να ταιριάζει
σχεδόν τέλεια με το ground truth — εξαιρετικά δύσκολο για σύνθετα σχήματα.
```

**train-run-9, epoch 69:**
```
mAP@50    = 0.9344  (χαλαρό κριτήριο — μισή επικάλυψη αρκεί)
mAP@50-95 = 0.7001  (αυστηρό — μετράει την ακρίβεια σχήματος)
Χάσμα     = 0.234   → αντανακλά την πολυπλοκότητα polygon segmentation
```

---

## Μέρος 5: Ροή Δεδομένων — Πλήρης Εικόνα

```
┌──────────────────────────────────────────────────────────────────┐
│                         TRAINING                                  │
│                                                                  │
│  train/ (2144 εικόνες)                                           │
│      ↓ DataLoader (batch=16, shuffle=True)                       │
│      ↓ Forward Pass → Predictions                                │
│      ↓ Loss = box×BoxLoss + cls×ClsLoss + 1.5×DFLLoss           │
│      ↓ Backward Pass → Gradients                                 │
│      ↓ AdamW: weights -= lr × gradients                          │
│                         ↕ (κάθε epoch)                           │
│  valid/ (612 εικόνες)                                            │
│      ↓ Forward Pass (no grad)                                    │
│      ↓ NMS → Filtered Detections                                 │
│      ↓ Compare with labels → TP, FP, FN                         │
│      ↓ P-R curve → AP per class → mAP@50                        │
│      ↓ Αν mAP@50 > best: αποθήκευση best.pt                     │
│                                                                  │
│  Επανάληψη για 125 epochs (train-run-9)                          │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│                         TESTING                                   │
│                                                                  │
│  Φόρτωση best.pt (epoch 69, mAP@50=0.9344)                       │
│      ↓                                                           │
│  test/ (308 εικόνες — δεν έχουν δει ποτέ το μοντέλο)            │
│      ↓ Forward Pass (inference mode)                             │
│      ↓ NMS (conf>0.25, IoU>0.7)                                  │
│      ↓ Polygon Decode                                            │
│      ↓ Compare with labels → Final Metrics                       │
│                                                                  │
│  Αποτέλεσμα: Precision=0.907, Recall=0.904, mAP@50=0.934        │
└──────────────────────────────────────────────────────────────────┘
```

---

## Μέρος 6: Loss Curves — Τι Σημαίνουν

Τα training runs αποθηκεύουν loss per epoch στο `results.csv`. Η εξέλιξη για train-run-9:

```
Box Loss:   1.61 → 1.21 → 0.85 → 0.58 → 0.39    (epoch 1→10→40→80→125)
Cls Loss:   4.35 → 1.34 → 0.70 → 0.46 → 0.33
DFL Loss:   1.40 → 1.11 → 0.95 → 0.85 → 0.80
```

**Ερμηνεία:**
- Όλα τα losses **μειώνονται** → το μοντέλο μαθαίνει ✓
- Το Box Loss μειώνεται γρηγορότερα → η θέση των boxes σταθεροποιείται νωρίς
- Το DFL Loss μειώνεται πιο αργά → η ακρίβεια σχήματος polygon είναι πιο δύσκολη
- Το Cls Loss φτάνει χαμηλά τιμές → οι κλάσεις διακρίνονται καλά

**Validation losses (σε relation με training):**
```
Αν val_loss >> train_loss → Overfitting (το μοντέλο απομνημόνευσε training)
Αν val_loss ≈ train_loss → Καλή γενίκευση ✓ (αυτό παρατηρήθηκε)
```

---

## Σύνοψη Βημάτων

| Φάση | Βήμα | Τι γίνεται |
|------|------|------------|
| **Training** | 0 | Φόρτωση pre-trained weights (COCO) |
| | 1 | Φόρτωση batch εικόνων (16 εικόνες) |
| | 2 | Forward pass → ~5376 predictions ανά εικόνα |
| | 3 | Υπολογισμός Box + Cls + DFL loss |
| | 4 | Backpropagation → gradients |
| | 5 | AdamW: ενημέρωση βαρών |
| | 6 | Επανάληψη για 134 batches (= 1 epoch) |
| | 7 | Validation: mAP@50 στα 612 val εικόνες |
| | 8 | Αν best mAP@50: αποθήκευση best.pt |
| | 9 | Επανάληψη για 125 epochs |
| **Testing** | 1 | Φόρτωση best.pt (epoch 69) |
| | 2 | Forward pass σε 308 test εικόνες |
| | 3 | NMS → φιλτράρισμα detections |
| | 4 | Decode polygons |
| | 5 | Σύγκριση με labels → Precision, Recall, mAP |
