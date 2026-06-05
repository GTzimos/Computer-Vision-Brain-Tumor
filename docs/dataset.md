# Dataset

## Επισκόπηση

**Dataset:** BrainTumor (MRI Brain Tumor Detection)
**Task:** Object detection / segmentation σε MRI εγκεφάλου
**Location:** `BrainTumor/`
**Εικόνες:** 3,064 MRI scans — 3 κλάσεις όγκων

---

## Κλάσεις

| ID | Όνομα | Περιγραφή |
|----|-------|-----------|
| 0 | `glioma` | Πιο επιθετικός — πρωτογενής όγκος από glial cells |
| 1 | `meningioma` | Συνήθως καλοήθης — από τις μήνιγγες |
| 2 | `pituitary` | Όγκος υπόφυσης — επηρεάζει ορμόνες |

---

## Splits

| Split | Εικόνες | Labels | Ποσοστό |
|-------|---------|--------|---------|
| `train` | 2,144 | 2,144 | 70% |
| `valid` | 612 | 612 | 20% |
| `test` | 308 | 308 | 10% |
| **Σύνολο** | **3,064** | **3,064** | — |

---

## Dataset Variants

Υπάρχουν δύο ενεργά formats — ίδιες εικόνες, διαφορετικό packaging για κάθε YOLO generation:

| Φάκελος | Χρήση | Config |
|---------|-------|--------|
| `BrainTumor/BrainTumorYolov11/` | ✅ YOLOv11 training (`train.py`) | `data.yaml` με v11 paths |
| `BrainTumor/BrainTumorYolov9/` | ✅ YOLOv9 training (`train_yolov9.py`) | `data.yaml` με v9 paths |
| `BrainTumor/BrainTumorYolov8/` | Παλαιότερη έκδοση — δεν χρησιμοποιείται | — |

---

## Δομή Φακέλων

```
BrainTumor/BrainTumorYolov11/
├── data.yaml
├── train/
│   ├── images/    ← .jpg αρχεία MRI
│   └── labels/    ← .txt αρχεία annotations
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

---

## Annotation Format

Τα labels είναι σε **YOLO segmentation format** (polygon masks — όχι απλά bounding boxes).

### Γραμματική ενός `.txt` αρχείου

```
<class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
```

- Κάθε γραμμή = ένας όγκος
- `class_id`: 0, 1, ή 2
- `x1 y1 ... xn yn`: συντεταγμένες polygon, **normalized** στο [0.0, 1.0]
- Ελάχιστα 3 σημεία (7 tokens συνολικά) — συνήθως 8-10 σημεία

### Παράδειγμα

```
2 0.395 0.562 0.434 0.568 0.462 0.540 0.465 0.486 0.457 0.438 0.417 0.426 0.376 0.467 0.370 0.523 0.395 0.562
```
→ Κλάση `pituitary` (id=2), polygon με 9 σημεία.

---

## data.yaml

```yaml
train: ../train/images
val:   ../valid/images
test:  ../test/images
nc: 3
names:
  - glioma
  - meningioma
  - pituitary
```

---

## Σημαντικές Παρατηρήσεις

**Γιατί segmentation αντί για bounding box:**
Οι όγκοι έχουν ακανόνιστο σχήμα. Τα polygon masks δίνουν ακριβέστερο περίγραμμα, ιδιαίτερα για glioma που εξαπλώνεται ασύμμετρα.

**Γιατί `mosaic=0.0`:**
Το mosaic augmentation κόβει και συνδυάζει εικόνες — αυτό παράγει μη ρεαλιστικές ιατρικές εικόνες και βλάπτει την εκπαίδευση.

**`imgsz` επιλογή:**
- `512`: Γρηγορότερο training, αρκετό για τις τρέχουσες εικόνες (train-run-9, train-yolov9-run-1)
- `768`: Υψηλότερη ανάλυση — χρησιμοποιείται σε παλαιότερα fine-tuned runs

---

## Dataset Integrity Checks

Τα automated tests στο `tests/test_data.py` ελέγχουν:

- `data.yaml` υπάρχει και έχει `nc=3`
- Class names ακριβώς `{glioma, meningioma, pituitary}`
- Κάθε split έχει εικόνες
- Κάθε εικόνα έχει αντίστοιχο label file
- Κάθε label line έχει valid polygon format (≥7 tokens, συντεταγμένες ∈ [0,1])

```bash
pytest tests/test_data.py -v
```
