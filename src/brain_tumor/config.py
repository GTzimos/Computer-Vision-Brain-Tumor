from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    # Δεδομένα
    data: Path = Path("BrainTumor/BrainTumorYolov11/data.yaml")
    baseline_model: str = "yolo11m.pt"
    run_name: str = "train-run-9-glioma"

    # Εκπαίδευση
    epochs: int = 125
    time: float | None = 1.0  # μέγιστος χρόνος εκπαίδευσης σε ώρες (None = χωρίς όριο)
    imgsz: int = 512
    batch: int = 16
    patience: int = 1000  # απενεργοποιημένο — τρέχει όλα τα epochs
    device: int = 0
    workers: int = 2  # χαμηλά για αποφυγή WinError 1450 (resource exhaustion)
    resume_from_best: bool = False
    fast_mode: bool = False

    # Βελτιστοποιητής
    optimizer: str = "AdamW"
    lr0: float = 0.0001

    # Βάρη loss
    box: float = 10.0
    cls: float = 1.5

    # Augmentation
    mosaic: float = 0.0

    # Loss εστιασμένο στο glioma
    glioma_class_idx: int = 0  # 0=glioma σύμφωνα με τη σειρά κλάσεων στο data.yaml
    glioma_pos_weight: float = 3.0  # >1 τιμωρεί περισσότερο τις χαμένες glioma ανιχνεύσεις

    def validate(self) -> None:
        if not self.data.exists():
            raise FileNotFoundError(f"data.yaml not found: {self.data}")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch < 1:
            raise ValueError("batch must be >= 1")
        if self.lr0 <= 0:
            raise ValueError("lr0 must be > 0")
