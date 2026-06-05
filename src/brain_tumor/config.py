from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    # Data
    data: Path = Path("BrainTumor/BrainTumorYolov11/data.yaml")
    baseline_model: str = "yolo11m.pt"
    run_name: str = "train-run-9-glioma"

    # Training
    epochs: int = 125
    time: float | None = 1.0  # max training time in hours (None = no limit)
    imgsz: int = 512
    batch: int = 16
    patience: int = 1000  # disabled — run all epochs
    device: int = 0
    workers: int = 2  # keep low to avoid WinError 1450 (resource exhaustion)
    resume_from_best: bool = False
    fast_mode: bool = False

    # Optimizer
    optimizer: str = "AdamW"
    lr0: float = 0.0001

    # Loss weights
    box: float = 10.0
    cls: float = 1.5

    # Augmentation
    mosaic: float = 0.0

    # Glioma-focused loss
    glioma_class_idx: int = 0  # 0=glioma per data.yaml class order
    glioma_pos_weight: float = 3.0  # >1 penalises missed glioma detections more

    def validate(self) -> None:
        if not self.data.exists():
            raise FileNotFoundError(f"data.yaml not found: {self.data}")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch < 1:
            raise ValueError("batch must be >= 1")
        if self.lr0 <= 0:
            raise ValueError("lr0 must be > 0")
