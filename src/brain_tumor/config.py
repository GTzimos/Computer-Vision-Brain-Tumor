from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    # Data
    data: Path = Path("BrainTumor/BrainTumorYolov11/data.yaml")
    baseline_model: str = "yolo11m.pt"
    run_name: str = "train-run"

    # Training
    epochs: int = 125
    imgsz: int = 512
    batch: int = 16
    patience: int = 1000  # Disable early stopping - run all epochs
    device: int = 0
    workers: int = 2  # keep low to avoid WinError 1450 (resource exhaustion)
    # Whether to resume from the best previous run when available
    resume_from_best: bool = False
    # Quick training mode: uses smaller images, larger batch, more workers, fewer epochs
    fast_mode: bool = False

    # Optimizer
    optimizer: str = "AdamW"
    lr0: float = 0.0001

    # Loss weights
    box: float = 10.0
    cls: float = 1.0

    # Augmentation
    mosaic: float = 0.0

    def validate(self) -> None:
        if not self.data.exists():
            raise FileNotFoundError(f"data.yaml not found: {self.data}")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch < 1:
            raise ValueError("batch must be >= 1")
        if self.lr0 <= 0:
            raise ValueError("lr0 must be > 0")
