import pytest
from pathlib import Path

from src.brain_tumor.config import TrainConfig


def test_defaults():
    cfg = TrainConfig()
    assert cfg.epochs == 300
    assert cfg.imgsz == 768
    assert cfg.batch == 12
    assert cfg.optimizer == "AdamW"
    assert cfg.lr0 == 0.0001
    assert cfg.box == 10.0
    assert cfg.cls == 1.0
    assert cfg.mosaic == 0.0
    assert cfg.patience == 20


def test_validate_missing_data(tmp_path):
    cfg = TrainConfig(data=tmp_path / "nonexistent.yaml")
    with pytest.raises(FileNotFoundError, match="data.yaml not found"):
        cfg.validate()


def test_validate_bad_epochs(tmp_path):
    data = tmp_path / "data.yaml"
    data.write_text("nc: 3\n")
    cfg = TrainConfig(data=data, epochs=0)
    with pytest.raises(ValueError, match="epochs must be >= 1"):
        cfg.validate()


def test_validate_bad_batch(tmp_path):
    data = tmp_path / "data.yaml"
    data.write_text("nc: 3\n")
    cfg = TrainConfig(data=data, batch=0)
    with pytest.raises(ValueError, match="batch must be >= 1"):
        cfg.validate()


def test_validate_bad_lr(tmp_path):
    data = tmp_path / "data.yaml"
    data.write_text("nc: 3\n")
    cfg = TrainConfig(data=data, lr0=0.0)
    with pytest.raises(ValueError, match="lr0 must be > 0"):
        cfg.validate()


def test_validate_passes(tmp_path):
    data = tmp_path / "data.yaml"
    data.write_text("nc: 3\n")
    cfg = TrainConfig(data=data)
    cfg.validate()  # should not raise
