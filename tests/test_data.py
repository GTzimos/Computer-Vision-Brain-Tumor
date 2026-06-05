"""Βασικοί έλεγχοι dataset: ύπαρξη αρχείων, έγκυρη μορφή YOLO labels."""

import pytest
from pathlib import Path
import yaml


DATASET_ROOT = Path("BrainTumor/BrainTumorYolov11")
DATA_YAML = DATASET_ROOT / "data.yaml"
SPLITS = ["train", "valid", "test"]
NUM_CLASSES = 3
CLASS_NAMES = {"glioma", "meningioma", "pituitary"}


@pytest.fixture(scope="module")
def data_config():
    if not DATA_YAML.exists():
        pytest.skip("Dataset not present in this environment")
    with open(DATA_YAML) as f:
        return yaml.safe_load(f)


def test_data_yaml_exists():
    assert DATA_YAML.exists(), f"Missing {DATA_YAML}"


def test_num_classes(data_config):
    assert data_config["nc"] == NUM_CLASSES


def test_class_names(data_config):
    assert set(data_config["names"]) == CLASS_NAMES


@pytest.mark.parametrize("split", SPLITS)
def test_split_images_exist(split):
    images_dir = DATASET_ROOT / split / "images"
    if not images_dir.exists():
        pytest.skip(f"Split directory not found: {images_dir}")
    images = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    assert len(images) > 0, f"No images found in {images_dir}"


@pytest.mark.parametrize("split", SPLITS)
def test_labels_match_images(split):
    images_dir = DATASET_ROOT / split / "images"
    labels_dir = DATASET_ROOT / split / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        pytest.skip(f"Split directories not found for {split}")

    images = {p.stem for p in images_dir.glob("*") if p.suffix in {".jpg", ".png"}}
    labels = {p.stem for p in labels_dir.glob("*.txt")}
    missing = images - labels
    assert len(missing) == 0, f"{split}: {len(missing)} images have no label file"


@pytest.mark.parametrize("split", ["train", "valid"])
def test_label_format(split):
    """Labels σε YOLO segmentation format: class_id x1 y1 x2 y2 ... (>= 7 τιμές, ζυγός αριθμός συντεταγμένων)."""
    labels_dir = DATASET_ROOT / split / "labels"
    if not labels_dir.exists():
        pytest.skip(f"Labels dir not found: {labels_dir}")

    label_files = list(labels_dir.glob("*.txt"))[:50]  # ελέγχει τα πρώτα 50 για ταχύτητα
    for label_file in label_files:
        lines = label_file.read_text().strip().splitlines()
        for line in lines:
            parts = line.split()
            # segmentation: class_id + τουλάχιστον 3 ζεύγη x,y = min 7 tokens
            assert len(parts) >= 7, f"Too few values in {label_file}: {line!r}"
            assert (len(parts) - 1) % 2 == 0, f"Odd number of coordinates in {label_file}: {line!r}"
            cls_id = int(parts[0])
            assert 0 <= cls_id < NUM_CLASSES, f"Invalid class {cls_id} in {label_file}"
            coords = [float(x) for x in parts[1:]]
            assert all(0.0 <= c <= 1.0 for c in coords), f"Coords out of range in {label_file}: {line!r}"
