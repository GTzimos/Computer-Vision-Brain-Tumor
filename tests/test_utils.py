import pytest
from pathlib import Path

from src.brain_tumor.utils import find_best_model


def _make_results_csv(folder: Path, map50: float, map5095: float = 0.4) -> None:
    folder.mkdir(parents=True)
    weights = folder / "weights"
    weights.mkdir()
    (weights / "best.pt").write_text("dummy")
    csv = folder / "results.csv"
    csv.write_text(
        "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
        f"1,0.80,0.75,{map50},{map5095}\n"
        f"2,0.82,0.78,{map50 + 0.01},{map5095 + 0.01}\n"
    )


def test_no_runs_dir(tmp_path):
    result = find_best_model(runs_dir=tmp_path / "runs" / "detect")
    assert result is None


def test_empty_runs_dir(tmp_path):
    runs = tmp_path / "runs" / "detect"
    runs.mkdir(parents=True)
    result = find_best_model(runs_dir=runs)
    assert result is None


def test_single_run(tmp_path):
    runs = tmp_path / "runs" / "detect"
    _make_results_csv(runs / "train1", map50=0.75)
    result = find_best_model(runs_dir=runs)
    assert result is not None
    assert result["name"] == "train1"
    assert pytest.approx(result["mAP50"], abs=1e-3) == 0.76


def test_picks_best_of_multiple_runs(tmp_path):
    runs = tmp_path / "runs" / "detect"
    _make_results_csv(runs / "train1", map50=0.70)
    _make_results_csv(runs / "train2", map50=0.85)
    _make_results_csv(runs / "train3", map50=0.80)
    result = find_best_model(runs_dir=runs)
    assert result["name"] == "train2"


def test_skips_run_without_weights(tmp_path):
    runs = tmp_path / "runs" / "detect"
    folder = runs / "train1"
    folder.mkdir(parents=True)
    csv = folder / "results.csv"
    csv.write_text(
        "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,0.80,0.75,0.80,0.55\n"
    )
    # δεν δημιουργήθηκε weights/best.pt
    result = find_best_model(runs_dir=runs)
    assert result is None


def test_skips_missing_columns(tmp_path):
    runs = tmp_path / "runs" / "detect"
    folder = runs / "train1"
    folder.mkdir(parents=True)
    (folder / "weights").mkdir()
    (folder / "weights" / "best.pt").write_text("dummy")
    (folder / "results.csv").write_text("epoch,loss\n1,0.5\n")
    result = find_best_model(runs_dir=runs)
    assert result is None


def test_result_fields(tmp_path):
    runs = tmp_path / "runs" / "detect"
    _make_results_csv(runs / "train1", map50=0.80, map5095=0.55)
    result = find_best_model(runs_dir=runs)
    assert set(result.keys()) == {"name", "path", "epoch", "precision", "recall", "mAP50", "mAP50-95"}
    assert result["epoch"] == 2
