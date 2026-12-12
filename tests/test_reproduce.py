import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "reproduce", Path(__file__).resolve().parents[1] / "scripts" / "reproduce.py"
)
reproduce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reproduce)


def _fold(root: Path, k: int, uar: list[float]) -> None:
    d = root / f"run/Fold {k}"
    d.mkdir(parents=True)
    (d / "history.json").write_text(json.dumps({"val_uar": uar, "val_war": [u + 0.1 for u in uar]}))


def test_best_last_and_tolerance(tmp_path):
    _fold(tmp_path, 1, [0.50, 0.70, 0.60])
    _fold(tmp_path, 2, [0.40, 0.60, 0.65])
    row = {
        "name": "x",
        "protocol": "C",
        "kind": "v1_history",
        "glob": "run/Fold */history.json",
        "metric": "val_uar",
    }
    best = reproduce.evaluate({**row, "reduce": "best", "published": 67.5}, tmp_path, 0.5)
    assert (best["value"], best["status"]) == (67.5, "PASS")
    last = reproduce.evaluate({**row, "reduce": "last", "published": 67.5}, tmp_path, 0.5)
    assert (last["value"], last["status"]) == (62.5, "FAIL")
    war = reproduce.evaluate(
        {**row, "metric": "val_war", "reduce": "best", "published": 77.5}, tmp_path, 0.5
    )
    assert war["value"] == 77.5  # WAR taken at the best-UAR epoch, not at its own maximum


def test_missing_source(tmp_path):
    row = {
        "name": "x",
        "protocol": "B",
        "kind": "v1_history",
        "glob": "none/*.json",
        "metric": "val_uar",
        "reduce": "last",
        "published": 1.0,
    }
    assert reproduce.evaluate(row, tmp_path, 0.5)["status"] == "MISSING"


def test_last_digit_tolerance_catches_k5_error(tmp_path):
    assert abs(reproduce.last_digit_tolerance(44.32) - 0.01) < 1e-6
    assert abs(reproduce.last_digit_tolerance(57.9) - 0.1) < 1e-6
    for k, u in enumerate((0.6673, 0.6847, 0.6542, 0.6718, 0.6938), 1):  # corrected K=5 folds
        _fold(tmp_path, k, [0.5, u, u - 0.03])
    row = {
        "name": "K5",
        "protocol": "C",
        "kind": "v1_history",
        "glob": "run/Fold */history.json",
        "metric": "val_uar",
        "reduce": "best",
    }
    assert reproduce.evaluate({**row, "published": 67.44}, tmp_path)["status"] == "PASS"
    assert reproduce.evaluate({**row, "published": 67.61}, tmp_path)["status"] == "FAIL"
