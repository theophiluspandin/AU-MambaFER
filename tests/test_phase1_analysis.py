"""Phase 1 analysis, fixed before any result (c2_plan section 15): descriptive, paired by seed,
screening only (rule 7.3), the E6 symmetric comparator kept out of the 12-configuration table."""

import pytest


def _row(name, seed, uar):
    return {"name": name, "seed": seed, "select_uar": uar, "val_uar": uar, "val_war": 0.7,
            "epochs": 12, "best_epoch": 9, "hours": 3.5, "status": "trained"}  # fmt: skip


ROWS = [
    _row("C0", 42, 0.66), _row("C0", 43, 0.65), _row("C0", 44, 0.67),
    _row("T1", 42, 0.62), _row("T1", 43, 0.63), _row("T1", 44, 0.61),
    _row("A1", 42, 0.655),
    _row("C0_sym", 42, 0.655), _row("C0_sym", 43, 0.64), _row("C0_sym", 44, 0.66),
]  # fmt: skip


def test_constants_are_the_locked_ones(tool):
    a = tool("phase1_analysis")
    assert a.HALF_WIDTH_PP == 2.8  # rule 7.3, bootstrap half-width of the clean rerun
    assert "gradient reach below the locked criterion" in a.LABEL


def test_paired_difference_uses_shared_seeds_only(tool):
    a = tool("phase1_analysis")
    d = a.paired(ROWS, "T1", "C0")
    assert d["seeds"] == [42, 43, 44]
    assert d["diffs_pp"] == pytest.approx([-4.0, -2.0, -6.0])
    assert d["mean_pp"] == pytest.approx(-4.0) and d["n_negative"] == 3
    assert d["label"] == "candidate effect (screening only)"
    one = a.paired(ROWS, "A1", "C0")
    assert one["seeds"] == [42] and one["diffs_pp"] == pytest.approx([-0.5])
    assert one["label"] == "within noise (|mean| < 2.8 pp)"
    assert a.paired(ROWS, "A2", "C0")["seeds"] == []


def test_report_separates_gate_main_table_and_e6(tool):
    a = tool("phase1_analysis")
    md = a.report(ROWS)
    assert a.LABEL in md and "test set not used" in md
    main, e6 = md.split("## E6")[0], md.split("## E6")[1]
    assert "C0_sym" not in main  # comparator not ranked with the 12 configurations
    assert "C0_sym" in e6 and "paired by seed" in e6
    assert "p-value" not in md.lower()  # n = 3, descriptive only


def test_report_survives_missing_runs(tool):
    a = tool("phase1_analysis")
    assert a.LABEL in a.report([])
    assert a.LABEL in a.report([_row("C0", 42, 0.66)])
