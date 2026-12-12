import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools/prepare_dataset.py"
spec = importlib.util.spec_from_file_location("prepare_dataset", SCRIPT)
prepare_dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_dataset)
GB = 1e9


def test_small_cache_fits_on_a_disk_with_less_than_10_gb_free():
    # CI runners had 9.5 GB free; the e2e cache needs almost nothing.
    assert prepare_dataset.enough_space(0.01 * GB, 9.5 * GB)


def test_cache_larger_than_the_free_space_is_refused():
    assert not prepare_dataset.enough_space(9.0 * GB, 9.5 * GB)


def test_large_disk_keeps_the_10_gb_margin():
    assert prepare_dataset.enough_space(190 * GB, 200 * GB)
    assert not prepare_dataset.enough_space(191 * GB, 200 * GB)
