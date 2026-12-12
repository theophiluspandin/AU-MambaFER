# Contributing

1. `pip install -e ".[dev]"` and `pre-commit install`.
2. Keep machine paths out of the code: use `aumambafer.utils.paths` or `scripts/env.sh`
   (`tests/test_no_hardcoded_paths.py` enforces this).
3. Before a pull request: `ruff check .`, `black --check aumambafer tests tools scripts/reproduce.py`,
   `pytest -m "not gpu and not slow"`.
4. Any change to a reported number goes through `results/paper_tables.yaml` and
   `python scripts/reproduce.py`; label the protocol (A, B, or C).
5. Never commit datasets, face images, checkpoints, or credentials. Files above 5 MB belong
   in a release asset or on the Hugging Face Hub.
