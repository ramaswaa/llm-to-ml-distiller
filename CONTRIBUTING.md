# Contributing

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check src tests
.venv/bin/pytest -q --cov=llm_to_ml_distiller
```

Tests need no API key or network access. Dry runs replace Claude with dataset labels, so they check the workflow but say nothing about Claude's quality or cost.

## Changes that need extra care

- **The gate (`gate.py`):** do not loosen a default to make a run pass.
- **Test split:** nothing may read it except `final_gate`.
- **Model loading:** `ALLOWED_CUSTOM_TYPES` in `registry.py` is a security boundary. Keep it minimal.
- **Dependencies:** library ranges live in `pyproject.toml`. `constraints.txt` pins what the Action and container install.

## Releasing

1. Update `version` in `pyproject.toml`, `__version__`, and `CHANGELOG.md`.
2. Tag `vX.Y.Z` and push the tag. The release workflow publishes to PyPI.
3. Move the major tag (`v1`) to the release so `uses: ...@v1` picks it up.
