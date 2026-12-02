# Changelog

## Unreleased

First public version.

- Multi-agent distillation pipeline with statistical promotion gate and human approval.
- GitHub Action that opens a pull request with an evaluation report.
- Python library (`Classifier`), CLI, and serving API with Prometheus metrics.
- Safe model format (skops with an allowlist) in place of pickle.
- Resumable runs that never re-pay for saved labels.
- Automatic dataset sizing, CSV/TSV/JSONL input, and pre-run cost estimates.
- Crash-safe spend tracking, and automatic resume for interrupted Action runs.
- Label-free drift detection, with retraining through a pull request.
- Human review export and scoring to measure real accuracy.
- Optional keyless model signing with Sigstore.
- Load test script, and an ONNX thread limit for CPU-limited containers.
- `distiller run` and `distiller resume` now exit non-zero when a run fails, using the same codes as `distiller ci`.
- The confidence cutoff must now clear the gate's Wilson lower bound on validation, so test agreement stays above target as training data grows.
