"""Label-free drift signals: compare live traffic with a baseline saved at training time."""

import threading
from collections import Counter, deque

import numpy as np

CONFIDENCE_BINS = 10
MIN_SAMPLES = 200
PSI_WATCH, PSI_DRIFT = 0.10, 0.25
ABSTENTION_WATCH, ABSTENTION_DRIFT = 0.075, 0.15  # absolute change in the abstention rate


def _bins(confidence: np.ndarray) -> list[int]:
    return np.histogram(confidence, bins=CONFIDENCE_BINS, range=(0.0, 1.0))[0].tolist()


def _abstention(confidence: np.ndarray, threshold: float | None) -> float:
    if threshold is None or len(confidence) == 0:
        return 1.0
    return float((confidence < threshold).mean())


def make_baseline(confidence: np.ndarray, predictions: np.ndarray, threshold: float | None) -> dict:
    counts = Counter(str(label) for label in predictions)
    return {
        "samples": len(confidence),
        "abstention_rate": _abstention(confidence, threshold),
        "confidence_bins": _bins(confidence),
        "label_counts": dict(sorted(counts.items())),
    }


def _adjusted_psi(expected: list[float], actual: list[float]) -> float:
    """PSI minus its expected value under sampling noise, which is large when bins are many."""
    categories = len(expected)
    n_expected, n_actual = sum(expected), sum(actual)
    # Add-one smoothing keeps empty categories from producing infinite terms.
    e = (np.asarray(expected, float) + 1) / (n_expected + categories)
    a = (np.asarray(actual, float) + 1) / (n_actual + categories)
    psi = float(((a - e) * np.log(a / e)).sum())
    noise = (categories - 1) * (1 / n_expected + 1 / n_actual)
    return max(0.0, psi - noise)


def compare(
    baseline: dict, confidence: np.ndarray, predictions: np.ndarray, threshold: float | None
) -> dict:
    samples = len(confidence)
    report = {"samples": samples, "baseline_samples": baseline["samples"]}
    if samples < MIN_SAMPLES:
        return {**report, "status": "insufficient_data", "reasons": [f"Need {MIN_SAMPLES} samples."]}
    rate = _abstention(confidence, threshold)
    change = rate - baseline["abstention_rate"]
    confidence_psi = _adjusted_psi(baseline["confidence_bins"], _bins(confidence))
    live = Counter(str(label) for label in predictions)
    labels = sorted(set(baseline["label_counts"]) | set(live))
    label_psi = _adjusted_psi(
        [baseline["label_counts"].get(label, 0) for label in labels],
        [live.get(label, 0) for label in labels],
    )
    signals = [
        ("abstention rate increased", change, ABSTENTION_WATCH, ABSTENTION_DRIFT),
        ("confidence distribution shifted", confidence_psi, PSI_WATCH, PSI_DRIFT),
        ("predicted label mix shifted", label_psi, PSI_WATCH, PSI_DRIFT),
    ]
    drifted = [name for name, value, _, limit in signals if value > limit]
    watching = [name for name, value, limit, _ in signals if value > limit]
    return {
        **report,
        "status": "drift" if drifted else "watch" if watching else "ok",
        "reasons": drifted or watching,
        "abstention_rate": rate,
        "baseline_abstention_rate": baseline["abstention_rate"],
        "abstention_change": change,
        "confidence_psi": confidence_psi,
        "label_psi": label_psi,
    }


class DriftMonitor:
    """Rolling window for one process. Aggregate the Prometheus series across replicas."""

    def __init__(self, baseline: dict | None, threshold: float | None, window: int = 5000):
        self.baseline = baseline
        self.threshold = threshold
        self._items: deque[tuple[float, str]] = deque(maxlen=window)
        self._lock = threading.Lock()

    def observe(self, confidence: float, label: str) -> None:
        with self._lock:
            self._items.append((confidence, label))

    def report(self) -> dict:
        if self.baseline is None:
            return {"status": "unavailable", "reasons": ["This model has no drift baseline."]}
        with self._lock:
            items = list(self._items)
        return compare(
            self.baseline,
            np.asarray([score for score, _ in items], float),
            np.asarray([label for _, label in items], dtype=object),
            self.threshold,
        )
