"""Use a promoted model directly in your application."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .drift import DriftMonitor
from .ml import predict_with_confidence
from .registry import load_version, resolve_version_dir


@dataclass(frozen=True)
class Prediction:
    label: str | None  # None means the model is not confident enough to answer
    suggested_label: str
    confidence: float

    @property
    def answered(self) -> bool:
        return self.label is not None


class Classifier:
    def __init__(self, model, manifest: dict):
        self.model = model
        self.manifest = manifest

    @classmethod
    def load(cls, path: str | Path = "distiller-models") -> "Classifier":
        """Load from a registry directory (uses CURRENT) or a single version directory."""
        loaded = cls.try_load(path)
        if loaded is None:
            raise FileNotFoundError(f"No promoted model found at {path}.")
        return loaded

    @classmethod
    def try_load(cls, path: str | Path) -> "Classifier | None":
        target = resolve_version_dir(Path(path))
        return None if target is None else cls(*load_version(target))

    @property
    def version(self) -> str:
        return self.manifest["version"]

    @property
    def labels(self) -> list[str]:
        return [str(label) for label in self.model.classes_]

    @property
    def threshold(self) -> float | None:
        return self.manifest["threshold"]

    @property
    def metrics(self) -> dict:
        return self.manifest["test"]

    def predict_batch(self, texts: Sequence[str]) -> list[Prediction]:
        if isinstance(texts, str):
            raise TypeError("predict_batch expects a sequence of strings; use predict for one.")
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Every input must be a non-empty string.")
        if not texts:
            return []
        labels, scores = predict_with_confidence(self.model, list(texts))
        threshold = self.threshold
        return [
            Prediction(
                label=str(label) if threshold is not None and score >= threshold else None,
                suggested_label=str(label),
                confidence=float(score),
            )
            for label, score in zip(labels, scores, strict=True)
        ]

    def drift_monitor(self, window: int = 5000) -> DriftMonitor:
        """A rolling monitor: call observe() per prediction and report() when needed."""
        return DriftMonitor(self.manifest.get("baseline"), self.threshold, window)

    def drift_report(self, texts: Sequence[str]) -> dict:
        """Compare a sample of recent traffic with the baseline. Needs no labels or LLM calls."""
        monitor = self.drift_monitor(window=max(len(texts), 1))
        for prediction in self.predict_batch(texts):
            monitor.observe(prediction.confidence, prediction.suggested_label)
        return monitor.report()

    def predict(self, text: str) -> Prediction:
        return self.predict_batch([text])[0]

    def predict_or(self, text: str, fallback: Callable[[str], str]) -> tuple[str, str]:
        """Return (label, source): the local model if confident, otherwise your fallback."""
        prediction = self.predict(text)
        if prediction.label is not None:
            return prediction.label, "model"
        return fallback(text), "fallback"
