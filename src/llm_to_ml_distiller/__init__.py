"""Distill an LLM classifier into a cheap local model."""

from .classifier import Classifier, Prediction

__all__ = ["Classifier", "Prediction", "__version__"]
__version__ = "0.1.0"
