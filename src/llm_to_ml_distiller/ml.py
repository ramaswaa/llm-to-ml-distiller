"""Deterministic ML: candidate models, confidence thresholds, and metrics. No LLM calls here."""

import math
import os
import threading
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from fastembed import TextEmbedding
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline

ModelType = Literal["logreg", "sgd_log", "complement_nb"]
MODEL_TYPES = ("logreg", "sgd_log", "complement_nb")
C_RANGE = (0.01, 1000.0)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

_encoder: TextEmbedding | None = None
_encoder_lock = threading.Lock()
_vectors: dict[str, np.ndarray] = {}
_cache_enabled = False


def enable_embedding_cache() -> None:
    """Training only: model search re-embeds one dataset, while serving must not grow memory."""
    global _cache_enabled
    _cache_enabled = True


def _get_encoder() -> TextEmbedding:
    global _encoder
    with _encoder_lock:
        if _encoder is None:
            # Without a limit ONNX starts a thread per host core, which throttles CPU-limited containers.
            threads = os.environ.get("DISTILLER_ONNX_THREADS")
            _encoder = TextEmbedding(EMBEDDING_MODEL, threads=int(threads) if threads else None)
        return _encoder


class EmbeddingFeatures(TransformerMixin, BaseEstimator):
    """Sentence embeddings as features. Pickles without the encoder, which loads on demand."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        texts = list(X)
        if not _cache_enabled:
            return np.vstack(list(_get_encoder().embed(texts)))
        missing = [text for text in dict.fromkeys(texts) if text not in _vectors]
        if missing:
            _vectors.update(zip(missing, _get_encoder().embed(missing)))
        return np.vstack([_vectors[text] for text in texts])


@dataclass(frozen=True)
class CandidateConfig:
    model_type: ModelType = "logreg"
    word_ngram_max: int = 2
    use_char_ngrams: bool = False
    c: float = 10.0
    use_embeddings: bool = False  # replaces TF-IDF features when true

    def validate(self) -> None:
        if self.model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}")
        if self.use_embeddings and self.model_type == "complement_nb":
            raise ValueError("complement_nb needs non-negative features; use logreg or sgd_log.")
        if self.word_ngram_max not in (1, 2, 3):
            raise ValueError("word_ngram_max must be 1, 2, or 3")
        if not C_RANGE[0] <= self.c <= C_RANGE[1]:
            raise ValueError(f"c must be within {C_RANGE}")

    def as_dict(self) -> dict:
        return asdict(self)


def build_pipeline(config: CandidateConfig, seed: int = 7) -> Pipeline:
    config.validate()
    features = [
        (
            "word",
            TfidfVectorizer(ngram_range=(1, config.word_ngram_max), sublinear_tf=True, min_df=1),
        )
    ]
    if config.use_char_ngrams:
        features.append(
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2
                ),
            )
        )
    if config.model_type == "logreg":
        classifier = LogisticRegression(C=config.c, max_iter=3000, random_state=seed)
    elif config.model_type == "sgd_log":
        classifier = SGDClassifier(
            loss="log_loss", alpha=1.0 / (config.c * 1000), max_iter=2000, random_state=seed
        )
    else:
        classifier = ComplementNB(alpha=1.0 / config.c)
    extractor = EmbeddingFeatures() if config.use_embeddings else FeatureUnion(features)
    return Pipeline([("features", extractor), ("clf", classifier)])


def predict_with_confidence(model: Pipeline, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    probabilities = model.predict_proba(texts)
    indexes = probabilities.argmax(axis=1)
    return model.classes_[indexes], probabilities[np.arange(len(texts)), indexes]


def pick_threshold(
    confidence: np.ndarray,
    correct: np.ndarray,
    target: float,
    min_covered: int,
    min_lower_bound: float = 0.0,
) -> float | None:
    """Return the lowest confidence cutoff whose covered precision still meets the target.

    The cutoff must also clear ``min_lower_bound`` on the Wilson 95% lower bound, the same
    statistic the gate applies to test. Choosing on the point estimate alone over a few hundred
    validation rows over-fits the cutoff, and test agreement then lands below the target.
    """
    order = np.argsort(-confidence, kind="stable")
    hits = np.cumsum(correct[order])
    counts = np.arange(1, len(order) + 1)
    precision = hits / counts
    lower = _wilson_lower_bounds(hits, counts)
    eligible = np.flatnonzero(
        (precision >= target) & (lower >= min_lower_bound) & (counts >= min_covered)
    )
    # A tied confidence must be all-in or all-out, or the threshold misstates coverage.
    sorted_confidence = confidence[order]
    for position in eligible[::-1]:
        is_last = position == len(order) - 1
        if is_last or sorted_confidence[position] > sorted_confidence[position + 1]:
            return float(sorted_confidence[position])
    return None


def wilson_lower_bound(hits: int, total: int, z: float = 1.96) -> float:
    if total == 0:
        return 0.0
    phat = hits / total
    denominator = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total)
    return (centre - margin) / denominator


def _wilson_lower_bounds(hits: np.ndarray, totals: np.ndarray, z: float = 1.96) -> np.ndarray:
    phat = hits / totals
    denominator = 1 + z * z / totals
    centre = phat + z * z / (2 * totals)
    margin = z * np.sqrt((phat * (1 - phat) + z * z / (4 * totals)) / totals)
    return (centre - margin) / denominator


def coverage_metrics(
    predictions: np.ndarray, confidence: np.ndarray, reference: np.ndarray, threshold: float | None
) -> dict:
    total = len(reference)
    overall_hits = int((predictions == reference).sum())
    if threshold is None:
        covered = np.zeros(total, dtype=bool)
    else:
        covered = confidence >= threshold
    covered_count = int(covered.sum())
    covered_hits = int((predictions[covered] == reference[covered]).sum())
    return {
        "total": total,
        "overall_agreement": overall_hits / total if total else 0.0,
        "covered": covered_count,
        "coverage": covered_count / total if total else 0.0,
        "covered_agreement": covered_hits / covered_count if covered_count else 0.0,
        "covered_agreement_lower_bound": wilson_lower_bound(covered_hits, covered_count),
    }


def per_class_metrics(
    predictions: np.ndarray, confidence: np.ndarray, reference: np.ndarray, threshold: float | None
) -> list[dict]:
    """Per-label quality, so a good average cannot hide a label the model handles badly."""
    covered = confidence >= threshold if threshold is not None else np.zeros(len(reference), bool)
    results = []
    for label in sorted(set(reference.tolist())):
        members = reference == label
        answered = members & covered
        count = int(answered.sum())
        results.append(
            {
                "label": str(label),
                "support": int(members.sum()),
                "covered": count,
                "covered_agreement": (
                    float((predictions[answered] == label).mean()) if count else None
                ),
            }
        )
    return results


def fit_and_score(
    config: CandidateConfig,
    train_texts: list[str],
    train_labels: list[str],
    val_texts: list[str],
    val_labels: list[str],
    target: float,
    min_covered: int,
    seed: int = 7,
    min_lower_bound: float = 0.0,
) -> tuple[Pipeline, float | None, dict]:
    """Fit on train and choose the threshold on validation. The test split is never touched."""
    model = build_pipeline(config, seed).fit(train_texts, train_labels)
    predictions, confidence = predict_with_confidence(model, val_texts)
    reference = np.asarray(val_labels)
    threshold = pick_threshold(
        confidence, predictions == reference, target, min_covered, min_lower_bound
    )
    return model, threshold, coverage_metrics(predictions, confidence, reference, threshold)
