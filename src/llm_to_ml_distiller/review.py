"""Human review of sampled traffic, to measure real accuracy instead of agreement with the LLM."""

import pandas as pd

from .classifier import Classifier
from .ml import wilson_lower_bound

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_cell(text: str) -> str:
    # Reviewers open this in spreadsheets, and customer text must not run as a formula.
    return f"'{text}" if text.startswith(_FORMULA_PREFIXES) else text


def build_review_sample(
    classifier: Classifier, texts: list[str], per_stratum: int, seed: int = 7
) -> pd.DataFrame:
    """Sample answered and abstained traffic separately, so each gets a usable estimate."""
    predictions = classifier.predict_batch(texts)
    frame = pd.DataFrame(
        {
            "text": [_safe_cell(text) for text in texts],
            "model_label": [p.label or "" for p in predictions],
            "suggested_label": [p.suggested_label for p in predictions],
            "confidence": [round(p.confidence, 4) for p in predictions],
            "stratum": ["answered" if p.answered else "abstained" for p in predictions],
        }
    )
    sampled = [
        group.sample(n=min(per_stratum, len(group)), random_state=seed)
        for _, group in frame.groupby("stratum")
    ]
    result = pd.concat(sampled).sample(frac=1, random_state=seed).reset_index(drop=True)
    result["human_label"] = ""
    return result


def score_review(frame: pd.DataFrame) -> dict:
    required = {"stratum", "suggested_label", "human_label"}
    if not required <= set(frame.columns):
        raise ValueError(f"Review file must contain columns {sorted(required)}.")
    reviewed = frame[frame["human_label"].fillna("").astype(str).str.strip() != ""]
    report = {"reviewed": len(reviewed), "total": len(frame)}
    for stratum in ("answered", "abstained"):
        group = reviewed[reviewed["stratum"] == stratum]
        hits = int(
            (group["suggested_label"].astype(str) == group["human_label"].astype(str).str.strip()).sum()
        )
        report[stratum] = {
            "reviewed": len(group),
            "accuracy": hits / len(group) if len(group) else None,
            "accuracy_lower_bound": wilson_lower_bound(hits, len(group)),
        }
    return report
