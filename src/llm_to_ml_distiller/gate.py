"""Promotion gate. Pure code on purpose: no agent can talk its way past these checks."""

from dataclasses import asdict, dataclass

from .config import Settings


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    observed: float
    required: float


def evaluate_gate(metrics: dict, settings: Settings) -> dict:
    checks = [
        Check(
            "covered_agreement_lower_bound",
            metrics["covered_agreement_lower_bound"] >= settings.min_agreement_lower_bound,
            metrics["covered_agreement_lower_bound"],
            settings.min_agreement_lower_bound,
        ),
        Check(
            "coverage",
            metrics["coverage"] >= settings.min_coverage,
            metrics["coverage"],
            settings.min_coverage,
        ),
        Check(
            "covered_examples",
            metrics["covered"] >= settings.min_covered_examples,
            metrics["covered"],
            settings.min_covered_examples,
        ),
    ]
    return {"passed": all(c.passed for c in checks), "checks": [asdict(c) for c in checks]}


def savings_estimate(coverage: float, llm_cost_per_item: float, pipeline_cost: float) -> dict:
    """Serving cost of the local model is treated as zero; Cloud Run compute is not included."""
    saved_per_item = coverage * llm_cost_per_item
    return {
        "llm_cost_per_item_usd": llm_cost_per_item,
        "saved_per_1m_requests_usd": saved_per_item * 1_000_000,
        "break_even_requests": round(pipeline_cost / saved_per_item) if saved_per_item else None,
    }
