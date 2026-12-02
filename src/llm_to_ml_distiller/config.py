"""Runtime settings. Every value can be overridden with a DISTILLER_* environment variable."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DISTILLER_", env_file=".env", extra="ignore")

    # Models. One default for every agent; override per agent to trade quality for cost.
    model: str = "claude-opus-5-5"
    labeler_model: str | None = None

    # Hard spending cap for one pipeline run, in USD.
    max_usd: float = 5.0

    # Data splits, in number of examples. Unset values scale with the dataset.
    test_size: int | None = None
    val_size: int | None = None
    initial_labels: int | None = None
    active_batch: int | None = None
    max_rounds: int = 3
    label_batch_size: int = 25
    concurrency: int = 4
    max_failed_ratio: float = 0.2  # stop if more than this share of items cannot be labeled
    audit_limit: int = 100
    trainer_max_turns: int = 8
    seed: int = 7

    # Promotion gate.
    target_agreement: float = 0.95  # precision target used to pick the confidence threshold
    min_agreement_lower_bound: float = 0.90  # Wilson 95% lower bound on held-out test
    min_coverage: float = 0.25  # share of traffic the model must handle alone
    min_covered_examples: int = 30  # refuse to trust a gate measured on too few examples

    # Paths.
    runs_dir: Path = Path("runs")
    registry_dir: Path = Path("registry")

    # Serving. LLM escalation is off unless explicitly enabled.
    escalate: bool = False
    require_api_key: bool = False
    api_key: str | None = None
    serve_max_usd: float = 1.0
    max_text_chars: int = 2000
    max_batch_size: int = 100

    @property
    def effective_labeler_model(self) -> str:
        return self.labeler_model or self.model
