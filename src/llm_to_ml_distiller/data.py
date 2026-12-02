"""Reading, cleaning, and sizing input data, plus pre-run cost estimates."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import Settings
from .llm import PRICES

MIN_ROWS = 400
MAX_LABELS = 200


@dataclass(frozen=True)
class Sizes:
    test: int
    val: int
    initial: int
    active: int

    def as_dict(self) -> dict:
        return asdict(self)


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file type {suffix!r}. Use .csv, .tsv, .jsonl, or .ndjson.")


def clean_frame(
    source: pd.DataFrame,
    text_column: str,
    gold_column: str | None,
    max_chars: int,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict]:
    columns = {text_column: "text"}
    if gold_column:
        columns[gold_column] = "gold"
    frame = source[list(columns)].rename(columns=columns)
    total = len(frame)
    frame = frame.dropna(subset=["text"])
    frame["text"] = frame["text"].astype(str).str.strip()
    frame = frame[frame["text"] != ""]
    empty = total - len(frame)
    too_long_mask = frame["text"].str.len() > max_chars
    too_long = int(too_long_mask.sum())
    frame = frame[~too_long_mask]
    before = len(frame)
    if drop_duplicates:
        frame = frame.drop_duplicates(subset=["text"])
    frame = frame.reset_index(drop=True)
    report = {
        "rows_read": total,
        "empty_removed": empty,
        "too_long_removed": too_long,
        "duplicates_removed": before - len(frame),
        "rows_used": len(frame),
    }
    return frame, report


def resolve_sizes(settings: Settings, rows: int) -> Sizes:
    """Scale splits to the dataset. Any size set explicitly in Settings wins."""
    if rows < MIN_ROWS and None in (settings.test_size, settings.val_size, settings.initial_labels):
        raise ValueError(f"Need at least {MIN_ROWS} unique rows; found {rows}.")
    sizes = Sizes(
        test=settings.test_size or min(400, max(100, int(rows * 0.20))),
        val=settings.val_size or min(300, max(75, int(rows * 0.15))),
        initial=settings.initial_labels or min(800, max(150, int(rows * 0.40))),
        active=settings.active_batch or min(300, max(50, int(rows * 0.10))),
    )
    required = sizes.test + sizes.val + sizes.initial
    if rows < required:
        raise ValueError(f"Need at least {required} unique rows; found {rows}.")
    return sizes


def estimate_cost(
    frame: pd.DataFrame, label_count: int, sizes: Sizes, settings: Settings
) -> dict:
    """Heuristic estimate, made before any API call. Actual spend depends on the model's output."""
    average_chars = float(frame["text"].str.len().mean())
    item_input = average_chars / 4 + 12
    spec_tokens = label_count * 45 + 200

    def label_usd(items: int) -> float:
        input_price, output_price, _, _ = PRICES[settings.effective_labeler_model]
        batches = math.ceil(items / settings.label_batch_size)
        input_tokens = batches * spec_tokens + items * item_input
        output_tokens = items * 30 + batches * 400
        return (input_tokens * input_price + output_tokens * output_price) / 1_000_000

    def agent_usd(rounds: int) -> float:
        input_price, output_price, _, _ = PRICES[settings.model]
        writing = (30 * item_input + label_count * 15) * input_price
        writing += (label_count * 60 + 1000) * output_price
        audit_items = min(settings.audit_limit, sizes.initial)
        audit = (spec_tokens + audit_items * (item_input + 8)) * input_price
        audit += (audit_items * 40 + 2000) * output_price
        training = (settings.trainer_max_turns * 3000) * input_price
        training += (settings.trainer_max_turns * 800) * output_price
        return (writing + rounds * (audit + training)) / 1_000_000

    first_round = sizes.test + sizes.val + sizes.initial
    all_rounds = min(len(frame), first_round + (settings.max_rounds - 1) * sizes.active)
    low = label_usd(first_round) + agent_usd(1)
    high = (label_usd(all_rounds) + agent_usd(settings.max_rounds)) * 1.3
    return {
        "rows": len(frame),
        "sizes": sizes.as_dict(),
        "items_to_label": {"first_round": first_round, "all_rounds": all_rounds},
        "estimated_usd": {"low": round(low, 2), "high": round(high, 2)},
        "max_usd": settings.max_usd,
        "may_hit_cap": high > settings.max_usd,
    }
