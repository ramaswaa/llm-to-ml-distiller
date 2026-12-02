"""Claude client with a hard, reservation-based spending cap."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import anthropic
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# USD per million tokens: input, output, cache write (5 minute), cache read.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20),
    "claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}
# Claude Haiku 5.5 has no server-side refusal fallback.
SERVER_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class BudgetExceeded(Exception):
    pass


class LLMRefusal(Exception):
    pass


class Ledger:
    """Tracks spend. A call must reserve its worst-case cost first, so threads cannot overshoot."""

    def __init__(
        self, cap_usd: float, spent_usd: float = 0.0, on_change: Callable[[float], None] | None = None
    ):
        self.cap = cap_usd
        self._spent = spent_usd
        self._reserved = 0.0
        self._lock = threading.Lock()
        self._on_change = on_change

    @property
    def spent(self) -> float:
        with self._lock:
            return self._spent

    def reserve(self, amount: float) -> None:
        with self._lock:
            if self._spent + self._reserved + amount > self.cap:
                raise BudgetExceeded(
                    f"Spent ${self._spent:.4f}, reserved ${self._reserved:.4f}; "
                    f"another ${amount:.4f} would exceed the ${self.cap:.2f} cap."
                )
            self._reserved += amount

    def settle(self, reserved: float, actual: float) -> None:
        with self._lock:
            self._reserved -= reserved
            self._spent += actual
            if self._on_change:
                self._on_change(self._spent)


def _price(model: str) -> tuple[float, float, float, float]:
    if model not in PRICES:
        raise ValueError(f"No price configured for model {model!r}; add it to PRICES.")
    return PRICES[model]


def worst_case_cost(model: str, input_chars: int, max_tokens: int) -> float:
    input_price, output_price, write_price, _ = _price(model)
    # Two characters per token overestimates input for ordinary text.
    input_tokens = input_chars / 2
    return (input_tokens * max(input_price, write_price) + max_tokens * output_price) / 1_000_000


def usage_cost(model: str, usage: Any) -> float:
    input_price, output_price, write_price, read_price = _price(model)
    return (
        usage.input_tokens * input_price
        + usage.output_tokens * output_price
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0) * write_price
        + (getattr(usage, "cache_read_input_tokens", 0) or 0) * read_price
    ) / 1_000_000


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class ToolTurn:
    content: Any  # passed back unchanged so thinking blocks stay valid
    stop_reason: str
    calls: list[ToolCall]


class LLM(Protocol):
    def structured(
        self,
        ledger: Ledger,
        *,
        model: str,
        system: str,
        user: str,
        schema: type[T],
        effort: str,
        max_tokens: int,
    ) -> T: ...

    def tool_turn(
        self,
        ledger: Ledger,
        *,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict],
        effort: str,
        max_tokens: int,
    ) -> ToolTurn: ...


def _fallback_args(model: str) -> dict:
    if model in SERVER_FALLBACK_MODELS:
        return {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    return {"betas": []}


def _check_refusal(response: Any) -> None:
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        raise LLMRefusal(f"category={getattr(details, 'category', None)}")


def _cost_of(requested_model: str, response: Any) -> float:
    # A fallback can serve the request from another model. Bill known models at their own rate.
    served = response.model if response.model in PRICES else requested_model
    return usage_cost(served, response.usage)


class ClaudeLLM:
    def __init__(self, client: anthropic.Anthropic | None = None):
        self.client = client or anthropic.Anthropic(max_retries=4, timeout=180.0)

    def structured(self, ledger, *, model, system, user, schema, effort, max_tokens):
        reservation = worst_case_cost(model, len(system) + len(user), max_tokens)
        ledger.reserve(reservation)
        actual = 0.0
        try:
            response = self.client.beta.messages.parse(
                model=model,
                max_tokens=max_tokens,
                system=[
                    {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
                ],
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": effort},
                **_fallback_args(model),
            )
            actual = _cost_of(model, response)
            _check_refusal(response)
            if response.parsed_output is None:
                raise ValueError(f"No parsed output (stop_reason={response.stop_reason}).")
            return response.parsed_output
        finally:
            ledger.settle(reservation, actual)

    def tool_turn(self, ledger, *, model, system, messages, tools, effort, max_tokens):
        reservation = worst_case_cost(model, len(system) + len(repr(messages)), max_tokens)
        ledger.reserve(reservation)
        actual = 0.0
        try:
            response = self.client.beta.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=[
                    {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
                ],
                messages=messages,
                tools=tools,
                tool_choice={"type": "auto"},
                output_config={"effort": effort},
                **_fallback_args(model),
            )
            actual = _cost_of(model, response)
            _check_refusal(response)
            calls = [
                ToolCall(block.id, block.name, block.input)
                for block in response.content
                if block.type == "tool_use"
            ]
            return ToolTurn(response.content, response.stop_reason, calls)
        finally:
            ledger.settle(reservation, actual)
