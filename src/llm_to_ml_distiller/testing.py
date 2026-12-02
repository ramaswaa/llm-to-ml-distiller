"""Offline stand-in for Claude. Dry runs measure the ML and workflow, never LLM quality."""

import html
import json
import random
import re
from collections.abc import Mapping

from .agents import AuditItem, AuditResult, LabelBatch, LabelDefinition, LabeledItem, LabelSpec
from .llm import ToolCall, ToolTurn

ITEM = re.compile(r'<item id="(\d+)"(?: current_label="[^"]*")?>(.*?)</item>', re.DOTALL)


DEFAULT_PLANS = [
    {"model_type": "logreg", "word_ngram_max": 2, "use_char_ngrams": True, "c": 30.0},
    {"model_type": "logreg", "word_ngram_max": 1, "use_char_ngrams": False, "c": 10.0,
     "use_embeddings": True},
    {"model_type": "logreg", "word_ngram_max": 1, "use_char_ngrams": False, "c": 30.0,
     "use_embeddings": True},
]


class OracleLLM:
    """Answers from gold labels with injected noise. Costs nothing and proves nothing about Claude."""

    def __init__(
        self,
        gold_by_text: Mapping[str, str],
        noise: float = 0.03,
        seed: int = 7,
        plans: list[dict] | None = None,
    ):
        self.plans = plans or DEFAULT_PLANS
        self.gold = dict(gold_by_text)
        self.labels = sorted(set(self.gold.values()))
        self.noise = noise
        self.seed = seed

    def _gold(self, text: str) -> str:
        return self.gold[html.unescape(text)]

    def structured(self, ledger, *, model, system, user, schema, effort, max_tokens):
        items = ITEM.findall(user)
        if schema is LabelSpec:
            return LabelSpec(
                labels=[LabelDefinition(name=x, definition=x, boundary_notes="") for x in self.labels],
                rules=["dry run"],
            )
        if schema is LabelBatch:
            results = []
            for item_id, text in items:
                generator = random.Random(f"{self.seed}:{item_id}")
                label = self._gold(text)
                if generator.random() < self.noise:
                    label = generator.choice(self.labels)
                results.append(LabeledItem(id=int(item_id), label=label, confidence="high"))
            return LabelBatch(items=results)
        if schema is AuditResult:
            return AuditResult(
                items=[
                    AuditItem(id=int(item_id), final_label=self._gold(text), reason="dry run")
                    for item_id, text in items
                ]
            )
        raise TypeError(f"Unsupported schema {schema}")

    def tool_turn(self, ledger, *, model, system, messages, tools, effort, max_tokens):
        plans = self.plans
        finished = [m for m in messages if m["role"] == "user" and isinstance(m["content"], list)]
        turn = len(finished)
        if turn < len(plans):
            return ToolTurn([], "tool_use", [ToolCall(f"call{turn}", "train_candidate", plans[turn])])
        scores = [json.loads(m["content"][0]["content"]) for m in finished]
        best = max(scores, key=lambda s: (s["coverage"], s["overall_agreement"]))
        return ToolTurn(
            [],
            "tool_use",
            [
                ToolCall(
                    "select",
                    "select_candidate",
                    {"candidate_id": best["candidate_id"], "rationale": "dry run: best coverage"},
                )
            ],
        )
