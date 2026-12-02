"""The LangGraph workflow, with durable checkpoints and a human approval interrupt."""

import json
import os
import random
import shutil
import sqlite3
import time
import uuid
from pathlib import Path
from typing import TypedDict

import anthropic
import numpy as np
import pandas as pd
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import agents
from .config import Settings
from .data import clean_frame, resolve_sizes
from .drift import make_baseline
from .gate import evaluate_gate, savings_estimate
from .llm import LLM, BudgetExceeded, Ledger, LLMRefusal
from .ml import (
    coverage_metrics,
    enable_embedding_cache,
    per_class_metrics,
    predict_with_confidence,
)
from .registry import MODEL_FILE, load_model_file, publish, save_model_file

TERMINAL = {"budget_exhausted", "failed", "gate_failed", "rejected", "published"}
RESUMABLE = {"budget_exhausted", "failed"}


class State(TypedDict, total=False):
    run_id: str
    run_dir: str
    task: str
    allowed_labels: list[str]
    dry_run: bool
    round: int
    next_ids: list[int]
    spent_usd: float
    labeling_spend_usd: float
    labeled_count: int
    spec: dict
    candidate: dict
    val_gate: dict
    test_metrics: dict
    gold_metrics: dict
    gate: dict
    savings: dict
    status: str
    error: str
    approved_by: str
    version: str
    data_report: dict
    per_class: list[dict]
    failed_node: str
    baseline: dict


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value))
    os.replace(temporary, path)


class Store:
    """Files for one run. Bulk data stays here so checkpoints remain small."""

    def __init__(self, run_dir: str):
        self.root = Path(run_dir)
        frame = pd.read_csv(self.root / "dataset.csv")
        self.texts: list[str] = frame["text"].astype(str).tolist()
        self.gold: list[str] | None = (
            frame["gold"].astype(str).tolist() if "gold" in frame.columns else None
        )
        self.splits: dict[str, list[int]] = json.loads((self.root / "splits.json").read_text())
        self.sizes: dict[str, int] = json.loads((self.root / "sizes.json").read_text())

    def labels(self) -> dict[int, dict]:
        path = self.root / "labels.json"
        if not path.exists():
            return {}
        return {int(key): value for key, value in json.loads(path.read_text()).items()}

    def save_labels(self, labels: dict[int, dict]) -> None:
        _write_json(self.root / "labels.json", {str(key): value for key, value in labels.items()})

    def split_xy(self, split: str, labels: dict[int, dict]) -> tuple[list[int], list[str], list[str]]:
        ids = [i for i in self.splits[split] if i in labels]
        return ids, [self.texts[i] for i in ids], [labels[i]["label"] for i in ids]


def create_run(
    settings: Settings,
    source: pd.DataFrame,
    text_column: str,
    gold_column: str | None,
    run_id: str | None = None,
    fingerprint: str = "",
) -> tuple[str, Path]:
    frame, data_report = clean_frame(
        source, text_column, gold_column, settings.max_text_chars
    )
    sizes = resolve_sizes(settings, len(frame))
    run_id = run_id or uuid.uuid4().hex[:12]
    run_dir = settings.runs_dir / run_id
    run_dir.mkdir(parents=True)
    frame.to_csv(run_dir / "dataset.csv", index=False)
    order = list(range(len(frame)))
    random.Random(settings.seed).shuffle(order)
    val_end = sizes.test + sizes.val
    _write_json(
        run_dir / "splits.json",
        {"test": order[: sizes.test], "val": order[sizes.test : val_end], "pool": order[val_end:]},
    )
    _write_json(run_dir / "sizes.json", sizes.as_dict())
    _write_json(run_dir / "data_report.json", data_report)
    (run_dir / "fingerprint").write_text(fingerprint)
    return run_id, run_dir


def is_resumable(snapshot) -> bool:
    status = snapshot.values.get("status")
    # A hard crash leaves a pending node and no terminal status.
    return status in RESUMABLE or (status in (None, "running") and bool(snapshot.next))


def resume_run(graph, config: dict, snapshot) -> None:
    """Continue a run. Labels already saved are skipped, so they are never paid for twice."""
    if snapshot.values.get("status") in RESUMABLE:
        update = {"status": "running", "error": "", "failed_node": ""}
        graph.invoke(Command(goto=snapshot.values["failed_node"], update=update), config)
    else:
        graph.invoke(None, config)


def find_resumable_run(settings: Settings, graph, fingerprint: str) -> str | None:
    """Newest interrupted run started from exactly this data and configuration."""
    candidates = [path for path in settings.runs_dir.iterdir() if (path / "fingerprint").exists()]
    for path in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
        if (path / "fingerprint").read_text() != fingerprint:
            continue
        if is_resumable(graph.get_state({"configurable": {"thread_id": path.name}})):
            return path.name
    return None


def build_graph(llm: LLM | None, settings: Settings, checkpointer):
    enable_embedding_cache()

    def node(function):
        def wrapped(state: State) -> State:
            # Spend is recorded per call, so a crash cannot reset the budget.
            spend_file = Path(state["run_dir"]) / "spent.txt"
            recorded = float(spend_file.read_text()) if spend_file.exists() else 0.0

            def record_spend(amount: float) -> None:
                temporary = spend_file.with_suffix(".tmp")
                temporary.write_text(str(amount))
                os.replace(temporary, spend_file)

            ledger = Ledger(
                settings.max_usd, max(state.get("spent_usd", 0.0), recorded), record_spend
            )
            started = time.perf_counter()
            update: State = {}
            try:
                update = function(state, ledger, Store(state["run_dir"])) or {}
            except BudgetExceeded as error:
                update = {"status": "budget_exhausted", "error": str(error)}
            except LLMRefusal as error:
                update = {"status": "failed", "error": f"Model refused: {error}"}
            except anthropic.AuthenticationError:
                update = {"status": "failed", "error": "Claude rejected the API key."}
            except (anthropic.APIError, ValueError) as error:
                update = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
            if update.get("status") in RESUMABLE:
                update["failed_node"] = function.__name__
            update["spent_usd"] = ledger.spent
            with open(Path(state["run_dir"]) / "events.jsonl", "a") as events:
                event = {
                    "node": function.__name__,
                    "ms": round((time.perf_counter() - started) * 1000),
                    "spent_usd": round(ledger.spent, 6),
                    "status": update.get("status"),
                }
                events.write(json.dumps(event) + "\n")
            return update

        # Not functools.wraps: LangGraph reads the wrapped signature and would inject its
        # own value for a parameter named "store".
        wrapped.__name__ = function.__name__
        return wrapped

    @node
    def write_spec(state, ledger, store):
        samples = random.Random(settings.seed).sample(store.splits["pool"], 30)
        spec = agents.write_spec(
            llm, ledger, settings, state["task"], state["allowed_labels"],
            [store.texts[i] for i in samples],
        )
        return {"spec": spec, "round": 0, "status": "running"}

    @node
    def label(state, ledger, store):
        if state["round"] == 0:
            pool = store.splits["pool"]
            wanted = store.splits["test"] + store.splits["val"] + pool[: store.sizes["initial"]]
        else:
            wanted = state["next_ids"]
        labels = store.labels()
        items = [(i, store.texts[i]) for i in wanted if i not in labels]
        before = ledger.spent

        def persist(batch: dict[int, dict]) -> None:
            # Saved per batch so an outage or crash never loses labels already paid for.
            labels.update(batch)
            store.save_labels(labels)

        _, stats = agents.label_items(
            llm, ledger, settings, state["spec"], items, on_batch=persist
        )
        update = {
            "labeling_spend_usd": state.get("labeling_spend_usd", 0.0) + ledger.spent - before,
            "labeled_count": len(labels),
        }
        if stats["budget_exhausted"]:
            return {**update, "status": "budget_exhausted", "error": "Budget ran out while labeling."}
        if items and stats["missing"] / len(items) > settings.max_failed_ratio:
            message = f"Could not label {stats['missing']} of {len(items)} items."
            return {**update, "status": "failed", "error": message}
        return update

    @node
    def audit(state, ledger, store):
        # Train labels only. Letting a model influence val/test labels would inflate agreement.
        labels = store.labels()
        ids, texts, values = store.split_xy("pool", labels)
        fresh = [n for n, i in enumerate(ids) if not labels[i].get("audited")]
        suspects = set(
            agents.find_suspects(
                ids, texts, values, [labels[i]["confidence"] for i in ids],
                settings.audit_limit, settings.seed,
            )
        ) & {ids[n] for n in fresh}
        items = [(i, store.texts[i], labels[i]["label"]) for i in sorted(suspects)]
        decisions = agents.audit_labels(llm, ledger, settings, state["spec"], items)
        for item_id in suspects:
            labels[item_id]["audited"] = True
        for item_id, final_label in decisions.items():
            labels[item_id]["label"] = final_label
        store.save_labels(labels)

    @node
    def train(state, ledger, store):
        labels = store.labels()
        _, train_x, train_y = store.split_xy("pool", labels)
        _, val_x, val_y = store.split_xy("val", labels)
        if not train_x or not val_x:
            return {"status": "failed", "error": "Labeling produced no usable train or val data."}
        result = agents.train_agent(llm, ledger, settings, (train_x, train_y), (val_x, val_y))
        save_model_file(result.pop("model"), store.root / MODEL_FILE)
        return {"candidate": result, "val_gate": evaluate_gate(result["metrics"], settings)}

    @node
    def select_more(state, ledger, store):
        labels = store.labels()
        unlabeled = [i for i in store.splits["pool"] if i not in labels]
        if not unlabeled:
            return {"round": settings.max_rounds, "next_ids": []}
        model = load_model_file(store.root / MODEL_FILE)
        _, confidence = predict_with_confidence(model, [store.texts[i] for i in unlabeled])
        least_sure = [unlabeled[n] for n in np.argsort(confidence, kind="stable")]
        active = store.sizes["active"]
        uncertain_count = int(active * 0.7)
        chosen = least_sure[:uncertain_count]
        remainder = least_sure[uncertain_count:]
        generator = random.Random(settings.seed + state["round"])
        generator.shuffle(remainder)
        chosen += remainder[: active - uncertain_count]
        return {"round": state["round"] + 1, "next_ids": chosen}

    @node
    def final_gate(state, ledger, store):
        # The only place the test split is scored, and it runs once per pipeline.
        labels = store.labels()
        ids, texts, reference = store.split_xy("test", labels)
        model = load_model_file(store.root / MODEL_FILE)
        predictions, confidence = predict_with_confidence(model, texts)
        threshold = state["candidate"]["threshold"]
        metrics = coverage_metrics(predictions, confidence, np.asarray(reference), threshold)
        gate = evaluate_gate(metrics, settings)
        by_class = per_class_metrics(predictions, confidence, np.asarray(reference), threshold)
        labeled = state.get("labeled_count", 0)
        per_item = state.get("labeling_spend_usd", 0.0) / labeled if labeled else 0.0
        update = {
            "test_metrics": metrics,
            "per_class": by_class,
            "gate": gate,
            "savings": savings_estimate(metrics["coverage"], per_item, ledger.spent),
            "status": "awaiting_approval" if gate["passed"] else "gate_failed",
        }
        if gate["passed"]:
            # Rows the model did not train on, since training rows would look too confident.
            trained = set(store.split_xy("pool", labels)[0])
            rows = [store.texts[i] for i in range(len(store.texts)) if i not in trained]
            row_labels, row_confidence = predict_with_confidence(model, rows)
            update["baseline"] = make_baseline(row_confidence, row_labels, threshold)
        if store.gold is not None:
            gold = np.asarray([store.gold[i] for i in ids])
            covered = (
                confidence >= threshold if threshold is not None else np.zeros(len(ids), bool)
            )
            update["gold_metrics"] = {
                "llm_accuracy": float((np.asarray(reference) == gold).mean()),
                "model_overall_accuracy": float((predictions == gold).mean()),
                "model_covered_accuracy": (
                    float((predictions[covered] == gold[covered]).mean()) if covered.any() else 0.0
                ),
            }
        return update

    def human_approval(state: State) -> State:
        decision = interrupt(
            {
                "run_id": state["run_id"],
                "test_metrics": state["test_metrics"],
                "gate": state["gate"],
                "savings": state["savings"],
            }
        )
        if not decision.get("approved"):
            return {"status": "rejected", "approved_by": decision.get("reviewer", "")}
        return {"status": "approved", "approved_by": decision.get("reviewer", "")}

    @node
    def publish_model(state, ledger, store):
        version = publish(state, store.root, settings)
        return {"status": "published", "version": version}

    def go(next_node):
        def route(state: State) -> str:
            return END if state.get("status") in TERMINAL else next_node

        return route

    def after_train(state: State) -> str:
        if state.get("status") in TERMINAL:
            return END
        if state["val_gate"]["passed"] or state["round"] + 1 >= settings.max_rounds:
            return "final_gate"
        return "select_more"

    builder = StateGraph(State)
    builder.add_node("write_spec", write_spec)
    builder.add_node("label", label)
    builder.add_node("audit", audit)
    builder.add_node("train", train)
    builder.add_node("select_more", select_more)
    builder.add_node("final_gate", final_gate)
    builder.add_node("human_approval", human_approval)
    builder.add_node("publish_model", publish_model)
    builder.add_edge(START, "write_spec")
    builder.add_conditional_edges("write_spec", go("label"))
    builder.add_conditional_edges("label", go("audit"))
    builder.add_conditional_edges("audit", go("train"))
    builder.add_conditional_edges("train", after_train)
    builder.add_conditional_edges("select_more", go("label"))
    builder.add_conditional_edges("final_gate", go("human_approval"))
    builder.add_conditional_edges("human_approval", go("publish_model"))
    builder.add_edge("publish_model", END)
    return builder.compile(checkpointer=checkpointer)


def open_checkpointer(settings: Settings) -> SqliteSaver:
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(settings.runs_dir / "checkpoints.sqlite", check_same_thread=False)
    return SqliteSaver(connection)


def remove_run(run_dir: Path) -> None:
    shutil.rmtree(run_dir, ignore_errors=True)
