import json
import os

import anthropic
import httpx2
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from skops import io as skops_io
from test_pipeline import TFIDF_PLANS, WORDS, make_frame, make_settings, start

from llm_to_ml_distiller import Classifier
from llm_to_ml_distiller.agents import LabelBatch, LabeledItem, label_items
from llm_to_ml_distiller.api import create_app
from llm_to_ml_distiller.cli import guess_columns
from llm_to_ml_distiller.config import Settings
from llm_to_ml_distiller.data import clean_frame, estimate_cost, read_table, resolve_sizes
from llm_to_ml_distiller.graph import build_graph, create_run
from llm_to_ml_distiller.llm import BudgetExceeded, Ledger
from llm_to_ml_distiller.registry import UnsafeModelError, load_model_file
from llm_to_ml_distiller.testing import OracleLLM


class Exploit:
    def __reduce__(self):
        return (os.system, ("touch exploit_ran",))


REQUEST = httpx2.Request("POST", "http://test")
SPEC = {"labels": [{"name": "a", "definition": "", "boundary_notes": ""}], "rules": []}


def published(tmp_path) -> Settings:
    settings = make_settings(tmp_path)
    graph, config = start(settings, make_frame())
    graph.invoke(Command(resume={"approved": True, "reviewer": "t"}), config)
    return settings


def test_malicious_model_is_refused_without_running(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "evil.skops"
    skops_io.dump(Exploit(), path)
    with pytest.raises(UnsafeModelError):
        load_model_file(path)
    assert not (tmp_path / "exploit_ran").exists()


def test_classifier_library(tmp_path):
    settings = published(tmp_path)
    classifier = Classifier.load(settings.registry_dir)
    assert set(classifier.labels) == set(WORDS)
    sure = classifier.predict("case 1 b invoice refund charge payment")
    assert sure.answered and sure.label == "billing"
    unsure = classifier.predict("zzz")
    assert not unsure.answered and unsure.label is None
    assert classifier.predict_or("zzz", lambda _: "human") == ("human", "fallback")
    assert len(classifier.predict_batch(["a b", "c d"])) == 2
    assert classifier.predict_batch([]) == []
    with pytest.raises(ValueError):
        classifier.predict("   ")
    with pytest.raises(TypeError):
        classifier.predict_batch("not a list")


def test_missing_and_tampered_models_fail_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        Classifier.load(tmp_path / "nothing")
    settings = published(tmp_path)
    version = (settings.registry_dir / "CURRENT").read_text()
    with open(settings.registry_dir / version / "model.skops", "ab") as model:
        model.write(b"x")
    with pytest.raises(RuntimeError, match="Checksum"):
        Classifier.load(settings.registry_dir)


class Scripted:
    """Raises the queued errors in order, then labels everything as 'a'."""

    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def structured(self, ledger, *, user, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        ids = [int(part.split('"')[0]) for part in user.split('<item id="')[1:]]
        return LabelBatch(items=[LabeledItem(id=i, label="a", confidence="high") for i in ids])


def run_label(llm, tmp_path, count=4, **kwargs):
    settings = make_settings(tmp_path, concurrency=1)
    items = [(i, f"text {i}") for i in range(count)]
    return label_items(llm, Ledger(1.0), settings, SPEC, items, **kwargs)


def test_transient_failure_is_retried_and_results_stream_out(tmp_path):
    saved = {}
    llm = Scripted([anthropic.APIConnectionError(request=REQUEST)])
    labels, stats = run_label(llm, tmp_path, on_batch=saved.update)
    assert len(labels) == 4 and stats["missing"] == 0 and stats["failed_batches"] == 1
    assert saved == labels


def test_bad_key_stops_immediately(tmp_path):
    error = anthropic.AuthenticationError(
        "bad", response=httpx2.Response(401, request=REQUEST), body=None
    )
    llm = Scripted([error])
    with pytest.raises(anthropic.AuthenticationError):
        run_label(llm, tmp_path, count=200)
    assert llm.calls == 1


def test_resume_finishes_without_paying_twice(tmp_path):
    settings = make_settings(tmp_path, concurrency=1)
    frame = make_frame()
    gold = dict(zip(frame["text"], frame["category"], strict=True))

    class RunsOut(OracleLLM):
        calls = 0

        def structured(self, ledger, *, schema, **kwargs):
            if schema is LabelBatch:
                type(self).calls += 1
                if type(self).calls > 5:
                    raise BudgetExceeded("out")
            return super().structured(ledger, schema=schema, **kwargs)

    class Counting(OracleLLM):
        seen: list[int] = []

        def structured(self, ledger, *, schema, user, **kwargs):
            if schema is LabelBatch:
                type(self).seen += [int(p.split('"')[0]) for p in user.split('<item id="')[1:]]
            return super().structured(ledger, schema=schema, user=user, **kwargs)

    run_id, run_dir = create_run(settings, frame, "text", "category")
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": run_id}}
    first = build_graph(RunsOut(gold, noise=0, plans=TFIDF_PLANS), settings, saver)
    first.invoke(
        {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "task": "t",
            "allowed_labels": sorted(WORDS),
            "dry_run": True,
        },
        config,
    )
    stopped = first.get_state(config).values
    assert stopped["status"] == "budget_exhausted" and stopped["failed_node"] == "label"
    paid = {int(key) for key in json.loads((run_dir / "labels.json").read_text())}
    assert len(paid) == 125  # five completed batches were saved

    second = build_graph(Counting(gold, noise=0, plans=TFIDF_PLANS), settings, saver)
    second.invoke(
        Command(goto="label", update={"status": "running", "error": "", "failed_node": ""}), config
    )
    assert second.get_state(config).values["status"] == "awaiting_approval"
    assert not paid & set(Counting.seen)


def test_sizes_scale_and_explicit_values_win(tmp_path):
    settings = Settings(_env_file=None)
    small, large = resolve_sizes(settings, 500), resolve_sizes(settings, 50_000)
    assert small.test + small.val + small.initial <= 500
    assert (large.test, large.val, large.initial, large.active) == (400, 300, 800, 300)
    assert resolve_sizes(Settings(_env_file=None, test_size=222), 5000).test == 222
    with pytest.raises(ValueError, match="unique rows"):
        resolve_sizes(settings, 50)


def test_cleaning_reports_what_it_removed():
    frame = pd.DataFrame({"t": ["good", " good ", "", None, "x" * 50], "extra": list("abcde")})
    cleaned, report = clean_frame(frame, "t", None, max_chars=10)
    assert cleaned["text"].tolist() == ["good"]
    assert report == {
        "rows_read": 5,
        "empty_removed": 2,
        "too_long_removed": 1,
        "duplicates_removed": 1,
        "rows_used": 1,
    }


def test_read_table_formats(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"text": "hi"}\n{"text": "yo"}\n')
    assert len(read_table(tmp_path / "a.jsonl")) == 2
    (tmp_path / "a.tsv").write_text("text\tlabel\nhi\tx\n")
    assert list(read_table(tmp_path / "a.tsv").columns) == ["text", "label"]
    with pytest.raises(ValueError, match="Unsupported"):
        read_table(tmp_path / "a.xlsx")


def test_estimate_is_sane_and_cheaper_with_haiku():
    frame = pd.DataFrame({"text": [f"customer message number {i}" for i in range(5000)]})
    opus = Settings(_env_file=None)
    sizes = resolve_sizes(opus, len(frame))
    result = estimate_cost(frame, 20, sizes, opus)
    assert 0 < result["estimated_usd"]["low"] < result["estimated_usd"]["high"]
    haiku = Settings(_env_file=None, labeler_model="claude-haiku-5-5")
    assert estimate_cost(frame, 20, sizes, haiku)["estimated_usd"]["low"] < result[
        "estimated_usd"
    ]["low"]


def test_guess_columns():
    frame = pd.DataFrame(
        {"id": range(4), "body": ["a long message"] * 3 + ["another message"], "tag": list("xyxy")}
    )
    assert guess_columns(frame) == ("body", "tag")


def test_api_batch_metrics_and_request_id(tmp_path):
    settings = published(tmp_path)
    with TestClient(create_app(settings)) as client:
        assert client.get("/readyz").status_code == 200
        response = client.post(
            "/v1/classify/batch",
            json={"texts": ["case 1 b invoice refund charge payment", "zzz"]},
            headers={"x-request-id": "abc"},
        )
        assert response.headers["x-request-id"] == "abc"
        assert [item["source"] for item in response.json()["items"]] == ["model", "abstained"]
        too_many = client.post("/v1/classify/batch", json={"texts": ["a"] * 101})
        assert too_many.status_code == 413
        assert client.post("/v1/classify", json={"text": "   "}).status_code == 422
        exposed = client.get("/metrics").text
        assert 'distiller_classifications_total{source="model"} 1.0' in exposed


def test_api_auth_and_no_model(tmp_path):
    settings = published(tmp_path)
    secured = settings.model_copy(update={"require_api_key": True, "api_key": "secret"})
    with TestClient(create_app(secured)) as client:
        assert client.post("/v1/classify", json={"text": "hi"}).status_code == 401
        allowed = client.post("/v1/classify", json={"text": "hi"}, headers={"x-api-key": "secret"})
        assert allowed.status_code == 200
    with pytest.raises(RuntimeError):
        create_app(settings.model_copy(update={"escalate": True}))
    empty = make_settings(tmp_path / "other")
    with TestClient(create_app(empty)) as client:
        assert client.get("/readyz").status_code == 503
        assert client.post("/v1/classify", json={"text": "hi"}).status_code == 503
