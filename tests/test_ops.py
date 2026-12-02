import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from test_pipeline import TFIDF_PLANS, WORDS, make_frame, make_settings, start

from llm_to_ml_distiller import Classifier, cli, testing
from llm_to_ml_distiller.agents import LabelBatch
from llm_to_ml_distiller.api import create_app
from llm_to_ml_distiller.data import clean_frame
from llm_to_ml_distiller.drift import DriftMonitor, compare, make_baseline
from llm_to_ml_distiller.graph import build_graph, create_run, is_resumable, resume_run
from llm_to_ml_distiller.llm import BudgetExceeded
from llm_to_ml_distiller.registry import SIGNATURE_FILE
from llm_to_ml_distiller.review import build_review_sample, score_review


def sample(n: int, labels: int = 77, seed: int = 1, high: float = 1.0):
    generator = np.random.default_rng(seed)
    confidence = generator.beta(5, 2, n) * high
    predictions = np.asarray([f"label_{i}" for i in generator.integers(0, labels, n)], dtype=object)
    return confidence, predictions


def test_many_labels_and_small_samples_do_not_false_alarm():
    baseline = make_baseline(*sample(8000), 0.6)
    results = [compare(baseline, *sample(500, seed=s), 0.6)["status"] for s in range(2, 22)]
    assert "drift" not in results


def test_real_shifts_are_detected():
    baseline = make_baseline(*sample(8000), 0.6)
    lower = compare(baseline, *sample(1000, high=0.55), 0.6)
    assert lower["status"] == "drift" and "abstention rate increased" in lower["reasons"]
    narrow = compare(baseline, *sample(1000, labels=3), 0.6)
    assert narrow["status"] == "drift" and narrow["reasons"] == ["predicted label mix shifted"]


def test_too_little_traffic_and_missing_baseline_are_reported():
    baseline = make_baseline(*sample(8000), 0.6)
    assert compare(baseline, *sample(50), 0.6)["status"] == "insufficient_data"
    assert DriftMonitor(None, 0.6).report()["status"] == "unavailable"


def test_monitor_window_is_bounded():
    monitor = DriftMonitor(make_baseline(*sample(1000), 0.6), 0.6, window=300)
    for confidence, label in zip(*sample(1000), strict=True):
        monitor.observe(float(confidence), str(label))
    assert monitor.report()["samples"] == 300


def published(tmp_path):
    settings = make_settings(tmp_path)
    graph, config = start(settings, make_frame())
    graph.invoke(Command(resume={"approved": True, "reviewer": "t"}), config)
    return settings


def test_review_flow_measures_human_accuracy(tmp_path):
    settings = published(tmp_path)
    classifier = Classifier.load(settings.registry_dir)
    answered = ["case 1 b invoice refund charge payment"] * 3
    review = build_review_sample(classifier, [*answered, "zzz", "=SUM(A1)"], 10)
    assert set(review["stratum"]) == {"answered", "abstained"}
    assert "'=SUM(A1)" in review["text"].tolist()
    review.loc[review["stratum"] == "answered", "human_label"] = "billing"
    report = score_review(review)
    assert report["answered"]["accuracy"] == 1.0 and report["abstained"]["reviewed"] == 0
    with pytest.raises(ValueError):
        score_review(pd.DataFrame({"text": ["x"]}))


def test_published_model_has_baseline_and_api_reports_drift(tmp_path):
    settings = published(tmp_path)
    classifier = Classifier.load(settings.registry_dir)
    assert classifier.manifest["baseline"]["samples"] > 0
    with TestClient(create_app(settings)) as client:
        client.post("/v1/classify", json={"text": "case 1 b invoice refund charge payment"})
        assert client.get("/v1/drift").json()["status"] == "insufficient_data"
        exposed = client.get("/metrics").text
        assert "distiller_prediction_confidence_bucket" in exposed
        assert 'distiller_predicted_label_total{label="billing"} 1.0' in exposed


class Crashing(testing.OracleLLM):
    """Records spend, then dies hard partway through labeling."""

    calls = 0

    def structured(self, ledger, *, schema, **kwargs):
        if schema is LabelBatch:
            ledger.reserve(0.01)
            ledger.settle(0.01, 0.01)
            type(self).calls += 1
            if type(self).calls == 4:
                raise RuntimeError("process killed")
        return super().structured(ledger, schema=schema, **kwargs)


def test_hard_crash_resumes_and_keeps_its_spend(tmp_path):
    settings = make_settings(tmp_path, concurrency=1)
    frame = make_frame()
    gold = dict(zip(frame["text"], frame["category"], strict=True))
    run_id, run_dir = create_run(settings, frame, "text", "category")
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": run_id}}
    first = build_graph(Crashing(gold, noise=0, plans=TFIDF_PLANS), settings, saver)
    state = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "task": "t",
        "allowed_labels": sorted(WORDS),
        "dry_run": True,
    }
    with pytest.raises(RuntimeError):
        first.invoke(state, config)
    snapshot = first.get_state(config)
    assert snapshot.next == ("label",) and is_resumable(snapshot)
    assert len(json.loads((run_dir / "labels.json").read_text())) == 75

    second = build_graph(testing.OracleLLM(gold, noise=0, plans=TFIDF_PLANS), settings, saver)
    resume_run(second, config, snapshot)
    final = second.get_state(config).values
    assert final["status"] == "awaiting_approval"
    # A call already in flight when the crash happened is still billed and recorded.
    assert final["spent_usd"] == pytest.approx(Crashing.calls * 0.01)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(testing, "DEFAULT_PLANS", TFIDF_PLANS)
    values = {
        "RUNS_DIR": "runs",
        "REGISTRY_DIR": "models",
        "TEST_SIZE": "150",
        "VAL_SIZE": "150",
        "INITIAL_LABELS": "300",
        "ACTIVE_BATCH": "60",
        "MAX_ROUNDS": "2",
        "MIN_COVERED_EXAMPLES": "20",
    }
    for key, value in values.items():
        monkeypatch.setenv(f"DISTILLER_{key}", value)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    make_frame().to_csv(tmp_path / "data.csv", index=False)
    return tmp_path


def call(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["distiller", *argv])
    return cli.main()


CI_ARGS = ["ci", "--data", "data.csv", "--task", "route", "--gold-column", "category", "--dry-run"]


def test_ci_resume_finds_the_matching_run_only(workspace, monkeypatch, capsys):
    class Broke(testing.OracleLLM):
        def structured(self, *args, **kwargs):
            raise BudgetExceeded("out")

    real = cli.OracleLLM
    monkeypatch.setattr(cli, "OracleLLM", Broke)
    assert call(monkeypatch, *CI_ARGS) == 4
    monkeypatch.setattr(cli, "OracleLLM", real)
    capsys.readouterr()

    changed_task = [*CI_ARGS, "--resume"]
    changed_task[4] = "something else"
    assert call(monkeypatch, *changed_task) == 0
    assert "Resuming interrupted run" not in capsys.readouterr().out

    assert call(monkeypatch, *CI_ARGS, "--resume") == 0
    assert "Resuming interrupted run" in capsys.readouterr().out
    assert call(monkeypatch, *CI_ARGS, "--resume") == 0
    assert "Resuming interrupted run" not in capsys.readouterr().out


def test_drift_cli_flags_shifted_traffic(workspace, monkeypatch, capsys):
    assert call(monkeypatch, *CI_ARGS) == 0
    capsys.readouterr()
    pd.DataFrame({"text": [f"zzz unrelated topic {n}" for n in range(400)]}).to_csv(
        "traffic.csv", index=False
    )
    assert call(monkeypatch, "drift", "--data", "traffic.csv") == cli.EXIT_DRIFT
    assert json.loads(capsys.readouterr().out)["status"] == "drift"
    assert call(monkeypatch, "drift", "--data", "missing.csv") == 2


def test_verify_requires_signature_and_checks_the_model(workspace, monkeypatch, capsys):
    assert call(monkeypatch, *CI_ARGS) == 0
    verify = ["verify", "--repository", "acme/models", "--registry", "models"]
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    assert call(monkeypatch, *verify) == 2

    version = (workspace / "models" / "CURRENT").read_text()
    (workspace / "models" / version / SIGNATURE_FILE).write_text("{}")
    seen = {}

    def fake_run(command, check):
        seen["command"] = command
        return subprocess.CompletedProcess(command, seen.get("code", 0))

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert call(monkeypatch, *verify) == 0
    assert "acme/models" in seen["command"]
    seen["code"] = 1
    assert call(monkeypatch, *verify) == 1
    seen["code"] = 0
    with open(workspace / "models" / version / "model.skops", "ab") as model:
        model.write(b"x")
    assert call(monkeypatch, *verify) == 1


def test_drift_keeps_repeated_traffic_but_training_does_not():
    frame = pd.DataFrame({"text": ["same"] * 3})
    assert len(clean_frame(frame, "text", None, 100)[0]) == 1
    assert len(clean_frame(frame, "text", None, 100, drop_duplicates=False)[0]) == 3
