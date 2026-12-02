import json
import sys

import pytest
import yaml
from test_pipeline import TFIDF_PLANS, make_frame

from llm_to_ml_distiller import cli, entry, testing
from llm_to_ml_distiller.llm import BudgetExceeded
from llm_to_ml_distiller.report import render_report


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
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    make_frame().to_csv(tmp_path / "data.csv", index=False)
    return tmp_path


def run_ci(monkeypatch, *extra: str) -> int:
    argv = ["distiller", "ci", "--data", "data.csv", "--task", "route", "--report", "report.md"]
    monkeypatch.setattr(sys, "argv", argv + list(extra))
    return cli.main()


def outputs(workspace) -> dict:
    lines = (workspace / "output").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines)


def test_ci_publishes_with_pull_request_as_approver(workspace, monkeypatch):
    assert run_ci(monkeypatch, "--gold-column", "category", "--dry-run") == 0
    result = outputs(workspace)
    assert result["status"] == "published"
    manifest = json.loads((workspace / "models" / result["version"] / "manifest.json").read_text())
    assert manifest["approved_by"] == cli.PR_REVIEWER
    report = (workspace / "report.md").read_text()
    assert "Dry run" in report and "Merging this pull request" in report


def test_ci_gate_failure_has_its_own_exit_code_and_no_model(workspace, monkeypatch):
    monkeypatch.setenv("DISTILLER_MIN_COVERAGE", "1.01")
    assert run_ci(monkeypatch, "--gold-column", "category", "--dry-run") == 3
    assert outputs(workspace)["status"] == "gate_failed"
    assert not (workspace / "models" / "CURRENT").exists()


def test_run_exits_non_zero_when_the_gate_fails(workspace, monkeypatch):
    monkeypatch.setenv("DISTILLER_MIN_COVERAGE", "1.01")
    args = ["run", "--data", "data.csv", "--task", "route", "--gold-column", "category"]
    assert call(monkeypatch, *args, "--dry-run") == 3


def test_ci_reports_missing_column_without_a_traceback(workspace, monkeypatch):
    assert run_ci(monkeypatch, "--gold-column", "nope", "--dry-run") == 2
    assert outputs(workspace)["status"] == "invalid_input"
    assert "nope" in (workspace / "report.md").read_text()


def test_ci_reports_too_little_data(workspace, monkeypatch):
    monkeypatch.setenv("DISTILLER_INITIAL_LABELS", "99999")
    assert run_ci(monkeypatch, "--gold-column", "category", "--dry-run") == 2
    assert "unique rows" in (workspace / "report.md").read_text()


def call(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["distiller", *argv])
    return cli.main()


def test_developer_workflow_estimate_resume_decide_predict(workspace, monkeypatch, capsys):
    monkeypatch.setenv("DISTILLER_MIN_COVERED_EXAMPLES", "20")
    assert call(monkeypatch, "estimate", "--data", "data.csv", "--gold-column", "category") == 0
    assert json.loads(capsys.readouterr().out)["estimated_usd"]["high"] > 0

    class Broke(testing.OracleLLM):
        def structured(self, *args, **kwargs):
            raise BudgetExceeded("out")

    real = cli.OracleLLM
    monkeypatch.setattr(cli, "OracleLLM", Broke)
    arguments = ["--data", "data.csv", "--task", "route", "--gold-column", "category", "--dry-run"]
    assert call(monkeypatch, "run", *arguments) == 4
    assert "distiller resume" in capsys.readouterr().err
    run_id = next(path.name for path in (workspace / "runs").iterdir() if path.is_dir())

    monkeypatch.setattr(cli, "OracleLLM", real)
    assert call(monkeypatch, "resume", run_id) == 0
    assert '"status": "awaiting_approval"' in capsys.readouterr().out
    assert call(monkeypatch, "resume", run_id) == 1
    capsys.readouterr()
    assert call(monkeypatch, "decide", run_id, "approve", "--reviewer", "me") == 0
    assert '"status": "published"' in capsys.readouterr().out

    text = "case 1 b invoice refund charge payment"
    assert call(monkeypatch, "predict", text, "--registry", "models") == 0
    assert json.loads(capsys.readouterr().out)["label"] == "billing"


def test_init_writes_valid_workflow_and_will_not_overwrite(workspace, monkeypatch, capsys):
    arguments = ["init", "--data", "data.csv", "--task", 'route: "tickets"']
    assert call(monkeypatch, *arguments) == 0
    workflow = yaml.safe_load((workspace / ".github/workflows/distill.yml").read_text())
    inputs = workflow["jobs"]["distill"]["steps"][1]["with"]
    assert inputs["text-column"] == "text" and inputs["gold-column"] == "category"
    assert inputs["task"] == 'route: "tickets"'
    assert inputs["anthropic-api-key"] == "${{ secrets.ANTHROPIC_API_KEY }}"
    assert call(monkeypatch, *arguments) == 1


def test_entry_explains_missing_training_extras(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "llm_to_ml_distiller.cli", None)
    assert entry.main() == 2
    assert "[train]" in capsys.readouterr().err


def test_report_neutralizes_mentions_and_markup():
    report = render_report(
        {
            "status": "failed",
            "error": "hello @everyone `code`\n# heading",
        }
    )
    assert "@everyone" not in report and "`code`" not in report
