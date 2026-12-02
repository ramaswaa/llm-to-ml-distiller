"""Command line for running, resuming, estimating, and using the Distiller."""

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langgraph.types import Command

from .classifier import Classifier
from .config import Settings
from .data import MAX_LABELS, clean_frame, estimate_cost, read_table, resolve_sizes
from .graph import (
    RESUMABLE,
    Store,
    build_graph,
    create_run,
    find_resumable_run,
    is_resumable,
    open_checkpointer,
    resume_run,
)
from .llm import ClaudeLLM
from .registry import SIGNATURE_FILE, load_version, resolve_version_dir
from .report import render_report
from .review import build_review_sample, score_review
from .testing import OracleLLM

PR_REVIEWER = "pending: pull request merge"
CI_EXIT_CODES = {"published": 0, "failed": 1, "gate_failed": 3, "budget_exhausted": 4}
EXIT_DRIFT = 5
# Replaced with the real repository when the first version is released.
ACTION_REF = "ramaswaa/llm-to-ml-distiller@v1"

WORKFLOW = """\
name: distill
on:
  workflow_dispatch:

permissions:
  contents: write
  pull-requests: write
  id-token: write  # signs the model with this workflow's identity

jobs:
  distill:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: {action_ref}
        with:
          anthropic-api-key: ${{{{ secrets.ANTHROPIC_API_KEY }}}}
          data: {data}
          text-column: {text_column}
          {taxonomy}
          task: {task}
          max-usd: "5"
          sign-model: "true"
"""


class UsageError(Exception):
    pass


def _exit_code(values: dict) -> int:
    """Non-zero when a run ended in failure, so scripts calling run/resume can tell."""
    return CI_EXIT_CODES.get(values.get("status"), 0)


def _summary(values: dict) -> str:
    keys = [
        "run_id", "status", "error", "round", "spent_usd", "labeled_count", "data_report",
        "test_metrics", "gold_metrics", "gate", "savings", "version", "approved_by",
    ]
    report = {key: values[key] for key in keys if key in values}
    if "candidate" in values:
        report["selected"] = {
            "config": values["candidate"]["config"],
            "threshold": values["candidate"]["threshold"],
            "rationale": values["candidate"]["rationale"],
            "validation": values["candidate"]["metrics"],
            "trials": len(values["candidate"]["trials"]),
        }
    return json.dumps(report, indent=2)


def _read_input(args) -> tuple[pd.DataFrame, list[str]]:
    try:
        frame = read_table(args.data)
    except (OSError, ValueError) as error:
        raise UsageError(f"Could not read {args.data}: {error}") from error
    for column in filter(None, [args.text_column, args.gold_column]):
        if column not in frame.columns:
            raise UsageError(f"Column {column!r} not found. Columns: {list(frame.columns)}")
    if args.labels:
        allowed = sorted({x.strip() for x in args.labels.split(",") if x.strip()})
    elif args.gold_column:
        allowed = sorted(frame[args.gold_column].dropna().astype(str).unique())
    else:
        raise UsageError("Provide --labels or --gold-column so the taxonomy is known.")
    if not 2 <= len(allowed) <= MAX_LABELS:
        raise UsageError(f"Need between 2 and {MAX_LABELS} labels; found {len(allowed)}.")
    return frame, allowed


def _start(args, settings: Settings):
    """Validate the input, then run the pipeline up to approval or a terminal state."""
    frame, allowed = _read_input(args)
    inputs = json.dumps([args.task, args.text_column, args.gold_column, allowed])
    fingerprint = hashlib.sha256(Path(args.data).read_bytes() + inputs.encode()).hexdigest()
    if args.dry_run:
        if not args.gold_column:
            raise UsageError("--dry-run needs --gold-column.")
        texts = frame[args.text_column].astype(str).str.strip()
        llm = OracleLLM(dict(zip(texts, frame[args.gold_column].astype(str), strict=True)))
        print("DRY RUN: gold labels stand in for Claude. Results say nothing about Claude.")
    else:
        llm = ClaudeLLM()
    graph = build_graph(llm, settings, open_checkpointer(settings))
    previous = find_resumable_run(settings, graph, fingerprint) if args.resume else None
    if previous:
        print(f"Resuming interrupted run {previous}.")
        config = {"configurable": {"thread_id": previous}}
        resume_run(graph, config, graph.get_state(config))
        return graph, config
    try:
        run_id, run_dir = create_run(
            settings, frame, args.text_column, args.gold_column, fingerprint=fingerprint
        )
    except ValueError as error:
        raise UsageError(str(error)) from error
    config = {"configurable": {"thread_id": run_id}}
    graph.invoke(
        {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "task": args.task,
            "allowed_labels": allowed,
            "dry_run": args.dry_run,
            "data_report": json.loads((run_dir / "data_report.json").read_text()),
        },
        config,
    )
    return graph, config


def cmd_run(args, settings: Settings) -> int:
    try:
        graph, config = _start(args, settings)
    except UsageError as error:
        print(str(error), file=sys.stderr)
        return 2
    values = graph.get_state(config).values
    print(_summary(values))
    if values.get("status") in RESUMABLE:
        print(f"Saved progress. Continue with: distiller resume {values['run_id']}", file=sys.stderr)
    return _exit_code(values)


def _finish_ci(values: dict, report_path: str | None, code: int) -> int:
    if report_path:
        Path(report_path).write_text(render_report(values))
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a") as output:
            output.write(f"status={values.get('status', 'failed')}\n")
            output.write(f"version={values.get('version', '')}\n")
    print(_summary(values))
    return code


def cmd_ci(args, settings: Settings) -> int:
    """Non-interactive run for CI: the pull request review replaces the approval prompt."""
    try:
        graph, config = _start(args, settings)
    except UsageError as error:
        return _finish_ci({"status": "invalid_input", "error": str(error)}, args.report, 2)
    values = graph.get_state(config).values
    if values.get("status") == "awaiting_approval":
        graph.invoke(Command(resume={"approved": True, "reviewer": PR_REVIEWER}), config)
        values = graph.get_state(config).values
    return _finish_ci(values, args.report, CI_EXIT_CODES.get(values.get("status"), 1))


def cmd_estimate(args, settings: Settings) -> int:
    try:
        frame, allowed = _read_input(args)
        cleaned, report = clean_frame(
            frame, args.text_column, args.gold_column, settings.max_text_chars
        )
        sizes = resolve_sizes(settings, len(cleaned))
    except (UsageError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    estimate = estimate_cost(cleaned, len(allowed), sizes, settings)
    print(json.dumps({**estimate, "labels": len(allowed), "data_report": report}, indent=2))
    return 0


def cmd_status(args, settings: Settings) -> int:
    graph = build_graph(None, settings, open_checkpointer(settings))
    state = graph.get_state({"configurable": {"thread_id": args.run_id}})
    if not state.values:
        print(f"Unknown run {args.run_id}.", file=sys.stderr)
        return 1
    print(_summary(state.values))
    return 0


def cmd_resume(args, settings: Settings) -> int:
    checkpointer = open_checkpointer(settings)
    config = {"configurable": {"thread_id": args.run_id}}
    snapshot = build_graph(None, settings, checkpointer).get_state(config)
    values = snapshot.values
    if not is_resumable(snapshot):
        print(f"Run cannot be resumed; status is {values.get('status')}.", file=sys.stderr)
        return 1
    if values.get("dry_run"):
        store = Store(values["run_dir"])
        llm = OracleLLM(dict(zip(store.texts, store.gold, strict=True)))
    else:
        llm = ClaudeLLM()
    graph = build_graph(llm, settings, checkpointer)
    resume_run(graph, config, snapshot)
    values = graph.get_state(config).values
    print(_summary(values))
    return _exit_code(values)


def _read_texts(
    data: str, text_column: str, settings: Settings, drop_duplicates: bool = True
) -> list[str]:
    try:
        frame = read_table(data)
    except (OSError, ValueError) as error:
        raise UsageError(f"Could not read {data}: {error}") from error
    if text_column not in frame.columns:
        raise UsageError(f"Column {text_column!r} not found. Columns: {list(frame.columns)}")
    cleaned, _ = clean_frame(
        frame, text_column, None, settings.max_text_chars, drop_duplicates=drop_duplicates
    )
    return cleaned["text"].tolist()


def cmd_drift(args, settings: Settings) -> int:
    """Exit 0 for no drift, 5 for drift. Needs no labels, API key, or LLM calls."""
    try:
        classifier = Classifier.load(args.registry or settings.registry_dir)
        # Repeats are kept: how often something is asked is part of the traffic mix.
        texts = _read_texts(args.data, args.text_column, settings, drop_duplicates=False)
        report = classifier.drift_report(texts)
    except (FileNotFoundError, UsageError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps({"model_version": classifier.version, **report}, indent=2))
    return EXIT_DRIFT if report["status"] == "drift" else 0


def cmd_review_export(args, settings: Settings) -> int:
    try:
        classifier = Classifier.load(args.registry or settings.registry_dir)
        texts = _read_texts(args.data, args.text_column, settings)
    except (FileNotFoundError, UsageError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    sample = build_review_sample(classifier, texts, args.per_stratum, settings.seed)
    sample.to_csv(args.output, index=False)
    print(f"Wrote {len(sample)} rows to {args.output}. Fill in human_label, then run review-score.")
    return 0


def cmd_review_score(args, settings: Settings) -> int:
    try:
        report = score_review(read_table(args.input))
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


def cmd_verify(args, settings: Settings) -> int:
    """Check who signed a model, then confirm the model file matches the signed manifest."""
    if importlib.util.find_spec("sigstore") is None:
        print("Signature checks need: pip install 'llm-to-ml-distiller[sign]'", file=sys.stderr)
        return 2
    target = resolve_version_dir(Path(args.registry or settings.registry_dir))
    if target is None or not (target / SIGNATURE_FILE).exists():
        print("No signed model found.", file=sys.stderr)
        return 2
    command = [
        sys.executable, "-m", "sigstore", "verify", "github",
        "--bundle", str(target / SIGNATURE_FILE),
        "--repository", args.repository,
        str(target / "manifest.json"),
    ]
    if subprocess.run(command, check=False).returncode != 0:
        print("Signature verification failed.", file=sys.stderr)
        return 1
    try:
        load_version(target)
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"Verified {target.name}: signed by a workflow in {args.repository}.")
    return 0


def cmd_decide(args, settings: Settings) -> int:
    graph = build_graph(None, settings, open_checkpointer(settings))
    config = {"configurable": {"thread_id": args.run_id}}
    state = graph.get_state(config)
    if state.values.get("status") != "awaiting_approval":
        print(f"Run is not awaiting approval: {state.values.get('status')}.", file=sys.stderr)
        return 1
    graph.invoke(
        Command(resume={"approved": args.decision == "approve", "reviewer": args.reviewer}), config
    )
    print(_summary(graph.get_state(config).values))
    return 0


def cmd_predict(args, settings: Settings) -> int:
    try:
        classifier = Classifier.load(args.registry or settings.registry_dir)
        prediction = classifier.predict(args.text)
    except (FileNotFoundError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "label": prediction.label,
                "suggested_label": prediction.suggested_label,
                "confidence": prediction.confidence,
                "answered": prediction.answered,
                "model_version": classifier.version,
            },
            indent=2,
        )
    )
    return 0


def guess_columns(frame: pd.DataFrame) -> tuple[str | None, str | None]:
    """Text is the longest string column; a label is a low-cardinality one."""
    strings = frame.select_dtypes(include=["object", "string"]).dropna(axis=1, how="all")
    if strings.empty:
        return None, None
    lengths = {column: strings[column].astype(str).str.len().mean() for column in strings}
    text_column = max(lengths, key=lengths.get)
    candidates = {
        column: strings[column].nunique()
        for column in strings
        if column != text_column and 2 <= strings[column].nunique() <= MAX_LABELS
    }
    return text_column, (min(candidates, key=candidates.get) if candidates else None)


def cmd_init(args, settings: Settings) -> int:
    target = Path(".github/workflows/distill.yml")
    if target.exists() and not args.force:
        print(f"{target} already exists. Use --force to replace it.", file=sys.stderr)
        return 1
    try:
        frame = read_table(args.data)
    except (OSError, ValueError) as error:
        print(f"Could not read {args.data}: {error}", file=sys.stderr)
        return 2
    text_column, gold_column = guess_columns(frame)
    if text_column is None:
        print("No text column found in the data.", file=sys.stderr)
        return 2
    taxonomy = (
        f"gold-column: {json.dumps(gold_column)}"
        if gold_column
        else "labels: label_a,label_b  # TODO: list your labels"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        WORKFLOW.format(
            action_ref=ACTION_REF,
            data=json.dumps(args.data),
            text_column=json.dumps(text_column),
            taxonomy=taxonomy,
            task=json.dumps(args.task),
        )
    )
    print(f"Wrote {target}\n  text column: {text_column}\n  label column: {gold_column or 'none'}")
    print(
        "\nNext:\n"
        f"  1. Check the cost:  distiller estimate --data {args.data} "
        f"--text-column {text_column}" + (f" --gold-column {gold_column}" if gold_column else "")
    )
    print("  2. Add the ANTHROPIC_API_KEY repository secret.")
    print("  3. Enable: Settings > Actions > General > Allow GitHub Actions to create PRs.")
    return 0


def main() -> int:
    load_dotenv()  # the Anthropic SDK reads the process environment
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="distiller")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Run the pipeline and wait for human approval.")
    ci = commands.add_parser("ci", help="Non-interactive run; exit codes report the outcome.")
    estimate = commands.add_parser("estimate", help="Estimate cost before spending anything.")
    for command in (run, ci, estimate):
        command.add_argument("--data", required=True)
        command.add_argument("--text-column", default="text")
        command.add_argument(
            "--gold-column", help="Optional. Used for the taxonomy and for reporting only."
        )
        command.add_argument("--labels", help="Comma-separated taxonomy.")
    for command in (run, ci):
        command.add_argument("--task", required=True)
        command.add_argument("--dry-run", action="store_true")
    run.set_defaults(handler=cmd_run, resume=False)
    ci.add_argument("--report", help="Write a Markdown report to this path.")
    ci.add_argument("--resume", action="store_true", help="Continue a matching interrupted run.")
    ci.set_defaults(handler=cmd_ci)
    estimate.set_defaults(handler=cmd_estimate)

    status = commands.add_parser("status", help="Show a run.")
    status.add_argument("run_id")
    status.set_defaults(handler=cmd_status)

    resume = commands.add_parser("resume", help="Continue a failed or out-of-budget run.")
    resume.add_argument("run_id")
    resume.set_defaults(handler=cmd_resume)

    decide = commands.add_parser("decide", help="Approve or reject a run.")
    decide.add_argument("run_id")
    decide.add_argument("decision", choices=["approve", "reject"])
    decide.add_argument("--reviewer", required=True)
    decide.set_defaults(handler=cmd_decide)

    predict = commands.add_parser("predict", help="Classify one text with a promoted model.")
    predict.add_argument("text")
    predict.add_argument("--registry", help="Registry or version directory.")
    predict.set_defaults(handler=cmd_predict)

    drift = commands.add_parser("drift", help="Check recent traffic for drift. Exit 5 on drift.")
    review_export = commands.add_parser("review-export", help="Sample traffic for human review.")
    for command in (drift, review_export):
        command.add_argument("--data", required=True)
        command.add_argument("--text-column", default="text")
        command.add_argument("--registry", help="Registry or version directory.")
    drift.set_defaults(handler=cmd_drift)
    review_export.add_argument("--output", required=True)
    review_export.add_argument("--per-stratum", type=int, default=100)
    review_export.set_defaults(handler=cmd_review_export)

    review_score = commands.add_parser("review-score", help="Score a completed review file.")
    review_score.add_argument("--input", required=True)
    review_score.set_defaults(handler=cmd_review_score)

    verify = commands.add_parser("verify", help="Verify a signed model.")
    verify.add_argument("--repository", required=True, help="Expected owner/name of the signer.")
    verify.add_argument("--registry", help="Registry or version directory.")
    verify.set_defaults(handler=cmd_verify)

    init = commands.add_parser("init", help="Create a GitHub workflow for this repository.")
    init.add_argument("--data", required=True)
    init.add_argument("--task", required=True)
    init.add_argument("--force", action="store_true")
    init.set_defaults(handler=cmd_init)

    args = parser.parse_args()
    return args.handler(args, Settings())


if __name__ == "__main__":
    sys.exit(main())
