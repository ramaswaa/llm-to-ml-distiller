"""Markdown report used for the GitHub job summary and the pull request body."""

MERGE_NOTE = "Merging this pull request is the human approval that promotes this model."


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _one_line(text: str, limit: int = 500) -> str:
    # Keeps model-written text from adding markup or notifying people when posted to GitHub.
    cleaned = " ".join(text.split()).replace("`", "'").replace("@", "@\u200b")
    return cleaned[:limit]


def render_report(values: dict) -> str:
    status = values.get("status", "failed")
    lines = [f"## LLM-to-ML Distiller: `{status}`", ""]
    if values.get("dry_run"):
        lines += [
            ("> **Dry run.** Dataset labels stood in for Claude. "
            "These numbers say nothing about Claude's quality or cost."),
            "",
        ]
    if values.get("error"):
        lines += [f"**Error:** {_one_line(str(values['error']))}", ""]

    metrics = values.get("test_metrics")
    if metrics:
        lines += [
            "### Held-out test results",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Traffic the model answers alone | {_percent(metrics['coverage'])} |",
            f"| Agreement with Claude on that traffic | {_percent(metrics['covered_agreement'])} |",
            ("| 95% lower bound on that agreement | "
            f"{_percent(metrics['covered_agreement_lower_bound'])} |"),
            f"| Test examples | {metrics['total']} |",
            "",
        ]
    gold = values.get("gold_metrics")
    if gold:
        lines += [
            "### Accuracy against your gold labels",
            "",
            "| Source | Accuracy |",
            "|---|---:|",
            f"| Labeling model | {_percent(gold['llm_accuracy'])} |",
            f"| Distilled model, answered traffic | {_percent(gold['model_covered_accuracy'])} |",
            f"| Distilled model, all traffic | {_percent(gold['model_overall_accuracy'])} |",
            "",
        ]
    gate = values.get("gate")
    if gate:
        lines += ["### Promotion gate", "", "| Check | Result | Observed | Required |"]
        lines += ["|---|---|---:|---:|"]
        for check in gate["checks"]:
            result = "Pass" if check["passed"] else "Fail"
            lines.append(
                f"| {check['name']} | {result} | {check['observed']:.3f} | {check['required']:.3f} |"
            )
        lines.append("")

    per_class = values.get("per_class")
    if per_class:
        never = [row for row in per_class if not row["covered"]]
        scored = [row for row in per_class if row["covered"]]
        worst = sorted(scored, key=lambda row: row["covered_agreement"])[:5]
        lines += ["### Per-label quality", ""]
        lines += [f"Labels the model never answers alone: **{len(never)}** of {len(per_class)}.", ""]
        if worst:
            lines += ["| Weakest labels | Answered | Agreement |", "|---|---:|---:|"]
            for row in worst:
                lines.append(
                    f"| {_one_line(row['label'], 80)} | {row['covered']} of {row['support']} | "
                    f"{_percent(row['covered_agreement'])} |"
                )
            lines.append("")

    data = values.get("data_report")
    if data:
        lines += [
            "### Input data",
            "",
            (f"Used {data['rows_used']:,} of {data['rows_read']:,} rows. Removed: "
            f"{data['empty_removed']:,} empty, {data['too_long_removed']:,} too long, "
            f"{data['duplicates_removed']:,} duplicates."),
            "",
        ]

    savings = values.get("savings")
    lines += [
        "### Cost",
        "",
        f"- Pipeline spend: ${values.get('spent_usd', 0.0):.4f}",
        f"- Examples labeled: {values.get('labeled_count', 0)}",
    ]
    if savings and savings.get("break_even_requests") is not None:
        lines += [
            f"- Estimated saving per 1M requests: ${savings['saved_per_1m_requests_usd']:,.2f}",
            f"- Estimated break-even: {savings['break_even_requests']:,} requests",
        ]
    lines.append("")

    candidate = values.get("candidate")
    if candidate:
        lines += [
            "### Selected model",
            "",
            f"`{candidate['config']}`",
            "",
            f"Trainer rationale: {_one_line(candidate['rationale'])}",
            "",
        ]
    if status == "published":
        lines += [f"**Version `{values.get('version')}`.** {MERGE_NOTE}", ""]
    return "\n".join(lines)
