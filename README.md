# LLM-to-ML Distiller

A multi-agent pipeline that turns an expensive LLM classifier into a cheap local model, and only promotes that model after a statistical gate and a human approval. At serving time, the model answers when it is confident and otherwise escalates or abstains.

```mermaid
flowchart LR
  S[Spec writer agent] --> L[Labeler agent]
  L --> A[Auditor agent]
  A --> T[Trainer agent]
  T -->|validation below gate| M[Select uncertain items]
  M --> L
  T -->|validation passes or rounds used| G{Test gate: code only}
  G -->|fail| X[Stop]
  G -->|pass| H[Human approval]
  H -->|approve| P[Registry]
  P --> C[Cloud Run API]
```

## Agents

| Step | Type | What it does |
|---|---|---|
| Spec writer | Claude | Writes annotation guidelines. Cannot change the taxonomy. |
| Labeler | Claude, parallel | Labels batches into a validated schema. |
| Auditor | Claude | Re-checks low-confidence labels and labels a cross-validated model disputes. Training data only. |
| Trainer | Claude with tools | Searches model configurations through bounded tools. Sees validation metrics only. |
| Selector | Code | Active learning: picks the most uncertain unlabeled items. |
| Gate | Code | Scores the test split once. No agent can influence the result. |
| Approval | Human | LangGraph interrupt, resumable from a checkpoint in a later process. |

## Engineering decisions

- **Spending cap that holds under concurrency.** Each call reserves its worst-case cost before it runs, so parallel workers cannot overshoot `DISTILLER_MAX_USD`.
- **No test leakage.** The trainer never receives the test split, the improvement loop routes on validation, and the test split is scored once.
- **Statistical gate.** It requires the 95% Wilson lower bound on agreement to clear the bar, so a good score on a handful of examples does not pass.
- **Untrusted input.** Customer text is escaped and delimited, labeler agents have no tools, and their output is checked against the allowed labels.
- **Rollback by design.** The promoted model ships inside the image, so every promotion is a Cloud Run revision. Deploys smoke-test a no-traffic revision before cutting over.
- **Honest routing.** With escalation off, a low-confidence request returns `abstained` rather than a guess.

## Measured so far

These are **dry-run** results on [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) (77 intents, CC-BY-4.0). Dataset labels with 3% injected noise stood in for Claude, so they validate the workflow and ML but **say nothing about Claude's labeling quality or real cost**. They come from a single split.

| Features | Training labels | Test coverage | Agreement on covered | Gate |
|---|---:|---:|---:|---|
| TF-IDF | 1,400 | 16.0% | 96.9% | Failed |
| Embeddings (bge-small) | 800 | 42.5% | 96.5% | Passed |

The first attempt failed the gate. Changing features fixed it, with no change to the bar and fewer labels.

**Serving**, in one local container limited to 1 CPU and 2 GB, with no errors:

| Concurrent clients | Requests/s | p50 | p95 | p99 |
|---:|---:|---:|---:|---:|
| 1 | 60 | 15 ms | 28 ms | 42 ms |
| 4 | 72 | 78 ms | 99 ms | 109 ms |
| 8 | 67 | 103 ms | 202 ms | 296 ms |
| 32 | 65 | 496 ms | 697 ms | 810 ms |

Throughput levels off at about 70 requests per second per CPU, so scale out replicas instead of raising concurrency. Run your own numbers with `scripts/loadtest.py`.

## Use it from GitHub

The Action runs in your own CI with your own Claude API key. It labels your data, trains and evaluates a model, and opens a pull request with the results. **Merging that pull request is the human approval.** If the evaluation fails, no pull request is opened and the job fails with a report.

1. Add `ANTHROPIC_API_KEY` as a repository secret.
2. Enable **Settings > Actions > General > Allow GitHub Actions to create and approve pull requests**.
3. Copy [`examples/distill.yml`](examples/distill.yml) to `.github/workflows/distill.yml` and edit it.
4. Run the workflow from the Actions tab.

Or generate the workflow: `distiller init --data data/tickets.csv --task "Route a support ticket"` detects your columns and prints the next steps.

Data can be CSV, TSV, or JSONL with at least 400 unique rows; split sizes scale automatically. Empty, duplicate, and over-long rows are removed and reported. Dataset text is sent to Claude, so read [SECURITY.md](SECURITY.md) before running this on sensitive data.

| Exit code | Status | Meaning |
|---:|---|---|
| 0 | `published` | Passed the gate; the pull request is ready for review |
| 1 | `failed` | API or runtime failure |
| 2 | `invalid_input` | Bad column, too little data, or missing key |
| 3 | `gate_failed` | Model did not meet the promotion bar |
| 4 | `budget_exhausted` | Reached `max-usd` |

`distiller run` and `distiller resume` use the same codes 1, 3 and 4 on failure, and exit 0 when the run is waiting for approval.

An interrupted or out-of-budget run continues automatically the next time the workflow runs on the same data, without paying again for saved labels. This stores the dataset and labels in your repository's Actions cache; set `resume: "false"` if that isn't acceptable.

### Retrain when traffic changes

Copy [`examples/retrain-on-drift.yml`](examples/retrain-on-drift.yml) to compare recent traffic with the current model on a schedule. Drift checks need no labels and no LLM calls, so they cost nothing. Training runs only if drift is found, and the result is still a pull request: **a model is never promoted automatically.** Retrain on a random sample of recent traffic, not only on abstained requests, since those are biased toward hard cases.

### Signed models

Set `sign-model: "true"` and grant `id-token: write` to sign each model with the workflow's GitHub identity using [Sigstore](https://www.sigstore.dev/), with no keys to manage. Check a model with `distiller verify --repository owner/name` (needs the `sign` extra).

## Use the model in your code

The base install has no LLM or web dependencies.

```python
from llm_to_ml_distiller import Classifier

classifier = Classifier.load("distiller-models")

prediction = classifier.predict("My card never arrived")
if prediction.answered:
    route(prediction.label)

# Or send only the uncertain cases to your existing LLM call
label, source = classifier.predict_or(text, fallback=call_my_llm)
```

Or serve it over HTTP with the `serve` extra: `DISTILLER_REGISTRY_DIR=distiller-models uvicorn llm_to_ml_distiller.api:app`.

| Install | Gives you |
|---|---|
| `llm-to-ml-distiller` | Load and run a promoted model |
| `llm-to-ml-distiller[train]` | The CLI and training pipeline |
| `llm-to-ml-distiller[serve]` | The HTTP API |

## CLI

| Command | Purpose |
|---|---|
| `distiller init` | Create a GitHub workflow for your repository |
| `distiller estimate` | Estimate cost before spending anything |
| `distiller run` | Run the pipeline and wait for approval |
| `distiller resume <id>` | Continue after an outage or budget stop, without paying again for saved labels |
| `distiller status <id>` | Show a run |
| `distiller decide <id> approve` | Record the human decision |
| `distiller predict "text"` | Classify one text |
| `distiller ci` | Non-interactive run with meaningful exit codes |
| `distiller drift --data recent.csv` | Compare recent traffic with the model; exits 5 on drift |
| `distiller review-export --data recent.csv --output review.csv` | Sample answered and abstained traffic for human labeling |
| `distiller review-score --input review.csv` | Measure real accuracy from the completed review |
| `distiller verify --repository owner/name` | Check a model's signature |

## Run it

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q

# Free, offline rehearsal (output is marked dry_run and the deploy script refuses it)
.venv/bin/distiller run --data data/banking77.csv --gold-column category \
  --task "Classify a bank customer's message into one intent" --dry-run

# Real run with Claude: set ANTHROPIC_API_KEY first; capped by DISTILLER_MAX_USD (default $5)
.venv/bin/distiller run --data data/banking77.csv --gold-column category \
  --task "Classify a bank customer's message into one intent"

.venv/bin/distiller status <run_id>
.venv/bin/distiller decide <run_id> approve --reviewer "your name"

PROJECT=your-gcp-project ./deploy/cloudrun.sh
```

Agents default to `claude-opus-5-5`. Set `DISTILLER_LABELER_MODEL=claude-haiku-5-5` to compare a cheaper labeler.

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/classify` | Returns `label`, `confidence`, and `source` (`model`, `llm`, or `abstained`) |
| `POST /v1/classify/batch` | Up to 100 texts; never escalates to the LLM |
| `GET /v1/model` | Promoted version, metrics, and approver |
| `GET /v1/stats` | Request counts by source and LLM spend for this instance |
| `GET /v1/drift` | Drift status for this replica's recent traffic |
| `GET /metrics` | Prometheus metrics, including confidence and label distributions across replicas |
| `GET /healthz`, `GET /readyz` | Liveness and readiness |

Set `DISTILLER_REQUIRE_API_KEY=true` and `DISTILLER_API_KEY` to require an `X-API-Key` header. Request text is never logged.

LLM escalation is off by default. If you enable it, also set a spend limit in the Anthropic Console: the serving budget is per-process and resets on restart.

## Known limitations

- One label per input, in English-optimized embeddings. Multi-label classification and extraction are not supported.
- Claude is the only labeling provider.
- Drift checks detect changes in traffic, not directly a drop in accuracy. Use `review-export` to measure accuracy.
- `distiller estimate` is a heuristic until calibrated against real runs.
- The savings estimate treats local inference as free and excludes hosting costs.
- Node events go to `runs/<id>/events.jsonl`; there is no hosted tracing.
