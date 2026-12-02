#!/usr/bin/env bash
# Runs the pipeline for the GitHub Action. The exit code reports the outcome.
set -uo pipefail

export DISTILLER_RUNS_DIR="$RUNNER_TEMP/distiller-runs"
export DISTILLER_REGISTRY_DIR="$INPUT_REGISTRY_DIR"
export DISTILLER_MAX_USD="$INPUT_MAX_USD"

# An empty variable would override a default with an invalid value, so export only when set.
[ -n "$INPUT_MODEL" ] && export DISTILLER_MODEL="$INPUT_MODEL"
[ -n "$INPUT_LABELER_MODEL" ] && export DISTILLER_LABELER_MODEL="$INPUT_LABELER_MODEL"
[ -n "$INPUT_INITIAL_LABELS" ] && export DISTILLER_INITIAL_LABELS="$INPUT_INITIAL_LABELS"
[ -n "$INPUT_VAL_SIZE" ] && export DISTILLER_VAL_SIZE="$INPUT_VAL_SIZE"
[ -n "$INPUT_TEST_SIZE" ] && export DISTILLER_TEST_SIZE="$INPUT_TEST_SIZE"

distiller="$RUNNER_TEMP/distiller-venv/bin/distiller"

# Drift gate: skip training, and its cost, when recent traffic still looks like the baseline.
if [ -n "${INPUT_DRIFT_DATA:-}" ]; then
  drift_report="$("$distiller" drift --data "$INPUT_DRIFT_DATA" --text-column "$INPUT_TEXT_COLUMN" --registry "$INPUT_REGISTRY_DIR")"
  drift_code=$?
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    { echo '### Drift check'; echo '```json'; echo "$drift_report"; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
  fi
  if [ "$drift_code" -eq 0 ]; then
    echo "No drift detected; skipping training."
    echo "status=no_drift" >> "$GITHUB_OUTPUT"
    exit 0
  elif [ "$drift_code" -ne 5 ]; then
    echo "::error::Drift check failed with exit code $drift_code."
    echo "status=invalid_input" >> "$GITHUB_OUTPUT"
    exit "$drift_code"
  fi
  echo "Drift detected; retraining."
fi

report="$RUNNER_TEMP/distiller-report.md"
args=(ci --data "$INPUT_DATA" --task "$INPUT_TASK" --text-column "$INPUT_TEXT_COLUMN" --report "$report")
[ -n "$INPUT_LABELS" ] && args+=(--labels "$INPUT_LABELS")
[ -n "$INPUT_GOLD_COLUMN" ] && args+=(--gold-column "$INPUT_GOLD_COLUMN")
[ "${INPUT_RESUME:-false}" = "true" ] && args+=(--resume)

if [ "$INPUT_DRY_RUN" = "true" ]; then
  args+=(--dry-run)
elif [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "::error::anthropic-api-key is required unless dry-run is true."
  echo "status=invalid_input" >> "$GITHUB_OUTPUT"
  exit 2
fi

"$distiller" "${args[@]}"
code=$?

if [ -f "$report" ] && [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  cat "$report" >> "$GITHUB_STEP_SUMMARY"
fi
if [ "$code" -ne 0 ]; then
  echo "::error::Distiller finished with exit code $code. See the job summary."
fi
exit "$code"
