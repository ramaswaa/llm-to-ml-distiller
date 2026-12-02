#!/usr/bin/env bash
# Deploy the promoted model to Cloud Run: new revision with no traffic, smoke test, then cut over.
# Usage: PROJECT=my-project ./deploy/cloudrun.sh
set -euo pipefail

: "${PROJECT:?Set PROJECT to your GCP project id}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-distiller}"
REPOSITORY="${REPOSITORY:-distiller}"

current="$(cat registry/CURRENT)"
if python3 -c "import json,sys; sys.exit(0 if json.load(open('registry/$current/manifest.json'))['dry_run'] else 1)"; then
  echo "Refusing to deploy $current: it came from a dry run, not from Claude-labeled data." >&2
  exit 1
fi

gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com --project "$PROJECT"
gcloud artifacts repositories describe "$REPOSITORY" --project "$PROJECT" --location "$REGION" \
  >/dev/null 2>&1 || gcloud artifacts repositories create "$REPOSITORY" --project "$PROJECT" \
  --location "$REGION" --repository-format docker

image="$REGION-docker.pkg.dev/$PROJECT/$REPOSITORY/$SERVICE:$current"
gcloud builds submit --project "$PROJECT" --tag "$image" .

tag="v$(date +%s)"
gcloud run deploy "$SERVICE" --project "$PROJECT" --region "$REGION" --image "$image" \
  --no-traffic --tag "$tag" --allow-unauthenticated \
  --memory 2Gi --cpu 1 --concurrency 8 --min-instances 0 --max-instances 3 \
  --set-env-vars DISTILLER_ESCALATE=false

base="$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --format 'value(status.url)')"
candidate="${base/https:\/\//https://$tag---}"
curl -fsS --max-time 120 "$candidate/healthz" | grep -q '"model_loaded":true'
curl -fsS --max-time 60 -X POST "$candidate/v1/classify" -H 'content-type: application/json' \
  -d '{"text":"My card has not arrived yet"}' | grep -q "\"model_version\":\"$current\""

gcloud run services update-traffic "$SERVICE" --project "$PROJECT" --region "$REGION" --to-latest
echo "Live: $base (model $current)"
