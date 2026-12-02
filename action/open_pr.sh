#!/usr/bin/env bash
# Commits only the new model version to a branch and opens a pull request for review.
set -euo pipefail

if ! [[ "$VERSION" =~ ^[0-9]{14}-[0-9a-f]{8}$ ]]; then
  echo "::error::Unexpected model version."
  exit 1
fi

if [ "${SIGN_MODEL:-false}" = "true" ]; then
  "$RUNNER_TEMP/distiller-venv/bin/python" -m sigstore sign \
    --bundle "$REGISTRY_DIR/$VERSION/manifest.sigstore.json" \
    "$REGISTRY_DIR/$VERSION/manifest.json"
fi

branch="distiller/model-$VERSION"
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git switch --create "$branch"
git add -- "$REGISTRY_DIR/$VERSION" "$REGISTRY_DIR/CURRENT"
git commit --message "Promote Distiller model $VERSION"
git push origin "$branch"

url="$(gh pr create \
  --base "$GITHUB_REF_NAME" \
  --head "$branch" \
  --title "Promote Distiller model $VERSION" \
  --body-file "$RUNNER_TEMP/distiller-report.md")"
echo "pull-request-url=$url" >> "$GITHUB_OUTPUT"
echo "Opened $url"
