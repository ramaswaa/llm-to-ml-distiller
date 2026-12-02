# Security

## Model files

Models use the [skops](https://skops.readthedocs.io/) format rather than pickle. Loading is restricted to skops' trusted types plus one Distiller class, and any other type is refused before it runs.

This blocks the classic pickle attack, but a tampered model can still give wrong answers. The SHA-256 in `manifest.json` detects accidental corruption only, because anyone who can change the model can also change the manifest.

To detect tampering, set `sign-model: "true"`. The workflow signs the manifest, which contains the model's hash, and `distiller verify --repository owner/name` confirms who signed it. Sigstore records signatures in a public transparency log, including the repository and workflow identity, so consider that for private projects.

- Only use models after the pull request is merged.
- Protect the branch that holds your registry directory, and require review on changes to it.

## Data sent to Anthropic

The text in your dataset, except for examples that are never selected for labeling, is sent to the Claude API under your own API key. Your Anthropic account terms apply. Do not run this on data you may not send to that provider.

The Action does not commit your dataset or labels. It commits only the trained model and its `manifest.json`, which contains your label names and the generated labeling guidelines. A trained model can still reveal information about its training data, so keep the repository as private as the data.

If a run is interrupted, the Action stores its dataset and labels in the repository's Actions cache so it can resume. Set `resume: "false"` to prevent this.

`review-export` writes customer text to the file you choose. Handle that file as you would the source data.

## GitHub Action

- Run it on `workflow_dispatch`, `schedule`, or pushes to protected branches. **Do not run it on `pull_request_target` or with untrusted fork code**, since the job holds your Claude API key.
- Store the key as an encrypted repository or environment secret.
- Pin the Action to a full commit SHA for supply-chain safety.
- `max-usd` is a limit for one run. Also set a spend limit in the Anthropic Console, which holds across runs.

## Prompt injection

Dataset text is untrusted. It is escaped and delimited, the agents that read it have no tools, and their labels are restricted to your taxonomy. This reduces the risk but cannot rule out a crafted input mislabeling itself, so review the metrics before merging.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting on this repository rather than opening a public issue.
