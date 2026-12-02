"""Model storage. Uses skops with an explicit allowlist, so loading a model cannot run code."""

import hashlib
import json
import os
import shutil
import warnings
from datetime import UTC, datetime
from pathlib import Path

import sklearn
from skops import io as skops_io

from .config import Settings

MODEL_FILE = "model.skops"
SIGNATURE_FILE = "manifest.sigstore.json"  # the manifest holds the model's hash, so this covers both
FORMAT_VERSION = 1
# Types skops does not trust by default. Anything else in a model file is refused.
ALLOWED_CUSTOM_TYPES = {"llm_to_ml_distiller.ml.EmbeddingFeatures"}


class UnsafeModelError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_model_file(model, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    skops_io.dump(model, temporary)
    os.replace(temporary, path)


def load_model_file(path: Path):
    untrusted = set(skops_io.get_untrusted_types(file=path))
    refused = untrusted - ALLOWED_CUSTOM_TYPES
    if refused:
        raise UnsafeModelError(f"Refusing to load {path}: untrusted types {sorted(refused)}.")
    return skops_io.load(path, trusted=sorted(untrusted))


def publish(state: dict, run_dir: Path, settings: Settings) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    version = f"{stamp}-{state['run_id'][:8]}"
    target = settings.registry_dir / version
    target.mkdir(parents=True)
    shutil.copy2(run_dir / MODEL_FILE, target / MODEL_FILE)
    candidate = state["candidate"]
    manifest = {
        "format_version": FORMAT_VERSION,
        "version": version,
        "dry_run": state.get("dry_run", False),
        "task": state["task"],
        "spec": state["spec"],
        "threshold": candidate["threshold"],
        "config": candidate["config"],
        "rationale": candidate["rationale"],
        "validation": candidate["metrics"],
        "test": state["test_metrics"],
        "per_class": state.get("per_class"),
        "gold": state.get("gold_metrics"),
        "gate": state["gate"],
        "savings": state["savings"],
        "data_report": state.get("data_report"),
        "baseline": state.get("baseline"),
        "pipeline_cost_usd": state.get("spent_usd", 0.0),
        "approved_by": state.get("approved_by", ""),
        "model_file": MODEL_FILE,
        "model_sha256": _sha256(target / MODEL_FILE),
        "sklearn_version": sklearn.__version__,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2))
    pointer = settings.registry_dir / "CURRENT.tmp"
    pointer.write_text(version)
    os.replace(pointer, settings.registry_dir / "CURRENT")
    return version


def resolve_version_dir(path: Path) -> Path | None:
    """Accept a registry directory (uses CURRENT) or a single version directory."""
    if (path / "CURRENT").exists():
        return path / (path / "CURRENT").read_text().strip()
    if (path / "manifest.json").exists():
        return path
    return None


def load_version(target: Path):
    manifest = json.loads((target / "manifest.json").read_text())
    if manifest.get("format_version") != FORMAT_VERSION:
        raise RuntimeError(f"Unsupported model format in {target}.")
    model_path = target / manifest["model_file"]
    if _sha256(model_path) != manifest["model_sha256"]:
        raise RuntimeError(f"Checksum mismatch for model {manifest['version']}.")
    trained = manifest["sklearn_version"].split(".")[:2]
    if sklearn.__version__.split(".")[:2] != trained:
        warnings.warn(
            f"Model trained with scikit-learn {manifest['sklearn_version']}, running "
            f"{sklearn.__version__}. Predictions may differ.",
            stacklevel=2,
        )
    return load_model_file(model_path), manifest
