"""Resolve dataset and artifact roots from environment variables.

Never hard-code drive letters, usernames, or machine-specific paths.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_KEYS = {
    "data_root": "CXR_DATA_ROOT",
    "checkpoint_root": "CXR_CHECKPOINT_ROOT",
    "artifact_root": "CXR_ARTIFACT_ROOT",
    "experiment_results_root": "CXR_EXPERIMENT_RESULTS_ROOT",
    "device": "CXR_DEVICE",
}

ALLOWED_DEVICES = {"cpu", "cuda", "hip"}


@dataclass(frozen=True)
class ProjectPaths:
    data_root: Path | None
    checkpoint_root: Path | None
    artifact_root: Path | None
    experiment_results_root: Path | None
    device: str | None


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines into os.environ if the key is not already set."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _optional_path(raw: str | None) -> Path | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    return Path(text).expanduser()


def resolve_paths() -> ProjectPaths:
    device_raw = os.environ.get(ENV_KEYS["device"], "").strip().lower() or None
    if device_raw is not None and device_raw not in ALLOWED_DEVICES:
        raise ValueError(
            f"{ENV_KEYS['device']} must be one of {sorted(ALLOWED_DEVICES)}, got {device_raw!r}"
        )
    return ProjectPaths(
        data_root=_optional_path(os.environ.get(ENV_KEYS["data_root"])),
        checkpoint_root=_optional_path(os.environ.get(ENV_KEYS["checkpoint_root"])),
        artifact_root=_optional_path(os.environ.get(ENV_KEYS["artifact_root"])),
        experiment_results_root=_optional_path(
            os.environ.get(ENV_KEYS["experiment_results_root"])
        ),
        device=device_raw,
    )
