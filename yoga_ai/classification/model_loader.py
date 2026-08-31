"""Persist sklearn pipelines as joblib. No dataset images inside the artifact."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "pose_classifier.joblib"


def save_bundle(path: Path, bundle: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path | None = None) -> dict[str, Any] | None:
    path = path or DEFAULT_MODEL_PATH
    if not path.is_file():
        return None
    return joblib.load(path)
