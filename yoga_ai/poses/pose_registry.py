"""Load pose library from JSON. Adding a pose = data change, not a new engine."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

CONFIG_DIR = Path(__file__).resolve().parent
POSE_CONFIG_PATH = CONFIG_DIR / "pose_config.json"
REFERENCE_PARAMETERS_PATH = CONFIG_DIR / "reference_parameters.json"


@dataclass
class ParameterDef:
    name: str
    type: str
    measurement: str
    target: Optional[float]
    min: Optional[float]
    max: Optional[float]
    weight: float = 1.0
    unit: str = "deg"
    required_landmarks: list[str] = field(default_factory=list)
    confidence_threshold: float = 0.5
    correction: dict[str, str] = field(default_factory=dict)
    severity: dict[str, Any] = field(default_factory=dict)
    source: str = "expert_seeded"
    auto_generated: Optional[dict[str, Any]] = None
    expert_adjusted: bool = True

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "ParameterDef":
        return cls(
            name=name,
            type=data.get("type", "angle"),
            measurement=data.get("measurement", name),
            target=data.get("target"),
            min=data.get("min"),
            max=data.get("max"),
            weight=float(data.get("weight", 1.0)),
            unit=data.get("unit", "deg"),
            required_landmarks=list(data.get("required_landmarks", [])),
            confidence_threshold=float(data.get("confidence_threshold", 0.5)),
            correction=dict(data.get("correction", {})),
            severity=dict(data.get("severity", {})),
            source=data.get("source", "expert_seeded"),
            auto_generated=data.get("auto_generated"),
            expert_adjusted=bool(data.get("expert_adjusted", True)),
        )


@dataclass
class PoseDef:
    pose_id: str
    display_name: str
    sanskrit: str
    yoga82_labels: list[str]
    evaluability: str  # A B C D
    view_requirements: dict[str, Any]
    required_landmarks: list[str]
    parameters: dict[str, ParameterDef]
    hold_time: float = 2.0
    classification_threshold: float = 0.6
    notes: str = ""
    symmetry_requirements: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, pose_id: str, data: dict[str, Any]) -> "PoseDef":
        params = {
            name: ParameterDef.from_dict(name, spec)
            for name, spec in data.get("parameters", {}).items()
        }
        return cls(
            pose_id=pose_id,
            display_name=data.get("display_name", pose_id),
            sanskrit=data.get("sanskrit", ""),
            yoga82_labels=list(data.get("yoga82_labels", [])),
            evaluability=data.get("evaluability", "B"),
            view_requirements=dict(data.get("view_requirements", {})),
            required_landmarks=list(data.get("required_landmarks", [])),
            parameters=params,
            hold_time=float(data.get("hold_time", 2.0)),
            classification_threshold=float(data.get("classification_threshold", 0.6)),
            notes=data.get("notes", ""),
            symmetry_requirements=dict(data.get("symmetry_requirements", {})),
        )


class PoseRegistry:
    def __init__(self, poses: dict[str, PoseDef]) -> None:
        self.poses = poses
        self._yoga82: dict[str, str] = {}
        for pid, p in poses.items():
            for lab in p.yoga82_labels:
                self._yoga82[lab.lower()] = pid

    def get(self, pose_id: str) -> PoseDef | None:
        return self.poses.get(pose_id)

    def ids(self) -> list[str]:
        return sorted(self.poses.keys())

    def from_yoga82(self, label: str) -> str | None:
        return self._yoga82.get(label.lower())

    @classmethod
    def load(cls, path: Path | None = None) -> "PoseRegistry":
        path = path or POSE_CONFIG_PATH
        with path.open(encoding="utf-8") as f:
            raw = json.load(f)
        poses = {pid: PoseDef.from_dict(pid, spec) for pid, spec in raw["poses"].items()}
        return cls(poses)

    def merge_reference_parameters(self, path: Path | None = None) -> None:
        """Overlay statistical ranges from Pipeline B without dropping expert text."""
        path = path or REFERENCE_PARAMETERS_PATH
        if not path.is_file():
            return
        with path.open(encoding="utf-8") as f:
            ref = json.load(f)
        for pid, pose_ref in ref.get("poses", {}).items():
            pose = self.poses.get(pid)
            if not pose:
                continue
            for pname, stats in pose_ref.get("parameters", {}).items():
                if pname not in pose.parameters:
                    continue
                p = pose.parameters[pname]
                p.auto_generated = stats
                if not p.expert_adjusted:
                    if "p10" in stats:
                        p.min = stats["p10"]
                    if "p90" in stats:
                        p.max = stats["p90"]
                    if "median" in stats:
                        p.target = stats["median"]
                    p.source = "auto_reference"
