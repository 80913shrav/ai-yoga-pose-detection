"""Shared typed records used across estimation, geometry, classification, and form eval."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class Landmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0
    presence: float = 1.0

    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)

    def xyz(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass
class PersonPose:
    """One detected person in a frame."""

    landmarks_image: list[Landmark]
    landmarks_world: Optional[list[Landmark]] = None
    timestamp_ms: int = 0
    source_width: int = 0
    source_height: int = 0

    def image_point(self, idx: int, use_z: bool = False) -> tuple[float, ...]:
        lm = self.landmarks_image[idx]
        return lm.xyz() if use_z else lm.xy()

    def world_point(self, idx: int) -> Optional[tuple[float, float, float]]:
        if not self.landmarks_world:
            return None
        lm = self.landmarks_world[idx]
        return lm.xyz()

    def visibility(self, idx: int) -> float:
        return float(self.landmarks_image[idx].visibility)


@dataclass
class PoseFeatures:
    """Scale-normalized skeletal feature set. Classification and form eval share this."""

    values: dict[str, float]
    confidences: dict[str, float]
    scales: dict[str, float]
    used_world: bool = False

    def get(self, name: str) -> float:
        return float(self.values.get(name, float("nan")))

    def confidence(self, name: str) -> float:
        return float(self.confidences.get(name, 0.0))

    def vector(self, keys: list[str]) -> list[float]:
        return [self.get(k) for k in keys]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClassificationResult:
    pose_id: Optional[str]
    display_name: str
    confidence: float
    top_k: list[tuple[str, float]] = field(default_factory=list)
    reason: str = ""
    stable: bool = False


@dataclass
class ParameterScore:
    name: str
    measured: Optional[float]
    target: Optional[float]
    min_value: Optional[float]
    max_value: Optional[float]
    score: Optional[float]
    status: str  # ok | too_low | too_high | unavailable | occluded
    severity: str  # none | mild | moderate | severe | unavailable
    correction: Optional[str]
    weight: float = 1.0
    unit: str = ""


@dataclass
class FormResult:
    pose_id: str
    display_name: str
    overall_score: Optional[float]
    parameters: list[ParameterScore]
    errors: list[str]
    corrections: list[str]
    verdict: str  # GOOD FORM | NEEDS CORRECTION | UNABLE TO EVALUATE | UNKNOWN POSE
    evaluability: str  # A | B | C | D
    notes: list[str] = field(default_factory=list)


@dataclass
class FrameResult:
    classification: ClassificationResult
    form: Optional[FormResult]
    features: Optional[PoseFeatures]
    person: Optional[PersonPose]
    fps: float = 0.0
    person_count: int = 0
