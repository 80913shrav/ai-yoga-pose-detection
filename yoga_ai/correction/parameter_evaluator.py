"""Score one geometric parameter against pose-specific min/max/target."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from yoga_ai.geometry.features import measurement_fn
from yoga_ai.poses.pose_registry import ParameterDef
from yoga_ai.types import ParameterScore, PoseFeatures


def _severity(distance_beyond: float, span: float, spec: ParameterDef) -> str:
    if span <= 1e-9:
        return "moderate"
    mild = float(spec.severity.get("mild_frac", 0.15))
    moderate = float(spec.severity.get("moderate_frac", 0.4))
    rel = distance_beyond / span
    if rel < mild:
        return "mild"
    if rel < moderate:
        return "moderate"
    return "severe"


def score_parameter(spec: ParameterDef, features: PoseFeatures) -> ParameterScore:
    conf = features.confidence(spec.measurement) if spec.measurement in features.confidences else 1.0
    # Composite measurements may not have a stored confidence; approximate from parts.
    if spec.measurement.startswith(("min:", "max:", "absdiff:")):
        parts = spec.measurement.split(":", 1)[1].replace(",", " ").split()
        confs = [features.confidence(p.strip()) for p in parts if p.strip() in features.confidences]
        conf = min(confs) if confs else 0.0

    if conf < spec.confidence_threshold:
        return ParameterScore(
            name=spec.name,
            measured=None,
            target=spec.target,
            min_value=spec.min,
            max_value=spec.max,
            score=None,
            status="unavailable",
            severity="unavailable",
            correction=f"Unable to evaluate {spec.name.replace('_', ' ')} — move so the required joints are visible.",
            weight=spec.weight,
            unit=spec.unit,
        )

    measured = measurement_fn(spec.measurement)(features)
    if not np.isfinite(measured):
        return ParameterScore(
            name=spec.name,
            measured=None,
            target=spec.target,
            min_value=spec.min,
            max_value=spec.max,
            score=None,
            status="unavailable",
            severity="unavailable",
            correction=f"Unable to evaluate {spec.name.replace('_', ' ')} — landmark geometry was invalid.",
            weight=spec.weight,
            unit=spec.unit,
        )

    lo, hi, tgt = spec.min, spec.max, spec.target
    span = abs((hi or 0) - (lo or 0)) if lo is not None and hi is not None else 1.0

    if lo is not None and hi is not None and lo <= measured <= hi:
        if tgt is not None and span > 0:
            # 100 at target, taper to ~85 at the edge of the acceptable band.
            dist = abs(measured - tgt)
            half = max(abs(hi - tgt), abs(tgt - lo), 1e-6)
            inner = max(0.0, 1.0 - dist / half)
            score = 85.0 + 15.0 * inner
        else:
            score = 95.0
        return ParameterScore(
            name=spec.name,
            measured=measured,
            target=tgt,
            min_value=lo,
            max_value=hi,
            score=score,
            status="ok",
            severity="none",
            correction=None,
            weight=spec.weight,
            unit=spec.unit,
        )

    if lo is not None and measured < lo:
        beyond = lo - measured
        score = max(0.0, 70.0 * math.exp(-beyond / max(span, 1e-6)))
        msg = spec.correction.get("too_low") or f"{spec.name} appears below the reference range."
        return ParameterScore(
            name=spec.name,
            measured=measured,
            target=tgt,
            min_value=lo,
            max_value=hi,
            score=score,
            status="too_low",
            severity=_severity(beyond, span, spec),
            correction=msg,
            weight=spec.weight,
            unit=spec.unit,
        )

    if hi is not None and measured > hi:
        beyond = measured - hi
        score = max(0.0, 70.0 * math.exp(-beyond / max(span, 1e-6)))
        msg = spec.correction.get("too_high") or f"{spec.name} appears above the reference range."
        return ParameterScore(
            name=spec.name,
            measured=measured,
            target=tgt,
            min_value=lo,
            max_value=hi,
            score=score,
            status="too_high",
            severity=_severity(beyond, span, spec),
            correction=msg,
            weight=spec.weight,
            unit=spec.unit,
        )

    return ParameterScore(
        name=spec.name,
        measured=measured,
        target=tgt,
        min_value=lo,
        max_value=hi,
        score=50.0,
        status="ok",
        severity="none",
        correction=None,
        weight=spec.weight,
        unit=spec.unit,
    )
