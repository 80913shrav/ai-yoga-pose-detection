import pytest

from yoga_ai.correction.parameter_evaluator import score_parameter
from yoga_ai.correction.scoring import overall_score, verdict
from yoga_ai.poses.pose_registry import ParameterDef
from yoga_ai.types import ParameterScore, PoseFeatures


def _feat(**kwargs):
    conf = {k: 1.0 for k in kwargs}
    return PoseFeatures(values=kwargs, confidences=conf, scales={})


def test_in_range_high_score():
    spec = ParameterDef(
        name="front_knee_angle",
        type="angle",
        measurement="left_knee_angle",
        target=90,
        min=80,
        max=105,
        correction={"too_low": "too bent", "too_high": "too straight"},
    )
    s = score_parameter(spec, _feat(left_knee_angle=90))
    assert s.status == "ok"
    assert s.score >= 95
    assert s.correction is None


def test_too_high_direction_aware():
    spec = ParameterDef(
        name="front_knee_angle",
        type="angle",
        measurement="left_knee_angle",
        target=90,
        min=80,
        max=105,
        correction={"too_low": "too bent", "too_high": "too straight"},
    )
    s = score_parameter(spec, _feat(left_knee_angle=125))
    assert s.status == "too_high"
    assert "straight" in s.correction


def test_too_low_direction_aware():
    spec = ParameterDef(
        name="front_knee_angle",
        type="angle",
        measurement="left_knee_angle",
        target=90,
        min=80,
        max=105,
        correction={"too_low": "too bent", "too_high": "too straight"},
    )
    s = score_parameter(spec, _feat(left_knee_angle=70))
    assert s.status == "too_low"
    assert "bent" in s.correction


def test_low_confidence_no_false_error():
    spec = ParameterDef(
        name="front_knee_angle",
        type="angle",
        measurement="left_knee_angle",
        target=90,
        min=80,
        max=105,
        confidence_threshold=0.5,
        correction={"too_low": "x", "too_high": "y"},
    )
    feat = PoseFeatures(values={"left_knee_angle": 10}, confidences={"left_knee_angle": 0.1}, scales={})
    s = score_parameter(spec, feat)
    assert s.status == "unavailable"
    assert "Unable to evaluate" in s.correction


def test_overall_weighted():
    a = ParameterScore("a", 90, 90, 80, 100, 100, "ok", "none", None, weight=2)
    b = ParameterScore("b", 0, 90, 80, 100, 50, "too_low", "mild", "fix", weight=1)
    assert overall_score([a, b]) == pytest.approx(250 / 3)


def test_verdict_d_suppressed():
    assert verdict(99, 0, 0, 5, "D") == "UNABLE TO EVALUATE"
