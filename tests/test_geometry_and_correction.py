from yoga_ai.correction.correction_engine import CorrectionEngine
from yoga_ai.geometry.features import GeometryEngine
from yoga_ai.pose.landmarks import LM
from yoga_ai.poses.pose_registry import PoseRegistry
from yoga_ai.types import Landmark, PersonPose, PoseFeatures


def _lm(x, y, v=1.0):
    return Landmark(x, y, 0.0, visibility=v, presence=v)


def standing_person() -> PersonPose:
    """Rough front-view standing skeleton in normalized coords."""
    lms = [_lm(0.5, 0.5) for _ in range(33)]
    lms[LM.NOSE] = _lm(0.50, 0.12)
    lms[LM.LEFT_EAR] = _lm(0.54, 0.14)
    lms[LM.RIGHT_EAR] = _lm(0.46, 0.14)
    lms[LM.LEFT_SHOULDER] = _lm(0.62, 0.28)
    lms[LM.RIGHT_SHOULDER] = _lm(0.38, 0.28)
    lms[LM.LEFT_ELBOW] = _lm(0.66, 0.42)
    lms[LM.RIGHT_ELBOW] = _lm(0.34, 0.42)
    lms[LM.LEFT_WRIST] = _lm(0.66, 0.56)
    lms[LM.RIGHT_WRIST] = _lm(0.34, 0.56)
    lms[LM.LEFT_HIP] = _lm(0.58, 0.52)
    lms[LM.RIGHT_HIP] = _lm(0.42, 0.52)
    lms[LM.LEFT_KNEE] = _lm(0.58, 0.72)
    lms[LM.RIGHT_KNEE] = _lm(0.42, 0.72)
    lms[LM.LEFT_ANKLE] = _lm(0.58, 0.92)
    lms[LM.RIGHT_ANKLE] = _lm(0.42, 0.92)
    lms[LM.LEFT_FOOT_INDEX] = _lm(0.60, 0.96)
    lms[LM.RIGHT_FOOT_INDEX] = _lm(0.40, 0.96)
    return PersonPose(landmarks_image=lms, source_width=640, source_height=480)


def test_geometry_scale_invariance_angles():
    p = standing_person()
    g = GeometryEngine(prefer_world=False)
    f1 = g.extract(p)
    # camera closer: scale around hip center
    lms2 = []
    for lm in p.landmarks_image:
        lms2.append(type(lm)(0.5 + (lm.x - 0.5) * 1.8, 0.5 + (lm.y - 0.5) * 1.8, 0.0, lm.visibility, lm.presence))
    p2 = PersonPose(landmarks_image=lms2, source_width=640, source_height=480)
    f2 = g.extract(p2)
    assert abs(f1.get("left_knee_angle") - f2.get("left_knee_angle")) < 1.0
    assert abs(f1.get("wrist_to_wrist_over_shoulder") - f2.get("wrist_to_wrist_over_shoulder")) < 0.05


def test_registry_loads_after_export(tmp_path, monkeypatch):
    from yoga_ai.poses.seed_library import build_library
    import json
    from yoga_ai.poses import pose_registry as pr

    cfg = tmp_path / "pose_config.json"
    cfg.write_text(json.dumps(build_library()), encoding="utf-8")
    reg = PoseRegistry.load(cfg)
    assert "virabhadrasana_ii" in reg.poses
    assert "tadasana" in reg.poses
    assert len(reg.poses) >= 15


def test_correction_engine_warrior_bent_vs_straight():
    from yoga_ai.poses.seed_library import build_library
    import json
    from pathlib import Path
    import tempfile

    data = build_library()
    # Use in-memory via temp file
    p = Path(tempfile.gettempdir()) / "yoga_pose_config_test.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    reg = PoseRegistry.load(p)
    eng = CorrectionEngine(reg)
    feat = PoseFeatures(
        values={
            "left_knee_angle": 90,
            "right_knee_angle": 175,
            "left_elbow_angle": 170,
            "right_elbow_angle": 170,
            "wrist_height_symmetry": 0.05,
            "torso_vertical_dev": 5,
            "shoulder_line_horizontal_dev": 4,
            "ankle_to_ankle_over_hip": 3.0,
        },
        confidences={k: 1.0 for k in [
            "left_knee_angle", "right_knee_angle", "left_elbow_angle", "right_elbow_angle",
            "wrist_height_symmetry", "torso_vertical_dev", "shoulder_line_horizontal_dev",
            "ankle_to_ankle_over_hip",
        ]},
        scales={},
    )
    form = eng.evaluate("virabhadrasana_ii", feat)
    assert form is not None
    assert form.overall_score is not None
    assert form.overall_score > 80
    feat2 = PoseFeatures(values={**feat.values, "left_knee_angle": 130, "right_knee_angle": 175}, confidences=feat.confidences, scales={})
    form2 = eng.evaluate("virabhadrasana_ii", feat2)
    assert any("straight" in (c or "").lower() or "bend" in (c or "").lower() for c in form2.corrections)
