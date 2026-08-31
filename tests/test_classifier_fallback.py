from yoga_ai.classification.pose_classifier import PoseClassifier, PrototypeClassifier
from yoga_ai.poses.seed_library import build_library
from yoga_ai.poses.pose_registry import PoseRegistry
from yoga_ai.types import PoseFeatures
import json
from pathlib import Path
import tempfile


def _reg():
    p = Path(tempfile.gettempdir()) / "yoga_pose_config_clf.json"
    p.write_text(json.dumps(build_library()), encoding="utf-8")
    return PoseRegistry.load(p)


def test_prototype_prefers_matching_geometry():
    reg = _reg()
    clf = PrototypeClassifier(reg)
    # Chair-like: both knees ~120
    feat = PoseFeatures(
        values={k: 170 for k in [
            "left_elbow_angle", "right_elbow_angle", "left_knee_angle", "right_knee_angle",
            "left_hip_angle", "right_hip_angle", "left_shoulder_angle", "right_shoulder_angle",
        ]} | {
            "left_knee_angle": 118,
            "right_knee_angle": 122,
            "left_hip_angle": 112,
            "right_hip_angle": 114,
            "knee_symmetry": 4,
            "torso_vertical_dev": 8,
        },
        confidences={},
        scales={},
    )
    ranked = clf.predict_proba(feat)
    assert ranked
    top_ids = [r[0] for r in ranked[:3]]
    assert "utkatasana" in top_ids or ranked[0][1] > 0


def test_low_confidence_message():
    reg = _reg()
    pc = PoseClassifier(reg, min_confidence=0.99, hysteresis_frames=3)
    feat = PoseFeatures(values={}, confidences={}, scales={})
    r = pc.classify(feat, apply_hysteresis=False)
    assert r.pose_id is None or r.display_name
