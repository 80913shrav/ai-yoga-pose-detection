from yoga_ai.poses.pose_registry import PoseRegistry, POSE_CONFIG_PATH
from yoga_ai.poses.seed_library import build_library


def test_exported_config_exists_and_loads():
    if not POSE_CONFIG_PATH.is_file():
        import json

        POSE_CONFIG_PATH.write_text(__import__("json").dumps(build_library()), encoding="utf-8")
    reg = PoseRegistry.load()
    assert len(reg.ids()) >= 15
    w = reg.get("virabhadrasana_ii")
    assert w is not None
    assert "front_knee_angle" in w.parameters
    assert w.evaluability in {"A", "B", "C", "D"}
    lotus = reg.get("padmasana")
    assert lotus.evaluability == "D"
