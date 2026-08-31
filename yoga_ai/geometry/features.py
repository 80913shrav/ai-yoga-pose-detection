"""Normalized geometric feature engine (scale-invariant joint angles, distances, symmetry)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from yoga_ai.geometry.angles import angle_at, segment_elevation_deg
from yoga_ai.geometry.distances import euclidean, midpoint, safe_ratio
from yoga_ai.geometry.orientation import (
    deviation_from_horizontal_deg,
    deviation_from_vertical_deg,
)
from yoga_ai.pose.landmarks import DEFAULT_VISIBILITY_MIN, LM
from yoga_ai.types import PersonPose, PoseFeatures

# Stable key order for classifiers / scalers. Do not reorder without retraining.
FEATURE_KEYS: list[str] = [
    "left_elbow_angle",
    "right_elbow_angle",
    "left_shoulder_angle",
    "right_shoulder_angle",
    "left_hip_angle",
    "right_hip_angle",
    "left_knee_angle",
    "right_knee_angle",
    "left_ankle_angle",
    "right_ankle_angle",
    "torso_vertical_dev",
    "spine_vertical_dev",
    "shoulder_line_horizontal_dev",
    "hip_line_horizontal_dev",
    "left_upper_arm_elev",
    "right_upper_arm_elev",
    "left_forearm_elev",
    "right_forearm_elev",
    "left_thigh_elev",
    "right_thigh_elev",
    "left_shin_elev",
    "right_shin_elev",
    "wrist_to_wrist_over_shoulder",
    "ankle_to_ankle_over_hip",
    "knee_to_knee_over_hip",
    "left_wrist_to_hip_over_torso",
    "right_wrist_to_hip_over_torso",
    "left_wrist_to_ear_over_shoulder",
    "right_wrist_to_ear_over_shoulder",
    "left_ankle_to_hip_over_torso",
    "right_ankle_to_hip_over_torso",
    "elbow_symmetry",
    "knee_symmetry",
    "shoulder_symmetry",
    "hip_symmetry",
    "wrist_height_symmetry",
]


def _conf(*vals: float) -> float:
    if not vals:
        return 0.0
    return float(min(vals))


class GeometryEngine:
    def __init__(self, min_visibility: float = DEFAULT_VISIBILITY_MIN, prefer_world: bool = True) -> None:
        self.min_visibility = min_visibility
        self.prefer_world = prefer_world

    def _pts(self, person: PersonPose, *idx: int) -> tuple[tuple[float, ...] | None, float, bool]:
        vis = _conf(*(person.visibility(i) for i in idx))
        if vis < self.min_visibility:
            return None, vis, False
        if self.prefer_world and person.landmarks_world:
            pts = [person.world_point(i) for i in idx]
            if all(p is not None for p in pts):
                return tuple(pts), vis, True  # type: ignore[return-value]
        pts = [person.image_point(i, use_z=False) for i in idx]
        return tuple(pts), vis, False  # type: ignore[return-value]

    def _angle(self, person: PersonPose, a: int, b: int, c: int) -> tuple[float, float, bool]:
        pts, vis, world = self._pts(person, a, b, c)
        if pts is None:
            return float("nan"), vis, False
        return angle_at(*pts), vis, world

    def scales(self, person: PersonPose) -> dict[str, float]:
        ls = person.image_point(LM.LEFT_SHOULDER)
        rs = person.image_point(LM.RIGHT_SHOULDER)
        lh = person.image_point(LM.LEFT_HIP)
        rh = person.image_point(LM.RIGHT_HIP)
        mid_s = midpoint(ls, rs)
        mid_h = midpoint(lh, rh)
        return {
            "shoulder_width": euclidean(ls, rs),
            "hip_width": euclidean(lh, rh),
            "torso_length": euclidean(mid_s, mid_h),
            "body_height": euclidean(
                person.image_point(LM.NOSE),
                midpoint(person.image_point(LM.LEFT_ANKLE), person.image_point(LM.RIGHT_ANKLE)),
            ),
        }

    def extract(self, person: PersonPose) -> PoseFeatures:
        values: dict[str, float] = {}
        confs: dict[str, float] = {}
        world_flags: list[bool] = []
        sc = self.scales(person)

        def put(name: str, value: float, conf: float, world: bool = False) -> None:
            values[name] = float(value) if np.isfinite(value) else float("nan")
            confs[name] = float(conf)
            world_flags.append(world)

        # Joint angles (world preferred).
        specs = {
            "left_elbow_angle": (LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST),
            "right_elbow_angle": (LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW, LM.RIGHT_WRIST),
            "left_shoulder_angle": (LM.LEFT_ELBOW, LM.LEFT_SHOULDER, LM.LEFT_HIP),
            "right_shoulder_angle": (LM.RIGHT_ELBOW, LM.RIGHT_SHOULDER, LM.RIGHT_HIP),
            "left_hip_angle": (LM.LEFT_SHOULDER, LM.LEFT_HIP, LM.LEFT_KNEE),
            "right_hip_angle": (LM.RIGHT_SHOULDER, LM.RIGHT_HIP, LM.RIGHT_KNEE),
            "left_knee_angle": (LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE),
            "right_knee_angle": (LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE),
            "left_ankle_angle": (LM.LEFT_KNEE, LM.LEFT_ANKLE, LM.LEFT_FOOT_INDEX),
            "right_ankle_angle": (LM.RIGHT_KNEE, LM.RIGHT_ANKLE, LM.RIGHT_FOOT_INDEX),
        }
        for name, tri in specs.items():
            v, c, w = self._angle(person, *tri)
            put(name, v, c, w)

        # Image-plane orientations (always 2D — world axes are not camera-aligned).
        def elev(a: int, b: int) -> tuple[float, float]:
            vis = _conf(person.visibility(a), person.visibility(b))
            if vis < self.min_visibility:
                return float("nan"), vis
            return segment_elevation_deg(person.image_point(a), person.image_point(b)), vis

        for name, a, b in (
            ("left_upper_arm_elev", LM.LEFT_SHOULDER, LM.LEFT_ELBOW),
            ("right_upper_arm_elev", LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW),
            ("left_forearm_elev", LM.LEFT_ELBOW, LM.LEFT_WRIST),
            ("right_forearm_elev", LM.RIGHT_ELBOW, LM.RIGHT_WRIST),
            ("left_thigh_elev", LM.LEFT_HIP, LM.LEFT_KNEE),
            ("right_thigh_elev", LM.RIGHT_HIP, LM.RIGHT_KNEE),
            ("left_shin_elev", LM.LEFT_KNEE, LM.LEFT_ANKLE),
            ("right_shin_elev", LM.RIGHT_KNEE, LM.RIGHT_ANKLE),
        ):
            v, c = elev(a, b)
            put(name, v, c, False)

        mid_s = midpoint(person.image_point(LM.LEFT_SHOULDER), person.image_point(LM.RIGHT_SHOULDER))
        mid_h = midpoint(person.image_point(LM.LEFT_HIP), person.image_point(LM.RIGHT_HIP))
        torso_c = _conf(
            person.visibility(LM.LEFT_SHOULDER),
            person.visibility(LM.RIGHT_SHOULDER),
            person.visibility(LM.LEFT_HIP),
            person.visibility(LM.RIGHT_HIP),
        )
        put("torso_vertical_dev", deviation_from_vertical_deg(mid_h, mid_s), torso_c)
        put(
            "spine_vertical_dev",
            deviation_from_vertical_deg(mid_h, person.image_point(LM.NOSE)),
            _conf(torso_c, person.visibility(LM.NOSE)),
        )
        put(
            "shoulder_line_horizontal_dev",
            deviation_from_horizontal_deg(
                person.image_point(LM.LEFT_SHOULDER), person.image_point(LM.RIGHT_SHOULDER)
            ),
            _conf(person.visibility(LM.LEFT_SHOULDER), person.visibility(LM.RIGHT_SHOULDER)),
        )
        put(
            "hip_line_horizontal_dev",
            deviation_from_horizontal_deg(person.image_point(LM.LEFT_HIP), person.image_point(LM.RIGHT_HIP)),
            _conf(person.visibility(LM.LEFT_HIP), person.visibility(LM.RIGHT_HIP)),
        )

        sw = sc["shoulder_width"]
        hw = sc["hip_width"]
        tl = sc["torso_length"]

        def dist_ratio(a: int, b: int, denom: float) -> tuple[float, float]:
            vis = _conf(person.visibility(a), person.visibility(b))
            if vis < self.min_visibility:
                return float("nan"), vis
            return safe_ratio(euclidean(person.image_point(a), person.image_point(b)), denom), vis

        put("wrist_to_wrist_over_shoulder", *dist_ratio(LM.LEFT_WRIST, LM.RIGHT_WRIST, sw))
        put("ankle_to_ankle_over_hip", *dist_ratio(LM.LEFT_ANKLE, LM.RIGHT_ANKLE, hw))
        put("knee_to_knee_over_hip", *dist_ratio(LM.LEFT_KNEE, LM.RIGHT_KNEE, hw))
        put("left_wrist_to_hip_over_torso", *dist_ratio(LM.LEFT_WRIST, LM.LEFT_HIP, tl))
        put("right_wrist_to_hip_over_torso", *dist_ratio(LM.RIGHT_WRIST, LM.RIGHT_HIP, tl))
        put("left_wrist_to_ear_over_shoulder", *dist_ratio(LM.LEFT_WRIST, LM.LEFT_EAR, sw))
        put("right_wrist_to_ear_over_shoulder", *dist_ratio(LM.RIGHT_WRIST, LM.RIGHT_EAR, sw))
        put("left_ankle_to_hip_over_torso", *dist_ratio(LM.LEFT_ANKLE, LM.LEFT_HIP, tl))
        put("right_ankle_to_hip_over_torso", *dist_ratio(LM.RIGHT_ANKLE, LM.RIGHT_HIP, tl))

        def sym(a: str, b: str) -> float:
            va, vb = values.get(a, float("nan")), values.get(b, float("nan"))
            if not (np.isfinite(va) and np.isfinite(vb)):
                return float("nan")
            return abs(va - vb)

        put("elbow_symmetry", sym("left_elbow_angle", "right_elbow_angle"), min(confs["left_elbow_angle"], confs["right_elbow_angle"]))
        put("knee_symmetry", sym("left_knee_angle", "right_knee_angle"), min(confs["left_knee_angle"], confs["right_knee_angle"]))
        put("shoulder_symmetry", sym("left_shoulder_angle", "right_shoulder_angle"), min(confs["left_shoulder_angle"], confs["right_shoulder_angle"]))
        put("hip_symmetry", sym("left_hip_angle", "right_hip_angle"), min(confs["left_hip_angle"], confs["right_hip_angle"]))
        lw = person.image_point(LM.LEFT_WRIST)[1]
        rw = person.image_point(LM.RIGHT_WRIST)[1]
        put(
            "wrist_height_symmetry",
            abs(lw - rw) / sw if sw > 1e-6 else float("nan"),
            _conf(person.visibility(LM.LEFT_WRIST), person.visibility(LM.RIGHT_WRIST)),
        )

        # Extra derived helpers used by pose-specific evaluators (not in classifier vector).
        values["front_back_knee_gap"] = abs(values["left_knee_angle"] - values["right_knee_angle"]) if np.isfinite(values["left_knee_angle"]) and np.isfinite(values["right_knee_angle"]) else float("nan")
        confs["front_back_knee_gap"] = min(confs["left_knee_angle"], confs["right_knee_angle"])

        return PoseFeatures(
            values=values,
            confidences=confs,
            scales=sc,
            used_world=any(world_flags) and sum(1 for f in world_flags if f) >= 6,
        )


def classifier_vector(features: PoseFeatures) -> np.ndarray:
    row = []
    for k in FEATURE_KEYS:
        v = features.get(k)
        row.append(0.0 if not np.isfinite(v) else v)
    return np.asarray(row, dtype=np.float32)


# Named measurements the pose config can reference.
def measurement_fn(name: str) -> Callable[[PoseFeatures], float]:
    def _get(feat: PoseFeatures) -> float:
        # Dynamic names like min(left_knee_angle, right_knee_angle)
        if name.startswith("min:"):
            keys = name[4:].split(",")
            vals = [feat.get(k.strip()) for k in keys]
            finite = [v for v in vals if np.isfinite(v)]
            return float(min(finite)) if finite else float("nan")
        if name.startswith("max:"):
            keys = name[4:].split(",")
            vals = [feat.get(k.strip()) for k in keys]
            finite = [v for v in vals if np.isfinite(v)]
            return float(max(finite)) if finite else float("nan")
        if name.startswith("absdiff:"):
            a, b = [k.strip() for k in name[8:].split(",", 1)]
            va, vb = feat.get(a), feat.get(b)
            if not (np.isfinite(va) and np.isfinite(vb)):
                return float("nan")
            return abs(va - vb)
        return feat.get(name)

    return _get
