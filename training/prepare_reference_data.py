#!/usr/bin/env python
"""Pipeline B: images/videos of *correct* form → landmark+feature JSON with quality weights.

Does not treat Yoga-82 as correct-form ground truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from yoga_ai.geometry.features import GeometryEngine
from yoga_ai.pose.landmark_processor import landmark_to_list, mean_visibility, select_primary
from yoga_ai.pose.pose_estimator import PoseEstimator
from yoga_ai.types import Landmark, PersonPose
from training._common import ROOT, iter_images

QUALITY_WEIGHT = {
    "expert_verified": 1.0,
    "high_quality_public": 0.7,
    "unverified": 0.3,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="Root with subfolders named by pose_id")
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "reference")
    ap.add_argument("--rating", default="unverified", choices=sorted(QUALITY_WEIGHT))
    ap.add_argument("--source", default="local")
    ap.add_argument("--license", default="unknown_verify_before_commercial_use")
    ap.add_argument("--landmarker", type=Path, default=None)
    ap.add_argument("--view", default="unknown")
    args = ap.parse_args()

    est = PoseEstimator(model_path=args.landmarker, video_mode=False)
    engine = GeometryEngine()
    est.open()
    n = 0
    try:
        for img_path in iter_images(args.input):
            pose_id = img_path.parent.name
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            person = select_primary(est.detect_bgr(frame, 0))
            if person is None:
                continue
            feat = engine.extract(person)
            dest_dir = args.out / pose_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            sample_id = f"sample_{n:04d}"
            payload = {
                "pose_id": pose_id,
                "source_file": str(img_path),
                "source": args.source,
                "license": args.license,
                "camera_view": args.view,
                "person_id": None,
                "quality": {
                    "weight": QUALITY_WEIGHT[args.rating],
                    "rating": args.rating,
                    "notes": "Bootstrap sample. Re-rate with an expert before production.",
                },
                "landmarks_image": landmark_to_list(person, False),
                "landmarks_world": landmark_to_list(person, True),
                "features": feat.values,
                "joint_angles": {k: feat.values[k] for k in feat.values if k.endswith("_angle") or "knee" in k or "elbow" in k or "hip_angle" in k or "shoulder_angle" in k or "ankle_angle" in k},
                "segment_orientations": {k: v for k, v in feat.values.items() if "elev" in k or "dev" in k},
                "normalized_distances": {k: v for k, v in feat.values.items() if "over_" in k},
                "symmetry": {k: v for k, v in feat.values.items() if "symmetry" in k},
                "confidences": feat.confidences,
                "scales": feat.scales,
            }
            (dest_dir / f"{sample_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            n += 1
    finally:
        est.close()
    print(f"Wrote {n} reference samples under {args.out}")


if __name__ == "__main__":
    main()
