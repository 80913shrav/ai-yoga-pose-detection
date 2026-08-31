#!/usr/bin/env python
"""Run Pose Landmarker on a split JSONL and write landmark records. Pipeline A or B."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

import cv2
from tqdm import tqdm

from yoga_ai.pose.landmark_processor import core_ok, landmark_to_list, mean_visibility
from yoga_ai.pose.pose_estimator import PoseEstimator
from training._common import ROOT, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, required=True, help="JSONL from prepare_yoga82 or a folder of images")
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "processed" / "landmarks.jsonl")
    ap.add_argument("--landmarker", type=Path, default=None)
    ap.add_argument("--min-visibility", type=float, default=0.45)
    args = ap.parse_args()

    records = []
    if args.split.suffix == ".jsonl":
        for line in args.split.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    else:
        from training._common import iter_images

        for p in iter_images(args.split):
            records.append({"path": str(p), "pose_id": p.parent.name, "person_id": None})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    qc = {"total": 0, "valid": 0, "rejected": {}, "per_pose": {}}

    def bump(reason: str) -> None:
        qc["rejected"][reason] = qc["rejected"].get(reason, 0) + 1

    est = PoseEstimator(model_path=args.landmarker, video_mode=False, num_poses=2)
    est.open()
    n_out = 0
    try:
        with args.out.open("w", encoding="utf-8") as fout:
            for rec in tqdm(records, desc="landmarks"):
                qc["total"] += 1
                pose_id = rec.get("pose_id", "unknown")
                qc["per_pose"].setdefault(pose_id, {"total": 0, "valid": 0, "rejected": 0})
                qc["per_pose"][pose_id]["total"] += 1
                img = cv2.imread(rec["path"])
                if img is None:
                    bump("corrupt_image")
                    qc["per_pose"][pose_id]["rejected"] += 1
                    continue
                people = est.detect_bgr(img, timestamp_ms=0)
                if not people:
                    bump("no_person")
                    qc["per_pose"][pose_id]["rejected"] += 1
                    continue
                if len(people) > 1:
                    bump("multiple_people")
                    # still take primary rather than always reject
                from yoga_ai.pose.landmark_processor import select_primary

                person = select_primary(people)
                if person is None or not core_ok(person, args.min_visibility):
                    bump("low_core_confidence")
                    qc["per_pose"][pose_id]["rejected"] += 1
                    continue
                if mean_visibility(person) < args.min_visibility:
                    bump("low_landmark_confidence")
                    qc["per_pose"][pose_id]["rejected"] += 1
                    continue
                row = {
                    **rec,
                    "n_people": len(people),
                    "mean_visibility": mean_visibility(person),
                    "landmarks_image": landmark_to_list(person, world=False),
                    "landmarks_world": landmark_to_list(person, world=True),
                    "width": person.source_width,
                    "height": person.source_height,
                }
                fout.write(json.dumps(row) + "\n")
                n_out += 1
                qc["valid"] += 1
                qc["per_pose"][pose_id]["valid"] += 1
    finally:
        est.close()

    write_json(args.out.with_suffix(".qc.json"), qc)
    print(f"Wrote {n_out} landmark rows to {args.out}")
    print(json.dumps(qc, indent=2)[:2000])


if __name__ == "__main__":
    main()
