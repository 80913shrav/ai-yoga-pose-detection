#!/usr/bin/env python
"""Landmark JSONL → geometric feature rows for classification (A) or reference (B)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

from yoga_ai.geometry.features import FEATURE_KEYS, GeometryEngine
from yoga_ai.types import Landmark, PersonPose
from training._common import ROOT


def person_from_row(row: dict) -> PersonPose:
    img = [Landmark(**{k: lm[k] for k in ("x", "y", "z", "visibility", "presence") if k in lm}) for lm in row["landmarks_image"]]
    world = None
    if row.get("landmarks_world"):
        world = [Landmark(**{k: lm[k] for k in ("x", "y", "z", "visibility", "presence") if k in lm}) for lm in row["landmarks_world"]]
    return PersonPose(
        landmarks_image=img,
        landmarks_world=world,
        source_width=row.get("width", 0),
        source_height=row.get("height", 0),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "processed" / "features.jsonl")
    args = ap.parse_args()
    engine = GeometryEngine()
    n = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.landmarks.open(encoding="utf-8") as fin, args.out.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            person = person_from_row(row)
            feat = engine.extract(person)
            out = {
                "path": row.get("path"),
                "pose_id": row.get("pose_id"),
                "person_id": row.get("person_id"),
                "split_hint": row.get("in_initial_library"),
                "feature_vector": [feat.get(k) for k in FEATURE_KEYS],
                "feature_keys": FEATURE_KEYS,
                "features": feat.values,
                "confidences": feat.confidences,
                "scales": feat.scales,
                "used_world": feat.used_world,
            }
            fout.write(json.dumps(out) + "\n")
            n += 1
    print(f"Wrote {n} feature rows to {args.out}")


if __name__ == "__main__":
    main()
