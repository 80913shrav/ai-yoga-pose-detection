#!/usr/bin/env python
"""Pipeline B: statistical reference distributions → reference_parameters.json

Never treat auto ranges as anatomical truth. Overlay is opt-in via expert_adjusted=false.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import numpy as np

from yoga_ai.geometry.features import measurement_fn
from yoga_ai.poses.pose_registry import PoseRegistry
from yoga_ai.types import PoseFeatures
from training._common import ROOT, weighted_percentile, write_json


def load_samples(root: Path) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    for p in root.glob("*/*.json"):
        if p.name == "schema.json":
            continue
        row = json.loads(p.read_text(encoding="utf-8"))
        by[row.get("pose_id") or p.parent.name].append(row)
    return by


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, default=ROOT / "datasets" / "reference")
    ap.add_argument("--out", type=Path, default=ROOT / "yoga_ai" / "poses" / "reference_parameters.json")
    args = ap.parse_args()

    registry = PoseRegistry.load()
    samples = load_samples(args.reference)
    poses_out = {}
    for pose_id, pose in registry.poses.items():
        rows = samples.get(pose_id, [])
        params_out = {}
        for pname, spec in pose.parameters.items():
            vals, wts = [], []
            for row in rows:
                feat = PoseFeatures(
                    values=row.get("features") or {},
                    confidences=row.get("confidences") or {},
                    scales=row.get("scales") or {},
                )
                v = measurement_fn(spec.measurement)(feat)
                if not np.isfinite(v):
                    continue
                w = float((row.get("quality") or {}).get("weight", 0.3))
                vals.append(v)
                wts.append(w)
            if len(vals) < 3:
                params_out[pname] = {
                    "sample_count": len(vals),
                    "status": "insufficient_samples",
                    "note": "Keep expert-seeded min/max until n>=3 high-quality samples exist.",
                }
                continue
            arr = np.asarray(vals, dtype=np.float64)
            ww = np.asarray(wts, dtype=np.float64)
            params_out[pname] = {
                "sample_count": int(len(arr)),
                "mean": float(np.average(arr, weights=ww)),
                "median": weighted_percentile(arr, ww, 50),
                "std": float(np.sqrt(np.average((arr - np.average(arr, weights=ww)) ** 2, weights=ww))),
                "p10": weighted_percentile(arr, ww, 10),
                "p90": weighted_percentile(arr, ww, 90),
                "iqr": weighted_percentile(arr, ww, 75) - weighted_percentile(arr, ww, 25),
                "quality_weight_sum": float(ww.sum()),
                "generated_date": str(date.today()),
                "version": "0.1.0",
                "source": "auto_reference",
                "warning": "Statistical range is not anatomical truth. Expert review required.",
            }
        poses_out[pose_id] = {"n_samples": len(rows), "parameters": params_out}

    payload = {
        "version": "0.1.0",
        "generated_date": str(date.today()),
        "maturity": "prototype",
        "usage": "Loaded by PoseRegistry.merge_reference_parameters(). Expert-adjusted configs keep their min/max.",
        "poses": poses_out,
    }
    write_json(args.out, payload)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
