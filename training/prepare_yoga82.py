#!/usr/bin/env python
"""Pipeline A: validate Yoga-82 tree, map folders to pose_id, person-aware split if IDs exist.

Does not download Yoga-82. Point --input at your locally obtained copy.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from yoga_ai.poses.pose_registry import PoseRegistry
from training._common import ROOT, iter_images, write_json

IMAGE_STEM_PERSON = re.compile(r"(person|subj|subject|id)[-_]?(\d+)", re.I)


def infer_person_id(path: Path) -> str | None:
    m = IMAGE_STEM_PERSON.search(path.stem)
    if m:
        return f"person_{m.group(2)}"
    parent = path.parent.name
    if parent.lower().startswith("person"):
        return parent
    return None


def map_class_folder(name: str, registry: PoseRegistry) -> str | None:
    key = name.replace("-", " ").replace("_", " ").strip()
    hit = registry.from_yoga82(key)
    if hit:
        return hit
    slug = name.lower().replace(" ", "_").replace("-", "_")
    if slug in registry.poses:
        return slug
    for pid, pose in registry.poses.items():
        if pose.display_name.lower() == key.lower() or pose.sanskrit.lower() == key.lower():
            return pid
        if key.lower() in {x.lower() for x in pose.yoga82_labels}:
            return pid
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="Root of local Yoga-82 (or compatible) images")
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "yoga82" / "splits")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    if not args.input.is_dir():
        raise SystemExit(f"Input directory not found: {args.input}\nObtain Yoga-82 yourself; see datasets/yoga82/README.md")

    registry = PoseRegistry.load()
    rows = []
    unmapped = defaultdict(int)
    for img in iter_images(args.input):
        class_name = img.parent.name
        pose_id = map_class_folder(class_name, registry)
        if pose_id is None:
            unmapped[class_name] += 1
            pose_id = class_name.lower().replace(" ", "_")
        person = infer_person_id(img)
        rows.append(
            {
                "path": str(img.resolve()),
                "class_folder": class_name,
                "pose_id": pose_id,
                "person_id": person,
                "in_initial_library": pose_id in registry.poses,
            }
        )

    # Person-aware split when possible; else hash of parent+stem (still not random per-pixel leakage of same file).
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = r["person_id"] or hashlib.md5(r["path"].encode()).hexdigest()[:8]
        # group by (pose, person) to keep a person's samples together
        buckets[f"{r['pose_id']}::{key}"].append(r)

    train, test = [], []
    rng_mod = args.seed
    for i, (k, items) in enumerate(sorted(buckets.items())):
        dest = test if (hash(k) + rng_mod) % 100 < int(args.test_frac * 100) else train
        dest.extend(items)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("train.jsonl", train), ("test.jsonl", test), ("all.jsonl", rows)):
        with (args.out / name).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")

    report = {
        "n_images": len(rows),
        "n_train": len(train),
        "n_test": len(test),
        "unmapped_class_folders": dict(unmapped),
        "split": "person-aware when person_id inferred, else path-hash grouped",
        "warning": "Random image-level splits leak identity if the same person appears in train and test.",
    }
    write_json(args.out / "prepare_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
