"""Dump pose_config.json from the expert-seeded library."""

from __future__ import annotations

import json
from pathlib import Path

from yoga_ai.poses.seed_library import build_library

OUT = Path(__file__).resolve().parent / "pose_config.json"


def main() -> None:
    data = build_library()
    OUT.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {OUT} with {len(data['poses'])} poses")


if __name__ == "__main__":
    main()
