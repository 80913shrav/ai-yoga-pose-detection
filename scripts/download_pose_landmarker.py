#!/usr/bin/env python
"""Download official MediaPipe Pose Landmarker .task (Apache 2.0). Does not download Yoga-82."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from yoga_ai.pose.landmarks import POSE_LANDMARKER_LICENSE, POSE_LANDMARKER_URLS

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=sorted(POSE_LANDMARKER_URLS), default="lite")
    args = p.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    url = POSE_LANDMARKER_URLS[args.variant]
    dest = MODELS / f"pose_landmarker_{args.variant}.task"
    print(POSE_LANDMARKER_LICENSE)
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"Saved {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
