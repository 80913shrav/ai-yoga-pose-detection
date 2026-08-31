"""Webcam entry point: python -m yoga_ai  OR  python main.py"""

from __future__ import annotations

import argparse
import sys

import cv2

from yoga_ai import MATURITY, __version__
from yoga_ai.camera.camera_manager import CameraManager
from yoga_ai.runtime.engine import InferenceEngine
from yoga_ai.ui.overlay import render


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time yoga pose identification and geometric form feedback")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--landmarker", default=None, help="Path to pose_landmarker_*.task")
    p.add_argument("--classifier", default=None, help="Path to pose_classifier.joblib (optional)")
    p.add_argument("--no-window", action="store_true", help="Process one frame from --image and exit")
    p.add_argument("--image", default=None, help="Still image path (IMAGE mode)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"yoga-ai {__version__} maturity={MATURITY}")
    print("Not medical advice. Form scores compare geometry to reference ranges.")

    if args.image:
        import numpy as np

        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Could not read image: {args.image}", file=sys.stderr)
            return 2
        engine = InferenceEngine.create(model_path=args.landmarker, classifier_path=args.classifier, video_mode=False)
        engine.open()
        try:
            result = engine.process_frame(frame, timestamp_ms=0)
            vis = render(frame, result)
            print(result.classification.display_name, result.classification.confidence)
            if result.form:
                print(result.form.verdict, result.form.overall_score, result.form.corrections)
            if not args.no_window:
                cv2.imshow("yoga-ai", vis)
                cv2.waitKey(0)
        finally:
            engine.close()
            cv2.destroyAllWindows()
        return 0

    engine = InferenceEngine.create(model_path=args.landmarker, classifier_path=args.classifier, video_mode=True)
    engine.open()
    cam = CameraManager(index=args.camera, width=args.width, height=args.height)
    try:
        cam.open()
        while True:
            frame, ts = cam.read()
            result = engine.process_frame(frame, timestamp_ms=ts)
            vis = render(frame, result)
            cv2.imshow("yoga-ai  (q quit)", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cam.close()
        engine.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
