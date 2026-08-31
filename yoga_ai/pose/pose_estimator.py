"""MediaPipe Pose Landmarker (Tasks API) — not the deprecated mp.solutions API."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from yoga_ai.pose.landmarks import POSE_LANDMARKER_URLS
from yoga_ai.pose.landmark_processor import select_primary
from yoga_ai.types import Landmark, PersonPose

# VIDEO mode keeps tracking between frames; timestamp must be monotonically increasing.
_DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "pose_landmarker_full.task"
_LITE_MODEL = Path(__file__).resolve().parents[2] / "models" / "pose_landmarker_lite.task"


def resolve_model_path(explicit: str | Path | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Pose Landmarker model not found: {p}")
        return p
    for candidate in (_DEFAULT_MODEL, _LITE_MODEL):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Pose Landmarker .task file is missing. Run:\n"
        "  python scripts/download_pose_landmarker.py --variant lite\n"
        f"Official URLs: {POSE_LANDMARKER_URLS}"
    )


def _mp_landmark_to_ours(lm) -> Landmark:
    vis = float(getattr(lm, "visibility", 1.0) or 0.0)
    pres = float(getattr(lm, "presence", 1.0) or 0.0)
    return Landmark(float(lm.x), float(lm.y), float(lm.z), visibility=vis, presence=pres)


class PoseEstimator:
    """Wraps mediapipe.tasks.vision.PoseLandmarker.

    Use RunningMode.VIDEO for webcam (timestamp_ms required).
    Use RunningMode.IMAGE for dataset pipelines.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        num_poses: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        video_mode: bool = True,
    ) -> None:
        self.model_path = resolve_model_path(model_path)
        self.num_poses = num_poses
        self.min_detection_confidence = min_detection_confidence
        self.min_presence_confidence = min_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.video_mode = video_mode
        self._landmarker = None
        self._mp = None
        self._last_ts = -1

    def open(self) -> None:
        import mediapipe as mp

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        mode = VisionRunningMode.VIDEO if self.video_mode else VisionRunningMode.IMAGE
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mode,
            num_poses=self.num_poses,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._mp = mp
        self._last_ts = -1

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "PoseEstimator":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _parse_result(self, result, width: int, height: int, timestamp_ms: int) -> list[PersonPose]:
        people: list[PersonPose] = []
        if result is None or not result.pose_landmarks:
            return people
        n = len(result.pose_landmarks)
        worlds = result.pose_world_landmarks if result.pose_world_landmarks else [None] * n
        for i in range(n):
            img_lms = [_mp_landmark_to_ours(lm) for lm in result.pose_landmarks[i]]
            world_lms = None
            if worlds[i] is not None:
                world_lms = [_mp_landmark_to_ours(lm) for lm in worlds[i]]
                # World landmarks often omit visibility; copy from image.
                for a, b in zip(world_lms, img_lms):
                    a.visibility = b.visibility
                    a.presence = b.presence
            people.append(
                PersonPose(
                    landmarks_image=img_lms,
                    landmarks_world=world_lms,
                    timestamp_ms=timestamp_ms,
                    source_width=width,
                    source_height=height,
                )
            )
        return people

    def detect_bgr(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> list[PersonPose]:
        if self._landmarker is None or self._mp is None:
            raise RuntimeError("PoseEstimator.open() was not called")
        rgb = frame_bgr[:, :, ::-1].copy()
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        h, w = frame_bgr.shape[:2]
        if self.video_mode:
            if timestamp_ms is None:
                raise ValueError("timestamp_ms is required in video mode")
            ts = int(timestamp_ms)
            if ts <= self._last_ts:
                ts = self._last_ts + 1
            self._last_ts = ts
            result = self._landmarker.detect_for_video(mp_image, ts)
            return self._parse_result(result, w, h, ts)
        result = self._landmarker.detect(mp_image)
        return self._parse_result(result, w, h, timestamp_ms or 0)

    def detect_primary_bgr(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> PersonPose | None:
        return select_primary(self.detect_bgr(frame_bgr, timestamp_ms))
