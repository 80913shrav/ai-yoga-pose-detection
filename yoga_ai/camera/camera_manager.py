"""OpenCV webcam capture. Swap this class later for other RGB sources."""

from __future__ import annotations

import time

import cv2
import numpy as np


class CameraManager:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.cap: cv2.VideoCapture | None = None
        self._t0 = time.perf_counter()

    def open(self) -> None:
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW) if _is_windows() else cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap = cap
        self._t0 = time.perf_counter()

    def read(self) -> tuple[np.ndarray, int]:
        if self.cap is None:
            raise RuntimeError("Camera is not open")
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera frame grab failed")
        timestamp_ms = int((time.perf_counter() - self._t0) * 1000)
        return frame, timestamp_ms

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "CameraManager":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _is_windows() -> bool:
    import sys

    return sys.platform.startswith("win")
