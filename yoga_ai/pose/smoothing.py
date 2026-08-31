"""One-Euro style + EMA smoothing for landmarks and scalar features."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from yoga_ai.types import Landmark, PersonPose, PoseFeatures


@dataclass
class _ScalarFilter:
    min_cutoff: float = 1.0
    beta: float = 0.007
    dcutoff: float = 1.0
    x_prev: float | None = None
    dx_prev: float = 0.0
    t_prev: float | None = None

    def _alpha(self, cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def apply(self, x: float, t: float) -> float:
        if not np.isfinite(x):
            return x
        if self.x_prev is None or self.t_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(1e-3, t - self.t_prev)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.dcutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return float(x_hat)


class LandmarkSmoother:
    """Smooth image (and optional world) landmarks independently per axis."""

    def __init__(self, n_landmarks: int = 33) -> None:
        self.n = n_landmarks
        self._img = [[_ScalarFilter() for _ in range(3)] for _ in range(n_landmarks)]
        self._world = [[_ScalarFilter() for _ in range(3)] for _ in range(n_landmarks)]
        self._vis = [_ScalarFilter(min_cutoff=0.5, beta=0.0) for _ in range(n_landmarks)]

    def reset(self) -> None:
        self.__init__(self.n)

    def apply(self, person: PersonPose) -> PersonPose:
        t = person.timestamp_ms / 1000.0
        img = []
        for i, lm in enumerate(person.landmarks_image):
            x = self._img[i][0].apply(lm.x, t)
            y = self._img[i][1].apply(lm.y, t)
            z = self._img[i][2].apply(lm.z, t)
            v = self._vis[i].apply(lm.visibility, t)
            img.append(Landmark(x, y, z, visibility=v, presence=lm.presence))
        world = None
        if person.landmarks_world:
            world = []
            for i, lm in enumerate(person.landmarks_world):
                x = self._world[i][0].apply(lm.x, t)
                y = self._world[i][1].apply(lm.y, t)
                z = self._world[i][2].apply(lm.z, t)
                world.append(Landmark(x, y, z, visibility=lm.visibility, presence=lm.presence))
        return PersonPose(
            landmarks_image=img,
            landmarks_world=world,
            timestamp_ms=person.timestamp_ms,
            source_width=person.source_width,
            source_height=person.source_height,
        )


class FeatureSmoother:
    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = alpha
        self._prev: dict[str, float] = {}

    def reset(self) -> None:
        self._prev = {}

    def apply(self, features: PoseFeatures) -> PoseFeatures:
        out = {}
        for k, v in features.values.items():
            if not np.isfinite(v):
                out[k] = v
                continue
            if k not in self._prev:
                out[k] = v
            else:
                out[k] = self.alpha * v + (1.0 - self.alpha) * self._prev[k]
            self._prev[k] = out[k]
        return PoseFeatures(
            values=out,
            confidences=features.confidences,
            scales=features.scales,
            used_world=features.used_world,
        )


@dataclass
class ClassificationHysteresis:
    """Require consecutive agreeing predictions before switching pose id."""

    min_hold_frames: int = 8
    min_confidence: float = 0.55
    _current: str | None = None
    _candidate: str | None = None
    _count: int = 0
    _conf_ema: float = 0.0

    def update(self, pose_id: str | None, confidence: float) -> tuple[str | None, float, bool]:
        if pose_id is None or confidence < self.min_confidence:
            self._candidate = None
            self._count = 0
            self._conf_ema = 0.85 * self._conf_ema
            return self._current, self._conf_ema, False

        if self._current is None:
            # Unknown → first confident pose: adopt immediately. Hysteresis applies to switches.
            self._current = pose_id
            self._candidate = pose_id
            self._count = 0
            self._conf_ema = confidence
            return self._current, self._conf_ema, True

        if pose_id == self._current:
            self._candidate = pose_id
            self._count = 0
            self._conf_ema = 0.3 * confidence + 0.7 * self._conf_ema if self._conf_ema else confidence
            return self._current, self._conf_ema, True

        if pose_id == self._candidate:
            self._count += 1
        else:
            self._candidate = pose_id
            self._count = 1

        if self._count >= self.min_hold_frames:
            self._current = pose_id
            self._count = 0
            self._conf_ema = confidence
            return self._current, self._conf_ema, True

        return self._current, self._conf_ema, False
