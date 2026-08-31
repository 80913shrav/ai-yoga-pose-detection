"""Multi-class pose identity from skeletal features — not an RGB CNN.

If models/pose_classifier.joblib is absent, a prototype matcher uses pose-config
targets so the live app still runs. That fallback is NOT a trained Yoga-82 model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from yoga_ai.classification.feature_scaler import transform as scale_transform
from yoga_ai.classification.model_loader import DEFAULT_MODEL_PATH, load_bundle
from yoga_ai.geometry.features import FEATURE_KEYS, classifier_vector
from yoga_ai.pose.smoothing import ClassificationHysteresis
from yoga_ai.poses.pose_registry import PoseRegistry
from yoga_ai.types import ClassificationResult, PoseFeatures


class BaseClassifier(Protocol):
    def predict_proba(self, features: PoseFeatures) -> list[tuple[str, float]]:
        ...


class PrototypeClassifier:
    """Nearest pose by normalized L1 distance on configured target measurements."""

    def __init__(self, registry: PoseRegistry) -> None:
        self.registry = registry
        self._prototypes: dict[str, dict[str, float]] = {}
        for pid, pose in registry.poses.items():
            proto = {}
            for spec in pose.parameters.values():
                if spec.target is not None and spec.measurement in FEATURE_KEYS:
                    proto[spec.measurement] = float(spec.target)
            # Always include a few global keys from the pose if present in FEATURE_KEYS
            if proto:
                self._prototypes[pid] = proto

    def predict_proba(self, features: PoseFeatures) -> list[tuple[str, float]]:
        scores: list[tuple[str, float]] = []
        for pid, proto in self._prototypes.items():
            num = 0.0
            den = 0.0
            for k, tgt in proto.items():
                v = features.get(k)
                if not np.isfinite(v):
                    continue
                # Scale angle-like vs ratio-like
                scale = 40.0 if abs(tgt) > 5 else 0.4
                err = abs(v - tgt) / scale
                num += max(0.0, 1.0 - err)
                den += 1.0
            if den < 2:
                continue
            scores.append((pid, num / den))
        scores.sort(key=lambda t: t[1], reverse=True)
        return scores


class SklearnClassifier:
    def __init__(self, bundle: dict) -> None:
        self.model = bundle["model"]
        self.scaler = bundle.get("scaler")
        self.classes = list(bundle["classes"])
        self.feature_keys = list(bundle.get("feature_keys", FEATURE_KEYS))
        self.name = bundle.get("model_name", type(self.model).__name__)

    def predict_proba(self, features: PoseFeatures) -> list[tuple[str, float]]:
        vec = np.array(
            [features.get(k) if np.isfinite(features.get(k)) else 0.0 for k in self.feature_keys],
            dtype=np.float32,
        )
        x = vec.reshape(1, -1)
        if self.scaler is not None:
            x = scale_transform(self.scaler, x)
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(x)[0]
            clf = self.model.named_steps["clf"] if hasattr(self.model, "named_steps") else self.model
            raw_classes = list(getattr(clf, "classes_", self.classes))
            names = self.classes
            if len(raw_classes) == len(names) and not isinstance(raw_classes[0], str):
                pairs = list(zip(names, [float(p) for p in proba]))
            else:
                pairs = [(str(c), float(p)) for c, p in zip(raw_classes, proba)]
        else:
            pred = self.model.predict(x)[0]
            pred_name = self.classes[int(pred)] if not isinstance(pred, str) else str(pred)
            pairs = [(pred_name, 1.0)]
        pairs.sort(key=lambda t: t[1], reverse=True)
        return pairs


class PoseClassifier:
    def __init__(
        self,
        registry: PoseRegistry,
        model_path: Path | None = None,
        min_confidence: float = 0.45,
        hysteresis_frames: int = 8,
    ) -> None:
        self.registry = registry
        self.min_confidence = min_confidence
        self.hysteresis = ClassificationHysteresis(
            min_hold_frames=hysteresis_frames, min_confidence=min_confidence
        )
        bundle = load_bundle(model_path or DEFAULT_MODEL_PATH)
        if bundle is not None:
            self.impl: BaseClassifier = SklearnClassifier(bundle)
            self.backend = "sklearn"
            self.model_name = getattr(self.impl, "name", "sklearn")
        else:
            self.impl = PrototypeClassifier(registry)
            self.backend = "prototype_fallback"
            self.model_name = "prototype_from_pose_config"

    def classify(self, features: PoseFeatures | None, apply_hysteresis: bool = True) -> ClassificationResult:
        if features is None:
            return ClassificationResult(
                pose_id=None,
                display_name="No person",
                confidence=0.0,
                reason="No skeletal features.",
                stable=False,
            )
        ranked = self.impl.predict_proba(features)
        if not ranked:
            return ClassificationResult(
                pose_id=None,
                display_name="Pose not confidently identified",
                confidence=0.0,
                reason="Classifier returned no scores.",
                stable=False,
            )
        pose_id, raw_conf = ranked[0]
        pose = self.registry.get(pose_id)
        thresh = pose.classification_threshold if pose else self.min_confidence
        if raw_conf < thresh:
            chosen, ema, stable = (None, raw_conf, False)
            if apply_hysteresis:
                chosen, ema, stable = self.hysteresis.update(None, raw_conf)
            return ClassificationResult(
                pose_id=chosen,
                display_name=self.registry.get(chosen).display_name if chosen and self.registry.get(chosen) else "Pose not confidently identified",
                confidence=float(ema if apply_hysteresis else raw_conf),
                top_k=ranked[:3],
                reason="Below classification confidence threshold.",
                stable=stable,
            )

        if apply_hysteresis:
            chosen, ema, stable = self.hysteresis.update(pose_id, raw_conf)
        else:
            chosen, ema, stable = pose_id, raw_conf, True

        display = "Pose not confidently identified"
        if chosen and self.registry.get(chosen):
            display = self.registry.get(chosen).display_name
        return ClassificationResult(
            pose_id=chosen,
            display_name=display,
            confidence=float(ema),
            top_k=ranked[:5],
            reason=f"backend={self.backend}",
            stable=stable,
        )
