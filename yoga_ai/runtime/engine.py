"""Live inference pipeline. Training code is not imported here."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from yoga_ai.classification.pose_classifier import PoseClassifier
from yoga_ai.correction.correction_engine import CorrectionEngine
from yoga_ai.geometry.features import GeometryEngine
from yoga_ai.pose.pose_estimator import PoseEstimator
from yoga_ai.pose.smoothing import FeatureSmoother, LandmarkSmoother
from yoga_ai.poses.pose_registry import PoseRegistry
from yoga_ai.types import FrameResult, PersonPose, PoseFeatures


@dataclass
class InferenceEngine:
    estimator: PoseEstimator
    geometry: GeometryEngine
    classifier: PoseClassifier
    correction: CorrectionEngine
    landmark_smoother: LandmarkSmoother
    feature_smoother: FeatureSmoother

    @classmethod
    def create(
        cls,
        *,
        model_path: str | Path | None = None,
        classifier_path: str | Path | None = None,
        num_poses: int = 1,
        video_mode: bool = True,
    ) -> "InferenceEngine":
        registry = PoseRegistry.load()
        registry.merge_reference_parameters()
        estimator = PoseEstimator(model_path=model_path, num_poses=num_poses, video_mode=video_mode)
        return cls(
            estimator=estimator,
            geometry=GeometryEngine(),
            classifier=PoseClassifier(registry, model_path=Path(classifier_path) if classifier_path else None),
            correction=CorrectionEngine(registry),
            landmark_smoother=LandmarkSmoother(),
            feature_smoother=FeatureSmoother(),
        )

    def open(self) -> None:
        self.estimator.open()

    def close(self) -> None:
        self.estimator.close()

    def process_frame(self, frame_bgr, timestamp_ms: int | None = None) -> FrameResult:
        t0 = time.perf_counter()
        people = self.estimator.detect_bgr(frame_bgr, timestamp_ms)
        person: PersonPose | None = people[0] if len(people) == 1 else None
        if person is None and people:
            from yoga_ai.pose.landmark_processor import select_primary

            person = select_primary(people)
        features: PoseFeatures | None = None
        if person is not None:
            person = self.landmark_smoother.apply(person)
            features = self.feature_smoother.apply(self.geometry.extract(person))
        cls = self.classifier.classify(features)
        form = self.correction.evaluate(cls.pose_id, features)
        fps = 1.0 / max(1e-6, time.perf_counter() - t0)
        return FrameResult(
            classification=cls,
            form=form,
            features=features,
            person=person,
            fps=fps,
            person_count=len(people),
        )
