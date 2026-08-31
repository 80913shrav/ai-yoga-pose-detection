"""Generic correction engine: features + pose config → errors, messages, form score.

Does not live in the camera loop as pose-specific if/else.
"""

from __future__ import annotations

from yoga_ai.correction.parameter_evaluator import score_parameter
from yoga_ai.correction.scoring import overall_score, verdict
from yoga_ai.poses.pose_registry import PoseDef, PoseRegistry
from yoga_ai.types import FormResult, PoseFeatures

VIEW_HINTS = {
    "C": "This pose is only partially reliable from a single RGB camera. A side view usually improves evaluation.",
    "D": "This pose is not reliably evaluable from a single RGB camera. Form scores are suppressed.",
}


class CorrectionEngine:
    def __init__(self, registry: PoseRegistry, good_threshold: float = 85.0) -> None:
        self.registry = registry
        self.good_threshold = good_threshold

    def evaluate(self, pose_id: str | None, features: PoseFeatures | None) -> FormResult | None:
        if not pose_id:
            return None
        pose = self.registry.get(pose_id)
        if pose is None:
            return FormResult(
                pose_id=pose_id,
                display_name=pose_id,
                overall_score=None,
                parameters=[],
                errors=[],
                corrections=["No form configuration is registered for this pose."],
                verdict="UNKNOWN POSE",
                evaluability="D",
            )
        if features is None:
            return FormResult(
                pose_id=pose.pose_id,
                display_name=pose.display_name,
                overall_score=None,
                parameters=[],
                errors=[],
                corrections=["No skeletal features available."],
                verdict="UNABLE TO EVALUATE",
                evaluability=pose.evaluability,
            )

        scores = [score_parameter(spec, features) for spec in pose.parameters.values()]
        errors = [
            f"{s.name}: {s.status}"
            for s in scores
            if s.status in ("too_low", "too_high")
        ]
        # Rank corrections: severe first, skip unavailable unless they dominate.
        actionable = [s for s in scores if s.correction and s.status in ("too_low", "too_high")]
        rank = {"severe": 0, "moderate": 1, "mild": 2, "none": 3, "unavailable": 4}
        actionable.sort(key=lambda s: (rank.get(s.severity, 9), -s.weight))
        corrections = [s.correction for s in actionable if s.correction][:4]

        unavailable = [s for s in scores if s.status == "unavailable"]
        if unavailable and not corrections:
            corrections = [unavailable[0].correction] if unavailable[0].correction else []

        notes = []
        if pose.evaluability in VIEW_HINTS:
            notes.append(VIEW_HINTS[pose.evaluability])
        if pose.evaluability == "C" and pose.view_requirements.get("turn_prompt"):
            notes.append(str(pose.view_requirements["turn_prompt"]))

        score = overall_score(scores)
        if pose.evaluability == "D":
            score = None
            corrections = [
                "Lotus-like binds and similar poses cannot be graded honestly from one RGB camera."
            ] + corrections
            notes.append("Form score withheld (evaluability D).")

        v = verdict(score, len(errors), len(unavailable), len(scores), pose.evaluability)
        return FormResult(
            pose_id=pose.pose_id,
            display_name=pose.display_name,
            overall_score=score,
            parameters=scores,
            errors=errors,
            corrections=corrections,
            verdict=v,
            evaluability=pose.evaluability,
            notes=notes,
        )
