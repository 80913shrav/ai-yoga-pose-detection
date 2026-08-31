"""Seeded pose configs. Expert-initialized ranges — replace via Pipeline B + review.

These ranges are starting points for a prototype, not validated production truth.
"""

from __future__ import annotations

from typing import Any

DISCLAIMER = (
    "Computer-vision observation of geometry relative to a reference range. "
    "Not medical advice, diagnosis, or treatment."
)


def P(
    *,
    measurement: str,
    target: float,
    min_v: float,
    max_v: float,
    weight: float = 1.0,
    ptype: str = "angle",
    unit: str = "deg",
    too_low: str,
    too_high: str,
    landmarks: list[str] | None = None,
    confidence_threshold: float = 0.5,
) -> dict[str, Any]:
    return {
        "type": ptype,
        "measurement": measurement,
        "target": target,
        "min": min_v,
        "max": max_v,
        "weight": weight,
        "unit": unit,
        "required_landmarks": landmarks or [],
        "confidence_threshold": confidence_threshold,
        "source": "expert_seeded",
        "expert_adjusted": True,
        "auto_generated": None,
        "severity": {"mild_frac": 0.15, "moderate_frac": 0.4},
        "correction": {"too_low": too_low, "too_high": too_high},
    }


def pose(
    display: str,
    sanskrit: str,
    evaluability: str,
    parameters: dict[str, Any],
    *,
    yoga82: list[str] | None = None,
    view: str = "front_or_slight_side",
    hold: float = 2.0,
    thresh: float = 0.62,
    notes: str = "",
    landmarks: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "display_name": display,
        "sanskrit": sanskrit,
        "yoga82_labels": yoga82 or [display],
        "evaluability": evaluability,
        "view_requirements": {
            "preferred": view,
            "turn_prompt": "Turn slightly so both sides of the body are visible to the camera.",
        },
        "required_landmarks": landmarks
        or [
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ],
        "parameters": parameters,
        "hold_time": hold,
        "classification_threshold": thresh,
        "notes": notes,
        "symmetry_requirements": {},
        "maturity": "prototype",
        "disclaimer": DISCLAIMER,
    }


def build_library() -> dict[str, Any]:
    poses: dict[str, Any] = {}

    poses["tadasana"] = pose(
        "Mountain",
        "Tadasana",
        "A",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=175,
                min_v=165,
                max_v=180,
                too_low="Your left knee appears more bent than the standing reference range. Straighten it slightly.",
                too_high="Your left knee appears hyperextended relative to the reference range. Soften the joint slightly.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=175,
                min_v=165,
                max_v=180,
                too_low="Your right knee appears more bent than the standing reference range. Straighten it slightly.",
                too_high="Your right knee appears hyperextended relative to the reference range. Soften the joint slightly.",
            ),
            "left_elbow_angle": P(
                measurement="left_elbow_angle",
                target=170,
                min_v=155,
                max_v=180,
                too_low="Your left arm appears more bent than the mountain-pose reference. Relax it along the side.",
                too_high="Your left elbow appears locked. Soften it slightly.",
            ),
            "right_elbow_angle": P(
                measurement="right_elbow_angle",
                target=170,
                min_v=155,
                max_v=180,
                too_low="Your right arm appears more bent than the mountain-pose reference. Relax it along the side.",
                too_high="Your right elbow appears locked. Soften it slightly.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=5,
                min_v=0,
                max_v=18,
                too_low="Torso alignment is within the upright reference.",
                too_high="Your torso appears to lean relative to the upright mountain-pose reference. Stack shoulders over hips.",
            ),
            "ankle_to_ankle_over_hip": P(
                measurement="ankle_to_ankle_over_hip",
                target=0.55,
                min_v=0.25,
                max_v=1.1,
                ptype="distance",
                unit="ratio",
                too_low="Your feet appear closer together than the mountain-pose stance reference.",
                too_high="Your feet appear wider than the mountain-pose stance reference.",
            ),
        },
        yoga82=["Tadasana", "Mountain Pose"],
        notes="Fully evaluable from a front RGB view if ankles and torso are visible.",
    )

    poses["urdhva_hastasana"] = pose(
        "Upward Salute",
        "Urdhva Hastasana",
        "A",
        {
            "left_elbow_angle": P(
                measurement="left_elbow_angle",
                target=172,
                min_v=155,
                max_v=180,
                weight=1.2,
                too_low="Your left elbow appears more bent than the raised-arms reference. Lengthen the arm.",
                too_high="Your left elbow appears locked. Soften it slightly.",
            ),
            "right_elbow_angle": P(
                measurement="right_elbow_angle",
                target=172,
                min_v=155,
                max_v=180,
                weight=1.2,
                too_low="Your right elbow appears more bent than the raised-arms reference. Lengthen the arm.",
                too_high="Your right elbow appears locked. Soften it slightly.",
            ),
            "wrist_to_wrist_over_shoulder": P(
                measurement="wrist_to_wrist_over_shoulder",
                target=0.18,
                min_v=0.0,
                max_v=0.45,
                ptype="distance",
                unit="ratio",
                weight=1.1,
                too_low="Palms appear joined relative to the reference.",
                too_high="Your hands appear farther apart than the joined-palms reference. Bring the palms toward each other.",
            ),
            "left_wrist_to_ear_over_shoulder": P(
                measurement="left_wrist_to_ear_over_shoulder",
                target=0.35,
                min_v=0.0,
                max_v=0.85,
                ptype="distance",
                unit="ratio",
                too_low="Left wrist is close to the ear line.",
                too_high="Your left arm appears away from the ear line relative to the raised-arms reference. Reach up beside the ears.",
            ),
            "right_wrist_to_ear_over_shoulder": P(
                measurement="right_wrist_to_ear_over_shoulder",
                target=0.35,
                min_v=0.0,
                max_v=0.85,
                ptype="distance",
                unit="ratio",
                too_low="Right wrist is close to the ear line.",
                too_high="Your right arm appears away from the ear line relative to the raised-arms reference. Reach up beside the ears.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=6,
                min_v=0,
                max_v=20,
                too_low="Torso is near vertical.",
                too_high="Your torso appears to lean. Stack the ribs over the pelvis.",
            ),
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=174,
                min_v=160,
                max_v=180,
                weight=0.7,
                too_low="Your left knee appears more bent than the standing reference.",
                too_high="Your left knee appears hyperextended relative to the reference.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=174,
                min_v=160,
                max_v=180,
                weight=0.7,
                too_low="Your right knee appears more bent than the standing reference.",
                too_high="Your right knee appears hyperextended relative to the reference.",
            ),
        },
        yoga82=["Urdhva Hastasana", "Raised Hands Pose"],
        notes="Geometry checks match the SavageShambhu Urdhva Hastasana philosophy (elbows, palms, arm-ear, stance) without a 1-pose program.",
    )

    poses["utkatasana"] = pose(
        "Chair",
        "Utkatasana",
        "A",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=120,
                min_v=95,
                max_v=145,
                weight=1.2,
                too_low="Your left knee appears more deeply bent than the chair-pose reference. Rise slightly.",
                too_high="Your left knee appears straighter than the chair-pose reference. Sit the hips back.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=120,
                min_v=95,
                max_v=145,
                weight=1.2,
                too_low="Your right knee appears more deeply bent than the chair-pose reference. Rise slightly.",
                too_high="Your right knee appears straighter than the chair-pose reference. Sit the hips back.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=115,
                min_v=90,
                max_v=145,
                too_low="Hips appear lower / more flexed than the chair-pose reference.",
                too_high="Hips appear higher than the chair-pose reference. Sit back as if toward a chair.",
            ),
            "right_hip_angle": P(
                measurement="right_hip_angle",
                target=115,
                min_v=90,
                max_v=145,
                too_low="Hips appear lower / more flexed than the chair-pose reference.",
                too_high="Hips appear higher than the chair-pose reference. Sit back as if toward a chair.",
            ),
            "left_elbow_angle": P(
                measurement="left_elbow_angle",
                target=165,
                min_v=145,
                max_v=180,
                weight=0.8,
                too_low="Your left elbow appears bent. Reach the arms up if that is the intended variation.",
                too_high="Left elbow appears locked.",
            ),
            "knee_symmetry": P(
                measurement="knee_symmetry",
                target=4,
                min_v=0,
                max_v=18,
                ptype="symmetry",
                too_low="Knees look even.",
                too_high="Left and right knee angles differ more than the chair-pose symmetry reference.",
            ),
        },
        yoga82=["Utkatasana", "Chair Pose"],
    )

    poses["vrikshasana"] = pose(
        "Tree",
        "Vrikshasana",
        "B",
        {
            "standing_knee_angle": P(
                measurement="max:left_knee_angle,right_knee_angle",
                target=174,
                min_v=160,
                max_v=180,
                weight=1.2,
                too_low="The standing knee appears more bent than the tree-pose reference. Lengthen the standing leg.",
                too_high="The standing knee appears hyperextended relative to the reference. Soften it slightly.",
            ),
            "raised_knee_angle": P(
                measurement="min:left_knee_angle,right_knee_angle",
                target=55,
                min_v=25,
                max_v=95,
                weight=1.2,
                too_low="The raised knee appears more closed than the tree-pose reference.",
                too_high="The raised foot appears lower than the tree-pose reference. Slide the foot higher on the inner standing leg (avoid the knee joint).",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=8,
                min_v=0,
                max_v=22,
                too_low="Torso is near vertical.",
                too_high="Your torso appears to lean. Stack the crown over the pelvis.",
            ),
            "hip_line_horizontal_dev": P(
                measurement="hip_line_horizontal_dev",
                target=8,
                min_v=0,
                max_v=25,
                too_low="Hips look level.",
                too_high="Your hip line appears more tilted than the tree-pose reference. Level the pelvis.",
            ),
        },
        yoga82=["Vrikshasana", "Tree Pose"],
        notes="Partially evaluable: raised-foot height vs knee is approximated from knee angle. Foot-on-thigh vs calf needs extra cues.",
    )

    warrior_legs = {
        "front_knee_angle": P(
            measurement="min:left_knee_angle,right_knee_angle",
            target=92,
            min_v=78,
            max_v=115,
            weight=1.4,
            too_low="Your front knee appears more deeply bent than the warrior reference. Rise slightly so the knee tracks over the ankle.",
            too_high="Your front knee appears too straight versus the warrior reference. Bend the front knee toward a right angle.",
        ),
        "back_knee_angle": P(
            measurement="max:left_knee_angle,right_knee_angle",
            target=172,
            min_v=155,
            max_v=180,
            weight=1.2,
            too_low="Your back knee appears more bent than the warrior reference. Strengthen the back leg.",
            too_high="Your back knee appears locked. Micro-bend it slightly.",
        ),
        "ankle_to_ankle_over_hip": P(
            measurement="ankle_to_ankle_over_hip",
            target=3.2,
            min_v=1.8,
            max_v=5.5,
            ptype="distance",
            unit="ratio",
            weight=0.9,
            too_low="Your stance appears shorter than the warrior stance reference. Lengthen the step.",
            too_high="Your stance appears longer than the warrior stance reference. Shorten the step slightly.",
        ),
    }

    poses["virabhadrasana_i"] = pose(
        "Warrior I",
        "Virabhadrasana I",
        "B",
        {
            **warrior_legs,
            "left_elbow_angle": P(
                measurement="left_elbow_angle",
                target=168,
                min_v=150,
                max_v=180,
                too_low="Your left elbow appears bent. Reach the arms upward if that is the intended variation.",
                too_high="Left elbow appears locked.",
            ),
            "right_elbow_angle": P(
                measurement="right_elbow_angle",
                target=168,
                min_v=150,
                max_v=180,
                too_low="Your right elbow appears bent. Reach the arms upward if that is the intended variation.",
                too_high="Right elbow appears locked.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=12,
                min_v=0,
                max_v=28,
                too_low="Torso is relatively upright.",
                too_high="Your torso appears to lean more than the Warrior I reference. Lift the chest.",
            ),
        },
        yoga82=["Virabhadrasana I", "Warrior I"],
        view="slight_side",
        notes="Hip square-ness is hard from one RGB camera (evaluability B).",
    )

    poses["virabhadrasana_ii"] = pose(
        "Warrior II",
        "Virabhadrasana II",
        "A",
        {
            **warrior_legs,
            "left_elbow_angle": P(
                measurement="left_elbow_angle",
                target=170,
                min_v=155,
                max_v=180,
                too_low="Your left arm appears more bent than the Warrior II reference. Lengthen through the elbow.",
                too_high="Left elbow appears locked. Soften it slightly.",
            ),
            "right_elbow_angle": P(
                measurement="right_elbow_angle",
                target=170,
                min_v=155,
                max_v=180,
                too_low="Your right arm appears more bent than the Warrior II reference. Lengthen through the elbow.",
                too_high="Right elbow appears locked. Soften it slightly.",
            ),
            "wrist_height_symmetry": P(
                measurement="wrist_height_symmetry",
                target=0.05,
                min_v=0.0,
                max_v=0.35,
                ptype="alignment",
                unit="ratio",
                too_low="Arms look level.",
                too_high="Your arms appear at different heights versus the Warrior II reference. Lift the lower arm toward shoulder height.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=8,
                min_v=0,
                max_v=22,
                too_low="Torso is upright.",
                too_high="Your torso appears to lean. Stack the ribs over the pelvis and gaze over the front hand.",
            ),
            "shoulder_line_horizontal_dev": P(
                measurement="shoulder_line_horizontal_dev",
                target=8,
                min_v=0,
                max_v=25,
                too_low="Shoulders look level.",
                too_high="Your shoulder line appears tilted versus the Warrior II reference.",
            ),
        },
        yoga82=["Virabhadrasana II", "Warrior II"],
        view="front_with_side_stance",
        notes="Front vs back knee inferred as more-bent vs more-straight. Front-knee valgus is only weakly observable in 2D.",
    )

    poses["virabhadrasana_iii"] = pose(
        "Warrior III",
        "Virabhadrasana III",
        "C",
        {
            "standing_knee_angle": P(
                measurement="max:left_knee_angle,right_knee_angle",
                target=172,
                min_v=155,
                max_v=180,
                too_low="The standing knee appears more bent than the Warrior III reference.",
                too_high="Standing knee appears locked.",
            ),
            "lifted_hip_angle": P(
                measurement="min:left_hip_angle,right_hip_angle",
                target=175,
                min_v=150,
                max_v=180,
                too_low="The lifted leg/hip appears lower than the T-shape reference. Lift the back leg toward hip height.",
                too_high="Lifted hip appears beyond the reference (over-arching).",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=70,
                min_v=45,
                max_v=90,
                too_low="The torso appears more upright than a horizontal Warrior III reference. Hinge forward from the hip.",
                too_high="The torso appears lower than the horizontal Warrior III reference.",
            ),
        },
        yoga82=["Virabhadrasana III", "Warrior III"],
        view="side",
        notes="Requires a side viewpoint for honest evaluation (status C).",
    )

    poses["trikonasana"] = pose(
        "Triangle",
        "Trikonasana",
        "B",
        {
            "front_knee_angle": P(
                measurement="min:left_knee_angle,right_knee_angle",
                target=170,
                min_v=155,
                max_v=180,
                too_low="The front knee appears more bent than the triangle reference. Lengthen the front leg.",
                too_high="Front knee appears locked.",
            ),
            "back_knee_angle": P(
                measurement="max:left_knee_angle,right_knee_angle",
                target=172,
                min_v=155,
                max_v=180,
                too_low="The back knee appears more bent than the triangle reference.",
                too_high="Back knee appears locked.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=55,
                min_v=30,
                max_v=80,
                too_low="The torso appears more upright than the triangle side-bend reference.",
                too_high="The torso appears more collapsed toward the floor than the triangle reference.",
            ),
            "ankle_to_ankle_over_hip": P(
                measurement="ankle_to_ankle_over_hip",
                target=3.4,
                min_v=2.0,
                max_v=5.5,
                ptype="distance",
                unit="ratio",
                too_low="Stance appears shorter than the triangle reference.",
                too_high="Stance appears longer than the triangle reference.",
            ),
        },
        yoga82=["Utthita Trikonasana", "Triangle Pose"],
        view="front_with_side_stance",
    )

    poses["parsvakonasana"] = pose(
        "Extended Side Angle",
        "Utthita Parsvakonasana",
        "B",
        {
            **warrior_legs,
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=50,
                min_v=28,
                max_v=75,
                too_low="The torso appears more upright than the side-angle reference. Lengthen over the front thigh.",
                too_high="The torso appears more collapsed than the side-angle reference.",
            ),
        },
        yoga82=["Utthita Parsvakonasana", "Extended Side Angle Pose"],
    )

    poses["ardha_chandrasana"] = pose(
        "Half Moon",
        "Ardha Chandrasana",
        "C",
        {
            "standing_knee_angle": P(
                measurement="max:left_knee_angle,right_knee_angle",
                target=170,
                min_v=150,
                max_v=180,
                too_low="Standing knee appears more bent than the half-moon reference.",
                too_high="Standing knee appears locked.",
            ),
            "lifted_knee_angle": P(
                measurement="min:left_knee_angle,right_knee_angle",
                target=168,
                min_v=145,
                max_v=180,
                too_low="The lifted knee appears more bent than the half-moon reference. Lengthen the lifted leg.",
                too_high="Lifted knee appears locked.",
            ),
        },
        yoga82=["Ardha Chandrasana", "Half Moon Pose"],
        view="side",
        notes="Balance + open-hip rotation is poorly observed from a single front camera (C).",
    )

    poses["garudasana"] = pose(
        "Eagle",
        "Garudasana",
        "C",
        {
            "min_knee_angle": P(
                measurement="min:left_knee_angle,right_knee_angle",
                target=115,
                min_v=85,
                max_v=145,
                too_low="The wrap/sit appears deeper than the eagle reference.",
                too_high="The knees appear straighter than the eagle sit reference. Sit the hips slightly.",
            ),
            "elbow_wrap": P(
                measurement="min:left_elbow_angle,right_elbow_angle",
                target=70,
                min_v=35,
                max_v=120,
                too_low="Elbows appear more tightly wrapped than the reference.",
                too_high="Arms appear less wrapped than the eagle-arm reference.",
            ),
        },
        yoga82=["Garudasana", "Eagle Pose"],
        notes="Limb wrapping is often self-occluded (C).",
    )

    poses["natarajasana"] = pose(
        "Dancer",
        "Natarajasana",
        "C",
        {
            "standing_knee_angle": P(
                measurement="max:left_knee_angle,right_knee_angle",
                target=170,
                min_v=150,
                max_v=180,
                too_low="Standing knee appears more bent than the dancer reference.",
                too_high="Standing knee appears locked.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=25,
                min_v=8,
                max_v=50,
                too_low="Torso is relatively upright.",
                too_high="The torso appears to drop more than the dancer reference.",
            ),
        },
        yoga82=["Natarajasana", "Lord of the Dance Pose"],
        view="side",
    )

    poses["uttanasana"] = pose(
        "Standing Forward Fold",
        "Uttanasana",
        "B",
        {
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=45,
                min_v=15,
                max_v=90,
                too_low="The fold appears deeper than the standing-fold reference.",
                too_high="The fold appears shallower than the standing-fold reference. Hinge more from the hips.",
            ),
            "right_hip_angle": P(
                measurement="right_hip_angle",
                target=45,
                min_v=15,
                max_v=90,
                too_low="The fold appears deeper than the standing-fold reference.",
                too_high="The fold appears shallower than the standing-fold reference. Hinge more from the hips.",
            ),
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=168,
                min_v=140,
                max_v=180,
                too_low="Knees appear more bent than the (straight-leg) fold reference. Micro-bend is acceptable; this is a geometry check only.",
                too_high="Knees appear locked.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=168,
                min_v=140,
                max_v=180,
                too_low="Knees appear more bent than the (straight-leg) fold reference.",
                too_high="Knees appear locked.",
            ),
        },
        yoga82=["Uttanasana", "Standing Forward Bend"],
        view="side",
    )

    poses["paschimottanasana"] = pose(
        "Seated Forward Fold",
        "Paschimottanasana",
        "B",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=168,
                min_v=145,
                max_v=180,
                too_low="Knees appear more bent than the seated-fold reference.",
                too_high="Knees appear locked.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=168,
                min_v=145,
                max_v=180,
                too_low="Knees appear more bent than the seated-fold reference.",
                too_high="Knees appear locked.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=55,
                min_v=20,
                max_v=100,
                too_low="The fold appears deeper than the seated-fold reference.",
                too_high="The torso appears more upright than the seated-fold reference.",
            ),
        },
        yoga82=["Paschimottanasana", "Seated Forward Bend"],
        view="side",
    )

    poses["vajrasana"] = pose(
        "Thunderbolt",
        "Vajrasana",
        "B",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=30,
                min_v=5,
                max_v=60,
                too_low="Knees appear more closed than the kneeling reference.",
                too_high="You do not appear fully seated on the heels versus the vajrasana reference.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=30,
                min_v=5,
                max_v=60,
                too_low="Knees appear more closed than the kneeling reference.",
                too_high="You do not appear fully seated on the heels versus the vajrasana reference.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=8,
                min_v=0,
                max_v=22,
                too_low="Torso is upright.",
                too_high="Torso appears to lean versus the kneeling-upright reference.",
            ),
        },
        yoga82=["Vajrasana"],
    )

    poses["balasana"] = pose(
        "Child's Pose",
        "Balasana",
        "B",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=25,
                min_v=5,
                max_v=55,
                too_low="Knees appear more closed than child's-pose reference.",
                too_high="Knees appear more open than child's-pose folding reference.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=25,
                min_v=5,
                max_v=55,
                too_low="Knees appear more closed than child's-pose reference.",
                too_high="Knees appear more open than child's-pose folding reference.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=40,
                min_v=10,
                max_v=80,
                too_low="The fold appears deeper than child's pose reference.",
                too_high="The torso appears more lifted than child's pose reference. Rest the torso toward the thighs.",
            ),
        },
        yoga82=["Balasana", "Child Pose"],
        view="side",
    )

    poses["sukhasana"] = pose(
        "Easy Seat",
        "Sukhasana",
        "B",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=70,
                min_v=30,
                max_v=120,
                too_low="Knees appear more closed than an easy-seat reference.",
                too_high="Knees appear higher / more open than a crossed easy-seat reference.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=70,
                min_v=30,
                max_v=120,
                too_low="Knees appear more closed than an easy-seat reference.",
                too_high="Knees appear higher / more open than a crossed easy-seat reference.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=10,
                min_v=0,
                max_v=25,
                too_low="Torso is upright.",
                too_high="Torso appears to round or lean versus the easy-seat reference.",
            ),
        },
        yoga82=["Sukhasana"],
        notes="Cross-legged laterality is weakly observed in 2D.",
    )

    poses["padmasana"] = pose(
        "Lotus",
        "Padmasana",
        "D",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=25,
                min_v=5,
                max_v=55,
                too_low="Knee appears more closed than a lotus-like reference.",
                too_high="This does not match a deep lotus knee angle; lotus is not reliably graded from one RGB camera.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=25,
                min_v=5,
                max_v=55,
                too_low="Knee appears more closed than a lotus-like reference.",
                too_high="This does not match a deep lotus knee angle.",
            ),
        },
        yoga82=["Padmasana", "Lotus Pose"],
        notes="Not reliably evaluable from a single RGB camera (ankle bind / rotation). Status D — do not claim accurate form scores.",
    )

    poses["bhujangasana"] = pose(
        "Cobra",
        "Bhujangasana",
        "B",
        {
            "left_elbow_angle": P(
                measurement="left_elbow_angle",
                target=135,
                min_v=100,
                max_v=170,
                too_low="Elbows appear more bent than the cobra reference. The chest may be too low, or arms too close.",
                too_high="Elbows appear straighter than a typical cobra (this may look like upward-facing dog).",
            ),
            "right_elbow_angle": P(
                measurement="right_elbow_angle",
                target=135,
                min_v=100,
                max_v=170,
                too_low="Elbows appear more bent than the cobra reference.",
                too_high="Elbows appear straighter than a typical cobra.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=155,
                min_v=125,
                max_v=180,
                too_low="Hips appear more flexed / lifted than the cobra (pelvis-down) reference.",
                too_high="Hips appear extended beyond the cobra reference.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=45,
                min_v=20,
                max_v=75,
                too_low="Chest appears lower than the cobra lift reference.",
                too_high="Chest appears more vertical than the cobra reference (possible over-push).",
            ),
        },
        yoga82=["Bhujangasana", "Cobra Pose"],
        view="side",
    )

    poses["ustrasana"] = pose(
        "Camel",
        "Ustrasana",
        "C",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=90,
                min_v=70,
                max_v=115,
                too_low="Shin/thigh angle appears more closed than kneeling camel.",
                too_high="You may not be in a kneeling camel stance.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=35,
                min_v=10,
                max_v=70,
                too_low="The backbend appears shallower than the camel reference.",
                too_high="The backbend appears deeper than the seeded camel reference.",
            ),
        },
        yoga82=["Ustrasana", "Camel Pose"],
        view="side",
    )

    poses["dhanurasana"] = pose(
        "Bow",
        "Dhanurasana",
        "C",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=70,
                min_v=35,
                max_v=110,
                too_low="Knees appear more closed than the bow reference.",
                too_high="Knees appear more open; the feet may not be reaching the hands.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=150,
                min_v=120,
                max_v=180,
                too_low="Hips appear more flexed than a lifted bow.",
                too_high="Hips appear very extended.",
            ),
        },
        yoga82=["Dhanurasana", "Bow Pose"],
        view="side",
        notes="Hand-to-ankle contact is not a landmark event (C).",
    )

    poses["setu_bandhasana"] = pose(
        "Bridge",
        "Setu Bandhasana",
        "B",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=90,
                min_v=70,
                max_v=115,
                too_low="Knees appear more closed than the bridge reference.",
                too_high="Knees appear more open; feet may be too far from the hips.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=90,
                min_v=70,
                max_v=115,
                too_low="Knees appear more closed than the bridge reference.",
                too_high="Knees appear more open; feet may be too far from the hips.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=165,
                min_v=140,
                max_v=180,
                too_low="Hips appear lower than the bridge lift reference. Press the feet to lift the pelvis.",
                too_high="Hips appear beyond the bridge reference.",
            ),
        },
        yoga82=["Setu Bandha Sarvangasana", "Bridge Pose"],
        view="side",
    )

    poses["urdhva_mukha_svanasana"] = pose(
        "Upward-Facing Dog",
        "Urdhva Mukha Svanasana",
        "B",
        {
            "left_elbow_angle": P(
                measurement="left_elbow_angle",
                target=170,
                min_v=150,
                max_v=180,
                too_low="Arms appear more bent than upward-dog (this may look like cobra).",
                too_high="Elbows appear locked.",
            ),
            "right_elbow_angle": P(
                measurement="right_elbow_angle",
                target=170,
                min_v=150,
                max_v=180,
                too_low="Arms appear more bent than upward-dog.",
                too_high="Elbows appear locked.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=165,
                min_v=140,
                max_v=180,
                too_low="Hips appear lower / more flexed than the upward-dog reference.",
                too_high="Hips appear very extended.",
            ),
        },
        yoga82=["Urdhva Mukha Svanasana", "Upward Facing Dog Pose"],
        view="side",
    )

    poses["adho_mukha_svanasana"] = pose(
        "Downward-Facing Dog",
        "Adho Mukha Svanasana",
        "B",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=168,
                min_v=140,
                max_v=180,
                weight=1.1,
                too_low="Knees appear more bent than the downward-dog reference. Pedal the heels and lengthen the legs if that is the intended variation.",
                too_high="Knees appear locked.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=168,
                min_v=140,
                max_v=180,
                weight=1.1,
                too_low="Knees appear more bent than the downward-dog reference.",
                too_high="Knees appear locked.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=70,
                min_v=40,
                max_v=110,
                weight=1.2,
                too_low="Hips appear more piked than the downward-dog reference.",
                too_high="Hips appear lower than the downward-dog inverted-V reference. Lift the pelvis.",
            ),
            "right_hip_angle": P(
                measurement="right_hip_angle",
                target=70,
                min_v=40,
                max_v=110,
                weight=1.2,
                too_low="Hips appear more piked than the downward-dog reference.",
                too_high="Hips appear lower than the downward-dog inverted-V reference. Lift the pelvis.",
            ),
            "left_elbow_angle": P(
                measurement="left_elbow_angle",
                target=168,
                min_v=150,
                max_v=180,
                too_low="Arms appear more bent than the downward-dog reference. Press the floor away.",
                too_high="Elbows appear locked.",
            ),
            "right_elbow_angle": P(
                measurement="right_elbow_angle",
                target=168,
                min_v=150,
                max_v=180,
                too_low="Arms appear more bent than the downward-dog reference.",
                too_high="Elbows appear locked.",
            ),
        },
        yoga82=["Adho Mukha Svanasana", "Downward Facing Dog Pose"],
        view="side",
    )

    poses["phalakasana"] = pose(
        "Plank",
        "Phalakasana",
        "A",
        {
            "left_elbow_angle": P(
                measurement="left_elbow_angle",
                target=168,
                min_v=150,
                max_v=180,
                too_low="Arms appear more bent than a straight-arm plank reference.",
                too_high="Elbows appear locked.",
            ),
            "right_elbow_angle": P(
                measurement="right_elbow_angle",
                target=168,
                min_v=150,
                max_v=180,
                too_low="Arms appear more bent than a straight-arm plank reference.",
                too_high="Elbows appear locked.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=168,
                min_v=145,
                max_v=180,
                too_low="Hips appear piked versus the plank line. Lower the pelvis toward a long line.",
                too_high="Hips appear sagging / over-extended versus the plank line. Lift the pelvis slightly.",
            ),
            "right_hip_angle": P(
                measurement="right_hip_angle",
                target=168,
                min_v=145,
                max_v=180,
                too_low="Hips appear piked versus the plank line.",
                too_high="Hips appear sagging versus the plank line.",
            ),
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=170,
                min_v=150,
                max_v=180,
                too_low="Knees appear more bent than the plank reference.",
                too_high="Knees appear locked.",
            ),
        },
        yoga82=["Kumbhakasana", "Plank Pose", "Phalakasana"],
        view="side",
    )

    poses["vasisthasana"] = pose(
        "Side Plank",
        "Vasisthasana",
        "C",
        {
            "support_elbow_angle": P(
                measurement="max:left_elbow_angle,right_elbow_angle",
                target=168,
                min_v=145,
                max_v=180,
                too_low="The supporting arm appears more bent than the side-plank reference.",
                too_high="Supporting elbow appears locked.",
            ),
            "hip_line_horizontal_dev": P(
                measurement="hip_line_horizontal_dev",
                target=70,
                min_v=40,
                max_v=90,
                too_low="The body may not be stacked on the side (hips look too level for a side plank).",
                too_high="Hip line is strongly non-horizontal, consistent with a side orientation.",
            ),
        },
        yoga82=["Vasisthasana", "Side Plank Pose"],
        view="front_or_side",
        notes="Support-arm laterality from 2D is ambiguous (C).",
    )

    poses["navasana"] = pose(
        "Boat",
        "Navasana",
        "B",
        {
            "left_knee_angle": P(
                measurement="left_knee_angle",
                target=160,
                min_v=90,
                max_v=180,
                too_low="Knees appear more bent than a straight-leg boat reference (bent-knee boat is a valid variation).",
                too_high="Knees appear locked.",
            ),
            "right_knee_angle": P(
                measurement="right_knee_angle",
                target=160,
                min_v=90,
                max_v=180,
                too_low="Knees appear more bent than a straight-leg boat reference.",
                too_high="Knees appear locked.",
            ),
            "left_hip_angle": P(
                measurement="left_hip_angle",
                target=90,
                min_v=60,
                max_v=125,
                too_low="The V appears tighter than the boat reference.",
                too_high="The torso-leg angle appears more open than the boat reference. Lift the chest and legs toward a V.",
            ),
            "torso_vertical_dev": P(
                measurement="torso_vertical_dev",
                target=40,
                min_v=18,
                max_v=70,
                too_low="Torso appears more upright than a balanced boat.",
                too_high="Torso appears more reclined than the boat reference. Lift the chest.",
            ),
        },
        yoga82=["Paripurna Navasana", "Boat Pose"],
        view="side",
    )

    return {
        "version": "0.1.0",
        "maturity": "prototype",
        "dataset_separation": {
            "classification": "Dataset A (Yoga-82 or licensed replacement) trains pose identity only.",
            "form": "Dataset B (reference samples + expert review) defines quality ranges. Yoga-82 is not form ground truth.",
        },
        "disclaimer": DISCLAIMER,
        "poses": poses,
    }
