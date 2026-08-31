# yoga-ai — real-time yoga pose identification and geometric form feedback

**Maturity: Prototype** (not Beta, not Production Candidate, not Production Validated).

RGB camera → MediaPipe **Pose Landmarker** (BlazePose, 33 landmarks) → confidence filter → temporal smoothing → scale-invariant geometry → **pose identity classifier** (Dataset A) → **pose-specific form parameters** (Dataset B) → errors, corrections, form score.

This is **not** an RGB image classifier that only names the pose. Classification confidence and form score are different numbers and are never swapped.

It is **not** medical diagnosis or treatment. Messages describe geometry versus a reference range.

Architecture is inspired by:

1. [SavageShambhu/AI-Pose-Estimation](https://github.com/SavageShambhu/AI-Pose-Estimation) — MediaPipe landmarks, shoulder-width normalization, joint angles, direction-aware rules (originally one pose: Urdhva Hastasana).
2. [bourbonbourbon/yoga-pose-detection-correction](https://github.com/bourbonbourbon/yoga-pose-detection-correction) — multi-pose detection plus correction framing.

Generalization: **one** estimator, **one** geometry engine, **one** multi-class identity model, **one** correction engine, plus **per-pose JSON** (not a separate program per asana).

---

## Safety disclaimer

This software is a computer-vision form-feedback tool. It does **not** provide medical advice, diagnosis, or treatment. Do not use it as a substitute for a qualified instructor or clinician. If you feel pain, stop.

---

## What is trained vs what ships

| Artifact | In this repo? | How to get it |
| --- | --- | --- |
| Application source | Yes | Clone |
| Expert-seeded `pose_config.json` (27 poses) | Generated from `yoga_ai/poses/seed_library.py` | `python -m yoga_ai.poses.export_config` |
| MediaPipe Pose Landmarker `.task` | **No** | `python scripts/download_pose_landmarker.py --variant lite` (Apache 2.0, Google) |
| Yoga-82 images | **No** (research license; do not redistribute) | Obtain from the [Yoga-82 site](https://sites.google.com/view/yoga-82) |
| Trained `pose_classifier.joblib` | **No** (not fabricated) | Pipeline A after you have Dataset A locally |
| Production form ground truth | **No** | Pipeline B + expert review |

Without a trained classifier the live app still runs using a **prototype matcher** on pose-config targets. That fallback is **not** a Yoga-82 model.

---

## Two datasets (do not mix)

**Dataset A — identity (“what pose?”)**  
Yoga-82 (research/benchmarking) or a later **licensed / internal** replacement. Images → Pose Landmarker → geometric features → Random Forest / XGBoost / LightGBM / k-NN / MLP comparison → export joblib. **Yoga-82 is not correct-form ground truth.**

**Dataset B — form (“is this geometry acceptable for that pose?”)**  
Multiple people, quality weights (`expert_verified=1.0`, `high_quality_public=0.7`, `unverified=0.3`). Optional bootstrap: [Manoj-2702/Yoga_Poses-Dataset](https://github.com/Manoj-2702/Yoga_Poses-Dataset) **only if its LICENSE allows your use**. Statistical ranges are **proposals**; experts keep `expert_adjusted: true` until reviewed.

---

## Windows install

```bat
cd C:\Users\shrau\ai-yoga-pose-detection
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
pip install -r requirements.txt
python -m yoga_ai.poses.export_config
python scripts/download_pose_landmarker.py --variant lite
python -m pytest tests -q
python main.py
```

Python **3.10–3.12** (this machine also has 3.13; **MediaPipe wheels usually require 3.11** — use `py -3.11`). If MediaPipe fails on 3.12, use 3.11.

Grant the terminal/IDE camera access if Windows prompts.

Quit the live window with **q**.

Still image:

```bat
python main.py --image path\to\frame.jpg
```

---

## Linux install

```bash
cd ~/ai-yoga-pose-detection
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
python -m yoga_ai.poses.export_config
python scripts/download_pose_landmarker.py --variant lite
python -m pytest tests -q
python main.py
```

On some distros install `libgl1` for OpenCV and grant camera permissions (`video` group).

ESP32 / microcontroller: this Python stack is for a **laptop**. An ESP32 can only stream RGB to this app (or a future edge build); it cannot run Pose Landmarker + sklearn in the same way.

---

## Live pipeline (inference — no training imports)

```
RGB frame
  → Pose Landmarker (VIDEO mode, world landmarks when present)
  → primary person (size × visibility × centrality)
  → visibility filter + One-Euro landmark smoothing
  → GeometryEngine (angles, orientations, body-normalized distances, symmetry)
  → PoseClassifier  [joblib if present, else prototype fallback]
  → hysteresis (no single-frame pose flicker)
  → CorrectionEngine (pose JSON parameters only)
  → overlay: pose name, classification %, form score /100, part status, corrections
```

---

## Dataset A — train a classifier (optional)

```bash
# 1. You obtained Yoga-82 yourself. Do not commit images.
python training/prepare_yoga82.py --input /path/to/yoga82
python training/generate_landmarks.py --split datasets/yoga82/splits/train.jsonl --out datasets/processed/train_landmarks.jsonl
python training/generate_landmarks.py --split datasets/yoga82/splits/test.jsonl --out datasets/processed/test_landmarks.jsonl
python training/extract_features.py --landmarks datasets/processed/train_landmarks.jsonl --out datasets/processed/train_features.jsonl
python training/extract_features.py --landmarks datasets/processed/test_landmarks.jsonl --out datasets/processed/test_features.jsonl
python training/train_classifier.py --features datasets/processed/train_features.jsonl
python training/evaluate_classifier.py --features datasets/processed/test_features.jsonl
```

Splits are **person-grouped** when IDs can be inferred from filenames/folders. Random image splits leak identity.

The trainer compares Random Forest, k-NN, a small MLP, and XGBoost/LightGBM if installed. It writes **one** `models/pose_classifier.joblib`. That file contains weights, **not** dataset images.

---

## Dataset B — reference parameters (optional)

```bash
python training/prepare_reference_data.py --input /path/to/correct_form_images --rating unverified
python training/generate_reference_parameters.py
```

Then set `expert_adjusted` to `false` on parameters you want filled from P10–P90, or edit min/max by hand after review.

---

## Adding a pose (no engine rewrite)

1. Add classification images (Dataset A) and/or map the Yoga-82 label.  
2. Add correct-form samples under `datasets/reference/<pose_id>/`.  
3. Extract landmarks + features; retrain classifier.  
4. Generate reference stats; expert-edit `pose_config.json`.  
5. Add correction strings, evaluability `A|B|C|D`, view requirements.  

Evaluability:

- **A** Fully evaluable from a typical RGB view  
- **B** Partially evaluable  
- **C** Needs a particular viewpoint  
- **D** Not honest from one RGB camera (form score withheld) — e.g. Padmasana  

Initial library (27 configs): Tadasana, Urdhva Hastasana, Utkatasana, Vrikshasana, Virabhadrasana I–III, Trikonasana, Parsvakonasana, Ardha Chandrasana, Garudasana, Natarajasana, Uttanasana, Paschimottanasana, Vajrasana, Balasana, Sukhasana, Padmasana, Bhujangasana, Ustrasana, Dhanurasana, Setu Bandhasana, Urdhva Mukha Svanasana, Adho Mukha Svanasana, Phalakasana, Vasisthasana, Navasana.

Expand toward 50–82 by repeating the data/config steps. Yoga-82 remains the **taxonomy** for identity, not automatic form labels.

---

## Tests

```bash
python -m pytest tests -q
```

Covers angles, distance normalization, orientation, confidence gating, scoring, direction-aware corrections, hysteresis, config loading. Real-time camera tests are manual (`python main.py`).

---

## Performance notes

- Default landmarker **lite** on CPU is the laptop target; `full` / `heavy` are more accurate and slower.  
- Skip segmentation masks.  
- VIDEO mode reuses tracking.  
- Classify and evaluate **smoothed features**, not raw pixels.  
- Target ~30 FPS when the camera and CPU allow; measure with the on-screen FPS.  
- Do not run training scripts in the camera loop.

---

## Licensing (datasets vs code)

| Component | License / use |
| --- | --- |
| This repository source | MIT |
| MediaPipe Pose Landmarker models | Apache 2.0 (Google); download separately |
| Yoga-82 | Research dataset; **typically not for commercial redistribution**; not bundled |
| Manoj-2702 Yoga_Poses-Dataset | Check that repo’s LICENSE before training or shipping derived data |
| SavageShambhu / bourbonbourbon code | Their respective GitHub licenses; this project reimplements the **approach**, not a copy of their source |

Commercial production requires **confirmed training/redistribution rights** on Dataset A/B replacements. Retrain; do not ship Yoga-82 images.

---

## Honest limitations

- Single RGB camera cannot see full 3D joint rotation or many binds.  
- Front vs back leg is inferred (more-bent vs more-straight) unless you add laterality cues.  
- Prototype parameter ranges are **expert-seeded**, not validated across body types, clothing, lighting, or cameras.  
- Prototype classifier fallback will confuse similar standing poses.  
- Multi-person: architecture selects a primary person; class is not a multi-user product yet.

Production validation would require tests across people, heights, proportions, clothing, lighting, cameras, distances, backgrounds, viewpoints, and skill levels — **not done**.
