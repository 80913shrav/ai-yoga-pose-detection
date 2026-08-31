# Performance

1. Use `pose_landmarker_lite.task` on CPU laptops; switch to `full` only if FPS stays acceptable.
2. Capture 1280×720 or 640×480; larger frames rarely help landmarks enough to justify cost.
3. `num_poses=1` until multi-person is a product requirement.
4. Keep OpenCV drawing cheap (no per-landmark text).
5. After a classifier exists, prefer Random Forest / LightGBM over a large MLP for CPU.
6. Do not compute form parameters for poses below the classification threshold.
