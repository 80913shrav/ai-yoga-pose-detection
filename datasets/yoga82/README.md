# Dataset A — Yoga-82 (classification only)

Place **your locally obtained** Yoga-82 files here. This repo never downloads or redistributes them.

## Official source

- Site / request: https://sites.google.com/view/yoga-82
- Paper: Verma, M., Kumawat, S., Nakashima, Y., Raman, S. *Yoga-82: A New Dataset for Fine-grained Classification of Human Asanas.* (typically cited with ACCV / related workshops)

## License / permitted use (verify on the official page before any use)

| Topic | Typical Yoga-82 terms (confirm yourself) |
| --- | --- |
| Research / academic benchmarking | Intended use |
| Commercial product training | **Often restricted / non-commercial research** — do not assume permission |
| Redistribution of images | **Not permitted** in this application |
| Shipping images inside an app | **Forbidden** by this project’s design |

The live app must remain able to run **without** this folder.

## Expected layout (after you obtain the dataset)

```
datasets/yoga82/
  raw/                 # official images, class folders or CSV
  splits/              # written by training/prepare_yoga82.py
```

## Role

Train **pose identity** from MediaPipe landmarks + geometry — not RGB CNNs, and **not** form quality.
