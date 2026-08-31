# Dataset B — form reference (correct-form geometry)

This folder stores **structured landmark/feature JSON**, not a second copy of Yoga-82.

Yoga-82 labels mean “this image is class X”, not “this is expert-correct form”.

## Bootstrap source (optional, license-check first)

- Manoj-2702 / Yoga_Poses-Dataset  
  https://github.com/Manoj-2702/Yoga_Poses-Dataset  

Inspect that repository’s LICENSE before any commercial training or redistribution. Treat it as a **bootstrap**, not production ground truth.

## Production reference (preferred)

1. Licensed or internally captured video/images of **correct** form  
2. Multiple people and body types  
3. Multiple distances, viewpoints, lighting, clothing  
4. Expert rating / weight per sample  
5. Run `training/prepare_reference_data.py` then `training/generate_reference_parameters.py`

## Layout

```
datasets/reference/
  warrior_ii/
    sample_001.json
  tree/
    sample_001.json
```

See `schema.json` in this directory.
