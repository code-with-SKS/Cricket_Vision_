# Training assets and notes

This directory contains local training material for the experimental boundary-rope and batting features. Read the dataset's own license before reusing or sharing it.

## Boundary rope

The current trainer is `train_boundary.py`. It uses Ultralytics and expects a YOLO detection or segmentation dataset described by `boundary.yaml` (or a YAML file passed with `--data`). Inspect `names` and labels first: the checked-in YAML currently points at a dataset with both `boundary line` and `cricket-ball` classes. Curved rope geometry is better represented by instance segmentation than a rectangular box, but accuracy still depends on varied, correctly annotated examples.

```powershell
.\.venv\Scripts\python.exe training\train_boundary.py --help
.\.venv\Scripts\python.exe training\train_boundary.py --data training\boundary.yaml --epochs 100 --seg
```

Review the generated run and validation metrics before copying weights into `models/`. The full-auto fielding pipeline also needs the expected fielder and ball models; a boundary model alone is not enough. The fielding decision remains a prototype that requires video review.

## Bat training frames

`bat_training_frames/` contains 127 candidate frames from the local batting videos; `bat_training_frames.zip` is a convenient upload copy. These images are unannotated. They do not train a model until you label them.

For finding a bat, annotate a tight bat bounding box. For endpoint tracking and speed estimates, use a keypoint dataset with consistently ordered **handle** and **tip** points. A bounding-box dataset cannot teach those endpoints. Include varied actions, camera views, backgrounds, and motion blur, and keep whole clips—not random adjacent frames—separated between train and validation/test to reduce leakage.

The separate Cricket Bat Detection dataset has bat boxes and can be a starting point for finding the bat. It has no ball class or endpoint keypoints, and should be validated on your own clips before relying on it.

## Existing datasets

- `datasets/` contains the downloaded boundary dataset.
- `rope_label_batch/` contains extracted frames and label notes for rope annotation.
- `Boundary-Cricket-Colab.zip` and `rope_label_batch.zip` are packaged copies of training assets.
- `bat_training_frames/` and its ZIP contain the sampled batting frames.

Keep generated checkpoints and training outputs only when you need them; they can be large. The project README documents the app and commands.
