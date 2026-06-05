# YOLO validation dataset

Put labeled person-detection data here before running precision/recall/F1 evaluation.

Expected structure:

```text
data/coco_dataset/
  data.yaml
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

Labels must use YOLO format:

```text
class_id x_center y_center width height
```

For this project, class `0` is `person`.

Example evaluation command from the project root:

```bash
python scripts/evaluate_performance.py --data data/coco_dataset/data.yaml --videos path/to/test_video.mp4 --imgsz 320
```

Audit target values:

- Precision >= 0.85
- Recall >= 0.80
- F1 >= 0.85
