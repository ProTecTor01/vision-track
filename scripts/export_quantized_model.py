from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CHECKPOINT_DIR = ROOT_DIR / "models" / "checkpoints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export VisionTrack YOLO weights to an INT8 ONNX artifact.")
    parser.add_argument("--imgsz", type=int, default=320)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    weights = CHECKPOINT_DIR / "best.pt"
    model = YOLO(str(weights) if weights.exists() else "yolov8n.pt")
    exported = model.export(format="onnx", int8=True, imgsz=args.imgsz)
    destination = CHECKPOINT_DIR / "best_quantized.onnx"
    Path(exported).replace(destination)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
