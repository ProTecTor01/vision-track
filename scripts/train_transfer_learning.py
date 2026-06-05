from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CHECKPOINT_DIR = ROOT_DIR / "models" / "checkpoints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO for person detection.")
    parser.add_argument("--data", required=True, help="Path to a YOLO dataset YAML file.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--model", default="yolov8n.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    results = model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, classes=[0])
    best = Path(results.save_dir) / "weights" / "best.pt"
    if best.exists():
        best.replace(CHECKPOINT_DIR / "best.pt")
    print(f"Training complete. Best weights: {CHECKPOINT_DIR / 'best.pt'}")


if __name__ == "__main__":
    main()
