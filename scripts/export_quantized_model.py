from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT_DIR / "models" / "checkpoints"


def main() -> None:
    weights = CHECKPOINT_DIR / "best.pt"
    model = YOLO(str(weights) if weights.exists() else "yolov8n.pt")
    exported = model.export(format="onnx", int8=True, imgsz=640)
    destination = CHECKPOINT_DIR / "best_quantized.onnx"
    Path(exported).replace(destination)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
