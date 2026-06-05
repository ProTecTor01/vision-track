from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if TYPE_CHECKING:
    from models import YoloPersonDetector


DEFAULT_OUTPUT = ROOT_DIR / "reports" / "performance_metrics.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VisionTrack on real videos and/or a YOLO validation dataset.")
    parser.add_argument("--videos", nargs="*", default=[], help="Video files, camera indexes, or stream URLs for FPS/latency benchmarking.")
    parser.add_argument("--data", help="YOLO dataset YAML for precision/recall/F1 calculation with model.val().")
    parser.add_argument("--max-frames", type=int, default=300, help="Maximum frames per video source.")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def capture_value(source: str) -> int | str:
    return int(source) if source.isdigit() and len(source) <= 2 else source


def evaluate_runtime(args: argparse.Namespace, detector: "YoloPersonDetector") -> dict[str, Any]:
    import cv2
    from utils.multi_stream_tracking_helpers import StreamProcessor

    if not args.videos:
        return {
            "sources": [],
            "average_fps_per_stream": None,
            "average_latency_ms": None,
            "frames_processed": 0,
        }

    all_fps: list[float] = []
    all_latency: list[float] = []
    source_results: list[dict[str, Any]] = []

    for source in args.videos:
        capture = cv2.VideoCapture(capture_value(source))
        if not capture.isOpened():
            source_results.append({"source": source, "opened": False, "frames_processed": 0})
            continue

        processor = StreamProcessor(source, detector, max_width=960, lost_track_buffer=90)
        frames_processed = 0
        try:
            while frames_processed < args.max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                _, stats = processor.process(frame, confidence=args.confidence, iou=args.iou)
                if frames_processed > 0:
                    all_fps.append(stats.fps)
                    all_latency.append(stats.latency_ms)
                frames_processed += 1
        finally:
            capture.release()

        source_results.append({"source": source, "opened": True, "frames_processed": frames_processed})

    return {
        "sources": source_results,
        "average_fps_per_stream": round(statistics.mean(all_fps), 2) if all_fps else None,
        "average_latency_ms": round(statistics.mean(all_latency), 2) if all_latency else None,
        "frames_processed": sum(item["frames_processed"] for item in source_results),
    }


def evaluate_detection(args: argparse.Namespace, detector: "YoloPersonDetector") -> dict[str, float | None]:
    if not args.data:
        return {"detection_precision": None, "detection_recall": None, "f1_score": None}

    result = detector.model.val(
        data=args.data,
        imgsz=args.imgsz,
        conf=args.confidence,
        iou=args.iou,
        classes=[0],
        device=detector.device,
        verbose=False,
    )
    box = getattr(result, "box", None)
    precision = float(getattr(box, "mp", 0.0)) if box is not None else None
    recall = float(getattr(box, "mr", 0.0)) if box is not None else None
    f1_score = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1_score = 2 * precision * recall / (precision + recall)

    return {
        "detection_precision": round(precision, 4) if precision is not None else None,
        "detection_recall": round(recall, 4) if recall is not None else None,
        "f1_score": round(f1_score, 4) if f1_score is not None else None,
    }


def main() -> None:
    from models import DetectorConfig, YoloPersonDetector

    args = parse_args()
    detector = YoloPersonDetector(DetectorConfig(confidence=args.confidence, iou=args.iou, image_size=args.imgsz))
    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": detector.device,
        "model_source": detector.model_source,
        "detection_dataset": args.data,
        **evaluate_detection(args, detector),
        **evaluate_runtime(args, detector),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics to {args.output}")


if __name__ == "__main__":
    main()
