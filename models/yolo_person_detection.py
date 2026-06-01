from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

PERSON_CLASS_ID = 0
ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT_DIR / "models" / "checkpoints" / "best.pt"


@dataclass(frozen=True)
class DetectorConfig:
    """Runtime configuration for YOLO person detection."""

    weights_path: Path = DEFAULT_CHECKPOINT
    fallback_model: str = "yolov8n.pt"
    confidence: float = 0.35
    iou: float = 0.50
    image_size: int = 640
    prefer_cuda: bool = True


def get_device_name(prefer_cuda: bool = True) -> str:
    try:
        import torch

        if prefer_cuda and torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception as exc:  # pragma: no cover - defensive runtime fallback
        LOGGER.warning("Could not inspect accelerator availability: %s", exc)
    return "cpu"


def _usable_weights(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 1024 * 1024


class YoloPersonDetector:
    """Small wrapper around Ultralytics YOLO focused on COCO person class."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.device = get_device_name(self.config.prefer_cuda)
        self.model_source = (
            str(self.config.weights_path)
            if _usable_weights(self.config.weights_path)
            else self.config.fallback_model
        )
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO

                self._model = YOLO(self.model_source)
                try:
                    self._model.to(self.device)
                except Exception as exc:
                    LOGGER.warning("YOLO model could not move to %s: %s", self.device, exc)
                    self.device = "cpu"
            except Exception as exc:
                raise RuntimeError(
                    "YOLO could not be initialized. Install dependencies from "
                    "requirements.txt and check model weights."
                ) from exc
        return self._model

    def detect(self, frame: Any, confidence: float | None = None, iou: float | None = None) -> Any:
        """Return supervision.Detections for person objects in a BGR frame."""

        try:
            import supervision as sv
        except Exception as exc:
            raise RuntimeError("The supervision package is required for detections.") from exc

        conf = self.config.confidence if confidence is None else confidence
        iou_threshold = self.config.iou if iou is None else iou
        result = self.model.predict(
            frame,
            conf=conf,
            iou=iou_threshold,
            imgsz=self.config.image_size,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            verbose=False,
        )[0]

        detections = sv.Detections.from_ultralytics(result)
        if detections.class_id is None:
            return detections
        return detections[detections.class_id == PERSON_CLASS_ID]
