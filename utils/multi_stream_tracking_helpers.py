from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from models.yolo_person_detection import YoloPersonDetector
from utils.counting_logic import CountSnapshot, ROICounter, ROIPoint
from utils.preprocessing import resize_frame

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameStats:
    fps: float
    latency_ms: float
    detections: int
    active_tracks: int
    total_seen: int
    entered: int
    exited: int


class StreamProcessor:
    """Owns tracker and counting state for a single video stream."""

    def __init__(
        self,
        stream_name: str,
        detector: YoloPersonDetector,
        max_width: int = 960,
        roi_points: list[ROIPoint] | None = None,
        lost_track_buffer: int = 90,
    ) -> None:
        self.stream_name = stream_name
        self.detector = detector
        self.max_width = max_width
        self.counter = ROICounter(roi_points)
        self.tracker = self._build_tracker(lost_track_buffer)
        self._last_frame_at = time.perf_counter()

    @staticmethod
    def _build_tracker(lost_track_buffer: int = 90) -> Any | None:
        try:
            import supervision as sv

            try:
                return sv.ByteTrack(lost_track_buffer=lost_track_buffer, frame_rate=30)
            except TypeError:
                return sv.ByteTrack()
        except Exception as exc:
            LOGGER.warning("supervision.ByteTrack is unavailable; tracking IDs will be limited: %s", exc)
            return None

    def process(
        self,
        frame: np.ndarray,
        confidence: float,
        iou: float,
        enable_detection: bool = True,
        enable_tracking: bool = True,
        enable_counting: bool = True,
    ) -> tuple[np.ndarray, FrameStats]:
        started = time.perf_counter()
        output = resize_frame(frame, self.max_width)

        detection_required = enable_detection or enable_tracking or enable_counting
        if not detection_required:
            stats = self._stats(started, detection_count=0, snapshot=CountSnapshot(0, 0, 0, 0))
            return self._draw_runtime(output, stats), stats

        detections = self.detector.detect(output, confidence=confidence, iou=iou)
        detection_count = len(detections)

        tracking_required = enable_tracking or enable_counting
        if tracking_required and self.tracker is not None:
            try:
                detections = self.tracker.update_with_detections(detections)
            except Exception as exc:
                LOGGER.error("Tracker update failed for %s: %s", self.stream_name, exc)

        tracker_ids = self._tracker_ids(detections)
        boxes = np.asarray(getattr(detections, "xyxy", np.empty((0, 4))), dtype=np.float32)

        if enable_counting and self.tracker is not None:
            snapshot = self.counter.update(output.shape, tracker_ids, boxes)
            output = self.counter.draw(output, snapshot)
        elif enable_counting:
            snapshot = CountSnapshot(active_tracks=0, total_seen=0, entered=0, exited=0)
            output = self.counter.draw(output, snapshot)
        else:
            snapshot = CountSnapshot(active_tracks=len([tid for tid in tracker_ids if tid is not None]), total_seen=0, entered=0, exited=0)

        output = self._draw_detections(output, detections, tracker_ids)
        stats = self._stats(started, detection_count=detection_count, snapshot=snapshot)
        return self._draw_runtime(output, stats), stats

    @staticmethod
    def _tracker_ids(detections: Any) -> list[int | None]:
        ids = getattr(detections, "tracker_id", None)
        if ids is None:
            return [None] * len(detections)
        return [None if value is None else int(value) for value in ids]

    def _draw_detections(self, frame: np.ndarray, detections: Any, tracker_ids: list[int | None]) -> np.ndarray:
        import cv2

        boxes = np.asarray(getattr(detections, "xyxy", np.empty((0, 4))), dtype=np.float32)
        confidences = getattr(detections, "confidence", None)

        for index, box in enumerate(boxes):
            x1, y1, x2, y2 = [int(v) for v in box]
            track_id = tracker_ids[index] if index < len(tracker_ids) else None
            confidence = float(confidences[index]) if confidences is not None and index < len(confidences) else 0.0
            color = (34, 197, 94) if track_id is not None else (14, 165, 233)
            label = f"person {confidence:.2f}" if track_id is None else f"ID {track_id} person {confidence:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label_width = max(160, min(frame.shape[1] - x1 - 4, 260))
            cv2.rectangle(frame, (x1, max(0, y1 - 24)), (x1 + label_width, y1), color, -1)
            cv2.putText(frame, label, (x1 + 6, max(16, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 23, 42), 1)
        return frame

    def _draw_runtime(self, frame: np.ndarray, stats: FrameStats) -> np.ndarray:
        import cv2

        text = f"{self.stream_name} | FPS {stats.fps:.1f} | latency {stats.latency_ms:.0f} ms"
        cv2.rectangle(frame, (12, frame.shape[0] - 44), (min(frame.shape[1] - 12, 620), frame.shape[0] - 12), (255, 255, 255), -1)
        cv2.putText(frame, text, (22, frame.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 23, 42), 2)
        return frame

    def _stats(self, started: float, detection_count: int, snapshot: CountSnapshot) -> FrameStats:
        now = time.perf_counter()
        frame_delta = max(now - self._last_frame_at, 1e-6)
        self._last_frame_at = now
        latency_ms = (now - started) * 1000.0
        return FrameStats(
            fps=1.0 / frame_delta,
            latency_ms=latency_ms,
            detections=detection_count,
            active_tracks=snapshot.active_tracks,
            total_seen=snapshot.total_seen,
            entered=snapshot.entered,
            exited=snapshot.exited,
        )
