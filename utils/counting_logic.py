from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class CountSnapshot:
    active_tracks: int
    total_seen: int
    entered: int
    exited: int


ROIPoint = tuple[float, float]


class ROICounter:
    """Counts tracks entering and leaving a polygon ROI."""

    def __init__(self, roi_points: Iterable[ROIPoint] | None = None) -> None:
        self.roi_points = list(roi_points) if roi_points else None
        self._was_inside: dict[int, bool] = {}
        self._seen: set[int] = set()
        self.entered = 0
        self.exited = 0

    def points_for_frame(self, frame_shape: tuple[int, ...]) -> np.ndarray:
        height, width = frame_shape[:2]
        if self.roi_points:
            points: list[tuple[int, int]] = []
            for x_value, y_value in self.roi_points:
                x = int(x_value * width) if 0.0 <= x_value <= 1.0 else int(x_value)
                y = int(y_value * height) if 0.0 <= y_value <= 1.0 else int(y_value)
                points.append((max(0, min(width - 1, x)), max(0, min(height - 1, y))))
            return np.asarray(points, dtype=np.int32)

        return np.asarray(
            [
                (int(width * 0.18), int(height * 0.18)),
                (int(width * 0.82), int(height * 0.18)),
                (int(width * 0.82), int(height * 0.84)),
                (int(width * 0.18), int(height * 0.84)),
            ],
            dtype=np.int32,
        )

    def update(self, frame_shape: tuple[int, ...], tracker_ids: Iterable[int], boxes_xyxy: np.ndarray) -> CountSnapshot:
        import cv2

        polygon = self.points_for_frame(frame_shape)
        active = 0
        for track_id, box in zip(tracker_ids, boxes_xyxy):
            if track_id is None or int(track_id) < 0:
                continue
            active += 1
            tid = int(track_id)
            self._seen.add(tid)

            x1, y1, x2, y2 = [float(v) for v in box]
            centroid = (int((x1 + x2) / 2.0), int((y1 + y2) / 2.0))
            inside = cv2.pointPolygonTest(polygon, centroid, False) >= 0
            previous = self._was_inside.get(tid)

            if previous is False and inside:
                self.entered += 1
            elif previous is True and not inside:
                self.exited += 1
            self._was_inside[tid] = inside

        return CountSnapshot(
            active_tracks=active,
            total_seen=len(self._seen),
            entered=self.entered,
            exited=self.exited,
        )

    def draw(self, frame: np.ndarray, snapshot: CountSnapshot) -> np.ndarray:
        import cv2

        polygon = self.points_for_frame(frame.shape)
        cv2.polylines(frame, [polygon], isClosed=True, color=(37, 99, 235), thickness=2)
        label = (
            f"ROI active: {snapshot.active_tracks} | "
            f"seen: {snapshot.total_seen} | in: {snapshot.entered} | out: {snapshot.exited}"
        )
        cv2.rectangle(frame, (12, 12), (min(frame.shape[1] - 12, 560), 48), (15, 23, 42), -1)
        cv2.putText(frame, label, (22, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        return frame
