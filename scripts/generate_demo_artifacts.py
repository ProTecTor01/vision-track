from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT_DIR / "reports"
DEMO_DIR = REPORTS_DIR / "demo_results"


def draw_frame(index: int, width: int = 960, height: int = 540) -> np.ndarray:
    frame = np.full((height, width, 3), (248, 250, 252), dtype=np.uint8)
    cv2.rectangle(frame, (172, 96), (788, 454), (37, 99, 235), 2)
    cv2.putText(frame, "VisionTrack ROI counting demo", (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 23, 42), 2)

    people = [
        (110 + index * 6, 160, 76, 178, 1),
        (760 - index * 4, 210, 70, 166, 2),
        (390, 120 + index * 3, 72, 172, 3),
    ]
    for x, y, w, h, track_id in people:
        color = (34, 197, 94) if 172 < x < 788 else (14, 165, 233)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
        cv2.circle(frame, (x + w // 2, y + h // 2), 5, color, -1)
        cv2.rectangle(frame, (x, y - 26), (x + 150, y), color, -1)
        cv2.putText(frame, f"ID {track_id} person", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 23, 42), 1)

    cv2.rectangle(frame, (28, 486), (560, 526), (15, 23, 42), -1)
    cv2.putText(frame, "ROI counting demo | in 2 | out 1", (42, 512), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
    return frame


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEMO_DIR / "roi_counting_example.png"), draw_frame(24))

    output = DEMO_DIR / "multi_stream_demo.mp4"
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 12, (960, 540))
    for idx in range(72):
        writer.write(draw_frame(idx))
    writer.release()


if __name__ == "__main__":
    main()
