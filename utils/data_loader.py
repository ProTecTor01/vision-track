from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoSource:
    name: str
    value: str
    source_type: str = "file"

    @property
    def capture_value(self) -> int | str:
        if self.source_type == "camera":
            return int(self.value)
        return self.value


def camera_source(index: int) -> VideoSource:
    return VideoSource(name=f"Camera {index}", value=str(index), source_type="camera")


def sources_from_text(lines: str) -> list[VideoSource]:
    sources: list[VideoSource] = []
    for raw in lines.splitlines():
        value = raw.strip()
        if not value:
            continue
        if value.isdigit() and len(value) <= 2:
            sources.append(camera_source(int(value)))
        else:
            name = Path(value).name if not value.startswith(("http://", "https://", "rtsp://")) else value
            sources.append(VideoSource(name=name, value=value, source_type="url_or_path"))
    return sources


def save_uploaded_videos(uploaded_files: Iterable[Any], target_dir: Path) -> list[VideoSource]:
    target_dir.mkdir(parents=True, exist_ok=True)
    sources: list[VideoSource] = []
    for uploaded in uploaded_files:
        suffix = Path(uploaded.name).suffix or ".mp4"
        safe_name = f"{Path(uploaded.name).stem}_{uuid4().hex[:8]}{suffix}"
        destination = target_dir / safe_name
        with destination.open("wb") as handle:
            handle.write(uploaded.getbuffer())
        sources.append(VideoSource(name=uploaded.name, value=str(destination), source_type="file"))
    return sources


def open_capture(source: VideoSource) -> Any:
    import cv2

    capture = cv2.VideoCapture(source.capture_value)
    if not capture.isOpened():
        LOGGER.error("Video source could not be opened: %s", source.value)
    return capture
