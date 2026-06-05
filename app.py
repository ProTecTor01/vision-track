from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=LOG_DIR / "app_errors.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger("vision-track")


def _check_python_version() -> tuple[bool, str]:
    if (3, 10) <= sys.version_info[:2] <= (3, 12):
        return True, ""
    version = ".".join(str(part) for part in sys.version_info[:3])
    return False, f"Python {version} is not supported. Use Python 3.10, 3.11, or 3.12."


def _check_dependencies() -> tuple[bool, str]:
    missing: list[str] = []
    for module_name, package_name in [
        ("torch", "torch"),
        ("cv2", "opencv-python-headless"),
        ("supervision", "supervision"),
        ("ultralytics", "ultralytics"),
        ("numpy", "numpy"),
    ]:
        try:
            __import__(module_name)
        except Exception:
            missing.append(package_name)
    if missing:
        return False, ", ".join(missing)
    return True, ""


@st.cache_resource(show_spinner="Loading YOLO model...")
def load_detector(confidence: float, iou: float, image_size: int, prefer_cuda: bool):
    from models import DetectorConfig, YoloPersonDetector

    return YoloPersonDetector(
        DetectorConfig(
            confidence=confidence,
            iou=iou,
            image_size=image_size,
            prefer_cuda=prefer_cuda,
        )
    )


def read_metrics() -> dict[str, float]:
    import json

    metrics_path = ROOT_DIR / "reports" / "performance_metrics.json"
    if not metrics_path.exists():
        return {}
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception as exc:
        LOGGER.error("Could not read metrics file: %s", exc)
        return {}


def build_sources(uploaded_files, text_sources: str):
    from utils.data_loader import VideoSource, save_uploaded_videos, sources_from_text

    upload_dir = ROOT_DIR / "data" / "raw_videos" / "uploads"
    raw_sources = save_uploaded_videos(uploaded_files or [], upload_dir)
    raw_sources.extend(sources_from_text(text_sources))
    unique: dict[str, VideoSource] = {}
    for source in raw_sources:
        unique[f"{source.name}:{source.value}"] = source

    display_counts: dict[str, int] = {}
    sources = []
    for source in unique.values():
        count = display_counts.get(source.name, 0)
        display_counts[source.name] = count + 1
        display_name = source.name if count == 0 else f"{source.name} ({count + 1})"
        sources.append(VideoSource(name=display_name, value=source.value, source_type=source.source_type))
    return sources


def parse_roi_points(mode: str, custom_text: str) -> list[tuple[float, float]] | None:
    if mode == "Full frame":
        return [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    if mode != "Custom polygon":
        return None

    points: list[tuple[float, float]] = []
    for line_number, raw_line in enumerate(custom_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.replace(";", ",").split(",")]
        if len(parts) != 2:
            raise ValueError(f"ROI line {line_number} must contain exactly two values: x,y")
        points.append((float(parts[0]), float(parts[1])))

    if len(points) < 3:
        raise ValueError("Custom ROI must contain at least three points.")
    return points


def run_processing(sources, settings: dict[str, object]) -> None:
    import cv2
    from models import get_device_name
    from utils.data_loader import open_capture
    from utils.multi_stream_tracking_helpers import StreamProcessor

    detector = load_detector(
        float(settings["confidence"]),
        float(settings["iou"]),
        int(settings["image_size"]),
        bool(settings["prefer_cuda"]),
    )
    st.info(f"Runtime device: {detector.device} | CUDA available: {get_device_name(True) == 'cuda'}")

    captures = {}
    processors = {}
    placeholders = {}
    stat_boxes = {}
    active_sources = []
    roi_points = settings.get("roi_points")

    for source in sources:
        capture = open_capture(source)
        if not capture.isOpened():
            st.warning(f"Source is unavailable and was skipped: {source.name}")
            continue
        captures[source.name] = capture
        processors[source.name] = StreamProcessor(
            source.name,
            detector,
            max_width=int(settings["max_width"]),
            roi_points=roi_points if isinstance(roi_points, list) else None,
            lost_track_buffer=int(settings["track_memory_frames"]),
        )
        placeholders[source.name] = st.empty()
        stat_boxes[source.name] = st.empty()
        active_sources.append(source)

    if not active_sources:
        st.warning("No valid video sources are open.")
        return

    max_frames = int(settings["max_frames"])
    frame_skip = max(1, int(settings["frame_skip"]))
    target_delay = 1.0 / max(1, int(settings["target_fps"]))

    try:
        for frame_index in range(max_frames):
            loop_started = time.perf_counter()
            any_open = False

            for source in active_sources:
                capture = captures[source.name]
                ok, frame = capture.read()
                if not ok:
                    stat_boxes[source.name].warning(f"{source.name}: stream ended or frame could not be read.")
                    continue
                any_open = True
                if frame_index % frame_skip != 0:
                    continue

                processor = processors[source.name]
                try:
                    output, stats = processor.process(
                        frame,
                        confidence=float(settings["confidence"]),
                        iou=float(settings["iou"]),
                        enable_detection=bool(settings[f"{source.name}:detection"]),
                        enable_tracking=bool(settings[f"{source.name}:tracking"]),
                        enable_counting=bool(settings[f"{source.name}:counting"]),
                    )
                    rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
                    placeholders[source.name].image(rgb, channels="RGB", use_container_width=True)
                    stat_boxes[source.name].caption(
                        f"{source.name}: {stats.detections} detections, "
                        f"{stats.active_tracks} active tracks, {stats.fps:.1f} FPS, "
                        f"{stats.latency_ms:.0f} ms latency"
                    )
                except Exception as exc:
                    LOGGER.exception("Processing failed for %s", source.name)
                    stat_boxes[source.name].error(f"{source.name}: processing error: {exc}")

            if not any_open:
                break

            elapsed = time.perf_counter() - loop_started
            if elapsed < target_delay:
                time.sleep(target_delay - elapsed)
    finally:
        for capture in captures.values():
            capture.release()


def main() -> None:
    st.set_page_config(page_title="VisionTrack", layout="wide")
    st.title("VisionTrack")
    st.caption("Real-time person detection, tracking, ROI counting, and multi-stream monitoring.")

    python_ok, python_message = _check_python_version()
    if not python_ok:
        st.error(python_message)
        st.code(
            "python3.12 -m venv .venv\n"
            "source .venv/bin/activate  # Linux/macOS\n"
            ".\\.venv\\Scripts\\Activate.ps1  # Windows PowerShell\n"
            "python -m pip install -r requirements.txt",
            language="bash",
        )
        st.stop()

    dependencies_ok, missing = _check_dependencies()
    if not dependencies_ok:
        st.error(f"Missing runtime packages: {missing}")
        st.code("python -m pip install -r requirements.txt", language="bash")
        st.stop()

    metrics = read_metrics()
    if metrics:
        cols = st.columns(5)
        labels = [
            ("Precision", "detection_precision"),
            ("Recall", "detection_recall"),
            ("F1", "f1_score"),
            ("Avg FPS", "average_fps_per_stream"),
            ("Latency ms", "average_latency_ms"),
        ]
        for col, (label, key) in zip(cols, labels):
            value = metrics.get(key)
            col.metric(label, "n/a" if value is None else value)

    with st.sidebar:
        st.header("Sources")
        uploaded_files = st.file_uploader(
            "Upload video files",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            accept_multiple_files=True,
        )
        text_sources = st.text_area(
            "Camera indexes, local paths, RTSP/HTTP URLs",
            value="",
            placeholder="0\n/path/to/video.mp4\nrtsp://user:pass@host/stream",
        )

        st.header("Detection")
        settings: dict[str, object] = {
            "confidence": st.slider("Confidence", 0.05, 0.95, 0.35, 0.05),
            "iou": st.slider("IoU threshold", 0.10, 0.90, 0.50, 0.05),
            "image_size": st.select_slider("YOLO image size", options=[320, 480, 640, 960], value=320),
            "prefer_cuda": st.toggle("Use CUDA/MPS when available", value=True),
            "max_width": st.select_slider("Render width limit", options=[480, 720, 960, 1280], value=960),
            "target_fps": st.slider("Target UI FPS", 1, 30, 12),
            "frame_skip": st.slider("Process every Nth frame", 1, 8, 1),
            "track_memory_frames": st.slider("Track memory frames", 15, 180, 90, 15),
            "max_frames": st.number_input("Max frames per run", min_value=1, max_value=100000, value=600, step=50),
        }

        st.header("ROI")
        roi_mode = st.selectbox("ROI mode", ["Centered rectangle", "Full frame", "Custom polygon"])
        custom_roi_text = ""
        if roi_mode == "Custom polygon":
            custom_roi_text = st.text_area(
                "ROI points",
                value="0.18,0.18\n0.82,0.18\n0.82,0.84\n0.18,0.84",
                help="Use normalized x,y values from 0 to 1 or absolute pixel coordinates, one point per line.",
            )
        try:
            settings["roi_points"] = parse_roi_points(roi_mode, custom_roi_text)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    sources = build_sources(uploaded_files, text_sources)
    if not sources:
        st.info("Upload one or more videos, add a camera index such as 0, or paste stream URLs in the sidebar.")
        st.stop()

    st.subheader("Stream Controls")
    control_cols = st.columns(min(3, len(sources)))
    for index, source in enumerate(sources):
        with control_cols[index % len(control_cols)]:
            st.write(source.name)
            settings[f"{source.name}:counting"] = st.toggle("ROI counting", value=True, key=f"{source.name}-cnt")
            tracking_enabled = st.toggle(
                "Tracking",
                value=True,
                disabled=bool(settings[f"{source.name}:counting"]),
                key=f"{source.name}-trk",
                help="ROI counting requires stable track IDs, so tracking is forced while counting is enabled.",
            )
            settings[f"{source.name}:tracking"] = True if settings[f"{source.name}:counting"] else tracking_enabled
            detection_required = bool(settings[f"{source.name}:tracking"] or settings[f"{source.name}:counting"])
            detection_enabled = st.toggle(
                "Detection",
                value=True,
                disabled=detection_required,
                key=f"{source.name}-det",
                help="Tracking and ROI counting require detections, so detection is forced while either one is enabled.",
            )
            settings[f"{source.name}:detection"] = True if detection_required else detection_enabled

    if st.button("Start processing", type="primary"):
        run_processing(sources, settings)


if __name__ == "__main__":
    main()
