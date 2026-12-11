from __future__ import annotations

from collections import Counter
from pathlib import Path
import tempfile
import threading
from typing import Callable

import av
import cv2
import numpy as np
from PIL import Image

from detector import predict
from vision_utils import annotate

_INFERENCE_LOCK = threading.Lock()


def _predict_safely(image: Image.Image, engine: str, confidence: float) -> dict:
    with _INFERENCE_LOCK:
        return predict(image, engine=engine, confidence=confidence)


def process_video(
    video_bytes: bytes,
    suffix: str,
    engine: str,
    confidence: float,
    sample_fps: int,
    max_seconds: int,
    progress_callback: Callable[[float], None] | None = None,
) -> tuple[bytes, dict, list[dict]]:
    """Return a silent annotated GIF sampled from the uploaded video."""
    temp_path: str | None = None
    capture: cv2.VideoCapture | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(video_bytes)
            temp_path = temp_file.name

        capture = cv2.VideoCapture(temp_path)
        if not capture.isOpened():
            raise ValueError("تعذر فتح الفيديو. جرّب MP4 بترميز H.264 أو AVI.")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(source_fps) or source_fps <= 0:
            source_fps = 30.0
        source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        max_source_frames = max(1, min(source_frames or int(source_fps * max_seconds),
                                       int(source_fps * max_seconds)))
        frame_step = max(1, round(source_fps / sample_fps))
        gif_duration_ms = max(100, round(frame_step * 1000 / source_fps))

        frames: list[Image.Image] = []
        per_frame: list[dict] = []
        label_counts: Counter[str] = Counter()
        index = 0
        while index < max_source_frames:
            ok, bgr = capture.read()
            if not ok:
                break
            if index % frame_step == 0:
                height, width = bgr.shape[:2]
                scale = min(1.0, 640 / max(width, height))
                if scale < 1.0:
                    bgr = cv2.resize(bgr, (round(width * scale), round(height * scale)),
                                     interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                result = _predict_safely(image, engine=engine, confidence=confidence)
                frames.append(annotate(image, result["detections"]).convert("P", palette=Image.Palette.ADAPTIVE))
                label_counts.update(d["label"] for d in result["detections"])
                per_frame.append({"time_seconds": round(index / source_fps, 2),
                                  "detections": len(result["detections"])})
            index += 1
            if progress_callback:
                progress_callback(min(1.0, index / max_source_frames))
        capture.release()

        if not frames:
            raise ValueError("الفيديو لا يحتوي على إطارات قابلة للقراءة.")

        from io import BytesIO
        output = BytesIO()
        frames[0].save(output, format="GIF", save_all=True, append_images=frames[1:],
                       duration=gif_duration_ms, loop=0, optimize=True, disposal=2)
        stats = {
            "frames_analyzed": len(frames),
            "video_seconds_analyzed": round((per_frame[-1]["time_seconds"] + gif_duration_ms / 1000), 2),
            "sample_fps": sample_fps,
            "detections_by_class": dict(label_counts),
            "total_detections_across_frames": sum(x["detections"] for x in per_frame),
        }
        return output.getvalue(), stats, per_frame
    finally:
        if capture is not None:
            capture.release()
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def live_frame_callback(frame: av.VideoFrame, engine: str, confidence: float) -> av.VideoFrame:
    rgb = frame.to_ndarray(format="rgb24")
    image = Image.fromarray(rgb)
    result = _predict_safely(image, engine=engine, confidence=confidence)
    annotated = np.asarray(annotate(image, result["detections"]))
    output_frame = av.VideoFrame.from_ndarray(annotated, format="rgb24")
    output_frame.pts = frame.pts
    output_frame.time_base = frame.time_base
    return output_frame
