from __future__ import annotations

from collections import Counter
from pathlib import Path
import tempfile
import threading
import time
from typing import Callable

import av
import cv2
import numpy as np
from PIL import Image

from detector import predict_batch
from vision_utils import annotate

_INFERENCE_LOCK = threading.Lock()


def _predict_batch_safely(images: list[Image.Image], engine: str, confidence: float) -> list[dict]:
    with _INFERENCE_LOCK:
        return predict_batch(images, engine=engine, confidence=confidence, batch_size=8)


def process_video(
    video_bytes: bytes,
    suffix: str,
    engine: str,
    confidence: float,
    sample_fps: int,
    max_seconds: int,
    progress_callback: Callable[[float], None] | None = None,
) -> tuple[bytes, dict, list[dict]]:
    """Return a silent annotated GIF, running inference in small frame batches."""
    started = time.perf_counter()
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

        batch_images: list[Image.Image] = []
        batch_indices: list[int] = []

        def analyze_batch() -> None:
            if not batch_images:
                return
            predictions = _predict_batch_safely(batch_images, engine=engine, confidence=confidence)
            for image, frame_index, result in zip(batch_images, batch_indices, predictions):
                annotated = annotate(image, result["detections"])
                if max(annotated.size) > 480:
                    annotated.thumbnail((480, 480), Image.Resampling.LANCZOS)
                frames.append(annotated)
                label_counts.update(d["label"] for d in result["detections"])
                per_frame.append({"time_seconds": round(frame_index / source_fps, 2),
                                  "detections": len(result["detections"])})
            batch_images.clear()
            batch_indices.clear()

        index = 0
        progress_interval = max(1, round(source_fps))
        while index < max_source_frames:
            ok = capture.grab()
            if not ok:
                break
            if index % frame_step == 0:
                ok, bgr = capture.retrieve()
                if not ok:
                    break
                height, width = bgr.shape[:2]
                scale = min(1.0, 640 / max(width, height))
                if scale < 1.0:
                    bgr = cv2.resize(bgr, (round(width * scale), round(height * scale)),
                                     interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                batch_images.append(Image.fromarray(rgb))
                batch_indices.append(index)
                if len(batch_images) >= 8:
                    analyze_batch()
            index += 1
            if progress_callback and (index % progress_interval == 0 or index >= max_source_frames):
                # Updating Streamlit for every decoded source frame is itself expensive.
                progress_callback(min(0.90, 0.90 * index / max_source_frames))
        analyze_batch()
        capture.release()

        if not frames:
            raise ValueError("الفيديو لا يحتوي على إطارات قابلة للقراءة.")

        from io import BytesIO
        output = BytesIO()
        if progress_callback:
            progress_callback(0.92)
        palette = frames[0].convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
        indexed_frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
        indexed_frames[0].save(output, format="GIF", save_all=True, append_images=indexed_frames[1:],
                               duration=gif_duration_ms, loop=0, optimize=False, disposal=2)
        if progress_callback:
            progress_callback(1.0)
        stats = {
            "frames_analyzed": len(frames),
            "video_seconds_analyzed": round((per_frame[-1]["time_seconds"] + gif_duration_ms / 1000), 2),
            "sample_fps": sample_fps,
            "detections_by_class": dict(label_counts),
            "total_detections_across_frames": sum(x["detections"] for x in per_frame),
            "processing_seconds": round(time.perf_counter() - started, 1),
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
    result = _predict_batch_safely([image], engine=engine, confidence=confidence)[0]
    annotated = np.asarray(annotate(image, result["detections"]))
    output_frame = av.VideoFrame.from_ndarray(annotated, format="rgb24")
    output_frame.pts = frame.pts
    output_frame.time_base = frame.time_base
    return output_frame
