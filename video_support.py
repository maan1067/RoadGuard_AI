from __future__ import annotations

from collections import Counter
from fractions import Fraction
from pathlib import Path
import tempfile
import threading
import time
from typing import Callable

import av
import cv2
import numpy as np
from PIL import Image

from detector import class_keys_for_engine, predict_batch
from vision_utils import annotate

_INFERENCE_LOCK = threading.Lock()


def _predict_batch_safely(images: list[Image.Image], engine: str, confidence: float,
                          image_size: int = 480) -> list[dict]:
    with _INFERENCE_LOCK:
        return predict_batch(images, engine=engine, confidence=confidence, batch_size=8, image_size=image_size)


def process_video(
    video_bytes: bytes | Path,
    suffix: str,
    engine: str,
    confidence: float,
    sample_fps: int,
    max_seconds: int,
    progress_callback: Callable[[float], None] | None = None,
    image_size: int = 480,
) -> tuple[bytes, dict, list[dict]]:
    """Return a silent H.264 MP4 with smooth playback and sampled detections."""
    started = time.perf_counter()
    temp_path: str | None = None
    output_path: str | None = None
    capture: cv2.VideoCapture | None = None
    render_capture: cv2.VideoCapture | None = None
    output_container = None
    try:
        if isinstance(video_bytes, Path):
            temp_path = str(video_bytes.resolve())
        else:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                temp_file.write(video_bytes)
                temp_path = temp_file.name

        capture = cv2.VideoCapture(temp_path)
        if not capture.isOpened():
            raise ValueError("تعذر فتح الفيديو. جرّب MP4 بترميز H.264 أو AVI.")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(source_fps) or source_fps <= 0:
            source_fps = 30.0
        source_fps = min(source_fps, 120.0)
        source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        max_source_frames = max(1, min(source_frames or int(source_fps * max_seconds),
                                       int(source_fps * max_seconds)))
        frame_step = max(1, round(source_fps / sample_fps))

        per_frame: list[dict] = []
        label_counts: Counter[str] = Counter({name: 0 for name in class_keys_for_engine(engine)})
        detections_by_frame: dict[int, list[dict]] = {}

        batch_images: list[Image.Image] = []
        batch_indices: list[int] = []

        def analyze_batch() -> None:
            if not batch_images:
                return
            predictions = _predict_batch_safely(batch_images, engine=engine, confidence=confidence,
                                                image_size=image_size)
            for frame_index, result in zip(batch_indices, predictions):
                detections = result["detections"]
                detections_by_frame[frame_index] = detections
                label_counts.update(d["label"] for d in detections)
                per_frame.append({"time_seconds": round(frame_index / source_fps, 2),
                                  "detections": len(detections)})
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
                progress_callback(min(0.55, 0.55 * index / max_source_frames))
        analyze_batch()
        capture.release()
        capture = None

        if not detections_by_frame:
            raise ValueError("الفيديو لا يحتوي على إطارات قابلة للقراءة.")

        render_capture = cv2.VideoCapture(temp_path)
        if not render_capture.isOpened():
            raise ValueError("تعذر إعادة فتح الفيديو لتجهيز نسخة MP4 الناتجة.")
        source_width = int(render_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(render_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if source_width < 2 or source_height < 2:
            raise ValueError("تعذر تحديد أبعاد الفيديو.")

        scale = min(1.0, 960 / max(source_width, source_height))
        output_width = max(2, int(source_width * scale) // 2 * 2)
        output_height = max(2, int(source_height * scale) // 2 * 2)
        output_stride = max(1, round(source_fps / 30))
        output_fps = Fraction(source_fps / output_stride).limit_denominator(1001)

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as output_file:
            output_path = output_file.name
        output_container = av.open(output_path, mode="w", format="mp4")
        stream = output_container.add_stream("libx264", rate=output_fps)
        stream.width = output_width
        stream.height = output_height
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "27"}
        frame_time_base = Fraction(output_fps.denominator, output_fps.numerator)
        stream.time_base = frame_time_base

        current_detections: list[dict] = []
        frame_index = 0
        encoded_index = 0
        while frame_index < max_source_frames:
            ok, bgr = render_capture.read()
            if not ok:
                break
            if frame_index in detections_by_frame:
                current_detections = detections_by_frame[frame_index]

            if frame_index % output_stride == 0:
                if bgr.shape[1] != output_width or bgr.shape[0] != output_height:
                    bgr = cv2.resize(bgr, (output_width, output_height), interpolation=cv2.INTER_AREA)
                scaled_detections = []
                for detection in current_detections:
                    normalized = detection.get("bbox_normalized")
                    if normalized:
                        x1, y1, x2, y2 = normalized
                        scaled_detections.append({**detection, "bbox": [
                            round(x1 * output_width), round(y1 * output_height),
                            round(x2 * output_width), round(y2 * output_height),
                        ]})
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                annotated = annotate(image, scaled_detections)
                output_frame = av.VideoFrame.from_ndarray(np.asarray(annotated), format="rgb24")
                output_frame.pts = encoded_index
                output_frame.time_base = frame_time_base
                for packet in stream.encode(output_frame):
                    output_container.mux(packet)
                encoded_index += 1

            frame_index += 1
            progress_interval = max(1, round(source_fps))
            if progress_callback and (frame_index % progress_interval == 0 or frame_index >= max_source_frames):
                progress_callback(min(0.99, 0.55 + 0.44 * frame_index / max_source_frames))

        for packet in stream.encode():
            output_container.mux(packet)
        output_container.close()
        output_container = None
        render_capture.release()
        render_capture = None
        if progress_callback:
            progress_callback(1.0)
        stats = {
            "frames_analyzed": len(per_frame),
            "output_frames": encoded_index,
            "video_seconds_analyzed": round(frame_index / source_fps, 2),
            "sample_fps": sample_fps,
            "image_size": image_size,
            "output_fps": round(float(output_fps), 2),
            "detections_by_class": dict(label_counts),
            "total_detections_across_frames": sum(x["detections"] for x in per_frame),
            "processing_seconds": round(time.perf_counter() - started, 1),
        }
        return Path(output_path).read_bytes(), stats, per_frame
    finally:
        if capture is not None:
            capture.release()
        if render_capture is not None:
            render_capture.release()
        if output_container is not None:
            output_container.close()
        if temp_path and not isinstance(video_bytes, Path):
            Path(temp_path).unlink(missing_ok=True)
        if output_path:
            Path(output_path).unlink(missing_ok=True)


def live_frame_callback(frame: av.VideoFrame, engine: str, confidence: float) -> av.VideoFrame:
    rgb = frame.to_ndarray(format="rgb24")
    image = Image.fromarray(rgb)
    result = _predict_batch_safely([image], engine=engine, confidence=confidence)[0]
    annotated = np.asarray(annotate(image, result["detections"]))
    output_frame = av.VideoFrame.from_ndarray(annotated, format="rgb24")
    output_frame.pts = frame.pts
    output_frame.time_base = frame.time_base
    return output_frame
