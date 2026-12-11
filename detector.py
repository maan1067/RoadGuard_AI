"""Road damage inference: trained YOLO detector with a transparent CV demo fallback."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"
CLASS_NAMES = {0: "pothole", 1: "crack"}


@lru_cache(maxsize=2)
def _load_yolo_model(model_path: str, modified_ns: int, size_bytes: int):
    from ultralytics import YOLO

    return YOLO(model_path)


def _box(x1: int, y1: int, x2: int, y2: int, label: str, confidence: float,
         width: int, height: int, source: str) -> dict[str, Any]:
    return {
        "label": label,
        "confidence": round(float(confidence), 4),
        "bbox": [int(x1), int(y1), int(x2), int(y2)],
        "bbox_normalized": [round(x1 / width, 5), round(y1 / height, 5),
                            round(x2 / width, 5), round(y2 / height, 5)],
        "source": source,
    }


def detect_yolo(image: Image.Image, model_path: Path = MODEL_PATH,
                confidence: float = 0.10) -> list[dict[str, Any]]:
    resolved = model_path.resolve()
    stat = resolved.stat()
    model = _load_yolo_model(str(resolved), stat.st_mtime_ns, stat.st_size)
    arr = np.asarray(image.convert("RGB"))
    result = model.predict(source=arr, conf=confidence, verbose=False)[0]
    width, height = image.size
    detections = []
    if result.boxes is None:
        return detections
    names = result.names
    for row, score, class_id in zip(result.boxes.xyxy.cpu().numpy(),
                                    result.boxes.conf.cpu().numpy(),
                                    result.boxes.cls.cpu().numpy()):
        x1, y1, x2, y2 = map(int, row)
        name = names.get(int(class_id), CLASS_NAMES.get(int(class_id), f"class_{int(class_id)}"))
        detections.append(_box(x1, y1, x2, y2, str(name), float(score), width, height, "YOLOv8"))
    return detections


def detect_opencv(image: Image.Image) -> list[dict[str, Any]]:
    """Explainable heuristic for UI demonstration only; it is not a trained classifier."""
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Restrict search to the lower image where the road commonly appears.
    y0 = int(height * 0.30)
    roi = gray[y0:, :]
    blur = cv2.GaussianBlur(roi, (7, 7), 0)
    dark = cv2.threshold(blur, 65, 255, cv2.THRESH_BINARY_INV)[1]
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output = []
    min_area = max(100, int(width * height * 0.00035))
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if area < min_area or w < 12 or h < 8:
            continue
        # Shape ratio is only a visual heuristic, not a semantic classification.
        label = "crack" if max(w, h) / max(1, min(w, h)) > 3.2 else "pothole"
        score = min(0.65, 0.25 + area / max(1, width * height) * 20)
        output.append(_box(x, y + y0, x + w, y + y0 + h, label, score,
                           width, height, "OpenCV demo heuristic"))
    output.sort(key=lambda item: item["confidence"], reverse=True)
    return output[:30]


def predict(image: Image.Image, engine: str = "auto", confidence: float = 0.10) -> dict[str, Any]:
    if engine not in {"auto", "yolo", "opencv"}:
        raise ValueError("engine must be auto, yolo, or opencv")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    use_yolo = engine == "yolo" or (engine == "auto" and MODEL_PATH.exists())
    if use_yolo and not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained weights not found: {MODEL_PATH}")
    detections = detect_yolo(image, confidence=confidence) if use_yolo else detect_opencv(image)
    summary: dict[str, int] = {name: 0 for name in CLASS_NAMES.values()}
    for item in detections:
        summary[item["label"]] = summary.get(item["label"], 0) + 1
    return {
        "image_size": {"width": image.width, "height": image.height},
        "engine": "YOLOv8" if use_yolo else "OpenCV demo heuristic",
        "detections": detections,
        "summary": summary,
        "warning": None if use_yolo else "نتائج تجريبية توضيحية وليست تنبؤاً بنموذج مدرّب.",
    }
