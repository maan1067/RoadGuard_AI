"""Road damage inference: trained YOLO detector with a transparent CV demo fallback."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CANDIDATE_MODEL_PATH = ROOT / "models" / "road_damage_yolo26s.pt"
FINETUNED_4CLASS_MODEL_PATH = ROOT / "models" / "road_damage_4class.pt"
POTHOLE_SEGMENT_MODEL_PATH = ROOT / "models" / "road_damage_pothole_seg.pt"
BASELINE_MODEL_PATH = ROOT / "models" / "best.pt"
if FINETUNED_4CLASS_MODEL_PATH.exists():
    MODEL_PATH = FINETUNED_4CLASS_MODEL_PATH
    MODEL_NAME = "RoadGuard YOLO26s fine-tuned (4 classes)"
elif CANDIDATE_MODEL_PATH.exists():
    MODEL_PATH = CANDIDATE_MODEL_PATH
    MODEL_NAME = "YOLO26s RDD-FRDC"
else:
    MODEL_PATH = BASELINE_MODEL_PATH
    MODEL_NAME = "YOLOv8 baseline"
DEFAULT_CONFIDENCE = 0.15 if MODEL_PATH != BASELINE_MODEL_PATH else 0.35
CLASS_NAMES = {0: "pothole", 1: "crack"}
DETAILED_DAMAGE_CLASSES = ("pothole", "longitudinal_crack", "transverse_crack", "alligator_crack")
ACTIVE_CLASS_KEYS = (DETAILED_DAMAGE_CLASSES if MODEL_PATH in {CANDIDATE_MODEL_PATH, FINETUNED_4CLASS_MODEL_PATH}
                     else ("pothole", "crack"))


def class_keys_for_engine(engine: str) -> tuple[str, ...]:
    if engine == "opencv" or (engine == "auto" and not MODEL_PATH.exists()):
        return "pothole", "crack"
    return ACTIVE_CLASS_KEYS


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


def _decode_yolo_result(result: Any, image: Image.Image) -> list[dict[str, Any]]:
    width, height = image.size
    detections = []
    if result.boxes is None:
        return detections
    names = result.names
    for row, score, class_id in zip(result.boxes.xyxy.cpu().numpy(),
                                    result.boxes.conf.cpu().numpy(),
                                    result.boxes.cls.cpu().numpy()):
        x1, y1, x2, y2 = map(int, row)
        name = str(names.get(int(class_id), CLASS_NAMES.get(int(class_id), f"class_{int(class_id)}")))
        normalized = name.lower()
        if "pothole" in normalized or "d40" in normalized:
            label = "pothole"
        elif "longitudinal" in normalized or "d00" in normalized:
            label = "longitudinal_crack"
        elif "transverse" in normalized or "d10" in normalized:
            label = "transverse_crack"
        elif "alligator" in normalized or "d20" in normalized:
            label = "alligator_crack"
        elif "crack" in normalized:
            label = "crack"  # compatibility with the two-class baseline
        else:
            label = CLASS_NAMES.get(int(class_id), name)
        detections.append(_box(x1, y1, x2, y2, label, float(score), width, height, MODEL_NAME))
    return detections


def detect_yolo_batch(images: list[Image.Image], model_path: Path | None = None,
                      confidence: float = DEFAULT_CONFIDENCE, batch_size: int = 8,
                      image_size: int = 640) -> list[list[dict[str, Any]]]:
    if not images:
        return []
    resolved = (model_path or MODEL_PATH).resolve()
    stat = resolved.stat()
    model = _load_yolo_model(str(resolved), stat.st_mtime_ns, stat.st_size)
    # Ultralytics treats NumPy arrays as BGR, while PIL images are RGB.
    # Passing PIL avoids silently reversing red/blue channels during inference.
    results = model.predict(source=[image.convert("RGB") for image in images],
                            conf=confidence, imgsz=image_size, batch=min(batch_size, len(images)),
                            verbose=False)
    detections = [_decode_yolo_result(result, image) for result, image in zip(results, images)]
    if model_path is None and POTHOLE_SEGMENT_MODEL_PATH.is_file():
        seg_stat = POTHOLE_SEGMENT_MODEL_PATH.stat()
        seg_model = _load_yolo_model(str(POTHOLE_SEGMENT_MODEL_PATH.resolve()),
                                     seg_stat.st_mtime_ns, seg_stat.st_size)
        seg_results = seg_model.predict(source=[image.convert("RGB") for image in images],
                                        conf=confidence, imgsz=image_size,
                                        batch=min(batch_size, len(images)), verbose=False)
        for index, (result, image) in enumerate(zip(seg_results, images)):
            segmented = _decode_pothole_segmentation(result, image)
            if segmented:
                detections[index] = [item for item in detections[index] if item["label"] != "pothole"]
                detections[index].extend(segmented)
    return detections


def _decode_pothole_segmentation(result: Any, image: Image.Image) -> list[dict[str, Any]]:
    if result.boxes is None or result.masks is None:
        return []
    width, height = image.size
    output = []
    names = result.names
    polygons = result.masks.xy
    for i, (row, score, class_id) in enumerate(zip(result.boxes.xyxy.cpu().numpy(),
                                                   result.boxes.conf.cpu().numpy(),
                                                   result.boxes.cls.cpu().numpy())):
        name = str(names.get(int(class_id), "pothole")).lower()
        if "pothole" not in name and int(class_id) != 0:
            continue
        polygon = polygons[i] if i < len(polygons) else []
        points = [[int(x), int(y)] for x, y in polygon]
        if len(points) < 3:
            continue
        x1, y1, x2, y2 = map(int, row)
        item = _box(x1, y1, x2, y2, "pothole", float(score), width, height,
                    "RoadGuard pothole segmentation")
        item["segmentation"] = points
        output.append(item)
    return output


def detect_yolo(image: Image.Image, model_path: Path | None = None,
                confidence: float = DEFAULT_CONFIDENCE) -> list[dict[str, Any]]:
    return detect_yolo_batch([image], model_path=model_path, confidence=confidence)[0]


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


def _prediction_result(image: Image.Image, detections: list[dict[str, Any]], use_yolo: bool) -> dict[str, Any]:
    class_keys = ACTIVE_CLASS_KEYS if use_yolo else ("pothole", "crack")
    summary: dict[str, int] = {name: 0 for name in class_keys}
    for item in detections:
        summary[item["label"]] = summary.get(item["label"], 0) + 1
    return {
        "image_size": {"width": image.width, "height": image.height},
        "engine": (MODEL_NAME + (" + pothole segmentation" if POTHOLE_SEGMENT_MODEL_PATH.is_file() else "")
                   if use_yolo else "OpenCV demo heuristic"),
        "detections": detections,
        "summary": summary,
        "warning": None if use_yolo else "نتائج تجريبية توضيحية وليست تنبؤاً بنموذج مدرّب.",
    }


def predict_batch(images: list[Image.Image], engine: str = "auto", confidence: float = DEFAULT_CONFIDENCE,
                  batch_size: int = 8, image_size: int = 640) -> list[dict[str, Any]]:
    if engine not in {"auto", "yolo", "opencv"}:
        raise ValueError("engine must be auto, yolo, or opencv")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    use_yolo = engine == "yolo" or (engine == "auto" and MODEL_PATH.exists())
    if use_yolo and not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained weights not found: {MODEL_PATH}")
    if use_yolo:
        detections_batch = detect_yolo_batch(images, confidence=confidence, batch_size=batch_size,
                                             image_size=image_size)
    else:
        detections_batch = [detect_opencv(image) for image in images]
    return [_prediction_result(image, detections, use_yolo)
            for image, detections in zip(images, detections_batch)]


def predict(image: Image.Image, engine: str = "auto", confidence: float = DEFAULT_CONFIDENCE) -> dict[str, Any]:
    return predict_batch([image], engine=engine, confidence=confidence)[0]
