"""Convert the Mendeley RGB/mask video pairs to grouped YOLO segmentation data."""
from __future__ import annotations

import argparse
import random
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MASK_HINTS = {"mask", "masks", "annotation", "annotations", "groundtruth", "ground_truth", "gt"}
IMAGE_HINTS = {"rgb", "image", "images", "frame", "frames"}


def _is_mask(path: Path) -> bool:
    parts = {part.lower().replace("-", "_") for part in path.parts}
    return bool(parts & MASK_HINTS) or "mask" in path.stem.lower() or "gt" in path.stem.lower()


def _pair_key(path: Path, root: Path) -> tuple[str, str]:
    rel = path.relative_to(root)
    parents = [p.lower() for p in rel.parts[:-1]]
    for i, part in enumerate(parents):
        if part.replace("-", "_") in MASK_HINTS | IMAGE_HINTS:
            parents[i] = "FRAMES"
    stem = path.stem.lower()
    for token in ("_mask", "-mask", "_rgb", "-rgb", "_gt", "-gt", "_annotation"):
        if stem.endswith(token):
            stem = stem[:-len(token)]
    return "/".join(parents), stem


def _split_and_group(path: Path, root: Path) -> tuple[str | None, str]:
    rel = path.relative_to(root)
    parts = list(rel.parts[:-1])
    split_names = {"train", "val", "valid", "test"}
    split = next((p.lower() for p in parts if p.lower() in split_names), None)
    split = "val" if split == "valid" else split
    if path.suffix.lower() in VIDEO_SUFFIXES:
        group = re.sub(r"(?:[_-](?:rgb|mask|gt))$", "", path.stem, flags=re.I)
    else:
        group_parts = [p for p in parts if p.lower() not in split_names | MASK_HINTS | IMAGE_HINTS]
        group = group_parts[-1] if group_parts else re.sub(r"(?:[_-](?:frame)?\d+)$", "", path.stem, flags=re.I)
    return split, group or path.stem


def _pair_files(source: Path) -> list[tuple[Path, Path, str | None, str]]:
    suffixes = VIDEO_SUFFIXES | IMAGE_SUFFIXES
    files = [p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
    masks: dict[tuple[str, str], Path] = {}
    images: dict[tuple[str, str], Path] = {}
    for path in files:
        target = masks if _is_mask(path) else images
        target.setdefault(_pair_key(path, source), path)
    paired = []
    for key, rgb_path in images.items():
        mask_path = masks.get(key)
        if mask_path is None:
            continue
        split, group = _split_and_group(rgb_path, source)
        paired.append((rgb_path, mask_path, split, group))
    return paired


def _polygon_label(mask: np.ndarray, min_area: int, epsilon_ratio: float) -> str | None:
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    # The source paper defines white as pothole and black as non-pothole.
    binary = np.where(mask >= 128, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = binary.shape
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        epsilon = max(1.0, epsilon_ratio * cv2.arcLength(contour, True))
        points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(points) < 3:
            continue
        coords = []
        for x, y in points:
            coords.extend((min(1.0, max(0.0, x / width)), min(1.0, max(0.0, y / height))))
        polygons.append("0 " + " ".join(f"{value:.6f}" for value in coords))
    return "\n".join(polygons) if polygons else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Extracted Mendeley dataset or zip archive")
    parser.add_argument("--output", type=Path, default=Path("dataset/pothole_seg"))
    parser.add_argument("--stride", type=int, default=4, help="Keep one video frame every N frames")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-area", type=int, default=80, help="Discard tiny mask components in source pixels")
    parser.add_argument("--epsilon-ratio", type=float, default=0.002, help="Polygon simplification ratio")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    source = args.source.resolve()
    if source.is_file() and source.suffix.lower() == ".zip":
        source = source.parent / (source.stem + "_extracted")
        source.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.source.resolve()) as archive:
            root = source.resolve()
            for item in archive.infolist():
                target = (root / item.filename).resolve()
                if not target.is_relative_to(root):
                    raise ValueError(f"Unsafe path in zip archive: {item.filename}")
            archive.extractall(source)
    pairs = _pair_files(source)
    if not pairs:
        raise SystemExit("No RGB/mask video pairs found. Expected split/train/RGB/*.mp4 and split/train/mask/*.mp4.")

    groups: dict[str, list[tuple[Path, Path, str | None, str]]] = {}
    for item in pairs:
        groups.setdefault(item[3], []).append(item)
    group_split = {group: next((item[2] for item in items if item[2]), None)
                   for group, items in groups.items()}
    if any(split is None for split in group_split.values()):
        rng = random.Random(args.seed)
        unassigned = [group for group, split in group_split.items() if split is None]
        rng.shuffle(unassigned)
        n_train, n_val = round(len(unassigned) * .60), round(len(unassigned) * .20)
        generated = {group: "train" for group in unassigned[:n_train]}
        generated.update({group: "val" for group in unassigned[n_train:n_train + n_val]})
        generated.update({group: "test" for group in unassigned[n_train + n_val:]})
        group_split.update({group: split or generated.get(group) for group, split in group_split.items()})

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output folder already contains files: {output}. Choose a new --output path.")
    counts = {split: 0 for split in ("train", "val", "test")}
    positive_counts = {split: 0 for split in ("train", "val", "test")}
    for rgb_path, mask_path, source_split, group in pairs:
        split = source_split or group_split[group]
        if split not in counts:
            raise ValueError(f"Unexpected split name {split!r} for {rgb_path}")
        safe_group = re.sub(r"[^A-Za-z0-9_-]+", "_", group)
        if rgb_path.suffix.lower() in VIDEO_SUFFIXES:
            rgb_cap, mask_cap = cv2.VideoCapture(str(rgb_path)), cv2.VideoCapture(str(mask_path))
            frame_index = 0
            try:
                while True:
                    ok_rgb, rgb_frame = rgb_cap.read()
                    ok_mask, mask_frame = mask_cap.read()
                    if not ok_rgb or not ok_mask:
                        break
                    if frame_index % args.stride == 0:
                        label = _polygon_label(mask_frame, args.min_area, args.epsilon_ratio)
                        name = f"{safe_group}_{frame_index:05d}"
                        image_out = output / "images" / split / f"{name}.jpg"
                        label_out = output / "labels" / split / f"{name}.txt"
                        image_out.parent.mkdir(parents=True, exist_ok=True)
                        label_out.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(image_out), rgb_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        label_out.write_text((label + "\n") if label else "", encoding="utf-8")
                        counts[split] += 1
                        positive_counts[split] += int(label is not None)
                    frame_index += 1
            finally:
                rgb_cap.release()
                mask_cap.release()
        else:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
            label = _polygon_label(mask, args.min_area, args.epsilon_ratio)
            name = f"{safe_group}_{rgb_path.stem}"
            image_out = output / "images" / split / f"{name}.jpg"
            label_out = output / "labels" / split / f"{name}.txt"
            image_out.parent.mkdir(parents=True, exist_ok=True)
            label_out.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(rgb_path) as image:
                image.convert("RGB").save(image_out, quality=95)
            label_out.write_text((label + "\n") if label else "", encoding="utf-8")
            counts[split] += 1
            positive_counts[split] += int(label is not None)

    if not all(counts.values()):
        raise SystemExit(f"At least one split has no usable masks: {counts}")
    output_yaml = (f"path: {output.as_posix()}\ntrain: images/train\nval: images/val\n"
                   "test: images/test\nnames:\n  0: pothole\n")
    (output / "data.yaml").write_text(output_yaml, encoding="utf-8")
    print(f"RGB/mask pairs: {len(pairs)}")
    print(f"Sampled labeled frames (stride={args.stride}): {counts}")
    print(f"Frames with pothole mask: {positive_counts}")
    print(f"Dataset YAML: {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
