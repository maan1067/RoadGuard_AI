"""Convert RDD2022 Pascal VOC XML annotations to a 2-class or 4-class YOLO dataset."""
from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CLASS_MAPS = {
    "two": {"D00": 1, "D10": 1, "D20": 1, "D40": 0},
    "four": {"D00": 0, "D10": 1, "D20": 2, "D40": 3},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="RDD folder containing JPEGImages and Annotations, or a folder with images/XML")
    parser.add_argument("--output", default="dataset", help="Output YOLO dataset directory")
    parser.add_argument("--class-mode", choices=("two", "four"), default="two",
                        help="merge crack types (two) or keep D00/D10/D20/D40 separate (four)")
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-images", action="store_true", help="Copy images instead of linking them")
    args = parser.parse_args()
    class_map = CLASS_MAPS[args.class_mode]
    if args.val < 0 or args.test < 0 or args.val + args.test >= 1:
        raise SystemExit("val and test fractions must be non-negative and sum to less than 1")

    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    annotation_dirs = [source / "Annotations", source]
    image_dirs = [source / "JPEGImages", source / "images", source]
    image_by_name: dict[str, Path] = {}
    for image_dir in image_dirs:
        if not image_dir.exists():
            continue
        for path in image_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                image_by_name.setdefault(path.name.casefold(), path)
    records = []
    for ann_dir in annotation_dirs:
        if not ann_dir.exists():
            continue
        for xml_path in ann_dir.rglob("*.xml"):
            try:
                root = ET.parse(xml_path).getroot()
                filename = root.findtext("filename") or f"{xml_path.stem}.jpg"
                image_path = image_by_name.get(Path(filename).name.casefold())
                if image_path is None:
                    image_path = next((image_by_name.get(f"{xml_path.stem}{suffix}".casefold())
                                       for suffix in IMAGE_SUFFIXES
                                       if image_by_name.get(f"{xml_path.stem}{suffix}".casefold())), None)
                if image_path is None:
                    continue
                width = int(root.findtext("size/width", "0")); height = int(root.findtext("size/height", "0"))
                if width <= 0 or height <= 0:
                    continue
                labels = []
                for obj in root.findall("object"):
                    source_class = (obj.findtext("name") or "").strip().upper()
                    if source_class not in class_map:
                        continue
                    box = obj.find("bndbox")
                    if box is None:
                        continue
                    x1, y1, x2, y2 = [float(box.findtext(k, "nan")) for k in ("xmin", "ymin", "xmax", "ymax")]
                    # VOC uses 1-based inclusive pixel coordinates; clamp to image extent.
                    x1, x2 = max(0., x1 - 1), min(float(width), x2)
                    y1, y2 = max(0., y1 - 1), min(float(height), y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    xc, yc = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
                    bw, bh = (x2 - x1) / width, (y2 - y1) / height
                    labels.append(f"{class_map[source_class]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                records.append((image_path, labels))
            except (ET.ParseError, ValueError, OSError) as exc:
                print(f"Skip {xml_path}: {exc}")
        if records:
            break
    if not records:
        raise SystemExit("No matching image/XML pairs found. Expected RDD Annotations/ and JPEGImages/ folders.")

    random.Random(args.seed).shuffle(records)
    n = len(records)
    n_test, n_val = int(n * args.test), int(n * args.val)
    splits = {"test": records[:n_test], "val": records[n_test:n_test + n_val], "train": records[n_test + n_val:]}
    for split, rows in splits.items():
        img_out, label_out = output / "images" / split, output / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True); label_out.mkdir(parents=True, exist_ok=True)
        for idx, (image, labels) in enumerate(rows):
            dest = img_out / f"{idx:06d}_{image.name}"
            if args.copy_images:
                shutil.copy2(image, dest)
            else:
                if dest.exists(): dest.unlink()
                try:
                    dest.hardlink_to(image)
                except OSError:
                    # The source and output may be on different drives or filesystems.
                    shutil.copy2(image, dest)
            (label_out / f"{dest.stem}.txt").write_text("\n".join(labels), encoding="utf-8")
    print(f"Converted {n} images to {output}")
    print("Splits:", {key: len(value) for key, value in splits.items()})
    if args.class_mode == "four":
        print("Classes: 0=longitudinal_crack (D00), 1=transverse_crack (D10), 2=alligator_crack (D20), 3=pothole (D40)")
    else:
        print("Classes: 0=pothole (D40), 1=crack (D00/D10/D20)")


if __name__ == "__main__":
    main()
