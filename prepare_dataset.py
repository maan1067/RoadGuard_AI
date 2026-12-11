from __future__ import annotations

import argparse
from pathlib import Path

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check YOLO detection dataset structure and labels")
    parser.add_argument("--data", default="data/rdd.yaml")
    args = parser.parse_args()
    yaml_path = Path(args.data).resolve()
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    names = config.get("names", {})
    print("Dataset:", root)
    print("Classes:", names)
    errors = 0
    for split in ("train", "val", "test"):
        rel = config.get(split)
        if not rel:
            continue
        image_dir = root / rel
        label_dir = root / "labels" / Path(rel).relative_to("images") if str(rel).startswith("images/") else root / "labels" / split
        if not image_dir.exists():
            if split == "test":
                print(f"{split}: optional split missing")
                continue
            print(f"ERROR {split}: missing image directory {image_dir}")
            errors += 1
            continue
        images = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
        missing = []
        malformed = []
        for img in images:
            label = label_dir / img.relative_to(image_dir).with_suffix(".txt")
            if not label.exists():
                missing.append(img.name)
                continue
            for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                try:
                    cls = int(parts[0]); coords = [float(v) for v in parts[1:]]
                    valid = len(coords) == 4 and all(0 <= x <= 1 for x in coords) and 0 <= cls < len(names)
                except (ValueError, IndexError):
                    valid = False
                if not valid:
                    malformed.append(f"{label.name}:{line_no}")
        print(f"{split}: {len(images)} images, {len(images)-len(missing)} labels, {len(missing)} missing, {len(malformed)} malformed")
        if missing:
            print("  Missing examples:", ", ".join(missing[:5])); errors += len(missing)
        if malformed:
            print("  Malformed examples:", ", ".join(malformed[:5])); errors += len(malformed)
    if errors:
        raise SystemExit(f"Dataset check found {errors} issue(s).")
    print("Dataset structure looks ready for training.")


if __name__ == "__main__":
    main()
