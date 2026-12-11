"""Fine-tune a pothole instance-segmentation model and evaluate the held-out test split."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/pothole_seg/data.yaml"))
    parser.add_argument("--model", default="yolo26n-seg.pt", help="Ultralytics segmentation checkpoint")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("models/road_damage_pothole_seg.pt"))
    parser.add_argument("--project", type=Path, default=Path("runs/segment"))
    parser.add_argument("--name", default="roadguard_pothole")
    args = parser.parse_args()
    if not args.data.is_file():
        raise SystemExit(f"Dataset YAML not found: {args.data}. Run prepare_pothole_seg.py first.")
    model = YOLO(args.model)
    model.train(data=str(args.data.resolve()), task="segment", epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, workers=args.workers, device=args.device, project=str(args.project),
                name=args.name, seed=42, deterministic=True, patience=20, cache=False, plots=True)
    best = args.project / args.name / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"Training finished without expected best checkpoint: {best}")
    metrics = model.val(data=str(args.data.resolve()), split="test", imgsz=args.imgsz,
                        batch=args.batch, workers=args.workers, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.output)
    print("Held-out test metrics:")
    for key, value in metrics.results_dict.items():
        print(f"  {key}: {value}")
    print(f"Best checkpoint copied to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
