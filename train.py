from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RoadGuard YOLOv8 detector")
    parser.add_argument("--data", default="data/rdd.yaml")
    parser.add_argument("--weights", default="yolov8n.pt", help="pretrained starting weights")
    parser.add_argument("--output-weights", default="models/best.pt",
                        help="where to save the trained checkpoint (relative to this project by default)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0, help="data-loader processes (0 is safest on Windows)")
    parser.add_argument("--fraction", type=float, default=1.0, help="fraction of training images to use for a quick run")
    parser.add_argument("--device", default="", help="e.g. 0 for CUDA, cpu, or blank for auto")
    parser.add_argument("--eval-split", choices=("val", "test"), default="val",
                        help="dataset split used for the final evaluation")
    args = parser.parse_args()
    config = Path(args.data)
    if not config.exists():
        raise SystemExit(f"Dataset YAML not found: {config}")
    model = YOLO(args.weights)
    project_root = Path(__file__).resolve().parent
    project_dir = project_root / "runs" / "detect"
    model.train(data=str(config), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device or None, project=str(project_dir),
                name="roadguard", exist_ok=True, plots=True, seed=42, workers=args.workers,
                fraction=args.fraction)
    best_weights = Path(model.trainer.best)
    packaged_weights = Path(args.output_weights)
    if not packaged_weights.is_absolute():
        packaged_weights = project_root / packaged_weights
    packaged_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, packaged_weights)

    best_model = YOLO(str(best_weights))
    metrics = best_model.val(data=str(config), split=args.eval_split,
                             imgsz=args.imgsz, device=args.device or None,
                             workers=args.workers)
    print(f"{args.eval_split.title()} metrics:", metrics.results_dict)
    print("Best weights:", packaged_weights.resolve())


if __name__ == "__main__":
    main()
