from __future__ import annotations

import argparse
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise ImportError(
        "Ultralytics is not installed. Please run `pip install -r requirements.txt` first."
    ) from exc

try:
    from .utils import ensure_dir, project_root, sanitize_for_json, timestamp_string, write_json
except ImportError:
    from utils import ensure_dir, project_root, sanitize_for_json, timestamp_string, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 for industrial defect detection.")
    parser.add_argument(
        "--data",
        type=str,
        default=str(project_root() / "data" / "processed" / "data.yaml"),
        help="YOLO data.yaml path.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained model path or model name, for example yolov8n.pt.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    parser.add_argument("--device", type=str, default="0", help="Device, such as 0 / cpu.")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience.")
    parser.add_argument("--optimizer", type=str, default="auto", help="Optimizer type.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--project",
        type=str,
        default=str(project_root() / "models"),
        help="Directory for training runs.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=f"steel_defect_yolov8_{timestamp_string()}",
        help="Run name.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {data_path}. Please run src/data_split.py first."
        )

    project_dir = ensure_dir(args.project)
    model = YOLO(args.model)

    train_args = {
        "data": str(data_path),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "lr0": args.lr0,
        "device": args.device,
        "workers": args.workers,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "seed": args.seed,
        "project": str(project_dir),
        "name": args.name,
        "exist_ok": True,
        "verbose": True,
        "plots": True,
    }
    if args.resume:
        train_args["resume"] = True

    results = model.train(**train_args)

    run_dir = Path(project_dir) / args.name
    best_model_path = run_dir / "weights" / "best.pt"
    last_model_path = run_dir / "weights" / "last.pt"
    summary = {
        "data": str(data_path),
        "model": args.model,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "lr0": args.lr0,
        "device": args.device,
        "workers": args.workers,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "seed": args.seed,
        "project": str(project_dir),
        "run_name": args.name,
        "run_dir": str(run_dir.resolve()),
        "best_model_path": str(best_model_path.resolve()) if best_model_path.exists() else "",
        "last_model_path": str(last_model_path.resolve()) if last_model_path.exists() else "",
        "results_dict": sanitize_for_json(getattr(results, "results_dict", {})),
    }
    summary_path = run_dir / "train_summary.json"
    write_json(summary_path, summary)

    print("Training finished.")
    print(f"Run directory: {run_dir.resolve()}")
    print(f"Best model path: {summary['best_model_path'] or 'Not generated'}")
    print(f"Training summary: {summary_path}")


if __name__ == "__main__":
    main()

