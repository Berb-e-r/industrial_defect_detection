from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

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
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLOv8 model.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained weights, such as models/xxx/weights/best.pt.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(project_root() / "data" / "processed" / "data.yaml"),
        help="YOLO data.yaml path.",
    )
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", type=str, default="0", help="Device, such as 0 / cpu.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold.")
    parser.add_argument(
        "--project",
        type=str,
        default=str(project_root() / "outputs" / "eval"),
        help="Evaluation output directory.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=f"eval_{timestamp_string()}",
        help="Evaluation run name.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).resolve()
    data_path = Path(args.data).resolve()
    project_path = Path(args.project).resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Data config not found: {data_path}")

    output_dir = ensure_dir(project_path / args.name)
    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        project=str(project_path),
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    results_dict = sanitize_for_json(getattr(metrics, "results_dict", {}))
    box_metrics = getattr(metrics, "box", None)
    summary = {
        "model_path": str(model_path),
        "data_path": str(data_path),
        "split": args.split,
        "precision": float(results_dict.get("metrics/precision(B)", getattr(box_metrics, "mp", 0.0))),
        "recall": float(results_dict.get("metrics/recall(B)", getattr(box_metrics, "mr", 0.0))),
        "mAP50": float(results_dict.get("metrics/mAP50(B)", getattr(box_metrics, "map50", 0.0))),
        "mAP50_95": float(results_dict.get("metrics/mAP50-95(B)", getattr(box_metrics, "map", 0.0))),
        "results_dict": results_dict,
        "save_dir": str(output_dir.resolve()),
    }

    summary_json_path = output_dir / "metrics_summary.json"
    summary_csv_path = output_dir / "metrics_summary.csv"
    write_json(summary_json_path, summary)
    pd.DataFrame([summary]).to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

    print("Evaluation finished.")
    print(f"Precision: {summary['precision']:.4f}")
    print(f"Recall: {summary['recall']:.4f}")
    print(f"mAP50: {summary['mAP50']:.4f}")
    print(f"mAP50-95: {summary['mAP50_95']:.4f}")
    print(f"Outputs saved to: {output_dir.resolve()}")
    print("Ultralytics will also save confusion matrix and PR curves to the same folder.")


if __name__ == "__main__":
    main()
