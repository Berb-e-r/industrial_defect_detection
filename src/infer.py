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
    from .utils import (
        ensure_dir,
        project_root,
        read_image,
        result_to_records,
        save_image,
        sanitize_for_json,
        write_json,
    )
except ImportError:
    from utils import (
        ensure_dir,
        project_root,
        read_image,
        result_to_records,
        save_image,
        sanitize_for_json,
        write_json,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on one image or a folder.")
    parser.add_argument("--model", type=str, required=True, help="Path to trained weights.")
    parser.add_argument("--source", type=str, required=True, help="Image path or image folder path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", type=str, default="0", help="Device, such as 0 / cpu.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(project_root() / "outputs" / "infer"),
        help="Output directory for annotated images and prediction tables.",
    )
    return parser.parse_args()


def collect_sources(source_path: Path) -> list[Path]:
    """Collect source images from a file or directory."""
    if source_path.is_file():
        return [source_path]
    if source_path.is_dir():
        return sorted(
            path
            for path in source_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        )
    raise FileNotFoundError(f"Source path does not exist: {source_path}")


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).resolve()
    source_path = Path(args.source).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    output_dir = ensure_dir(args.output_dir)
    model = YOLO(str(model_path))
    image_paths = collect_sources(source_path)
    if not image_paths:
        raise ValueError(f"No images found under source: {source_path}")

    prediction_rows: list[dict] = []
    image_summaries: list[dict] = []

    for image_path in image_paths:
        image = read_image(image_path)
        if image is None:
            print(f"Skip unreadable image: {image_path}")
            continue

        prediction = model.predict(
            source=image,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]
        records = result_to_records(prediction, model.names)
        annotated_image = prediction.plot()
        save_path = output_dir / image_path.name
        save_image(save_path, annotated_image)

        for record in records:
            prediction_rows.append({"image_path": str(image_path), "save_path": str(save_path), **record})

        image_summaries.append(
            {
                "image_path": str(image_path),
                "save_path": str(save_path),
                "detection_count": len(records),
                "classes": ",".join(sorted({record["class_name"] for record in records})) if records else "",
            }
        )

    prediction_df = pd.DataFrame(prediction_rows)
    summary_df = pd.DataFrame(image_summaries)
    if prediction_df.empty:
        prediction_df = pd.DataFrame(
            columns=[
                "image_path",
                "save_path",
                "class_id",
                "class_name",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
            ]
        )
    if summary_df.empty:
        summary_df = pd.DataFrame(columns=["image_path", "save_path", "detection_count", "classes"])

    prediction_csv = output_dir / "predictions.csv"
    summary_csv = output_dir / "infer_summary.csv"
    prediction_df.to_csv(prediction_csv, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    summary_json = output_dir / "infer_summary.json"
    write_json(
        summary_json,
        sanitize_for_json(
            {
                "model_path": str(model_path),
                "source_path": str(source_path),
                "image_count": len(image_summaries),
                "prediction_count": len(prediction_rows),
                "output_dir": str(output_dir.resolve()),
            }
        ),
    )

    print("Inference finished.")
    print(f"Annotated images saved to: {output_dir.resolve()}")
    print(f"Prediction table: {prediction_csv}")
    print(f"Summary table: {summary_csv}")


if __name__ == "__main__":
    main()

