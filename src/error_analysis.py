from __future__ import annotations

import argparse
from collections import Counter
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
        box_iou,
        draw_box,
        draw_multiline_text,
        ensure_dir,
        load_yolo_labels,
        project_root,
        read_image,
        resolve_class_name,
        resolve_split_dirs,
        result_to_records,
        save_image,
        sanitize_for_json,
        write_json,
        yolo_to_xyxy,
    )
except ImportError:
    from utils import (
        box_iou,
        draw_box,
        draw_multiline_text,
        ensure_dir,
        load_yolo_labels,
        project_root,
        read_image,
        resolve_class_name,
        resolve_split_dirs,
        result_to_records,
        save_image,
        sanitize_for_json,
        write_json,
        yolo_to_xyxy,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze false positives, misses and class confusions.")
    parser.add_argument("--model", type=str, required=True, help="Trained model path.")
    parser.add_argument(
        "--data",
        type=str,
        default=str(project_root() / "data" / "processed" / "data.yaml"),
        help="YOLO data.yaml path.",
    )
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--conf", type=float, default=0.25, help="Prediction confidence threshold.")
    parser.add_argument("--iou-match", type=float, default=0.5, help="IoU threshold for GT-pred matching.")
    parser.add_argument("--device", type=str, default="0", help="Device, such as 0 / cpu.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(project_root() / "outputs" / "badcases"),
        help="Directory to save analysis artifacts.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=20,
        help="Maximum number of visualized bad cases per issue type.",
    )
    return parser.parse_args()


def greedy_match(
    gt_objects: list[dict],
    pred_objects: list[dict],
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Match predictions to ground truth using greedy IoU sorting."""
    candidates: list[tuple[float, int, int]] = []
    for gt_idx, gt_obj in enumerate(gt_objects):
        for pred_idx, pred_obj in enumerate(pred_objects):
            iou_value = box_iou(gt_obj["box"], pred_obj["box"])
            if iou_value >= iou_threshold:
                candidates.append((iou_value, gt_idx, pred_idx))

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []

    for iou_value, gt_idx, pred_idx in sorted(candidates, key=lambda item: item[0], reverse=True):
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)
        matches.append((gt_idx, pred_idx, iou_value))

    return matches


def build_visualization(
    image_path: Path,
    gt_objects: list[dict],
    pred_objects: list[dict],
    misses: list[dict],
    false_positives: list[dict],
    confusions: list[dict],
) -> object:
    """Render GT and predicted boxes on the image."""
    image = read_image(image_path)
    if image is None:
        return None

    canvas = image.copy()
    for gt in gt_objects:
        label = f"GT:{gt['class_name']}"
        canvas = draw_box(canvas, gt["box"], label, (50, 205, 50), thickness=2)

    for pred in pred_objects:
        label = f"Pred:{pred['class_name']} {pred['confidence']:.2f}"
        canvas = draw_box(canvas, pred["box"], label, (60, 80, 230), thickness=2)

    lines = [
        "Legend: GT=green | Pred=red",
        f"Missed: {len(misses)} | False Positive: {len(false_positives)} | Confusion: {len(confusions)}",
    ]
    canvas = draw_multiline_text(canvas, lines)
    return canvas


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    _, images_dir, labels_dir = resolve_split_dirs(args.data, args.split)
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Split directory not found. Images: {images_dir}, Labels: {labels_dir}"
        )

    output_dir = ensure_dir(args.output_dir)
    miss_dir = ensure_dir(output_dir / "missed_detection")
    fp_dir = ensure_dir(output_dir / "false_positive")
    confusion_dir = ensure_dir(output_dir / "class_confusion")

    model = YOLO(str(model_path))
    class_names = model.names

    image_paths = sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if not image_paths:
        raise ValueError(f"No images found in split directory: {images_dir}")

    issue_rows: list[dict] = []
    image_summaries: list[dict] = []
    saved_counts = {"missed_detection": 0, "false_positive": 0, "class_confusion": 0}

    for image_path in image_paths:
        label_path = labels_dir / image_path.relative_to(images_dir).with_suffix(".txt")
        if not label_path.exists():
            continue

        image = read_image(image_path)
        if image is None:
            continue

        image_height, image_width = image.shape[:2]
        gt_labels = load_yolo_labels(label_path)
        gt_objects = [
            {
                "class_id": label.class_id,
                "class_name": resolve_class_name(class_names, label.class_id),
                "box": yolo_to_xyxy(label, image_width=image_width, image_height=image_height),
            }
            for label in gt_labels
        ]

        prediction = model.predict(
            source=image,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]
        pred_objects = [
            {
                **record,
                "box": [record["x1"], record["y1"], record["x2"], record["y2"]],
            }
            for record in result_to_records(prediction, class_names)
        ]

        matches = greedy_match(gt_objects, pred_objects, args.iou_match)
        matched_gt = {item[0] for item in matches}
        matched_pred = {item[1] for item in matches}

        misses: list[dict] = []
        false_positives: list[dict] = []
        confusions: list[dict] = []

        for gt_idx, pred_idx, iou_value in matches:
            gt_obj = gt_objects[gt_idx]
            pred_obj = pred_objects[pred_idx]
            if gt_obj["class_id"] != pred_obj["class_id"]:
                confusions.append(
                    {
                        "image_path": str(image_path),
                        "gt_class": gt_obj["class_name"],
                        "pred_class": pred_obj["class_name"],
                        "iou": float(iou_value),
                        "confidence": float(pred_obj["confidence"]),
                    }
                )

        for gt_idx, gt_obj in enumerate(gt_objects):
            if gt_idx not in matched_gt:
                misses.append(
                    {
                        "image_path": str(image_path),
                        "gt_class": gt_obj["class_name"],
                        "pred_class": "",
                        "iou": 0.0,
                        "confidence": 0.0,
                    }
                )

        for pred_idx, pred_obj in enumerate(pred_objects):
            if pred_idx not in matched_pred:
                false_positives.append(
                    {
                        "image_path": str(image_path),
                        "gt_class": "",
                        "pred_class": pred_obj["class_name"],
                        "iou": 0.0,
                        "confidence": float(pred_obj["confidence"]),
                    }
                )

        for row in misses:
            issue_rows.append({"issue_type": "missed_detection", **row})
        for row in false_positives:
            issue_rows.append({"issue_type": "false_positive", **row})
        for row in confusions:
            issue_rows.append({"issue_type": "class_confusion", **row})

        image_summary = {
            "image_path": str(image_path),
            "gt_count": len(gt_objects),
            "pred_count": len(pred_objects),
            "missed_detection": len(misses),
            "false_positive": len(false_positives),
            "class_confusion": len(confusions),
        }
        image_summaries.append(image_summary)

        if misses or false_positives or confusions:
            visualization = build_visualization(
                image_path=image_path,
                gt_objects=gt_objects,
                pred_objects=pred_objects,
                misses=misses,
                false_positives=false_positives,
                confusions=confusions,
            )
            if visualization is not None:
                if misses and saved_counts["missed_detection"] < args.topk:
                    save_image(miss_dir / image_path.name, visualization)
                    saved_counts["missed_detection"] += 1
                if false_positives and saved_counts["false_positive"] < args.topk:
                    save_image(fp_dir / image_path.name, visualization)
                    saved_counts["false_positive"] += 1
                if confusions and saved_counts["class_confusion"] < args.topk:
                    save_image(confusion_dir / image_path.name, visualization)
                    saved_counts["class_confusion"] += 1

    issue_counter = Counter(row["issue_type"] for row in issue_rows)
    summary = {
        "model_path": str(model_path),
        "data_yaml": str(Path(args.data).resolve()),
        "split": args.split,
        "image_count": len(image_paths),
        "issue_breakdown": dict(issue_counter),
        "saved_badcase_images": saved_counts,
    }

    issues_df = pd.DataFrame(issue_rows)
    image_summary_df = pd.DataFrame(image_summaries)
    if issues_df.empty:
        issues_df = pd.DataFrame(
            columns=["issue_type", "image_path", "gt_class", "pred_class", "iou", "confidence"]
        )
    if image_summary_df.empty:
        image_summary_df = pd.DataFrame(
            columns=[
                "image_path",
                "gt_count",
                "pred_count",
                "missed_detection",
                "false_positive",
                "class_confusion",
            ]
        )

    issues_csv = output_dir / "badcase_details.csv"
    image_summary_csv = output_dir / "badcase_image_summary.csv"
    summary_json = output_dir / "badcase_summary.json"
    summary_md = output_dir / "badcase_report.md"

    issues_df.to_csv(issues_csv, index=False, encoding="utf-8-sig")
    image_summary_df.to_csv(image_summary_csv, index=False, encoding="utf-8-sig")
    write_json(summary_json, sanitize_for_json(summary))

    summary_md.write_text(
        "\n".join(
            [
                "# Bad Case Analysis Report",
                "",
                f"- Model: {model_path}",
                f"- Split: {args.split}",
                f"- Images analyzed: {len(image_paths)}",
                f"- Missed detections: {issue_counter.get('missed_detection', 0)}",
                f"- False positives: {issue_counter.get('false_positive', 0)}",
                f"- Class confusions: {issue_counter.get('class_confusion', 0)}",
                "",
                "## Suggested Next Steps",
                "- Review missed detections and supplement small or low-contrast defect samples.",
                "- Review false positives and add hard negative samples from clean surfaces.",
                "- Review class confusions and refine annotation boundaries for similar defects.",
            ]
        ),
        encoding="utf-8",
    )

    print("Error analysis finished.")
    print(f"Summary JSON: {summary_json}")
    print(f"Issue CSV: {issues_csv}")
    print(f"Missed bad cases folder: {miss_dir}")
    print(f"False positive folder: {fp_dir}")
    print(f"Class confusion folder: {confusion_dir}")


if __name__ == "__main__":
    main()

