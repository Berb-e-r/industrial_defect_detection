from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

try:
    from .utils import (
        build_pair_maps,
        ensure_dir,
        load_yolo_labels,
        project_root,
        read_classes,
        read_image,
        sanitize_for_json,
        validate_label_record,
        write_json,
    )
except ImportError:
    from utils import (
        build_pair_maps,
        ensure_dir,
        load_yolo_labels,
        project_root,
        read_classes,
        read_image,
        sanitize_for_json,
        validate_label_record,
        write_json,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check raw dataset quality for YOLOv8 training.")
    parser.add_argument(
        "--raw-images",
        type=str,
        default=str(project_root() / "data" / "raw" / "images"),
        help="Raw image directory.",
    )
    parser.add_argument(
        "--raw-labels",
        type=str,
        default=str(project_root() / "data" / "raw" / "labels"),
        help="Raw label directory in YOLO txt format.",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default=",".join(read_classes(None)),
        help="Comma-separated class names or a file path.",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default=str(project_root() / "data" / "dataset_report"),
        help="Directory to save dataset reports.",
    )
    return parser.parse_args()


def inspect_pair(
    image_path: Path,
    label_path: Path,
    class_count: int,
) -> tuple[list[dict], int, tuple[int, int] | None]:
    """Inspect a single image-label pair and collect issues."""
    issues: list[dict] = []
    object_count = 0
    image_shape: tuple[int, int] | None = None

    image = read_image(image_path)
    if image is None:
        issues.append(
            {
                "issue_type": "corrupted_image",
                "image_path": str(image_path),
                "label_path": str(label_path),
                "detail": "Image cannot be decoded by OpenCV.",
            }
        )
        return issues, object_count, image_shape

    image_shape = (int(image.shape[1]), int(image.shape[0]))

    try:
        labels = load_yolo_labels(label_path)
    except Exception as exc:
        issues.append(
            {
                "issue_type": "invalid_label_format",
                "image_path": str(image_path),
                "label_path": str(label_path),
                "detail": str(exc),
            }
        )
        return issues, object_count, image_shape

    if not labels:
        issues.append(
            {
                "issue_type": "empty_label",
                "image_path": str(image_path),
                "label_path": str(label_path),
                "detail": "Label file is empty or only contains blank lines.",
            }
        )
        return issues, object_count, image_shape

    object_count = len(labels)
    for line_idx, record in enumerate(labels, start=1):
        validation_errors = validate_label_record(record, class_count)
        for error_name in validation_errors:
            issues.append(
                {
                    "issue_type": error_name,
                    "image_path": str(image_path),
                    "label_path": str(label_path),
                    "detail": f"Line {line_idx}: {record}",
                }
            )

    return issues, object_count, image_shape


def main() -> None:
    args = parse_args()
    class_names = read_classes(args.classes)
    report_dir = ensure_dir(args.report_dir)
    raw_images_dir = Path(args.raw_images).resolve()
    raw_labels_dir = Path(args.raw_labels).resolve()

    if not raw_images_dir.exists() or not raw_labels_dir.exists():
        raise FileNotFoundError(
            "Raw dataset directory does not exist. "
            f"Expected images at {raw_images_dir} and labels at {raw_labels_dir}."
        )

    image_map, label_map = build_pair_maps(raw_images_dir, raw_labels_dir)
    all_stems = sorted(set(image_map) | set(label_map))

    issues: list[dict] = []
    valid_pairs: list[dict] = []
    invalid_pairs: list[dict] = []

    for stem in all_stems:
        image_path = image_map.get(stem)
        label_path = label_map.get(stem)

        if image_path is None:
            issues.append(
                {
                    "issue_type": "missing_image",
                    "image_path": "",
                    "label_path": str(label_path),
                    "detail": f"Label exists but image is missing for stem: {stem}",
                }
            )
            invalid_pairs.append(
                {
                    "relative_stem": stem,
                    "image_path": "",
                    "label_path": str(label_path),
                    "status": "missing_image",
                }
            )
            continue

        if label_path is None:
            issues.append(
                {
                    "issue_type": "missing_label",
                    "image_path": str(image_path),
                    "label_path": "",
                    "detail": f"Image exists but label is missing for stem: {stem}",
                }
            )
            invalid_pairs.append(
                {
                    "relative_stem": stem,
                    "image_path": str(image_path),
                    "label_path": "",
                    "status": "missing_label",
                }
            )
            continue

        pair_issues, object_count, image_shape = inspect_pair(
            image_path=image_path,
            label_path=label_path,
            class_count=len(class_names),
        )

        if pair_issues:
            issues.extend(pair_issues)
            invalid_pairs.append(
                {
                    "relative_stem": stem,
                    "image_path": str(image_path),
                    "label_path": str(label_path),
                    "status": "invalid_pair",
                    "issue_count": len(pair_issues),
                }
            )
            continue

        width, height = image_shape if image_shape else (0, 0)
        valid_pairs.append(
            {
                "relative_stem": stem,
                "relative_image_path": image_path.resolve().relative_to(raw_images_dir).as_posix(),
                "relative_label_path": label_path.resolve().relative_to(raw_labels_dir).as_posix(),
                "image_path": str(image_path),
                "label_path": str(label_path),
                "image_width": width,
                "image_height": height,
                "object_count": object_count,
            }
        )

    issue_counter = Counter(issue["issue_type"] for issue in issues)
    summary = {
        "raw_images_dir": str(raw_images_dir),
        "raw_labels_dir": str(raw_labels_dir),
        "class_names": class_names,
        "total_images": len(image_map),
        "total_labels": len(label_map),
        "matched_pairs": sum(1 for stem in all_stems if stem in image_map and stem in label_map),
        "valid_pairs": len(valid_pairs),
        "invalid_pairs": len(invalid_pairs),
        "issue_breakdown": dict(issue_counter),
    }

    issues_df = pd.DataFrame(issues)
    valid_pairs_df = pd.DataFrame(valid_pairs)
    invalid_pairs_df = pd.DataFrame(invalid_pairs)

    if issues_df.empty:
        issues_df = pd.DataFrame(columns=["issue_type", "image_path", "label_path", "detail"])
    if valid_pairs_df.empty:
        valid_pairs_df = pd.DataFrame(
            columns=[
                "relative_stem",
                "relative_image_path",
                "relative_label_path",
                "image_path",
                "label_path",
                "image_width",
                "image_height",
                "object_count",
            ]
        )
    if invalid_pairs_df.empty:
        invalid_pairs_df = pd.DataFrame(
            columns=["relative_stem", "image_path", "label_path", "status", "issue_count"]
        )

    issues_csv = report_dir / "dataset_issues.csv"
    valid_pairs_csv = report_dir / "valid_pairs.csv"
    invalid_pairs_csv = report_dir / "invalid_pairs.csv"
    summary_json = report_dir / "dataset_check_report.json"

    issues_df.to_csv(issues_csv, index=False, encoding="utf-8-sig")
    valid_pairs_df.to_csv(valid_pairs_csv, index=False, encoding="utf-8-sig")
    invalid_pairs_df.to_csv(invalid_pairs_csv, index=False, encoding="utf-8-sig")
    write_json(summary_json, sanitize_for_json(summary))

    print("Dataset check finished.")
    print(f"Valid pairs: {summary['valid_pairs']}")
    print(f"Invalid pairs: {summary['invalid_pairs']}")
    print(f"Report JSON: {summary_json}")
    print(f"Issues CSV: {issues_csv}")
    print(f"Valid pairs CSV: {valid_pairs_csv}")


if __name__ == "__main__":
    main()

