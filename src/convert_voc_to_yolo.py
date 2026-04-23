from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

try:
    from .utils import ensure_dir, project_root, read_classes, sanitize_for_json, write_json
except ImportError:
    from utils import ensure_dir, project_root, read_classes, sanitize_for_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Pascal VOC XML annotations into YOLO txt labels."
    )
    parser.add_argument("--image-dir", type=str, required=True, help="Directory containing images.")
    parser.add_argument("--xml-dir", type=str, required=True, help="Directory containing VOC XML files.")
    parser.add_argument(
        "--output-image-dir",
        type=str,
        default=str(project_root() / "data" / "raw" / "images"),
        help="Output directory for copied images.",
    )
    parser.add_argument(
        "--output-label-dir",
        type=str,
        default=str(project_root() / "data" / "raw" / "labels"),
        help="Output directory for YOLO txt labels.",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default="scratch,crack,inclusion,pitted_surface,rolled_in_scale,patch",
        help="Comma-separated class names or a class file path.",
    )
    parser.add_argument(
        "--alias-map",
        type=str,
        default='{"crazing":"crack","scratches":"scratch","patches":"patch","rolled-in_scale":"rolled_in_scale"}',
        help="JSON string mapping XML class names to target class names.",
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy images to output-image-dir. If omitted, only labels are generated.",
    )
    return parser.parse_args()


def find_image_for_xml(xml_path: Path, image_dir: Path, filename_hint: str | None) -> Path:
    """Find the corresponding image using XML filename or same stem."""
    candidate_names: list[str] = []
    if filename_hint:
        candidate_names.append(filename_hint)

    for suffix in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
        candidate_names.append(f"{xml_path.stem}{suffix}")

    for candidate_name in candidate_names:
        candidate_path = image_dir / candidate_name
        if candidate_path.exists():
            return candidate_path

    recursive_hits = [path for path in image_dir.rglob(f"{xml_path.stem}.*") if path.is_file()]
    image_hits = [
        path
        for path in recursive_hits
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    ]
    if image_hits:
        return image_hits[0]

    raise FileNotFoundError(f"No matching image found for XML: {xml_path}")


def convert_object_to_yolo(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    image_width: float,
    image_height: float,
) -> tuple[float, float, float, float]:
    """Convert VOC xyxy box to normalized YOLO xywh."""
    x_center = ((xmin + xmax) / 2.0) / image_width
    y_center = ((ymin + ymax) / 2.0) / image_height
    width = (xmax - xmin) / image_width
    height = (ymax - ymin) / image_height
    return x_center, y_center, width, height


def normalize_class_name(raw_name: str, alias_map: dict[str, str]) -> str:
    """Normalize raw XML class names into target class names."""
    raw_name = raw_name.strip()
    return alias_map.get(raw_name, raw_name)


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir).resolve()
    xml_dir = Path(args.xml_dir).resolve()
    output_image_dir = ensure_dir(args.output_image_dir)
    output_label_dir = ensure_dir(args.output_label_dir)
    class_names = read_classes(args.classes)
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    alias_map = json.loads(args.alias_map) if args.alias_map else {}

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not xml_dir.exists():
        raise FileNotFoundError(f"XML directory not found: {xml_dir}")

    xml_files = sorted(xml_dir.rglob("*.xml"))
    if not xml_files:
        raise ValueError(f"No XML files found under: {xml_dir}")

    summary_rows: list[dict] = []
    issue_rows: list[dict] = []

    for xml_path in xml_files:
        try:
            root = ET.parse(xml_path).getroot()
            filename_text = root.findtext("filename")
            image_path = find_image_for_xml(xml_path, image_dir, filename_text)

            size_node = root.find("size")
            if size_node is None:
                raise ValueError("Missing <size> node in XML.")

            image_width = float(size_node.findtext("width", default="0"))
            image_height = float(size_node.findtext("height", default="0"))
            if image_width <= 0 or image_height <= 0:
                raise ValueError("Image width/height in XML must be greater than zero.")

            yolo_lines: list[str] = []
            object_count = 0
            for obj in root.findall("object"):
                raw_class_name = (obj.findtext("name") or "").strip()
                class_name = normalize_class_name(raw_class_name, alias_map)
                if class_name not in class_to_id:
                    issue_rows.append(
                        {
                            "xml_path": str(xml_path),
                            "image_path": str(image_path),
                            "issue_type": "unknown_class_name",
                            "detail": f"raw={raw_class_name}, normalized={class_name}",
                        }
                    )
                    continue

                bndbox = obj.find("bndbox")
                if bndbox is None:
                    issue_rows.append(
                        {
                            "xml_path": str(xml_path),
                            "image_path": str(image_path),
                            "issue_type": "missing_bndbox",
                            "detail": raw_class_name,
                        }
                    )
                    continue

                xmin = float(bndbox.findtext("xmin", default="0"))
                ymin = float(bndbox.findtext("ymin", default="0"))
                xmax = float(bndbox.findtext("xmax", default="0"))
                ymax = float(bndbox.findtext("ymax", default="0"))

                if xmax <= xmin or ymax <= ymin:
                    issue_rows.append(
                        {
                            "xml_path": str(xml_path),
                            "image_path": str(image_path),
                            "issue_type": "invalid_bbox",
                            "detail": f"{raw_class_name}: {(xmin, ymin, xmax, ymax)}",
                        }
                    )
                    continue

                x_center, y_center, width, height = convert_object_to_yolo(
                    xmin=xmin,
                    ymin=ymin,
                    xmax=xmax,
                    ymax=ymax,
                    image_width=image_width,
                    image_height=image_height,
                )
                yolo_lines.append(
                    f"{class_to_id[class_name]} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                )
                object_count += 1

            label_output_path = output_label_dir / f"{xml_path.stem}.txt"
            label_output_path.write_text("\n".join(yolo_lines), encoding="utf-8")

            if args.copy_images:
                shutil.copy2(image_path, output_image_dir / image_path.name)

            summary_rows.append(
                {
                    "xml_path": str(xml_path),
                    "image_path": str(image_path),
                    "label_output_path": str(label_output_path),
                    "object_count": object_count,
                }
            )
        except Exception as exc:
            issue_rows.append(
                {
                    "xml_path": str(xml_path),
                    "image_path": "",
                    "issue_type": "conversion_failed",
                    "detail": str(exc),
                }
            )

    report_dir = ensure_dir(project_root() / "data" / "dataset_report")
    summary_csv = report_dir / "voc_to_yolo_summary.csv"
    issues_csv = report_dir / "voc_to_yolo_issues.csv"
    summary_json = report_dir / "voc_to_yolo_summary.json"

    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(issue_rows).to_csv(issues_csv, index=False, encoding="utf-8-sig")
    write_json(
        summary_json,
        sanitize_for_json(
            {
                "image_dir": str(image_dir),
                "xml_dir": str(xml_dir),
                "output_image_dir": str(output_image_dir),
                "output_label_dir": str(output_label_dir),
                "class_names": class_names,
                "xml_count": len(xml_files),
                "converted_count": len(summary_rows),
                "issue_count": len(issue_rows),
                "copy_images": args.copy_images,
            }
        ),
    )

    print("VOC to YOLO conversion finished.")
    print(f"Converted XML files: {len(summary_rows)} / {len(xml_files)}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Issues CSV: {issues_csv}")
    print(f"Summary JSON: {summary_json}")


if __name__ == "__main__":
    main()
