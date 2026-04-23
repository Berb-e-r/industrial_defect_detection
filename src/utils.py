from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_CLASSES = [
    "scratch",
    "crack",
    "inclusion",
    "pitted_surface",
    "rolled_in_scale",
    "patch",
]


@dataclass
class LabelRecord:
    """A single YOLO annotation record."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


def project_root() -> Path:
    """Return the absolute path of the project root."""
    return Path(__file__).resolve().parents[1]


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp_string() -> str:
    """Return a compact timestamp for run names."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def read_classes(class_source: str | None = None) -> list[str]:
    """
    Parse class names from a comma-separated string or file.

    Supported file types:
    - .txt: one class name per line
    - .yaml / .yml: load names from a data.yaml-like file
    - .json: load from a list or an object containing a names field
    """
    if not class_source:
        return DEFAULT_CLASSES.copy()

    source_path = Path(class_source)
    if not source_path.exists():
        return [item.strip() for item in class_source.split(",") if item.strip()]

    if source_path.suffix.lower() == ".txt":
        return [
            line.strip()
            for line in source_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    if source_path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        names = data.get("names", data)
        if isinstance(names, dict):
            return [names[index] for index in sorted(names)]
        if isinstance(names, list):
            return names

    if source_path.suffix.lower() == ".json":
        data = json.loads(source_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "names" in data:
            names = data["names"]
            if isinstance(names, dict):
                return [names[index] for index in sorted(names)]
            if isinstance(names, list):
                return names

    raise ValueError(f"Unable to parse classes from: {class_source}")


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def write_yaml(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a YAML file."""
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def write_json(path: str | Path, payload: dict[str, Any] | list[Any]) -> Path:
    """Write a JSON file with UTF-8 encoding."""
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def sanitize_for_json(value: Any) -> Any:
    """Convert numpy-like values into JSON-safe types."""
    if isinstance(value, dict):
        return {str(key): sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, LabelRecord):
        return asdict(value)
    return value


def list_image_files(directory: str | Path) -> list[Path]:
    """Recursively collect supported image files from a directory."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def collect_label_files(directory: str | Path) -> list[Path]:
    """Recursively collect YOLO label text files."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(path for path in directory.rglob("*.txt") if path.is_file())


def relative_stem(path: str | Path, root: str | Path) -> str:
    """Return a root-relative stem path using POSIX separators."""
    rel_path = Path(path).resolve().relative_to(Path(root).resolve())
    return rel_path.with_suffix("").as_posix()


def build_pair_maps(images_dir: str | Path, labels_dir: str | Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """Create mapping dictionaries keyed by root-relative stem."""
    images = {
        relative_stem(image_path, images_dir): image_path
        for image_path in list_image_files(images_dir)
    }
    labels = {
        relative_stem(label_path, labels_dir): label_path
        for label_path in collect_label_files(labels_dir)
    }
    return images, labels


def read_image(image_path: str | Path) -> np.ndarray | None:
    """
    Read an image with Windows-friendly Unicode path support.

    cv2.imread may fail on some Windows paths containing non-ASCII characters,
    so we use np.fromfile + cv2.imdecode instead.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        return None

    try:
        buffer = np.fromfile(str(image_path), dtype=np.uint8)
        if buffer.size == 0:
            return None
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except Exception:
        return None
    return image


def save_image(image_path: str | Path, image: np.ndarray) -> Path:
    """Save an image with Unicode path support."""
    image_path = Path(image_path)
    ensure_dir(image_path.parent)
    suffix = image_path.suffix.lower() or ".jpg"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        raise ValueError(f"Failed to encode image to: {image_path}")
    encoded.tofile(str(image_path))
    return image_path


def load_yolo_labels(label_path: str | Path) -> list[LabelRecord]:
    """Load YOLO annotations from a txt file."""
    label_path = Path(label_path)
    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    raw_lines = label_path.read_text(encoding="utf-8").splitlines()
    records: list[LabelRecord] = []

    for line_idx, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        fields = stripped.split()
        if len(fields) != 5:
            raise ValueError(
                f"{label_path.name} line {line_idx} expects 5 fields, got {len(fields)}"
            )

        try:
            class_value = float(fields[0])
            if not class_value.is_integer():
                raise ValueError("class id must be an integer")
            class_id = int(class_value)
            x_center, y_center, width, height = map(float, fields[1:])
        except ValueError as exc:
            raise ValueError(
                f"{label_path.name} line {line_idx} contains non-numeric values"
            ) from exc

        records.append(
            LabelRecord(
                class_id=class_id,
                x_center=x_center,
                y_center=y_center,
                width=width,
                height=height,
            )
        )

    return records


def validate_label_record(record: LabelRecord, class_count: int) -> list[str]:
    """Validate label class id and normalized bbox values."""
    errors: list[str] = []

    if record.class_id < 0 or record.class_id >= class_count:
        errors.append("class_out_of_range")

    if not (0.0 <= record.x_center <= 1.0 and 0.0 <= record.y_center <= 1.0):
        errors.append("bbox_center_out_of_range")

    if not (0.0 < record.width <= 1.0 and 0.0 < record.height <= 1.0):
        errors.append("bbox_size_out_of_range")

    x_min = record.x_center - record.width / 2.0
    y_min = record.y_center - record.height / 2.0
    x_max = record.x_center + record.width / 2.0
    y_max = record.y_center + record.height / 2.0

    if x_min < 0.0 or y_min < 0.0 or x_max > 1.0 or y_max > 1.0:
        errors.append("bbox_crosses_image_boundary")

    return errors


def yolo_to_xyxy(record: LabelRecord, image_width: int, image_height: int) -> list[float]:
    """Convert normalized YOLO box to pixel xyxy format."""
    x_center = record.x_center * image_width
    y_center = record.y_center * image_height
    width = record.width * image_width
    height = record.height * image_height
    x1 = max(0.0, x_center - width / 2.0)
    y1 = max(0.0, y_center - height / 2.0)
    x2 = min(float(image_width - 1), x_center + width / 2.0)
    y2 = min(float(image_height - 1), y_center + height / 2.0)
    return [x1, y1, x2, y2]


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    if intersection == 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def draw_box(
    image: np.ndarray,
    box: Sequence[float],
    label: str,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> np.ndarray:
    """Draw a single bounding box on an image."""
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    text_w, text_h = text_size
    text_origin_y = max(y1, text_h + 8)
    cv2.rectangle(
        image,
        (x1, text_origin_y - text_h - 8),
        (x1 + text_w + 8, text_origin_y),
        color,
        -1,
    )
    cv2.putText(
        image,
        label,
        (x1 + 4, text_origin_y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return image


def draw_multiline_text(
    image: np.ndarray,
    lines: Iterable[str],
    origin: tuple[int, int] = (12, 24),
    line_gap: int = 22,
    color: tuple[int, int, int] = (30, 30, 30),
) -> np.ndarray:
    """Draw multiple lines of status text onto an image."""
    x, y = origin
    for line in lines:
        cv2.putText(
            image,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
        y += line_gap
    return image


def copy_file(src: str | Path, dst: str | Path) -> Path:
    """Copy a file and create parent directories if needed."""
    src = Path(src)
    dst = Path(dst)
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
    return dst


def names_to_dict(names: Sequence[str]) -> dict[int, str]:
    """Convert a name list into an indexed dictionary."""
    return {idx: name for idx, name in enumerate(names)}


def resolve_class_name(class_names: Sequence[str] | dict[int, str], class_id: int) -> str:
    """Resolve class name from either a list or dict."""
    if isinstance(class_names, dict):
        return class_names.get(class_id, str(class_id))
    if 0 <= class_id < len(class_names):
        return class_names[class_id]
    return str(class_id)


def result_to_records(result: Any, class_names: Sequence[str] | dict[int, str]) -> list[dict[str, Any]]:
    """Convert a YOLO result object into a serializable detection list."""
    records: list[dict[str, Any]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return records

    xyxy = result.boxes.xyxy.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()

    for box, class_id, confidence in zip(xyxy, cls_ids, confs):
        records.append(
            {
                "class_id": int(class_id),
                "class_name": resolve_class_name(class_names, int(class_id)),
                "confidence": float(confidence),
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),
            }
        )
    return records


def resolve_split_dirs(data_yaml_path: str | Path, split: str) -> tuple[dict[str, Any], Path, Path]:
    """
    Resolve images and labels directories for a train/val/test split.

    The method assumes a standard YOLO folder layout:
    processed/
      images/train
      labels/train
    """
    data_yaml_path = Path(data_yaml_path)
    data = read_yaml(data_yaml_path)
    dataset_root = Path(data.get("path", data_yaml_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml_path.parent / dataset_root).resolve()

    split_value = data.get(split)
    if split_value is None:
        raise KeyError(f"Split '{split}' is not defined in {data_yaml_path}")

    images_dir = Path(split_value)
    if not images_dir.is_absolute():
        images_dir = (dataset_root / images_dir).resolve()

    if "images" in [part.lower() for part in images_dir.parts]:
        parts = list(images_dir.parts)
        reverse_parts = [part.lower() for part in parts]
        image_idx = len(reverse_parts) - 1 - reverse_parts[::-1].index("images")
        parts[image_idx] = "labels"
        labels_dir = Path(*parts)
    else:
        labels_dir = images_dir.parent.parent / "labels" / images_dir.name

    return data, images_dir, labels_dir


def find_latest_best_model(models_dir: str | Path | None = None) -> Path | None:
    """Find the most recently modified best.pt under the models directory."""
    models_dir = Path(models_dir) if models_dir else project_root() / "models"
    candidates = sorted(
        models_dir.rglob("best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None

