"""Lightweight VisDrone ground-truth label parser (no heavy CV/ML dependencies)."""

from __future__ import annotations

from pathlib import Path

CAR_CLASS_ID = 3
ROOT = Path(__file__).resolve().parent.parent
LABELS_DIR = ROOT / "data" / "samples" / "labels"


def load_gt_car_boxes(stem: str, width: int, height: int) -> list[dict[str, float]]:
    """Parse YOLO-format VisDrone label file and return pixel xyxy car boxes."""
    label_path = LABELS_DIR / f"{stem}.txt"
    boxes: list[dict[str, float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        if cls_id != CAR_CLASS_ID:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        boxes.append(
            {
                "x1": round(max(0.0, x1), 2),
                "y1": round(max(0.0, y1), 2),
                "x2": round(min(float(width), x2), 2),
                "y2": round(min(float(height), y2), 2),
                "w_px": round(bw * width, 1),
                "h_px": round(bh * height, 1),
            }
        )
    return boxes
