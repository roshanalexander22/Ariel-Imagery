"""Benchmark baseline YOLOv8s vs. SAHI tiled inference on sparse & crowded VisDrone scenes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2

from backend.detector import CAR_CLASS_ID, AerialTrafficDetector

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data" / "samples" / "manifest.json"
LABELS_DIR = ROOT / "data" / "samples" / "labels"
OUTPUT_PATH = ROOT / "data" / "benchmark_results.json"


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


def box_iou(a: dict[str, float], b: dict[str, float]) -> float:
    """Compute IoU between two xyxy bounding box dicts."""
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_missed_gt(
    gt_boxes: list[dict[str, float]],
    pred_boxes: list[dict[str, float]],
    iou_thresh: float = 0.25,
) -> tuple[int, list[dict[str, Any]]]:
    """Greedy bipartite matching by IoU to count matched and missed GT cars."""
    used_preds: set[int] = set()
    matched = 0
    missed: list[dict[str, Any]] = []

    for gt_idx, gt in enumerate(gt_boxes):
        best_iou = 0.0
        best_pred = -1
        for p_idx, pred in enumerate(pred_boxes):
            if p_idx in used_preds:
                continue
            iou = box_iou(gt, pred)
            if iou > best_iou:
                best_iou = iou
                best_pred = p_idx
        if best_iou >= iou_thresh and best_pred >= 0:
            used_preds.add(best_pred)
            matched += 1
        else:
            missed.append({"gt_index": gt_idx, **gt, "best_iou": round(best_iou, 3)})

    return matched, missed


def run_benchmark(
    confidence_threshold: float = 0.35,
    slice_size: int = 640,
    overlap_ratio: float = 0.20,
) -> dict[str, Any]:
    """Run full sparse/crowded comparison and store benchmark JSON."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    detector = AerialTrafficDetector()

    groups_summary: dict[str, dict[str, float]] = {}
    scenes_report: list[dict[str, Any]] = []

    for group in ["sparse", "crowded"]:
        base_errs: list[int] = []
        sahi_errs: list[int] = []
        base_signed: list[int] = []
        sahi_signed: list[int] = []
        base_recalls: list[float] = []
        sahi_recalls: list[float] = []

        for item in manifest[group]:
            stem = item["stem"]
            img_path = ROOT / item["image"]
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                raise RuntimeError(f"Failed to read {img_path}")
            height, width = img_bgr.shape[:2]
            gt_boxes = load_gt_car_boxes(stem, width, height)
            gt_count = len(gt_boxes)

            base_res = detector.detect(
                img_bgr,
                filename=img_path.name,
                mode="baseline",
                confidence_threshold=confidence_threshold,
            )
            sahi_res = detector.detect(
                img_bgr,
                filename=img_path.name,
                mode="sahi",
                confidence_threshold=confidence_threshold,
                slice_size=slice_size,
                overlap_ratio=overlap_ratio,
            )

            base_preds = [{"x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2} for b in base_res.detections]
            sahi_preds = [{"x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2} for b in sahi_res.detections]

            base_matched, base_missed = match_missed_gt(gt_boxes, base_preds)
            sahi_matched, sahi_missed = match_missed_gt(gt_boxes, sahi_preds)

            b_err = abs(base_res.car_count - gt_count)
            s_err = abs(sahi_res.car_count - gt_count)
            base_errs.append(b_err)
            sahi_errs.append(s_err)
            base_signed.append(base_res.car_count - gt_count)
            sahi_signed.append(sahi_res.car_count - gt_count)
            base_recalls.append(base_matched / max(gt_count, 1))
            sahi_recalls.append(sahi_matched / max(gt_count, 1))

            scenes_report.append(
                {
                    "stem": stem,
                    "group": group,
                    "width": width,
                    "height": height,
                    "image_rel": item["image"],
                    "gt_cars": gt_count,
                    "baseline_cars": base_res.car_count,
                    "sahi_cars": sahi_res.car_count,
                    "baseline_abs_error": b_err,
                    "sahi_abs_error": s_err,
                    "baseline_ms": base_res.inference_ms,
                    "sahi_ms": sahi_res.inference_ms,
                    "baseline_matched": base_matched,
                    "sahi_matched": sahi_matched,
                    "baseline_missed_count": len(base_missed),
                    "sahi_missed_count": len(sahi_missed),
                    "sahi_missed_examples": sahi_missed[:8],
                    "baseline_missed_examples": base_missed[:8],
                }
            )

        n = max(len(base_errs), 1)
        b_mae = sum(base_errs) / n
        s_mae = sum(sahi_errs) / n
        groups_summary[group] = {
            "num_scenes": n,
            "baseline_mae": round(b_mae, 2),
            "sahi_mae": round(s_mae, 2),
            "mae_reduction_pct": round(((b_mae - s_mae) / b_mae) * 100.0, 1) if b_mae > 0 else 0.0,
            "baseline_bias": round(sum(base_signed) / n, 2),
            "sahi_bias": round(sum(sahi_signed) / n, 2),
            "baseline_recall_pct": round((sum(base_recalls) / n) * 100.0, 1),
            "sahi_recall_pct": round((sum(sahi_recalls) / n) * 100.0, 1),
        }

    all_b_mae = sum(s["baseline_abs_error"] for s in scenes_report) / len(scenes_report)
    all_s_mae = sum(s["sahi_abs_error"] for s in scenes_report) / len(scenes_report)
    overall = {
        "num_scenes": len(scenes_report),
        "baseline_mae": round(all_b_mae, 2),
        "sahi_mae": round(all_s_mae, 2),
        "mae_reduction_pct": round(((all_b_mae - all_s_mae) / all_b_mae) * 100.0, 1) if all_b_mae > 0 else 0.0,
    }

    # Pick strongest missed-car case study: a scene with clear missed tiny/occluded car(s)
    case_candidates = [s for s in scenes_report if s["sahi_missed_count"] > 0]
    case_candidates.sort(key=lambda s: (s["baseline_missed_count"] - s["sahi_missed_count"], s["sahi_missed_count"]), reverse=True)
    featured_case = case_candidates[0] if case_candidates else scenes_report[0]

    payload = {
        "config": {
            "model": "dronefreak/visdrone-yolov8s",
            "dataset": "banu4prasad/VisDrone-Dataset (VisDrone2019-DET-val)",
            "target_class": "car (class_id=3)",
            "confidence_threshold": confidence_threshold,
            "slice_size": slice_size,
            "overlap_ratio": overlap_ratio,
            "postprocess": "GREEDYNMM (IOS=0.50)",
        },
        "overall": overall,
        "groups": groups_summary,
        "featured_missed_case": featured_case,
        "scenes": scenes_report,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    report = run_benchmark()
    print("Overall:", report["overall"])
    print("Sparse:", report["groups"]["sparse"])
    print("Crowded:", report["groups"]["crowded"])
    print("Featured missed case:", report["featured_missed_case"]["stem"],
          "gt=", report["featured_missed_case"]["gt_cars"],
          "base=", report["featured_missed_case"]["baseline_cars"],
          "sahi=", report["featured_missed_case"]["sahi_cars"],
          "sahi_missed=", report["featured_missed_case"]["sahi_missed_count"])
