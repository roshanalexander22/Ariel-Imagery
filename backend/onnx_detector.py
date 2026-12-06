"""Lightweight CPU-only ONNX Runtime + pure-NumPy SAHI detector for Vercel Serverless."""

from __future__ import annotations

import os
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from PIL import Image

try:
    from .schemas import DetectionBox, DetectionResponse, TileBox
except ImportError:  # pragma: no cover - when run with backend/ as service root
    from schemas import DetectionBox, DetectionResponse, TileBox

DEFAULT_ONNX_PATH = Path(__file__).resolve().parent / "models" / "visdrone-yolov8s.onnx"
MODEL_LABEL = "dronefreak/visdrone-yolov8s (ONNX Runtime CPU)"

CAR_CLASS_ID = 3
FOUR_WHEELER_CLASS_IDS = {3, 4, 5, 8}
VISDRONE_NAMES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
    10: "others",
}


def clamp_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[float, float, float, float]:
    """Clamp xyxy box coordinates to valid image bounds."""
    cx1 = max(0.0, min(float(width), x1))
    cy1 = max(0.0, min(float(height), y1))
    cx2 = max(cx1, min(float(width), x2))
    cy2 = max(cy1, min(float(height), y2))
    return cx1, cy1, cx2, cy2


def compute_slice_bboxes(
    image_height: int,
    image_width: int,
    slice_height: int,
    slice_width: int,
    overlap_height_ratio: float,
    overlap_width_ratio: float,
) -> list[tuple[int, int, int, int]]:
    """Compute SAHI-compatible overlapping tile rectangles [x1, y1, x2, y2]."""
    slice_bboxes: list[tuple[int, int, int, int]] = []
    y_overlap = int(overlap_height_ratio * slice_height)
    x_overlap = int(overlap_width_ratio * slice_width)

    y_min = 0
    while y_min < image_height:
        y_max = y_min + slice_height
        x_min = 0
        while x_min < image_width:
            x_max = x_min + slice_width
            if y_max > image_height or x_max > image_width:
                xmax = min(image_width, x_max)
                ymax = min(image_height, y_max)
                xmin = max(0, xmax - slice_width)
                ymin = max(0, ymax - slice_height)
                slice_bboxes.append((xmin, ymin, xmax, ymax))
            else:
                slice_bboxes.append((x_min, y_min, x_max, y_max))
            if x_max >= image_width:
                break
            x_min = x_max - x_overlap
        if y_max >= image_height:
            break
        y_min = y_max - y_overlap

    # Deduplicate edge slices if image is smaller than slice_size
    seen: set[tuple[int, int, int, int]] = set()
    unique: list[tuple[int, int, int, int]] = []
    for box in slice_bboxes:
        if box not in seen:
            seen.add(box)
            unique.append(box)
    return unique


def _nms_per_class(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_thresh: float = 0.70
) -> list[int]:
    """Class-aware NMS matching Ultralytics postprocessing."""
    keep: list[int] = []
    for cls in np.unique(class_ids):
        cls_mask = np.where(class_ids == cls)[0]
        order = cls_mask[np.argsort(-scores[cls_mask])]
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
            iou = inter / np.maximum(area_i + area_r - inter, 1e-6)
            order = rest[iou <= iou_thresh]
    return keep


def _greedy_nmm_ios(
    detections: list[tuple[float, float, float, float, float, int]],
    ios_thresh: float = 0.50,
) -> list[tuple[float, float, float, float, float, int]]:
    """Class-aware GREEDYNMM using Intersection-over-Smaller-Area (IOS) matching OBSS SAHI."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d[4], reverse=True)
    kept: list[tuple[float, float, float, float, float, int]] = []

    for cand in ordered:
        cx1, cy1, cx2, cy2, _, c_cls = cand
        c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
        merged = False
        for k_idx, k in enumerate(kept):
            kx1, ky1, kx2, ky2, k_conf, k_cls = k
            if k_cls != c_cls:
                continue
            ix1 = max(cx1, kx1)
            iy1 = max(cy1, ky1)
            ix2 = min(cx2, kx2)
            iy2 = min(cy2, ky2)
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            if iw <= 0.0 or ih <= 0.0:
                continue
            inter = iw * ih
            k_area = max(0.0, kx2 - kx1) * max(0.0, ky2 - ky1)
            ios = inter / max(min(c_area, k_area), 1e-6)
            if ios >= ios_thresh:
                # Merge overlapping fragment into higher-scoring box
                kept[k_idx] = (
                    min(kx1, cx1),
                    min(ky1, cy1),
                    max(kx2, cx2),
                    max(ky2, cy2),
                    k_conf,
                    k_cls,
                )
                merged = True
                break
        if not merged:
            kept.append(cand)
    return kept


def _letterbox_rgb(
    image_rgb: np.ndarray, target_size: int = 640
) -> tuple[np.ndarray, float, float, float]:
    """Resize and pad RGB HWC uint8 array to (1, 3, target, target) float32 tensor."""
    h, w = image_rgb.shape[:2]
    scale = min(target_size / max(h, 1), target_size / max(w, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    if new_w != w or new_h != h:
        pil_resized = Image.fromarray(image_rgb).resize((new_w, new_h), Image.Resampling.BILINEAR)
        resized = np.asarray(pil_resized, dtype=np.uint8)
    else:
        resized = image_rgb

    pad_w = (target_size - new_w) / 2.0
    pad_h = (target_size - new_h) / 2.0
    top = int(round(pad_h - 0.1))
    left = int(round(pad_w - 0.1))

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return tensor[None, ...], scale, float(left), float(top)


class OnnxAerialTrafficDetector:
    """CPU ONNX Runtime detector with pure-NumPy SAHI slicing for serverless deployment."""

    def __init__(self, model_path: Path | str = DEFAULT_ONNX_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            remote_url = os.environ.get("MODEL_ONNX_URL")
            if remote_url:
                tmp_path = Path("/tmp/visdrone-yolov8s.onnx")
                if not tmp_path.exists():
                    urllib.request.urlretrieve(remote_url, tmp_path)
                self.model_path = tmp_path
            else:
                raise FileNotFoundError(
                    f"ONNX VisDrone weights not found at {self.model_path}."
                )

        self.device = "cpu (onnxruntime)"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def _infer_crop(
        self,
        crop_rgb: np.ndarray,
        conf_threshold: float,
        allowed_classes: set[int],
    ) -> list[tuple[float, float, float, float, float, int]]:
        h, w = crop_rgb.shape[:2]
        tensor, scale, pad_x, pad_y = _letterbox_rgb(crop_rgb, 640)
        raw = self.session.run(None, {self.input_name: tensor})[0]
        # YOLOv8 ONNX output shape: (1, 4 + num_classes, 8400)
        preds = raw[0].T  # (8400, 4 + num_classes)
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(preds.shape[0]), class_ids]

        mask = confidences >= conf_threshold
        if not np.any(mask):
            return []

        preds = preds[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        cls_filter = np.isin(class_ids, list(allowed_classes))
        if not np.any(cls_filter):
            return []

        preds = preds[cls_filter]
        confidences = confidences[cls_filter]
        class_ids = class_ids[cls_filter]

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = ((cx - bw * 0.5) - pad_x) / scale
        y1 = ((cy - bh * 0.5) - pad_y) / scale
        x2 = ((cx + bw * 0.5) - pad_x) / scale
        y2 = ((cy + bh * 0.5) - pad_y) / scale
        boxes = np.stack(
            [
                np.clip(x1, 0.0, float(w)),
                np.clip(y1, 0.0, float(h)),
                np.clip(x2, 0.0, float(w)),
                np.clip(y2, 0.0, float(h)),
            ],
            axis=1,
        )

        keep = _nms_per_class(boxes, confidences, class_ids, iou_thresh=0.70)
        return [
            (
                float(boxes[i, 0]),
                float(boxes[i, 1]),
                float(boxes[i, 2]),
                float(boxes[i, 3]),
                float(confidences[i]),
                int(class_ids[i]),
            )
            for i in keep
        ]

    def _make_box(
        self,
        idx: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        conf: float,
        class_id: int,
        width: int,
        height: int,
        source: Literal["baseline", "sahi"],
    ) -> DetectionBox:
        cx1, cy1, cx2, cy2 = clamp_box(x1, y1, x2, y2, width, height)
        w_denom = max(float(width), 1.0)
        h_denom = max(float(height), 1.0)
        return DetectionBox(
            id=f"{source}-{idx}-{uuid.uuid4().hex[:6]}",
            x1=round(cx1, 2),
            y1=round(cy1, 2),
            x2=round(cx2, 2),
            y2=round(cy2, 2),
            nx1=round(cx1 / w_denom, 6),
            ny1=round(cy1 / h_denom, 6),
            nx2=round(cx2 / w_denom, 6),
            ny2=round(cy2 / h_denom, 6),
            confidence=round(float(conf), 4),
            class_id=class_id,
            class_name=VISDRONE_NAMES.get(class_id, f"class_{class_id}"),
            source=source,
        )

    def detect(
        self,
        image_bgr: np.ndarray,
        filename: str = "image.jpg",
        mode: Literal["baseline", "sahi"] = "sahi",
        confidence_threshold: float = 0.35,
        slice_size: int = 640,
        overlap_ratio: float = 0.20,
        include_heavy_vehicles: bool = False,
    ) -> DetectionResponse:
        """Run either baseline or SAHI tiled inference via ONNX Runtime."""
        height, width = image_bgr.shape[:2]
        image_rgb = image_bgr[:, :, ::-1]
        allowed_classes = FOUR_WHEELER_CLASS_IDS if include_heavy_vehicles else {CAR_CLASS_ID}
        t0 = time.perf_counter()

        tiles: list[TileBox] = []
        if mode == "baseline":
            raw_dets = self._infer_crop(image_rgb, confidence_threshold, allowed_classes)
        else:
            raw_slices = compute_slice_bboxes(
                image_height=height,
                image_width=width,
                slice_height=slice_size,
                slice_width=slice_size,
                overlap_height_ratio=overlap_ratio,
                overlap_width_ratio=overlap_ratio,
            )
            w_denom = max(float(width), 1.0)
            h_denom = max(float(height), 1.0)
            tiles = [
                TileBox(
                    x1=sx1,
                    y1=sy1,
                    x2=sx2,
                    y2=sy2,
                    nx1=round(sx1 / w_denom, 6),
                    ny1=round(sy1 / h_denom, 6),
                    nx2=round(sx2 / w_denom, 6),
                    ny2=round(sy2 / h_denom, 6),
                )
                for sx1, sy1, sx2, sy2 in raw_slices
            ]

            collected: list[tuple[float, float, float, float, float, int]] = []
            for sx1, sy1, sx2, sy2 in raw_slices:
                crop = image_rgb[sy1:sy2, sx1:sx2]
                for bx1, by1, bx2, by2, conf, cls_id in self._infer_crop(
                    crop, confidence_threshold, allowed_classes
                ):
                    collected.append(
                        (bx1 + sx1, by1 + sy1, bx2 + sx1, by2 + sy1, conf, cls_id)
                    )
            raw_dets = _greedy_nmm_ios(collected, ios_thresh=0.50)

        detections = [
            self._make_box(idx, x1, y1, x2, y2, conf, cls_id, width, height, mode)
            for idx, (x1, y1, x2, y2, conf, cls_id) in enumerate(raw_dets)
        ]
        detections.sort(key=lambda b: b.confidence, reverse=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return DetectionResponse(
            image_id=uuid.uuid4().hex[:12],
            filename=os.path.basename(filename),
            width=width,
            height=height,
            mode=mode,
            confidence_threshold=confidence_threshold,
            slice_size=slice_size,
            overlap_ratio=overlap_ratio,
            include_heavy_vehicles=include_heavy_vehicles,
            car_count=len(detections),
            detections=detections,
            tiles=tiles,
            inference_ms=elapsed_ms,
            model_name=MODEL_LABEL,
        )
