"""Aerial car detection engine built on Ultralytics YOLOv8 (VisDrone) and OBSS SAHI."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from sahi.slicing import get_slice_bboxes
from ultralytics import YOLO

try:
    from .schemas import DetectionBox, DetectionResponse, TileBox
except ImportError:  # pragma: no cover - when run with backend/ as service root
    from schemas import DetectionBox, DetectionResponse, TileBox

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "visdrone-yolov8s.pt"
MODEL_LABEL = "dronefreak/visdrone-yolov8s (VisDrone-DET)"

# VisDrone class indices from visdrone.yaml
CAR_CLASS_ID = 3
FOUR_WHEELER_CLASS_IDS = {3, 4, 5, 8}  # car, van, truck, bus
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


def clamp_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[float, float, float, float]:
    """Clamp xyxy box coordinates to valid image bounds."""
    cx1 = max(0.0, min(float(width), x1))
    cy1 = max(0.0, min(float(height), y1))
    cx2 = max(cx1, min(float(width), x2))
    cy2 = max(cy1, min(float(height), y2))
    return cx1, cy1, cx2, cy2


class AerialTrafficDetector:
    """Dual-mode aerial detector supporting baseline YOLOv8s and SAHI tiled inference."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"VisDrone weights not found at {self.model_path}. "
                "Run the weight download script first."
            )
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.yolo = YOLO(str(self.model_path))
        self._sahi_cache: dict[float, AutoDetectionModel] = {}

    def _get_sahi_model(self, conf_threshold: float) -> AutoDetectionModel:
        key = round(conf_threshold, 3)
        if key not in self._sahi_cache:
            self._sahi_cache[key] = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=str(self.model_path),
                confidence_threshold=key,
                device=self.device,
            )
        return self._sahi_cache[key]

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
        """Run either baseline full-image YOLO or SAHI sliced inference on a BGR image."""
        height, width = image_bgr.shape[:2]
        allowed_classes = FOUR_WHEELER_CLASS_IDS if include_heavy_vehicles else {CAR_CLASS_ID}
        t0 = time.perf_counter()

        detections: list[DetectionBox] = []
        tiles: list[TileBox] = []

        if mode == "baseline":
            res = self.yolo.predict(
                image_bgr,
                imgsz=640,
                conf=confidence_threshold,
                device=self.device,
                verbose=False,
            )[0]
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()
                cls_list = boxes.cls.cpu().tolist()
                for idx, (xyxy, conf, cls_val) in enumerate(zip(xyxy_list, conf_list, cls_list)):
                    cls_id = int(cls_val)
                    if cls_id not in allowed_classes:
                        continue
                    detections.append(
                        self._make_box(
                            idx,
                            xyxy[0],
                            xyxy[1],
                            xyxy[2],
                            xyxy[3],
                            conf,
                            cls_id,
                            width,
                            height,
                            source="baseline",
                        )
                    )
        else:
            sahi_model = self._get_sahi_model(confidence_threshold)
            image_rgb = image_bgr[:, :, ::-1]
            raw_slices = get_slice_bboxes(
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
                    x1=int(s[0]),
                    y1=int(s[1]),
                    x2=int(s[2]),
                    y2=int(s[3]),
                    nx1=round(s[0] / w_denom, 6),
                    ny1=round(s[1] / h_denom, 6),
                    nx2=round(s[2] / w_denom, 6),
                    ny2=round(s[3] / h_denom, 6),
                )
                for s in raw_slices
            ]

            sres = get_sliced_prediction(
                image_rgb,
                sahi_model,
                slice_height=slice_size,
                slice_width=slice_size,
                overlap_height_ratio=overlap_ratio,
                overlap_width_ratio=overlap_ratio,
                perform_standard_pred=False,
                postprocess_type="GREEDYNMM",
                postprocess_match_metric="IOS",
                postprocess_match_threshold=0.50,
                verbose=0,
            )
            for idx, pred in enumerate(sres.object_prediction_list):
                cls_id = int(pred.category.id)
                if cls_id not in allowed_classes:
                    continue
                x1, y1, x2, y2 = pred.bbox.to_xyxy()
                detections.append(
                    self._make_box(
                        idx,
                        x1,
                        y1,
                        x2,
                        y2,
                        pred.score.value,
                        cls_id,
                        width,
                        height,
                        source="sahi",
                    )
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        detections.sort(key=lambda b: b.confidence, reverse=True)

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
            model_name=f"{MODEL_LABEL} on {self.device}",
        )
