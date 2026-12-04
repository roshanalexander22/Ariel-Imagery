"""Pydantic schemas for the Aerial Traffic Counter FastAPI service."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class DetectionBox(BaseModel):
    """Single detected or analyst-marked vehicle bounding box."""

    id: str
    x1: float
    y1: float
    x2: float
    y2: float
    nx1: float = Field(ge=0.0, le=1.0)
    ny1: float = Field(ge=0.0, le=1.0)
    nx2: float = Field(ge=0.0, le=1.0)
    ny2: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int
    class_name: str
    source: Literal["baseline", "sahi", "manual"] = "sahi"


class TileBox(BaseModel):
    """SAHI slice tile rectangle in pixel and normalized coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    nx1: float
    ny1: float
    nx2: float
    ny2: float


class DetectionResponse(BaseModel):
    """Detection API response returned for one aerial image."""

    image_id: str
    filename: str
    width: int
    height: int
    mode: Literal["baseline", "sahi"]
    confidence_threshold: float
    slice_size: int
    overlap_ratio: float
    include_heavy_vehicles: bool
    car_count: int
    detections: list[DetectionBox]
    tiles: list[TileBox] = Field(default_factory=list)
    inference_ms: float
    model_name: str


class CompareResponse(BaseModel):
    """Side-by-side comparison of baseline vs. SAHI tiled inference."""

    filename: str
    width: int
    height: int
    baseline: DetectionResponse
    sahi: DetectionResponse
    count_delta: int


class AnalystBoxInput(BaseModel):
    """Analyst box state sent back for session synchronization."""

    id: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0
    class_name: str = "car"
    source: Literal["baseline", "sahi", "manual"] = "manual"
    removed: bool = False


class SyncAnnotationsRequest(BaseModel):
    """Analyst correction payload from the Rust WASM UI."""

    scene_name: str
    mode: Literal["baseline", "sahi"] = "sahi"
    image_width: int
    image_height: int
    boxes: list[AnalystBoxInput]


class SyncAnnotationsResponse(BaseModel):
    """Recalculated counts and saved session metadata after analyst edits."""

    session_id: str
    scene_name: str
    raw_detector_count: int
    removed_false_positives: int
    added_missed_cars: int
    corrected_car_count: int
    saved_path: str


class PresetSceneInfo(BaseModel):
    """Metadata for a bundled VisDrone aerial sample scene."""

    scene_id: str
    category: Literal["sparse", "crowded", "case_study"]
    title: str
    description: str
    gt_car_count: int
    image_url: str
    gt_url: str


class GroundTruthBox(BaseModel):
    """Ground truth VisDrone car box for validation overlay."""

    x1: float
    y1: float
    x2: float
    y2: float
    nx1: float
    ny1: float
    nx2: float
    ny2: float
    class_id: int
    class_name: str
