"""FastAPI backend for the Aerial Traffic Counter web application."""

from __future__ import annotations

import io
import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

try:
    from .gt_utils import load_gt_car_boxes
    from .schemas import (
        CompareResponse,
        DetectionResponse,
        GroundTruthBox,
        PresetSceneInfo,
        SyncAnnotationsRequest,
        SyncAnnotationsResponse,
    )
except ImportError:  # pragma: no cover - when run with backend/ as service root
    from gt_utils import load_gt_car_boxes
    from schemas import (
        CompareResponse,
        DetectionResponse,
        GroundTruthBox,
        PresetSceneInfo,
        SyncAnnotationsRequest,
        SyncAnnotationsResponse,
    )

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
DATA_DIR = PKG_DIR / "data"
MANIFEST_PATH = DATA_DIR / "samples" / "manifest.json"
BENCHMARK_PATH = DATA_DIR / "benchmark_results.json"
IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
SESSIONS_DIR = Path("/tmp/analyst_sessions") if IS_VERCEL else (DATA_DIR / "analyst_sessions")
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
PUBLIC_DIR = REPO_ROOT / "public"

detector_instance: Any | None = None
detector_error: str | None = None


def _create_detector() -> Any:
    """Use PyTorch/CUDA+SAHI locally when available, or lean ONNX+NumPy SAHI on Vercel."""
    force_onnx = os.environ.get("USE_ONNX", "").lower() in ("1", "true", "yes")
    if not force_onnx and not IS_VERCEL:
        try:
            try:
                from .detector import AerialTrafficDetector
            except ImportError:
                from detector import AerialTrafficDetector

            return AerialTrafficDetector()
        except Exception:
            pass

    try:
        from .onnx_detector import OnnxAerialTrafficDetector
    except ImportError:
        from onnx_detector import OnnxAerialTrafficDetector

    return OnnxAerialTrafficDetector()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize the VisDrone detector once on startup."""
    global detector_instance, detector_error
    try:
        detector_instance = _create_detector()
        detector_error = None
    except Exception as exc:  # pragma: no cover - defensive startup handling
        detector_instance = None
        detector_error = str(exc)
    yield


app = FastAPI(
    title="Aerial Traffic Counter API",
    description="VisDrone YOLOv8s + SAHI sliced inference backend with interactive analyst sync.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_detector() -> Any:
    global detector_instance, detector_error
    if detector_instance is None:
        try:
            detector_instance = _create_detector()
            detector_error = None
        except Exception as exc:
            detector_error = str(exc)
            raise HTTPException(
                status_code=503,
                detail=f"Detector not initialized: {detector_error or 'unknown error'}",
            ) from exc
    return detector_instance


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
            arr_rgb = np.asarray(rgb, dtype=np.uint8)
            return np.ascontiguousarray(arr_rgb[:, :, ::-1])
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode uploaded image bytes: {exc}",
        ) from exc


def _load_manifest() -> dict[str, list[dict[str, Any]]]:
    if not MANIFEST_PATH.exists():
        return {"sparse": [], "crowded": []}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _build_presets() -> list[PresetSceneInfo]:
    manifest = _load_manifest()
    presets: list[PresetSceneInfo] = []
    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")) if BENCHMARK_PATH.exists() else {}
    featured_stem = bench.get("featured_missed_case", {}).get("stem")

    for group in ["sparse", "crowded"]:
        for idx, item in enumerate(manifest.get(group, [])):
            stem = item["stem"]
            gt = int(item["gt_cars"])
            is_featured = stem == featured_stem
            cat: Literal["sparse", "crowded", "case_study"] = "case_study" if is_featured else group  # type: ignore[assignment]
            title_prefix = "Case Study" if is_featured else group.title()
            desc = (
                f"Documented missed-car scene ({gt} ground-truth cars)."
                if is_featured
                else f"VisDrone-DET validation {group} scene ({gt} ground-truth cars)."
            )
            presets.append(
                PresetSceneInfo(
                    scene_id=stem,
                    category=cat,
                    title=f"{title_prefix} #{idx + 1} ({gt} cars)",
                    description=desc,
                    gt_car_count=gt,
                    image_url=f"/api/presets/{stem}/image",
                    gt_url=f"/api/presets/{stem}/ground_truth",
                )
            )
    return presets


def _find_preset_image(scene_id: str) -> Path:
    manifest = _load_manifest()
    for group in ["sparse", "crowded"]:
        for item in manifest.get(group, []):
            if item["stem"] == scene_id:
                p = PKG_DIR / item["image"]
                if p.exists():
                    return p
    raise HTTPException(status_code=404, detail=f"Preset scene '{scene_id}' not found.")


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return service health, device, and model readiness."""
    global detector_instance, detector_error
    if detector_instance is None and detector_error is None:
        try:
            detector_instance = _create_detector()
        except Exception as exc:
            detector_error = str(exc)
    return {
        "status": "ok" if detector_instance is not None else "degraded",
        "model_loaded": detector_instance is not None,
        "device": detector_instance.device if detector_instance else None,
        "error": detector_error,
        "frontend_dist_available": FRONTEND_DIST.exists() or PUBLIC_DIR.exists(),
    }


@app.post("/api/normalize_image")
async def normalize_image(file: UploadFile = File(...)) -> Response:
    """Decode any supported image upload and re-encode as standard RGB PNG for browser display."""
    raw = await file.read()
    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
            out = io.BytesIO()
            rgb.save(out, format="PNG")
            return Response(content=out.getvalue(), media_type="image/png")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode uploaded image bytes: {exc}",
        ) from exc


@app.post("/api/detect", response_model=DetectionResponse)
async def detect_cars(
    file: UploadFile = File(...),
    mode: Literal["baseline", "sahi"] = Form("sahi"),
    confidence_threshold: float = Form(0.35),
    slice_size: int = Form(640),
    overlap_ratio: float = Form(0.20),
    include_heavy_vehicles: bool = Form(False),
) -> DetectionResponse:
    """Detect cars in an uploaded aerial image using baseline YOLO or SAHI tiling."""
    det = _require_detector()
    raw = await file.read()
    img_bgr = _decode_image_bytes(raw)
    return det.detect(
        img_bgr,
        filename=file.filename or "upload.jpg",
        mode=mode,
        confidence_threshold=max(0.05, min(0.95, confidence_threshold)),
        slice_size=max(256, min(1280, slice_size)),
        overlap_ratio=max(0.0, min(0.5, overlap_ratio)),
        include_heavy_vehicles=include_heavy_vehicles,
    )


@app.post("/api/compare", response_model=CompareResponse)
async def compare_modes(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(0.35),
    slice_size: int = Form(640),
    overlap_ratio: float = Form(0.20),
    include_heavy_vehicles: bool = Form(False),
) -> CompareResponse:
    """Run both baseline and SAHI tiled inference on one aerial image for side-by-side comparison."""
    det = _require_detector()
    raw = await file.read()
    img_bgr = _decode_image_bytes(raw)
    conf = max(0.05, min(0.95, confidence_threshold))
    base_res = det.detect(
        img_bgr,
        filename=file.filename or "upload.jpg",
        mode="baseline",
        confidence_threshold=conf,
        include_heavy_vehicles=include_heavy_vehicles,
    )
    sahi_res = det.detect(
        img_bgr,
        filename=file.filename or "upload.jpg",
        mode="sahi",
        confidence_threshold=conf,
        slice_size=max(256, min(1280, slice_size)),
        overlap_ratio=max(0.0, min(0.5, overlap_ratio)),
        include_heavy_vehicles=include_heavy_vehicles,
    )
    return CompareResponse(
        filename=base_res.filename,
        width=base_res.width,
        height=base_res.height,
        baseline=base_res,
        sahi=sahi_res,
        count_delta=sahi_res.car_count - base_res.car_count,
    )


@app.get("/api/presets", response_model=list[PresetSceneInfo])
def list_presets() -> list[PresetSceneInfo]:
    """List bundled sparse, crowded, and case-study aerial scenes."""
    return _build_presets()


@app.get("/api/presets/{scene_id}/image")
def get_preset_image(scene_id: str) -> FileResponse:
    """Serve a bundled VisDrone preset aerial image."""
    img_path = _find_preset_image(scene_id)
    return FileResponse(img_path, media_type="image/jpeg")


@app.get("/api/presets/{scene_id}/ground_truth", response_model=list[GroundTruthBox])
def get_preset_ground_truth(scene_id: str) -> list[GroundTruthBox]:
    """Return ground-truth VisDrone car boxes for a bundled preset scene."""
    img_path = _find_preset_image(scene_id)
    try:
        with Image.open(img_path) as pil_img:
            width, height = pil_img.size
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read preset image: {exc}") from exc
    raw_boxes = load_gt_car_boxes(scene_id, width, height)
    w_denom = max(float(width), 1.0)
    h_denom = max(float(height), 1.0)
    return [
        GroundTruthBox(
            x1=b["x1"],
            y1=b["y1"],
            x2=b["x2"],
            y2=b["y2"],
            nx1=round(b["x1"] / w_denom, 6),
            ny1=round(b["y1"] / h_denom, 6),
            nx2=round(b["x2"] / w_denom, 6),
            ny2=round(b["y2"] / h_denom, 6),
            class_id=3,
            class_name="car",
        )
        for b in raw_boxes
    ]


@app.post("/api/annotations/sync", response_model=SyncAnnotationsResponse)
def sync_annotations(payload: SyncAnnotationsRequest) -> SyncAnnotationsResponse:
    """Persist analyst box additions/removals and return recalculated totals."""
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    session_id = uuid.uuid4().hex[:10]

    raw_detector = sum(1 for b in payload.boxes if b.source != "manual")
    removed_fp = sum(1 for b in payload.boxes if b.source != "manual" and b.removed)
    added_manual = sum(1 for b in payload.boxes if b.source == "manual" and not b.removed)
    corrected_total = sum(1 for b in payload.boxes if not b.removed)

    record = {
        "session_id": session_id,
        "scene_name": payload.scene_name,
        "mode": payload.mode,
        "image_width": payload.image_width,
        "image_height": payload.image_height,
        "raw_detector_count": raw_detector,
        "removed_false_positives": removed_fp,
        "added_missed_cars": added_manual,
        "corrected_car_count": corrected_total,
        "boxes": [b.model_dump() for b in payload.boxes],
    }
    out_file = SESSIONS_DIR / f"{session_id}.json"
    out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    try:
        saved_path = str(out_file.relative_to(REPO_ROOT))
    except ValueError:
        saved_path = str(out_file)

    return SyncAnnotationsResponse(
        session_id=session_id,
        scene_name=payload.scene_name,
        raw_detector_count=raw_detector,
        removed_false_positives=removed_fp,
        added_missed_cars=added_manual,
        corrected_car_count=corrected_total,
        saved_path=saved_path,
    )


@app.get("/api/benchmark")
def get_benchmark() -> JSONResponse:
    """Return precomputed sparse vs crowded MAE benchmark report."""
    if not BENCHMARK_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark not yet generated.")
    return JSONResponse(content=json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")))


# Serve compiled Rust/WASM frontend locally (Vercel serves public/ via CDN directly)
_static_dir = FRONTEND_DIST if FRONTEND_DIST.exists() else PUBLIC_DIR
if _static_dir.exists() and not IS_VERCEL:
    app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="frontend")
