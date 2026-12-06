"""API integration tests for the Aerial Traffic Counter FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = ROOT / "data" / "samples" / "manifest.json"


def test_health_and_presets() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["model_loaded"] is True

        p = client.get("/api/presets")
        assert p.status_code == 200
        presets = p.json()
        assert len(presets) >= 20
        first_id = presets[0]["scene_id"]

        img_res = client.get(f"/api/presets/{first_id}/image")
        assert img_res.status_code == 200
        assert img_res.headers["content-type"].startswith("image/")

        gt_res = client.get(f"/api/presets/{first_id}/ground_truth")
        assert gt_res.status_code == 200
        gt_boxes = gt_res.json()
        assert len(gt_boxes) == presets[0]["gt_car_count"]


def test_detect_compare_and_sync() -> None:
    sample_img = next((ROOT / "data" / "samples" / "crowded").glob("*.jpg"))
    raw = sample_img.read_bytes()

    with TestClient(app) as client:
        # Baseline detection
        r_base = client.post(
            "/api/detect",
            files={"file": (sample_img.name, raw, "image/jpeg")},
            data={"mode": "baseline", "confidence_threshold": "0.35"},
        )
        assert r_base.status_code == 200
        base_data = r_base.json()
        assert base_data["mode"] == "baseline"
        assert base_data["car_count"] == len(base_data["detections"])
        assert base_data["car_count"] > 0

        # SAHI tiled detection
        r_sahi = client.post(
            "/api/detect",
            files={"file": (sample_img.name, raw, "image/jpeg")},
            data={"mode": "sahi", "confidence_threshold": "0.35", "slice_size": "640", "overlap_ratio": "0.20"},
        )
        assert r_sahi.status_code == 200
        sahi_data = r_sahi.json()
        assert sahi_data["mode"] == "sahi"
        assert len(sahi_data["tiles"]) >= 1
        assert sahi_data["car_count"] == len(sahi_data["detections"])

        # Compare endpoint
        r_cmp = client.post(
            "/api/compare",
            files={"file": (sample_img.name, raw, "image/jpeg")},
            data={"confidence_threshold": "0.35"},
        )
        assert r_cmp.status_code == 200
        cmp_data = r_cmp.json()
        assert cmp_data["count_delta"] == cmp_data["sahi"]["car_count"] - cmp_data["baseline"]["car_count"]

        # Analyst correction sync: mark 1 false positive removed, add 1 manual missed car
        boxes_payload = []
        for idx, det in enumerate(sahi_data["detections"]):
            boxes_payload.append(
                {
                    "id": det["id"],
                    "x1": det["x1"],
                    "y1": det["y1"],
                    "x2": det["x2"],
                    "y2": det["y2"],
                    "confidence": det["confidence"],
                    "class_name": det["class_name"],
                    "source": "sahi",
                    "removed": idx == 0,  # remove first detection as false positive
                }
            )
        boxes_payload.append(
            {
                "id": "manual-1",
                "x1": 10.0,
                "y1": 10.0,
                "x2": 35.0,
                "y2": 28.0,
                "confidence": 1.0,
                "class_name": "car",
                "source": "manual",
                "removed": False,
            }
        )
        r_sync = client.post(
            "/api/annotations/sync",
            json={
                "scene_name": sample_img.name,
                "mode": "sahi",
                "image_width": sahi_data["width"],
                "image_height": sahi_data["height"],
                "boxes": boxes_payload,
            },
        )
        assert r_sync.status_code == 200
        sync_data = r_sync.json()
        assert sync_data["raw_detector_count"] == sahi_data["car_count"]
        assert sync_data["removed_false_positives"] == 1
        assert sync_data["added_missed_cars"] == 1
        assert sync_data["corrected_car_count"] == sahi_data["car_count"] - 1 + 1
        saved = ROOT / sync_data["saved_path"]
        assert saved.exists()
        saved.unlink()  # clean up test artifact


def test_normalize_image_endpoint() -> None:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGBA", (320, 240), (30, 80, 120, 255)).save(buf, format="WEBP")

    with TestClient(app) as client:
        r = client.post(
            "/api/normalize_image",
            files={"file": ("highway.webp", buf.getvalue(), "image/webp")},
        )
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/png"
        assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_vercel_onnx_detector_and_entrypoint() -> None:
    import numpy as np
    from PIL import Image
    from api.index import app as vercel_app
    from backend.onnx_detector import OnnxAerialTrafficDetector

    assert vercel_app is app

    sample_img = next((ROOT / "data" / "samples" / "crowded").glob("*.jpg"))
    with Image.open(sample_img) as pil_img:
        arr_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        img_bgr = np.ascontiguousarray(arr_rgb[:, :, ::-1])

    onnx_det = OnnxAerialTrafficDetector()
    base_res = onnx_det.detect(img_bgr, filename=sample_img.name, mode="baseline", confidence_threshold=0.35)
    sahi_res = onnx_det.detect(img_bgr, filename=sample_img.name, mode="sahi", confidence_threshold=0.35)
    assert base_res.car_count > 0
    assert sahi_res.car_count >= base_res.car_count
    assert len(sahi_res.tiles) >= 1


