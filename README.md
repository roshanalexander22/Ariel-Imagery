# Aerial Traffic Counter

An end-to-end aerial vehicle counting and analyst correction web application built on open-source foundations:

- **Rust WebAssembly UI:** Built on [`emilk/eframe_template`](https://github.com/emilk/eframe_template) (`MIT OR Apache-2.0`) with bounding-box geometry and hit-testing patterns adapted from [`bertiqwerty/rvimage`](https://github.com/bertiqwerty/rvimage) (`MIT OR Apache-2.0`).
- **ML Detection & Tiling Backend:** Built on [`obss/sahi`](https://github.com/obss/sahi) (`MIT`), [`ultralytics`](https://github.com/ultralytics/ultralytics), and pretrained VisDrone-DET weights [`dronefreak/visdrone-yolov8s`](https://huggingface.co/dronefreak/visdrone-yolov8s) served via **FastAPI**.
- **Evaluation Benchmark:** Evaluated on 20 labeled sparse & crowded drone scenes from [`banu4prasad/VisDrone-Dataset`](https://huggingface.co/datasets/banu4prasad/VisDrone-Dataset).

---

## Features

1. **Aerial Image Upload & Bundled VisDrone Presets:** Upload or drag-and-drop PNG/JPG aerial images, or load any of the 20 curated sparse, crowded, and failure-case VisDrone scenes.
2. **Pretrained VisDrone YOLOv8s + SAHI Tiled Inference:** Switch between single-pass **Baseline YOLOv8s** (`imgsz=640`) and **SAHI Tiled Inference** (`640×640` slices, `20%` overlap, `GREEDYNMM` merging), or run **Compare Baseline vs. SAHI** side-by-side.
3. **Interactive Rust/WASM Bounding-Box Correction:**
   - Smooth GPU-accelerated zoom & pan canvas (`egui` compiled to WebAssembly).
   - **Click any detected box** to flag/remove a false positive (or restore it).
   - **Click-and-drag** on an uncounted vehicle to add a manual missed-car detection.
   - Instant recalculation of **Corrected Car Total**, plus `Undo`, `Reset Edits`, SAHI tile grid overlay, and Ground Truth overlay on preset scenes.
   - **Sync Corrections to Backend** (`POST /api/annotations/sync`) saves audited sessions to `data/analyst_sessions/`.
4. **In-App Benchmark & Failure Case Tab:** Displays the 20-scene sparse vs. crowded MAE comparison (`12.65 → 4.75` overall MAE; `23.50 → 7.80` on crowded scenes) and documented missed-car failure analysis.

---

## Quick Start

### 1. Start the Backend (serves both FastAPI `/api/*` and the compiled Rust/WASM frontend at `/`)

```powershell
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

### 2. Rebuilding the Rust/WASM Frontend (if editing `frontend/src/*`)

```powershell
cd frontend
trunk build --release
```

Or for live hot-reload frontend development against the running backend on `:8000`:

```powershell
cd frontend
trunk serve --port 8080
```

### 3. Running Tests & Benchmark

```powershell
# Backend API integration tests
python -m pytest -v backend/tests/test_api.py

# Rust bounding-box & count calculation unit tests
cd frontend
cargo test

# Re-run the 20-scene sparse vs. crowded MAE benchmark
python -m backend.benchmark
```

---

## Deploying to Vercel

This repository is pre-configured for **single-project full-stack deployment on Vercel** (`public/` + `api/index.py` + `vercel.json`):

1. **Static Frontend (`public/`):** Contains the prebuilt Rust/WebAssembly release bundle (`index.html`, `aerial_traffic_counter.js`, `aerial_traffic_counter_bg.wasm`, `assets/*`) served directly from Vercel's CDN at `/`.
   - If you edit `frontend/src/*`, rebuild and refresh `public/`:
     ```powershell
     cd frontend; trunk build --release; cd ..
     Copy-Item -Recurse -Force frontend\dist\* public\
     ```
2. **Serverless Python API (`api/index.py` + `requirements.txt`):** Uses lean CPU-only `onnxruntime` + `numpy` + `pillow` (`backend/onnx_detector.py`) with `backend/models/visdrone-yolov8s.onnx` (`42.7 MB`) so it stays well within Vercel's Python serverless bundle limit (`<250 MB` unpacked), while preserving the same `640×640` SAHI tiling and `GREEDYNMM` (`IOS=0.50`) logic.
   - Local/GPU runs (`uvicorn backend.app:app`) continue to automatically use PyTorch CUDA + `obss/sahi` (`backend/detector.py`) when available (set `USE_ONNX=1` to test the Vercel ONNX path locally).
3. **Deploy:**
   - Push to GitHub (`git add . && git commit -m "Prepare Vercel deployment" && git push`) and import the repository in Vercel, **or** run `vercel --prod` from the project root.

---

## Evaluation Summary

See [docs/EVALUATION_AND_MISSED_CAR_REPORT.md](docs/EVALUATION_AND_MISSED_CAR_REPORT.md) for the full 20-scene breakdown and documented missed-car analysis:

- **Overall MAE (20 scenes):** `12.65` → **`4.75`** (`-62.5%`)
- **Sparse MAE (10 scenes):** `1.80` → **`1.70`** (recall `76.2% → 84.4%`)
- **Crowded MAE (10 scenes):** `23.50` → **`7.80`** (`-66.8%`, recall `57.2% → 84.4%`)
