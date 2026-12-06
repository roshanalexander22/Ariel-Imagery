# Aerial Traffic Counter: Quantitative Evaluation & Missed-Car Analysis

## 1. Experiment Setup

- **Pretrained Detector:** `dronefreak/visdrone-yolov8s` (YOLOv8s fine-tuned on VisDrone-DET)
- **Refinement Technique:** Image tiling/slicing via **OBSS SAHI** (`slice_size=640×640`, `overlap_ratio=0.20`, `perform_standard_pred=False`, `postprocess_type="GREEDYNMM"`, `postprocess_match_metric="IOS"`, `postprocess_match_threshold=0.50`)
- **Confidence Threshold:** `0.35` for both baseline and refined modes
- **Target Class:** `car` (`class_id = 3` in VisDrone-DET)
- **Evaluation Set:** 20 labeled aerial scenes from `banu4prasad/VisDrone-Dataset` (`VisDrone2019-DET-val`):
  - **10 Sparse Scenes** (`7–12` ground-truth cars per frame)
  - **10 Crowded Scenes** (`43–81` ground-truth cars per frame)
- **Reproducibility:** Run `python -m backend.benchmark` to regenerate `backend/data/benchmark_results.json`.

---

## 2. Mean Absolute Count Error (MAE): Before vs. After SAHI Refinement

| Split | Scenes | Baseline MAE | SAHI Tiled MAE | MAE Reduction | Baseline Recall | SAHI Recall | Baseline Bias | SAHI Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sparse** | 10 | **1.80** | **1.70** | **-5.6%** | 76.2% | **84.4%** | -1.20 | +0.10 |
| **Crowded** | 10 | **23.50** | **7.80** | **-66.8%** | 57.2% | **84.4%** | -23.50 | -1.00 |
| **Overall** | 20 | **12.65** | **4.75** | **-62.5%** | — | — | — | — |

### Key Takeaways

1. **Severe Under-Counting in Baseline Full-Image Inference:** Downsampling `1360×765` or `1920×1080` drone frames to `640×640` collapses far-field cars to `<10 px`, yielding a `-23.50` count bias on crowded corridors (`57.2%` car recall).
2. **SAHI Tiling Restores Small-Object Resolution:** Evaluating overlapping `640×640` slices preserves native pixel detail, lifting crowded-scene recall from `57.2%` to `84.4%` and cutting crowded-scene MAE from `23.50` to `7.80` (`-66.8%`).
3. **Human-in-the-Loop Analyst Sync Remains Essential:** Even after SAHI refinement, dense multi-class scenes (`van`/`bus` ambiguity, tile-border duplicates, shadow/canopy occlusion) can produce residual false positives or missed cars — which the interactive Rust/WASM UI lets the analyst correct in one click/drag.

---

## 3. Per-Scene Results (20 VisDrone Validation Scenes)

| Group | Scene ID | Resolution | GT Cars | Baseline | Base Err | SAHI | SAHI Err | SAHI Missed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sparse | `0000196_04512_d_0000144` | 1920×1080 | 7 | 6 | 1 | 5 | 2 | 2 |
| sparse | `0000316_01601_d_0000527` | 1360×765 | 7 | 9 | 2 | 10 | 3 | 0 |
| sparse | `0000360_03529_d_0000731` | 1360×765 | 7 | 6 | 1 | 8 | 1 | 2 |
| sparse | `0000154_00001_d_0000001` | 960×540 | 8 | 8 | 0 | 9 | 1 | 2 |
| sparse | `0000276_02001_d_0000517` | 1360×765 | 8 | 2 | 6 | 10 | 2 | 0 |
| sparse | `0000026_01500_d_0000027` | 1360×765 | 9 | 8 | 1 | 10 | 1 | 0 |
| sparse | `0000287_02401_d_0000771` | 1360×765 | 10 | 11 | 1 | 9 | 1 | 2 |
| sparse | `0000335_05685_d_0000072` | 1360×765 | 10 | 10 | 0 | 11 | 1 | 0 |
| sparse | `0000215_03226_d_0000264` | 1360×765 | 11 | 8 | 3 | 7 | 4 | 5 |
| sparse | `0000165_04325_d_0000105` | 1920×1080 | 12 | 9 | 3 | 11 | 1 | 1 |
| crowded | `0000295_01400_d_0000028` | 1360×765 | 81 | 30 | 51 | 102 | 21 | 8 |
| crowded | `0000244_02000_d_0000005` | 960×540 | 70 | 39 | 31 | 48 | 22 | 27 |
| crowded | `0000280_01401_d_0000619` | 1360×765 | 64 | 35 | 29 | 65 | 1 | 10 |
| crowded | `0000277_04601_d_0000561` | 1360×765 | 59 | 40 | 19 | 51 | 8 | 8 |
| crowded | `0000330_00801_d_0000804` | 1360×765 | 57 | 38 | 19 | 53 | 4 | 6 |
| crowded | `0000271_05601_d_0000400` | 1360×765 | 57 | 41 | 16 | 64 | 7 | 1 |
| crowded | `0000269_00601_d_0000351` | 1360×765 | 54 | 46 | 8 | 58 | 4 | 6 |
| crowded | `0000287_00601_d_0000762` | 1360×765 | 52 | 25 | 27 | 44 | 8 | 14 |
| crowded | `0000280_03201_d_0000628` | 1360×765 | 48 | 28 | 20 | 46 | 2 | 7 |
| crowded | `0000249_02900_d_0000009` | 960×540 | 43 | 28 | 15 | 44 | 1 | 6 |

---

## 4. Documented Scenes Where the Detector Misses Cars

### Primary Case Study: Crowded Urban Overpass Corridor (`0000295_01400_d_0000028`)

- **Image:** `backend/data/samples/crowded/0000295_01400_d_0000028.jpg` (`1360×765 px`)
- **Ground Truth:** `81` cars
- **Baseline:** `30` detected (`29` matched, **`52` missed**)
- **SAHI Refined:** `102` detected (`73` matched — rescuing `44` missed vehicles, **`8` cars still missed**)

Inspecting the ground-truth boxes missed even after SAHI tiling reveals three concrete failure causes:

1. **Dark Canopy / Roadside Shadow Occlusion:**
   - **GT #2** `[439, 258, 466, 271]` (`27×13 px`, IoU `0.00`) and **GT #3** `[424, 268, 457, 281]` (`33×13 px`, IoU `0.00`) sit tucked under dense roadside tree shadows on the left sidewalk/curb.
   - **GT #71** `[773, 347, 815, 361]` (`42×14 px`, IoU `0.036`) is a low-profile dark car shaded beside a bright white van on the right plaza.
2. **Extreme Far-Field Scale Behind Pedestrian Overpass:**
   - **GT #13** `[520, 225, 535, 234]` (`15×9 px`, IoU `0.024`) and **GT #19** `[663, 259, 676, 268]` (`13×9 px`, IoU `0.191`) have only `9 px` vertical height at the distant traffic bottleneck.
3. **Partial Structural Occlusion:**
   - **GT #5** `[436, 343, 445, 360]` (`9×17 px`, IoU `0.00`) is clipped horizontally between a passing transit bus and curbside trees.

### Secondary Failure Example: Foreground Canopy & Shadow Occlusion (`0000244_02000_d_0000005` & `0000196_04512_d_0000144`)

- In **`0000244_02000_d_0000005`** (`960×540 px`, `70` GT cars, SAHI missed `27`), even large foreground vehicles are missed when foliage/shadows break vehicle contours:
  - **GT #1** `[76, 470, 139, 528]` (`63×58 px`, IoU `0.00`): large silver sedan in the bottom-left foreground partially occluded by tree branches and overlapping an adjacent white sedan.
  - **GT #3** `[250, 411, 286, 459]` (`36×48 px`, IoU `0.00`): dark sedan parked in deep tree canopy shadow along the left curb.
  - **GT #11** `[142, 297, 172, 317]` (`30×20 px`, IoU `0.00`): white vehicle mostly obscured by the left building corner.
- Even in the **sparse** scene **`0000196_04512_d_0000144`** (`1920×1080 px`, `7` GT cars), both Baseline and SAHI miss **GT #0** `[947, 374, 969, 392]` (`22×18 px`) and **GT #1** `[995, 397, 1023, 419]` (`28×22 px`) beneath overhead power lines and dense tree canopy shadows at the far end of the intersection.

### How the App Handles These Missed Cars

In the **Live Counter** tab (and directly via **"Inspect This Scene in Live Counter"** in the Benchmark tab), the analyst can zoom in on shadowed or far-field regions, drag bounding boxes to mark each missed car (and click any false-positive box to remove it), immediately update the **Corrected Car Total**, and persist the audited session via `POST /api/annotations/sync`.
