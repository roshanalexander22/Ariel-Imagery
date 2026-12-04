//! Bounding-box domain models, coordinate transforms, and count calculation.
//! Box geometry concepts adapted from `bertiqwerty/rvimage` (`rvimage-domain/src/bb.rs`).

use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box in pixel coordinates `[x, y, w, h]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BbF {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl BbF {
    /// Construct from corner points `(x1, y1, x2, y2)` normalized so `w >= 0` and `h >= 0`.
    pub fn from_xyxy(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        let min_x = x1.min(x2);
        let min_y = y1.min(y2);
        let max_x = x1.max(x2);
        let max_y = y1.max(y2);
        Self {
            x: min_x,
            y: min_y,
            w: (max_x - min_x).max(0.0),
            h: (max_y - min_y).max(0.0),
        }
    }

    pub fn x_max(self) -> f32 {
        self.x + self.w
    }

    pub fn y_max(self) -> f32 {
        self.y + self.h
    }

    pub fn area(self) -> f32 {
        self.w * self.h
    }

    pub fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x_max() && py >= self.y && py <= self.y_max()
    }

    /// Clamp box inside `(0..=img_w, 0..=img_h)`.
    pub fn clamped(self, img_w: f32, img_h: f32) -> Self {
        let x1 = self.x.clamp(0.0, img_w);
        let y1 = self.y.clamp(0.0, img_h);
        let x2 = self.x_max().clamp(x1, img_w);
        let y2 = self.y_max().clamp(y1, img_h);
        Self::from_xyxy(x1, y1, x2, y2)
    }
}

/// Detection box returned by FastAPI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ApiDetectionBox {
    pub id: String,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub nx1: f32,
    pub ny1: f32,
    pub nx2: f32,
    pub ny2: f32,
    pub confidence: f32,
    pub class_id: i32,
    pub class_name: String,
    pub source: String,
}

/// Interactive analyst box state held in the UI.
#[derive(Clone, Debug, PartialEq)]
pub struct EditableBox {
    pub id: String,
    pub bb: BbF,
    pub confidence: f32,
    pub class_name: String,
    /// `"baseline"`, `"sahi"`, or `"manual"`
    pub source: String,
    /// Marked by analyst as false positive.
    pub removed: bool,
}

impl EditableBox {
    pub fn from_api(d: ApiDetectionBox) -> Self {
        Self {
            id: d.id,
            bb: BbF::from_xyxy(d.x1, d.y1, d.x2, d.y2),
            confidence: d.confidence,
            class_name: d.class_name,
            source: d.source,
            removed: false,
        }
    }

    pub fn is_manual(&self) -> bool {
        self.source == "manual"
    }
}

/// Undo history event for interactive analyst edits.
#[derive(Clone, Debug)]
pub enum EditAction {
    ToggleRemoved { index: usize, previous: bool },
    AddManual { box_id: String },
    DeleteManual { index: usize, item: EditableBox },
}

/// Live summary counters computed from `EditableBox` slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CountSummary {
    pub raw_detector_count: usize,
    pub removed_false_positives: usize,
    pub added_missed_cars: usize,
    pub corrected_total: usize,
}

pub fn summarize_boxes(boxes: &[EditableBox]) -> CountSummary {
    let mut s = CountSummary::default();
    for b in boxes {
        if b.is_manual() {
            if !b.removed {
                s.added_missed_cars += 1;
                s.corrected_total += 1;
            }
        } else {
            s.raw_detector_count += 1;
            if b.removed {
                s.removed_false_positives += 1;
            } else {
                s.corrected_total += 1;
            }
        }
    }
    s
}

/// Find the smallest-area box containing image coordinate `(ix, iy)`.
/// Preferring smallest-area handles nested/overlapping detections cleanly.
pub fn hit_test_box(boxes: &[EditableBox], ix: f32, iy: f32, include_removed: bool) -> Option<usize> {
    boxes
        .iter()
        .enumerate()
        .filter(|(_, b)| (include_removed || !b.removed) && b.bb.contains(ix, iy))
        .min_by(|(_, a), (_, b)| {
            a.bb.area()
                .partial_cmp(&b.bb.area())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(idx, _)| idx)
}

#[derive(Clone, Debug, Deserialize)]
pub struct TileBox {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct DetectionResponse {
    pub image_id: String,
    pub filename: String,
    pub width: u32,
    pub height: u32,
    pub mode: String,
    pub confidence_threshold: f32,
    pub slice_size: u32,
    pub overlap_ratio: f32,
    pub include_heavy_vehicles: bool,
    pub car_count: usize,
    pub detections: Vec<ApiDetectionBox>,
    pub tiles: Vec<TileBox>,
    pub inference_ms: f32,
    pub model_name: String,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct CompareResponse {
    pub filename: String,
    pub width: u32,
    pub height: u32,
    pub baseline: DetectionResponse,
    pub sahi: DetectionResponse,
    pub count_delta: i32,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct PresetSceneInfo {
    pub scene_id: String,
    pub category: String,
    pub title: String,
    pub description: String,
    pub gt_car_count: usize,
    pub image_url: String,
    pub gt_url: String,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct GroundTruthBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub class_name: String,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub model_loaded: bool,
    pub device: Option<String>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AnalystBoxPayload {
    pub id: String,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub confidence: f32,
    pub class_name: String,
    pub source: String,
    pub removed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct SyncAnnotationsRequest {
    pub scene_name: String,
    pub mode: String,
    pub image_width: u32,
    pub image_height: u32,
    pub boxes: Vec<AnalystBoxPayload>,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct SyncAnnotationsResponse {
    pub session_id: String,
    pub scene_name: String,
    pub raw_detector_count: usize,
    pub removed_false_positives: usize,
    pub added_missed_cars: usize,
    pub corrected_car_count: usize,
    pub saved_path: String,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct BenchmarkGroupSummary {
    pub num_scenes: usize,
    pub baseline_mae: f32,
    pub sahi_mae: f32,
    pub mae_reduction_pct: f32,
    pub baseline_bias: f32,
    pub sahi_bias: f32,
    pub baseline_recall_pct: f32,
    pub sahi_recall_pct: f32,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct BenchmarkOverall {
    pub num_scenes: usize,
    pub baseline_mae: f32,
    pub sahi_mae: f32,
    pub mae_reduction_pct: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct MissedExample {
    pub gt_index: usize,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub w_px: f32,
    pub h_px: f32,
    pub best_iou: f32,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct SceneBenchmark {
    pub stem: String,
    pub group: String,
    pub width: u32,
    pub height: u32,
    pub gt_cars: usize,
    pub baseline_cars: usize,
    pub sahi_cars: usize,
    pub baseline_abs_error: usize,
    pub sahi_abs_error: usize,
    pub baseline_ms: f32,
    pub sahi_ms: f32,
    pub baseline_matched: usize,
    pub sahi_matched: usize,
    pub baseline_missed_count: usize,
    pub sahi_missed_count: usize,
    #[serde(default)]
    pub sahi_missed_examples: Vec<MissedExample>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BenchmarkGroups {
    pub sparse: BenchmarkGroupSummary,
    pub crowded: BenchmarkGroupSummary,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct BenchmarkConfig {
    pub model: String,
    pub dataset: String,
    pub target_class: String,
    pub confidence_threshold: f32,
    pub slice_size: u32,
    pub overlap_ratio: f32,
    pub postprocess: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BenchmarkReport {
    pub config: BenchmarkConfig,
    pub overall: BenchmarkOverall,
    pub groups: BenchmarkGroups,
    pub featured_missed_case: SceneBenchmark,
    pub scenes: Vec<SceneBenchmark>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_summary_tracks_removed_and_manual() {
        let boxes = vec![
            EditableBox {
                id: "s1".into(),
                bb: BbF::from_xyxy(10.0, 10.0, 30.0, 30.0),
                confidence: 0.85,
                class_name: "car".into(),
                source: "sahi".into(),
                removed: false,
            },
            EditableBox {
                id: "s2".into(),
                bb: BbF::from_xyxy(40.0, 40.0, 60.0, 60.0),
                confidence: 0.38,
                class_name: "car".into(),
                source: "sahi".into(),
                removed: true,
            },
            EditableBox {
                id: "m1".into(),
                bb: BbF::from_xyxy(100.0, 100.0, 120.0, 115.0),
                confidence: 1.0,
                class_name: "car".into(),
                source: "manual".into(),
                removed: false,
            },
        ];
        let summary = summarize_boxes(&boxes);
        assert_eq!(summary.raw_detector_count, 2);
        assert_eq!(summary.removed_false_positives, 1);
        assert_eq!(summary.added_missed_cars, 1);
        assert_eq!(summary.corrected_total, 2);
    }

    #[test]
    fn hit_test_prefers_smallest_overlapping_box() {
        let boxes = vec![
            EditableBox {
                id: "big".into(),
                bb: BbF::from_xyxy(0.0, 0.0, 100.0, 100.0),
                confidence: 0.5,
                class_name: "car".into(),
                source: "sahi".into(),
                removed: false,
            },
            EditableBox {
                id: "small".into(),
                bb: BbF::from_xyxy(20.0, 20.0, 40.0, 40.0),
                confidence: 0.9,
                class_name: "car".into(),
                source: "sahi".into(),
                removed: false,
            },
        ];
        assert_eq!(hit_test_box(&boxes, 25.0, 25.0, false), Some(1));
        assert_eq!(hit_test_box(&boxes, 5.0, 5.0, false), Some(0));
        assert_eq!(hit_test_box(&boxes, 150.0, 150.0, false), None);
    }
}
