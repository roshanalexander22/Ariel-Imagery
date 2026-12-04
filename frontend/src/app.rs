//! Production Light-first `egui`/`eframe` web application for the Aerial Traffic Counter.
//! Built on `emilk/eframe_template` with interactive box-editing inspired by `bertiqwerty/rvimage`.

use std::sync::mpsc::{self, Receiver, Sender};

use egui::{
    Align, Color32, CornerRadius, FontId, Frame, Key, Layout, Margin, Painter, Pos2, Rect, Sense,
    Stroke, StrokeKind, Vec2,
};
use image::imageops::FilterType;

use crate::api::{
    ApiEvent, DetectParams, default_api_base, fetch_benchmark, fetch_health, fetch_preset_scene,
    fetch_presets, post_compare, post_detect, post_normalize_image, post_sync_annotations,
};
use crate::bbox::{
    AnalystBoxPayload, BbF, BenchmarkReport, CompareResponse, DetectionResponse, EditAction,
    EditableBox, GroundTruthBox, HealthResponse, PresetSceneInfo, SyncAnnotationsRequest,
    SyncAnnotationsResponse, TileBox, hit_test_box, summarize_boxes,
};
use crate::web_upload::{UploadedFile, trigger_image_upload};

const MAX_DISPLAY_TEXTURE_SIDE: u32 = 4096;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Analyzer,
    Benchmark,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InferenceMode {
    Sahi,
    Baseline,
}

impl InferenceMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Sahi => "sahi",
            Self::Baseline => "baseline",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Sahi => "SAHI Tiled Refinement",
            Self::Baseline => "Baseline YOLOv8s",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CanvasTool {
    Smart,
    DrawManual,
    RemoveOnly,
    Pan,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ListFilter {
    All,
    Active,
    RemovedFp,
    Manual,
}

#[derive(Clone, Debug)]
struct RoadSectionRecord {
    scene_name: String,
    mode_label: String,
    corrected_count: usize,
    raw_count: usize,
    width: u32,
    height: u32,
}

#[derive(Clone, Copy)]
struct ThemePalette {
    header_bg: Color32,
    sidebar_bg: Color32,
    canvas_bg: Color32,
    card_bg: Color32,
    card_accent_bg: Color32,
    row_selected_bg: Color32,
    border: Color32,
    text_primary: Color32,
    text_secondary: Color32,
    text_muted: Color32,
    brand: Color32,
    brand_fg: Color32,
    ok_green: Color32,
    manual_blue: Color32,
    fp_red: Color32,
    warn_amber: Color32,
    tile_purple: Color32,
    gt_amber: Color32,
}

impl ThemePalette {
    fn light() -> Self {
        Self {
            header_bg: Color32::from_rgb(255, 255, 255),
            sidebar_bg: Color32::from_rgb(248, 250, 252),
            canvas_bg: Color32::from_rgb(226, 232, 240),
            card_bg: Color32::from_rgb(255, 255, 255),
            card_accent_bg: Color32::from_rgb(240, 249, 255),
            row_selected_bg: Color32::from_rgb(219, 234, 254),
            border: Color32::from_rgb(203, 213, 225),
            text_primary: Color32::from_rgb(15, 23, 42),
            text_secondary: Color32::from_rgb(51, 65, 85),
            text_muted: Color32::from_rgb(100, 116, 139),
            brand: Color32::from_rgb(2, 132, 199),
            brand_fg: Color32::WHITE,
            ok_green: Color32::from_rgb(5, 150, 105),
            manual_blue: Color32::from_rgb(37, 99, 235),
            fp_red: Color32::from_rgb(220, 38, 38),
            warn_amber: Color32::from_rgb(217, 119, 6),
            tile_purple: Color32::from_rgb(124, 58, 237),
            gt_amber: Color32::from_rgb(217, 119, 6),
        }
    }

    fn dark() -> Self {
        Self {
            header_bg: Color32::from_rgb(13, 20, 36),
            sidebar_bg: Color32::from_rgb(15, 23, 42),
            canvas_bg: Color32::from_rgb(9, 13, 24),
            card_bg: Color32::from_rgb(20, 29, 49),
            card_accent_bg: Color32::from_rgb(20, 31, 56),
            row_selected_bg: Color32::from_rgb(30, 58, 95),
            border: Color32::from_rgb(51, 65, 85),
            text_primary: Color32::from_rgb(241, 245, 249),
            text_secondary: Color32::from_rgb(203, 213, 225),
            text_muted: Color32::from_rgb(148, 163, 184),
            brand: Color32::from_rgb(14, 165, 233),
            brand_fg: Color32::WHITE,
            ok_green: Color32::from_rgb(52, 211, 153),
            manual_blue: Color32::from_rgb(56, 189, 248),
            fp_red: Color32::from_rgb(248, 113, 113),
            warn_amber: Color32::from_rgb(251, 191, 36),
            tile_purple: Color32::from_rgb(192, 132, 252),
            gt_amber: Color32::from_rgb(250, 204, 21),
        }
    }
}

/// Application state for the production Aerial Traffic Counter.
pub struct AerialCounterApp {
    api_base: String,
    show_connection_settings: bool,
    dark_mode: bool,
    active_tab: ActiveTab,

    // Async messaging
    api_tx: Sender<ApiEvent>,
    api_rx: Receiver<ApiEvent>,
    upload_tx: Sender<Result<UploadedFile, String>>,
    upload_rx: Receiver<Result<UploadedFile, String>>,

    // Backend metadata
    health: Option<HealthResponse>,
    presets: Vec<PresetSceneInfo>,
    selected_preset_id: Option<String>,
    benchmark: Option<BenchmarkReport>,
    startup_triggered: bool,

    // Active image state
    scene_name: String,
    image_bytes: Option<Vec<u8>>,
    image_size: [u32; 2],
    texture: Option<egui::TextureHandle>,
    ground_truth: Vec<GroundTruthBox>,

    // Inference configuration
    mode: InferenceMode,
    confidence_threshold: f32,
    slice_size: u32,
    overlap_ratio: f32,
    include_heavy_vehicles: bool,

    // Overlay & tool state
    tool: CanvasTool,
    show_confidence: bool,
    show_sahi_grid: bool,
    show_removed_ghost: bool,
    show_ground_truth: bool,
    list_filter: ListFilter,

    // Detection & analyst edit state
    boxes: Vec<EditableBox>,
    tiles: Vec<TileBox>,
    undo_stack: Vec<EditAction>,
    manual_counter: usize,
    selected_box_idx: Option<usize>,
    last_detect_info: Option<DetectionResponse>,
    compare_result: Option<CompareResponse>,
    last_sync: Option<SyncAnnotationsResponse>,
    road_history: Vec<RoadSectionRecord>,

    // Viewport pan & zoom
    zoom: f32,
    pan: Vec2,
    needs_fit: bool,
    drag_active: bool,
    drag_start_screen: Option<Pos2>,
    drag_start_img: Option<Pos2>,
    drag_current_img: Option<Pos2>,

    // Request status
    busy_count: usize,
    status_banner: String,
    error_banner: Option<String>,
    auto_detect_next_load: bool,
}

impl AerialCounterApp {
    /// Initialize app theme (light-mode production default) and async channels.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_egui_theme(&cc.egui_ctx, false);
        let (api_tx, api_rx) = mpsc::channel();
        let (upload_tx, upload_rx) = mpsc::channel();

        Self {
            api_base: default_api_base(),
            show_connection_settings: false,
            dark_mode: false,
            active_tab: ActiveTab::Analyzer,
            api_tx,
            api_rx,
            upload_tx,
            upload_rx,
            health: None,
            presets: Vec::new(),
            selected_preset_id: None,
            benchmark: None,
            startup_triggered: false,
            scene_name: "No image loaded".to_owned(),
            image_bytes: None,
            image_size: [0, 0],
            texture: None,
            ground_truth: Vec::new(),
            mode: InferenceMode::Sahi,
            confidence_threshold: 0.35,
            slice_size: 640,
            overlap_ratio: 0.20,
            include_heavy_vehicles: false,
            tool: CanvasTool::Smart,
            show_confidence: true,
            show_sahi_grid: false,
            show_removed_ghost: true,
            show_ground_truth: false,
            list_filter: ListFilter::All,
            boxes: Vec::new(),
            tiles: Vec::new(),
            undo_stack: Vec::new(),
            manual_counter: 0,
            selected_box_idx: None,
            last_detect_info: None,
            compare_result: None,
            last_sync: None,
            road_history: Vec::new(),
            zoom: 1.0,
            pan: Vec2::ZERO,
            needs_fit: true,
            drag_active: false,
            drag_start_screen: None,
            drag_start_img: None,
            drag_current_img: None,
            busy_count: 0,
            status_banner: "Connecting to detection API...".to_owned(),
            error_banner: None,
            auto_detect_next_load: true,
        }
    }

    fn palette(&self) -> ThemePalette {
        if self.dark_mode {
            ThemePalette::dark()
        } else {
            ThemePalette::light()
        }
    }

    fn refresh_backend_metadata(&mut self, ctx: &egui::Context) {
        fetch_health(&self.api_base, self.api_tx.clone(), ctx.clone());
        fetch_presets(&self.api_base, self.api_tx.clone(), ctx.clone());
        fetch_benchmark(&self.api_base, self.api_tx.clone(), ctx.clone());
    }

    fn detect_params(&self) -> DetectParams {
        DetectParams {
            mode: self.mode.as_str().to_owned(),
            confidence_threshold: self.confidence_threshold,
            slice_size: self.slice_size,
            overlap_ratio: self.overlap_ratio,
            include_heavy_vehicles: self.include_heavy_vehicles,
        }
    }

    fn run_detection(&mut self, ctx: &egui::Context) {
        let Some(bytes) = self.image_bytes.as_ref() else {
            self.error_banner = Some("Upload or drop an aerial image first.".to_owned());
            return;
        };
        self.busy_count += 1;
        self.error_banner = None;
        self.status_banner = format!("Running {} detection on {}...", self.mode.label(), self.scene_name);
        post_detect(
            &self.api_base,
            &self.scene_name,
            bytes,
            &self.detect_params(),
            self.api_tx.clone(),
            ctx.clone(),
        );
    }

    fn run_compare(&mut self, ctx: &egui::Context) {
        let Some(bytes) = self.image_bytes.as_ref() else {
            self.error_banner = Some("Upload or drop an aerial image first.".to_owned());
            return;
        };
        self.busy_count += 1;
        self.error_banner = None;
        self.status_banner = "Running Baseline vs. SAHI side-by-side comparison...".to_owned();
        post_compare(
            &self.api_base,
            &self.scene_name,
            bytes,
            &self.detect_params(),
            self.api_tx.clone(),
            ctx.clone(),
        );
    }

    fn sync_annotations(&mut self, ctx: &egui::Context) {
        if self.image_size[0] == 0 {
            self.error_banner = Some("Load an image before syncing corrections.".to_owned());
            return;
        }
        let payload = SyncAnnotationsRequest {
            scene_name: self.scene_name.clone(),
            mode: self.mode.as_str().to_owned(),
            image_width: self.image_size[0],
            image_height: self.image_size[1],
            boxes: self
                .boxes
                .iter()
                .map(|b| AnalystBoxPayload {
                    id: b.id.clone(),
                    x1: b.bb.x,
                    y1: b.bb.y,
                    x2: b.bb.x_max(),
                    y2: b.bb.y_max(),
                    confidence: b.confidence,
                    class_name: b.class_name.clone(),
                    source: b.source.clone(),
                    removed: b.removed,
                })
                .collect(),
        };
        self.busy_count += 1;
        self.status_banner = "Syncing analyst corrections to backend...".to_owned();
        post_sync_annotations(&self.api_base, &payload, self.api_tx.clone(), ctx.clone());
    }

    fn record_road_section(&mut self) {
        if self.image_size[0] == 0 || self.last_detect_info.is_none() {
            return;
        }
        let summary = summarize_boxes(&self.boxes);
        let entry = RoadSectionRecord {
            scene_name: self.scene_name.clone(),
            mode_label: self.mode.label().to_owned(),
            corrected_count: summary.corrected_total,
            raw_count: summary.raw_detector_count,
            width: self.image_size[0],
            height: self.image_size[1],
        };
        if let Some(existing) = self
            .road_history
            .iter_mut()
            .find(|r| r.scene_name == entry.scene_name)
        {
            *existing = entry;
        } else {
            self.road_history.insert(0, entry);
            if self.road_history.len() > 12 {
                self.road_history.truncate(12);
            }
        }
    }

    fn set_texture_from_decoded(
        &mut self,
        ctx: &egui::Context,
        name: String,
        original_bytes: Vec<u8>,
        dyn_img: image::DynamicImage,
        is_preset: bool,
    ) {
        let orig_w = dyn_img.width();
        let orig_h = dyn_img.height();

        let display_img = if orig_w > MAX_DISPLAY_TEXTURE_SIDE || orig_h > MAX_DISPLAY_TEXTURE_SIDE {
            dyn_img.resize(
                MAX_DISPLAY_TEXTURE_SIDE,
                MAX_DISPLAY_TEXTURE_SIDE,
                FilterType::Triangle,
            )
        } else {
            dyn_img
        };

        let rgba = display_img.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        let color_img = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
        let tex = ctx.load_texture(&name, color_img, egui::TextureOptions::LINEAR);

        self.image_size = [orig_w, orig_h];
        self.texture = Some(tex);
        self.image_bytes = Some(original_bytes);
        self.scene_name = name;
        self.boxes.clear();
        self.tiles.clear();
        self.undo_stack.clear();
        self.selected_box_idx = None;
        self.last_detect_info = None;
        self.compare_result = None;
        self.last_sync = None;
        if !is_preset {
            self.selected_preset_id = None;
            self.ground_truth.clear();
            self.show_ground_truth = false;
        }
        self.needs_fit = true;
        self.error_banner = None;
        self.status_banner = format!("Loaded {} ({}×{} px)", self.scene_name, orig_w, orig_h);
        if self.auto_detect_next_load {
            self.run_detection(ctx);
        }
    }

    fn load_image_from_bytes(
        &mut self,
        ctx: &egui::Context,
        name: String,
        bytes: Vec<u8>,
        is_preset: bool,
    ) {
        if bytes.is_empty() {
            self.error_banner = Some(format!("Selected file '{name}' is empty (0 bytes)."));
            return;
        }
        match image::load_from_memory(&bytes) {
            Ok(dyn_img) => {
                self.set_texture_from_decoded(ctx, name, bytes, dyn_img, is_preset);
            }
            Err(_) => {
                // Fall back to backend Pillow/OpenCV normalization for exotic/CMYK/AVIF/EXIF images
                self.busy_count += 1;
                self.error_banner = None;
                self.status_banner = format!("Normalizing image '{name}' via backend...");
                post_normalize_image(
                    &self.api_base,
                    name,
                    bytes,
                    self.api_tx.clone(),
                    ctx.clone(),
                );
            }
        }
    }

    fn load_preset_by_id(&mut self, ctx: &egui::Context, scene_id: String, show_gt: bool) {
        self.selected_preset_id = Some(scene_id.clone());
        self.ground_truth.clear();
        self.show_ground_truth = show_gt;
        self.busy_count += 1;
        self.error_banner = None;
        self.status_banner = format!("Loading preset scene {scene_id}...");
        fetch_preset_scene(&self.api_base, scene_id, self.api_tx.clone(), ctx.clone());
    }

    fn apply_detection_response(&mut self, resp: DetectionResponse) {
        self.mode = if resp.mode == "baseline" {
            InferenceMode::Baseline
        } else {
            InferenceMode::Sahi
        };
        self.boxes = resp
            .detections
            .iter()
            .cloned()
            .map(EditableBox::from_api)
            .collect();
        self.tiles = resp.tiles.clone();
        self.undo_stack.clear();
        self.selected_box_idx = None;
        self.last_sync = None;
        self.status_banner = format!(
            "{} detected {} car(s) in {:.0} ms",
            self.mode.label(),
            resp.car_count,
            resp.inference_ms
        );
        self.last_detect_info = Some(resp);
        self.record_road_section();
    }

    fn toggle_box_removed(&mut self, idx: usize) {
        if let Some(item) = self.boxes.get_mut(idx) {
            if item.is_manual() {
                let removed = self.boxes.remove(idx);
                self.undo_stack
                    .push(EditAction::DeleteManual { index: idx, item: removed });
                self.selected_box_idx = None;
            } else {
                let prev = item.removed;
                item.removed = !prev;
                self.undo_stack.push(EditAction::ToggleRemoved {
                    index: idx,
                    previous: prev,
                });
                self.selected_box_idx = Some(idx);
            }
            self.last_sync = None;
            self.record_road_section();
        }
    }

    fn add_manual_box(&mut self, bb: BbF) {
        let img_w = self.image_size[0] as f32;
        let img_h = self.image_size[1] as f32;
        let clamped = bb.clamped(img_w, img_h);
        if clamped.w < 4.0 || clamped.h < 4.0 {
            return;
        }
        self.manual_counter += 1;
        let id = format!("manual-{}", self.manual_counter);
        self.boxes.push(EditableBox {
            id: id.clone(),
            bb: clamped,
            confidence: 1.0,
            class_name: "car".to_owned(),
            source: "manual".to_owned(),
            removed: false,
        });
        self.selected_box_idx = Some(self.boxes.len() - 1);
        self.undo_stack.push(EditAction::AddManual { box_id: id });
        self.last_sync = None;
        self.record_road_section();
    }

    fn undo_last_edit(&mut self) {
        let Some(action) = self.undo_stack.pop() else {
            return;
        };
        match action {
            EditAction::ToggleRemoved { index, previous } => {
                if let Some(b) = self.boxes.get_mut(index) {
                    b.removed = previous;
                }
            }
            EditAction::AddManual { box_id } => {
                if let Some(pos) = self.boxes.iter().position(|b| b.id == box_id) {
                    self.boxes.remove(pos);
                }
            }
            EditAction::DeleteManual { index, item } => {
                let insert_at = index.min(self.boxes.len());
                self.boxes.insert(insert_at, item);
            }
        }
        self.selected_box_idx = None;
        self.last_sync = None;
        self.record_road_section();
    }

    fn reset_analyst_edits(&mut self) {
        self.boxes.retain(|b| !b.is_manual());
        for b in &mut self.boxes {
            b.removed = false;
        }
        self.undo_stack.clear();
        self.selected_box_idx = None;
        self.last_sync = None;
        self.record_road_section();
    }

    fn poll_async_events(&mut self, ctx: &egui::Context) {
        while let Ok(res) = self.upload_rx.try_recv() {
            match res {
                Ok(file) => {
                    self.auto_detect_next_load = true;
                    self.load_image_from_bytes(ctx, file.name, file.bytes, false);
                }
                Err(msg) => {
                    self.error_banner = Some(msg);
                }
            }
        }

        // Handle drag-and-drop image uploads
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if let Some(df) = dropped.into_iter().next() {
            let name = df
                .path()
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "dropped_aerial.jpg".to_owned());

            #[cfg(target_arch = "wasm32")]
            {
                let tx = self.upload_tx.clone();
                let ctx_clone = ctx.clone();
                wasm_bindgen_futures::spawn_local(async move {
                    let res = df
                        .bytes_async()
                        .await
                        .map(|bytes| UploadedFile { name, bytes });
                    let _ = tx.send(res);
                    ctx_clone.request_repaint();
                });
            }

            #[cfg(not(target_arch = "wasm32"))]
            {
                match df.bytes() {
                    Ok(bytes) => {
                        self.auto_detect_next_load = true;
                        self.load_image_from_bytes(ctx, name, bytes, false);
                    }
                    Err(e) => {
                        self.error_banner = Some(format!("Cannot read dropped file: {e}"));
                    }
                }
            }
        }

        while let Ok(ev) = self.api_rx.try_recv() {
            match ev {
                ApiEvent::Health(Ok(h)) => {
                    self.status_banner = format!(
                        "Detection engine ready ({})",
                        h.device.as_deref().unwrap_or("cpu")
                    );
                    self.health = Some(h);
                }
                ApiEvent::Health(Err(e)) => {
                    self.error_banner = Some(format!("Backend health check failed: {e}"));
                }
                ApiEvent::Presets(Ok(list)) => {
                    let should_autoload =
                        self.image_bytes.is_none() && self.selected_preset_id.is_none();
                    let default_id = list
                        .iter()
                        .find(|p| p.category == "crowded")
                        .or_else(|| list.first())
                        .map(|p| p.scene_id.clone());
                    self.presets = list;
                    if should_autoload {
                        if let Some(sid) = default_id {
                            self.auto_detect_next_load = true;
                            self.load_preset_by_id(ctx, sid, false);
                        }
                    }
                }
                ApiEvent::Presets(Err(e)) => {
                    self.error_banner = Some(format!("Failed to load presets: {e}"));
                }
                ApiEvent::Benchmark(Ok(report)) => {
                    self.benchmark = Some(report);
                }
                ApiEvent::Benchmark(Err(e)) => {
                    log::warn!("Benchmark load note: {e}");
                }
                ApiEvent::PresetLoaded {
                    scene_id,
                    bytes,
                    gt,
                } => {
                    self.busy_count = self.busy_count.saturating_sub(1);
                    if let Some(gt_boxes) = gt {
                        self.ground_truth = gt_boxes;
                    }
                    match bytes {
                        Ok(raw) => {
                            self.load_image_from_bytes(
                                ctx,
                                format!("{scene_id}.jpg"),
                                raw,
                                true,
                            );
                        }
                        Err(e) => {
                            self.error_banner = Some(format!("Failed to load preset: {e}"));
                        }
                    }
                }
                ApiEvent::PresetGroundTruth { scene_id, gt } => {
                    if self.selected_preset_id.as_deref() == Some(scene_id.as_str()) {
                        if let Ok(boxes) = gt {
                            self.ground_truth = boxes;
                        }
                    }
                }
                ApiEvent::NormalizedPreview {
                    filename,
                    original_bytes,
                    png_bytes,
                } => {
                    self.busy_count = self.busy_count.saturating_sub(1);
                    match png_bytes {
                        Ok(png) => match image::load_from_memory(&png) {
                            Ok(dyn_img) => {
                                self.set_texture_from_decoded(
                                    ctx,
                                    filename,
                                    original_bytes,
                                    dyn_img,
                                    false,
                                );
                            }
                            Err(e) => {
                                self.error_banner = Some(format!(
                                    "Could not decode preview for '{filename}': {e}"
                                ));
                            }
                        },
                        Err(e) => {
                            self.error_banner =
                                Some(format!("Unsupported image format '{filename}': {e}"));
                        }
                    }
                }
                ApiEvent::Detect(res) => {
                    self.busy_count = self.busy_count.saturating_sub(1);
                    match res {
                        Ok(det) => {
                            self.error_banner = None;
                            self.apply_detection_response(det);
                        }
                        Err(e) => {
                            self.error_banner = Some(format!("Detection error: {e}"));
                        }
                    }
                }
                ApiEvent::Compare(res) => {
                    self.busy_count = self.busy_count.saturating_sub(1);
                    match res {
                        Ok(cmp) => {
                            self.error_banner = None;
                            let active = match self.mode {
                                InferenceMode::Baseline => cmp.baseline.clone(),
                                InferenceMode::Sahi => cmp.sahi.clone(),
                            };
                            self.apply_detection_response(active);
                            self.status_banner = format!(
                                "Comparison complete: Baseline={} vs SAHI={} (Δ {:+})",
                                cmp.baseline.car_count, cmp.sahi.car_count, cmp.count_delta
                            );
                            self.compare_result = Some(cmp);
                        }
                        Err(e) => {
                            self.error_banner = Some(format!("Compare error: {e}"));
                        }
                    }
                }
                ApiEvent::Sync(res) => {
                    self.busy_count = self.busy_count.saturating_sub(1);
                    match res {
                        Ok(sync_resp) => {
                            self.error_banner = None;
                            self.status_banner = format!(
                                "Saved session {} ({} cars) → {}",
                                sync_resp.session_id,
                                sync_resp.corrected_car_count,
                                sync_resp.saved_path
                            );
                            self.last_sync = Some(sync_resp);
                        }
                        Err(e) => {
                            self.error_banner = Some(format!("Sync error: {e}"));
                        }
                    }
                }
            }
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let p = self.palette();
        egui::Panel::top("top_header")
            .frame(
                Frame::new()
                    .fill(p.header_bg)
                    .inner_margin(Margin::symmetric(16, 10))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Aerial Traffic Counter")
                            .size(18.0)
                            .strong()
                            .color(p.text_primary),
                    );
                    Frame::new()
                        .fill(p.card_accent_bg)
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(6, 2))
                        .stroke(Stroke::new(1.0, p.brand))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new("VisDrone YOLOv8s + SAHI")
                                    .size(11.0)
                                    .strong()
                                    .color(p.brand),
                            );
                        });

                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(4.0);

                    if ui
                        .selectable_label(self.active_tab == ActiveTab::Analyzer, "Road Analyzer")
                        .clicked()
                    {
                        self.active_tab = ActiveTab::Analyzer;
                    }
                    if ui
                        .selectable_label(
                            self.active_tab == ActiveTab::Benchmark,
                            "MAE Benchmark & Missed-Car Report",
                        )
                        .clicked()
                    {
                        self.active_tab = ActiveTab::Benchmark;
                        if self.benchmark.is_none() {
                            fetch_benchmark(&self.api_base, self.api_tx.clone(), ctx.clone());
                        }
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let theme_label = if self.dark_mode { "Light Mode" } else { "Dark Mode" };
                        if ui.small_button(theme_label).clicked() {
                            self.dark_mode = !self.dark_mode;
                            apply_egui_theme(ctx, self.dark_mode);
                        }

                        if ui
                            .selectable_label(self.show_connection_settings, "API Config")
                            .clicked()
                        {
                            self.show_connection_settings = !self.show_connection_settings;
                        }

                        if ui.small_button("Reconnect").clicked() {
                            self.refresh_backend_metadata(ctx);
                        }

                        let (badge_txt, badge_col) = match &self.health {
                            Some(h) if h.model_loaded => (
                                format!("● Ready ({})", h.device.as_deref().unwrap_or("cpu")),
                                p.ok_green,
                            ),
                            Some(_) => ("● Model Unavailable".to_owned(), p.fp_red),
                            None => ("○ Connecting...".to_owned(), p.warn_amber),
                        };
                        ui.label(egui::RichText::new(badge_txt).size(12.0).strong().color(badge_col));

                        if self.busy_count > 0 {
                            ui.spinner();
                        }
                    });
                });

                if self.show_connection_settings {
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Backend Endpoint:")
                                .size(12.0)
                                .color(p.text_secondary),
                        );
                        let resp = ui.text_edit_singleline(&mut self.api_base);
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            self.refresh_backend_metadata(ctx);
                        }
                        if ui.small_button("Apply & Reconnect").clicked() {
                            self.refresh_backend_metadata(ctx);
                        }
                        ui.label(
                            egui::RichText::new("(Leave blank for same-origin deployment)")
                                .size(11.0)
                                .color(p.text_muted),
                        );
                    });
                }
            });
    }

    fn render_left_sidebar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let p = self.palette();
        let is_busy = self.busy_count > 0;

        egui::Panel::left("controls_panel")
            .resizable(true)
            .default_size(286.0)
            .min_size(248.0)
            .max_size(360.0)
            .frame(
                Frame::new()
                    .fill(p.sidebar_bg)
                    .inner_margin(Margin::same(14))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("1. AERIAL IMAGE SOURCE")
                            .size(11.0)
                            .strong()
                            .color(p.text_muted),
                    );
                    ui.add_space(6.0);

                    if ui
                        .add_sized(
                            [ui.available_width(), 36.0],
                            egui::Button::new(
                                egui::RichText::new("Upload Aerial Highway / Road Image")
                                    .strong()
                                    .color(p.brand_fg),
                            )
                            .fill(p.brand),
                        )
                        .clicked()
                    {
                        trigger_image_upload(self.upload_tx.clone(), ctx.clone());
                    }
                    ui.add_space(3.0);
                    ui.label(
                        egui::RichText::new("Supports JPG, PNG, WebP, BMP, TIFF or drag & drop onto the canvas.")
                            .size(11.0)
                            .color(p.text_muted),
                    );

                    ui.add_space(10.0);
                    ui.label(
                        egui::RichText::new("Sample Road Scenes (VisDrone)")
                            .size(12.0)
                            .strong()
                            .color(p.text_primary),
                    );
                    ui.add_space(4.0);

                    // Quick 1-click scene buttons for comparing sparse vs crowded vs failure case
                    let sparse_id = self
                        .presets
                        .iter()
                        .find(|pr| pr.category == "sparse")
                        .map(|pr| pr.scene_id.clone());
                    let crowded_id = self
                        .presets
                        .iter()
                        .find(|pr| pr.category == "crowded")
                        .map(|pr| pr.scene_id.clone());
                    let case_id = self
                        .presets
                        .iter()
                        .find(|pr| pr.category == "case_study")
                        .map(|pr| pr.scene_id.clone());

                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(sparse_id.is_some() && !is_busy, egui::Button::new("Sparse"))
                            .clicked()
                        {
                            if let Some(sid) = sparse_id {
                                self.auto_detect_next_load = true;
                                self.load_preset_by_id(ctx, sid, false);
                            }
                        }
                        if ui
                            .add_enabled(crowded_id.is_some() && !is_busy, egui::Button::new("Crowded"))
                            .clicked()
                        {
                            if let Some(sid) = crowded_id {
                                self.auto_detect_next_load = true;
                                self.load_preset_by_id(ctx, sid, false);
                            }
                        }
                        if ui
                            .add_enabled(case_id.is_some() && !is_busy, egui::Button::new("Missed-Car"))
                            .clicked()
                        {
                            if let Some(sid) = case_id {
                                self.auto_detect_next_load = true;
                                self.load_preset_by_id(ctx, sid, true);
                            }
                        }
                    });

                    ui.add_space(4.0);
                    let current_preset_label = self
                        .presets
                        .iter()
                        .find(|pr| Some(&pr.scene_id) == self.selected_preset_id.as_ref())
                        .map(|pr| pr.title.as_str())
                        .unwrap_or(if self.presets.is_empty() {
                            "Loading preset scenes..."
                        } else {
                            "Select from 20 VisDrone scenes..."
                        });

                    let mut clicked_preset: Option<(String, bool)> = None;
                    egui::ComboBox::from_id_salt("preset_combo")
                        .width(ui.available_width())
                        .selected_text(current_preset_label)
                        .show_ui(ui, |ui| {
                            for pr in &self.presets {
                                let selected = Some(&pr.scene_id) == self.selected_preset_id.as_ref();
                                let tag = match pr.category.as_str() {
                                    "case_study" => "[CASE STUDY]",
                                    "crowded" => "[CROWDED]",
                                    _ => "[SPARSE]",
                                };
                                if ui
                                    .selectable_label(selected, format!("{tag} {}", pr.title))
                                    .clicked()
                                {
                                    clicked_preset =
                                        Some((pr.scene_id.clone(), pr.category == "case_study"));
                                }
                            }
                        });
                    if let Some((sid, show_gt)) = clicked_preset {
                        self.auto_detect_next_load = true;
                        self.load_preset_by_id(ctx, sid, show_gt);
                    }

                    ui.add_space(14.0);
                    ui.separator();
                    ui.add_space(10.0);

                    ui.label(
                        egui::RichText::new("2. DETECTOR & REFINEMENT")
                            .size(11.0)
                            .strong()
                            .color(p.text_muted),
                    );
                    ui.add_space(6.0);

                    ui.radio_value(
                        &mut self.mode,
                        InferenceMode::Sahi,
                        "SAHI Tiled Inference (Recommended)",
                    );
                    ui.radio_value(
                        &mut self.mode,
                        InferenceMode::Baseline,
                        "Baseline Full-Image YOLOv8s",
                    );

                    ui.add_space(6.0);
                    ui.add(
                        egui::Slider::new(&mut self.confidence_threshold, 0.15..=0.80)
                            .text("Confidence")
                            .fixed_decimals(2),
                    );

                    ui.add_enabled_ui(self.mode == InferenceMode::Sahi, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Tile size:");
                            for sz in [480_u32, 512, 640] {
                                ui.selectable_value(&mut self.slice_size, sz, format!("{sz}px"));
                            }
                        });
                        ui.add(
                            egui::Slider::new(&mut self.overlap_ratio, 0.10..=0.35)
                                .text("Overlap")
                                .fixed_decimals(2),
                        );
                    });

                    ui.checkbox(
                        &mut self.include_heavy_vehicles,
                        "Include vans, trucks & buses",
                    );

                    ui.add_space(8.0);
                    let has_image = self.image_bytes.is_some();
                    let run_lbl = if is_busy { "Processing..." } else { "Detect Cars" };
                    if ui
                        .add_enabled(
                            has_image && !is_busy,
                            egui::Button::new(
                                egui::RichText::new(run_lbl).strong().color(p.brand_fg),
                            )
                            .fill(p.ok_green)
                            .min_size(Vec2::new(ui.available_width(), 34.0)),
                        )
                        .clicked()
                    {
                        self.run_detection(ctx);
                    }

                    ui.add_space(5.0);
                    if ui
                        .add_enabled(
                            has_image && !is_busy,
                            egui::Button::new("Compare Baseline vs. SAHI")
                                .min_size(Vec2::new(ui.available_width(), 30.0)),
                        )
                        .clicked()
                    {
                        self.run_compare(ctx);
                    }

                    ui.add_space(14.0);
                    ui.separator();
                    ui.add_space(10.0);

                    ui.label(
                        egui::RichText::new("3. OVERLAY LAYERS")
                            .size(11.0)
                            .strong()
                            .color(p.text_muted),
                    );
                    ui.add_space(4.0);
                    ui.checkbox(&mut self.show_confidence, "Show confidence badges");
                    ui.checkbox(&mut self.show_sahi_grid, "Show SAHI tile grid");
                    ui.checkbox(&mut self.show_removed_ghost, "Show removed false positives");
                    if !self.ground_truth.is_empty() {
                        ui.checkbox(&mut self.show_ground_truth, "Show VisDrone ground truth");
                    }
                });
            });
    }

    fn render_right_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let p = self.palette();
        let summary = summarize_boxes(&self.boxes);
        let is_busy = self.busy_count > 0;

        egui::Panel::right("summary_panel")
            .resizable(true)
            .default_size(330.0)
            .min_size(280.0)
            .max_size(430.0)
            .frame(
                Frame::new()
                    .fill(p.sidebar_bg)
                    .inner_margin(Margin::same(14))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                // Big corrected count KPI card directly beside the canvas
                Frame::new()
                    .fill(p.card_accent_bg)
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(14))
                    .stroke(Stroke::new(1.2, p.brand))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("CORRECTED TOTAL")
                                    .size(11.0)
                                    .strong()
                                    .color(p.text_muted),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let (density_lbl, density_col) = if summary.corrected_total >= 35 {
                                    ("CONGESTED", p.fp_red)
                                } else if summary.corrected_total >= 15 {
                                    ("MODERATE", p.warn_amber)
                                } else {
                                    ("SPARSE", p.ok_green)
                                };
                                Frame::new()
                                    .fill(p.card_bg)
                                    .corner_radius(CornerRadius::same(4))
                                    .inner_margin(Margin::symmetric(6, 2))
                                    .stroke(Stroke::new(1.0, density_col))
                                    .show(ui, |ui| {
                                        ui.label(
                                            egui::RichText::new(density_lbl)
                                                .size(10.0)
                                                .strong()
                                                .color(density_col),
                                        );
                                    });
                            });
                        });

                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("{}", summary.corrected_total))
                                    .size(44.0)
                                    .strong()
                                    .color(p.ok_green),
                            );
                            ui.add_space(8.0);
                            ui.vertical(|ui| {
                                ui.add_space(6.0);
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Detector Estimate: {}",
                                        summary.raw_detector_count
                                    ))
                                    .size(12.0)
                                    .color(p.text_secondary),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Removed False Positives: -{}",
                                        summary.removed_false_positives
                                    ))
                                    .size(12.0)
                                    .color(p.fp_red),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Marked Missed Cars: +{}",
                                        summary.added_missed_cars
                                    ))
                                    .size(12.0)
                                    .color(p.manual_blue),
                                );
                            });
                        });

                        if !self.ground_truth.is_empty() {
                            let gt_n = self.ground_truth.len();
                            let err = summary.corrected_total.abs_diff(gt_n);
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(format!("VisDrone Ground Truth: {gt_n}"))
                                        .size(12.0)
                                        .strong()
                                        .color(p.gt_amber),
                                );
                                ui.label(
                                    egui::RichText::new(format!("| Count Error: {err}"))
                                        .size(12.0)
                                        .strong()
                                        .color(p.text_primary),
                                );
                            });
                        }
                    });

                // Side-by-side compare summary if available
                if let Some(cmp) = self.compare_result.clone() {
                    ui.add_space(8.0);
                    Frame::new()
                        .fill(p.card_bg)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::same(10))
                        .stroke(Stroke::new(1.0, p.border))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new("BASELINE VS. SAHI REFINEMENT")
                                    .size(11.0)
                                    .strong()
                                    .color(p.tile_purple),
                            );
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Baseline: {} ({:.0}ms)",
                                        cmp.baseline.car_count, cmp.baseline.inference_ms
                                    ))
                                    .color(p.text_secondary),
                                );
                                ui.label("→");
                                ui.label(
                                    egui::RichText::new(format!(
                                        "SAHI: {} ({:.0}ms)",
                                        cmp.sahi.car_count, cmp.sahi.inference_ms
                                    ))
                                    .strong()
                                    .color(p.ok_green),
                                );
                            });
                            ui.label(
                                egui::RichText::new(format!(
                                    "Delta: {:+} vehicles via tiling",
                                    cmp.count_delta
                                ))
                                .size(11.5)
                                .color(p.brand),
                            );
                            ui.horizontal(|ui| {
                                let is_base = self.mode == InferenceMode::Baseline;
                                if ui.selectable_label(is_base, "Show Baseline").clicked() {
                                    self.apply_detection_response(cmp.baseline);
                                }
                                if ui.selectable_label(!is_base, "Show SAHI").clicked() {
                                    self.apply_detection_response(cmp.sahi);
                                }
                            });
                        });
                }

                ui.add_space(8.0);
                if ui
                    .add_enabled(
                        self.image_size[0] > 0 && !is_busy,
                        egui::Button::new(
                            egui::RichText::new("Sync Corrections to Backend")
                                .strong()
                                .color(p.brand_fg),
                        )
                        .fill(p.brand)
                        .min_size(Vec2::new(ui.available_width(), 32.0)),
                    )
                    .clicked()
                {
                    self.sync_annotations(ctx);
                }
                if let Some(sync) = &self.last_sync {
                    ui.add_space(3.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "Synced session {} (total: {}) → {}",
                            sync.session_id, sync.corrected_car_count, sync.saved_path
                        ))
                        .size(11.0)
                        .color(p.ok_green),
                    );
                }

                // Road section comparison table (helps analyst compare how busy road sections are)
                if !self.road_history.is_empty() {
                    ui.add_space(10.0);
                    Frame::new()
                        .fill(p.card_bg)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::same(10))
                        .stroke(Stroke::new(1.0, p.border))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("ROAD SECTION COMPARISON")
                                        .size(11.0)
                                        .strong()
                                        .color(p.text_muted),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui.small_button("Clear").clicked() {
                                        self.road_history.clear();
                                    }
                                });
                            });
                            ui.add_space(4.0);
                            let max_cnt = self
                                .road_history
                                .iter()
                                .map(|r| r.corrected_count)
                                .max()
                                .unwrap_or(1)
                                .max(1) as f32;
                            for r in &self.road_history {
                                let frac = (r.corrected_count as f32 / max_cnt).clamp(0.04, 1.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(truncate_label(&r.scene_name, 18))
                                            .size(11.0)
                                            .color(p.text_secondary),
                                    )
                                    .on_hover_text(format!(
                                        "{} ({}×{}, {}) | raw {}",
                                        r.scene_name, r.width, r.height, r.mode_label, r.raw_count
                                    ));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            egui::RichText::new(format!("{} cars", r.corrected_count))
                                                .size(11.5)
                                                .strong()
                                                .color(p.text_primary),
                                        );
                                    });
                                });
                                let (bar_rect, _) = ui.allocate_exact_size(
                                    Vec2::new(ui.available_width(), 5.0),
                                    Sense::hover(),
                                );
                                ui.painter().rect_filled(bar_rect, 2.0, p.canvas_bg);
                                let fill_rect = Rect::from_min_size(
                                    bar_rect.min,
                                    Vec2::new(bar_rect.width() * frac, bar_rect.height()),
                                );
                                ui.painter().rect_filled(fill_rect, 2.0, p.brand);
                                ui.add_space(3.0);
                            }
                        });
                }

                ui.add_space(10.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("DETECTIONS")
                            .size(11.5)
                            .strong()
                            .color(p.text_primary),
                    );
                    ui.selectable_value(&mut self.list_filter, ListFilter::All, "All");
                    ui.selectable_value(&mut self.list_filter, ListFilter::Active, "Active");
                    ui.selectable_value(&mut self.list_filter, ListFilter::RemovedFp, "FP");
                    ui.selectable_value(&mut self.list_filter, ListFilter::Manual, "Added");
                });
                ui.add_space(4.0);

                let mut toggle_idx: Option<usize> = None;
                let mut focus_box: Option<(usize, BbF)> = None;

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.boxes.is_empty() {
                            ui.label(
                                egui::RichText::new("No detections yet.")
                                    .size(12.0)
                                    .color(p.text_muted),
                            );
                        }
                        for (idx, b) in self.boxes.iter().enumerate() {
                            let show = match self.list_filter {
                                ListFilter::All => true,
                                ListFilter::Active => !b.removed,
                                ListFilter::RemovedFp => b.removed && !b.is_manual(),
                                ListFilter::Manual => b.is_manual() && !b.removed,
                            };
                            if !show {
                                continue;
                            }

                            let is_sel = self.selected_box_idx == Some(idx);
                            let bg = if is_sel { p.row_selected_bg } else { p.card_bg };
                            Frame::new()
                                .fill(bg)
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(8, 5))
                                .stroke(Stroke::new(1.0, p.border))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let (tag, col) = if b.is_manual() {
                                            ("MANUAL", p.manual_blue)
                                        } else if b.removed {
                                            ("FP", p.fp_red)
                                        } else {
                                            ("OK", p.ok_green)
                                        };
                                        ui.label(
                                            egui::RichText::new(tag)
                                                .size(10.5)
                                                .strong()
                                                .color(col),
                                        );
                                        let label = if b.is_manual() {
                                            format!("{} ({:.0}×{:.0})", b.class_name, b.bb.w, b.bb.h)
                                        } else {
                                            format!(
                                                "{} {:.0}% ({:.0}×{:.0})",
                                                b.class_name,
                                                b.confidence * 100.0,
                                                b.bb.w,
                                                b.bb.h
                                            )
                                        };
                                        if ui.selectable_label(is_sel, label).clicked() {
                                            focus_box = Some((idx, b.bb));
                                        }
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                let btn_lbl = if b.is_manual() {
                                                    "Del"
                                                } else if b.removed {
                                                    "Restore"
                                                } else {
                                                    "Remove"
                                                };
                                                if ui.small_button(btn_lbl).clicked() {
                                                    toggle_idx = Some(idx);
                                                }
                                            },
                                        );
                                    });
                                });
                            ui.add_space(3.0);
                        }
                    });

                if let Some(idx) = toggle_idx {
                    self.toggle_box_removed(idx);
                }
                if let Some((idx, bb)) = focus_box {
                    self.selected_box_idx = Some(idx);
                    let cx = bb.x + bb.w * 0.5 - self.image_size[0] as f32 * 0.5;
                    let cy = bb.y + bb.h * 0.5 - self.image_size[1] as f32 * 0.5;
                    self.pan = Vec2::new(-cx * self.zoom, -cy * self.zoom);
                }
            });
    }

    fn render_canvas_workspace(&mut self, ui: &mut egui::Ui) {
        let p = self.palette();

        // Keyboard shortcuts for fast analyst workflow
        if ui.input(|i| i.modifiers.command && i.key_pressed(Key::Z)) {
            self.undo_last_edit();
        }
        if ui.input(|i| i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace)) {
            if let Some(idx) = self.selected_box_idx {
                self.toggle_box_removed(idx);
            }
        }

        egui::Panel::top("canvas_toolbar")
            .frame(
                Frame::new()
                    .fill(p.card_bg)
                    .inner_margin(Margin::symmetric(12, 7))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new("Analyst Tool:")
                            .size(12.0)
                            .strong()
                            .color(p.text_primary),
                    );
                    ui.selectable_value(
                        &mut self.tool,
                        CanvasTool::Smart,
                        "Smart (Click=Remove FP, Drag=Add Car)",
                    );
                    ui.selectable_value(
                        &mut self.tool,
                        CanvasTool::DrawManual,
                        "+ Mark Missed Car",
                    );
                    ui.selectable_value(
                        &mut self.tool,
                        CanvasTool::RemoveOnly,
                        "× Remove False Positive",
                    );
                    ui.selectable_value(&mut self.tool, CanvasTool::Pan, "Pan");

                    ui.separator();
                    if ui.small_button("−").clicked() {
                        self.zoom = (self.zoom / 1.25).clamp(0.15, 12.0);
                    }
                    ui.label(
                        egui::RichText::new(format!("{:.0}%", self.zoom * 100.0))
                            .size(11.5)
                            .color(p.text_secondary),
                    );
                    if ui.small_button("+").clicked() {
                        self.zoom = (self.zoom * 1.25).clamp(0.15, 12.0);
                    }
                    if ui.small_button("Fit").clicked() {
                        self.needs_fit = true;
                    }
                    if ui.small_button("100%").clicked() {
                        self.zoom = 1.0;
                        self.pan = Vec2::ZERO;
                    }

                    ui.separator();
                    if ui
                        .add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo").small())
                        .clicked()
                    {
                        self.undo_last_edit();
                    }
                    if ui
                        .add_enabled(
                            self.boxes.iter().any(|b| b.removed || b.is_manual()),
                            egui::Button::new("Reset Edits").small(),
                        )
                        .clicked()
                    {
                        self.reset_analyst_edits();
                    }
                });
            });

        // Bottom status strip
        egui::Panel::bottom("status_strip")
            .frame(
                Frame::new()
                    .fill(p.header_bg)
                    .inner_margin(Margin::symmetric(12, 6))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some(err) = self.error_banner.clone() {
                        ui.label(
                            egui::RichText::new(format!("Error: {err}"))
                                .size(12.0)
                                .strong()
                                .color(p.fp_red),
                        );
                        if ui.small_button("Dismiss").clicked() {
                            self.error_banner = None;
                        }
                    } else {
                        ui.label(
                            egui::RichText::new(&self.status_banner)
                                .size(12.0)
                                .color(p.text_secondary),
                        );
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(
                                "Scroll=Zoom | Right/Middle-drag=Pan | Click box=Toggle FP | Drag=Mark missed car",
                            )
                            .size(11.0)
                            .color(p.text_muted),
                        );
                    });
                });
            });

        // Main image + bounding-box painter
        egui::CentralPanel::default()
            .frame(Frame::new().fill(p.canvas_bg))
            .show(ui, |ui| {
                let avail = ui.available_rect_before_wrap();
                let response = ui.allocate_rect(avail, Sense::click_and_drag());
                let painter = ui.painter_at(avail);

                let Some(tex) = &self.texture else {
                    painter.text(
                        avail.center(),
                        egui::Align2::CENTER_CENTER,
                        "Upload an aerial road image, drop a PNG/JPG here, or pick a VisDrone preset on the left.",
                        FontId::proportional(15.0),
                        p.text_secondary,
                    );
                    return;
                };

                let img_w = self.image_size[0] as f32;
                let img_h = self.image_size[1] as f32;
                if self.needs_fit && img_w > 0.0 && img_h > 0.0 {
                    let scale_x = (avail.width() - 28.0) / img_w;
                    let scale_y = (avail.height() - 28.0) / img_h;
                    self.zoom = scale_x.min(scale_y).clamp(0.15, 6.0);
                    self.pan = Vec2::ZERO;
                    self.needs_fit = false;
                }

                // Zoom with scroll wheel centered on cursor
                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        let old_zoom = self.zoom;
                        let factor = (scroll * 0.002).exp();
                        let new_zoom = (old_zoom * factor).clamp(0.15, 12.0);
                        if let Some(pointer) = response.hover_pos() {
                            let center = avail.center() + self.pan;
                            let rel = (pointer - center) / old_zoom;
                            self.pan = pointer - avail.center() - rel * new_zoom;
                        }
                        self.zoom = new_zoom;
                    }
                }

                // Pan with middle/right drag, or left drag in Pan tool
                let pan_drag = response.dragged_by(egui::PointerButton::Middle)
                    || response.dragged_by(egui::PointerButton::Secondary)
                    || (self.tool == CanvasTool::Pan
                        && response.dragged_by(egui::PointerButton::Primary));
                if pan_drag {
                    self.pan += response.drag_delta();
                }

                let zoom = self.zoom;
                let img_center_screen = avail.center() + self.pan;
                let half_size = Vec2::new(img_w, img_h) * (zoom * 0.5);
                let img_rect = Rect::from_center_size(img_center_screen, half_size * 2.0);

                let screen_to_img = |pt: Pos2| -> Pos2 {
                    Pos2::new(
                        (pt.x - img_rect.min.x) / zoom,
                        (pt.y - img_rect.min.y) / zoom,
                    )
                };
                let img_to_screen = |ix: f32, iy: f32| -> Pos2 {
                    Pos2::new(img_rect.min.x + ix * zoom, img_rect.min.y + iy * zoom)
                };

                // Draw image frame with subtle shadow border
                painter.rect_stroke(
                    img_rect,
                    0.0,
                    Stroke::new(1.0, p.border),
                    StrokeKind::Outside,
                );
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                // Optional SAHI slice grid overlay
                if self.show_sahi_grid && !self.tiles.is_empty() {
                    for (t_idx, tile) in self.tiles.iter().enumerate() {
                        let r = Rect::from_min_max(
                            img_to_screen(tile.x1 as f32, tile.y1 as f32),
                            img_to_screen(tile.x2 as f32, tile.y2 as f32),
                        );
                        painter.rect_stroke(
                            r,
                            0.0,
                            Stroke::new(1.4, p.tile_purple.linear_multiply(0.75)),
                            StrokeKind::Inside,
                        );
                        painter.text(
                            r.min + Vec2::new(5.0, 4.0),
                            egui::Align2::LEFT_TOP,
                            format!("Tile {}", t_idx + 1),
                            FontId::proportional(11.0),
                            p.tile_purple,
                        );
                    }
                }

                // Optional VisDrone Ground Truth boxes
                if self.show_ground_truth {
                    for gt in &self.ground_truth {
                        let r = Rect::from_min_max(
                            img_to_screen(gt.x1, gt.y1),
                            img_to_screen(gt.x2, gt.y2),
                        );
                        painter.rect_stroke(
                            r,
                            1.0,
                            Stroke::new(1.5, p.gt_amber),
                            StrokeKind::Outside,
                        );
                    }
                }

                let hover_img = response.hover_pos().map(screen_to_img);
                let hovered_idx = hover_img.and_then(|pt| {
                    hit_test_box(&self.boxes, pt.x, pt.y, self.show_removed_ghost)
                });

                // Unified press/drag/release interaction using screen-space distance threshold
                if self.tool != CanvasTool::Pan {
                    let primary_pressed = response.hovered()
                        && ui.input(|i| i.pointer.button_pressed(egui::PointerButton::Primary));
                    let primary_down =
                        ui.input(|i| i.pointer.button_down(egui::PointerButton::Primary));
                    let primary_released =
                        ui.input(|i| i.pointer.button_released(egui::PointerButton::Primary));
                    let pointer_pos = ui.input(|i| i.pointer.interact_pos());

                    if primary_pressed {
                        if let Some(pos) = pointer_pos {
                            self.drag_active = true;
                            self.drag_start_screen = Some(pos);
                            let ip = screen_to_img(pos);
                            self.drag_start_img = Some(ip);
                            self.drag_current_img = Some(ip);
                        }
                    } else if self.drag_active && primary_down {
                        if let Some(pos) = pointer_pos {
                            self.drag_current_img = Some(screen_to_img(pos));
                        }
                    } else if self.drag_active && primary_released {
                        let end_screen = pointer_pos.or(self.drag_start_screen);
                        if let (Some(s0), Some(s1), Some(i0), Some(i1)) = (
                            self.drag_start_screen,
                            end_screen,
                            self.drag_start_img,
                            self.drag_current_img,
                        ) {
                            let screen_dist = s0.distance(s1);
                            match self.tool {
                                CanvasTool::Smart => {
                                    if screen_dist < 6.0 {
                                        if let Some(idx) = hit_test_box(
                                            &self.boxes,
                                            i0.x,
                                            i0.y,
                                            self.show_removed_ghost,
                                        ) {
                                            self.toggle_box_removed(idx);
                                        }
                                    } else {
                                        let bb = BbF::from_xyxy(i0.x, i0.y, i1.x, i1.y);
                                        self.add_manual_box(bb);
                                    }
                                }
                                CanvasTool::DrawManual => {
                                    if screen_dist >= 5.0 {
                                        let bb = BbF::from_xyxy(i0.x, i0.y, i1.x, i1.y);
                                        self.add_manual_box(bb);
                                    }
                                }
                                CanvasTool::RemoveOnly => {
                                    if screen_dist < 8.0 {
                                        if let Some(idx) = hit_test_box(
                                            &self.boxes,
                                            i0.x,
                                            i0.y,
                                            self.show_removed_ghost,
                                        ) {
                                            self.toggle_box_removed(idx);
                                        }
                                    }
                                }
                                CanvasTool::Pan => {}
                            }
                        }
                        self.drag_active = false;
                        self.drag_start_screen = None;
                        self.drag_start_img = None;
                        self.drag_current_img = None;
                    } else if !primary_down {
                        self.drag_active = false;
                    }
                }

                // Draw detection boxes
                for (idx, b) in self.boxes.iter().enumerate() {
                    if b.removed && !self.show_removed_ghost {
                        continue;
                    }
                    let rect = Rect::from_min_max(
                        img_to_screen(b.bb.x, b.bb.y),
                        img_to_screen(b.bb.x_max(), b.bb.y_max()),
                    );
                    let is_hovered = hovered_idx == Some(idx);
                    let is_selected = self.selected_box_idx == Some(idx);

                    let (stroke_col, fill_col, width) = if b.is_manual() {
                        (
                            Color32::from_rgb(37, 99, 235),
                            Color32::from_rgba_unmultiplied(37, 99, 235, 42),
                            if is_hovered || is_selected { 2.8 } else { 2.0 },
                        )
                    } else if b.removed {
                        (
                            Color32::from_rgba_unmultiplied(220, 38, 38, 185),
                            Color32::from_rgba_unmultiplied(220, 38, 38, 22),
                            1.4,
                        )
                    } else {
                        (
                            Color32::from_rgb(16, 185, 129),
                            Color32::from_rgba_unmultiplied(
                                16,
                                185,
                                129,
                                if is_hovered || is_selected { 52 } else { 18 },
                            ),
                            if is_hovered || is_selected { 2.6 } else { 1.7 },
                        )
                    };

                    painter.rect(
                        rect,
                        2.0,
                        fill_col,
                        Stroke::new(width, stroke_col),
                        StrokeKind::Outside,
                    );
                    if b.removed {
                        painter.line_segment([rect.min, rect.max], Stroke::new(1.4, stroke_col));
                    }

                    if self.show_confidence && !b.removed && self.zoom >= 0.45 {
                        let tag = if b.is_manual() {
                            "manual".to_owned()
                        } else {
                            format!("{:.0}%", b.confidence * 100.0)
                        };
                        let label_pos = Pos2::new(
                            rect.min.x,
                            (rect.min.y - 14.0).max(avail.min.y + 2.0),
                        );
                        let galley = painter.layout_no_wrap(
                            tag,
                            FontId::proportional(10.0),
                            Color32::WHITE,
                        );
                        let pill_rect = Rect::from_min_size(
                            label_pos,
                            galley.size() + Vec2::new(6.0, 2.0),
                        );
                        painter.rect_filled(pill_rect, 2.0, stroke_col);
                        painter.galley(label_pos + Vec2::new(3.0, 1.0), galley, Color32::WHITE);
                    }
                }

                // Draw live rubber-band box while dragging a missed car
                if self.drag_active
                    && matches!(self.tool, CanvasTool::Smart | CanvasTool::DrawManual)
                {
                    if let (Some(s0), Some(s1), Some(a), Some(b)) = (
                        self.drag_start_screen,
                        ui.input(|i| i.pointer.interact_pos()),
                        self.drag_start_img,
                        self.drag_current_img,
                    ) {
                        if s0.distance(s1) >= 5.0 {
                            let bb = BbF::from_xyxy(a.x, a.y, b.x, b.y);
                            let r = Rect::from_min_max(
                                img_to_screen(bb.x, bb.y),
                                img_to_screen(bb.x_max(), bb.y_max()),
                            );
                            painter.rect(
                                r,
                                2.0,
                                Color32::from_rgba_unmultiplied(37, 99, 235, 45),
                                Stroke::new(2.0, p.manual_blue),
                                StrokeKind::Outside,
                            );
                        }
                    }
                }

                // Hover tooltip
                if let Some(idx) = hovered_idx {
                    if let Some(b) = self.boxes.get(idx) {
                        response.on_hover_text_at_pointer(format!(
                            "{} | source: {} | conf: {:.1}%\nbox: [{:.0}, {:.0}, {:.0}, {:.0}] ({:.0}×{:.0} px)\n{}",
                            b.class_name,
                            b.source,
                            b.confidence * 100.0,
                            b.bb.x,
                            b.bb.y,
                            b.bb.x_max(),
                            b.bb.y_max(),
                            b.bb.w,
                            b.bb.h,
                            if b.is_manual() {
                                "Click to delete manual box"
                            } else if b.removed {
                                "Click to restore detection"
                            } else {
                                "Click to mark as false positive"
                            }
                        ));
                    }
                }
            });
    }

    fn render_benchmark_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let p = self.palette();
        let mut inspect_scene: Option<String> = None;

        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(p.sidebar_bg)
                    .inner_margin(Margin::same(18)),
            )
            .show(ui, |ui| {
                let Some(report) = self.benchmark.clone() else {
                    ui.heading("Loading 20-scene Sparse vs. Crowded Benchmark...");
                    if ui.button("Fetch Benchmark Report").clicked() {
                        fetch_benchmark(&self.api_base, self.api_tx.clone(), ctx.clone());
                    }
                    return;
                };

                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading(
                        egui::RichText::new("Baseline YOLOv8s vs. SAHI Tiled Inference (VisDrone-DET)")
                            .color(p.text_primary),
                    );
                    ui.label(
                        egui::RichText::new(format!(
                            "Model: {} | Dataset: {} | Target: {} | Conf: {:.2} | Slice: {}px ({:.0}% overlap)",
                            report.config.model,
                            report.config.dataset,
                            report.config.target_class,
                            report.config.confidence_threshold,
                            report.config.slice_size,
                            report.config.overlap_ratio * 100.0
                        ))
                        .size(12.0)
                        .color(p.text_muted),
                    );
                    ui.add_space(12.0);

                    ui.columns(3, |cols| {
                        draw_mae_card(
                            &mut cols[0],
                            p,
                            "OVERALL MAE (20 SCENES)",
                            report.overall.baseline_mae,
                            report.overall.sahi_mae,
                            report.overall.mae_reduction_pct,
                            None,
                        );
                        draw_mae_card(
                            &mut cols[1],
                            p,
                            "SPARSE SCENES (10 SCENES)",
                            report.groups.sparse.baseline_mae,
                            report.groups.sparse.sahi_mae,
                            report.groups.sparse.mae_reduction_pct,
                            Some((
                                report.groups.sparse.baseline_recall_pct,
                                report.groups.sparse.sahi_recall_pct,
                            )),
                        );
                        draw_mae_card(
                            &mut cols[2],
                            p,
                            "CROWDED SCENES (10 SCENES)",
                            report.groups.crowded.baseline_mae,
                            report.groups.crowded.sahi_mae,
                            report.groups.crowded.mae_reduction_pct,
                            Some((
                                report.groups.crowded.baseline_recall_pct,
                                report.groups.crowded.sahi_recall_pct,
                            )),
                        );
                    });

                    ui.add_space(14.0);

                    ui.columns(2, |cols| {
                        Frame::new()
                            .fill(p.card_bg)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(14))
                            .stroke(Stroke::new(1.0, p.border))
                            .show(&mut cols[0], |ui| {
                                ui.label(
                                    egui::RichText::new("Mean Absolute Count Error (Lower is Better)")
                                        .strong()
                                        .color(p.text_primary),
                                );
                                ui.add_space(8.0);
                                let (rect, _) = ui.allocate_exact_size(
                                    Vec2::new(ui.available_width(), 190.0),
                                    Sense::hover(),
                                );
                                paint_mae_bar_chart(ui.painter(), rect, &report, p);
                            });

                        Frame::new()
                            .fill(p.card_bg)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(14))
                            .stroke(Stroke::new(1.2, p.fp_red))
                            .show(&mut cols[1], |ui| {
                                let fc = &report.featured_missed_case;
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Documented Missed-Car Case Study: {}",
                                        fc.stem
                                    ))
                                    .strong()
                                    .color(p.fp_red),
                                );
                                ui.add_space(4.0);
                                ui.label(format!(
                                    "Resolution: {}×{} px | Ground Truth: {} cars",
                                    fc.width, fc.height, fc.gt_cars
                                ));
                                ui.label(format!(
                                    "Baseline matched {}/{} ({} missed) vs. SAHI matched {}/{} ({} still missed).",
                                    fc.baseline_matched,
                                    fc.gt_cars,
                                    fc.baseline_missed_count,
                                    fc.sahi_matched,
                                    fc.gt_cars,
                                    fc.sahi_missed_count
                                ));
                                ui.add_space(4.0);
                                ui.label(
                                    egui::RichText::new(
                                        "Sample GT cars still missed after SAHI tiling (shadow / <15px far-field / bus occlusion):",
                                    )
                                    .size(12.0)
                                    .strong(),
                                );
                                for ex in fc.sahi_missed_examples.iter().take(4) {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "• GT #{}: [{:.0},{:.0},{:.0},{:.0}] ({:.0}×{:.0} px, best IoU={:.2})",
                                            ex.gt_index, ex.x1, ex.y1, ex.x2, ex.y2, ex.w_px, ex.h_px, ex.best_iou
                                        ))
                                        .size(11.5)
                                        .color(p.text_secondary),
                                    );
                                }
                                ui.add_space(8.0);
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(
                                                "Inspect Scene in Road Analyzer (with GT Overlay)",
                                            )
                                            .strong()
                                            .color(p.brand_fg),
                                        )
                                        .fill(p.brand),
                                    )
                                    .clicked()
                                {
                                    inspect_scene = Some(fc.stem.clone());
                                }
                            });
                    });

                    ui.add_space(16.0);
                    ui.label(
                        egui::RichText::new("Per-Scene Evaluation Table (20 VisDrone Scenes)")
                            .strong()
                            .color(p.text_primary),
                    );
                    ui.add_space(6.0);

                    Frame::new()
                        .fill(p.card_bg)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(12))
                        .stroke(Stroke::new(1.0, p.border))
                        .show(ui, |ui| {
                            egui::Grid::new("bench_grid")
                                .striped(true)
                                .spacing([18.0, 7.0])
                                .show(ui, |ui| {
                                    for hdr in [
                                        "Scene",
                                        "Group",
                                        "GT Cars",
                                        "Baseline",
                                        "Base Err",
                                        "SAHI",
                                        "SAHI Err",
                                        "SAHI Missed",
                                        "Action",
                                    ] {
                                        ui.label(egui::RichText::new(hdr).strong().size(12.0));
                                    }
                                    ui.end_row();

                                    for s in &report.scenes {
                                        ui.label(&s.stem);
                                        ui.label(&s.group);
                                        ui.label(format!("{}", s.gt_cars));
                                        ui.label(format!("{}", s.baseline_cars));
                                        ui.label(format!("{}", s.baseline_abs_error));
                                        ui.label(format!("{}", s.sahi_cars));
                                        let err_col = if s.sahi_abs_error <= s.baseline_abs_error {
                                            p.ok_green
                                        } else {
                                            p.warn_amber
                                        };
                                        ui.label(
                                            egui::RichText::new(format!("{}", s.sahi_abs_error))
                                                .strong()
                                                .color(err_col),
                                        );
                                        ui.label(format!("{}", s.sahi_missed_count));
                                        if ui.small_button("Inspect").clicked() {
                                            inspect_scene = Some(s.stem.clone());
                                        }
                                        ui.end_row();
                                    }
                                });
                        });
                });
            });

        if let Some(sid) = inspect_scene {
            self.active_tab = ActiveTab::Analyzer;
            self.auto_detect_next_load = true;
            self.load_preset_by_id(ctx, sid, true);
        }
    }
}

impl eframe::App for AerialCounterApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if !self.startup_triggered {
            self.startup_triggered = true;
            self.refresh_backend_metadata(&ctx);
        }

        self.poll_async_events(&ctx);
        self.render_top_bar(ui, &ctx);

        match self.active_tab {
            ActiveTab::Analyzer => {
                self.render_left_sidebar(ui, &ctx);
                self.render_right_panel(ui, &ctx);
                self.render_canvas_workspace(ui);
            }
            ActiveTab::Benchmark => {
                self.render_benchmark_tab(ui, &ctx);
            }
        }
    }
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_owned();
    }
    let keep = max_chars.saturating_sub(1);
    let prefix: String = s.chars().take(keep).collect();
    format!("{prefix}…")
}

fn apply_egui_theme(ctx: &egui::Context, dark_mode: bool) {
    let mut visuals = if dark_mode {
        let mut v = egui::Visuals::dark();
        v.panel_fill = Color32::from_rgb(11, 17, 32);
        v.window_fill = Color32::from_rgb(15, 23, 42);
        v.widgets.inactive.bg_fill = Color32::from_rgb(30, 41, 59);
        v.widgets.hovered.bg_fill = Color32::from_rgb(51, 65, 85);
        v.selection.bg_fill = Color32::from_rgb(14, 116, 144);
        v
    } else {
        let mut v = egui::Visuals::light();
        v.panel_fill = Color32::from_rgb(248, 250, 252);
        v.window_fill = Color32::from_rgb(255, 255, 255);
        v.faint_bg_color = Color32::from_rgb(241, 245, 249);
        v.extreme_bg_color = Color32::from_rgb(255, 255, 255);
        v.widgets.noninteractive.bg_fill = Color32::from_rgb(248, 250, 252);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, Color32::from_rgb(30, 41, 59));
        v.widgets.inactive.bg_fill = Color32::from_rgb(241, 245, 249);
        v.widgets.inactive.weak_bg_fill = Color32::from_rgb(241, 245, 249);
        v.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(203, 213, 225));
        v.widgets.inactive.fg_stroke = Stroke::new(1.0, Color32::from_rgb(15, 23, 42));
        v.widgets.hovered.bg_fill = Color32::from_rgb(226, 232, 240);
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(2, 132, 199));
        v.widgets.active.bg_fill = Color32::from_rgb(219, 234, 254);
        v.selection.bg_fill = Color32::from_rgb(2, 132, 199);
        v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
        v
    };
    visuals.window_corner_radius = CornerRadius::same(8);
    ctx.set_visuals(visuals);
}

fn draw_mae_card(
    ui: &mut egui::Ui,
    p: ThemePalette,
    title: &str,
    base_mae: f32,
    sahi_mae: f32,
    reduction_pct: f32,
    recall_pair: Option<(f32, f32)>,
) {
    Frame::new()
        .fill(p.card_bg)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(14))
        .stroke(Stroke::new(1.0, p.border))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(title)
                    .size(11.0)
                    .strong()
                    .color(p.text_muted),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("{base_mae:.2}"))
                        .size(22.0)
                        .color(p.fp_red),
                );
                ui.label("→");
                ui.label(
                    egui::RichText::new(format!("{sahi_mae:.2}"))
                        .size(26.0)
                        .strong()
                        .color(p.ok_green),
                );
            });
            ui.label(
                egui::RichText::new(format!("MAE Reduction: -{reduction_pct:.1}%"))
                    .size(12.0)
                    .strong()
                    .color(p.brand),
            );
            if let Some((b_rec, s_rec)) = recall_pair {
                ui.label(
                    egui::RichText::new(format!("Car Recall: {b_rec:.1}% → {s_rec:.1}%"))
                        .size(11.5)
                        .color(p.text_secondary),
                );
            }
        });
}

fn paint_mae_bar_chart(
    painter: &Painter,
    rect: Rect,
    report: &BenchmarkReport,
    p: ThemePalette,
) {
    let base_col = p.fp_red;
    let sahi_col = p.ok_green;
    let categories = [
        ("Sparse", report.groups.sparse.baseline_mae, report.groups.sparse.sahi_mae),
        ("Crowded", report.groups.crowded.baseline_mae, report.groups.crowded.sahi_mae),
        ("Overall", report.overall.baseline_mae, report.overall.sahi_mae),
    ];

    let max_val = categories
        .iter()
        .map(|(_, b, s)| b.max(*s))
        .fold(1.0_f32, f32::max)
        * 1.15;

    let chart_bottom = rect.max.y - 28.0;
    let chart_top = rect.min.y + 20.0;
    let chart_h = (chart_bottom - chart_top).max(40.0);

    painter.line_segment(
        [
            Pos2::new(rect.min.x + 12.0, chart_bottom),
            Pos2::new(rect.max.x - 12.0, chart_bottom),
        ],
        Stroke::new(1.0, p.border),
    );

    painter.rect_filled(
        Rect::from_min_size(Pos2::new(rect.min.x + 14.0, rect.min.y + 4.0), Vec2::splat(10.0)),
        2.0,
        base_col,
    );
    painter.text(
        Pos2::new(rect.min.x + 28.0, rect.min.y + 3.0),
        egui::Align2::LEFT_TOP,
        "Baseline YOLOv8s",
        FontId::proportional(11.0),
        p.text_secondary,
    );
    painter.rect_filled(
        Rect::from_min_size(Pos2::new(rect.min.x + 145.0, rect.min.y + 4.0), Vec2::splat(10.0)),
        2.0,
        sahi_col,
    );
    painter.text(
        Pos2::new(rect.min.x + 159.0, rect.min.y + 3.0),
        egui::Align2::LEFT_TOP,
        "SAHI Tiled",
        FontId::proportional(11.0),
        p.text_secondary,
    );

    let group_w = (rect.width() - 24.0) / categories.len() as f32;
    let bar_w = (group_w * 0.26).clamp(18.0, 44.0);

    for (i, (label, b_val, s_val)) in categories.iter().enumerate() {
        let cx = rect.min.x + 12.0 + group_w * (i as f32 + 0.5);
        let bh = (b_val / max_val) * chart_h;
        let sh = (s_val / max_val) * chart_h;

        let b_rect = Rect::from_min_max(
            Pos2::new(cx - bar_w - 3.0, chart_bottom - bh),
            Pos2::new(cx - 3.0, chart_bottom),
        );
        let s_rect = Rect::from_min_max(
            Pos2::new(cx + 3.0, chart_bottom - sh),
            Pos2::new(cx + bar_w + 3.0, chart_bottom),
        );

        painter.rect_filled(b_rect, 3.0, base_col);
        painter.rect_filled(s_rect, 3.0, sahi_col);

        painter.text(
            Pos2::new(b_rect.center().x, b_rect.min.y - 13.0),
            egui::Align2::CENTER_TOP,
            format!("{b_val:.1}"),
            FontId::proportional(11.0),
            base_col,
        );
        painter.text(
            Pos2::new(s_rect.center().x, s_rect.min.y - 13.0),
            egui::Align2::CENTER_TOP,
            format!("{s_val:.1}"),
            FontId::proportional(11.0),
            sahi_col,
        );
        painter.text(
            Pos2::new(cx, chart_bottom + 6.0),
            egui::Align2::CENTER_TOP,
            *label,
            FontId::proportional(12.0),
            p.text_primary,
        );
    }
}
