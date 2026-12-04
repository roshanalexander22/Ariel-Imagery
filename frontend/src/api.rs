//! Async REST client for communicating with the Python FastAPI detection backend via `ehttp`.

use std::sync::mpsc::Sender;

use crate::bbox::{
    BenchmarkReport, CompareResponse, DetectionResponse, GroundTruthBox, HealthResponse,
    PresetSceneInfo, SyncAnnotationsRequest, SyncAnnotationsResponse,
};

/// Events dispatched from background `ehttp` callbacks back into the egui UI loop.
pub enum ApiEvent {
    Health(Result<HealthResponse, String>),
    Presets(Result<Vec<PresetSceneInfo>, String>),
    Benchmark(Result<BenchmarkReport, String>),
    PresetLoaded {
        scene_id: String,
        bytes: Result<Vec<u8>, String>,
        gt: Option<Vec<GroundTruthBox>>,
    },
    PresetGroundTruth {
        scene_id: String,
        gt: Result<Vec<GroundTruthBox>, String>,
    },
    Detect(Result<DetectionResponse, String>),
    Compare(Result<CompareResponse, String>),
    Sync(Result<SyncAnnotationsResponse, String>),
    NormalizedPreview {
        filename: String,
        original_bytes: Vec<u8>,
        png_bytes: Result<Vec<u8>, String>,
    },
}

/// Determine the initial API base URL.
/// Uses same-origin (`""`) when served from FastAPI, or `http://127.0.0.1:8000` under Trunk dev server.
pub fn default_api_base() -> String {
    #[cfg(target_arch = "wasm32")]
    {
        if let Some(win) = web_sys::window() {
            if let Ok(port) = win.location().port() {
                if port == "8080" {
                    return "http://127.0.0.1:8000".to_owned();
                }
            }
            return String::new();
        }
    }
    "http://127.0.0.1:8000".to_owned()
}

fn join_url(base: &str, path: &str) -> String {
    let trimmed = base.trim_end_matches('/');
    format!("{trimmed}{path}")
}

fn parse_json_response<T: serde::de::DeserializeOwned>(
    result: Result<ehttp::Response, String>,
) -> Result<T, String> {
    let resp = result?;
    if !resp.ok {
        let body_msg = String::from_utf8_lossy(&resp.bytes);
        return Err(format!("HTTP {}: {}", resp.status, body_msg));
    }
    serde_json::from_slice::<T>(&resp.bytes).map_err(|e| format!("JSON parse error: {e}"))
}

pub fn fetch_health(base_url: &str, tx: Sender<ApiEvent>, ctx: egui::Context) {
    let req = ehttp::Request::get(join_url(base_url, "/api/health"));
    ehttp::fetch(req, move |res| {
        let _ = tx.send(ApiEvent::Health(parse_json_response(res)));
        ctx.request_repaint();
    });
}

pub fn fetch_presets(base_url: &str, tx: Sender<ApiEvent>, ctx: egui::Context) {
    let req = ehttp::Request::get(join_url(base_url, "/api/presets"));
    ehttp::fetch(req, move |res| {
        let _ = tx.send(ApiEvent::Presets(parse_json_response(res)));
        ctx.request_repaint();
    });
}

pub fn fetch_benchmark(base_url: &str, tx: Sender<ApiEvent>, ctx: egui::Context) {
    let req = ehttp::Request::get(join_url(base_url, "/api/benchmark"));
    ehttp::fetch(req, move |res| {
        let _ = tx.send(ApiEvent::Benchmark(parse_json_response(res)));
        ctx.request_repaint();
    });
}

pub fn fetch_preset_scene(
    base_url: &str,
    scene_id: String,
    tx: Sender<ApiEvent>,
    ctx: egui::Context,
) {
    let img_url = join_url(base_url, &format!("/api/presets/{scene_id}/image"));
    let gt_url = join_url(base_url, &format!("/api/presets/{scene_id}/ground_truth"));
    let tx_gt = tx.clone();
    let ctx_gt = ctx.clone();
    let sid_gt = scene_id.clone();

    ehttp::fetch(ehttp::Request::get(img_url), move |res| {
        let bytes = res.and_then(|r| {
            if r.ok {
                Ok(r.bytes)
            } else {
                Err(format!("HTTP {} fetching image", r.status))
            }
        });
        let _ = tx.send(ApiEvent::PresetLoaded {
            scene_id,
            bytes,
            gt: None,
        });
        ctx.request_repaint();
    });

    ehttp::fetch(ehttp::Request::get(gt_url), move |res| {
        let _ = tx_gt.send(ApiEvent::PresetGroundTruth {
            scene_id: sid_gt,
            gt: parse_json_response(res),
        });
        ctx_gt.request_repaint();
    });
}

fn build_multipart_image_form(
    filename: &str,
    image_bytes: &[u8],
    fields: &[(&str, String)],
) -> (String, Vec<u8>) {
    let boundary = "----ArielTrafficCounterBoundary7e9a3c";
    let mut body = Vec::with_capacity(image_bytes.len() + 1024);

    for (name, val) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n").as_bytes(),
        );
    }

    let safe_name = filename.replace('"', "_");
    let lower = safe_name.to_lowercase();
    let mime = if lower.ends_with(".png") {
        "image/png"
    } else if lower.ends_with(".webp") {
        "image/webp"
    } else if lower.ends_with(".bmp") {
        "image/bmp"
    } else if lower.ends_with(".gif") {
        "image/gif"
    } else {
        "image/jpeg"
    };
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!(
            "Content-Disposition: form-data; name=\"file\"; filename=\"{safe_name}\"\r\nContent-Type: {mime}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(image_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    (format!("multipart/form-data; boundary={boundary}"), body)
}

#[derive(Clone, Debug)]
pub struct DetectParams {
    pub mode: String,
    pub confidence_threshold: f32,
    pub slice_size: u32,
    pub overlap_ratio: f32,
    pub include_heavy_vehicles: bool,
}

pub fn post_detect(
    base_url: &str,
    filename: &str,
    image_bytes: &[u8],
    params: &DetectParams,
    tx: Sender<ApiEvent>,
    ctx: egui::Context,
) {
    let fields = vec![
        ("mode", params.mode.clone()),
        (
            "confidence_threshold",
            format!("{:.3}", params.confidence_threshold),
        ),
        ("slice_size", params.slice_size.to_string()),
        ("overlap_ratio", format!("{:.3}", params.overlap_ratio)),
        (
            "include_heavy_vehicles",
            params.include_heavy_vehicles.to_string(),
        ),
    ];
    let (content_type, body) = build_multipart_image_form(filename, image_bytes, &fields);
    let mut req = ehttp::Request::post(join_url(base_url, "/api/detect"), body);
    req.headers.insert("Content-Type", content_type);

    ehttp::fetch(req, move |res| {
        let _ = tx.send(ApiEvent::Detect(parse_json_response(res)));
        ctx.request_repaint();
    });
}

pub fn post_compare(
    base_url: &str,
    filename: &str,
    image_bytes: &[u8],
    params: &DetectParams,
    tx: Sender<ApiEvent>,
    ctx: egui::Context,
) {
    let fields = vec![
        (
            "confidence_threshold",
            format!("{:.3}", params.confidence_threshold),
        ),
        ("slice_size", params.slice_size.to_string()),
        ("overlap_ratio", format!("{:.3}", params.overlap_ratio)),
        (
            "include_heavy_vehicles",
            params.include_heavy_vehicles.to_string(),
        ),
    ];
    let (content_type, body) = build_multipart_image_form(filename, image_bytes, &fields);
    let mut req = ehttp::Request::post(join_url(base_url, "/api/compare"), body);
    req.headers.insert("Content-Type", content_type);

    ehttp::fetch(req, move |res| {
        let _ = tx.send(ApiEvent::Compare(parse_json_response(res)));
        ctx.request_repaint();
    });
}

pub fn post_normalize_image(
    base_url: &str,
    filename: String,
    original_bytes: Vec<u8>,
    tx: Sender<ApiEvent>,
    ctx: egui::Context,
) {
    let (content_type, body) = build_multipart_image_form(&filename, &original_bytes, &[]);
    let mut req = ehttp::Request::post(join_url(base_url, "/api/normalize_image"), body);
    req.headers.insert("Content-Type", content_type);

    ehttp::fetch(req, move |res| {
        let png_bytes = res.and_then(|r| {
            if r.ok {
                Ok(r.bytes)
            } else {
                Err(format!(
                    "HTTP {}: {}",
                    r.status,
                    String::from_utf8_lossy(&r.bytes)
                ))
            }
        });
        let _ = tx.send(ApiEvent::NormalizedPreview {
            filename,
            original_bytes,
            png_bytes,
        });
        ctx.request_repaint();
    });
}

pub fn post_sync_annotations(
    base_url: &str,
    payload: &SyncAnnotationsRequest,
    tx: Sender<ApiEvent>,
    ctx: egui::Context,
) {
    let body = match serde_json::to_vec(payload) {
        Ok(b) => b,
        Err(e) => {
            let _ = tx.send(ApiEvent::Sync(Err(format!("Serialize error: {e}"))));
            ctx.request_repaint();
            return;
        }
    };
    let mut req = ehttp::Request::post(join_url(base_url, "/api/annotations/sync"), body);
    req.headers.insert("Content-Type", "application/json");
    ehttp::fetch(req, move |res| {
        let _ = tx.send(ApiEvent::Sync(parse_json_response(res)));
        ctx.request_repaint();
    });
}
