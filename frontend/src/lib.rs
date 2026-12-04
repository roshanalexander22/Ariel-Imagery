//! Aerial Traffic Counter Rust/WASM frontend built on `emilk/eframe_template`
//! and bounding-box geometry patterns from `bertiqwerty/rvimage`.

#![warn(clippy::all, rust_2018_idioms)]

mod api;
mod app;
mod bbox;
mod web_upload;

pub use app::AerialCounterApp;
