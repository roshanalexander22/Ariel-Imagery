//! Browser `<input type="file">` picker for WebAssembly builds.

/// Result of a user picking a local image file.
#[derive(Clone, Debug)]
pub struct UploadedFile {
    pub name: String,
    pub bytes: Vec<u8>,
}

#[cfg(target_arch = "wasm32")]
pub fn trigger_image_upload(
    tx: std::sync::mpsc::Sender<Result<UploadedFile, String>>,
    ctx: egui::Context,
) {
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen::closure::Closure;

    let Some(window) = web_sys::window() else {
        let _ = tx.send(Err("No browser window available".into()));
        return;
    };
    let Some(document) = window.document() else {
        let _ = tx.send(Err("No browser document available".into()));
        return;
    };
    if let Some(prev) = document.get_element_by_id("aerial_hidden_file_input") {
        prev.remove();
    }
    let Ok(el) = document.create_element("input") else {
        let _ = tx.send(Err("Failed to create file input element".into()));
        return;
    };
    let Ok(input) = el.dyn_into::<web_sys::HtmlInputElement>() else {
        let _ = tx.send(Err("Element is not HtmlInputElement".into()));
        return;
    };
    input.set_id("aerial_hidden_file_input");
    input.set_type("file");
    input.set_accept("image/*,.jpg,.jpeg,.png,.webp,.bmp,.tiff");
    input.set_multiple(false);
    let _ = input.set_attribute("style", "display:none");

    if let Some(body) = document.body() {
        let _ = body.append_child(&input);
    }

    let input_for_cb = input.clone();
    let tx_err_outer = tx.clone();
    let ctx_err_outer = ctx.clone();

    let onchange = Closure::<dyn FnMut(web_sys::Event)>::once(move |_ev: web_sys::Event| {
        let files_opt = input_for_cb.files();
        input_for_cb.remove();

        let Some(files) = files_opt else {
            return;
        };
        let Some(file) = files.get(0) else {
            return;
        };
        let file_name = file.name();
        let Ok(reader) = web_sys::FileReader::new() else {
            let _ = tx_err_outer.send(Err("Failed to open FileReader".into()));
            ctx_err_outer.request_repaint();
            return;
        };

        let reader_ok = reader.clone();
        let tx_ok = tx_err_outer.clone();
        let ctx_ok = ctx_err_outer.clone();
        let fname_ok = file_name.clone();
        let onload = Closure::<dyn FnMut(web_sys::ProgressEvent)>::once(move |_ev| {
            let res = reader_ok
                .result()
                .map_err(|_| "FileReader returned no data".to_owned())
                .and_then(|val| {
                    if val.is_null() || val.is_undefined() {
                        return Err("Selected file was empty or unreadable".to_owned());
                    }
                    // `read_as_array_buffer` yields a JS `ArrayBuffer`; wrap it via `Uint8Array::new`.
                    let u8_arr = js_sys::Uint8Array::new(&val);
                    let len = u8_arr.length() as usize;
                    if len == 0 {
                        return Err("Selected image file is empty (0 bytes)".to_owned());
                    }
                    let mut buf = vec![0_u8; len];
                    u8_arr.copy_to(&mut buf);
                    Ok(UploadedFile {
                        name: fname_ok,
                        bytes: buf,
                    })
                });
            let _ = tx_ok.send(res);
            ctx_ok.request_repaint();
        });

        let tx_fail = tx_err_outer.clone();
        let ctx_fail = ctx_err_outer.clone();
        let onerror = Closure::<dyn FnMut(web_sys::ProgressEvent)>::once(move |_ev| {
            let _ = tx_fail.send(Err("Browser failed to read the selected image file.".into()));
            ctx_fail.request_repaint();
        });

        reader.set_onload(Some(onload.as_ref().unchecked_ref()));
        reader.set_onerror(Some(onerror.as_ref().unchecked_ref()));
        onload.forget();
        onerror.forget();

        if let Err(err) = reader.read_as_array_buffer(&file) {
            let _ = tx_err_outer.send(Err(format!("Failed to read file: {err:?}")));
            ctx_err_outer.request_repaint();
        }
    });

    input.set_onchange(Some(onchange.as_ref().unchecked_ref()));
    onchange.forget();
    input.click();
}

#[cfg(not(target_arch = "wasm32"))]
pub fn trigger_image_upload(
    tx: std::sync::mpsc::Sender<Result<UploadedFile, String>>,
    ctx: egui::Context,
) {
    let _ = tx.send(Err(
        "Drag and drop any PNG/JPG image onto the canvas in native mode.".into(),
    ));
    ctx.request_repaint();
}
