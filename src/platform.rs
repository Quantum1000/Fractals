//! Cross-platform (native + WASM) async file I/O, timing, and bundled patterns.

use std::sync::{Arc, Mutex};

/// Bundled `.frac` patterns embedded in the binary so both desktop and WASM
/// work immediately with zero filesystem setup.
pub const BUNDLED_PATTERNS: &[(&str, &str)] = &[
    ("gold_spiral2.frac", include_str!("../patterns/gold_spiral2.frac")),
    ("ominous_penrose.frac", include_str!("../patterns/ominous_penrose.frac")),
    ("wa.frac", include_str!("../patterns/wa.frac")),
    ("bricks2.frac", include_str!("../patterns/bricks2.frac")),
    ("branching_spiral.frac", include_str!("../patterns/branching_spiral.frac")),
    ("circle_square_warp.frac", include_str!("../patterns/circle_square_warp.frac")),
    ("bipolar_petals.frac", include_str!("../patterns/bipolar_petals.frac")),
];

/// Completed async I/O actions delivered back to `FractalApp::update`.
pub enum IoEvent {
    LoadedFrac {
        name: String,
        #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
        path: Option<std::path::PathBuf>,
        source: String,
    },
    SavedFrac {
        name: String,
        #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
        path: Option<std::path::PathBuf>,
    },
    ExportFinished {
        message: String,
        is_error: bool,
    },
    Status {
        message: String,
        is_error: bool,
    },
}

#[derive(Clone, Default)]
pub struct IoInbox {
    events: Arc<Mutex<Vec<IoEvent>>>,
}

impl IoInbox {
    pub fn push(&self, ev: IoEvent) {
        if let Ok(mut guard) = self.events.lock() {
            guard.push(ev);
        }
    }

    pub fn drain(&self) -> Vec<IoEvent> {
        if let Ok(mut guard) = self.events.lock() {
            std::mem::take(&mut *guard)
        } else {
            Vec::new()
        }
    }
}

/// Monotonic wall-clock timestamp in milliseconds (native & WASM).
pub fn now_ms() -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
    }
    #[cfg(target_arch = "wasm32")]
    {
        web_sys::window()
            .and_then(|w| w.performance())
            .map(|p| p.now())
            .unwrap_or(0.0)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_task(fut: impl std::future::Future<Output = ()> + Send + 'static) {
    std::thread::spawn(move || {
        pollster::block_on(fut);
    });
}

#[cfg(target_arch = "wasm32")]
fn spawn_task(fut: impl std::future::Future<Output = ()> + 'static) {
    wasm_bindgen_futures::spawn_local(fut);
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_project_dir(subdir: &str, create_if_missing: bool) -> Option<std::path::PathBuf> {
    // 1. Relative to current working directory
    if let Ok(cwd) = std::env::current_dir() {
        let p = cwd.join(subdir);
        if p.is_dir() {
            return std::fs::canonicalize(&p).ok().or(Some(p));
        }
    }
    // 2. Walk up from the executable (e.g. `target/release/Fractals` -> project root)
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(5) {
            let p = anc.join(subdir);
            if p.is_dir() {
                return std::fs::canonicalize(&p).ok().or(Some(p));
            }
        }
    }
    // 3. Compile-time manifest dir fallback
    let manifest_p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(subdir);
    if manifest_p.is_dir() {
        return std::fs::canonicalize(&manifest_p).ok().or(Some(manifest_p));
    }
    if create_if_missing {
        let target = std::env::current_dir()
            .map(|d| d.join(subdir))
            .unwrap_or(manifest_p);
        if std::fs::create_dir_all(&target).is_ok() {
            return std::fs::canonicalize(&target).ok().or(Some(target));
        }
    }
    None
}

/// Async pick & read a `.frac` file (native dialog or browser file input).
pub fn pick_frac_file(inbox: IoInbox, ctx: eframe::egui::Context) {
    spawn_task(async move {
        #[allow(unused_mut)]
        let mut dialog = rfd::AsyncFileDialog::new()
            .add_filter("Frac", &["frac"])
            .set_title("Load .frac File");
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dir) = resolve_project_dir("patterns", false) {
            dialog = dialog.set_directory(dir);
        }
        if let Some(handle) = dialog.pick_file().await {
            let name = handle.file_name();
            #[cfg(not(target_arch = "wasm32"))]
            let path = Some(handle.path().to_path_buf());
            #[cfg(target_arch = "wasm32")]
            let path = None;
            let bytes = handle.read().await;
            match String::from_utf8(bytes) {
                Ok(source) => inbox.push(IoEvent::LoadedFrac { name, path, source }),
                Err(e) => inbox.push(IoEvent::Status {
                    message: format!("Invalid UTF-8 in {name}: {e}"),
                    is_error: true,
                }),
            }
            ctx.request_repaint();
        }
    });
}

/// Async save arbitrary bytes (PNG or `.frac`) via native save dialog or browser download.
pub fn save_bytes(
    title: &'static str,
    filter_name: &'static str,
    ext: &'static str,
    default_name: String,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] default_dir: &'static str,
    bytes: Vec<u8>,
    inbox: IoInbox,
    ctx: eframe::egui::Context,
) {
    spawn_task(async move {
        #[allow(unused_mut)]
        let mut dialog = rfd::AsyncFileDialog::new()
            .add_filter(filter_name, &[ext])
            .set_title(title)
            .set_file_name(&default_name);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dir) = resolve_project_dir(default_dir, true) {
            dialog = dialog.set_directory(dir);
        }
        if let Some(handle) = dialog.save_file().await {
            match handle.write(&bytes).await {
                Ok(()) => inbox.push(IoEvent::Status {
                    message: format!("Saved {}", handle.file_name()),
                    is_error: false,
                }),
                Err(e) => inbox.push(IoEvent::Status {
                    message: format!("Failed to save: {e}"),
                    is_error: true,
                }),
            }
            ctx.request_repaint();
        }
    });
}

/// Async "Save As..." for `.frac` files: opens a save dialog, writes bytes, and reports the
/// chosen filename & path back via `IoEvent::SavedFrac` so subsequent `Save` (`Ctrl+S`) writes directly.
pub fn save_frac_as(
    default_name: String,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] initial_dir: Option<std::path::PathBuf>,
    bytes: Vec<u8>,
    inbox: IoInbox,
    ctx: eframe::egui::Context,
) {
    spawn_task(async move {
        #[allow(unused_mut)]
        let mut dialog = rfd::AsyncFileDialog::new()
            .add_filter("Frac", &["frac"])
            .set_title("Save .frac Pattern As")
            .set_file_name(&default_name);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dir) = initial_dir.or_else(|| resolve_project_dir("patterns", true)) {
            dialog = dialog.set_directory(dir);
        }
        if let Some(handle) = dialog.save_file().await {
            let name = handle.file_name();
            #[cfg(not(target_arch = "wasm32"))]
            let path = Some(handle.path().to_path_buf());
            #[cfg(target_arch = "wasm32")]
            let path = None;
            match handle.write(&bytes).await {
                Ok(()) => inbox.push(IoEvent::SavedFrac { name, path }),
                Err(e) => inbox.push(IoEvent::Status {
                    message: format!("Failed to save {name}: {e}"),
                    is_error: true,
                }),
            }
            ctx.request_repaint();
        }
    });
}

/// Resolve the default directory for PNG exports (`generations/`), creating it if needed.
#[cfg(not(target_arch = "wasm32"))]
pub fn resolve_generations_dir() -> Option<std::path::PathBuf> {
    resolve_project_dir("generations", true)
}

/// Encode raw RGBA8 pixels into PNG bytes in memory.
pub fn encode_png_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Result<Vec<u8>, String> {
    let img = image::RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| "RGBA buffer size mismatch".to_string())?;
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png)
        .map_err(|e| format!("PNG encode failed: {e}"))?;
    Ok(out.into_inner())
}

// ── Shareable URL Encoding (deflate + URL-safe base64, no padding) ───────────

const B64_URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn base64url_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(B64_URL[((n >> 18) & 63) as usize] as char);
        out.push(B64_URL[((n >> 12) & 63) as usize] as char);
        out.push(B64_URL[((n >> 6) & 63) as usize] as char);
        out.push(B64_URL[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(B64_URL[((n >> 18) & 63) as usize] as char);
        out.push(B64_URL[((n >> 12) & 63) as usize] as char);
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(B64_URL[((n >> 18) & 63) as usize] as char);
        out.push(B64_URL[((n >> 12) & 63) as usize] as char);
        out.push(B64_URL[((n >> 6) & 63) as usize] as char);
    }
    out
}

fn base64url_decode(input: &str) -> Option<Vec<u8>> {
    let mut vals = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b == b'=' {
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' | b'+' => 62,
            b'_' | b'/' => 63,
            _ => return None,
        };
        vals.push(v);
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= vals.len() {
        let n = ((vals[i] as u32) << 18)
            | ((vals[i + 1] as u32) << 12)
            | ((vals[i + 2] as u32) << 6)
            | (vals[i + 3] as u32);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
        out.push((n & 0xff) as u8);
        i += 4;
    }
    let rem = vals.len() - i;
    if rem == 2 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12);
        out.push(((n >> 16) & 0xff) as u8);
    } else if rem == 3 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12) | ((vals[i + 2] as u32) << 6);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
    } else if rem == 1 {
        return None;
    }
    Some(out)
}

/// Compress and encode a `.frac` pattern source into a compact URL-safe `#code=...` payload.
pub fn encode_share_code(source: &str) -> String {
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(source.as_bytes(), 7);
    base64url_encode(&compressed)
}

/// Decode a `#code=...` payload back into `.frac` source text.
pub fn decode_share_code(code: &str) -> Option<String> {
    let raw = base64url_decode(code.trim())?;
    // Cap decompressed size to 2 MiB to prevent zip-bomb URLs.
    let decompressed = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&raw, 2 * 1024 * 1024).ok()?;
    String::from_utf8(decompressed).ok()
}

/// Read an initial pattern from `window.location.hash` on WASM (`#code=...` or `#p=<name>`).
#[cfg(target_arch = "wasm32")]
pub fn load_initial_url_pattern() -> Option<(String, String)> {
    let win = web_sys::window()?;
    let hash = win.location().hash().ok()?;
    let trimmed = hash.strip_prefix('#').unwrap_or(&hash);
    if let Some(code) = trimmed.strip_prefix("code=") {
        let src = decode_share_code(code)?;
        return Some(("shared.frac".to_string(), src));
    }
    if let Some(name) = trimmed.strip_prefix("p=") {
        if let Some(&(bn, bsrc)) = BUNDLED_PATTERNS.iter().find(|&&(n, _)| n == name || n.trim_end_matches(".frac") == name) {
            return Some((bn.to_string(), bsrc.to_string()));
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
pub fn load_initial_url_pattern() -> Option<(String, String)> {
    None
}

/// Build a shareable URL containing the current `.frac` source and (on WASM) update the browser URL hash.
pub fn build_and_apply_share_url(source: &str) -> String {
    let code = encode_share_code(source);
    let hash = format!("#code={code}");
    #[cfg(target_arch = "wasm32")]
    if let Some(win) = web_sys::window() {
        if let Ok(href) = win.location().href() {
            let base = href.split('#').next().unwrap_or(&href);
            let full = format!("{base}{hash}");
            if let Ok(hist) = win.history() {
                let _ = hist.replace_state_with_url(&wasm_bindgen::JsValue::NULL, "", Some(&full));
            }
            return full;
        }
    }
    hash
}

/// Trigger an instant browser file download (PNG or `.frac`) on WASM.
#[cfg(target_arch = "wasm32")]
pub fn download_bytes_web(filename: &str, mime: &str, bytes: &[u8]) -> Result<(), String> {
    use wasm_bindgen::JsCast;
    let win = web_sys::window().ok_or("no window")?;
    let doc = win.document().ok_or("no document")?;
    let arr = js_sys::Uint8Array::from(bytes);
    let parts = js_sys::Array::of1(&arr.buffer());
    let bag = web_sys::BlobPropertyBag::new();
    bag.set_type(mime);
    let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &bag)
        .map_err(|e| format!("Blob failed: {e:?}"))?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)
        .map_err(|e| format!("ObjectURL failed: {e:?}"))?;
    let a: web_sys::HtmlAnchorElement = doc
        .create_element("a")
        .map_err(|e| format!("create <a> failed: {e:?}"))?
        .dyn_into()
        .map_err(|_| "cast <a> failed")?;
    a.set_href(&url);
    a.set_download(filename);
    let html_el: &web_sys::HtmlElement = a.unchecked_ref();
    html_el.click();
    let _ = web_sys::Url::revoke_object_url(&url);
    Ok(())
}
