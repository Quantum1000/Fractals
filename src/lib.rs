pub mod app;
pub mod platform;
pub mod renderer;
pub mod studio;

pub use app::FractalApp;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsCast;

#[cfg(target_arch = "wasm32")]
pub fn start_web() {
    let web_options = eframe::WebOptions::default();
    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window()
            .expect("no window")
            .document()
            .expect("no document");
        let canvas = document
            .get_element_by_id("frac_canvas")
            .expect("missing #frac_canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#frac_canvas is not a canvas");

        let res = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(|cc| Ok(Box::new(FractalApp::new(cc)))),
            )
            .await;

        if let Some(el) = document.get_element_by_id("loading") {
            match res {
                Ok(()) => el.remove(),
                Err(e) => {
                    el.set_inner_html(&format!(
                        "<div style='color:#ff8a80;font-family:monospace;padding:24px'>Failed to start WebGL2/WebGPU renderer:<br>{e:?}</div>"
                    ));
                }
            }
        }
    });
}
