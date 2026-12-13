#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 820.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        "Fractal Generator",
        options,
        Box::new(|cc| Ok(Box::new(Fractals::FractalApp::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    Fractals::start_web();
}
