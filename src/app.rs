//! Main `FractalApp` GUI (eframe + egui + wgpu), shared across native and WASM.

use std::sync::Arc;
use eframe::egui;
use eframe::egui_wgpu;

use frac_lang::api::{
    pick_tile_at, CompiledProgram, EvalViewport, FastEvalConfig, NormalizeError, ParamStage,
    ParseError, RenderBatches, SizeMetric, SlotVal, Type,
};
#[cfg(target_arch = "wasm32")]
use frac_lang::api::IncrementalEvaluator;

use crate::platform::{self, IoEvent, IoInbox, BUNDLED_PATTERNS};
use crate::renderer::{
    compute_view_xform, FracGpuResources, FracPaintCallback, PullbackSpec, DEFAULT_DILATE_PX,
};
use crate::studio::{
    preserve_uniform_values, DocSyncOutcome, StudioMainView, StudioState, StudioTab,
    EMPTY_PATTERN_SOURCE, STARTER_TEMPLATES,
};

#[derive(PartialEq, Clone, Copy)]
enum FracStopMode {
    MaxDepth,
    SizeCutoff,
}

#[derive(Clone, Copy, PartialEq)]
enum SectionDragMode {
    /// Dragging a brand-new export rectangle from world anchor `[ax, ay]`.
    New([f64; 2]),
    /// Resizing an existing rectangle with the diagonally opposite corner pinned at `[ox, oy]`.
    ResizeCorner([f64; 2]),
    /// Translating an existing rectangle `(orig_bounds, drag_start_world)`.
    Move([f64; 4], [f64; 2]),
}

struct ActiveExportJob {
    label: String,
    progress: Arc<std::sync::Mutex<crate::renderer::ExportProgress>>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(not(target_arch = "wasm32"))]
struct BgEvalResult {
    job_id: u64,
    program: Arc<CompiledProgram>,
    program_id: u64,
    uniforms: Vec<SlotVal>,
    batches: Arc<RenderBatches>,
    pullback: Option<PullbackSpec>,
    eval_ms: f64,
    viewport: Option<EvalViewport>,
    zoom: f64,
    ppw: f64,
    is_coarse: bool,
}

#[cfg(target_arch = "wasm32")]
struct PendingWasmEval {
    program: Arc<CompiledProgram>,
    program_id: u64,
    uniforms: Vec<SlotVal>,
    inc: IncrementalEvaluator,
    cfg: FastEvalConfig,
    world_viewport: Option<EvalViewport>,
    pullback: Option<PullbackSpec>,
    zoom: f64,
    ppw: f64,
    start_ms: f64,
}

pub struct FractalApp {
    inbox: IoInbox,

    // Status banner
    status_message: Option<(String, bool)>,
    status_timer: Option<f32>,

    // Active .frac state
    frac_name: String,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    frac_path: Option<std::path::PathBuf>,
    frac_parse_errors: Vec<ParseError>,
    frac_norm_errors: Vec<NormalizeError>,
    program: Option<Arc<CompiledProgram>>,
    program_id: u64,
    uniform_values: Vec<SlotVal>,

    // Evaluation & GPU batches
    batches: Option<Arc<RenderBatches>>,
    batches_program: Option<Arc<CompiledProgram>>,
    batches_program_id: u64,
    batches_uniforms: Vec<SlotVal>,
    batches_pullback: Option<PullbackSpec>,
    batches_id: u64,
    needs_eval: bool,
    last_eval_ms: f64,
    last_eval_viewport: Option<EvalViewport>,
    last_eval_zoom: f64,
    last_eval_ppw: f64,
    last_camera_motion_ms: f64,
    #[cfg(not(target_arch = "wasm32"))]
    eval_tx: std::sync::mpsc::Sender<BgEvalResult>,
    #[cfg(not(target_arch = "wasm32"))]
    eval_rx: std::sync::mpsc::Receiver<BgEvalResult>,
    #[cfg(not(target_arch = "wasm32"))]
    eval_job_id: u64,
    #[cfg(not(target_arch = "wasm32"))]
    eval_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    #[cfg(not(target_arch = "wasm32"))]
    eval_running: bool,
    #[cfg(not(target_arch = "wasm32"))]
    eval_is_coarse: bool,
    #[cfg(not(target_arch = "wasm32"))]
    last_coarse_viewport: Option<EvalViewport>,
    #[cfg(target_arch = "wasm32")]
    pending_eval: Option<PendingWasmEval>,

    // Frac controls
    stop_mode: FracStopMode,
    max_depth: u32,
    min_size_px: f64,
    size_metric: SizeMetric,
    viewport_culling: bool,
    max_instances_cap: usize,
    export_size: u32,
    export_ssaa: bool,
    export_job: Option<ActiveExportJob>,

    // Export Section (crop rectangle) tool
    export_section_mode: bool,
    export_section_bounds: Option<[f64; 4]>,
    export_section_drag: Option<SectionDragMode>,

    // Camera (world space)
    world_center: [f64; 2],
    zoom: f64,
    last_viewport_px: [f32; 2],
    viewport_context_world: Option<[f64; 2]>,

    // Phase 2: Visual Fractal Studio
    studio: StudioState,
}

impl FractalApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        if let Some(wgpu_state) = cc.wgpu_render_state.as_ref() {
            let target_format = wgpu_state.target_format;
            wgpu_state
                .renderer
                .write()
                .callback_resources
                .insert(FracGpuResources::new(target_format));
        }

        #[cfg(not(target_arch = "wasm32"))]
        let (eval_tx, eval_rx) = std::sync::mpsc::channel();

        let mut app = Self {
            inbox: IoInbox::default(),
            status_message: None,
            status_timer: None,
            frac_name: String::new(),
            frac_path: None,
            frac_parse_errors: Vec::new(),
            frac_norm_errors: Vec::new(),
            program: None,
            program_id: 0,
            uniform_values: Vec::new(),
            batches: None,
            batches_program: None,
            batches_program_id: 0,
            batches_uniforms: Vec::new(),
            batches_pullback: None,
            batches_id: 0,
            needs_eval: false,
            last_eval_ms: 0.0,
            last_eval_viewport: None,
            last_eval_zoom: 1.0,
            last_eval_ppw: 0.0,
            last_camera_motion_ms: -1000.0,
            #[cfg(not(target_arch = "wasm32"))]
            eval_tx,
            #[cfg(not(target_arch = "wasm32"))]
            eval_rx,
            #[cfg(not(target_arch = "wasm32"))]
            eval_job_id: 0,
            #[cfg(not(target_arch = "wasm32"))]
            eval_cancel: None,
            #[cfg(not(target_arch = "wasm32"))]
            eval_running: false,
            #[cfg(not(target_arch = "wasm32"))]
            eval_is_coarse: false,
            #[cfg(not(target_arch = "wasm32"))]
            last_coarse_viewport: None,
            #[cfg(target_arch = "wasm32")]
            pending_eval: None,
            stop_mode: FracStopMode::SizeCutoff,
            max_depth: 7,
            min_size_px: 6.0,
            size_metric: SizeMetric::MinThickness,
            viewport_culling: true,
            #[cfg(not(target_arch = "wasm32"))]
            max_instances_cap: 5_000_000,
            #[cfg(target_arch = "wasm32")]
            max_instances_cap: 1_500_000,
            export_size: 2048,
            export_ssaa: true,
            export_job: None,
            export_section_mode: false,
            export_section_bounds: None,
            export_section_drag: None,
            world_center: [0.5, 0.5],
            zoom: 1.0,
            last_viewport_px: [800.0, 600.0],
            viewport_context_world: None,
            studio: StudioState::default(),
        };

        // Load shared URL pattern (`#code=...` or `#p=...`) on web, else default bundled pattern.
        if let Some((name, src)) = platform::load_initial_url_pattern() {
            app.load_frac_source(name, None, &src);
        } else if let Some(&(name, src)) = BUNDLED_PATTERNS.first() {
            app.load_frac_source(name.to_string(), None, src);
        }

        app
    }

    fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.status_message = Some((msg.into(), is_error));
        self.status_timer = Some(4.0);
    }

    fn apply_studio_outcome(&mut self, outcome: DocSyncOutcome, reset_camera: bool) {
        self.frac_parse_errors = outcome.parse_errors;
        self.frac_norm_errors = outcome.norm_errors;

        if let Some(prog) = outcome.new_program {
            if reset_camera {
                self.uniform_values = prog.default_uniforms();
                let [min_x, min_y, max_x, max_y] = prog.root_bounds;
                self.world_center = [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5];
                self.zoom = 1.0;
                // Switching to a different pattern: drop stale batches immediately so the old
                // pattern is never displayed (or mismatched against the new pattern's meshes).
                self.batches = None;
                self.batches_program = None;
                self.batches_program_id = 0;
                self.batches_uniforms.clear();
                self.batches_pullback = None;
            } else {
                self.uniform_values =
                    preserve_uniform_values(self.program.as_deref(), &self.uniform_values, &prog);
            }
            self.program = Some(prog);
            self.program_id = self.program_id.wrapping_add(1).max(1);
            self.needs_eval = true;
            self.last_eval_viewport = None;
            self.last_eval_ppw = 0.0;
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.cancel_bg_eval();
                self.last_coarse_viewport = None;
            }
            #[cfg(target_arch = "wasm32")]
            {
                self.pending_eval = None;
            }
            // Refresh picked inspection if active so ancestry stays in sync with live edits.
            if let Some(prev_pick) = self.studio.inspector.picked.as_ref().map(|p| p.world_pt) {
                if let Some(p) = self.program.clone() {
                    let mut cfg = self.build_eval_config(&p, self.last_viewport_px, false);
                    cfg.viewport = None;
                    let refreshed = pick_tile_at(&p, &self.uniform_values, &cfg, prev_pick);
                    self.studio.set_picked(refreshed);
                }
            }
        }
    }

    fn load_frac_source(
        &mut self,
        name: String,
        path: Option<std::path::PathBuf>,
        source: &str,
    ) {
        self.frac_name = name.clone();
        self.frac_path = path;
        self.export_section_bounds = None;
        self.export_section_drag = None;

        let outcome = self.studio.load_fresh(source.to_string());
        let has_parse = !outcome.parse_errors.is_empty();
        let has_norm = !outcome.norm_errors.is_empty();
        let compiled = outcome.new_program.is_some();

        if has_parse || has_norm || !compiled {
            self.program = None;
            self.batches = None;
            self.batches_program = None;
            self.batches_program_id = 0;
            self.batches_uniforms.clear();
            self.batches_pullback = None;
        }
        self.apply_studio_outcome(outcome, true);

        if has_parse {
            self.set_status(format!("{name}: parse errors"), true);
        } else if has_norm {
            self.set_status(format!("{name}: normalization errors"), true);
        } else if compiled {
            self.set_status(format!("Loaded {name}"), false);
        } else if source.trim().is_empty() {
            self.set_status(format!("Empty pattern `{name}` — add a tile or write .frac code"), false);
        } else {
            self.set_status(format!("{name}: no pattern block"), true);
        }
    }

    fn save_frac(&mut self, ctx: &egui::Context) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(path) = self.frac_path.clone() {
            match std::fs::write(&path, self.studio.source.as_bytes()) {
                Ok(()) => {
                    self.studio.dirty = false;
                    let disp = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&self.frac_name)
                        .to_string();
                    self.set_status(format!("Saved {disp}"), false);
                }
                Err(e) => {
                    self.set_status(format!("Failed to save {}: {e}", path.display()), true);
                }
            }
            return;
        }
        self.save_frac_as(ctx);
    }

    fn save_frac_as(&mut self, ctx: &egui::Context) {
        let default_name = if self.frac_name.ends_with(".frac") {
            self.frac_name.clone()
        } else if self.frac_name.is_empty() {
            "pattern.frac".to_string()
        } else {
            format!("{}.frac", self.frac_name)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let initial_dir = self
            .frac_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(|p| p.to_path_buf());
        #[cfg(target_arch = "wasm32")]
        let initial_dir = None;
        platform::save_frac_as(
            default_name,
            initial_dir,
            self.studio.source.as_bytes().to_vec(),
            self.inbox.clone(),
            ctx.clone(),
        );
    }

    fn reset_view(&mut self) {
        if let Some(prog) = &self.program {
            let [min_x, min_y, max_x, max_y] = prog.effective_root_bounds(&self.uniform_values);
            self.world_center = [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5];
        } else {
            self.world_center = [0.5, 0.5];
        }
        self.zoom = 1.0;
        self.needs_eval = true;
    }

    fn pixels_per_world(&self, prog: &CompiledProgram, viewport_px: [f32; 2]) -> f64 {
        let [min_x, min_y, max_x, max_y] = prog.effective_root_bounds(&self.uniform_values);
        let world_w = (max_x - min_x).max(1e-6);
        let world_h = (max_y - min_y).max(1e-6);
        let fit = ((viewport_px[0] as f64 * 0.96) / world_w)
            .min((viewport_px[1] as f64 * 0.96) / world_h)
            .max(1.0);
        fit * self.zoom
    }

    fn visible_world_rect(&self, prog: &CompiledProgram, viewport_px: [f32; 2], margin: f64) -> EvalViewport {
        let ppw = self.pixels_per_world(prog, viewport_px);
        let half_w = (viewport_px[0] as f64 * 0.5 / ppw) * margin;
        let half_h = (viewport_px[1] as f64 * 0.5 / ppw) * margin;
        EvalViewport {
            min_x: self.world_center[0] - half_w,
            min_y: self.world_center[1] - half_h,
            max_x: self.world_center[0] + half_w,
            max_y: self.world_center[1] + half_h,
        }
    }

    fn build_eval_config(&self, prog: &CompiledProgram, viewport_px: [f32; 2], for_export: bool) -> FastEvalConfig {
        let bounds = for_export.then(|| prog.effective_root_bounds(&self.uniform_values));
        self.build_eval_config_for_bounds(prog, viewport_px, bounds, false)
    }

    fn build_eval_config_for_bounds(
        &self,
        prog: &CompiledProgram,
        viewport_px: [f32; 2],
        export_bounds: Option<[f64; 4]>,
        cull_to_export_bounds: bool,
    ) -> FastEvalConfig {
        let ppw = if let Some(bounds) = export_bounds {
            let (ew, eh) = crate::renderer::export_dimensions_for_bounds(bounds, self.export_size);
            let bw = (bounds[2] - bounds[0]).max(1e-6);
            let bh = (bounds[3] - bounds[1]).max(1e-6);
            (ew as f64 / bw).min(eh as f64 / bh)
        } else {
            self.pixels_per_world(prog, viewport_px)
        };

        let (max_depth, min_size) = match self.stop_mode {
            FracStopMode::MaxDepth => (self.max_depth, None),
            FracStopMode::SizeCutoff => (48, Some(self.min_size_px / ppw)),
        };

        let viewport = if let Some(bounds) = export_bounds {
            if cull_to_export_bounds {
                let pad_x = (bounds[2] - bounds[0]).abs() * 0.02 + 1e-6;
                let pad_y = (bounds[3] - bounds[1]).abs() * 0.02 + 1e-6;
                Some(EvalViewport {
                    min_x: bounds[0] - pad_x,
                    min_y: bounds[1] - pad_y,
                    max_x: bounds[2] + pad_x,
                    max_y: bounds[3] + pad_y,
                })
            } else {
                None
            }
        } else if self.viewport_culling {
            // 1.6× margin lets generous panning stay at 120 fps without re-evaluating.
            Some(self.visible_world_rect(prog, viewport_px, 1.6))
        } else {
            None
        };

        FastEvalConfig {
            max_depth,
            min_size,
            size_metric: self.size_metric,
            viewport,
            max_instances: if export_bounds.is_some() {
                None
            } else {
                Some(self.max_instances_cap)
            },
            px_per_world: ppw,
            skip_root_warp: false,
        }
    }

    /// Build an interactive `FastEvalConfig` paired with an optional GPU Inverse-Pullback spec.
    /// When `PullbackSpec` is active, tiles are evaluated in flat rectilinear `(u, v)` coordinates
    /// covering the visible pullback bounds (zero outer-warp gaps!) while returning the world-space
    /// viewport for camera cache invalidation.
    fn build_eval_config_with_pullback(
        &self,
        prog: &CompiledProgram,
        viewport_px: [f32; 2],
    ) -> (FastEvalConfig, Option<PullbackSpec>, Option<EvalViewport>) {
        let mut cfg = self.build_eval_config(prog, viewport_px, false);
        let world_vp = self.visible_world_rect(prog, viewport_px, 1.6);
        let ppw = self.pixels_per_world(prog, viewport_px);
        let pullback = PullbackSpec::from_program(
            prog,
            &self.uniform_values,
            [world_vp.min_x, world_vp.min_y, world_vp.max_x, world_vp.max_y],
            ppw,
        );
        if let Some(ref spec) = pullback {
            let u_span = ((spec.uv_bounds[2] - spec.uv_bounds[0]) as f64).max(0.1);
            let v_span = ((spec.uv_bounds[3] - spec.uv_bounds[1]) as f64).max(0.1);
            let b0_u_span = spec
                .band_split_u
                .map(|us| ((us - spec.uv_bounds[0]) as f64).max(0.1))
                .unwrap_or(u_span);
            let tex_ppw_u = if spec.band_split_u.is_some() { 2048.0 / b0_u_span } else { 4096.0 / u_span };
            let tex_ppw_v = 4096.0 / v_span;
            // Use max anisotropic texel density so curved edges tessellate to < 0.15 px along BOTH U and V!
            let tex_ppw = tex_ppw_u.max(tex_ppw_v).clamp(512.0, 4096.0);
            cfg.skip_root_warp = true;
            cfg.viewport = Some(spec.eval_viewport());
            cfg.px_per_world = tex_ppw;
            // Real world-space screen cutoff: `vm.rs` multiplies flat-UV tile size by the exact
            // `root_warp` Jacobian at each tile's `(u, v)` centroid so outer rings render at native
            // screen detail and inner exponential rings stop identically to Option A!
            if self.stop_mode == FracStopMode::SizeCutoff {
                cfg.min_size = Some((self.min_size_px / ppw.max(1.0)).clamp(1e-5, 0.25));
            }
            // Curved Coons/warped tiles emit ~16–64 vertices each; cap interactively so opening
            // deep curved patterns (like bipolar_petals) stays fast and never OOMs.
            let has_inner_curves = prog.partitions.iter().any(|p| {
                p.children.iter().any(|c| c.curve_warp.is_some())
            });
            if has_inner_curves {
                let interactive_cap = cfg.max_instances.unwrap_or(self.max_instances_cap).min(120_000);
                cfg.max_instances = Some(interactive_cap);
            }
        }
        (cfg, pullback, Some(world_vp))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn cancel_bg_eval(&mut self) {
        if let Some(flag) = self.eval_cancel.take() {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.eval_running = false;
        self.eval_is_coarse = false;
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn make_coarse_config(&self, sharp_cfg: &FastEvalConfig) -> FastEvalConfig {
        let mut c = sharp_cfg.clone();
        match self.stop_mode {
            FracStopMode::MaxDepth => {
                c.max_depth = c.max_depth.saturating_sub(2).max(1);
            }
            FracStopMode::SizeCutoff => {
                if let Some(ms) = c.min_size {
                    c.min_size = Some(ms * 3.5);
                }
            }
        }
        c.max_instances = Some(c.max_instances.unwrap_or(200_000).min(200_000));
        c.px_per_world = (c.px_per_world * 0.45).max(120.0);
        c
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn spawn_bg_eval(
        &mut self,
        prog: Arc<CompiledProgram>,
        ctx: &egui::Context,
        include_coarse: bool,
        include_sharp: bool,
    ) {
        self.cancel_bg_eval();
        self.eval_job_id = self.eval_job_id.wrapping_add(1).max(1);
        let job_id = self.eval_job_id;
        let program_id = self.program_id;
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.eval_cancel = Some(cancel.clone());
        self.eval_running = true;
        self.eval_is_coarse = !include_sharp;

        let (sharp_cfg, pullback, world_vp) = self.build_eval_config_with_pullback(&prog, self.last_viewport_px);
        let coarse_cfg = if include_coarse || !include_sharp {
            Some(self.make_coarse_config(&sharp_cfg))
        } else {
            None
        };
        let uniforms = self.uniform_values.clone();
        let zoom = self.zoom;
        let ppw = self.pixels_per_world(&prog, self.last_viewport_px);
        let tx = self.eval_tx.clone();
        let ctx_clone = ctx.clone();

        std::thread::spawn(move || {
            use std::sync::atomic::Ordering;

            if let Some(c_cfg) = coarse_cfg {
                let t0 = platform::now_ms();
                let batches = eval_parallel_cancelable(&prog, &uniforms, &c_cfg, &cancel);
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let eval_ms = platform::now_ms() - t0;
                let _ = tx.send(BgEvalResult {
                    job_id,
                    program: prog.clone(),
                    program_id,
                    uniforms: uniforms.clone(),
                    batches: Arc::new(batches),
                    pullback: pullback.clone(),
                    eval_ms,
                    viewport: world_vp,
                    zoom,
                    ppw,
                    is_coarse: true,
                });
                ctx_clone.request_repaint();
            }

            if include_sharp && !cancel.load(Ordering::Relaxed) {
                let t0 = platform::now_ms();
                let batches = eval_parallel_cancelable(&prog, &uniforms, &sharp_cfg, &cancel);
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let eval_ms = platform::now_ms() - t0;
                let _ = tx.send(BgEvalResult {
                    job_id,
                    program: prog,
                    program_id,
                    uniforms,
                    batches: Arc::new(batches),
                    pullback,
                    eval_ms,
                    viewport: world_vp,
                    zoom,
                    ppw,
                    is_coarse: false,
                });
                ctx_clone.request_repaint();
            }
        });
    }

    fn run_eval_if_needed(&mut self, ctx: &egui::Context) {
        let Some(prog) = self.program.clone() else { return };
        let cur_ppw = self.pixels_per_world(&prog, self.last_viewport_px);

        #[cfg(not(target_arch = "wasm32"))]
        {
            // 1. Drain completed background evaluation results (coarse and/or sharp).
            while let Ok(res) = self.eval_rx.try_recv() {
                if res.job_id != self.eval_job_id || res.program_id != self.program_id {
                    continue;
                }
                self.batches = Some(res.batches);
                self.batches_program = Some(res.program);
                self.batches_program_id = res.program_id;
                self.batches_uniforms = res.uniforms;
                self.batches_pullback = res.pullback;
                self.batches_id = self.batches_id.wrapping_add(1).max(1);
                self.last_eval_ms = res.eval_ms;
                if res.is_coarse {
                    self.last_coarse_viewport = res.viewport;
                    if self.eval_is_coarse {
                        // Coarse-only pass finished; allow next pass when camera settles.
                        self.eval_running = false;
                    }
                } else {
                    self.last_eval_viewport = res.viewport;
                    self.last_coarse_viewport = res.viewport;
                    self.last_eval_zoom = res.zoom;
                    self.last_eval_ppw = res.ppw;
                    self.eval_running = false;
                    self.eval_is_coarse = false;
                }
            }

            let heavy_mode = match self.stop_mode {
                FracStopMode::SizeCutoff => self.min_size_px < 4.0,
                FracStopMode::MaxDepth => self.max_depth >= 7,
            };

            // 2. Explicit re-eval request (program/param/slider/reset changed): launch immediately on bg thread.
            if self.needs_eval {
                self.needs_eval = false;
                let want_coarse = heavy_mode && (self.batches.is_none() || self.last_eval_ms > 25.0);
                self.spawn_bg_eval(prog, ctx, want_coarse, true);
                return;
            }

            // 3. Camera-driven re-eval with smooth debounce + coarse edge fill while moving.
            let vp_contains = |outer: EvalViewport, inner: EvalViewport| {
                inner.min_x >= outer.min_x
                    && inner.max_x <= outer.max_x
                    && inner.min_y >= outer.min_y
                    && inner.max_y <= outer.max_y
            };
            let cur_vp = self.visible_world_rect(&prog, self.last_viewport_px, 1.0);
            let out_of_bounds = self.viewport_culling
                && self
                    .last_eval_viewport
                    .map_or(false, |cached| !vp_contains(cached, cur_vp));
            let coarse_out_of_bounds = self.viewport_culling
                && self
                    .last_coarse_viewport
                    .or(self.last_eval_viewport)
                    .map_or(false, |cached| !vp_contains(cached, cur_vp));
            let scale_changed = self.stop_mode == FracStopMode::SizeCutoff
                && self.last_eval_ppw > 0.0
                && (cur_ppw / self.last_eval_ppw - 1.0).abs() > 0.14;
            let big_zoom_in = self.stop_mode == FracStopMode::SizeCutoff
                && self.last_eval_ppw > 0.0
                && (cur_ppw / self.last_eval_ppw) > 2.2;

            if out_of_bounds || scale_changed {
                const DEBOUNCE_MS: f64 = 110.0;
                let idle_ms = platform::now_ms() - self.last_camera_motion_ms;
                if idle_ms >= DEBOUNCE_MS {
                    // Camera settled: launch full-detail refinement if not already running a sharp pass.
                    if !self.eval_running || self.eval_is_coarse {
                        let want_coarse = heavy_mode && (coarse_out_of_bounds || big_zoom_in);
                        self.spawn_bg_eval(prog, ctx, want_coarse, true);
                    }
                } else {
                    // Actively panning/zooming: cancel any heavy sharp job so GPU glides at 120 fps.
                    if self.eval_running && !self.eval_is_coarse {
                        self.cancel_bg_eval();
                    }
                    // If user panned past the cached viewport, fire a tiny fast coarse pass (~5ms) to fill edges.
                    if coarse_out_of_bounds && !self.eval_running {
                        self.spawn_bg_eval(prog, ctx, true, false);
                    }
                    ctx.request_repaint_after(std::time::Duration::from_millis(35));
                }
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            // Compare current camera against the in-flight incremental eval (if one is already running
            // for this program) so multi-frame WASM evals never restart themselves on frame 2.
            let (eff_vp, eff_ppw) = if let Some(ref pe) = self.pending_eval {
                if pe.program_id == self.program_id {
                    (pe.world_viewport, pe.ppw)
                } else {
                    (None, 0.0)
                }
            } else {
                (self.last_eval_viewport, self.last_eval_ppw)
            };

            if !self.needs_eval {
                let cur_vp = self.visible_world_rect(&prog, self.last_viewport_px, 1.0);
                let out_of_bounds = self.viewport_culling
                    && eff_vp.map_or(false, |cached| {
                        cur_vp.min_x < cached.min_x
                            || cur_vp.max_x > cached.max_x
                            || cur_vp.min_y < cached.min_y
                            || cur_vp.max_y > cached.max_y
                    });
                let scale_changed = self.stop_mode == FracStopMode::SizeCutoff
                    && eff_ppw > 0.0
                    && (cur_ppw / eff_ppw - 1.0).abs() > 0.14;

                if out_of_bounds || scale_changed {
                    const WASM_DEBOUNCE_MS: f64 = 80.0;
                    let idle_ms = platform::now_ms() - self.last_camera_motion_ms;
                    if idle_ms >= WASM_DEBOUNCE_MS {
                        self.needs_eval = true;
                    } else {
                        ctx.request_repaint_after(std::time::Duration::from_millis(35));
                    }
                }
            }

            if self.needs_eval {
                self.needs_eval = false;
                let (cfg, pullback, world_viewport) =
                    self.build_eval_config_with_pullback(&prog, self.last_viewport_px);
                let inc = IncrementalEvaluator::new(&prog);
                self.pending_eval = Some(PendingWasmEval {
                    program: prog,
                    program_id: self.program_id,
                    uniforms: self.uniform_values.clone(),
                    inc,
                    cfg,
                    world_viewport,
                    pullback,
                    zoom: self.zoom,
                    ppw: cur_ppw,
                    start_ms: platform::now_ms(),
                });
            }

            if let Some(mut pe) = self.pending_eval.take() {
                if pe.program_id == self.program_id {
                    // Wall-clock budgeted stepping (~12 ms/frame) keeps the browser responsive at
                    // ~60 fps while finishing larger fractals in just a few frames.
                    let frame_t0 = platform::now_ms();
                    let mut done;
                    loop {
                        done = pe.inc.step(&pe.program, &pe.uniforms, &pe.cfg, 4_000);
                        if done || (platform::now_ms() - frame_t0) >= 12.0 {
                            break;
                        }
                    }
                    if done {
                        self.last_eval_ms = platform::now_ms() - pe.start_ms;
                        self.last_eval_viewport = pe.world_viewport;
                        self.last_eval_zoom = pe.zoom;
                        self.last_eval_ppw = pe.ppw;
                        self.batches = Some(Arc::new(pe.inc.batches));
                        self.batches_program = Some(pe.program);
                        self.batches_program_id = pe.program_id;
                        self.batches_uniforms = pe.uniforms;
                        self.batches_pullback = pe.pullback;
                        self.batches_id = self.batches_id.wrapping_add(1).max(1);
                    } else {
                        self.pending_eval = Some(pe);
                        ctx.request_repaint();
                    }
                }
            }
        }
    }

    fn export_frac_png(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let Some(prog) = self.program.clone() else {
            self.set_status("No .frac file loaded", true);
            return;
        };
        self.export_frac_png_for_bounds(ctx, frame, prog.root_bounds, false);
    }

    fn export_frac_png_for_bounds(
        &mut self,
        ctx: &egui::Context,
        frame: &eframe::Frame,
        bounds: [f64; 4],
        is_section: bool,
    ) {
        let Some(prog) = self.program.clone() else {
            self.set_status("No .frac file loaded", true);
            return;
        };

        if self.export_job.is_some() {
            self.set_status("An export is already running — wait or cancel it first", true);
            return;
        }
        let Some(wgpu_state) = frame.wgpu_render_state() else {
            self.set_status("WGPU render state unavailable", true);
            return;
        };
        let device = wgpu_state.device.clone();
        let queue = wgpu_state.queue.clone();
        let uniforms = self.uniform_values.clone();
        let ss = if self.export_ssaa { 2 } else { 1 };
        let (ew, eh) = crate::renderer::export_dimensions_for_bounds(bounds, self.export_size);
        let export_cfg = crate::renderer::StreamedExportConfig {
            bounds,
            max_edge: self.export_size,
            supersample: ss,
            max_depth: match self.stop_mode {
                FracStopMode::MaxDepth => self.max_depth,
                FracStopMode::SizeCutoff => 48,
            },
            min_size_px: match self.stop_mode {
                FracStopMode::MaxDepth => None,
                FracStopMode::SizeCutoff => Some(self.min_size_px),
            },
            size_metric: self.size_metric,
            dilate_px: DEFAULT_DILATE_PX,
            max_gpu_tile_dim: None,
        };

        let base = self.frac_name.trim_end_matches(".frac");
        let default_name = if is_section {
            format!("{base}_section.png")
        } else {
            format!("{base}.png")
        };
        let ss_tag = if ss == 2 { " · 2× SSAA" } else { "" };
        let job_label = format!("{ew}×{eh}{ss_tag}");

        let progress = Arc::new(std::sync::Mutex::new(crate::renderer::ExportProgress {
            output_width: ew,
            output_height: eh,
            ..Default::default()
        }));
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.export_job = Some(ActiveExportJob {
            label: job_label,
            progress: progress.clone(),
            cancel: cancel.clone(),
        });

        let inbox = self.inbox.clone();
        let ctx_clone = ctx.clone();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let title = if is_section { "Export Section PNG" } else { "Export Frac PNG" };
            std::thread::spawn(move || {
                // 1. Ask user for destination path first so giant 8K/16K renders never block the UI.
                let mut dialog = rfd::AsyncFileDialog::new()
                    .add_filter("PNG", &["png"])
                    .set_title(title)
                    .set_file_name(&default_name);
                if let Some(dir) = platform::resolve_generations_dir() {
                    dialog = dialog.set_directory(dir);
                }
                let Some(handle) = pollster::block_on(dialog.save_file()) else {
                    inbox.push(IoEvent::ExportFinished {
                        message: "Export cancelled".to_string(),
                        is_error: false,
                    });
                    ctx_clone.request_repaint();
                    return;
                };
                let file_name = handle.file_name();
                let t0 = platform::now_ms();

                // 2. Stream-render with unlimited tiles, optional 2× SSAA, and automatic GPU tiling.
                let render_res = crate::renderer::render_streamed_export_rgba(
                    &device,
                    &queue,
                    &prog,
                    &uniforms,
                    &export_cfg,
                    &cancel,
                    |p| {
                        if let Ok(mut guard) = progress.lock() {
                            *guard = p;
                        }
                        ctx_clone.request_repaint();
                    },
                );

                let ev = match render_res {
                    Ok((w, h, rgba, total_tiles)) => match platform::encode_png_rgba(w, h, rgba) {
                        Ok(png) => match pollster::block_on(handle.write(&png)) {
                            Ok(()) => {
                                let secs = (platform::now_ms() - t0) / 1000.0;
                                IoEvent::ExportFinished {
                                    message: format!(
                                        "Exported {file_name} ({w}×{h}, {} tiles in {secs:.1}s)",
                                        fmt_tile_count(total_tiles),
                                    ),
                                    is_error: false,
                                }
                            }
                            Err(e) => IoEvent::ExportFinished {
                                message: format!("Failed to write {file_name}: {e}"),
                                is_error: true,
                            },
                        },
                        Err(e) => IoEvent::ExportFinished {
                            message: e,
                            is_error: true,
                        },
                    },
                    Err(e) => IoEvent::ExportFinished {
                        message: e,
                        is_error: !cancel.load(std::sync::atomic::Ordering::Relaxed),
                    },
                };
                inbox.push(ev);
                ctx_clone.request_repaint();
            });
        }

        #[cfg(target_arch = "wasm32")]
        {
            let filename = default_name;
            let t0 = platform::now_ms();
            wasm_bindgen_futures::spawn_local(async move {
                let progress_cb = progress.clone();
                let ctx_cb = ctx_clone.clone();
                let render_res = crate::renderer::render_streamed_export_rgba_async(
                    device,
                    queue,
                    prog,
                    uniforms,
                    export_cfg,
                    cancel.clone(),
                    move |p| {
                        if let Ok(mut guard) = progress_cb.lock() {
                            *guard = p;
                        }
                        ctx_cb.request_repaint();
                    },
                )
                .await;

                let ev = match render_res {
                    Ok((w, h, rgba, total_tiles)) => {
                        // Let the final tile progress render before synchronous PNG encoding.
                        crate::renderer::yield_to_browser().await;
                        match platform::encode_png_rgba(w, h, rgba) {
                            Ok(png) => match platform::download_bytes_web(&filename, "image/png", &png) {
                                Ok(()) => {
                                    let secs = (platform::now_ms() - t0) / 1000.0;
                                    IoEvent::ExportFinished {
                                        message: format!(
                                            "Downloaded {filename} ({w}×{h}, {} tiles in {secs:.1}s)",
                                            fmt_tile_count(total_tiles),
                                        ),
                                        is_error: false,
                                    }
                                }
                                Err(e) => IoEvent::ExportFinished {
                                    message: format!("Download failed: {e}"),
                                    is_error: true,
                                },
                            },
                            Err(e) => IoEvent::ExportFinished {
                                message: e,
                                is_error: true,
                            },
                        }
                    }
                    Err(e) => IoEvent::ExportFinished {
                        message: e,
                        is_error: !cancel.load(std::sync::atomic::Ordering::Relaxed),
                    },
                };
                inbox.push(ev);
                ctx_clone.request_repaint();
            });
        }
    }

    fn poll_io_and_drops(&mut self, ctx: &egui::Context) {
        for ev in self.inbox.drain() {
            match ev {
                IoEvent::LoadedFrac { name, path, source } => {
                    self.load_frac_source(name, path, &source);
                }
                IoEvent::SavedFrac { name, path } => {
                    self.frac_name = name.clone();
                    self.frac_path = path;
                    self.studio.dirty = false;
                    self.set_status(format!("Saved {name}"), false);
                }
                IoEvent::ExportFinished { message, is_error } => {
                    self.export_job = None;
                    self.set_status(message, is_error);
                }
                IoEvent::Status { message, is_error } => {
                    self.set_status(message, is_error);
                }
            }
        }

        // Drag-and-drop `.frac` files (works on both desktop and web!)
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped {
            if let Some(bytes) = f.bytes {
                if let Ok(src) = String::from_utf8(bytes.to_vec()) {
                    let name = if f.name.is_empty() { "dropped.frac".into() } else { f.name };
                    self.load_frac_source(name, None, &src);
                }
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(path) = f.path {
                    if let Ok(src) = std::fs::read_to_string(&path) {
                        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("dropped.frac").to_string();
                        self.load_frac_source(name, Some(path), &src);
                    }
                }
            }
        }
    }

    fn ui_frac_controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, frame: &eframe::Frame) {
        // Built-in bundled examples selector
        ui.horizontal(|ui| {
            ui.label("Pattern:");
            let pat_combo = egui::ComboBox::from_id_salt("bundled_patterns")
                .selected_text(&self.frac_name)
                .show_ui(ui, |ui| {
                    for &(name, src) in BUNDLED_PATTERNS {
                        if ui.selectable_label(self.frac_name == name, name).clicked() {
                            self.load_frac_source(name.to_string(), None, src);
                        }
                    }
                });
            pat_combo.response.on_hover_text("Right-click for file actions").context_menu(|ui| {
                if ui.button("Load .frac...").clicked() {
                    platform::pick_frac_file(self.inbox.clone(), ctx.clone());
                    ui.close_menu();
                }
                if ui.button("Save (Ctrl+S)").clicked() {
                    self.save_frac(ctx);
                    ui.close_menu();
                }
                if ui.button("Save As...").clicked() {
                    self.save_frac_as(ctx);
                    ui.close_menu();
                }
                if ui.button("Format Source").clicked() {
                    if let Some(o) = self.studio.format_source() {
                        self.apply_studio_outcome(o, false);
                    }
                    ui.close_menu();
                }
                ui.separator();
                ui.menu_button("+ New from Template", |ui| {
                    if ui.button("Empty Pattern").clicked() {
                        self.load_frac_source("untitled.frac".into(), None, EMPTY_PATTERN_SOURCE);
                        self.studio.open = true;
                        self.studio.main_view = StudioMainView::Blueprint;
                        ui.close_menu();
                    }
                    ui.separator();
                    for &(tname, tsrc) in STARTER_TEMPLATES {
                        if ui.button(tname).clicked() {
                            let fname = format!("{}.frac", tname.to_lowercase().replace(' ', "_"));
                            self.load_frac_source(fname, None, tsrc);
                            self.studio.open = true;
                            ui.close_menu();
                        }
                    }
                });
            });
        });

        ui.horizontal_wrapped(|ui| {
            if ui.button("Load .frac...").clicked() {
                platform::pick_frac_file(self.inbox.clone(), ctx.clone());
            }
            ui.menu_button("+ New", |ui| {
                if ui.button("Empty Pattern").clicked() {
                    self.load_frac_source("untitled.frac".into(), None, EMPTY_PATTERN_SOURCE);
                    self.studio.open = true;
                    self.studio.main_view = StudioMainView::Blueprint;
                    ui.close_menu();
                }
                ui.separator();
                for &(tname, tsrc) in STARTER_TEMPLATES {
                    if ui.button(tname).clicked() {
                        let fname = format!("{}.frac", tname.to_lowercase().replace(' ', "_"));
                        self.load_frac_source(fname, None, tsrc);
                        self.studio.open = true;
                        ui.close_menu();
                    }
                }
            });
            let save_lbl = if self.studio.dirty { "Save*" } else { "Save" };
            let save_hint = match &self.frac_path {
                Some(p) => format!("Save to {} (Ctrl+S)", p.display()),
                None => "Save .frac pattern (Ctrl+S)".to_string(),
            };
            if ui.button(save_lbl).on_hover_text(save_hint).clicked() {
                self.save_frac(ctx);
            }
            if ui
                .button("Save As...")
                .on_hover_text("Save to a new .frac file (Ctrl+Shift+S)")
                .clicked()
            {
                self.save_frac_as(ctx);
            }
            if ui
                .button("Share Link")
                .on_hover_text("Copy a shareable URL containing this pattern's .frac source")
                .clicked()
            {
                let url = platform::build_and_apply_share_url(&self.studio.source);
                ctx.copy_text(url);
                #[cfg(target_arch = "wasm32")]
                self.set_status("Copied shareable URL to clipboard (address bar updated)", false);
                #[cfg(not(target_arch = "wasm32"))]
                self.set_status("Copied #code=... share link fragment to clipboard", false);
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(path) = self.frac_path.clone() {
                if ui.button("Reload").clicked() {
                    match std::fs::read_to_string(&path) {
                        Ok(src) => self.load_frac_source(self.frac_name.clone(), Some(path), &src),
                        Err(e) => self.set_status(format!("Reload failed: {e}"), true),
                    }
                }
            }
        });

        ui.horizontal(|ui| {
            ui.toggle_value(&mut self.studio.open, "Studio");
            if self.studio.open {
                ui.selectable_value(&mut self.studio.main_view, StudioMainView::Blueprint, "Blueprint");
                ui.selectable_value(&mut self.studio.main_view, StudioMainView::Fractal, "Fractal");
            }
            if ui
                .toggle_value(&mut self.studio.inspector.inspect_mode, "Inspect")
                .on_hover_text("Click any tile in the fractal viewport to inspect its ancestry & state (or Shift+Click anytime)")
                .changed()
                && self.studio.inspector.inspect_mode
            {
                self.studio.main_view = StudioMainView::Fractal;
            }
        });

        ui.separator();

        // Subdivision controls
        let prev_mode = self.stop_mode;
        ui.horizontal(|ui| {
            ui.label("Stop by:");
            ui.selectable_value(&mut self.stop_mode, FracStopMode::MaxDepth, "Max Depth");
            ui.selectable_value(&mut self.stop_mode, FracStopMode::SizeCutoff, "Size Cutoff");
        });
        if self.stop_mode != prev_mode {
            self.needs_eval = true;
        }

        match self.stop_mode {
            FracStopMode::MaxDepth => {
                if ui.add(egui::Slider::new(&mut self.max_depth, 1..=18).text("Max Depth")).changed() {
                    self.needs_eval = true;
                }
            }
            FracStopMode::SizeCutoff => {
                if ui.add(egui::Slider::new(&mut self.min_size_px, 0.25..=64.0).text("Min Size (px)").logarithmic(true)).changed() {
                    self.needs_eval = true;
                }
                let prev_metric = self.size_metric;
                ui.horizontal(|ui| {
                    ui.label("Metric:");
                    ui.selectable_value(&mut self.size_metric, SizeMetric::MinThickness, "Thickness");
                    ui.selectable_value(&mut self.size_metric, SizeMetric::AreaScale, "Area");
                });
                if self.size_metric != prev_metric {
                    self.needs_eval = true;
                }
            }
        }

        ui.horizontal_wrapped(|ui| {
            ui.label("Viewport Cap:");
            let prev_cap = self.max_instances_cap;
            for &(cap, lbl) in &[
                (1_000_000usize, "1M"),
                (5_000_000, "5M"),
                (15_000_000, "15M"),
                (30_000_000, "30M"),
            ] {
                ui.selectable_value(&mut self.max_instances_cap, cap, lbl)
                    .on_hover_text("Interactive viewport tile limit (exports stream with no tile cap!)");
            }
            if self.max_instances_cap != prev_cap {
                self.needs_eval = true;
            }
        });

        if ui.checkbox(&mut self.viewport_culling, "Viewport Culling").changed() {
            self.needs_eval = true;
        }

        ui.horizontal(|ui| {
            if ui.button("Reset View").clicked() {
                self.reset_view();
            }
            if ui.button("Re-evaluate").clicked() {
                self.needs_eval = true;
            }
        });

        // Schema-driven Params panel (auto-generated from `CompiledProgram::uniforms`)
        if let Some(prog) = self.program.clone() {
            if !prog.uniforms.is_empty() {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.heading("Params");
                    if ui.small_button("Reset").clicked() {
                        self.uniform_values = prog.default_uniforms();
                        if prog.uniforms.iter().any(|u| u.stage != ParamStage::GpuOnly || !prog.gpu_shade.is_gpu_shaded) {
                            self.needs_eval = true;
                        }
                    }
                });

                let defaults = prog.default_uniforms();
                let mut reset_one: Option<usize> = None;
                let mut reset_all = false;
                egui::ScrollArea::vertical().id_salt("params_scroll").max_height(260.0).show(ui, |ui| {
                    for u in &prog.uniforms {
                        let is_gpu_instant = u.stage == ParamStage::GpuOnly && prog.gpu_shade.is_gpu_shaded;
                        let Some(val) = self.uniform_values.get_mut(u.id) else { continue };
                        let mut changed = false;

                        ui.horizontal(|ui| {
                            let mut lbl_resp: Option<egui::Response> = None;
                            match (&u.ty, val) {
                                (Type::Color | Type::Vec4, SlotVal::Color(c) | SlotVal::Vec4(c)) => {
                                    let mut rgba = [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32];
                                    if ui.color_edit_button_rgba_unmultiplied(&mut rgba).changed() {
                                        *c = [rgba[0] as f64, rgba[1] as f64, rgba[2] as f64, rgba[3] as f64];
                                        changed = true;
                                    }
                                    lbl_resp = Some(ui.add(egui::Label::new(&u.name).sense(egui::Sense::click())));
                                }
                                (Type::Float, SlotVal::Float(f)) => {
                                    let mut v = *f;
                                    let resp = if let Some((lo, hi)) = u.range {
                                        ui.add(egui::Slider::new(&mut v, lo..=hi).text(&u.name))
                                    } else {
                                        ui.horizontal(|ui| {
                                            let r = ui.add(egui::DragValue::new(&mut v).speed(0.01));
                                            lbl_resp = Some(ui.add(egui::Label::new(&u.name).sense(egui::Sense::click())));
                                            r
                                        }).inner
                                    };
                                    if resp.changed() {
                                        *f = v;
                                        changed = true;
                                    }
                                    if lbl_resp.is_none() {
                                        lbl_resp = Some(resp);
                                    }
                                }
                                (Type::Bool, SlotVal::Bool(b)) => {
                                    let r = ui.checkbox(b, &u.name);
                                    if r.changed() {
                                        changed = true;
                                    }
                                    lbl_resp = Some(r);
                                }
                                (Type::Vec2, SlotVal::Vec2(v)) => {
                                    changed |= ui.add(egui::DragValue::new(&mut v[0]).speed(0.01)).changed();
                                    changed |= ui.add(egui::DragValue::new(&mut v[1]).speed(0.01)).changed();
                                    lbl_resp = Some(ui.add(egui::Label::new(&u.name).sense(egui::Sense::click())));
                                }
                                (Type::Vec3, SlotVal::Vec3(v)) => {
                                    let mut rgb = [v[0] as f32, v[1] as f32, v[2] as f32];
                                    if ui.color_edit_button_rgb(&mut rgb).changed() {
                                        *v = [rgb[0] as f64, rgb[1] as f64, rgb[2] as f64];
                                        changed = true;
                                    }
                                    lbl_resp = Some(ui.add(egui::Label::new(&u.name).sense(egui::Sense::click())));
                                }
                                _ => {
                                    lbl_resp = Some(ui.add(egui::Label::new(format!("{}: {}", u.name, u.ty)).sense(egui::Sense::click())));
                                }
                            }

                            if let Some(r) = lbl_resp {
                                r.context_menu(|ui| {
                                    if ui.button(format!("Reset `{}` to Default", u.name)).clicked() {
                                        reset_one = Some(u.id);
                                        ui.close_menu();
                                    }
                                    if ui.button("Reset All Params").clicked() {
                                        reset_all = true;
                                        ui.close_menu();
                                    }
                                });
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let (badge, color) = if is_gpu_instant {
                                    ("GPU", egui::Color32::from_rgb(90, 200, 120))
                                } else {
                                    ("CPU", egui::Color32::from_rgb(220, 170, 70))
                                };
                                ui.colored_label(color, egui::RichText::new(badge).small().monospace());
                            });
                        });

                        if changed && !is_gpu_instant {
                            self.needs_eval = true;
                        }
                    }
                });
                if reset_all {
                    self.uniform_values = defaults;
                    if prog.uniforms.iter().any(|u| u.stage != ParamStage::GpuOnly || !prog.gpu_shade.is_gpu_shaded) {
                        self.needs_eval = true;
                    }
                } else if let Some(uid) = reset_one {
                    if let (Some(dst), Some(def)) = (self.uniform_values.get_mut(uid), defaults.get(uid)) {
                        *dst = def.clone();
                        if let Some(u) = prog.uniforms.iter().find(|u| u.id == uid) {
                            if u.stage != ParamStage::GpuOnly || !prog.gpu_shade.is_gpu_shaded {
                                self.needs_eval = true;
                            }
                        }
                    }
                }
            }
        }

        // Export PNG (streamed, tiled, unlimited tiles + optional 2× SSAA on native & WASM)
        ui.separator();
        let sizes: &[u32] = &[1024, 2048, 4096, 8192, 16384];
        ui.horizontal_wrapped(|ui| {
            ui.label("Export:");
            for &s in sizes {
                let lbl = if s >= 8192 { format!("{}K", s / 1024) } else { s.to_string() };
                ui.selectable_value(&mut self.export_size, s, lbl);
            }
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.export_ssaa, "2× SSAA")
                .on_hover_text("Supersample at 2× resolution and downsample for ultra-crisp antialiased edges (exports stream with no tile limit)");
        });
        if let Some(job) = &self.export_job {
            let snap = job.progress.lock().map(|g| g.clone()).unwrap_or_default();
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        egui::RichText::new(format!("Exporting {}...", job.label))
                            .small()
                            .strong()
                            .color(egui::Color32::from_rgb(120, 235, 255)),
                    );
                    if ui.small_button("Cancel").clicked() {
                        job.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                });
                if snap.tile_total > 0 {
                    ui.monospace(
                        egui::RichText::new(format!(
                            "Tile {}/{} · {} tiles rendered",
                            snap.tile_index.min(snap.tile_total),
                            snap.tile_total,
                            fmt_tile_count(snap.rendered_instances),
                        ))
                        .small(),
                    );
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            let export_lbl = if let Some(ref prog) = self.program {
                let (ew, eh) = crate::renderer::export_dimensions_for_bounds(prog.root_bounds, self.export_size);
                format!("Export PNG ({ew}×{eh})")
            } else {
                "Export PNG".to_string()
            };
            if ui.button(export_lbl).clicked() {
                self.export_frac_png(ctx, frame);
            }
            if ui
                .toggle_value(&mut self.export_section_mode, "Export Section")
                .on_hover_text("Drag a rectangle on the fractal viewport to crop & export a high-res section PNG")
                .changed()
            {
                if self.export_section_mode {
                    self.studio.inspector.inspect_mode = false;
                    self.studio.main_view = StudioMainView::Fractal;
                } else {
                    self.export_section_drag = None;
                }
            }
        });
        if self.export_section_mode {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                if let Some(bounds) = self.export_section_bounds {
                    let (sw, sh) = crate::renderer::export_dimensions_for_bounds(bounds, self.export_size);
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .button(format!("Export Section ({sw}×{sh})"))
                            .on_hover_text("Render and save the selected rectangle as PNG (Enter)")
                            .clicked()
                        {
                            self.export_frac_png_for_bounds(ctx, frame, bounds, true);
                        }
                        if ui.small_button("Clear").clicked() {
                            self.export_section_bounds = None;
                            self.export_section_drag = None;
                        }
                        if ui.small_button("Done").clicked() {
                            self.export_section_mode = false;
                            self.export_section_drag = None;
                        }
                    });
                    ui.label(
                        egui::RichText::new("Drag corners to resize, inside to move, Shift for 1:1, middle-drag to pan.")
                            .small()
                            .weak(),
                    );
                } else {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Drag on fractal to select crop rect")
                                .small()
                                .color(egui::Color32::from_rgb(120, 235, 255)),
                        );
                        if ui.small_button("Cancel").clicked() {
                            self.export_section_mode = false;
                            self.export_section_drag = None;
                        }
                    });
                    ui.label(
                        egui::RichText::new("Hold Shift for 1:1 square · middle-drag pans · scroll zooms.")
                            .small()
                            .weak(),
                    );
                }
            });
        }

        // Performance HUD
        if let Some(prog) = &self.program {
            ui.separator();
            let count = self.batches.as_ref().map(|b| b.total_instances()).unwrap_or(0);
            let truncated = self.batches.as_ref().map(|b| b.truncated).unwrap_or(false);
            let shade_mode = if prog.gpu_shade.is_gpu_shaded {
                if prog.gpu_shade.uses_local { "WGSL (per-pixel local)" } else { "WGSL (GPU instanced)" }
            } else {
                "CPU shade -> GPU instanced"
            };
            ui.horizontal(|ui| {
                if truncated {
                    ui.colored_label(
                        egui::Color32::from_rgb(240, 180, 60),
                        egui::RichText::new(format!("Tiles: {count} (capped)")).monospace().small(),
                    );
                } else {
                    ui.label(egui::RichText::new(format!("Tiles: {count}")).monospace().small());
                }
                let is_evaluating = {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        self.eval_running
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        self.pending_eval.is_some()
                    }
                };
                if is_evaluating {
                    ui.spinner();
                    ui.label(
                        egui::RichText::new("Refining...")
                            .small()
                            .color(egui::Color32::from_rgb(120, 225, 255)),
                    );
                }
            });
            let inst_bytes = crate::renderer::instance_stride_bytes(prog.gpu_shade.used_channel_vec4s);
            ui.label(egui::RichText::new(format!("Eval:  {:.2} ms  ({inst_bytes} B/tile)", self.last_eval_ms)).monospace().small());
            ui.label(egui::RichText::new(format!("Zoom:  {:.2}×", self.zoom)).monospace().small());
            ui.label(egui::RichText::new(format!("Shade: {shade_mode}")).monospace().small());
        }

        // Parse / normalize errors
        if !self.frac_parse_errors.is_empty() || !self.frac_norm_errors.is_empty() {
            ui.separator();
            ui.colored_label(egui::Color32::RED, "Errors:");
            egui::ScrollArea::vertical().id_salt("errors_scroll").max_height(180.0).show(ui, |ui| {
                for e in &self.frac_parse_errors {
                    ui.label(format!("parse: {}", e.message));
                }
                for e in &self.frac_norm_errors {
                    ui.label(e.to_string());
                }
            });
        }
    }

    fn ui_frac_viewport_sized(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        frame: &eframe::Frame,
        desired_size: egui::Vec2,
    ) {
        let Some(prog) = self.program.clone() else {
            ui.allocate_ui(desired_size, |ui| {
                ui.centered_and_justified(|ui| {
                    ui.label("Load or drop a .frac file to preview");
                });
            });
            return;
        };

        let (resp, painter) = ui.allocate_painter(desired_size, egui::Sense::click_and_drag());
        let rect = resp.rect;
        let vp_px = [rect.width().max(1.0), rect.height().max(1.0)];
        self.last_viewport_px = vp_px;

        // Zoom around cursor with scroll wheel
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y != 0.0 {
            if let Some(mouse) = ui.input(|i| i.pointer.hover_pos()) {
                if rect.contains(mouse) {
                    let old_ppw = self.pixels_per_world(&prog, vp_px);
                    let dx_px = (mouse.x - rect.center().x) as f64;
                    let dy_px = (mouse.y - rect.center().y) as f64;
                    let world_before = [
                        self.world_center[0] + dx_px / old_ppw,
                        self.world_center[1] + dy_px / old_ppw,
                    ];
                    let factor = (1.0 + scroll_y as f64 * 0.0025).clamp(0.5, 2.0);
                    self.zoom = (self.zoom * factor).clamp(0.2, 100_000.0);
                    let new_ppw = self.pixels_per_world(&prog, vp_px);
                    self.world_center = [
                        world_before[0] - dx_px / new_ppw,
                        world_before[1] - dy_px / new_ppw,
                    ];
                    self.last_camera_motion_ms = platform::now_ms();
                }
            }
        }

        // Pan or draw/adjust Export Section rectangle
        let ppw_now = self.pixels_per_world(&prog, vp_px);
        let screen_to_world = |wc: [f64; 2], pos: egui::Pos2| -> [f64; 2] {
            [
                wc[0] + (pos.x - rect.center().x) as f64 / ppw_now,
                wc[1] + (pos.y - rect.center().y) as f64 / ppw_now,
            ]
        };
        let world_to_screen = |wc: [f64; 2], w: [f64; 2]| -> egui::Pos2 {
            egui::Pos2::new(
                rect.center().x + ((w[0] - wc[0]) * ppw_now) as f32,
                rect.center().y + ((w[1] - wc[1]) * ppw_now) as f32,
            )
        };

        if self.export_section_mode {
            // Middle mouse drag still pans in Export Section mode
            if resp.dragged_by(egui::PointerButton::Middle) {
                let delta = resp.drag_delta();
                if delta != egui::Vec2::ZERO {
                    self.world_center[0] -= delta.x as f64 / ppw_now;
                    self.world_center[1] -= delta.y as f64 / ppw_now;
                    self.last_camera_motion_ms = platform::now_ms();
                }
            }

            if resp.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }

            // Primary mouse drag creates, resizes (via corner handles), or moves the section rectangle
            if resp.drag_started_by(egui::PointerButton::Primary) {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let wc = self.world_center;
                    let wp = screen_to_world(wc, pos);
                    let mut mode = SectionDragMode::New(wp);
                    if let Some(b) = self.export_section_bounds {
                        let corners = [
                            ([b[0], b[1]], [b[2], b[3]]),
                            ([b[2], b[1]], [b[0], b[3]]),
                            ([b[2], b[3]], [b[0], b[1]]),
                            ([b[0], b[3]], [b[2], b[1]]),
                        ];
                        if let Some(&(_, opp)) = corners
                            .iter()
                            .find(|(c, _)| world_to_screen(wc, *c).distance(pos) <= 12.0)
                        {
                            mode = SectionDragMode::ResizeCorner(opp);
                        } else if wp[0] >= b[0] && wp[0] <= b[2] && wp[1] >= b[1] && wp[1] <= b[3] {
                            mode = SectionDragMode::Move(b, wp);
                        }
                    }
                    self.export_section_drag = Some(mode);
                }
            }
            if resp.dragged_by(egui::PointerButton::Primary) {
                if let (Some(drag), Some(pos)) = (self.export_section_drag, resp.interact_pointer_pos()) {
                    let wp = screen_to_world(self.world_center, pos);
                    let shift = ui.input(|i| i.modifiers.shift);
                    match drag {
                        SectionDragMode::New(anchor) | SectionDragMode::ResizeCorner(anchor) => {
                            let mut dx = wp[0] - anchor[0];
                            let mut dy = wp[1] - anchor[1];
                            if shift {
                                let side = dx.abs().max(dy.abs());
                                dx = if dx >= 0.0 { side } else { -side };
                                dy = if dy >= 0.0 { side } else { -side };
                            }
                            let x0 = anchor[0].min(anchor[0] + dx);
                            let x1 = anchor[0].max(anchor[0] + dx);
                            let y0 = anchor[1].min(anchor[1] + dy);
                            let y1 = anchor[1].max(anchor[1] + dy);
                            if (x1 - x0) * ppw_now >= 4.0 && (y1 - y0) * ppw_now >= 4.0 {
                                self.export_section_bounds = Some([x0, y0, x1, y1]);
                            }
                        }
                        SectionDragMode::Move(orig, start) => {
                            let dx = wp[0] - start[0];
                            let dy = wp[1] - start[1];
                            self.export_section_bounds =
                                Some([orig[0] + dx, orig[1] + dy, orig[2] + dx, orig[3] + dy]);
                        }
                    }
                }
            }
            if resp.drag_stopped_by(egui::PointerButton::Primary) {
                self.export_section_drag = None;
            }

            // Keyboard shortcuts in Export Section mode: Esc cancels/exits, Enter exports
            if !ctx.wants_keyboard_input() {
                let (esc, enter) = ctx.input(|i| (i.key_pressed(egui::Key::Escape), i.key_pressed(egui::Key::Enter)));
                if esc {
                    if self.export_section_bounds.is_some() {
                        self.export_section_bounds = None;
                        self.export_section_drag = None;
                    } else {
                        self.export_section_mode = false;
                        self.export_section_drag = None;
                    }
                } else if enter {
                    if let Some(bounds) = self.export_section_bounds {
                        self.export_frac_png_for_bounds(ctx, frame, bounds, true);
                    }
                }
            }
        } else {
            // Normal navigation: pan with primary or middle mouse drag (leave right-click free for context menu)
            if resp.dragged_by(egui::PointerButton::Primary) || resp.dragged_by(egui::PointerButton::Middle) {
                let delta = resp.drag_delta();
                if delta != egui::Vec2::ZERO {
                    self.world_center[0] -= delta.x as f64 / ppw_now;
                    self.world_center[1] -= delta.y as f64 / ppw_now;
                    self.last_camera_motion_ms = platform::now_ms();
                }
            }

            if resp.double_clicked() {
                self.reset_view();
            }

            // Click-to-Inspect tile debugger (when Inspect mode is on, or Shift+Click anytime)
            if resp.clicked() {
                let shift = ui.input(|i| i.modifiers.shift);
                if self.studio.inspector.inspect_mode || shift {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let world_pt = screen_to_world(self.world_center, pos);
                        let mut cfg = self.build_eval_config(&prog, vp_px, false);
                        cfg.viewport = None;
                        let picked = pick_tile_at(&prog, &self.uniform_values, &cfg, world_pt);
                        self.studio.set_picked(picked);
                        self.studio.open = true;
                        self.studio.tab = StudioTab::Inspector;
                    }
                }
            }
        }

        // Right-click context menu on the live fractal viewport
        if resp.secondary_clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let ppw = self.pixels_per_world(&prog, vp_px);
                self.viewport_context_world = Some([
                    self.world_center[0] + (pos.x - rect.center().x) as f64 / ppw,
                    self.world_center[1] + (pos.y - rect.center().y) as f64 / ppw,
                ]);
            }
        }
        let ctx_world = self.viewport_context_world;
        let mut do_export = false;
        resp.context_menu(|ui| {
            if let Some(wpt) = ctx_world {
                if ui.button("Inspect Tile Here").clicked() {
                    let mut cfg = self.build_eval_config(&prog, vp_px, false);
                    cfg.viewport = None;
                    let picked = pick_tile_at(&prog, &self.uniform_values, &cfg, wpt);
                    self.studio.set_picked(picked);
                    self.studio.open = true;
                    self.studio.tab = StudioTab::Inspector;
                    ui.close_menu();
                }
                ui.separator();
            }
            if ui.button("Reset View").clicked() {
                self.reset_view();
                ui.close_menu();
            }
            if ui.button("Zoom In (2×)").clicked() {
                if let Some(wpt) = ctx_world {
                    self.world_center = wpt;
                }
                self.zoom = (self.zoom * 2.0).clamp(0.2, 100_000.0);
                self.needs_eval = true;
                ui.close_menu();
            }
            if ui.button("Zoom Out (0.5×)").clicked() {
                self.zoom = (self.zoom * 0.5).clamp(0.2, 100_000.0);
                self.needs_eval = true;
                ui.close_menu();
            }
            ui.separator();
            let cull_lbl = if self.viewport_culling {
                "Disable Viewport Culling"
            } else {
                "Enable Viewport Culling"
            };
            if ui.button(cull_lbl).clicked() {
                self.viewport_culling = !self.viewport_culling;
                self.needs_eval = true;
                ui.close_menu();
            }
            let studio_lbl = if self.studio.open {
                "Hide Studio Panel"
            } else {
                "Show Studio Panel"
            };
            if ui.button(studio_lbl).clicked() {
                self.studio.open = !self.studio.open;
                ui.close_menu();
            }
            if self.studio.open {
                let swap_lbl = match self.studio.main_view {
                    StudioMainView::Blueprint => "Expand Fractal to Main View",
                    StudioMainView::Fractal => "Switch Main View to Blueprint",
                };
                if ui.button(swap_lbl).clicked() {
                    self.studio.main_view = match self.studio.main_view {
                        StudioMainView::Blueprint => StudioMainView::Fractal,
                        StudioMainView::Fractal => StudioMainView::Blueprint,
                    };
                    ui.close_menu();
                }
            }
            ui.separator();
            let ctx_export_lbl = if let Some(ref prog) = self.program {
                let (ew, eh) = crate::renderer::export_dimensions_for_bounds(prog.root_bounds, self.export_size);
                format!("Export PNG ({ew}×{eh})")
            } else {
                format!("Export PNG ({}px)", self.export_size)
            };
            if ui.button(ctx_export_lbl).clicked() {
                do_export = true;
                ui.close_menu();
            }
            let sec_lbl = if self.export_section_mode {
                "Exit Export Section Mode"
            } else {
                "Export Section (Drag Rectangle)..."
            };
            if ui.button(sec_lbl).clicked() {
                self.export_section_mode = !self.export_section_mode;
                if self.export_section_mode {
                    self.studio.inspector.inspect_mode = false;
                    self.studio.main_view = StudioMainView::Fractal;
                } else {
                    self.export_section_drag = None;
                }
                ui.close_menu();
            }
        });
        if do_export {
            self.export_frac_png(ctx, frame);
        }

        self.run_eval_if_needed(ui.ctx());

        // Dark canvas backdrop
        painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(14, 14, 18));

        if let (Some(batches), Some(render_prog)) =
            (self.batches.clone(), self.batches_program.clone())
        {
            let ppw = self.pixels_per_world(&render_prog, vp_px);
            let view_xform = compute_view_xform(self.world_center, ppw, vp_px);
            let ppp = ui.ctx().pixels_per_point();
            let px_info = [vp_px[0] * ppp, vp_px[1] * ppp, DEFAULT_DILATE_PX, 0.0];
            let render_prog_id = self.batches_program_id;
            let gpu_params = if render_prog_id == self.program_id {
                render_prog.pack_gpu_params(&self.uniform_values)
            } else {
                render_prog.pack_gpu_params(&self.batches_uniforms)
            };

            let cb = egui_wgpu::Callback::new_paint_callback(
                rect,
                FracPaintCallback {
                    program: render_prog,
                    program_id: render_prog_id,
                    batches,
                    batches_id: self.batches_id,
                    view_xform,
                    px_info,
                    gpu_params,
                    pullback: self.batches_pullback.clone(),
                },
            );
            painter.add(cb);

            // Overlay picked leaf + ancestry outlines directly over the GPU render
            crate::studio::inspector::draw_inspector_overlay(
                &painter,
                rect,
                self.world_center,
                ppw,
                &self.studio.inspector,
            );

            // Overlay Export Section crop rectangle + scrim + corner handles + dimensions pill
            if self.export_section_mode {
                if let Some(b) = self.export_section_bounds {
                    let tl = egui::Pos2::new(
                        rect.center().x + ((b[0] - self.world_center[0]) * ppw) as f32,
                        rect.center().y + ((b[1] - self.world_center[1]) * ppw) as f32,
                    );
                    let br = egui::Pos2::new(
                        rect.center().x + ((b[2] - self.world_center[0]) * ppw) as f32,
                        rect.center().y + ((b[3] - self.world_center[1]) * ppw) as f32,
                    );
                    let sel_rect = egui::Rect::from_two_pos(tl, br);
                    let clipped = sel_rect.intersect(rect);

                    // Darken everything outside the selected crop box
                    let scrim = egui::Color32::from_rgba_unmultiplied(8, 10, 14, 140);
                    if clipped.is_positive() {
                        // Top
                        if clipped.min.y > rect.min.y {
                            painter.rect_filled(
                                egui::Rect::from_min_max(rect.min, egui::Pos2::new(rect.max.x, clipped.min.y)),
                                0.0,
                                scrim,
                            );
                        }
                        // Bottom
                        if clipped.max.y < rect.max.y {
                            painter.rect_filled(
                                egui::Rect::from_min_max(egui::Pos2::new(rect.min.x, clipped.max.y), rect.max),
                                0.0,
                                scrim,
                            );
                        }
                        // Left
                        if clipped.min.x > rect.min.x {
                            painter.rect_filled(
                                egui::Rect::from_min_max(
                                    egui::Pos2::new(rect.min.x, clipped.min.y),
                                    egui::Pos2::new(clipped.min.x, clipped.max.y),
                                ),
                                0.0,
                                scrim,
                            );
                        }
                        // Right
                        if clipped.max.x < rect.max.x {
                            painter.rect_filled(
                                egui::Rect::from_min_max(
                                    egui::Pos2::new(clipped.max.x, clipped.min.y),
                                    egui::Pos2::new(rect.max.x, clipped.max.y),
                                ),
                                0.0,
                                scrim,
                            );
                        }
                    } else {
                        painter.rect_filled(rect, 0.0, scrim);
                    }

                    // High-contrast dual-casing border around the crop rectangle
                    painter.rect_stroke(
                        sel_rect,
                        0.0,
                        egui::Stroke::new(4.2, egui::Color32::from_rgba_unmultiplied(8, 10, 14, 220)),
                        egui::StrokeKind::Middle,
                    );
                    painter.rect_stroke(
                        sel_rect,
                        0.0,
                        egui::Stroke::new(2.0, egui::Color32::from_rgb(105, 240, 255)),
                        egui::StrokeKind::Middle,
                    );

                    // Subtle rule-of-thirds composition guides while dragging
                    if self.export_section_drag.is_some() && sel_rect.width() > 36.0 && sel_rect.height() > 36.0 {
                        let gcol = egui::Color32::from_rgba_unmultiplied(235, 245, 255, 75);
                        for k in 1..=2 {
                            let f = k as f32 / 3.0;
                            let x = sel_rect.min.x + sel_rect.width() * f;
                            let y = sel_rect.min.y + sel_rect.height() * f;
                            painter.line_segment(
                                [egui::Pos2::new(x, sel_rect.min.y), egui::Pos2::new(x, sel_rect.max.y)],
                                egui::Stroke::new(1.0, gcol),
                            );
                            painter.line_segment(
                                [egui::Pos2::new(sel_rect.min.x, y), egui::Pos2::new(sel_rect.max.x, y)],
                                egui::Stroke::new(1.0, gcol),
                            );
                        }
                    }

                    // Corner resize handles
                    for corner in [
                        sel_rect.left_top(),
                        sel_rect.right_top(),
                        sel_rect.right_bottom(),
                        sel_rect.left_bottom(),
                    ] {
                        let hrect = egui::Rect::from_center_size(corner, egui::Vec2::splat(10.0));
                        painter.rect_filled(hrect, 2.0, egui::Color32::from_rgb(105, 240, 255));
                        painter.rect_stroke(
                            hrect,
                            2.0,
                            egui::Stroke::new(1.6, egui::Color32::from_rgb(10, 12, 18)),
                            egui::StrokeKind::Outside,
                        );
                    }

                    // Exact output pixel dimensions pill above (or inside top-left of) the crop box
                    let (sw, sh) = crate::renderer::export_dimensions_for_bounds(b, self.export_size);
                    let dim_txt = format!("{sw}×{sh} px  (Enter to export)");
                    let galley = painter.layout_no_wrap(
                        dim_txt,
                        egui::FontId::monospace(11.5),
                        egui::Color32::WHITE,
                    );
                    let pill_pos = if sel_rect.min.y - galley.size().y - 10.0 > rect.min.y {
                        egui::Pos2::new(sel_rect.min.x.max(rect.min.x + 6.0), sel_rect.min.y - galley.size().y - 8.0)
                    } else {
                        egui::Pos2::new(sel_rect.min.x.max(rect.min.x + 6.0) + 6.0, sel_rect.min.y.max(rect.min.y + 6.0) + 6.0)
                    };
                    let pill_rect = egui::Rect::from_min_size(pill_pos, galley.size())
                        .expand2(egui::Vec2::new(6.0, 3.0));
                    painter.rect_filled(
                        pill_rect,
                        egui::CornerRadius::same(4),
                        egui::Color32::from_rgba_unmultiplied(10, 14, 20, 215),
                    );
                    painter.rect_stroke(
                        pill_rect,
                        egui::CornerRadius::same(4),
                        egui::Stroke::new(1.0, egui::Color32::from_rgb(105, 240, 255)),
                        egui::StrokeKind::Inside,
                    );
                    painter.galley(pill_pos, galley, egui::Color32::WHITE);
                } else {
                    // Subtle mode hint banner at top of viewport before first drag
                    let hint = "Export Section: drag a rectangle on the fractal (Shift = 1:1, Esc = cancel)";
                    let galley = painter.layout_no_wrap(
                        hint.to_string(),
                        egui::FontId::monospace(11.5),
                        egui::Color32::from_rgb(155, 240, 255),
                    );
                    let pill_pos = egui::Pos2::new(
                        rect.center().x - galley.size().x * 0.5,
                        rect.min.y + 10.0,
                    );
                    let pill_rect = egui::Rect::from_min_size(pill_pos, galley.size())
                        .expand2(egui::Vec2::new(8.0, 4.0));
                    painter.rect_filled(
                        pill_rect,
                        egui::CornerRadius::same(4),
                        egui::Color32::from_rgba_unmultiplied(10, 14, 20, 215),
                    );
                    painter.rect_stroke(
                        pill_rect,
                        egui::CornerRadius::same(4),
                        egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(105, 240, 255, 160)),
                        egui::StrokeKind::Inside,
                    );
                    painter.galley(pill_pos, galley, egui::Color32::WHITE);
                }
            }
        } else {
            let is_evaluating = {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.eval_running || self.needs_eval
                }
                #[cfg(target_arch = "wasm32")]
                {
                    self.pending_eval.is_some() || self.needs_eval
                }
            };
            if is_evaluating {
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Evaluating…",
                    egui::FontId::proportional(15.0),
                    egui::Color32::from_rgb(140, 210, 235),
                );
            }
        }
    }

    fn ui_studio_panel(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let mut pending_outcome: Option<DocSyncOutcome> = None;
        let mut save_action = crate::studio::inspector::CodeSaveAction::None;

        egui::SidePanel::right("studio_panel")
            .default_width(370.0)
            .min_width(290.0)
            .max_width(640.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let title = if self.studio.dirty { "Studio *" } else { "Studio" };
                    ui.heading(title);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("×").on_hover_text("Close Studio Panel").clicked() {
                            self.studio.open = false;
                        }
                        if ui
                            .add_enabled(self.studio.can_redo(), egui::Button::new("Redo").small())
                            .clicked()
                        {
                            pending_outcome = self.studio.redo();
                        }
                        if ui
                            .add_enabled(self.studio.can_undo(), egui::Button::new("Undo").small())
                            .clicked()
                        {
                            pending_outcome = self.studio.undo();
                        }
                    });
                });

                // Docked live GPU fractal preview when Blueprint occupies the main window
                if self.studio.main_view == StudioMainView::Blueprint {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Live Fractal Preview").small().strong());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("Expand")
                                .on_hover_text("Show live GPU fractal in the main window")
                                .clicked()
                            {
                                self.studio.main_view = StudioMainView::Fractal;
                            }
                            if ui.small_button("Reset").clicked() {
                                self.reset_view();
                            }
                        });
                    });
                    let preview_w = ui.available_width().max(180.0);
                    let preview_h = (preview_w * 0.58).clamp(140.0, 225.0);
                    egui::Frame::new()
                        .stroke(egui::Stroke::new(1.0, egui::Color32::from_gray(58)))
                        .corner_radius(egui::CornerRadius::same(4))
                        .show(ui, |ui| {
                            self.ui_frac_viewport_sized(
                                ui,
                                ctx,
                                frame,
                                egui::Vec2::new(preview_w, preview_h),
                            );
                        });
                    ui.add_space(4.0);
                }

                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.studio.tab, StudioTab::Design, "Design");
                    if ui
                        .selectable_value(&mut self.studio.tab, StudioTab::Inspector, "Inspector")
                        .clicked()
                    {
                        self.studio.main_view = StudioMainView::Fractal;
                    }
                    ui.selectable_value(&mut self.studio.tab, StudioTab::Code, "Code");
                });
                ui.separator();

                egui::ScrollArea::vertical().id_salt("studio_body_scroll").show(ui, |ui| {
                    match self.studio.tab {
                        StudioTab::Design => {
                            if let Some(o) = crate::studio::geom_editor::ui_geom_tab(ui, &mut self.studio) {
                                pending_outcome = Some(o);
                            }
                        }
                        StudioTab::Inspector => {
                            crate::studio::inspector::ui_inspector_tab(
                                ui,
                                &mut self.studio,
                                self.program.as_deref(),
                            );
                        }
                        StudioTab::Code => {
                            let (o, save) = crate::studio::inspector::ui_code_tab(ui, &mut self.studio);
                            if let Some(o) = o {
                                pending_outcome = Some(o);
                            }
                            save_action = save;
                        }
                    }
                });
            });

        if let Some(outcome) = pending_outcome {
            self.apply_studio_outcome(outcome, false);
        }
        match save_action {
            crate::studio::inspector::CodeSaveAction::Save => self.save_frac(ctx),
            crate::studio::inspector::CodeSaveAction::SaveAs => self.save_frac_as(ctx),
            crate::studio::inspector::CodeSaveAction::None => {}
        }
    }
}

impl eframe::App for FractalApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.poll_io_and_drops(ctx);

        // Global Save (Ctrl+S) and Save As (Ctrl+Shift+S) hotkeys — active even while editing code.
        let (save_pressed, save_as_pressed) = ctx.input(|i| {
            let cmd = i.modifiers.command;
            let s = i.key_pressed(egui::Key::S);
            (cmd && !i.modifiers.shift && s, cmd && i.modifiers.shift && s)
        });
        if save_pressed {
            self.save_frac(ctx);
        } else if save_as_pressed {
            self.save_frac_as(ctx);
        }

        // Global Studio Undo/Redo shortcuts when not typing inside a text field.
        let bp_has_focus = ctx.memory(|m| {
            m.focused() == Some(crate::studio::blueprint_canvas::blueprint_focus_id())
        });
        if !ctx.wants_keyboard_input() || bp_has_focus {
            let (undo_pressed, redo_pressed) = ctx.input(|i| {
                let cmd = i.modifiers.command;
                let undo = cmd && !i.modifiers.shift && i.key_pressed(egui::Key::Z);
                let redo = cmd && ((i.modifiers.shift && i.key_pressed(egui::Key::Z)) || i.key_pressed(egui::Key::Y));
                (undo, redo)
            });
            if undo_pressed {
                if let Some(o) = self.studio.undo() {
                    self.apply_studio_outcome(o, false);
                }
            } else if redo_pressed {
                if let Some(o) = self.studio.redo() {
                    self.apply_studio_outcome(o, false);
                }
            }
        }

        if let Some(timer) = &mut self.status_timer {
            *timer -= ctx.input(|i| i.unstable_dt).min(0.1);
            if *timer <= 0.0 {
                self.status_message = None;
                self.status_timer = None;
            }
        }

        egui::SidePanel::left("controls")
            .default_width(270.0)
            .min_width(240.0)
            .max_width(380.0)
            .show(ctx, |ui| {
                ui.heading("Fractal Generator");
                ui.separator();

                let status_h = if self.status_message.is_some() { 34.0 } else { 0.0 };
                let scroll_h = (ui.available_height() - status_h).max(120.0);
                egui::ScrollArea::vertical()
                    .id_salt("left_controls_scroll")
                    .max_height(scroll_h)
                    .show(ui, |ui| {
                        self.ui_frac_controls(ui, ctx, frame);
                    });

                if let Some((msg, is_error)) = &self.status_message {
                    ui.separator();
                    let color = if *is_error {
                        egui::Color32::LIGHT_RED
                    } else {
                        egui::Color32::LIGHT_GREEN
                    };
                    ui.add(egui::Label::new(egui::RichText::new(msg).small().color(color)).wrap());
                }
            });

        if self.studio.open {
            self.ui_studio_panel(ctx, frame);
        }

        let mut blueprint_outcome: Option<DocSyncOutcome> = None;
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                if self.studio.open && self.studio.main_view == StudioMainView::Blueprint {
                    blueprint_outcome = crate::studio::blueprint_canvas::ui_blueprint_canvas(
                        ui,
                        &mut self.studio,
                        self.program.as_deref(),
                        &self.uniform_values,
                    );
                } else {
                    let avail = ui.available_size();
                    self.ui_frac_viewport_sized(ui, ctx, frame, avail);
                }
            });
        if let Some(outcome) = blueprint_outcome {
            self.apply_studio_outcome(outcome, false);
        }
    }
}

/// Evaluate `CompiledProgram` in parallel with `rayon` on native, or synchronously on WASM.
pub fn eval_parallel(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
) -> RenderBatches {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let never_cancel = std::sync::atomic::AtomicBool::new(false);
        eval_parallel_cancelable(prog, uniforms, cfg, &never_cancel)
    }
    #[cfg(target_arch = "wasm32")]
    {
        frac_lang::api::evaluate_batches(prog, uniforms, cfg)
    }
}

/// Parallel `rayon` evaluation with cooperative early cancellation for smooth background viewport updates.
#[cfg(not(target_arch = "wasm32"))]
pub fn eval_parallel_cancelable(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    cancel: &std::sync::atomic::AtomicBool,
) -> RenderBatches {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use frac_lang::api::{evaluate_task_cancelable, expand_seed_tasks, EvalScratch};
    use rayon::prelude::*;

    let (tasks, mut base) = expand_seed_tasks(prog, uniforms, cfg, 128);
    if tasks.is_empty() || cancel.load(Ordering::Relaxed) {
        return base;
    }
    let tile_count = prog.tiles.len();
    let counter = AtomicUsize::new(base.total_instances());
    let merged = tasks
        .par_iter()
        .fold(
            || (EvalScratch::new(prog.local_count), RenderBatches::new(tile_count)),
            |(mut scratch, mut local), task| {
                if !cancel.load(Ordering::Relaxed) {
                    evaluate_task_cancelable(
                        prog,
                        uniforms,
                        cfg,
                        task,
                        &mut scratch,
                        &mut local,
                        &counter,
                        cancel,
                    );
                }
                (scratch, local)
            },
        )
        .map(|(_, local)| local)
        .reduce(
            || RenderBatches::new(tile_count),
            |mut a, b| {
                a.merge(b);
                a
            },
        );
    base.merge(merged);
    base
}

fn fmt_tile_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}
