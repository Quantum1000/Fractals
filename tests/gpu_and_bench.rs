//! End-to-end verification of `Fractals`:
//! - Validates generated WGSL shaders for every bundled `.frac` pattern (+ `local` UV shader)
//!   on a real `wgpu` device (if a GPU/software adapter is present)
//! - Benchmarks old tree-walking `evaluator::evaluate` vs compiled slot VM + `rayon`

use std::time::Instant;
use frac_lang::api::{
    compile, evaluate, evaluate_batches, normalize, parse, EvalConfig, FastEvalConfig,
};
use Fractals::app::eval_parallel;
use Fractals::platform::BUNDLED_PATTERNS;

#[test]
fn all_bundled_patterns_compile_and_benchmark() {
    for &(name, src) in BUNDLED_PATTERNS {
        let (file, pe) = parse(src);
        assert!(pe.is_empty(), "{name} parse errors: {pe:#?}");
        let nf = normalize(file).unwrap_or_else(|e| panic!("{name} normalize errors: {e:#?}"));
        let prog = compile(&nf).unwrap_or_else(|| panic!("{name} failed to compile"));
        let uniforms = prog.default_uniforms();

        let depth = match name {
            "gold_spiral2.frac" => 8,
            "ominous_penrose.frac" => 4,
            "wa.frac" => 6,
            _ => 6,
        };

        let t0 = Instant::now();
        let ref_tree = evaluate(&nf, &EvalConfig { max_depth: depth, rng_seed: 0, min_size: None });
        let old_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let cfg = FastEvalConfig { max_depth: depth, min_size: None, viewport: None, ..FastEvalConfig::default() };

        let t1 = Instant::now();
        let sync_b = evaluate_batches(&prog, &uniforms, &cfg);
        let vm_sync_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let par_b = eval_parallel(&prog, &uniforms, &cfg);
        let vm_par_ms = t2.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(ref_tree.tiles.len(), sync_b.total_instances(), "{name} sync count mismatch");
        assert_eq!(ref_tree.tiles.len(), par_b.total_instances(), "{name} par count mismatch");

        println!(
            "{name:<20} depth={depth} tiles={:<7} old={:>7.2}ms  vm_1t={:>6.2}ms ({:>5.1}x)  vm_par={:>6.2}ms ({:>5.1}x)  gpu_shade={}",
            ref_tree.tiles.len(),
            old_ms,
            vm_sync_ms,
            old_ms / vm_sync_ms.max(0.001),
            vm_par_ms,
            old_ms / vm_par_ms.max(0.001),
            prog.gpu_shade.is_gpu_shaded,
        );
    }
}

#[test]
fn wgpu_validates_all_generated_wgsl_and_renders_offscreen() {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .or_else(|| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
    });

    let Some(adapter) = adapter else {
        eprintln!("No wgpu adapter available in headless environment; skipping GPU shader render test");
        return;
    };

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults(),
            memory_hints: wgpu::MemoryHints::default(),
        },
        None,
    ))
    .expect("request wgpu device with WebGL2 limits");

    // Verify all bundled patterns + a local-UV smooth curve shader compile and render under WebGL2 limits!
    let local_uv_pattern = r#"
tile quad { sides 4 canonical (0, 0) (1, 0) (1, 1) (0, 1) }
partition quad.split { edge a = (0.5, 0) edge b = (0.5, 1) cut a -- b }
pattern {
    root quad
    params { ring: float(0..1) = 0.4 }
    shade {
        let d = length(local - vec2(0.5, 0.5))
        let k = smoothstep(ring - 0.05, ring + 0.05, d)
        rgba(k, local.x, local.y, 1.0)
    }
    rule quad -> quad.split {}
}
"#;

    let mut cases: Vec<(&str, &str)> = BUNDLED_PATTERNS.to_vec();
    cases.push(("local_uv_ring.frac", local_uv_pattern));

    for (name, src) in cases {
        let (file, pe) = parse(src);
        assert!(pe.is_empty(), "{name} parse errors: {pe:#?}");
        let nf = normalize(file).unwrap();
        let prog = compile(&nf).unwrap();
        let uniforms = prog.default_uniforms();
        let batches = eval_parallel(
            &prog,
            &uniforms,
            &FastEvalConfig { max_depth: 5, min_size: None, viewport: None, ..FastEvalConfig::default() },
        );

        let t0 = Instant::now();
        let rgba = Fractals::renderer::render_offscreen_rgba(
            &device,
            &queue,
            &prog,
            &batches,
            &uniforms,
            256,
        )
        .unwrap_or_else(|e| panic!("{name}: offscreen wgpu render failed: {e}"));
        let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(rgba.len(), 256 * 256 * 4);
        let non_black = rgba.chunks_exact(4).filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0).count();
        assert!(non_black > 100, "{name}: rendered image was empty/black!");
        println!(
            "WGPU WebGL2-limits OK: {name:<20} tiles={:<5} non_black_px={:<6} offscreen_256px={:.2}ms",
            batches.total_instances(),
            non_black,
            gpu_ms
        );
    }

    // Regression test: verify pixel-space outward dilation eliminates black seam/T-junction
    // dropout pixels in `gold_spiral2.frac` (whose darkest palette color has B >= 0.2).
    let (_, gold_src) = BUNDLED_PATTERNS
        .iter()
        .find(|&&(n, _)| n == "gold_spiral2.frac")
        .expect("gold_spiral2.frac bundled");
    let (file, pe) = parse(gold_src);
    assert!(pe.is_empty());
    let nf = normalize(file).unwrap();
    let prog = compile(&nf).unwrap();
    let uniforms = prog.default_uniforms();
    let batches = eval_parallel(
        &prog,
        &uniforms,
        &FastEvalConfig { max_depth: 9, min_size: None, viewport: None, ..FastEvalConfig::default() },
    );

    let size: u32 = 512;
    let [min_x, min_y, max_x, max_y] = prog.root_bounds;
    let span = (max_x - min_x).max(max_y - min_y);
    let center = [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5];
    let ppw = (size as f64 * 0.98) / span;
    let x0 = (size as f64 * 0.5 + (min_x - center[0]) * ppw).ceil() as u32 + 4;
    let x1 = (size as f64 * 0.5 + (max_x - center[0]) * ppw).floor() as u32 - 4;
    let y0 = (size as f64 * 0.5 + (min_y - center[1]) * ppw).ceil() as u32 + 4;
    let y1 = (size as f64 * 0.5 + (max_y - center[1]) * ppw).floor() as u32 - 4;

    let count_interior_black = |rgba: &[u8]| -> usize {
        let mut blacks = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = ((y * size + x) * 4) as usize;
                if rgba[idx] == 0 && rgba[idx + 1] == 0 && rgba[idx + 2] == 0 {
                    blacks += 1;
                }
            }
        }
        blacks
    };

    let rgba_no_dilate = Fractals::renderer::render_offscreen_rgba_with_dilate(
        &device, &queue, &prog, &batches, &uniforms, size, 0.0,
    ).unwrap();
    let blacks_before = count_interior_black(&rgba_no_dilate);

    let rgba_dilated = Fractals::renderer::render_offscreen_rgba(
        &device, &queue, &prog, &batches, &uniforms, size,
    ).unwrap();
    let blacks_after = count_interior_black(&rgba_dilated);

    println!(
        "gold_spiral2.frac seam check ({size}x{size}, depth=9, tiles={}): interior black px before={blacks_before}, after={blacks_after}",
        batches.total_instances(),
    );
    assert_eq!(
        blacks_after, 0,
        "expected zero black seam pixels after dilation, got {blacks_after} (was {blacks_before} without dilation)"
    );

    // Also test SizeCutoff mode (mixed depths + many T-junctions across adjacent tiles) at 1024x1024.
    let sc_size: u32 = 1024;
    let sc_ppw = (sc_size as f64 * 0.98) / span;
    let sc_batches = eval_parallel(
        &prog,
        &uniforms,
        &FastEvalConfig { max_depth: 24, min_size: Some(1.5 / sc_ppw), viewport: None, ..FastEvalConfig::default() },
    );
    let sx0 = (sc_size as f64 * 0.5 + (min_x - center[0]) * sc_ppw).ceil() as u32 + 4;
    let sx1 = (sc_size as f64 * 0.5 + (max_x - center[0]) * sc_ppw).floor() as u32 - 4;
    let sy0 = (sc_size as f64 * 0.5 + (min_y - center[1]) * sc_ppw).ceil() as u32 + 4;
    let sy1 = (sc_size as f64 * 0.5 + (max_y - center[1]) * sc_ppw).floor() as u32 - 4;
    let count_sc_black = |rgba: &[u8]| -> usize {
        let mut blacks = 0usize;
        for y in sy0..sy1 {
            for x in sx0..sx1 {
                let idx = ((y * sc_size + x) * 4) as usize;
                if rgba[idx] == 0 && rgba[idx + 1] == 0 && rgba[idx + 2] == 0 {
                    blacks += 1;
                }
            }
        }
        blacks
    };
    let sc_before = count_sc_black(
        &Fractals::renderer::render_offscreen_rgba_with_dilate(&device, &queue, &prog, &sc_batches, &uniforms, sc_size, 0.0).unwrap()
    );
    let sc_after = count_sc_black(
        &Fractals::renderer::render_offscreen_rgba(&device, &queue, &prog, &sc_batches, &uniforms, sc_size).unwrap()
    );
    println!(
        "gold_spiral2.frac size_cutoff seam check ({sc_size}x{sc_size}, tiles={}): interior black px before={sc_before}, after={sc_after}",
        sc_batches.total_instances(),
    );
    assert_eq!(sc_after, 0, "expected zero black seam pixels in SizeCutoff mode");

    // Verify aspect-ratio-preserving PNG export on `gold_spiral2.frac` (golden rectangle ~1.618:1):
    let (ew, eh, exp_rgba) = Fractals::renderer::render_offscreen_rgba_for_export(
        &device, &queue, &prog, &batches, &uniforms, 512,
    ).unwrap();
    assert_eq!(ew, 512);
    assert_eq!(eh, 316, "expected golden-ratio height ~512/phi = 316, got {ew}x{eh}");
    assert_eq!(exp_rgba.len(), (ew * eh * 4) as usize);
    // Corner pixel just inside the exported golden rectangle should be painted (no black letterbox bars!)
    let sample_idx = ((4 * ew + 4) * 4) as usize;
    assert!(
        exp_rgba[sample_idx] > 0 || exp_rgba[sample_idx + 1] > 0 || exp_rgba[sample_idx + 2] > 0,
        "expected golden rectangle export to fill edge-to-edge without black letterbox bars"
    );

    // Verify arbitrary section crop export (`render_offscreen_rgba_for_bounds`) on a 1:2 portrait section:
    let section_bounds = [0.5, 0.0, 1.0, 1.0];
    let (sw, sh, sec_rgba) = Fractals::renderer::render_offscreen_rgba_for_bounds(
        &device, &queue, &prog, &batches, &uniforms, section_bounds, 512,
    ).unwrap();
    assert_eq!((sw, sh), (256, 512), "expected 1:2 portrait section dimensions 256x512, got {sw}x{sh}");
    assert_eq!(sec_rgba.len(), (sw * sh * 4) as usize);
    let sec_non_black = sec_rgba.chunks_exact(4).filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0).count();
    assert_eq!(sec_non_black, (sw * sh) as usize, "expected cropped section inside fractal to fill every pixel");

    // Verify compact GPU instance strides (#1) + streamed tiled 2× SSAA export (#2) with forced multi-tile grid!
    assert_eq!(
        Fractals::renderer::instance_stride_bytes(prog.gpu_shade.used_channel_vec4s),
        56,
        "gold_spiral2.frac (6 leaf floats = 2 vec4s) should pack to 56 B/tile (down from 88 B)"
    );
    let cancel = std::sync::atomic::AtomicBool::new(false);
    for ss in [1u32, 2u32] {
        let mut saw_tiles = 0usize;
        let stream_cfg = Fractals::renderer::StreamedExportConfig {
            bounds: prog.root_bounds,
            max_edge: 512,
            supersample: ss,
            max_depth: 8,
            min_size_px: None,
            size_metric: frac_lang::api::SizeMetric::MinThickness,
            dilate_px: Fractals::renderer::DEFAULT_DILATE_PX,
            // Force a multi-tile grid (e.g. 2x2 for 1x, 4x3 for 2x SSAA) to prove seamless tile stitching!
            max_gpu_tile_dim: Some(256),
        };
        let (tw, th, trgb, total_tiles) = Fractals::renderer::render_streamed_export_rgba(
            &device,
            &queue,
            &prog,
            &uniforms,
            &stream_cfg,
            &cancel,
            |p| {
                saw_tiles = saw_tiles.max(p.tile_total);
            },
        )
        .expect("streamed tiled export succeeds");
        assert_eq!((tw, th), (512, 316));
        assert_eq!(trgb.len(), (tw * th * 4) as usize);
        assert!(saw_tiles >= 4, "expected multi-tile GPU grid for ss={ss}, got {saw_tiles}");
        assert!(total_tiles > 0);
        // Zero black seam pixels across the entire tiled golden rectangle (including tile borders)!
        let mut black_px = 0usize;
        for y in 2..(th as usize - 2) {
            for x in 2..(tw as usize - 2) {
                let idx = (y * tw as usize + x) * 4;
                if trgb[idx] == 0 && trgb[idx + 1] == 0 && trgb[idx + 2] == 0 {
                    black_px += 1;
                }
            }
        }
        assert_eq!(
            black_px, 0,
            "streamed tiled export (ss={ss}, tiles={saw_tiles}) must have zero black seam pixels, got {black_px}"
        );
    }

    // Verify offscreen GPU render of `slot_order` patterns matches reference evaluator RGB output!
    for base in ["bricks2", "quilt"] {
        let depth = 6u32;
        let grid_size = 1usize << depth;
        let frac_src = std::fs::read_to_string(format!("patterns/{base}.frac")).unwrap();
        let (file, pe) = parse(&frac_src);
        assert!(pe.is_empty());
        let nf = normalize(file).unwrap();
        let prog = compile(&nf).unwrap();
        let uniforms = prog.default_uniforms();

        let ref_tree = evaluate(&nf, &EvalConfig { max_depth: depth, rng_seed: 0, min_size: None });
        let mut ref_grid = vec![[0u8; 3]; grid_size * grid_size];
        for t in &ref_tree.tiles {
            let cx: f64 = t.polygon.iter().map(|p| p[0]).sum::<f64>() / t.polygon.len() as f64;
            let cy: f64 = t.polygon.iter().map(|p| p[1]).sum::<f64>() / t.polygon.len() as f64;
            let gx = (cx * grid_size as f64).floor() as usize;
            let gy = (cy * grid_size as f64).floor() as usize;
            ref_grid[gy * grid_size + gx] = [
                (t.color[0].clamp(0.0, 1.0) * 255.0) as u8,
                (t.color[1].clamp(0.0, 1.0) * 255.0) as u8,
                (t.color[2].clamp(0.0, 1.0) * 255.0) as u8,
            ];
        }

        let batches = eval_parallel(
            &prog,
            &uniforms,
            &FastEvalConfig { max_depth: depth, min_size: None, viewport: None, ..FastEvalConfig::default() },
        );

        let render_sz: u32 = 256;
        let gpu_rgba = Fractals::renderer::render_offscreen_rgba_with_dilate(
            &device, &queue, &prog, &batches, &uniforms, render_sz, 0.0,
        ).unwrap();

        // Sample the center of every grid cell in the rendered 256x256 image (0.98 fit margin).
        let ppw = (render_sz as f64) * 0.98;
        let mut max_err = 0i32;
        for gy in 0..grid_size {
            for gx in 0..grid_size {
                let wx = (gx as f64 + 0.5) / grid_size as f64;
                let wy = (gy as f64 + 0.5) / grid_size as f64;
                let px = (render_sz as f64 * 0.5 + (wx - 0.5) * ppw).floor() as usize;
                let py = (render_sz as f64 * 0.5 + (wy - 0.5) * ppw).floor() as usize;
                let g_idx = (py * render_sz as usize + px) * 4;
                let ref_rgb = ref_grid[gy * grid_size + gx];
                for ch in 0..3 {
                    let err = (gpu_rgba[g_idx + ch] as i32 - ref_rgb[ch] as i32).abs();
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
        }
        assert!(
            max_err <= 2,
            "{base}: GPU offscreen render differs from reference evaluator (max RGB channel diff = {max_err})"
        );
    }
}

#[test]
fn slot_order_patterns_vm_matches_reference_exact() {
    let pattern_names = [
        "aggresive_quilt",
        "bricks",
        "bricks2",
        "chaos_grid",
        "claudes_pattern",
        "pattern",
        "quilt",
    ];
    let depth = 6u32;
    let size = 1usize << depth;

    for base in pattern_names {
        let frac_src = std::fs::read_to_string(format!("patterns/{base}.frac"))
            .unwrap_or_else(|e| panic!("read patterns/{base}.frac: {e}"));
        let (file, pe) = parse(&frac_src);
        assert!(pe.is_empty(), "{base}.frac parse errors: {pe:#?}");
        let nf = normalize(file).unwrap_or_else(|e| panic!("{base}.frac normalize errors: {e:#?}"));
        let prog = compile(&nf).unwrap_or_else(|| panic!("{base}.frac compile failed"));
        let uniforms = prog.default_uniforms();
        let cfg = FastEvalConfig {
            max_depth: depth,
            min_size: None,
            viewport: None,
            ..FastEvalConfig::default()
        };

        // 1. Reference evaluator check
        let ref_tree = evaluate(&nf, &EvalConfig { max_depth: depth, rng_seed: 0, min_size: None });
        assert_eq!(ref_tree.tiles.len(), size * size, "{base}: ref tile count");
        let mut ref_grid = vec![[0u8; 3]; size * size];
        for t in &ref_tree.tiles {
            let cx: f64 = t.polygon.iter().map(|p| p[0]).sum::<f64>() / t.polygon.len() as f64;
            let cy: f64 = t.polygon.iter().map(|p| p[1]).sum::<f64>() / t.polygon.len() as f64;
            let gx = (cx * size as f64).floor() as usize;
            let gy = (cy * size as f64).floor() as usize;
            ref_grid[gy * size + gx] = [
                (t.color[0].clamp(0.0, 1.0) * 255.0) as u8,
                (t.color[1].clamp(0.0, 1.0) * 255.0) as u8,
                (t.color[2].clamp(0.0, 1.0) * 255.0) as u8,
            ];
        }

        // 2. Compiled VM (parallel) check
        let batches = eval_parallel(&prog, &uniforms, &cfg);
        assert_eq!(batches.total_instances(), size * size, "{base}: vm tile count");
        let ch_off = |slot_name: &str| -> usize {
            let sid = prog.slots.iter().find(|s| s.path == slot_name).unwrap().id;
            prog.gpu_shade.leaf_bindings.iter().find(|lb| lb.slot_id == sid).unwrap().float_offset
        };
        let (ro, go, bo) = (ch_off("r"), ch_off("g"), ch_off("b"));
        let mut vm_grid = vec![[0u8; 3]; size * size];
        for inst in &batches.by_tile[0] {
            let cx = inst.xform0[0] as f64 * 0.5 + inst.xform0[1] as f64 * 0.5 + inst.xform0[2] as f64;
            let cy = inst.xform1[0] as f64 * 0.5 + inst.xform1[1] as f64 * 0.5 + inst.xform1[2] as f64;
            let gx = (cx * size as f64).floor() as usize;
            let gy = (cy * size as f64).floor() as usize;
            vm_grid[gy * size + gx] = [
                (inst.channels[ro].clamp(0.0, 1.0) * 255.0) as u8,
                (inst.channels[go].clamp(0.0, 1.0) * 255.0) as u8,
                (inst.channels[bo].clamp(0.0, 1.0) * 255.0) as u8,
            ];
        }

        for gy in 0..size {
            for gx in 0..size {
                let idx = gy * size + gx;
                for ch in 0..3 {
                    let diff = (ref_grid[idx][ch] as i32 - vm_grid[idx][ch] as i32).abs();
                    assert!(
                        diff <= 1,
                        "{base} ({gx},{gy}) ch {ch}: ref={} vm={}",
                        ref_grid[idx][ch],
                        vm_grid[idx][ch]
                    );
                }
            }
        }
    }
}

#[test]
fn ominous_penrose_size_cutoff_incremental_completes_without_truncation() {
    use frac_lang::api::{EvalViewport, IncrementalEvaluator, SizeMetric};

    let (_, src) = BUNDLED_PATTERNS
        .iter()
        .find(|&&(n, _)| n == "ominous_penrose.frac")
        .expect("ominous_penrose.frac bundled");
    let (file, pe) = parse(src);
    assert!(pe.is_empty(), "parse errors: {pe:#?}");
    let nf = normalize(file).expect("normalize");
    let prog = compile(&nf).expect("compile");
    let uniforms = prog.default_uniforms();

    let [min_x, min_y, max_x, max_y] = prog.root_bounds;
    let vp_w = 1920.0f64;
    let vp_h = 1080.0f64;
    let world_w = (max_x - min_x).max(1e-6);
    let world_h = (max_y - min_y).max(1e-6);
    let ppw = ((vp_w * 0.96) / world_w).min((vp_h * 0.96) / world_h).max(1.0);
    let cx = (min_x + max_x) * 0.5;
    let cy = (min_y + max_y) * 0.5;
    let half_w = (vp_w * 0.5 / ppw) * 1.6;
    let half_h = (vp_h * 0.5 / ppw) * 1.6;

    let cfg = FastEvalConfig {
        max_depth: 48,
        min_size: Some(6.0 / ppw),
        size_metric: SizeMetric::MinThickness,
        viewport: Some(EvalViewport {
            min_x: cx - half_w,
            min_y: cy - half_h,
            max_x: cx + half_w,
            max_y: cy + half_h,
        }),
        max_instances: Some(1_500_000),
        px_per_world: ppw,
        skip_root_warp: false,
    };

    let par = eval_parallel(&prog, &uniforms, &cfg);
    let mut inc = IncrementalEvaluator::new(&prog);
    let mut steps = 0usize;
    while !inc.step(&prog, &uniforms, &cfg, 4_000) {
        steps += 1;
        assert!(steps < 500, "incremental eval took too many steps ({steps})");
    }
    println!(
        "ominous_penrose 1920x1080 @ 6px: tiles={} truncated={} steps_4k={}",
        inc.batches.total_instances(),
        inc.batches.truncated,
        steps + 1
    );
    assert!(!par.truncated, "ominous_penrose at 6px should not hit 1.5M cap");
    assert!(!inc.batches.truncated, "incremental ominous_penrose at 6px should not truncate");
    assert_eq!(inc.batches.total_instances(), par.total_instances());
    assert!(inc.batches.total_instances() > 1_000, "expected substantial tile count");
}
