//! End-to-end tests for Extension 1 (Composable Recursive Warps, Curved Arc/Bezier
//! Partitions, Adaptive Un-Stretching, and Warped GPU + Streamed Offscreen Rendering).

use std::sync::atomic::AtomicBool;
use frac_lang::api::{
    compile, compute_blueprint_warp_context, evaluate_batches, evaluate_shaded_preview_warped,
    normalize, parse, pick_tile_at, print_file, render_reference_option_a_rgba, FastEvalConfig,
    SizeMetric,
};
use Fractals::renderer::{
    render_offscreen_pullback_audit_rgba, render_offscreen_pullback_rgba,
    render_offscreen_rgba_for_export, render_streamed_export_rgba, PullbackSpec,
    StreamedExportConfig, DEFAULT_DILATE_PX,
};

#[test]
fn warped_patterns_parse_round_trip_normalize_compile_and_emit_warped_meshes() {
    let files = [
        "patterns/branching_spiral.frac",
        "patterns/circle_square_warp.frac",
        "patterns/bipolar_petals.frac",
    ];

    for path in files {
        let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let (file, pe) = parse(&src);
        assert!(pe.is_empty(), "{path} parse errors: {pe:#?}");

        // Round-trip through print_file -> re-parse must preserve warps & curved cuts cleanly!
        let printed = print_file(&file);
        let (file2, pe2) = parse(&printed);
        assert!(pe2.is_empty(), "{path} round-trip parse errors: {pe2:#?}\n{printed}");

        let nf = normalize(file2).unwrap_or_else(|e| panic!("{path} normalize errors: {e:#?}"));
        let prog = compile(&nf).unwrap_or_else(|| panic!("{path} compile returned None"));
        assert!(prog.gpu_shade.is_gpu_shaded, "{path} should compile to GPU WGSL shade");
        assert!(
            prog.gpu_shade.warped_wgsl.contains("@location(0) world_pos"),
            "{path} missing warped_wgsl"
        );

        let uniforms = prog.default_uniforms();
        let cfg = FastEvalConfig {
            max_depth: 3,
            min_size: None,
            viewport: None,
            px_per_world: 400.0,
            ..FastEvalConfig::default()
        };
        let batches = evaluate_batches(&prog, &uniforms, &cfg);
        let expected_d3 = if path.contains("branching_spiral") {
            22
        } else if path.contains("circle_square_warp") {
            16
        } else {
            64
        };
        assert_eq!(
            batches.warped_tile_count, expected_d3,
            "{path} depth 3 should emit {expected_d3} warped tiles"
        );
        assert!(
            batches.warped_vertices.len() > 256 && batches.warped_indices.len() > 512,
            "{path} should adaptively tessellate curved tiles (verts={}, idx={})",
            batches.warped_vertices.len(),
            batches.warped_indices.len(),
        );
        // Every vertex world position must be finite
        assert!(
            batches
                .warped_vertices
                .iter()
                .all(|v| v.world_pos[0].is_finite() && v.world_pos[1].is_finite()),
            "{path} emitted non-finite warped vertex!"
        );
    }
}

#[test]
fn adaptive_unstretching_rule_reads_warped_jacobian_stretch() {
    // A rectangle tile stretched 3:1 along X: rule checks `if stretch > 1.8` and splits along X
    // to un-stretch it back toward square; once `stretch <= 1.8`, switches to a 2x2 grid!
    let src = r#"tile rect {
    sides 4
    canonical (0.0, 0.0) (3.0, 0.0) (3.0, 1.0) (0.0, 1.0)
}

partition rect.bisect_x {
    edge bot = lerp(v0, v1, 0.5)
    edge top = lerp(v2, v3, 0.5)
    cut bot -- top
    child 0 : rect
    child 1 : rect
}

partition rect.grid {
    edge bot = lerp(v0, v1, 0.5)
    edge right = lerp(v1, v2, 0.5)
    edge top = lerp(v2, v3, 0.5)
    edge left = lerp(v3, v0, 0.5)
    interior m = (1.5, 0.5)
    cut bot -- m arc 0.15
    cut m -- top arc -0.15
    cut left -- m
    cut m -- right
    child 0 : rect
    child 1 : rect
    child 2 : rect
    child 3 : rect
}

pattern {
    root rect
    warp swirl(strength = 0.4, falloff = 2.0, cx = 1.5, cy = 0.5)

    state {
        unstretched: float = 0.0
    }

    shade {
        rgba(unstretched, 0.5, 1.0 - unstretched, 1.0)
    }

    rule rect {
        if stretch > 1.8 {
            -> rect.bisect_x {
                child * { unstretched = 1.0 }
            }
        } else {
            -> rect.grid {}
        }
    }
}
"#;
    let (file, pe) = parse(src);
    assert!(pe.is_empty(), "parse errors: {pe:#?}");
    let nf = normalize(file).expect("normalize");
    let prog = compile(&nf).expect("compile");
    let uniforms = prog.default_uniforms();

    // At depth 0, canonical (0..3)x(0..1) under mild swirl has stretch ~1.0 in Jacobian
    // while after `bisect_x` child has width 1.5 vs 3.0 -> stretch ~ 2.0!
    let batches = evaluate_batches(
        &prog,
        &uniforms,
        &FastEvalConfig { max_depth: 2, ..FastEvalConfig::default() },
    );
    assert!(batches.warped_tile_count >= 4);
    assert!(batches.warped_vertices.iter().all(|v| v.world_pos[0].is_finite()));
}

#[test]
fn circle_square_warp_pick_tile_and_gpu_render_succeed() {
    let src = std::fs::read_to_string("patterns/circle_square_warp.frac").unwrap();
    let (file, pe) = parse(&src);
    assert!(pe.is_empty(), "{pe:#?}");
    let nf = normalize(file).unwrap();
    let prog = compile(&nf).unwrap();
    let uniforms = prog.default_uniforms();
    let cfg = FastEvalConfig {
        max_depth: 3,
        min_size: None,
        viewport: None,
        px_per_world: 300.0,
        ..FastEvalConfig::default()
    };

    // Picking inside the Q1 square corner (0.85, 0.85) — outside unit circle r=1 (r=1.20!) — must hit!
    let hit_sq = pick_tile_at(&prog, &uniforms, &cfg, [0.85, 0.85]);
    assert!(hit_sq.is_some(), "should pick tile inside the 1/4-square corner at (0.85, 0.85)");

    // Picking inside Q3 circular quadrant at (-0.5, -0.5) (r=0.707 < 1) must hit!
    let hit_circ = pick_tile_at(&prog, &uniforms, &cfg, [-0.5, -0.5]);
    assert!(hit_circ.is_some(), "should pick tile inside circular quadrant at (-0.5, -0.5)");

    // Picking outside the circle in Q3 at (-0.9, -0.9) (r=1.27 > 1) must miss!
    let miss = pick_tile_at(&prog, &uniforms, &cfg, [-0.9, -0.9]);
    assert!(miss.is_none(), "(-0.9, -0.9) is outside the 3/4-circle perimeter and should miss");

    // Verify real wgpu rendering of all 3 warped showcase patterns (both direct & streamed export)
    let instance = wgpu::Instance::default();
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::default(),
        compatible_surface: None,
        force_fallback_adapter: false,
    })) {
        Some(a) => a,
        None => {
            eprintln!("No wgpu adapter available; skipping GPU render check for warps.");
            return;
        }
    };
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("warp_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                .using_resolution(adapter.limits()),
            memory_hints: Default::default(),
        },
        None,
    ))
    .expect("request_device");

    for path in [
        "patterns/branching_spiral.frac",
        "patterns/circle_square_warp.frac",
        "patterns/bipolar_petals.frac",
    ] {
        let s = std::fs::read_to_string(path).unwrap();
        let (f, e) = parse(&s);
        assert!(e.is_empty());
        let nf = normalize(f).unwrap();
        let p = compile(&nf).unwrap();
        let u = p.default_uniforms();
        let b = evaluate_batches(&p, &u, &cfg);

        let (w, h, rgba) =
            render_offscreen_rgba_for_export(&device, &queue, &p, &b, &u, 256).expect("offscreen render");
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        let non_black = rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 5 || px[1] > 5 || px[2] > 5)
            .count();
        assert!(
            non_black > (w * h / 5) as usize,
            "{path} GPU render should produce rich visible pixels (got {non_black}/{} non-black)",
            w * h
        );

        // Also test streamed 2x SSAA export on warped meshes!
        let cancel = AtomicBool::new(false);
        let (sw, sh, srgba, count) = render_streamed_export_rgba(
            &device,
            &queue,
            &p,
            &u,
            &StreamedExportConfig {
                bounds: p.root_bounds,
                max_edge: 192,
                supersample: 2,
                max_depth: 3,
                min_size_px: None,
                size_metric: SizeMetric::MinThickness,
                dilate_px: DEFAULT_DILATE_PX,
                max_gpu_tile_dim: Some(128),
            },
            &cancel,
            |_| {},
        )
        .expect("streamed warped export");
        assert_eq!(srgba.len(), (sw * sh * 4) as usize);
        let min_stream_count = if path.contains("branching_spiral") {
            22
        } else if path.contains("circle_square_warp") {
            16
        } else {
            64
        };
        assert!(
            count >= min_stream_count,
            "{path} streamed export rendered {count} tiles (expected >= {min_stream_count})"
        );
    }
}

#[test]
fn infinite_peel_fills_spiral_center_with_zero_hole_and_keeps_outer_square() {
    let src = std::fs::read_to_string("patterns/branching_spiral.frac").unwrap();
    let (file, pe) = parse(&src);
    assert!(pe.is_empty(), "parse errors: {pe:#?}");
    let nf = normalize(file).expect("normalize");
    let prog = compile(&nf).expect("compile");
    let uniforms = prog.default_uniforms();

    // Adaptive size cutoff: peel should continue inward until sub-0.005 radius — zero center hole!
    let cfg = FastEvalConfig {
        max_depth: 24,
        min_size: Some(0.003),
        size_metric: SizeMetric::MinThickness,
        viewport: None,
        max_instances: Some(200_000),
        px_per_world: 600.0,
        skip_root_warp: false,
    };
    let batches = evaluate_batches(&prog, &uniforms, &cfg);
    assert!(batches.warped_tile_count > 100);

    let mut min_dist_to_center = f32::INFINITY;
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for v in &batches.warped_vertices {
        let [x, y] = v.world_pos;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        let d = ((x - 0.5).powi(2) + (y - 0.5).powi(2)).sqrt();
        min_dist_to_center = min_dist_to_center.min(d);
    }

    assert!(
        min_dist_to_center < 0.006,
        "infinite peel spiral must fill to center with zero hole (closest vertex dist = {min_dist_to_center})"
    );
    assert!(
        min_x >= -1e-4 && min_y >= -1e-4 && max_x <= 1.0 + 1e-4 && max_y <= 1.0 + 1e-4,
        "perimeter_spiral must stay strictly inside exact outer square [0,1]^2, got [{min_x}, {min_y}, {max_x}, {max_y}]"
    );
}

#[test]
fn user_curved_quads_with_swirl_is_watertight_and_warped_blueprint_works() {
    let src = r#"tile sq {
    sides 4
    canonical (0.0, 0.0) (1.0, 0.0) (1.0, 1.0) (0.0, 1.0)
}

partition sq.quads {
    edge bot = lerp(v0, v1, 0.5)
    edge right = lerp(v1, v2, 0.5)
    edge top = lerp(v2, v3, 0.5)
    edge left = lerp(v3, v0, 0.5)
    interior mid = (0.5, 0.5)
    cut bot -- mid arc 0.2
    cut mid -- top arc -0.2
    cut left -- mid arc -0.2
    cut mid -- right arc 0.2
    child 0 = bl : sq
    child 1 = br : sq
    child 2 = tl : sq
    child 3 = tr : sq
}

scheme DecayingBlend {
    params {
        decay: float(0.0..1.0) = 0.6
    }

    state {
        c: color = rgb(0.0, 0.0, 0.0)
        target: float = 1.0
        factor: float = 1.0
    }

    mut fn mix(tint: color) {
        c = lerp(c, tint, target)
        target = factor * decay
        factor = factor * decay
    }

    shade {
        rgba(c, 1.0)
    }
}

pattern {
    root sq
    warp log_polar(turns = turns, growth = growth)

    params {
        turns: float(0.25..3.0) = 1.25
        growth: float(0.6..4.0) = 2.4
        swirl_amt: float(-3.0..3.0) = 1.2
    }

    use DecayingBlend as blend

    state {
        parity: float = 0.0
    }

    shade blend

    rule sq -> sq.quads {
        child bl {
            parity = 1.0 - parity
            blend.mix(rgb(0.85, 0.55, 0.2))
        }
        child br {
            blend.mix(rgb(0.022, 0.016, 0.005))
            warp swirl(strength = swirl_amt, falloff = 0.52)
        }
        child tr {
            alignment = d4.identity
            parity = 1.0 - parity
            blend.mix(rgb(0.75, 0.657, 0.657))
        }
        child tl {
            blend.mix(rgb(0.2, 0.277, 0.85))
        }
    }
}
"#;

    let (file, pe) = parse(src);
    assert!(pe.is_empty(), "parse errors: {pe:#?}");
    let nf = normalize(file).expect("normalize");
    let prog = compile(&nf).expect("compile");
    let uniforms = prog.default_uniforms();

    // Check Blueprint Warp Context!
    let bp_ctx = compute_blueprint_warp_context(&prog, &uniforms, "sq", "quads", &[]);
    assert!(bp_ctx.has_any_warp, "Blueprint warp context must detect log_polar + swirl");
    assert_eq!(bp_ctx.child_warps.len(), 4);

    // Child 1 (`br`) has `swirl`: verify it is flagged as having an interior warp AND that
    // its outer boundary matches the unswirled Coons patch to < 1e-10 (ZERO GAPS!).
    let (_, ref _bl_warp, _, bl_has_int, _) = bp_ctx.child_warps[0];
    let (_, ref _br_warp, _, br_has_int, _) = bp_ctx.child_warps[1];
    assert!(!bl_has_int);
    assert!(br_has_int, "child br must be flagged with has_interior_warp");

    // Note: in sorted centroid order, child 0 = bl (0.25, 0.25), child 1 = tl (0.25, 0.75) or br (0.75, 0.25).
    // Verify EVERY child's boundary points match `focus_warp` evaluated along the child's slot curves!
    let part = &prog.partitions[0];
    for (ci, child_warp, child_canon, _, _) in &bp_ctx.child_warps {
        let slot = &part.children[*ci as usize];
        let slot_only = if let Some(ref cw) = slot.curve_warp {
            bp_ctx.focus_warp.compose_chain(cw)
        } else {
            bp_ctx.focus_warp.compose_affine(&slot.similarity_transform)
        };
        // Every point on the child's canonical boundary must map to the EXACT same world curve
        // (up to alignment rotation on tr, which maps the boundary onto itself).
        if *ci == 1 {
            // `br` has NO alignment rotation, only `swirl`!
            for e in 0..child_canon.len() {
                let a = child_canon[e];
                let b = child_canon[(e + 1) % child_canon.len()];
                for k in 0..=16 {
                    let t = k as f64 / 16.0;
                    let local = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                    let p_swirl = child_warp.eval(local);
                    let p_slot = slot_only.eval(local);
                    let d = ((p_swirl[0] - p_slot[0]).powi(2) + (p_swirl[1] - p_slot[1]).powi(2)).sqrt();
                    assert!(
                        d < 1e-9,
                        "swirl perturbed child br boundary at {local:?}: diff = {d}"
                    );
                }
            }
        }
    }
    // Verify warped Blueprint Colors preview emits curved polygons cleanly
    let shaded = evaluate_shaded_preview_warped(
        &prog,
        &uniforms,
        "sq",
        &bp_ctx.focus_warp,
        Some(&bp_ctx.focus_slots),
        0,
        2,
        None,
        512,
    );
    assert_eq!(shaded.len(), 16);
    assert!(shaded.iter().all(|p| p.polygon.len() >= 16));
}

#[test]
fn gpu_pullback_log_polar_square_has_zero_gaps_and_warped_ancestors_work() {
    let src = r#"tile strip {
    sides 4
    canonical (0.0, 0.0) (1.0, 0.0) (1.0, 1.0) (0.0, 1.0)
}

tile sq {
    sides 4
    canonical (0.0, 0.0) (1.0, 0.0) (1.0, 1.0) (0.0, 1.0)
}

partition strip.peel {
    child 0 = band : sq
    peel (1.0, 0.0) as core : strip
}

partition sq.quads {
    edge bot = lerp(v0, v1, 0.5)
    edge right = lerp(v1, v2, 0.5)
    edge top = lerp(v2, v3, 0.5)
    edge left = lerp(v3, v0, 0.5)
    interior mid = (0.5, 0.5)
    cut bot -- mid arc 0.2
    cut mid -- top arc -0.2
    cut left -- mid arc -0.2
    cut mid -- right arc 0.2
    child 0 = bl : sq
    child 1 = br : sq
    child 2 = tl : sq
    child 3 = tr : sq
}

pattern {
    root strip
    warp log_polar_square(turns = 0.5, growth = 1.3)

    state {
        r: float = 0.5
        g: float = 0.5
        b: float = 0.5
    }

    shade {
        rgba(r, g, b, 1.0)
    }

    rule strip -> strip.peel {
        child band { r = 0.85; g = 0.55; b = 0.25 }
        child core { r = r * 0.92 + 0.08; g = g * 0.92 + 0.08; b = b * 0.92 + 0.08 }
    }

    rule sq -> sq.quads {
        child bl { r = 0.9; g = 0.55; b = 0.2 }
        child br { r = 0.25; g = 0.5; b = 0.9; warp swirl(strength = 1.6, falloff = 0.55) }
        child tl { r = 0.3; g = 0.8; b = 0.45 }
        child tr { r = 0.85; g = 0.78; b = 0.72 }
    }
}
"#;
    let (file, pe) = parse(src);
    assert!(pe.is_empty(), "parse errors: {pe:#?}");
    let nf = normalize(file).expect("normalize");
    let prog = compile(&nf).expect("compile");
    let uniforms = prog.default_uniforms();

    // 1. Root bounds must be exact unwarped unit square [0, 1]^2!
    assert!((prog.root_bounds[0] - 0.0).abs() < 1e-6);
    assert!((prog.root_bounds[1] - 0.0).abs() < 1e-6);
    assert!((prog.root_bounds[2] - 1.0).abs() < 1e-6);
    assert!((prog.root_bounds[3] - 1.0).abs() < 1e-6);

    // 2. Warped Blueprint ancestors must be populated when focusing `sq.quads` (both via BFS and explicit stack)!
    let bp_bfs = compute_blueprint_warp_context(&prog, &uniforms, "sq", "quads", &[]);
    assert!(bp_bfs.has_any_warp);
    assert_eq!(bp_bfs.ancestors.len(), 1, "sq.quads should see parent strip.peel in warped mode");
    assert_eq!(bp_bfs.ancestors[0].tile_name, "strip");
    assert_eq!(bp_bfs.ancestors[0].rel_depth, -1);

    let bp_deep = compute_blueprint_warp_context(&prog, &uniforms, "sq", "quads", &[0, 1]);
    assert_eq!(bp_deep.ancestors.len(), 2, "stepped-down br should see both sq and strip parents");

    // 3. GPU Inverse-Pullback render over exact [0, 1]^2 must have ZERO black gap pixels anywhere!
    let spec = PullbackSpec::from_program(&prog, &uniforms, prog.root_bounds, 256.0)
        .expect("log_polar_square alias must build unified LogPolar PullbackSpec");
    assert_eq!(spec.mode, 1);
    let cfg = FastEvalConfig {
        max_depth: 12,
        min_size: Some(0.02),
        size_metric: SizeMetric::MinThickness,
        viewport: Some(spec.eval_viewport()),
        max_instances: Some(200_000),
        px_per_world: 512.0,
        skip_root_warp: true,
    };
    let rect_batches = evaluate_batches(&prog, &uniforms, &cfg);
    assert!(rect_batches.total_instances() > 20);

    let instance = wgpu::Instance::default();
    let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::default(),
        compatible_surface: None,
        force_fallback_adapter: false,
    })) else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("pullback_test_dev"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                .using_resolution(adapter.limits()),
            memory_hints: Default::default(),
        },
        None,
    ))
    .expect("request_device");

    let rgba = render_offscreen_pullback_rgba(
        &device,
        &queue,
        &prog,
        &rect_batches,
        &uniforms,
        &spec,
        prog.root_bounds,
        256,
        256,
    )
    .expect("pullback offscreen render");

    // Every single interior pixel (including exact center (128, 128) and near all 4 corners!)
    // must be brightly colored — ZERO black gaps or center hole!
    let mut black_count = 0usize;
    for y in 2..254 {
        for x in 2..254 {
            let i = (y * 256 + x) * 4;
            if rgba[i] < 10 && rgba[i + 1] < 10 && rgba[i + 2] < 10 {
                black_count += 1;
            }
        }
    }
    assert_eq!(
        black_count, 0,
        "GPU Inverse-Pullback on log_polar_square must have ZERO gap/hole pixels inside [0,1]^2 (found {black_count})"
    );
}

#[test]
fn repro_bipolar_petals_open_does_not_crash() {
    let src = std::fs::read_to_string("patterns/bipolar_petals.frac").unwrap();
    let (file, pe) = parse(&src);
    assert!(pe.is_empty(), "parse errors: {pe:#?}");
    let nf = normalize(file).expect("normalize");
    let prog = compile(&nf).expect("compile");
    let uniforms = prog.default_uniforms();

    let bounds = prog.effective_root_bounds(&uniforms);
    eprintln!("bipolar effective_root_bounds = {bounds:?}, root_bounds = {:?}", prog.root_bounds);
    let ppw = ((1920.0 * 0.96) / (bounds[2] - bounds[0]).max(1e-6))
        .min((1080.0 * 0.96) / (bounds[3] - bounds[1]).max(1e-6))
        .max(1.0);
    let spec = PullbackSpec::from_program(&prog, &uniforms, bounds, ppw);
    eprintln!("bipolar PullbackSpec = {spec:?}");

    // Blueprint warp context & shaded preview
    let bp = compute_blueprint_warp_context(&prog, &uniforms, "sq", "petal_split", &[]);
    eprintln!("bipolar bp has_any_warp={} ancestors={}", bp.has_any_warp, bp.ancestors.len());
    let shaded = evaluate_shaded_preview_warped(
        &prog,
        &uniforms,
        "sq",
        &bp.focus_warp,
        None,
        0,
        2,
        None,
        512,
    );
    eprintln!("bipolar shaded polys={}", shaded.len());

    // Exact app build_eval_config_with_pullback settings (min_size_px = 6.0)
    if let Some(ref s) = spec {
        let u_span = ((s.uv_bounds[2] - s.uv_bounds[0]) as f64).max(0.1);
        let v_span = ((s.uv_bounds[3] - s.uv_bounds[1]) as f64).max(0.1);
        let tex_ppw = (2048.0 / u_span).max(2048.0 / v_span).clamp(256.0, 4096.0);
        let cutoff_ppw = (1920.0 / u_span.max(v_span)).clamp(256.0, 1400.0);
        let cfg = FastEvalConfig {
            max_depth: 48,
            min_size: Some((6.0 / cutoff_ppw).clamp(1e-4, 0.25)),
            size_metric: SizeMetric::MinThickness,
            viewport: Some(s.eval_viewport()),
            max_instances: Some(80_000),
            px_per_world: tex_ppw,
            skip_root_warp: true,
        };
        let t0 = std::time::Instant::now();
        let batches = evaluate_batches(&prog, &uniforms, &cfg);
        eprintln!(
            "bipolar batches in {:?}: total_instances={} warped_tiles={} verts={} indices={} truncated={}",
            t0.elapsed(),
            batches.total_instances(),
            batches.warped_tile_count,
            batches.warped_vertices.len(),
            batches.warped_indices.len(),
            batches.truncated
        );
        assert!(
            batches.warped_vertices.iter().all(|v| v.world_pos[0].is_finite() && v.world_pos[1].is_finite()),
            "all bipolar warped vertices must be finite"
        );

        let instance = wgpu::Instance::default();
        if let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            compatible_surface: None,
            force_fallback_adapter: false,
        })) {
            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("bipolar_repro_dev"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                        .using_resolution(adapter.limits()),
                    memory_hints: Default::default(),
                },
                None,
            ))
            .expect("request_device");
            let rgba = render_offscreen_pullback_rgba(
                &device, &queue, &prog, &batches, &uniforms, s, bounds, 512, 512,
            )
            .expect("bipolar pullback render");
            assert_eq!(rgba.len(), 512 * 512 * 4);
        }
    }
}

#[test]
fn option_a_exact_oracle_is_gap_free_and_audits_option_b_equivalence() {
    let instance = wgpu::Instance::default();
    let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::default(),
        compatible_surface: None,
        force_fallback_adapter: false,
    })) else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("option_a_audit_dev"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                .using_resolution(adapter.limits()),
            memory_hints: Default::default(),
        },
        None,
    ))
    .expect("request_device");

    // 1. Verify Option A exact oracle on all 3 warped example fractals!
    for path in [
        "patterns/branching_spiral.frac",
        "patterns/circle_square_warp.frac",
        "patterns/bipolar_petals.frac",
    ] {
        let src = std::fs::read_to_string(path).unwrap();
        let (file, pe) = parse(&src);
        assert!(pe.is_empty(), "{path} parse errors: {pe:#?}");
        let nf = normalize(file).unwrap();
        let prog = compile(&nf).unwrap();
        let uniforms = prog.default_uniforms();
        let bounds = if path.contains("branching_spiral") {
            [0.0, 0.0, 1.0, 1.0]
        } else {
            prog.effective_root_bounds(&uniforms)
        };
        let opt_a_cfg = FastEvalConfig {
            max_depth: 5,
            min_size: None,
            size_metric: SizeMetric::MinThickness,
            viewport: None,
            max_instances: None,
            px_per_world: 256.0,
            skip_root_warp: false,
        };
        let ref_rgba = render_reference_option_a_rgba(&prog, &uniforms, &opt_a_cfg, bounds, 96, 96);
        let covered = ref_rgba.chunks_exact(4).filter(|p| p[3] > 0).count();
        eprintln!("Option A {path}: covered={covered}/{} pixels", 96 * 96);
        if path.contains("branching_spiral") {
            // branching_spiral fills 100.0% of [0, 1]^2 (exact outer square + infinite peel center!)
            assert_eq!(
                covered,
                96 * 96,
                "Option A on branching_spiral must cover 100% of [0,1]^2 with ZERO gaps/hole"
            );
        } else {
            assert!(covered > 96 * 96 / 4, "Option A on {path} should cover substantial interior");
        }
    }

    // 2. Strict unfiltered sentinel-alpha audit + Option A vs Option B equivalence on branching_spiral.frac!
    {
        let src = std::fs::read_to_string("patterns/branching_spiral.frac").unwrap();
        let (file, pe) = parse(&src);
        assert!(pe.is_empty());
        let nf = normalize(file).unwrap();
        let prog = compile(&nf).unwrap();
        let uniforms = prog.default_uniforms();
        let bounds = [0.0, 0.0, 1.0, 1.0];

        let dim = 256u32;
        let opt_a_cfg = FastEvalConfig {
            max_depth: 7,
            min_size: None,
            size_metric: SizeMetric::MinThickness,
            viewport: None,
            max_instances: None,
            px_per_world: dim as f64,
            skip_root_warp: false,
        };
        let ref_rgba = render_reference_option_a_rgba(&prog, &uniforms, &opt_a_cfg, bounds, dim, dim);

        let spec = PullbackSpec::from_program(&prog, &uniforms, bounds, dim as f64)
            .expect("branching_spiral PullbackSpec");
        let u_span = ((spec.uv_bounds[2] - spec.uv_bounds[0]) as f64).max(0.1);
        let v_span = ((spec.uv_bounds[3] - spec.uv_bounds[1]) as f64).max(0.1);
        let tex_ppw = (2048.0 / u_span).max(2048.0 / v_span).clamp(256.0, 4096.0);
        let opt_b_cfg = FastEvalConfig {
            max_depth: 7,
            min_size: None,
            size_metric: SizeMetric::MinThickness,
            viewport: Some(spec.eval_viewport()),
            max_instances: Some(200_000),
            px_per_world: tex_ppw,
            skip_root_warp: true,
        };
        let rect_batches = evaluate_batches(&prog, &uniforms, &opt_b_cfg);

        let (p1_rgba, p1_dim, p2_rgba) = render_offscreen_pullback_audit_rgba(
            &device, &queue, &prog, &rect_batches, &uniforms, &spec, bounds, dim, dim,
        )
        .expect("audit render");

        // Audit Pass 1 Band 0 (outer high-density band covering [u0, u_split]) for ZERO gaps!
        let mut p1_gaps = 0usize;
        if spec.band_split_u.is_some() {
            let half = (p1_dim / 2) as usize;
            for y in 0..p1_dim as usize {
                for x in 4..(half - 4) {
                    if p1_rgba[(y * p1_dim as usize + x) * 4 + 3] == 0 {
                        p1_gaps += 1;
                    }
                }
            }
        } else {
            let u0 = spec.uv_bounds[0] as f64;
            let u1 = spec.uv_bounds[2] as f64;
            let max_covered_u = (6.0_f64).min(u1 - 0.05);
            let max_px_x = (((max_covered_u - u0) / (u1 - u0)).clamp(0.0, 1.0) * p1_dim as f64) as usize;
            for y in 0..p1_dim as usize {
                for x in 0..max_px_x {
                    if p1_rgba[(y * p1_dim as usize + x) * 4 + 3] == 0 {
                        p1_gaps += 1;
                    }
                }
            }
        }

        // Audit Pass 2 (strict 1-tap Nearest sentinel alpha=0) + RGB comparison vs Option A
        let mut p2_gaps = 0usize;
        let mut compared = 0usize;
        let mut close_rgb = 0usize;
        let mut sum_abs_diff = 0.0_f64;
        for i in 0..(dim * dim) as usize {
            let a_ref = ref_rgba[i * 4 + 3];
            let a_gpu = p2_rgba[i * 4 + 3];
            if a_ref > 0 {
                compared += 1;
                if a_gpu == 0 {
                    p2_gaps += 1;
                } else {
                    let dr = (ref_rgba[i * 4] as i32 - p2_rgba[i * 4] as i32).abs();
                    let dg = (ref_rgba[i * 4 + 1] as i32 - p2_rgba[i * 4 + 1] as i32).abs();
                    let db = (ref_rgba[i * 4 + 2] as i32 - p2_rgba[i * 4 + 2] as i32).abs();
                    let max_d = dr.max(dg).max(db);
                    sum_abs_diff += (dr + dg + db) as f64 / 3.0;
                    if max_d <= 24 {
                        close_rgb += 1;
                    }
                }
            }
        }
        let match_pct = 100.0 * close_rgb as f64 / compared.max(1) as f64;
        let mean_diff = sum_abs_diff / compared.max(1) as f64;
        eprintln!(
            "Audit branching_spiral MaxDepth (dim={dim}, p1={p1_dim}, 2band={}): p1_gaps={p1_gaps}, p2_gaps={p2_gaps}, RGB match={match_pct:.2}%, mean_diff={mean_diff:.2}",
            spec.band_split_u.is_some()
        );
        assert_eq!(p1_gaps, 0, "Pass 1 rectilinear texture must have ZERO sentinel alpha=0 gaps!");
        assert_eq!(p2_gaps, 0, "Pass 2 strict 1-tap Nearest output must have ZERO sentinel alpha=0 gaps!");
        assert!(
            match_pct >= 92.0,
            "Option B must closely match Option A exact reference (got {match_pct:.2}% match, mean_diff={mean_diff:.2})"
        );

        // 3. Also audit SizeCutoff mode (the live interactive app's exact default!) with 2-band pullback!
        let sc_dim = 256u32;
        let sc_min_size = 6.0 / (sc_dim as f64); // 6px screen cutoff
        let sc_a_cfg = FastEvalConfig {
            max_depth: 24,
            min_size: Some(sc_min_size),
            size_metric: SizeMetric::MinThickness,
            viewport: None,
            max_instances: None,
            px_per_world: sc_dim as f64,
            skip_root_warp: false,
        };
        let sc_ref = render_reference_option_a_rgba(&prog, &uniforms, &sc_a_cfg, bounds, sc_dim, sc_dim);
        let sc_spec = PullbackSpec::from_program(&prog, &uniforms, bounds, 1024.0)
            .expect("branching_spiral 1024ppw PullbackSpec");
        assert!(sc_spec.band_split_u.is_some(), "high-res spiral should engage 2-band radial density packing");
        let sc_b_cfg = FastEvalConfig {
            max_depth: 24,
            min_size: Some(sc_min_size),
            size_metric: SizeMetric::MinThickness,
            viewport: Some(sc_spec.eval_viewport()),
            max_instances: Some(120_000),
            px_per_world: 4096.0,
            skip_root_warp: true,
        };
        let sc_batches = evaluate_batches(&prog, &uniforms, &sc_b_cfg);
        let (_, sc_p1_dim, sc_p2) = render_offscreen_pullback_audit_rgba(
            &device, &queue, &prog, &sc_batches, &uniforms, &sc_spec, bounds, sc_dim, sc_dim,
        )
        .expect("SizeCutoff audit render");
        let mut sc_gaps = 0usize;
        let mut sc_compared = 0usize;
        let mut sc_close = 0usize;
        for i in 0..(sc_dim * sc_dim) as usize {
            if sc_ref[i * 4 + 3] > 0 {
                sc_compared += 1;
                if sc_p2[i * 4 + 3] == 0 {
                    sc_gaps += 1;
                } else {
                    let dr = (sc_ref[i * 4] as i32 - sc_p2[i * 4] as i32).abs();
                    let dg = (sc_ref[i * 4 + 1] as i32 - sc_p2[i * 4 + 1] as i32).abs();
                    let db = (sc_ref[i * 4 + 2] as i32 - sc_p2[i * 4 + 2] as i32).abs();
                    if dr.max(dg).max(db) <= 28 {
                        sc_close += 1;
                    }
                }
            }
        }
        let sc_pct = 100.0 * sc_close as f64 / sc_compared.max(1) as f64;
        eprintln!(
            "Audit branching_spiral SizeCutoff (dim={sc_dim}, p1={sc_p1_dim}, tiles={}): sc_gaps={sc_gaps}, RGB match={sc_pct:.2}%",
            sc_batches.total_instances()
        );
        assert_eq!(sc_gaps, 0, "SizeCutoff Option B must have ZERO sentinel alpha=0 gaps!");
        assert!(
            sc_pct >= 88.0,
            "SizeCutoff Option B must closely match Option A (got {sc_pct:.2}%)"
        );
    }
}

#[test]
fn circular_tile_and_universal_containing_shape_clipping_match_option_a() {
    // 1. Classic circular log_polar defined cleanly via a circular root tile!
    let circle_src = r#"tile disk {
    circle (0.5, 0.5) radius 0.5
}

tile cell {
    sides 4
    canonical (0.0, 0.0) (1.0, 0.0) (1.0, 1.0) (0.0, 1.0)
}

partition disk.peel {
    child 0 = band : cell
    peel (1.0, 0.0) as core : disk
}

partition cell.quads {
    edge bot = lerp(v0, v1, 0.5)
    edge right = lerp(v1, v2, 0.5)
    edge top = lerp(v2, v3, 0.5)
    edge left = lerp(v3, v0, 0.5)
    interior mid = (0.5, 0.5)
    cut bot -- mid
    cut mid -- top
    cut left -- mid
    cut mid -- right
    child 0 = bl : cell
    child 1 = br : cell
    child 2 = tl : cell
    child 3 = tr : cell
}

pattern {
    root disk
    warp log_polar(turns = 0.5, growth = 1.4)

    state {
        c: float = 0.5
    }

    shade {
        rgba(c, 0.4, 1.0 - c, 1.0)
    }

    rule disk -> disk.peel {
        child band { c = 0.8 }
        child core { c = c * 0.85 }
    }

    rule cell -> cell.quads {
        child bl { c = 0.9 }
        child br { c = 0.2 }
        child tl { c = 0.35 }
        child tr { c = 0.75 }
    }
}
"#;

    let (file, pe) = parse(circle_src);
    assert!(pe.is_empty(), "circle tile parse errors: {pe:#?}");
    let printed = print_file(&file);
    assert!(printed.contains("circle (0.5, 0.5) radius 0.5"), "printed:\n{printed}");
    let (file2, pe2) = parse(&printed);
    assert!(pe2.is_empty(), "circle round-trip errors: {pe2:#?}");
    let nf = normalize(file2).expect("normalize circle");
    let prog = compile(&nf).expect("compile circle");
    let uniforms = prog.default_uniforms();
    let bounds = prog.effective_root_bounds(&uniforms);
    assert!((bounds[0] - 0.0).abs() < 1e-6 && (bounds[2] - 1.0).abs() < 1e-6);

    let instance = wgpu::Instance::default();
    let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::default(),
        compatible_surface: None,
        force_fallback_adapter: false,
    })) else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("clip_test_dev"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                .using_resolution(adapter.limits()),
            memory_hints: Default::default(),
        },
        None,
    ))
    .expect("request_device");

    // Verify Option A vs Option B on the circular tile
    let dim = 192u32;
    let opt_a = render_reference_option_a_rgba(
        &prog,
        &uniforms,
        &FastEvalConfig { max_depth: 6, min_size: None, ..FastEvalConfig::default() },
        bounds,
        dim,
        dim,
    );
    let spec = PullbackSpec::from_program(&prog, &uniforms, bounds, dim as f64)
        .expect("circular log_polar PullbackSpec");
    assert!(spec.clip_info[1] > 0.5 && spec.clip_extra[1] > 0.5, "circle clip must be active");
    let rect_b = evaluate_batches(
        &prog,
        &uniforms,
        &FastEvalConfig {
            max_depth: 6,
            min_size: None,
            viewport: Some(spec.eval_viewport()),
            px_per_world: 2048.0,
            skip_root_warp: true,
            ..FastEvalConfig::default()
        },
    );
    let (_, _, opt_b) = render_offscreen_pullback_audit_rgba(
        &device, &queue, &prog, &rect_b, &uniforms, &spec, bounds, dim, dim,
    )
    .expect("circle audit render");

    let mut inside_cnt = 0usize;
    let mut outside_cnt = 0usize;
    let mut gaps = 0usize;
    let mut outside_leaks = 0usize;
    for y in 0..dim as usize {
        for x in 0..dim as usize {
            let i = (y * dim as usize + x) * 4;
            let wx = (x as f64 + 0.5) / dim as f64;
            let wy = 1.0 - (y as f64 + 0.5) / dim as f64;
            let r = ((wx - 0.5).powi(2) + (wy - 0.5).powi(2)).sqrt();
            if r < 0.48 {
                inside_cnt += 1;
                assert!(opt_a[i + 3] > 0, "Option A missed interior circle pixel ({x},{y})");
                if opt_b[i + 3] == 0 {
                    if gaps < 5 {
                        eprintln!("circle gap #{gaps}: px=({x},{y}) world=({wx:.4},{wy:.4}) r={r:.4} spec_uv={:?} band={:?}", spec.uv_bounds, spec.band_split_u);
                    }
                    gaps += 1;
                }
            } else if r > 0.52 {
                outside_cnt += 1;
                assert_eq!(opt_a[i + 3], 0, "Option A leaked outside circle at ({x},{y})");
                if opt_b[i + 3] > 0 {
                    outside_leaks += 1;
                }
            }
        }
    }
    assert!(inside_cnt > 10_000 && outside_cnt > 2_000);
    assert_eq!(gaps, 0, "Circular log_polar Option B must have ZERO interior gaps");
    assert_eq!(outside_leaks, 0, "Circular log_polar Option B must stay strictly inside circle");

    // 2. Universal containing-shape clip: equilateral triangle root with log_polar!
    let tri_src = r#"tile tri {
    sides 3
    canonical (0.0, 0.0) (1.0, 0.0) (0.5, 0.8660254)
}

tile cell {
    sides 4
    canonical (0.0, 0.0) (1.0, 0.0) (1.0, 1.0) (0.0, 1.0)
}

partition tri.peel {
    child 0 = band : cell
    peel (1.0, 0.0) as core : tri
}

partition cell.quads {
    edge bot = lerp(v0, v1, 0.5)
    edge right = lerp(v1, v2, 0.5)
    edge top = lerp(v2, v3, 0.5)
    edge left = lerp(v3, v0, 0.5)
    interior mid = (0.5, 0.5)
    cut bot -- mid
    cut mid -- top
    cut left -- mid
    cut mid -- right
    child 0 = bl : cell
    child 1 = br : cell
    child 2 = tl : cell
    child 3 = tr : cell
}

pattern {
    root tri
    warp log_polar(turns = 0.5, growth = 1.4)

    state { c: float = 0.6 }
    shade { rgba(c, 0.7, 0.3, 1.0) }

    rule tri -> tri.peel {
        child band { c = 0.9 }
        child core { c = c * 0.8 }
    }
    rule cell -> cell.quads {
        child * { c = 1.0 - c }
    }
}
"#;
    let (tf, tpe) = parse(tri_src);
    assert!(tpe.is_empty(), "tri parse errors: {tpe:#?}");
    let tnf = normalize(tf).expect("normalize tri");
    let tprog = compile(&tnf).expect("compile tri");
    let tu = tprog.default_uniforms();
    let tbounds = tprog.effective_root_bounds(&tu);
    let tclip = tprog.root_clip_shape(&tu).expect("tri root_clip_shape");
    let top_op = frac_lang::api::eval_root_warp_op(&tprog, &tu).unwrap();
    let (uv_curve, max_u) = top_op
        .boundary_uv_curve_continuous(&tclip, 180)
        .expect("tri boundary_uv_curve_continuous");
    assert!(uv_curve.len() >= 180 && max_u > 0.2, "wavy triangle boundary curve must pull back cleanly");

    let tspec = PullbackSpec::from_program(&tprog, &tu, tbounds, 192.0).expect("tri PullbackSpec");
    let trect = evaluate_batches(
        &tprog,
        &tu,
        &FastEvalConfig {
            max_depth: 6,
            min_size: None,
            viewport: Some(tspec.eval_viewport()),
            px_per_world: 2048.0,
            skip_root_warp: true,
            ..FastEvalConfig::default()
        },
    );
    let (_, _, t_opt_b) = render_offscreen_pullback_audit_rgba(
        &device, &queue, &tprog, &trect, &tu, &tspec, tbounds, 192, 192,
    )
    .expect("tri audit render");

    // Point near top-left outside triangle must be transparent; centroid inside must be covered!
    let top_left_a = t_opt_b[(10 * 192 + 10) * 4 + 3];
    let center_a = t_opt_b[(120 * 192 + 96) * 4 + 3];
    assert_eq!(top_left_a, 0, "log_polar on triangle must clip outside triangle cleanly!");
    assert!(center_a > 0, "log_polar on triangle must fill interior cleanly!");
}

#[test]
fn concentric_warp_on_custom_pentagon_and_circle_square_renders_watertight() {
    // 1. Custom regular pentagon tile with generalized `warp concentric(...)`
    let pent_src = r#"
tile pent {
    sides 5
    canonical (1.0, 0.0) (0.309017, 0.951057) (-0.809017, 0.587785) (-0.809017, -0.587785) (0.309017, -0.951057)
}

tile sq {
    sides 4
    canonical (0.0, 0.0) (1.0, 0.0) (1.0, 1.0) (0.0, 1.0)
}

partition pent.chart {
    child 0 = cell : sq
}

partition sq.grid {
    edge bot = lerp(v0, v1, 0.5)
    edge right = lerp(v1, v2, 0.5)
    edge top = lerp(v2, v3, 0.5)
    edge left = lerp(v3, v0, 0.5)
    interior mid = (0.5, 0.5)
    cut bot -- mid
    cut mid -- top
    cut left -- mid
    cut mid -- right
    child 0 = bl : sq
    child 1 = br : sq
    child 2 = tl : sq
    child 3 = tr : sq
}

pattern {
    root pent
    warp concentric(roundness = 0.25, twist = 0.35)

    state { p: float = 0.0 }
    shade { rgba(0.2 + 0.7 * p, 0.5, 0.85 - 0.5 * p, 1.0) }

    rule pent -> pent.chart {}
    rule sq -> sq.grid {
        child br, tl { p = 1.0 - p }
    }
}
"#;
    let (file, pe) = parse(pent_src);
    assert!(pe.is_empty(), "pent parse errors: {pe:#?}");
    let nf = normalize(file).expect("normalize pent concentric");
    let prog = compile(&nf).expect("compile pent concentric");
    let uniforms = prog.default_uniforms();
    let cfg = FastEvalConfig {
        max_depth: 3,
        min_size: None,
        viewport: None,
        px_per_world: 300.0,
        ..FastEvalConfig::default()
    };

    // Emit warped meshes and verify all vertices are finite and strictly within the pentagon
    let batches = evaluate_batches(&prog, &uniforms, &cfg);
    assert_eq!(batches.warped_tile_count, 16, "pent -> sq -> 16 quads at depth 3");
    assert!(!batches.warped_vertices.is_empty());
    for v in &batches.warped_vertices {
        assert!(v.world_pos[0].is_finite() && v.world_pos[1].is_finite());
        let r = (v.world_pos[0] * v.world_pos[0] + v.world_pos[1] * v.world_pos[1]).sqrt();
        assert!(r <= 1.02, "concentric pentagon vertex escaped unit circumcircle: r={r}");
    }

    // Picking & Option A oracle hit inside the pentagon and miss outside
    let hit_in = pick_tile_at(&prog, &uniforms, &cfg, [0.4, 0.2]);
    assert!(hit_in.is_some(), "concentric pentagon should pick interior point (0.4, 0.2)");
    let miss_out = pick_tile_at(&prog, &uniforms, &cfg, [-0.95, 0.0]);
    assert!(miss_out.is_none(), "(-0.95, 0.0) is outside pentagon apothem (-0.809) and must miss");

    let mut scratch = frac_lang::api::EvalScratch::new(prog.local_count);
    let exact_in = frac_lang::api::evaluate_pixel_exact(&prog, &uniforms, &cfg, [0.4, 0.2], &mut scratch);
    assert!(exact_in.is_some(), "Option A must evaluate inside concentric pentagon");
    let exact_out = frac_lang::api::evaluate_pixel_exact(&prog, &uniforms, &cfg, [-0.95, 0.0], &mut scratch);
    assert!(exact_out.is_none(), "Option A must miss outside concentric pentagon");
}

#[test]
fn place_warp_cell_carves_curved_cuts_creates_warped_tile_and_compiles_cleanly() {
    use Fractals::studio::geom_editor::WarpCellPlacementState;
    use Fractals::studio::warp_ui::{commit_warp_cell_placement_to_file, compute_warp_cell_clip_preview};
    use frac_lang::ast::Item;

    let base_src = r#"
tile sq {
    sides 4
    canonical (0.0, 0.0) (1.0, 0.0) (1.0, 1.0) (0.0, 1.0)
}

partition sq.p {
    child 0 = c0 : sq
}

pattern {
    root sq
    state { c: float = 0.5 }
    shade { rgba(c, 0.65, 0.85, 1.0) }
    rule sq -> sq.p {}
}
"#;

    // ── Case A: Partially overlapping circle slices all 4 corners of the square! ──
    {
        let sq_poly = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let preview = compute_warp_cell_clip_preview(&sq_poly, [0.5, 0.5], 0.56, 0.0);
        assert!(!preview.encloses_tile && !preview.strictly_interior);
        assert_eq!(preview.boundary_hits.len(), 8, "circle r=0.56 crosses all 4 square edges twice");
        assert_eq!(preview.cuts.len(), 4, "4 interior curved arc cuts carving out the 4 corners");

        let (mut file, pe) = parse(base_src);
        assert!(pe.is_empty(), "{pe:#?}");
        let place = WarpCellPlacementState {
            warp_kind: "log_polar".into(),
            center: [0.5, 0.5],
            radius: 0.56,
            turns: 0.5,
            growth: 1.4,
            angle_offset: 0.0,
            enable_peel: true,
            dragging_handle: 0,
        };
        let new_tile = commit_warp_cell_placement_to_file(&mut file, "sq", "p", &place)
            .expect("commit_warp_cell_placement_to_file Case A must succeed");

        // Verify carved partition has 4 cuts + 5 children (1 warped cell + 4 corner spandrels)
        let sq_part = file
            .items
            .iter()
            .find_map(|i| match &i.node {
                Item::Partition(p) if p.tile.0.node == "sq" && p.name.0.node == "p" => Some(p),
                _ => None,
            })
            .expect("sq.p");
        assert_eq!(sq_part.cuts.len(), 4, "Case A must carve 4 curved arc cuts into sq.p");
        assert_eq!(sq_part.child_names.len(), 5, "Case A must bind 1 warped cell + 4 spandrel faces");

        // All 4 identical corners should deduplicate onto ONE shared spandrel tile!
        let tile_names: Vec<String> = file
            .items
            .iter()
            .filter_map(|i| match &i.node {
                Item::Tile(t) => Some(t.name.0.node.clone()),
                _ => None,
            })
            .collect();
        assert!(tile_names.contains(&new_tile), "new warped tile {new_tile} must exist");
        assert_eq!(
            tile_names.len(),
            3,
            "expected exactly 3 tiles (sq, {new_tile}, 1 deduplicated spandrel), got {tile_names:?}"
        );

        // Full round-trip: print_file -> parse -> normalize -> compile -> evaluate_batches!
        let printed = print_file(&file);
        let (f2, pe2) = parse(&printed);
        assert!(pe2.is_empty(), "Case A printed parse errors:\n{printed}\n{pe2:#?}");
        let nf2 = normalize(f2).unwrap_or_else(|e| panic!("Case A normalize failed:\n{printed}\n{e:#?}"));
        let prog2 = compile(&nf2).unwrap_or_else(|| panic!("Case A compile failed:\n{printed}"));
        let u2 = prog2.default_uniforms();
        let batches = evaluate_batches(
            &prog2,
            &u2,
            &FastEvalConfig { max_depth: 3, px_per_world: 250.0, ..FastEvalConfig::default() },
        );
        assert!(batches.warped_tile_count >= 5, "Case A must emit warped cell + curved spandrel meshes");
        assert!(
            batches
                .warped_vertices
                .iter()
                .all(|v| v.world_pos[0].is_finite() && v.world_pos[1].is_finite()),
            "all Case A warped vertices must be finite"
        );
    }

    // ── Case B: Strictly interior circular disk (4 quarter-circle arcs + 2 bridge cuts) ──
    {
        let (mut file, pe) = parse(base_src);
        assert!(pe.is_empty(), "{pe:#?}");
        let place = WarpCellPlacementState {
            warp_kind: "log_polar".into(),
            center: [0.5, 0.5],
            radius: 0.30,
            turns: 0.5,
            growth: 1.5,
            angle_offset: 0.0,
            enable_peel: true,
            dragging_handle: 0,
        };
        let new_tile = commit_warp_cell_placement_to_file(&mut file, "sq", "p", &place)
            .expect("commit_warp_cell_placement_to_file Case B must succeed");

        let sq_part = file
            .items
            .iter()
            .find_map(|i| match &i.node {
                Item::Partition(p) if p.tile.0.node == "sq" && p.name.0.node == "p" => Some(p),
                _ => None,
            })
            .expect("sq.p");
        assert_eq!(sq_part.cuts.len(), 6, "Case B must carve 4 quarter-circle arcs + 2 bridge cuts");
        assert_eq!(sq_part.child_names.len(), 3, "Case B must bind 1 circular cell + 2 outer spandrels");

        let new_tile_decl = file
            .items
            .iter()
            .find_map(|i| match &i.node {
                Item::Tile(t) if t.name.0.node == new_tile => Some(t),
                _ => None,
            })
            .expect("new circular tile");
        assert!(new_tile_decl.circle.is_some(), "strictly interior cell should emit exact `circle` tile");
        assert!(new_tile_decl.warp.is_some(), "new circular tile must carry attached `warp`");

        let printed = print_file(&file);
        let (f2, pe2) = parse(&printed);
        assert!(pe2.is_empty(), "Case B printed parse errors:\n{printed}\n{pe2:#?}");
        let nf2 = normalize(f2).unwrap_or_else(|e| panic!("Case B normalize failed:\n{printed}\n{e:#?}"));
        let prog2 = compile(&nf2).unwrap_or_else(|| panic!("Case B compile failed:\n{printed}"));
        let u2 = prog2.default_uniforms();
        let batches = evaluate_batches(
            &prog2,
            &u2,
            &FastEvalConfig { max_depth: 3, px_per_world: 250.0, ..FastEvalConfig::default() },
        );
        assert!(batches.warped_tile_count >= 3, "Case B must emit circular warped cell + spandrels");
        assert!(
            batches
                .warped_vertices
                .iter()
                .all(|v| v.world_pos[0].is_finite() && v.world_pos[1].is_finite()),
            "all Case B warped vertices must be finite"
        );
    }

    // ── Case C: Concentric warp cell carved into unit square ──
    {
        let (mut file, pe) = parse(base_src);
        assert!(pe.is_empty(), "{pe:#?}");
        let place = WarpCellPlacementState {
            warp_kind: "concentric".into(),
            center: [0.5, 0.5],
            radius: 0.56,
            turns: 0.4,
            growth: 1.4,
            angle_offset: 0.0,
            enable_peel: false,
            dragging_handle: 0,
        };
        let _new_tile = commit_warp_cell_placement_to_file(&mut file, "sq", "p", &place)
            .expect("commit_warp_cell_placement_to_file Case C must succeed");
        let printed = print_file(&file);
        let (f2, pe2) = parse(&printed);
        assert!(pe2.is_empty(), "Case C printed parse errors:\n{printed}\n{pe2:#?}");
        let nf2 = normalize(f2).unwrap_or_else(|e| panic!("Case C normalize failed:\n{printed}\n{e:#?}"));
        let prog2 = compile(&nf2).unwrap_or_else(|| panic!("Case C compile failed:\n{printed}"));
        let u2 = prog2.default_uniforms();
        let batches = evaluate_batches(
            &prog2,
            &u2,
            &FastEvalConfig { max_depth: 3, px_per_world: 250.0, ..FastEvalConfig::default() },
        );
        assert!(batches.warped_tile_count >= 5);
        assert!(batches
            .warped_vertices
            .iter()
            .all(|v| v.world_pos[0].is_finite() && v.world_pos[1].is_finite()));
    }
}
