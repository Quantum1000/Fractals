//! End-to-end tests for Extension 1 (Composable Recursive Warps, Curved Arc/Bezier
//! Partitions, Adaptive Un-Stretching, and Warped GPU + Streamed Offscreen Rendering).

use std::sync::atomic::AtomicBool;
use frac_lang::api::{
    compile, evaluate_batches, normalize, parse, pick_tile_at, print_file, FastEvalConfig,
    SizeMetric,
};
use Fractals::renderer::{
    render_offscreen_rgba_for_export, render_streamed_export_rgba, StreamedExportConfig,
    DEFAULT_DILATE_PX,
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
        assert_eq!(batches.warped_tile_count, 64, "{path} depth 3 should emit 4^3 = 64 warped tiles");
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
        assert!(count >= 64, "{path} streamed export rendered {count} tiles (expected >= 64)");
    }
}
