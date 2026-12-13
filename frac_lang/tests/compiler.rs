//! Tests for `frac_lang::compiler`:
//! - Exact equivalence with reference `evaluator::evaluate`
//! - Parallel task splitting and incremental evaluation equivalence
//! - Viewport culling correctness
//! - Ear-clipping triangulation (convex & concave polygons)
//! - WGSL codegen verification

use frac_lang::api::{
    compile, evaluate, evaluate_batches, evaluate_task, expand_seed_tasks, normalize, parse,
    EvalConfig, EvalScratch, EvalViewport, FastEvalConfig, IncrementalEvaluator, RenderBatches,
};
use frac_lang::compiler::triangulate_polygon;
use frac_lang::normalizer::geom;

fn load_and_compile(path: &str) -> (frac_lang::api::NormalizedFile, frac_lang::api::CompiledProgram) {
    let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let (file, pe) = parse(&src);
    assert!(pe.is_empty(), "{path} parse errors: {pe:#?}");
    let nf = normalize(file).unwrap_or_else(|e| panic!("{path} normalize errors: {e:#?}"));
    let prog = compile(&nf).expect("compile pattern");
    (nf, prog)
}

#[test]
fn compiled_vm_matches_reference_evaluator_across_patterns() {
    for (path, depth, expect_gpu_shaded) in [
        ("../patterns/wa.frac", 4, true),
        ("../patterns/sierpinski.frac", 5, true),
        ("../patterns/gold_spiral2.frac", 6, true),
        ("../patterns/gold_spiral.frac", 5, false), // uses legacy List in color_f → CPU fallback
        ("../patterns/bricks2.frac", 5, true),
        ("../patterns/quilt.frac", 5, true),
    ] {
        let (nf, prog) = load_and_compile(path);
        assert_eq!(
            prog.gpu_shade.is_gpu_shaded, expect_gpu_shaded,
            "{path}: unexpected is_gpu_shaded"
        );

        let ref_tree = evaluate(&nf, &EvalConfig { max_depth: depth, rng_seed: 0, min_size: None });
        let uniforms = prog.default_uniforms();
        let batches = evaluate_batches(&prog, &uniforms, &FastEvalConfig {
            max_depth: depth,
            min_size: None,
            viewport: None,
            ..FastEvalConfig::default()
        });

        assert_eq!(
            batches.total_instances(),
            ref_tree.tiles.len(),
            "{path}: instance count mismatch"
        );

        // Verify every instance transform maps its canonical vertices to the
        // exact same world-space polygons (comparing sorted centroids).
        let mut ref_centroids: Vec<[f64; 2]> = ref_tree.tiles.iter()
            .map(|t| geom::centroid(&t.polygon))
            .collect();
        let mut vm_centroids: Vec<[f64; 2]> = Vec::new();
        for (tid, list) in batches.by_tile.iter().enumerate() {
            let canonical = &prog.tiles[tid].canonical;
            for inst in list {
                let t = [
                    inst.xform0[0] as f64, inst.xform0[1] as f64, inst.xform0[2] as f64,
                    inst.xform1[0] as f64, inst.xform1[1] as f64, inst.xform1[2] as f64,
                ];
                let poly: Vec<[f64; 2]> = canonical.iter().map(|&p| geom::apply_transform(&t, p)).collect();
                vm_centroids.push(geom::centroid(&poly));
            }
        }
        // Quantize X for stable tie-breaking when multiple tiles share the same X
        // (within f32 rounding), then assert exact < 1e-4 match on both X and Y.
        let cmp = |a: &[f64; 2], b: &[f64; 2]| {
            let ax = (a[0] * 1e3).round() as i64;
            let bx = (b[0] * 1e3).round() as i64;
            let ay = (a[1] * 1e3).round() as i64;
            let by = (b[1] * 1e3).round() as i64;
            ax.cmp(&bx).then(ay.cmp(&by)).then(a[0].total_cmp(&b[0])).then(a[1].total_cmp(&b[1]))
        };
        ref_centroids.sort_by(cmp);
        vm_centroids.sort_by(cmp);
        for (a, b) in ref_centroids.iter().zip(vm_centroids.iter()) {
            assert!(
                (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4,
                "{path}: centroid mismatch {a:?} vs {b:?}"
            );
        }
    }
}

#[test]
fn parallel_seed_tasks_and_incremental_eval_match_sync() {
    let (_nf, prog) = load_and_compile("../patterns/gold_spiral2.frac");
    let uniforms = prog.default_uniforms();
    let cfg = FastEvalConfig { max_depth: 6, min_size: None, viewport: None, ..FastEvalConfig::default() };

    let sync_batches = evaluate_batches(&prog, &uniforms, &cfg);

    // Parallel seed splitting
    let (tasks, mut par_batches) = expand_seed_tasks(&prog, &uniforms, &cfg, 32);
    assert!(!tasks.is_empty());
    for task in &tasks {
        let mut scratch = EvalScratch::new(prog.local_count);
        let mut local = RenderBatches::new(prog.tiles.len());
        evaluate_task(&prog, &uniforms, &cfg, task, &mut scratch, &mut local);
        par_batches.merge(local);
    }
    assert_eq!(sync_batches.total_instances(), par_batches.total_instances());

    // Incremental budgeted evaluation (tiny budget of 13 nodes per step)
    let mut inc = IncrementalEvaluator::new(&prog);
    let mut steps = 0;
    while !inc.step(&prog, &uniforms, &cfg, 13) {
        steps += 1;
        assert!(steps < 10_000, "incremental evaluator did not terminate");
    }
    assert!(inc.is_done());
    assert_eq!(sync_batches.total_instances(), inc.batches.total_instances());

    // Pre-canceled evaluation returns immediately without emitting tiles.
    let pre_cancel = std::sync::atomic::AtomicBool::new(true);
    let mut c_batches = RenderBatches::new(prog.tiles.len());
    let mut c_scratch = EvalScratch::new(prog.local_count);
    let c_counter = std::sync::atomic::AtomicUsize::new(0);
    for t in &tasks {
        frac_lang::api::evaluate_task_cancelable(
            &prog,
            &uniforms,
            &cfg,
            t,
            &mut c_scratch,
            &mut c_batches,
            &c_counter,
            &pre_cancel,
        );
    }
    assert_eq!(c_batches.total_instances(), 0, "pre-canceled tasks must emit 0 instances");
}

#[test]
fn viewport_culling_prunes_offscreen_subtrees() {
    let (_nf, prog) = load_and_compile("../patterns/sierpinski.frac");
    let uniforms = prog.default_uniforms();

    let full = evaluate_batches(&prog, &uniforms, &FastEvalConfig {
        max_depth: 6,
        min_size: None,
        viewport: None,
        ..FastEvalConfig::default()
    });
    // Top-right 10% corner of the unit square
    let cropped = evaluate_batches(&prog, &uniforms, &FastEvalConfig {
        max_depth: 6,
        min_size: None,
        viewport: Some(EvalViewport { min_x: 0.9, min_y: 0.9, max_x: 1.0, max_y: 1.0 }),
        ..FastEvalConfig::default()
    });

    assert_eq!(full.total_instances(), 4096);
    assert!(
        cropped.total_instances() > 0 && cropped.total_instances() < 256,
        "expected viewport culling to prune >90% of tiles, got {}",
        cropped.total_instances()
    );
}

#[test]
fn ear_clipping_triangulates_concave_polygon_accurately() {
    // Non-convex L-shaped polygon of area 3.0 (2x2 minus 1x1 top-right cutout)
    let l_shape = [
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [0.0, 2.0],
    ];
    let (verts, idx) = triangulate_polygon(&l_shape);
    assert_eq!(verts.len(), 6);
    assert_eq!(idx.len(), 4 * 3); // 6-gon → 4 triangles

    let tri_area_sum: f64 = idx.chunks_exact(3)
        .map(|tri| {
            let a = l_shape[tri[0] as usize];
            let b = l_shape[tri[1] as usize];
            let c = l_shape[tri[2] as usize];
            ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() * 0.5
        })
        .sum();
    assert!((tri_area_sum - 3.0).abs() < 1e-9, "triangulated area = {tri_area_sum}");
}

#[test]
fn local_uv_shader_emits_fragment_shade_wgsl() {
    let src = r#"
tile quad { sides 4 canonical (0, 0) (1, 0) (1, 1) (0, 1) }
partition quad.split {
    edge a = (0.5, 0) edge b = (0.5, 1)
    cut a -- b
}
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
    let (file, pe) = parse(src);
    assert!(pe.is_empty());
    let nf = normalize(file).unwrap();
    let prog = compile(&nf).unwrap();
    assert!(prog.gpu_shade.is_gpu_shaded);
    assert!(prog.gpu_shade.uses_local);
    assert_eq!(prog.gpu_shade.used_channel_vec4s, 0);
    assert!(prog.gpu_shade.wgsl.contains("smoothstep"));
    assert!(prog.gpu_shade.wgsl.contains("eval_shade(in.local_uv"));
    assert_eq!(prog.gpu_shade.uniform_bindings.len(), 1);

    // When a per-pixel `local` shader also reads leaf state, only the used channels are emitted with `@interpolate(flat)`.
    let src_with_state = r#"
tile quad { sides 4 canonical (0, 0) (1, 0) (1, 1) (0, 1) }
partition quad.split {
    edge a = (0.5, 0) edge b = (0.5, 1)
    cut a -- b
}
pattern {
    root quad
    state { tint = 0.5 }
    shade { rgba(tint, local.x, local.y, 1.0) }
    rule quad -> quad.split {
        child 0 { tint = tint * 0.8 }
    }
}
"#;
    let (file2, pe2) = parse(src_with_state);
    assert!(pe2.is_empty());
    let prog2 = compile(&normalize(file2).unwrap()).unwrap();
    assert!(prog2.gpu_shade.uses_local);
    assert_eq!(prog2.gpu_shade.used_channel_vec4s, 1);
    assert!(prog2.gpu_shade.wgsl.contains("@interpolate(flat) ch0"));
    assert!(!prog2.gpu_shade.wgsl.contains("@location(4) ch1"));
}

#[test]
fn size_cutoff_min_thickness_handles_sheared_gold_spiral2_slivers() {
    let (_nf, prog) = load_and_compile("../patterns/gold_spiral2.frac");
    let uniforms = prog.default_uniforms();

    // Equivalent to 2.0 px min_size on an ~800px viewport (world span 1.618 → ppw ≈ 500).
    let cfg = FastEvalConfig {
        max_depth: 24,
        min_size: Some(2.0 / 500.0),
        ..FastEvalConfig::default()
    };
    let batches = evaluate_batches(&prog, &uniforms, &cfg);
    assert!(
        !batches.truncated,
        "MinThickness size cutoff should terminate well before the instance cap (got {})",
        batches.total_instances()
    );
    assert!(
        batches.total_instances() > 100 && batches.total_instances() < 200_000,
        "expected bounded tile count for gold_spiral2 at 2px min thickness, got {}",
        batches.total_instances()
    );
}

#[test]
fn concave_l_tromino_chair_tiling_end_to_end() {
    // Classic 4-child chair tiling of a concave 6-vertex L-tromino.
    let src = r#"
tile L {
    sides 6
    canonical (0, 0) (2, 0) (2, 1) (1, 1) (1, 2) (0, 2)
}

partition L.chair {
    edge b = (1, 0)
    edge l = (0, 1)
    edge c3 = (1.5, 1.0)
    edge c4 = (1.0, 1.5)
    interior c0 = (0.5, 0.5)
    interior c1 = (1.0, 0.5)
    interior c2 = (1.5, 0.5)
    interior c5 = (0.5, 1.5)
    interior c6 = (0.5, 1.0)
    cut b -- c1
    cut l -- c6
    cut c0 -- c1
    cut c1 -- c2
    cut c2 -- c3
    cut c4 -- c5
    cut c5 -- c6
    cut c6 -- c0
}

pattern {
    root L
    shade {
        rgb(pos.x * 0.5, pos.y * 0.5, 0.25)
    }
    rule L -> L.chair {}
}
"#;
    let (file, pe) = parse(src);
    assert!(pe.is_empty(), "parse errors: {pe:?}");
    let nf = normalize(file).expect("concave chair tiling should normalize");
    assert_eq!(nf.partitions[&("L".into(), "chair".into())].children.len(), 4);

    let prog = compile(&nf).expect("should compile");
    let tile = &prog.tiles[prog.root_tile as usize];

    // Interior point must lie strictly inside the L-tromino (not on the reflex corner (1, 1)).
    let d = frac_lang::normalizer::geom::signed_distance_to_polygon(
        tile.canonical_centroid,
        &tile.canonical,
    );
    assert!(d > 0.5, "canonical_centroid {:?} should be strictly inside (d={d})", tile.canonical_centroid);

    // MinThickness width should reflect inscribed diameter (~1.172), not outer 2.0 width.
    let expected_w = 2.0 * (2.0 - std::f64::consts::SQRT_2);
    assert!(
        (tile.canonical_min_width - expected_w).abs() < 1e-2,
        "canonical_min_width = {}, expected ~{expected_w}",
        tile.canonical_min_width
    );

    let uniforms = prog.default_uniforms();
    let cfg = FastEvalConfig { max_depth: 2, ..Default::default() };
    let batches = evaluate_batches(&prog, &uniforms, &cfg);
    assert_eq!(batches.total_instances(), 16);

    // Picking inside the L-tromino succeeds; picking inside the concave notch returns None.
    assert!(frac_lang::api::pick_tile_at(&prog, &uniforms, &cfg, [0.25, 0.25]).is_some());
    assert!(frac_lang::api::pick_tile_at(&prog, &uniforms, &cfg, [1.5, 1.5]).is_none());

    // Legacy tree evaluator and compiled VM should agree on pos-based shading for concave tiles.
    let tree = evaluate(&nf, &EvalConfig { max_depth: 2, min_size: None, rng_seed: 0 });
    assert_eq!(tree.tiles.len(), 16);
    for (tree_tile, inst) in tree.tiles.iter().zip(batches.by_tile[0].iter()) {
        for c in 0..3 {
            assert!(
                (tree_tile.color[c] as f32 - inst.channels[c]).abs() < 1e-4,
                "color mismatch on channel {c}: tree={:?} vs vm={:?}",
                tree_tile.color,
                &inst.channels[..4]
            );
        }
    }
}

#[test]
fn concave_thin_arm_min_thickness_cutoff_stops_early() {
    // 2x2 outer L-shape with very thin 0.1-wide arms (outer width = 2.0, inscribed diameter ≈ 0.117).
    let src = r#"
tile thinL {
    sides 6
    canonical (0, 0) (2, 0) (2, 0.1) (0.1, 0.1) (0.1, 2) (0, 2)
}
partition thinL.split {
    edge a = (0.1, 0)
    cut a -- v3
}
tile rect {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}
partition rect.split {
    edge a = (0.5, 0)
    edge b = (0.5, 1)
    cut a -- b
}
pattern {
    root thinL
    shade { rgb(0.2, 0.5, 0.8) }
    rule thinL -> thinL.split {}
    rule rect -> rect.split {}
}
"#;
    let (file, pe) = parse(src);
    assert!(pe.is_empty(), "parse errors: {pe:?}");
    let nf = normalize(file).expect("should normalize");
    let prog = compile(&nf).expect("should compile");
    let tile = &prog.tiles[prog.root_tile as usize];

    assert!(
        tile.canonical_min_width < 0.13 && tile.canonical_min_width > 0.10,
        "expected thin-arm canonical_min_width ≈ 0.117, got {}",
        tile.canonical_min_width
    );

    // With min_size = 0.2 (> 0.117 arm thickness, << 2.0 outer width), subdivision stops at depth 0.
    let cfg = FastEvalConfig {
        max_depth: 5,
        min_size: Some(0.2),
        size_metric: frac_lang::api::SizeMetric::MinThickness,
        ..Default::default()
    };
    let batches = evaluate_batches(&prog, &prog.default_uniforms(), &cfg);
    assert_eq!(batches.total_instances(), 1);
}

#[test]
fn slot_order_matches_reference_parallel_incremental_and_picking() {
    for path in ["../patterns/bricks2.frac", "../patterns/quilt.frac"] {
        let (nf, prog) = load_and_compile(path);
        let depth = 5u32;
        let size = 1usize << depth;
        let uniforms = prog.default_uniforms();
        let cfg = FastEvalConfig {
            max_depth: depth,
            min_size: None,
            viewport: None,
            ..FastEvalConfig::default()
        };

        let ref_tree = evaluate(&nf, &EvalConfig { max_depth: depth, rng_seed: 0, min_size: None });
        let sync_b = evaluate_batches(&prog, &uniforms, &cfg);

        // Parallel seed splitting
        let (tasks, mut par_b) = expand_seed_tasks(&prog, &uniforms, &cfg, 16);
        for task in &tasks {
            let mut scratch = EvalScratch::new(prog.local_count);
            let mut local = RenderBatches::new(prog.tiles.len());
            evaluate_task(&prog, &uniforms, &cfg, task, &mut scratch, &mut local);
            par_b.merge(local);
        }

        // Incremental evaluation
        let mut inc = IncrementalEvaluator::new(&prog);
        while !inc.step(&prog, &uniforms, &cfg, 17) {}

        let grid_from_ref = |tree: &frac_lang::api::RenderTree| -> Vec<[f64; 3]> {
            let mut g = vec![[-1.0; 3]; size * size];
            for t in &tree.tiles {
                let c = geom::centroid(&t.polygon);
                let ix = (c[0] * size as f64).floor() as usize;
                let iy = (c[1] * size as f64).floor() as usize;
                g[iy * size + ix] = [t.color[0], t.color[1], t.color[2]];
            }
            g
        };

        let grid_from_batches = |batches: &RenderBatches| -> Vec<[f64; 3]> {
            let mut g = vec![[-1.0; 3]; size * size];
            let canonical = &prog.tiles[0].canonical;
            // Find leaf channel float offsets for r, g, b
            let ch_off = |slot_name: &str| -> usize {
                let sid = prog.slots.iter().find(|s| s.path == slot_name).unwrap().id;
                prog.gpu_shade.leaf_bindings.iter().find(|lb| lb.slot_id == sid).unwrap().float_offset
            };
            let ro = ch_off("r");
            let go = ch_off("g");
            let bo = ch_off("b");
            for inst in &batches.by_tile[0] {
                let t = [
                    inst.xform0[0] as f64, inst.xform0[1] as f64, inst.xform0[2] as f64,
                    inst.xform1[0] as f64, inst.xform1[1] as f64, inst.xform1[2] as f64,
                ];
                let poly: Vec<[f64; 2]> = canonical.iter().map(|&p| geom::apply_transform(&t, p)).collect();
                let c = geom::centroid(&poly);
                let ix = (c[0] * size as f64).floor() as usize;
                let iy = (c[1] * size as f64).floor() as usize;
                g[iy * size + ix] = [
                    inst.channels[ro] as f64,
                    inst.channels[go] as f64,
                    inst.channels[bo] as f64,
                ];
            }
            g
        };

        let ref_g = grid_from_ref(&ref_tree);
        let sync_g = grid_from_batches(&sync_b);
        let par_g = grid_from_batches(&par_b);
        let inc_g = grid_from_batches(&inc.batches);

        for i in 0..(size * size) {
            for ch in 0..3 {
                assert!(
                    (ref_g[i][ch] - sync_g[i][ch]).abs() < 1e-4,
                    "{path} cell {i} ch {ch}: ref={} sync={}",
                    ref_g[i][ch], sync_g[i][ch]
                );
                assert!(
                    (ref_g[i][ch] - par_g[i][ch]).abs() < 1e-4,
                    "{path} cell {i} ch {ch}: ref={} par={}",
                    ref_g[i][ch], par_g[i][ch]
                );
                assert!(
                    (ref_g[i][ch] - inc_g[i][ch]).abs() < 1e-4,
                    "{path} cell {i} ch {ch}: ref={} inc={}",
                    ref_g[i][ch], inc_g[i][ch]
                );
            }
        }

        // Spot-check `pick_tile_at` matches reference RGB at several coordinates.
        for (ix, iy) in [(0, 0), (3, 17), (15, 29), (31, 31), (12, 7)] {
            let pt = [(ix as f64 + 0.5) / size as f64, (iy as f64 + 0.5) / size as f64];
            let picked = frac_lang::api::pick_tile_at(&prog, &uniforms, &cfg, pt)
                .unwrap_or_else(|| panic!("{path}: pick_tile_at missed {pt:?}"));
            let expected = ref_g[iy * size + ix];
            for ch in 0..3 {
                assert!(
                    (picked.rgba[ch] - expected[ch]).abs() < 1e-4,
                    "{path} pick ({ix},{iy}) ch {ch}: picked={} expected={}",
                    picked.rgba[ch], expected[ch]
                );
            }
        }
    }
}

#[test]
fn slot_order_tile_and_class_source_order_semantics() {
    // Partition with 4 quads: two tagged `a` (child 0, child 1) and two tagged `b` (child 2, child 3).
    // Both `a` and `b` are unit squares so they share the same affine class.
    // Tile-first `slot_order a = perm [1, 0]` claims `a` and swaps slots 0 <-> 1;
    // then `slot_order a.class = perm [1, 0]` only targets unclaimed `b` slots (2 <-> 3).
    let src = r#"
tile a { sides 4 canonical (0, 0) (1, 0) (1, 1) (0, 1) }
tile b { sides 4 canonical (0, 0) (1, 0) (1, 1) (0, 1) }

partition a.split {
    edge m_s = (0.5, 0.0)
    edge m_e = (1.0, 0.5)
    edge m_n = (0.5, 1.0)
    edge m_w = (0.0, 0.5)
    interior center = (0.5, 0.5)
    cut center -- m_s
    cut center -- m_e
    cut center -- m_n
    cut center -- m_w
    child 0 = c0 : a
    child 1 = c1 : a
    child 2 = c2 : b
    child 3 = c3 : b
}

partition b.split {
    edge m_s = (0.5, 0.0)
    edge m_n = (0.5, 1.0)
    cut m_s -- m_n
}

pattern {
    root a
    state { v = 0.0 }
    color (v, 0.0, 0.0, 1.0)
    rule a -> a.split {
        slot_order a = perm [1, 0]
        slot_order a.class = perm [1, 0]
        child c0 { v = 0.1 }
        child c1 { v = 0.2 }
        child c2 { v = 0.3 }
        child c3 { v = 0.4 }
    }
}
"#;
    let (file, pe) = parse(src);
    assert!(pe.is_empty(), "parse errors: {pe:?}");
    let nf = normalize(file).expect("normalize");
    let prog = compile(&nf).expect("compile");
    let uniforms = prog.default_uniforms();

    let ref_tree = evaluate(&nf, &EvalConfig { max_depth: 1, rng_seed: 0, min_size: None });
    let batches = evaluate_batches(&prog, &uniforms, &FastEvalConfig { max_depth: 1, ..Default::default() });
    assert_eq!(ref_tree.tiles.len(), 4);
    assert_eq!(batches.total_instances(), 4);

    // Expected slot placements:
    // slot 0 (0.25, 0.25) <- c1 (v=0.2)
    // slot 1 (0.25, 0.75) <- c0 (v=0.1)
    // slot 2 (0.75, 0.25) <- c3 (v=0.4)
    // slot 3 (0.75, 0.75) <- c2 (v=0.3)
    for (pt, expected_v) in [
        ([0.25, 0.25], 0.2),
        ([0.25, 0.75], 0.1),
        ([0.75, 0.25], 0.4),
        ([0.75, 0.75], 0.3),
    ] {
        let ref_tile = ref_tree.tiles.iter().find(|t| {
            let c = geom::centroid(&t.polygon);
            (c[0] - pt[0]).abs() < 1e-4 && (c[1] - pt[1]).abs() < 1e-4
        }).expect("ref tile at slot");
        assert!((ref_tile.color[0] - expected_v).abs() < 1e-6, "ref at {pt:?}: got {} expected {expected_v}", ref_tile.color[0]);

        let picked = frac_lang::api::pick_tile_at(&prog, &uniforms, &FastEvalConfig { max_depth: 1, ..Default::default() }, pt)
            .expect("picked tile at slot");
        assert!((picked.rgba[0] - expected_v).abs() < 1e-6, "vm pick at {pt:?}: got {} expected {expected_v}", picked.rgba[0]);
    }
}
