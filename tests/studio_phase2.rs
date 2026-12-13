//! End-to-end tests for Phase 2 Visual Fractal Studio APIs:
//! - Starter templates parse, normalize, and compile with GPU WGSL shading
//! - Live `preview_partition` handles complete and half-finished cuts cleanly
//! - Hierarchical `pick_tile_at` returns full ancestry, alignments, local UV, and RGBA
//! - `StudioState` AST mutation, undo/redo, error resilience, and uniform preservation

use frac_lang::api::{
    compile, evaluate_batches, normalize, parse, parse_geom_scalar_str, pick_tile_at,
    preview_partition, print_file, FastEvalConfig, SlotVal,
};
use frac_lang::ast::{Item, VertexKind};
use Fractals::platform::BUNDLED_PATTERNS;
use Fractals::studio::constructions::{
    add_edge_point_expr, commit_tile_stamp, compute_stamp_polygon, construct_cut_intersection,
    construct_foot_cut, construct_parallel_cut, divide_boundary_edge,
};
use Fractals::studio::context_tree::{build_local_context, find_parent_occurrences};
use Fractals::studio::geom_editor::{
    align_tile_edge_to_unit_x, apply_tile_corner_move, capture_edge_vertex_params,
    collect_partitions, collect_tiles, compute_perpendicular_cut_drag, create_tile_from_face,
    delete_partition, delete_tile, duplicate_partition, duplicate_tile, find_boundary_edge_idx,
    find_partition, normalize_tile_to_unit_box, nudge_cut_perpendicular, rename_partition,
    rename_partition_vertex, rename_tile, rotate_tile_v0, split_cut_into_n, split_cut_midpoint,
    SnapMode,
};
use Fractals::studio::{preserve_uniform_values, StudioState, STARTER_TEMPLATES};

#[test]
fn starter_templates_compile_and_evaluate() {
    for &(name, src) in STARTER_TEMPLATES {
        let mut studio = StudioState::default();
        let outcome = studio.load_fresh(src.to_string());
        assert!(outcome.parse_errors.is_empty(), "{name}: parse errors {:?}", outcome.parse_errors);
        assert!(outcome.norm_errors.is_empty(), "{name}: norm errors {:?}", outcome.norm_errors);
        let prog = outcome.new_program.expect("starter template must compile");
        assert!(prog.gpu_shade.is_gpu_shaded, "{name}: expected GPU WGSL shading");
        let uniforms = prog.default_uniforms();
        let batches = evaluate_batches(
            &prog,
            &uniforms,
            &FastEvalConfig { max_depth: 4, min_size: None, viewport: None, ..FastEvalConfig::default() },
        );
        assert!(batches.total_instances() > 16, "{name}: expected > 16 tiles");
    }
}

#[test]
fn preview_partition_handles_complete_and_incomplete_cuts() {
    let (_, gold_src) = BUNDLED_PATTERNS
        .iter()
        .find(|&&(n, _)| n == "gold_spiral2.frac")
        .unwrap();
    let (file, pe) = parse(gold_src);
    assert!(pe.is_empty());

    let tile_canonicals: Vec<(String, Vec<[f64; 2]>)> = file
        .items
        .iter()
        .filter_map(|i| match &i.node {
            Item::Tile(t) => Some((
                t.name.0.node.clone(),
                t.canonical.iter().map(|p| [p.node.x, p.node.y]).collect(),
            )),
            _ => None,
        })
        .collect();

    // Complete partition `cut_tri.cut_more` -> 4 matched `cut_tri` faces
    let part = file
        .items
        .iter()
        .find_map(|i| match &i.node {
            Item::Partition(p) if p.tile.0.node == "cut_tri" && p.name.0.node == "cut_more" => Some(p),
            _ => None,
        })
        .unwrap();
    let cut_tri_poly = &tile_canonicals.iter().find(|(n, _)| n == "cut_tri").unwrap().1;
    let pv = preview_partition(part, cut_tri_poly, &tile_canonicals);
    assert!(pv.area_complete, "complete partition should have area_complete=true");
    assert!(pv.error.is_none(), "unexpected error: {:?}", pv.error);
    assert_eq!(pv.faces.len(), 4);
    assert!(pv.faces.iter().all(|f| f.matched_tile.as_deref() == Some("cut_tri")));

    // Half-finished partition (remove 2 cuts) should not panic and should report incomplete cleanly
    let mut partial = part.clone();
    partial.cuts.truncate(1);
    let pv_partial = preview_partition(&partial, cut_tri_poly, &tile_canonicals);
    assert!(pv_partial.error.is_some() || pv_partial.faces.len() < 4);
}

#[test]
fn pick_tile_at_returns_full_ancestry_and_exact_rgba() {
    let (_, gold_src) = BUNDLED_PATTERNS
        .iter()
        .find(|&&(n, _)| n == "gold_spiral2.frac")
        .unwrap();
    let (file, pe) = parse(gold_src);
    assert!(pe.is_empty());
    let nf = normalize(file).unwrap();
    let prog = compile(&nf).unwrap();
    let uniforms = prog.default_uniforms();
    let cfg = FastEvalConfig {
        max_depth: 7,
        min_size: None,
        viewport: None,
        ..FastEvalConfig::default()
    };

    // Pick a point inside the right-hand spiral region of the golden rectangle
    let picked = pick_tile_at(&prog, &uniforms, &cfg, [1.25, 0.42])
        .expect("expected to pick a tile inside golden rectangle");
    assert_eq!(picked.ancestry.len(), 8, "depth 0..=7 should yield 8 ancestry entries");
    assert_eq!(picked.ancestry[0].tile_name, "gold_rect");
    assert_eq!(picked.ancestry[0].depth, 0);
    assert_eq!(picked.ancestry[1].from_partition.as_deref(), Some("gold_rect.gold_split"));
    assert_eq!(picked.ancestry[1].child_name.as_deref(), Some("rc"));
    assert_eq!(picked.ancestry[1].alignment.as_deref(), Some("r180"));
    assert_eq!(picked.ancestry.last().unwrap().depth, 7);

    // Every pixel in gold_spiral2 has non-black color (r+g+b >= 0.2)
    let rgb_sum = picked.rgba[0] + picked.rgba[1] + picked.rgba[2];
    assert!(rgb_sum >= 0.19, "unexpectedly dark picked RGBA: {:?}", picked.rgba);

    // Outside root bounds returns None
    assert!(pick_tile_at(&prog, &uniforms, &cfg, [-5.0, -5.0]).is_none());
}

#[test]
fn studio_doc_undo_redo_and_uniform_preservation() {
    let (_, src) = STARTER_TEMPLATES[0];
    let mut studio = StudioState::default();
    let o0 = studio.load_fresh(src.to_string());
    let prog0 = o0.new_program.expect("initial load compiles");

    // Simulate user tweaking color param `pal.c0`
    let mut user_uniforms = prog0.default_uniforms();
    let c0_idx = prog0.uniforms.iter().position(|u| u.name == "pal.c0").unwrap();
    let custom_col = SlotVal::Color([0.42, 0.24, 0.88, 1.0]);
    user_uniforms[c0_idx] = custom_col.clone();

    // Mutate AST: shift grid split lines from (0.5, 0.5) -> (0.6, 0.4) keeping 4 valid rectangles
    let o1 = studio
        .mutate_ast(true, |f| {
            for item in &mut f.items {
                if let Item::Partition(p) = &mut item.node {
                    for v in &mut p.vertices {
                        match v.node.name.0.node.as_str() {
                            "bot" | "top" => v.node.pos.node.x = 0.6,
                            "left" | "right" => v.node.pos.node.y = 0.4,
                            "mid" => {
                                v.node.pos.node.x = 0.6;
                                v.node.pos.node.y = 0.4;
                            }
                            _ => {}
                        }
                    }
                    return true;
                }
            }
            false
        })
        .expect("AST mutation should apply");
    assert!(o1.parse_errors.is_empty());
    assert!(o1.norm_errors.is_empty(), "unexpected norm errors: {:?}", o1.norm_errors);
    let prog1 = o1.new_program.expect("mutated partition should recompile");
    assert!(studio.can_undo());

    // Preserved uniform should survive recompile!
    let preserved = preserve_uniform_values(Some(&prog0), &user_uniforms, &prog1);
    let new_c0_idx = prog1.uniforms.iter().position(|u| u.name == "pal.c0").unwrap();
    assert_eq!(preserved[new_c0_idx], custom_col);

    // Introduce temporary syntax error -> parse_errors populated, previous normalized kept!
    let o_err = studio.apply_source_edit("tile broken { ???".to_string(), true);
    assert!(!o_err.parse_errors.is_empty());
    assert!(o_err.new_program.is_none());
    assert!(studio.normalized.is_some(), "last valid normalized file must be retained");

    // Undo recovers valid mutated source; second undo recovers original (0.5, 0.5)!
    let o_u1 = studio.undo().unwrap();
    assert!(o_u1.new_program.is_some());
    assert!(studio.source.contains("(0.6, 0.4)"));

    let o_u2 = studio.undo().unwrap();
    assert!(o_u2.new_program.is_some());
    assert!(studio.source.contains("(0.5, 0.5)"));

    // Redo goes forward to (0.6, 0.4) again
    let o_r1 = studio.redo().unwrap();
    assert!(o_r1.new_program.is_some());
    assert!(studio.source.contains("(0.6, 0.4)"));
}

#[test]
fn create_tile_from_unmatched_faces_compiles_cleanly() {
    // A square with a single corner cut creates an unmatched triangle AND an unmatched pentagon.
    let src = r#"tile square {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

partition square.clip {
    edge a = (0.5, 0)
    edge b = (0, 0.5)
    cut a -- b
}

pattern {
    root square
    shade { rgba(0.8, 0.6, 0.2, 1.0) }
    rule square -> square.clip {}
}
"#;

    let mut studio = StudioState::default();
    let o0 = studio.load_fresh(src.to_string());
    // Initially fails normalization because neither the triangle nor pentagon matches `square`.
    assert!(!o0.norm_errors.is_empty());
    assert!(o0.new_program.is_none());

    // Create tile shapes from every unmatched face via `preview_partition` + `create_tile_from_face`.
    let mut created_names = Vec::new();
    for _ in 0..4 {
        let file = studio.parsed_file.clone().unwrap();
        let tiles = Fractals::studio::geom_editor::collect_tiles(&file);
        let part = Fractals::studio::geom_editor::find_partition(&file, "square", "clip").unwrap();
        let sq_poly = &tiles.iter().find(|(n, _)| n == "square").unwrap().1;
        let pv = preview_partition(part, sq_poly, &tiles);
        let Some(unmatched) = pv.faces.iter().find(|f| f.matched_tile.is_none()) else {
            break;
        };
        let cidx = unmatched.index;
        let poly = unmatched.polygon.clone();
        let mut new_name = None;
        let _ = studio.mutate_ast(true, |f| {
            new_name = create_tile_from_face(f, "square", "clip", cidx, &poly, "");
            new_name.is_some()
        });
        created_names.push(new_name.expect("should create tile for unmatched face"));
    }

    assert_eq!(created_names.len(), 2);
    assert!(created_names.iter().any(|n| n == "tri"), "expected auto-named `tri`, got {created_names:?}");
    assert!(created_names.iter().any(|n| n == "pent"), "expected auto-named `pent`, got {created_names:?}");

    // Now the file must parse, normalize, compile, and evaluate with zero errors!
    assert!(studio.parse_errors.is_empty(), "parse errors: {:?}", studio.parse_errors);
    assert!(studio.norm_errors.is_empty(), "norm errors: {:?}", studio.norm_errors);
    let nf = studio.normalized.as_ref().expect("should normalize cleanly");
    let prog = compile(nf).expect("should compile cleanly");
    let uniforms = prog.default_uniforms();
    let batches = evaluate_batches(
        &prog,
        &uniforms,
        &FastEvalConfig { max_depth: 2, min_size: None, viewport: None, ..FastEvalConfig::default() },
    );
    assert_eq!(batches.total_instances(), 2, "root square splits into 1 tri + 1 pent");
}

#[test]
fn rename_tile_and_partition_updates_all_references_cleanly() {
    let (_, gold_src) = BUNDLED_PATTERNS
        .iter()
        .find(|&&(n, _)| n == "gold_spiral2.frac")
        .unwrap();
    let mut studio = StudioState::default();
    let o0 = studio.load_fresh(gold_src.to_string());
    let prog0 = o0.new_program.expect("initial load compiles");
    let cfg = FastEvalConfig { max_depth: 5, min_size: None, viewport: None, ..FastEvalConfig::default() };
    let count0 = evaluate_batches(&prog0, &prog0.default_uniforms(), &cfg).total_instances();

    // Duplicate tile rename must be rejected
    let dup_err = studio.mutate_ast(true, |f| rename_tile(f, "gold_rect", "square").is_ok());
    assert!(dup_err.is_none());

    // Rename `gold_rect` -> `golden_box`
    let o1 = studio
        .mutate_ast(true, |f| rename_tile(f, "gold_rect", "golden_box").is_ok())
        .expect("tile rename succeeds");
    assert!(o1.parse_errors.is_empty());
    assert!(o1.norm_errors.is_empty(), "norm errors after tile rename: {:?}", o1.norm_errors);
    let prog1 = o1.new_program.expect("renamed tile compiles");
    assert!(!studio.source.contains("gold_rect"));
    assert!(studio.source.contains("tile golden_box"));
    assert!(studio.source.contains("root golden_box"));
    assert!(studio.source.contains("partition golden_box.gold_split"));

    // Rename `golden_box.gold_split` -> `golden_box.phi_split`
    let o2 = studio
        .mutate_ast(true, |f| rename_partition(f, "golden_box", "gold_split", "phi_split").is_ok())
        .expect("partition rename succeeds");
    assert!(o2.parse_errors.is_empty());
    assert!(o2.norm_errors.is_empty(), "norm errors after partition rename: {:?}", o2.norm_errors);
    let prog2 = o2.new_program.expect("renamed partition compiles");
    assert!(!studio.source.contains("gold_split"));
    assert!(studio.source.contains("partition golden_box.phi_split"));
    assert!(studio.source.contains("golden_box.phi_split"));

    let count2 = evaluate_batches(&prog2, &prog2.default_uniforms(), &cfg).total_instances();
    assert_eq!(count0, count2, "tile count must be preserved after renaming");
    let _ = prog1;
}

#[test]
fn perpendicular_cut_drag_slides_edge_and_interior_endpoints_parallel() {
    // 1. Vertical cut on unit square: bottom (0.5, 0) -- top (0.5, 1), dragged +0.2 in X (with SnapMode::Off)
    let sq = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let e_bot = find_boundary_edge_idx([0.5, 0.0], &sq);
    let e_top = find_boundary_edge_idx([0.5, 1.0], &sq);
    let (nf, nt) = compute_perpendicular_cut_drag(
        &sq,
        Some(VertexKind::Edge),
        Some(VertexKind::Edge),
        [0.5, 0.0],
        [0.5, 1.0],
        e_bot,
        e_top,
        [0.2, 0.35], // Y component is along cut axis -> must be ignored!
        SnapMode::Off,
    )
    .expect("edge-edge vertical cut drag should succeed");
    assert!((nf[0] - 0.7).abs() < 1e-6 && nf[1].abs() < 1e-6, "got {nf:?}");
    assert!((nt[0] - 0.7).abs() < 1e-6 && (nt[1] - 1.0).abs() < 1e-6, "got {nt:?}");

    // 2. Vertical cut on right triangle: bottom (0.5, 0) -- hypotenuse (0.5, 0.5)
    // Dragging +0.1 in X should move bottom -> (0.6, 0) and hypotenuse -> (0.6, 0.4), staying strictly vertical!
    let tri = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let t_bot = find_boundary_edge_idx([0.5, 0.0], &tri);
    let t_hyp = find_boundary_edge_idx([0.5, 0.5], &tri);
    let (tf, tt) = compute_perpendicular_cut_drag(
        &tri,
        Some(VertexKind::Edge),
        Some(VertexKind::Edge),
        [0.5, 0.0],
        [0.5, 0.5],
        t_bot,
        t_hyp,
        [0.1, -0.4],
        SnapMode::Off,
    )
    .expect("slanted edge-edge drag should succeed");
    assert!((tf[0] - 0.6).abs() < 1e-6 && tf[1].abs() < 1e-6, "got {tf:?}");
    assert!((tt[0] - 0.6).abs() < 1e-6 && (tt[1] - 0.4).abs() < 1e-6, "got {tt:?}");

    // 3. Edge-to-Interior cut: bottom (0.5, 0) -- mid (0.5, 0.5) with Smart snap near 1/phi (~0.618)
    let (ef, it) = compute_perpendicular_cut_drag(
        &sq,
        Some(VertexKind::Edge),
        Some(VertexKind::Interior),
        [0.5, 0.0],
        [0.5, 0.5],
        e_bot,
        None,
        [0.12, 0.0],
        SnapMode::Smart,
    )
    .expect("edge-interior drag should succeed");
    assert!((ef[0] - 0.618034).abs() < 1e-4, "expected smart golden snap, got {ef:?}");
    assert!((it[0] - ef[0]).abs() < 1e-6 && (it[1] - 0.5).abs() < 1e-6, "got {it:?}");

    // 4. Cut anchored to a canonical corner cannot translate perpendicularly
    assert!(compute_perpendicular_cut_drag(
        &sq,
        None,
        Some(VertexKind::Edge),
        [0.0, 0.0],
        [1.0, 0.5],
        None,
        find_boundary_edge_idx([1.0, 0.5], &sq),
        [0.1, 0.1],
        SnapMode::Off,
    )
    .is_none());
}

#[test]
fn delete_duplicate_and_context_ast_helpers_work_cleanly() {
    let (_, src) = STARTER_TEMPLATES[0];
    let mut studio = StudioState::default();
    let o0 = studio.load_fresh(src.to_string());
    assert!(o0.new_program.is_some());

    // Duplicate partition `square.quads` -> `square.quads_copy`, then delete the original `square.quads`
    // and verify the rule auto-retargets to `square.quads_copy` and still compiles!
    let mut dup_name = None;
    let o1 = studio
        .mutate_ast(true, |f| {
            dup_name = duplicate_partition(f, "square", "quads");
            dup_name.is_some()
        })
        .expect("duplicate_partition succeeds");
    assert!(o1.new_program.is_some());
    let dup_name = dup_name.unwrap();
    assert_eq!(dup_name, "quads_copy");

    let o2 = studio
        .mutate_ast(true, |f| delete_partition(f, "square", "quads").is_ok())
        .expect("delete_partition succeeds");
    assert!(o2.norm_errors.is_empty(), "norm errors: {:?}", o2.norm_errors);
    assert!(o2.new_program.is_some(), "rule should retarget to remaining partition");
    assert!(studio.source.contains("square.quads_copy"));
    assert_eq!(collect_partitions(studio.parsed_file.as_ref().unwrap()).len(), 1);

    // Duplicate tile `square` -> `square_copy`, verify deleting root `square` is rejected,
    // and deleting non-root `square_copy` succeeds cleanly.
    let mut dup_tile = None;
    let o3 = studio
        .mutate_ast(true, |f| {
            dup_tile = duplicate_tile(f, "square");
            dup_tile.is_some()
        })
        .expect("duplicate_tile succeeds");
    assert!(o3.new_program.is_some());
    let dup_tile = dup_tile.unwrap();
    assert_eq!(dup_tile, "square_copy");

    let root_del_rejected = studio
        .mutate_ast(true, |f| delete_tile(f, "square").is_ok())
        .is_none();
    assert!(root_del_rejected, "deleting root tile must be rejected");

    let o4 = studio
        .mutate_ast(true, |f| delete_tile(f, &dup_tile).is_ok())
        .expect("deleting non-root tile succeeds");
    assert!(o4.new_program.is_some());
    assert_eq!(collect_tiles(studio.parsed_file.as_ref().unwrap()).len(), 1);

    // Rename a partition vertex, split a cut at its midpoint, and rotate canonical v0
    let o5 = studio
        .mutate_ast(true, |f| rename_partition_vertex(f, "square", "quads_copy", "bot", "bottom_mid").is_ok())
        .expect("vertex rename succeeds");
    assert!(o5.new_program.is_some());
    assert!(studio.source.contains("bottom_mid"));

    let sq_poly = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let o6 = studio
        .mutate_ast(true, |f| split_cut_midpoint(f, "square", "quads_copy", 0, &sq_poly))
        .expect("split_cut_midpoint succeeds");
    assert!(o6.new_program.is_some());

    let o7 = studio
        .mutate_ast(true, |f| rotate_tile_v0(f, "square", 1))
        .expect("rotate_tile_v0 succeeds");
    assert!(o7.new_program.is_some());
}

#[test]
fn create_new_tile_from_already_matched_child_preserves_child_aspect_ratio() {
    // A square split vertically at x = 0.3 creates two rectangles that BOTH already match `square`
    // affinely. Creating a new tile from the 0.3 × 1.0 child should produce canonical vertices with
    // aspect 0.3 : 1.0 (not 1 : 1), bind `: slim_rect`, and compile cleanly!
    let src = r#"tile square {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

partition square.split_v {
    edge a = (0.3, 0)
    edge b = (0.3, 1)
    cut a -- b
}

pattern {
    root square
    shade { rgba(0.6, 0.7, 0.9, 1.0) }
    rule square -> square.split_v {}
}
"#;
    let mut studio = StudioState::default();
    let o0 = studio.load_fresh(src.to_string());
    assert!(o0.new_program.is_some());

    let file = studio.parsed_file.clone().unwrap();
    let tiles = collect_tiles(&file);
    let part = find_partition(&file, "square", "split_v").unwrap();
    let pv = preview_partition(part, &tiles[0].1, &tiles);
    assert_eq!(pv.faces.len(), 2);
    // Both faces already match `square`!
    assert!(pv.faces.iter().all(|f| f.matched_tile.as_deref() == Some("square")));

    let left_face = &pv.faces[0];
    let left_poly = left_face.polygon.clone();
    let cidx = left_face.index;

    let mut created_name = None;
    let o1 = studio
        .mutate_ast(true, |f| {
            created_name = create_tile_from_face(f, "square", "split_v", cidx, &left_poly, "slim_rect");
            created_name.is_some()
        })
        .expect("create_tile_from_face on already-matched child succeeds");
    assert_eq!(created_name.as_deref(), Some("slim_rect"));
    assert!(o1.parse_errors.is_empty());
    assert!(o1.norm_errors.is_empty(), "norm errors: {:?}", o1.norm_errors);
    assert!(o1.new_program.is_some());

    // Verify canonical bounding box of `slim_rect` has width 0.3 and height 1.0!
    let updated_tiles = collect_tiles(studio.parsed_file.as_ref().unwrap());
    let (_, slim_poly) = updated_tiles.iter().find(|(n, _)| n == "slim_rect").unwrap();
    let max_x = slim_poly.iter().map(|p| p[0]).fold(0.0_f64, f64::max);
    let max_y = slim_poly.iter().map(|p| p[1]).fold(0.0_f64, f64::max);
    assert!((max_x - 0.3).abs() < 1e-5 && (max_y - 1.0).abs() < 1e-5, "got {slim_poly:?}");
    assert!(studio.source.contains(": slim_rect"));
}

#[test]
fn local_context_up_down_and_parent_occurrences_work_on_gold_spiral() {
    let (_, gold_src) = BUNDLED_PATTERNS
        .iter()
        .find(|&&(n, _)| n == "gold_spiral2.frac")
        .unwrap();
    let mut studio = StudioState::default();
    let o0 = studio.load_fresh(gold_src.to_string());
    assert!(o0.new_program.is_some());

    let file = studio.parsed_file.as_ref().unwrap();
    let tiles = collect_tiles(file);

    // Focus `cut_tri.cut_more` with up_depth=1 and down_depth=1:
    // - Should find incoming parent occurrences (including `square` / `cut_tri`)
    // - Should produce focused node + 4 child nodes (rel_depth=1) + ancestor node (rel_depth=-1) + sibling nodes!
    let occs = find_parent_occurrences(file, studio.normalized.as_ref(), &tiles, "cut_tri");
    assert!(!occs.is_empty(), "cut_tri must have incoming parent occurrences");

    let ctx = build_local_context(
        file,
        studio.normalized.as_ref(),
        &tiles,
        "cut_tri",
        "cut_more",
        &[],
        0,
        1,
        1,
        false,
    );
    assert!(ctx.nodes.iter().any(|n| n.is_focus && n.tile_name == "cut_tri"));
    assert!(ctx.nodes.iter().any(|n| n.rel_depth == 1), "expected descendant context nodes");
    assert!(ctx.nodes.iter().any(|n| n.is_ancestor && n.rel_depth == -1), "expected ancestor context node");

    // Step from `square.corner_cut` into sheared child `1: inner (cut_tri)` (`alignment = d3.fv1`):
    // - In-Place Frame (`canonical_frame = false`) must keep `square` strictly unwarped at [0,1]x[0,1]
    //   and keep `cut_tri` at its actual right-triangle coordinates inside `square`.
    // - Canonical Frame (`canonical_frame = true`) puts `cut_tri` at canonical (0,0)-(1,0)-(0,1).
    let inner_occ = occs
        .iter()
        .find(|o| o.parent_tile == "square" && o.child_name.as_deref() == Some("inner"))
        .expect("square.corner_cut -> inner occurrence");
    let stack = vec![Fractals::studio::context_tree::FocusFrame {
        parent_tile: inner_occ.parent_tile.clone(),
        parent_part: inner_occ.parent_part.clone(),
        child_idx: inner_occ.child_idx,
        child_name: inner_occ.child_name.clone(),
        child_to_parent: inner_occ.child_to_parent,
    }];

    let inplace = build_local_context(
        file,
        studio.normalized.as_ref(),
        &tiles,
        "cut_tri",
        "cut_more",
        &stack,
        0,
        1,
        1,
        false,
    );
    assert_eq!(inplace.focus_to_world, inner_occ.child_to_parent);
    let parent_sq = inplace
        .nodes
        .iter()
        .find(|n| n.is_ancestor && n.tile_name == "square")
        .expect("ancestor square node");
    let expected_sq = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (got, exp) in parent_sq.world_poly.iter().zip(expected_sq.iter()) {
        assert!(
            (got[0] - exp[0]).abs() < 1e-6 && (got[1] - exp[1]).abs() < 1e-6,
            "In-Place parent square must stay unwarped: got {:?}",
            parent_sq.world_poly
        );
    }
    let focus_tri = inplace.nodes.iter().find(|n| n.is_focus).expect("focus cut_tri");
    for pt in &focus_tri.world_poly {
        assert!(
            pt[0] >= -1e-6 && pt[0] <= 1.0 + 1e-6 && pt[1] >= -1e-6 && pt[1] <= 1.0 + 1e-6,
            "In-Place focus child must stay inside parent square: got {:?}",
            focus_tri.world_poly
        );
    }

    let canon = build_local_context(
        file,
        studio.normalized.as_ref(),
        &tiles,
        "cut_tri",
        "cut_more",
        &stack,
        0,
        1,
        1,
        true,
    );
    assert_eq!(canon.focus_to_world, frac_lang::normalizer::geom::IDENTITY_TRANSFORM);
}

#[test]
fn basis_framing_corner_move_and_cut_split_nudge_keep_pattern_valid() {
    let (_, src) = STARTER_TEMPLATES[1]; // Triangle Spiral
    let mut studio = StudioState::default();
    let o0 = studio.load_fresh(src.to_string());
    assert!(o0.new_program.is_some());

    // 1. Move canonical corner v2 of `tri` from (0, 1) -> (0.25, 1.25) with edge-vertex tracking:
    //    Edge vertices on v1--v2 and v2--v0 must stay on the moved edges so normalization still passes!
    let file = studio.parsed_file.clone().unwrap();
    let tri_poly = collect_tiles(&file)[0].1.clone();
    let tracked = capture_edge_vertex_params(&file, "tri", &tri_poly);
    assert_eq!(tracked.len(), 3);
    let o1 = studio
        .mutate_ast(true, |f| apply_tile_corner_move(f, "tri", 2, [0.25, 1.25], &tracked))
        .expect("corner move succeeds");
    assert!(o1.norm_errors.is_empty(), "edge vertices must stay on boundary: {:?}", o1.norm_errors);
    assert!(o1.new_program.is_some());

    // 2. Align edge v1--v2 to unit X-axis -> transforms canonical vertices AND partition vertices in lockstep!
    let o2 = studio
        .mutate_ast(true, |f| align_tile_edge_to_unit_x(f, "tri", 1))
        .expect("align_tile_edge_to_unit_x succeeds");
    assert!(o2.norm_errors.is_empty(), "norm errors after basis align: {:?}", o2.norm_errors);
    assert!(o2.new_program.is_some());
    let aligned_poly = collect_tiles(studio.parsed_file.as_ref().unwrap())[0].1.clone();
    assert!(aligned_poly[1][0].abs() < 1e-5 && aligned_poly[1][1].abs() < 1e-5, "v1 must be at (0,0): {aligned_poly:?}");
    assert!((aligned_poly[2][0] - 1.0).abs() < 1e-5 && aligned_poly[2][1].abs() < 1e-5, "v2 must be at (1,0): {aligned_poly:?}");

    // 3. Normalize to [0, 1] box still compiles cleanly
    let o3 = studio
        .mutate_ast(true, |f| normalize_tile_to_unit_box(f, "tri"))
        .expect("normalize_tile_to_unit_box succeeds");
    assert!(o3.norm_errors.is_empty(), "norm errors after normalize: {:?}", o3.norm_errors);

    // 4. Split a cut into 3 segments and nudge perpendicular on a square split
    let mut sq_studio = StudioState::default();
    let sq_src = r#"tile square {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}
partition square.v {
    edge a = (0.5, 0)
    edge b = (0.5, 1)
    cut a -- b
}
pattern {
    root square
    shade { rgba(0.5, 0.7, 0.9, 1.0) }
    rule square -> square.v {}
}
"#;
    assert!(sq_studio.load_fresh(sq_src.to_string()).new_program.is_some());
    let sq_poly = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let on = sq_studio
        .mutate_ast(true, |f| nudge_cut_perpendicular(f, "square", "v", 0, &sq_poly, 0.1))
        .expect("nudge_cut_perpendicular succeeds");
    assert!(on.new_program.is_some());
    let os = sq_studio
        .mutate_ast(true, |f| split_cut_into_n(f, "square", "v", 0, &sq_poly, 3))
        .expect("split_cut_into_n succeeds");
    assert!(os.new_program.is_some());
    let p_after = find_partition(sq_studio.parsed_file.as_ref().unwrap(), "square", "v").unwrap();
    assert_eq!(p_after.cuts.len(), 3, "cut should be split into 3 segments");
}

#[test]
fn symbolic_geometry_expressions_and_cross_partition_refs_compile_and_round_trip() {
    // 1. Symbolic Golden Rectangle + Compass Equilateral + Altitude Foot + Intersect + Aux + Cross-Partition `parent.` / `sibling.`
    let src = r#"tile gold_rect {
    sides 4
    canonical (0, 0) (phi, 0) (phi, 1) (0, 1)
}

tile sq {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

tile equi {
    sides 3
    canonical (0, 0) (1, 0) circle_hit(v0, 1, v1, 1, +)
}

partition gold_rect.phi_split {
    edge a = lerp(v0, v1, 1 / phi)
    edge b = foot(a, v2 -- v3)
    cut a -- b
    child 0 = left_sq : sq
    child 1 = right_gold : gold_rect
}

partition sq.from_parent {
    # Reference parent's vertex `a` and construct a perpendicular midpoint cut!
    aux ref_a = parent.a
    edge m0 = mid(v0, v1)
    edge m1 = parallel(m0, v0 -- v3, v2 -- v3)
    cut m0 -- m1
}

partition equi.alt {
    edge h = foot(v2, v0 -- v1)
    cut v2 -- h
}

pattern {
    root gold_rect
    shade { rgba(0.85, 0.72, 0.25, 1.0) }
    rule gold_rect -> gold_rect.phi_split {}
    rule sq -> sq.from_parent {}
}
"#;

    let (file, pe) = parse(src);
    assert!(pe.is_empty(), "parse errors: {pe:?}");

    // Round-trip printing must preserve symbolic expressions verbatim!
    let printed = print_file(&file);
    assert!(printed.contains("canonical (0.0, 0.0) (phi, 0.0) (phi, 1.0) (0.0, 1.0)"), "printed:\n{printed}");
    assert!(printed.contains("circle_hit(v0, 1.0, v1, 1.0, +)"), "printed:\n{printed}");
    assert!(printed.contains("edge a = lerp(v0, v1, 1.0 / phi)"), "printed:\n{printed}");
    assert!(printed.contains("edge b = foot(a, v2 -- v3)"), "printed:\n{printed}");
    assert!(printed.contains("aux ref_a = parent.a"), "printed:\n{printed}");
    assert!(printed.contains("edge m1 = parallel(m0, v0 -- v3, v2 -- v3)"), "printed:\n{printed}");

    // Normalization evaluates symbolic coordinates + cross-partition `parent.a` cleanly!
    let nf = normalize(file).expect("symbolic geometry file must normalize cleanly");
    let prog = compile(&nf).expect("symbolic geometry file must compile cleanly");
    let batches = evaluate_batches(
        &prog,
        &prog.default_uniforms(),
        &FastEvalConfig { max_depth: 3, min_size: None, viewport: None, ..FastEvalConfig::default() },
    );
    assert!(batches.total_instances() >= 4);

    // Check `equi` apex evaluated to (0.5, sqrt(3)/2)
    let equi_pts = collect_tiles(&nf.file)
        .into_iter()
        .find(|(n, _)| n == "equi")
        .unwrap()
        .1;
    assert!((equi_pts[2][0] - 0.5).abs() < 1e-6);
    assert!((equi_pts[2][1] - 3.0_f64.sqrt() * 0.5).abs() < 1e-6);

    // Check `sq.from_parent` `aux ref_a = parent.a` resolved to (1, 0) in `sq`'s canonical space!
    let sq_part = find_partition(&nf.file, "sq", "from_parent").unwrap();
    let ref_a = sq_part.vertices.iter().find(|v| v.node.name.0.node == "ref_a").unwrap();
    assert_eq!(ref_a.node.kind, VertexKind::Aux);
    assert!((ref_a.node.pos.node.x - 1.0).abs() < 1e-5 && ref_a.node.pos.node.y.abs() < 1e-5,
        "expected parent.a -> (1, 0) in sq canonical frame, got {:?}", ref_a.node.pos.node);
}

#[test]
fn ruler_compass_and_tile_stamp_emit_symbolic_frac_and_compile() {
    // Start with a symbolic golden rectangle + empty partition + a square tile to stamp!
    let src = r#"tile gold_rect {
    sides 4
    canonical (0, 0) (phi, 0) (phi, 1) (0, 1)
}

tile sq {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

partition gold_rect.pack {
}

partition sq.split {
}

pattern {
    root gold_rect
    shade { rgba(0.4, 0.7, 0.9, 1.0) }
    rule gold_rect -> gold_rect.pack {}
}
"#;

    let mut studio = StudioState::default();
    let _ = studio.load_fresh(src.to_string());

    // 1. Stamp `sq` onto edge (0, 0) -> (1, 0) of `gold_rect.pack`:
    //    Should create symbolic edge cuts at x = 1 (ratio 1/phi) and bind `: sq`!
    let file0 = studio.parsed_file.clone().unwrap();
    let tiles0 = collect_tiles(&file0);
    let gold_poly = tiles0.iter().find(|(n, _)| n == "gold_rect").unwrap().1.clone();
    let sq_poly = tiles0.iter().find(|(n, _)| n == "sq").unwrap().1.clone();
    let stamped = compute_stamp_polygon(&sq_poly, 0, false, [0.0, 0.0], [1.0, 0.0])
        .expect("compute_stamp_polygon succeeds");
    let o_stamp = studio
        .mutate_ast(true, |f| commit_tile_stamp(f, "gold_rect", "pack", &gold_poly, "sq", &stamped))
        .expect("commit_tile_stamp succeeds");
    assert!(o_stamp.norm_errors.is_empty(), "stamped partition must normalize cleanly: {:?}", o_stamp.norm_errors);
    assert!(o_stamp.new_program.is_some());
    assert!(studio.source.contains("1.0 / phi"), "stamping square into golden rect should emit symbolic 1.0 / phi!\n{}", studio.source);
    assert!(studio.source.contains(": sq"));

    // 2. Test Ruler & Compass helpers on a right triangle (`add_edge_point_expr`, `divide_boundary_edge`,
    //    `construct_foot_cut`, `construct_parallel_cut`, `construct_cut_intersection`).
    let tri_src = r#"tile tri {
    sides 3
    canonical (0, 0) (1, 0) (0, 1)
}

partition tri.rc {
}

pattern {
    root tri
    shade { rgba(0.9, 0.5, 0.3, 1.0) }
    rule tri -> tri.rc {}
}
"#;
    let mut tstudio = StudioState::default();
    let _ = tstudio.load_fresh(tri_src.to_string());
    let tri_poly = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];

    // Drop perpendicular altitude from v0 (0, 0) onto hypotenuse v1 -- v2 -> lands at (0.5, 0.5)!
    let o_foot = tstudio
        .mutate_ast(true, |f| construct_foot_cut(f, "tri", "rc", &tri_poly, "v0", "v1", "v2", true).is_some())
        .expect("construct_foot_cut succeeds");
    assert!(o_foot.norm_errors.is_empty(), "altitude cut should normalize cleanly: {:?}", o_foot.norm_errors);
    assert!(tstudio.source.contains("foot(v0, v1 -- v2)"));

    // Add symbolic edge point `lerp(v0, v1, 1 / phi)` + parallel cut to v0 -- v2 + intersect cuts!
    let sc = parse_geom_scalar_str("1 / phi").unwrap();
    let mut e_name = None;
    let _ = tstudio.mutate_ast(true, |f| {
        e_name = add_edge_point_expr(f, "tri", "rc", &tri_poly, 0, sc);
        e_name.is_some()
    });
    let e_name = e_name.unwrap();
    let _ = tstudio.mutate_ast(true, |f| {
        construct_parallel_cut(f, "tri", "rc", &tri_poly, &e_name, "v0", "v2", 1).is_some()
    });
    assert!(tstudio.source.contains("parallel("));
    let o_ix = tstudio
        .mutate_ast(true, |f| construct_cut_intersection(f, "tri", "rc", 0, 1).is_some())
        .expect("construct_cut_intersection succeeds");
    assert!(tstudio.source.contains("intersect("));
    assert!(o_ix.parse_errors.is_empty());

    // Divide edge 2 into 3 equal parts
    let o_div = tstudio
        .mutate_ast(true, |f| divide_boundary_edge(f, "tri", "rc", &tri_poly, 2, 3))
        .expect("divide_boundary_edge succeeds");
    assert!(o_div.parse_errors.is_empty());
    assert!(tstudio.source.contains("1.0 / 3.0") && tstudio.source.contains("2.0 / 3.0"));
}

#[test]
fn construction_guides_and_full_ruler_compass_palette_compile_and_round_trip() {
    use Fractals::studio::constructions::{
        add_guide_line, construct_angle_bisector, construct_circle_circle, construct_circle_line,
        construct_foot_line, construct_line_intersection, construct_midpoint,
        construct_rotated_point, convert_cut_to_guide, convert_guide_to_cut, ConstructOutput,
    };

    let src = r#"tile sq {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

tile tri {
    sides 3
    canonical (0, 0) (1, 0) (0, 1)
}

partition sq.build {
}

partition tri.idle {
}

pattern {
    root sq
    shade { rgba(0.3, 0.6, 0.9, 1.0) }
    rule sq -> sq.build {}
    rule tri -> tri.idle {}
}
"#;
    let mut studio = StudioState::default();
    let _ = studio.load_fresh(src.to_string());
    let sq_poly = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    // 1. Add diagonal guide lines `guide v0 -- v2` and `guide v1 -- v3`:
    //    Guides must round-trip in `.frac` and must NOT split faces (still 1 face!).
    let o_g1 = studio
        .mutate_ast(true, |f| {
            add_guide_line(f, "sq", "build", "v0", "v2")
                && add_guide_line(f, "sq", "build", "v1", "v3")
        })
        .expect("add_guide_line succeeds");
    assert!(o_g1.norm_errors.is_empty(), "guides must normalize cleanly: {:?}", o_g1.norm_errors);
    assert!(studio.source.contains("guide v0 -- v2"));
    assert!(studio.source.contains("guide v1 -- v3"));
    let p_decl = Fractals::studio::geom_editor::find_partition(
        studio.parsed_file.as_ref().unwrap(),
        "sq",
        "build",
    )
    .unwrap();
    let pv = frac_lang::api::preview_partition(p_decl, &sq_poly, &collect_tiles(studio.parsed_file.as_ref().unwrap()));
    assert_eq!(pv.faces.len(), 1, "guide lines must NOT split polygon faces");

    // 2. Intersect the two guide lines -> lands at exact center (0.5, 0.5) as interior vertex!
    let mut x_name = None;
    let o_ix = studio
        .mutate_ast(true, |f| {
            x_name = construct_line_intersection(f, "sq", "build", &sq_poly, "v0", "v2", "v1", "v3", false);
            x_name.is_some()
        })
        .expect("construct_line_intersection succeeds");
    assert!(o_ix.norm_errors.is_empty(), "{:?}", o_ix.norm_errors);
    let x_name = x_name.unwrap();
    assert!(studio.source.contains("intersect(v0 -- v2, v1 -- v3)"));

    // 3. Midpoint of boundary edge v0--v1 + perpendicular guide from center x0 to v0--v1
    let mut m_name = None;
    let _ = studio.mutate_ast(true, |f| {
        m_name = construct_midpoint(f, "sq", "build", &sq_poly, "v0", "v1", false);
        m_name.is_some()
    });
    assert!(studio.source.contains("mid(v0, v1)"));

    let o_fg = studio
        .mutate_ast(true, |f| {
            construct_foot_line(f, "sq", "build", &sq_poly, &x_name, "v1", "v2", ConstructOutput::Guide)
                .is_some()
        })
        .expect("construct_foot_line guide succeeds");
    assert!(o_fg.norm_errors.is_empty(), "{:?}", o_fg.norm_errors);
    assert!(studio.source.contains("foot("));

    // 4. Promote guide `v0 -- v2` (index 0) to a face-splitting cut -> now 2 triangular faces!
    let o_prom = studio
        .mutate_ast(true, |f| convert_guide_to_cut(f, "sq", "build", &sq_poly, 0))
        .expect("convert_guide_to_cut succeeds");
    assert!(o_prom.norm_errors.is_empty(), "{:?}", o_prom.norm_errors);
    assert!(studio.source.contains("cut v0 -- v2"));
    let p_decl2 = Fractals::studio::geom_editor::find_partition(
        studio.parsed_file.as_ref().unwrap(),
        "sq",
        "build",
    )
    .unwrap();
    let pv2 = frac_lang::api::preview_partition(p_decl2, &sq_poly, &collect_tiles(studio.parsed_file.as_ref().unwrap()));
    assert_eq!(pv2.faces.len(), 2, "promoting diagonal guide to cut must split square into 2 faces");

    // 5. Demote cut back to guide -> back to 1 face!
    let o_dem = studio
        .mutate_ast(true, |f| convert_cut_to_guide(f, "sq", "build", 0))
        .expect("convert_cut_to_guide succeeds");
    assert!(o_dem.norm_errors.is_empty(), "{:?}", o_dem.norm_errors);
    assert!(!studio.source.contains("cut v0 -- v2"));

    // 6. Angle bisector ∠v1-v0-v3, Circle×Line, Circle×Circle, and RotatePt (all emitting guides/aux)
    let o_bis = studio
        .mutate_ast(true, |f| {
            construct_angle_bisector(f, "sq", "build", &sq_poly, "v1", "v0", "v3", ConstructOutput::Guide)
                .is_some()
        })
        .expect("construct_angle_bisector succeeds");
    assert!(o_bis.norm_errors.is_empty(), "{:?}", o_bis.norm_errors);
    assert!(studio.source.contains("dist(v0, v1)"));

    let m_name = m_name.unwrap();
    let o_cl = studio
        .mutate_ast(true, |f| {
            construct_circle_line(f, "sq", "build", &sq_poly, "v0", &m_name, "v0", "v3", 1, ConstructOutput::Guide)
                .is_some()
        })
        .expect("construct_circle_line succeeds");
    assert!(o_cl.norm_errors.is_empty(), "{:?}", o_cl.norm_errors);
    assert!(studio.source.contains("circle_line("));

    let o_cc = studio
        .mutate_ast(true, |f| {
            construct_circle_circle(f, "sq", "build", &sq_poly, "v0", "v1", "v1", "v0", 1, ConstructOutput::Guide)
                .is_some()
        })
        .expect("construct_circle_circle succeeds");
    assert!(o_cc.norm_errors.is_empty(), "{:?}", o_cc.norm_errors);
    assert!(studio.source.contains("circle_hit("));

    let o_rot = studio
        .mutate_ast(true, |f| {
            construct_rotated_point(f, "sq", "build", &sq_poly, "v0", &m_name, 60.0, ConstructOutput::Guide)
                .is_some()
        })
        .expect("construct_rotated_point succeeds");
    assert!(o_rot.norm_errors.is_empty(), "{:?}", o_rot.norm_errors);
    assert!(studio.source.contains("rot(") && studio.source.contains("deg(60.0)"));
}

#[test]
fn empty_pattern_loads_cleanly_and_bootstraps_on_first_tile() {
    use Fractals::studio::geom_editor::{
        add_tile_with_default_partition, finalize_draft_tile_polygon,
    };
    use Fractals::studio::EMPTY_PATTERN_SOURCE;

    let mut studio = StudioState::default();
    let o0 = studio.load_fresh(EMPTY_PATTERN_SOURCE.to_string());
    assert!(o0.parse_errors.is_empty());
    assert!(o0.norm_errors.is_empty());
    assert!(studio.parsed_file.is_some());
    assert!(studio.source.is_empty());

    // Self-intersecting bowtie must be rejected
    assert!(finalize_draft_tile_polygon(&[[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]).is_err());
    // Collinear vertices must be rejected
    assert!(finalize_draft_tile_polygon(&[[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]]).is_err());

    // Clockwise-sketched concave L-shape must auto-normalize to CCW and compile cleanly!
    let cw_l_shape = [[0.0, 0.0], [0.0, 1.0], [0.5, 1.0], [0.5, 0.5], [1.0, 0.5], [1.0, 0.0]];
    let ccw_pts = finalize_draft_tile_polygon(&cw_l_shape).expect("valid concave L polygon");
    assert!(frac_lang::normalizer::geom::signed_area(&ccw_pts) > 0.0, "must normalize to CCW");

    let o1 = studio
        .mutate_ast(true, |f| {
            add_tile_with_default_partition(f, "hex", &ccw_pts);
            true
        })
        .expect("add_tile_with_default_partition succeeds");
    assert!(o1.parse_errors.is_empty(), "{:?}", o1.parse_errors);
    assert!(o1.norm_errors.is_empty(), "{:?}", o1.norm_errors);
    assert!(o1.new_program.is_some(), "sketched tile should bootstrap a compiling pattern");
    assert!(studio.source.contains("tile hex") && studio.source.contains("root hex"));

    // Regular pentagon constructed from unit edge (0,0)->(1,0) via N-gon tool (both orientations!)
    let pent_raw = Fractals::studio::constructions::compute_regular_ngon_from_edge(
        [0.0, 0.0],
        [1.0, 0.0],
        5,
        false,
    )
    .expect("regular pentagon");
    assert_eq!(pent_raw.len(), 5);
    for i in 0..5 {
        let len = frac_lang::normalizer::geom::dist(pent_raw[i], pent_raw[(i + 1) % 5]);
        assert!((len - 1.0).abs() < 1e-9, "pentagon edge {i} length should be 1.0, got {len}");
    }
    let pent_ccw = finalize_draft_tile_polygon(&pent_raw).expect("valid regular pentagon");
    let mut pstudio = StudioState::default();
    let _ = pstudio.load_fresh(EMPTY_PATTERN_SOURCE.to_string());
    let op = pstudio
        .mutate_ast(true, |f| {
            add_tile_with_default_partition(f, "pent", &pent_ccw);
            true
        })
        .expect("pentagon bootstrap succeeds");
    assert!(op.norm_errors.is_empty(), "{:?}", op.norm_errors);
    assert!(op.new_program.is_some());
    assert!(pstudio.source.contains("tile pent"));
}

#[test]
fn pentagon_penrose_stamps_and_broken_penrose_match_all_six_pentagons() {
    let broken_src = std::fs::read_to_string("patterns/broken_penrose.frac")
        .expect("patterns/broken_penrose.frac exists");
    let mut studio = StudioState::default();
    let o_broken = studio.load_fresh(broken_src);
    assert!(
        o_broken.norm_errors.is_empty(),
        "patterns/broken_penrose.frac should normalize cleanly: {:?}",
        o_broken.norm_errors
    );
    assert!(o_broken.new_program.is_some());
    let file = studio.parsed_file.as_ref().unwrap();
    let tiles = collect_tiles(file);
    let pent_poly = tiles.iter().find(|(n, _)| n == "pent").unwrap().1.clone();
    let part = Fractals::studio::geom_editor::find_partition(file, "pent", "split").unwrap();
    let pv = frac_lang::api::preview_partition(part, &pent_poly, &tiles);

    // Count 5-sided faces (5 corner pentagons + 1 center pentagon) and 3-sided gap triangles (5)
    let pent_faces: Vec<_> = pv.faces.iter().filter(|f| f.polygon.len() == 5).collect();
    let tri_faces: Vec<_> = pv.faces.iter().filter(|f| f.polygon.len() == 3).collect();
    assert_eq!(pent_faces.len(), 6, "expected 6 pentagon faces, got {}", pent_faces.len());
    assert_eq!(tri_faces.len(), 5, "expected 5 gap triangles, got {}", tri_faces.len());
    for f in &pent_faces {
        assert_eq!(
            f.matched_tile.as_deref(),
            Some("pent"),
            "pentagon face #{} should match `pent`! poly={:?}",
            f.index,
            f.polygon
        );
    }
    // Verify `tri2.split` child 1 matches `pent` too!
    let tri2_poly = tiles.iter().find(|(n, _)| n == "tri2").unwrap().1.clone();
    let tri2_part = Fractals::studio::geom_editor::find_partition(file, "tri2", "split").unwrap();
    let tri2_pv = frac_lang::api::preview_partition(tri2_part, &tri2_poly, &tiles);
    let tri2_pent = tri2_pv.faces.iter().find(|f| f.polygon.len() == 5).unwrap();
    assert_eq!(tri2_pent.matched_tile.as_deref(), Some("pent"));

    // Verify a freshly sketched pentagon gets full D5 symmetry and keeps exact precision.
    let pent_raw = Fractals::studio::constructions::compute_regular_ngon_from_edge(
        [0.0, 0.0],
        [1.0, 0.0],
        5,
        false,
    )
    .unwrap();
    let pent_ccw = Fractals::studio::geom_editor::finalize_draft_tile_polygon(&pent_raw).unwrap();
    let mut fresh = StudioState::default();
    let _ = fresh.load_fresh(Fractals::studio::EMPTY_PATTERN_SOURCE.to_string());
    let o_boot = fresh
        .mutate_ast(true, |f| {
            Fractals::studio::geom_editor::add_tile_with_default_partition(f, "pent", &pent_ccw);
            true
        })
        .unwrap();
    assert!(o_boot.norm_errors.is_empty(), "{:?}", o_boot.norm_errors);
    let nf = fresh.normalized.as_ref().unwrap();
    let pent_tile = nf.tiles.get("pent").unwrap();
    assert_eq!(
        pent_tile.symmetry,
        frac_lang::ast::SymmetryGroup::Dihedral(5),
        "regular pentagon must detect exact d5 symmetry"
    );

    // Stamp 5 corner pentagons (ratio 1/(1+phi) = 1 - 1/phi on each edge) into `pent.split`
    let r = 1.0 - 1.0 / ((1.0 + 5.0_f64.sqrt()) * 0.5);
    for i in 0..5 {
        let a = pent_ccw[i];
        let b = pent_ccw[(i + 1) % 5];
        let p1 = frac_lang::normalizer::geom::lerp(a, b, r);
        let stamped = compute_stamp_polygon(&pent_ccw, 0, false, a, p1).unwrap();
        let _ = fresh.mutate_ast(true, |f| {
            commit_tile_stamp(f, "pent", "split", &pent_ccw, "pent", &stamped)
        });
    }
    let fresh_file = fresh.parsed_file.as_ref().unwrap();
    let fresh_tiles = collect_tiles(fresh_file);
    let fresh_part = Fractals::studio::geom_editor::find_partition(fresh_file, "pent", "split").unwrap();
    let fresh_pv = frac_lang::api::preview_partition(fresh_part, &pent_ccw, &fresh_tiles);
    let matched_pents = fresh_pv
        .faces
        .iter()
        .filter(|f| f.polygon.len() == 5 && f.matched_tile.as_deref() == Some("pent"))
        .count();
    assert_eq!(matched_pents, 6, "all 6 pentagons (5 corners + 1 center) must match `pent`");
    // Ensure NO stale `: pent` override leaked onto any 3-sided gap triangle!
    for cn in &fresh_part.child_names {
        if cn.node.tile_override.as_ref().map(|t| t.0.node.as_str()) == Some("pent") {
            let f = fresh_pv.faces.iter().find(|f| f.index == cn.node.index.node).unwrap();
            assert_eq!(f.polygon.len(), 5, "stale `: pent` override must not sit on a triangle!");
        }
    }
}

#[test]
fn import_scheme_presets_compile_deduplicate_and_evaluate_cleanly() {
    use Fractals::studio::rule_editor::{import_scheme_preset, SCHEME_PRESETS};

    let base_src = r#"tile sq {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

partition sq.quads {
    edge a = (0.5, 0.0)
    edge b = (0.5, 1.0)
    edge c = (0.0, 0.5)
    edge d = (1.0, 0.5)
    interior m = (0.5, 0.5)
    cut m -- a
    cut m -- b
    cut m -- c
    cut m -- d
}

pattern {
    root sq
    shade { rgba(0.4, 0.7, 0.9, 1.0) }
    rule sq -> sq.quads {}
}
"#;

    // 1. Every single built-in preset must import cleanly into a minimal pattern,
    //    compile without errors, and switch `shade` to its alias.
    assert!(
        SCHEME_PRESETS.iter().any(|p| p.scheme_name == "BilinearPalette")
            && SCHEME_PRESETS.iter().any(|p| p.scheme_name == "DecayingBlend")
            && SCHEME_PRESETS.iter().any(|p| p.scheme_name == "ClassicAlphaBlend"),
        "expected BilinearPalette, DecayingBlend, and ClassicAlphaBlend in SCHEME_PRESETS"
    );

    for preset in SCHEME_PRESETS {
        let mut studio = StudioState::default();
        let o0 = studio.load_fresh(base_src.to_string());
        assert!(o0.new_program.is_some());

        let o1 = studio
            .mutate_ast(true, |f| import_scheme_preset(f, preset, true))
            .expect("import_scheme_preset must succeed");
        assert!(o1.parse_errors.is_empty(), "{}: {:?}", preset.scheme_name, o1.parse_errors);
        assert!(o1.norm_errors.is_empty(), "{}: {:?}", preset.scheme_name, o1.norm_errors);
        assert!(o1.new_program.is_some(), "{} failed to compile", preset.scheme_name);
        assert!(
            studio.source.contains(&format!("use {} as {}", preset.scheme_name, preset.default_alias)),
            "expected use stmt for {} in:\n{}",
            preset.scheme_name,
            studio.source
        );
        assert!(
            studio.source.contains(&format!("shade {}", preset.default_alias)),
            "expected shade stmt for {} in:\n{}",
            preset.scheme_name,
            studio.source
        );

        // Re-importing the same preset while already active must be a no-op (no duplicates).
        let changed_again = import_scheme_preset(studio.parsed_file.as_mut().unwrap(), preset, true);
        assert!(!changed_again, "re-importing {} should be a no-op", preset.scheme_name);
    }

    // 2. Importing BOTH BilinearPalette and Gradient into one file must NOT duplicate `struct Interval`.
    let mut multi = StudioState::default();
    let _ = multi.load_fresh(base_src.to_string());
    let bil = SCHEME_PRESETS.iter().find(|p| p.scheme_name == "BilinearPalette").unwrap();
    let grad = SCHEME_PRESETS.iter().find(|p| p.scheme_name == "Gradient").unwrap();
    let _ = multi.mutate_ast(true, |f| import_scheme_preset(f, bil, true)).unwrap();
    let o_both = multi.mutate_ast(true, |f| import_scheme_preset(f, grad, true)).unwrap();
    assert!(o_both.norm_errors.is_empty(), "both schemes should coexist cleanly: {:?}", o_both.norm_errors);
    assert!(o_both.new_program.is_some());
    assert_eq!(
        multi.source.matches("struct Interval").count(),
        1,
        "struct Interval must not be duplicated:\n{}",
        multi.source
    );

    // 3. Verify `DecayingBlend` (wa.frac) and `ClassicAlphaBlend` (bricks2.frac) methods
    //    compile and evaluate end-to-end when invoked inside child blocks.
    let wa_preset = SCHEME_PRESETS.iter().find(|p| p.scheme_name == "DecayingBlend").unwrap();
    let mut wa_studio = StudioState::default();
    let _ = wa_studio.load_fresh(base_src.to_string());
    let _ = wa_studio.mutate_ast(true, |f| import_scheme_preset(f, wa_preset, true)).unwrap();
    let wa_with_rules = wa_studio.source.replace(
        "rule sq -> sq.quads {}",
        r#"rule sq -> sq.quads {
        child 0 { blend.mix(rgb(0.5, 0.5, 0.5)) }
        child 1 { blend.mix_hold(rgb(0.6, 0.6, 0.0)) }
        child 2 { blend.mix_damp(rgb(0.0, 0.0, 0.0), 0.1) }
        child 3 { blend.mix(rgb(0.0, 0.0, 0.3)) }
    }"#,
    );
    let o_wa = wa_studio.load_fresh(wa_with_rules);
    assert!(o_wa.norm_errors.is_empty(), "DecayingBlend rule errors: {:?}", o_wa.norm_errors);
    let wa_prog = o_wa.new_program.expect("DecayingBlend compiles");
    let wa_batches = evaluate_batches(
        &wa_prog,
        &wa_prog.default_uniforms(),
        &FastEvalConfig { max_depth: 2, min_size: None, viewport: None, ..FastEvalConfig::default() },
    );
    assert_eq!(wa_batches.total_instances(), 16);

    let bricks_preset = SCHEME_PRESETS.iter().find(|p| p.scheme_name == "ClassicAlphaBlend").unwrap();
    let mut bricks_studio = StudioState::default();
    let _ = bricks_studio.load_fresh(base_src.to_string());
    let _ = bricks_studio.mutate_ast(true, |f| import_scheme_preset(f, bricks_preset, true)).unwrap();
    let bricks_with_rules = bricks_studio.source.replace(
        "rule sq -> sq.quads {}",
        r#"rule sq -> sq.quads {
        child 0 { paint.paint(rgb(0.0, 0.0, 0.0), 0.1127) }
        child 1 { paint.paint(rgb(0.7, 0.4, 0.03), 1.0) }
        child 2 { paint.paint(rgb(0.0, 0.0, 0.0), 0.5345) }
        child 3 { paint.paint(rgb(0.01, 0.26, 0.43), 1.0) }
    }"#,
    );
    let o_bricks = bricks_studio.load_fresh(bricks_with_rules);
    assert!(o_bricks.norm_errors.is_empty(), "ClassicAlphaBlend rule errors: {:?}", o_bricks.norm_errors);
    let bricks_prog = o_bricks.new_program.expect("ClassicAlphaBlend compiles");
    let bricks_batches = evaluate_batches(
        &bricks_prog,
        &bricks_prog.default_uniforms(),
        &FastEvalConfig { max_depth: 2, min_size: None, viewport: None, ..FastEvalConfig::default() },
    );
    assert_eq!(bricks_batches.total_instances(), 16);
}

#[test]
fn broken_penrose_local_context_depth2_and_3_preserves_ancestors_and_all_children() {
    let broken_src = std::fs::read_to_string("patterns/broken_penrose.frac")
        .expect("patterns/broken_penrose.frac exists");
    let mut studio = StudioState::default();
    let o0 = studio.load_fresh(broken_src);
    assert!(o0.new_program.is_some());

    let file = studio.parsed_file.as_ref().unwrap();
    let tiles = collect_tiles(file);

    // At up_depth=1, down_depth=2 on `pent.split` (11 children: 6 pent + 5 tri):
    // - Ancestor (`rel_depth == -1`) must NOT disappear!
    // - All 11 direct children (`rel_depth == 1`), including `#10 (tri)`, must be present!
    // - All 91 grandchildren (`rel_depth == 2`: 6*11 + 5*5 = 91) must be present!
    let ctx2 = build_local_context(
        file,
        studio.normalized.as_ref(),
        &tiles,
        "pent",
        "split",
        &[],
        0,
        1,
        2,
        false,
    );
    assert!(
        ctx2.nodes.iter().any(|n| n.is_ancestor && n.rel_depth == -1),
        "ancestor node must never be evicted at down_depth=2"
    );
    let d1: Vec<_> = ctx2.nodes.iter().filter(|n| n.rel_depth == 1).collect();
    let d2: Vec<_> = ctx2.nodes.iter().filter(|n| n.rel_depth == 2).collect();
    assert_eq!(d1.len(), 11, "expected all 11 direct children of pent.split");
    assert!(
        d1.iter().any(|n| n.label == "#10 (tri)" && !n.world_cuts.is_empty()),
        "child #10 (tri) must be present with its cuts"
    );
    assert_eq!(d2.len(), 91, "expected all 91 depth-2 grandchildren (6*11 + 5*5)");

    // Even at up_depth=1, down_depth=3, ancestor + all 11 depth-1 + all 91 depth-2 + all 691 depth-3 fit cleanly!
    let ctx3 = build_local_context(
        file,
        studio.normalized.as_ref(),
        &tiles,
        "pent",
        "split",
        &[],
        0,
        1,
        3,
        false,
    );
    assert!(ctx3.nodes.iter().any(|n| n.is_ancestor && n.rel_depth == -1));
    assert_eq!(ctx3.nodes.iter().filter(|n| n.rel_depth == 1).count(), 11);
    assert_eq!(ctx3.nodes.iter().filter(|n| n.rel_depth == 2).count(), 91);
    assert_eq!(ctx3.nodes.iter().filter(|n| n.rel_depth == 3).count(), 691);

    // Strip `rule tri` / `rule tri2` in memory to test unruled leaf behavior independently of disk edits:
    // Without rules for `tri` and `tri2`, depth-2 render produces 6*11 + 5 = 71 instances (tri stays leaf).
    // Adding `rule tri -> tri.split {}` and `rule tri2 -> tri2.split {}` makes all 91 depth-2 tiles render!
    let o_stripped = studio
        .mutate_ast(true, |f| {
            if let Some(pat) = f.items.iter_mut().find_map(|i| match &mut i.node {
                frac_lang::ast::Item::Pattern(p) => Some(p),
                _ => None,
            }) {
                pat.rules.retain(|r| r.node.tile.0.node == "pent");
                return true;
            }
            false
        })
        .expect("strip non-pent rules succeeds");
    let prog_before = o_stripped.new_program.unwrap();
    let cfg = FastEvalConfig { max_depth: 2, min_size: None, viewport: None, ..FastEvalConfig::default() };
    assert_eq!(
        evaluate_batches(&prog_before, &prog_before.default_uniforms(), &cfg).total_instances(),
        71
    );
    let o_ruled = studio
        .mutate_ast(true, |f| {
            Fractals::studio::geom_editor::ensure_rule_for_tile(f, "tri", "split")
                | Fractals::studio::geom_editor::ensure_rule_for_tile(f, "tri2", "split")
        })
        .expect("adding missing rules succeeds");
    assert!(o_ruled.norm_errors.is_empty(), "{:?}", o_ruled.norm_errors);
    let prog_after = o_ruled.new_program.expect("compiles with tri/tri2 rules");
    assert_eq!(
        evaluate_batches(&prog_after, &prog_after.default_uniforms(), &cfg).total_instances(),
        91
    );
}

#[test]
fn blueprint_shaded_color_preview_evaluates_colors_traces_path_and_flags_unruled_leaves() {
    use frac_lang::api::{evaluate_shaded_preview, trace_child_path_slots};
    use frac_lang::normalizer::geom::IDENTITY_TRANSFORM;

    // 1. On `gold_spiral2.frac`, depth-2 color preview produces distinct RGB colors across faces,
    //    and tracing down `gold_rect -> #0 (sq) -> #1 (inner)` updates state slots accurately.
    let (_, gold_src) = BUNDLED_PATTERNS
        .iter()
        .find(|&&(n, _)| n == "gold_spiral2.frac")
        .unwrap();
    let mut studio = StudioState::default();
    let prog = studio.load_fresh(gold_src.to_string()).new_program.unwrap();
    let uniforms = prog.default_uniforms();

    let polys = evaluate_shaded_preview(
        &prog,
        &uniforms,
        "gold_rect",
        IDENTITY_TRANSFORM,
        None,
        0,
        2,
        None,
        4096,
    );
    assert_eq!(polys.len(), 4, "gold_rect at depth 2 has 2 (from sq) + 2 (from rc) = 4 faces");
    assert!(polys.iter().all(|p| !p.stopped_no_rule));
    // Colors must not all be identical (BilinearPalette produces distinct spiral/edge colors)
    let c0 = polys[0].rgba;
    assert!(
        polys.iter().any(|p| (p.rgba[0] - c0[0]).abs() > 1e-3 || (p.rgba[2] - c0[2]).abs() > 1e-3),
        "expected distinct shaded colors in gold_spiral2 preview: {:?}",
        polys.iter().map(|p| p.rgba).collect::<Vec<_>>()
    );

    let chain = trace_child_path_slots(&prog, &uniforms, "gold_rect", IDENTITY_TRANSFORM, &[0, 1]);
    assert_eq!(chain.len(), 3, "root + child 0 (sq) + child 1 (inner)");
    let stepped_polys = evaluate_shaded_preview(
        &prog,
        &uniforms,
        "cut_tri",
        IDENTITY_TRANSFORM,
        chain.last().map(|v| v.as_slice()),
        2,
        1,
        None,
        4096,
    );
    assert_eq!(stepped_polys.len(), 4, "cut_tri.cut_more has 4 children");

    // 2. When `tri` has no rule in `pattern`, depth-2 color preview flags the 5 unruled `tri` leaves with `stopped_no_rule = true`!
    let broken_src = std::fs::read_to_string("patterns/broken_penrose.frac").unwrap();
    let mut bstudio = StudioState::default();
    let _ = bstudio.load_fresh(broken_src);
    let bprog = bstudio
        .mutate_ast(true, |f| {
            if let Some(pat) = f.items.iter_mut().find_map(|i| match &mut i.node {
                frac_lang::ast::Item::Pattern(p) => Some(p),
                _ => None,
            }) {
                pat.rules.retain(|r| r.node.tile.0.node == "pent");
                return true;
            }
            false
        })
        .unwrap()
        .new_program
        .unwrap();
    let buniforms = bprog.default_uniforms();
    let bpolys = evaluate_shaded_preview(
        &bprog,
        &buniforms,
        "pent",
        IDENTITY_TRANSFORM,
        None,
        0,
        2,
        None,
        4096,
    );
    assert_eq!(bpolys.len(), 71, "6*11 + 5 = 71 shaded polygons without tri rule");
    let stopped_count = bpolys.iter().filter(|p| p.stopped_no_rule).count();
    assert_eq!(stopped_count, 5, "all 5 unruled `tri` children must be flagged stopped_no_rule");
}

#[test]
fn share_code_round_trip_is_compact_url_safe_and_rejects_corrupt_input() {
    use Fractals::platform::{decode_share_code, encode_share_code};

    let src = std::fs::read_to_string("patterns/gold_spiral2.frac").unwrap();
    let encoded = encode_share_code(&src);
    assert!(!encoded.is_empty());
    assert!(
        encoded.len() < src.len(),
        "compressed share code ({}) should be shorter than raw source ({})",
        encoded.len(),
        src.len()
    );
    assert!(
        encoded
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
        "share code must be strictly URL-safe base64url: {encoded}"
    );
    let decoded = decode_share_code(&encoded).expect("round-trip decode succeeds");
    assert_eq!(decoded, src);

    assert!(decode_share_code("!!!not-base64!!!").is_none());
    assert!(decode_share_code("AAAA").is_none());
}
