//! End-to-end tests for frac_lang v2 features:
//! - `struct`, `scheme`, `params`, `use`, `on_split`, `shade`, `let`, `mut fn`
//! - Fixed-width `vec2`/`vec3`/`vec4`/`color` types & math
//! - Arbitrary child-subset blocks (`child a, b`, `child *`, `child !c`)
//! - Exact numerical equivalence of v2 `wa` and `gold_spiral` against v1 patterns
//! - Stage analysis (`GpuOnly` / `AttributeOnly` / `Structural`, `leaf_channels`, `uses_local`)
//! - Printer canonical round-trip stability and v2 diagnostics

use frac_lang::api::{
    evaluate, normalize, parse, EvalConfig, LeafChannel, NormalizeError, ParamStage,
};
use frac_lang::printer::print_file;

fn parse_and_normalize(src: &str) -> frac_lang::api::NormalizedFile {
    let (file, parse_errs) = parse(src);
    assert!(parse_errs.is_empty(), "parse errors: {parse_errs:#?}");
    match normalize(file) {
        Ok(nf) => nf,
        Err(errs) => {
            let msgs: Vec<String> = errs.iter().map(|e| format!("{e}")).collect();
            panic!("normalize errors:\n  {}", msgs.join("\n  "));
        }
    }
}

fn assert_round_trip(src: &str) {
    let (f1, e1) = parse(src);
    assert!(e1.is_empty(), "parse errors: {e1:#?}");
    let p1 = print_file(&f1);
    let (f2, e2) = parse(&p1);
    assert!(e2.is_empty(), "re-parse errors:\n{p1}\nerrors: {e2:#?}");
    let p2 = print_file(&f2);
    assert_eq!(p1, p2, "printer not idempotent");
}

fn assert_trees_equivalent(
    v1: &frac_lang::api::RenderTree,
    v2: &frac_lang::api::RenderTree,
    tol: f64,
) {
    assert_eq!(v1.tiles.len(), v2.tiles.len(), "tile count mismatch");
    for (i, (a, b)) in v1.tiles.iter().zip(v2.tiles.iter()).enumerate() {
        assert_eq!(a.depth, b.depth, "tile {i} depth mismatch");
        assert_eq!(a.polygon.len(), b.polygon.len(), "tile {i} polygon len mismatch");
        for (vi, (pa, pb)) in a.polygon.iter().zip(b.polygon.iter()).enumerate() {
            assert!(
                (pa[0] - pb[0]).abs() < tol && (pa[1] - pb[1]).abs() < tol,
                "tile {i} vertex {vi} mismatch: {pa:?} vs {pb:?}"
            );
        }
        for c in 0..4 {
            assert!(
                (a.color[c] - b.color[c]).abs() < tol,
                "tile {i} color[{c}] mismatch: {:?} vs {:?}",
                a.color,
                b.color
            );
        }
    }
}

const WA_V2: &str = r#"
tile quad {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

tile tri {
    sides 3
    canonical (0, 0) (1, 0) (1, 1)
}

partition quad.quad_split {
    edge m_s = (0.5, 0)
    edge m_e = (1, 0.5)
    edge m_n = (0.5, 1)
    edge m_w = (0, 0.5)

    cut m_s -- m_e
    cut m_e -- m_n
    cut m_n -- m_w
    cut m_w -- m_s
}

partition tri.tri_split {
    edge m_s = (0.5, 0)
    edge m_e = (1, 0.5)
    edge mid = (0.5, 0.5)

    cut mid -- m_s
    cut mid -- m_e
}

scheme DecayingBlend {
    params {
        decay: float(0..1) = 0.6
    }

    state {
        c:      color = rgb(0.0, 0.0, 0.0)
        target: float = 1.0
        factor: float = 1.0
    }

    mut fn mix(tint: color) {
        c = lerp(c, tint, target)
        target = factor * decay
        factor = factor * decay
    }

    mut fn mix_damp(tint: color, rate: float(0..1)) {
        c = lerp(c, tint, target)
        target = lerp(target, factor * decay, rate)
        factor = factor * decay
    }

    mut fn mix_hold(tint: color) {
        c = lerp(c, tint, target)
        factor = factor * decay
    }

    shade {
        rgba(c, 1.0)
    }
}

pattern {
    root quad

    use DecayingBlend as blend {
        decay = 0.6
    }

    shade blend

    rule quad -> quad.quad_split {
        child 0 { blend.mix(rgb(0.5, 0.5, 0.5)) }
        child 1 { blend.mix_hold(rgb(0.6, 0.6, 0.0)) }
        child 2 { blend.mix_damp(rgb(0.0, 0.0, 0.0), rate = 0.1) }
        child 3 { blend.mix(rgb(0.0, 0.0, 0.3)) }
        child 4 { blend.mix_damp(rgb(0.3, 0.2, 0.0), rate = 0.5) }
    }

    rule tri -> tri.tri_split {
        child 0 { blend.mix(rgb(0.8, 0.8, 1.0)) }
        child 1 { blend.mix_damp(rgb(0.0, 0.0, 0.0), rate = 0.1) }
        child 2 { blend.mix(rgb(0.8, 0.5, 0.0)) }
    }
}
"#;

const GOLD_SPIRAL_V2: &str = r#"
tile square {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

tile gold_rect {
    sides 4
    canonical (0, 0) (1.61803398875, 0) (1.61803398875, 1) (0, 1)
}

tile cut_tri {
    sides 3
    canonical (0, 0) (1, 0) (0, 1)
}

tile corner_tri {
    sides 3
    canonical (0, 0) (1, 0) (0, 1)
}

partition gold_rect.gold_split {
    edge top = (1, 0)
    edge bot = (1, 1)

    cut top -- bot
    child 0 = sq : square
    child 1 = rc : gold_rect
}

partition square.corner_cut {
    cut v1 -- v3

    child 0 = corner : cut_tri
    child 1 = inner : corner_tri
}

partition cut_tri.cut_more {
    edge m_s = (0.5, 0.0)
    edge m_w = (0.0, 0.5)
    interior half = (0.25, 0.25)

    cut m_s -- half
    cut m_w -- half
    cut half -- v1
    cut half -- v2

    child 0 = left_cut : cut_tri
    child 1 = corner : corner_tri
    child 2 = inner : corner_tri
    child 3 = right_cut : cut_tri
}

partition corner_tri.sierpinski {
    edge m_s = (0.5, 0.0)
    edge m_w = (0.0, 0.5)
    edge m_ne = (0.5, 0.5)

    cut m_s -- m_w
    cut m_w -- m_ne
    cut m_ne -- m_s

    child 0 = tl : corner_tri
    child 1 = bl : corner_tri
    child 2 = c : corner_tri
    child 3 = tr : corner_tri
}

struct Interval {
    lo: float = 0.0
    hi: float = 1.0

    mut fn step_in(t: float(0..1) = 0.5) {
        hi = lerp(lo, hi, t)
    }

    mut fn step_out(t: float(0..1) = 0.5) {
        lo = lerp(lo, hi, t)
    }

    mut fn step_center(t: float(0..1) = 0.5) {
        let a = lerp(lo, hi, t * 0.5)
        let b = lerp(lo, hi, 1.0 - t * 0.5)
        lo = a
        hi = b
    }

    mut fn split(flip: bool, t: float(0..1) = 0.5) {
        if flip {
            step_out(t)
        } else {
            step_in(t)
        }
    }

    fn mid() -> float {
        (lo + hi) * 0.5
    }
}

scheme BilinearPalette {
    params {
        u0_v0:      color = rgb(0.7, 0.5, 0.0)
        u1_v0:      color = rgb(1.0, 1.0, 1.0)
        u0_v1:      color = rgb(0.0, 0.0, 1.0)
        u1_v1:      color = rgb(0.0, 0.0, 0.2)
        depth_tint: color = rgb(0.0, 0.0, 0.0)
    }

    state {
        u:       Interval
        v:       Interval
        depth_r: float = 1.0
    }

    mut fn darken(rate: float(0..1) = 0.7) {
        depth_r = depth_r * rate
    }

    shade {
        let base = lerp(lerp(u0_v0, u1_v0, u.mid()), lerp(u0_v1, u1_v1, u.mid()), v.mid())
        rgba(lerp(depth_tint, base, depth_r), 1.0)
    }
}

pattern {
    root gold_rect

    use BilinearPalette as pal

    state {
        backwards:   bool = false
        deferred_in: bool = false
    }

    shade pal

    rule gold_rect -> gold_rect.gold_split {
        child sq { pal.u.step_in(0.3) }
        child rc { pal.u.step_out(0.3); alignment = d4.r180 }
    }

    rule square -> square.corner_cut {
        child corner { deferred_in = true }
        child inner  { pal.v.step_out(0.5) }
    }

    rule cut_tri -> cut_tri.cut_more {
        child left_cut, right_cut { pal.v.step_in(0.5) }
        child left_cut            { pal.u.step_in(0.5) }
        child right_cut           { pal.u.step_out(0.5) }
        child corner              { pal.v.step_out(0.5) }
        child inner {
            backwards = true
            if deferred_in {
                pal.v.step_in(0.5)
                pal.v.step_out(0.5)
            } else {
                pal.v.step_out(0.5)
            }
            deferred_in = false
        }
    }

    rule corner_tri -> corner_tri.sierpinski {
        child tl, c  { pal.u.step_center(0.5) }
        child bl     { pal.u.step_in(0.5) }
        child tr     { pal.u.step_out(0.5) }
        child tl     { pal.v.split(!backwards, 0.5) }
        child bl, tr { pal.v.split(backwards, 0.5) }
        child c      { pal.v.step_center(0.5); pal.darken(0.7) }
    }
}
"#;

#[test]
fn wa_v2_matches_v1_exactly() {
    assert_round_trip(WA_V2);
    let v1_src = std::fs::read_to_string("../patterns/wa.frac").expect("read wa.frac");
    let nf_v1 = parse_and_normalize(&v1_src);
    let nf_v2 = parse_and_normalize(WA_V2);

    let cfg = EvalConfig { max_depth: 4, rng_seed: 0, min_size: None };
    let t1 = evaluate(&nf_v1, &cfg);
    let t2 = evaluate(&nf_v2, &cfg);
    assert!(t1.tiles.len() > 100);
    assert_trees_equivalent(&t1, &t2, 1e-9);

    // Stage analysis: blend.decay is read in mut fn (AttributeOnly, never Structural).
    let iface = nf_v2.pattern_interface.as_ref().expect("pattern_interface");
    assert!(!iface.uses_local);
    let decay = iface.params.iter().find(|p| p.name == "blend.decay").expect("blend.decay param");
    assert_eq!(decay.stage, ParamStage::AttributeOnly);
    assert_eq!(decay.range, Some((0.0, 1.0)));
    assert_eq!(iface.leaf_channels, vec![LeafChannel { path: "blend.c".into() }]);
}

#[test]
fn gold_spiral_v2_matches_v1_exactly() {
    assert_round_trip(GOLD_SPIRAL_V2);
    let v1_src = std::fs::read_to_string("../patterns/gold_spiral.frac").expect("read gold_spiral.frac");
    let nf_v1 = parse_and_normalize(&v1_src);
    let nf_v2 = parse_and_normalize(GOLD_SPIRAL_V2);

    let cfg = EvalConfig { max_depth: 5, rng_seed: 0, min_size: None };
    let t1 = evaluate(&nf_v1, &cfg);
    let t2 = evaluate(&nf_v2, &cfg);
    assert!(t1.tiles.len() > 100);
    assert_trees_equivalent(&t1, &t2, 1e-9);

    // Stage analysis on v2: all 5 palette colors are GpuOnly!
    let iface = nf_v2.pattern_interface.as_ref().expect("pattern_interface");
    assert!(!iface.uses_local);
    for pname in ["pal.u0_v0", "pal.u1_v0", "pal.u0_v1", "pal.u1_v1", "pal.depth_tint"] {
        let p = iface.params.iter().find(|p| p.name == pname)
            .unwrap_or_else(|| panic!("missing param {pname}"));
        assert_eq!(p.stage, ParamStage::GpuOnly, "{pname} should be GpuOnly");
    }
    // Only pal.depth_r, pal.u, pal.v are needed at the leaves — backwards & deferred_in excluded!
    let channel_paths: Vec<&str> = iface.leaf_channels.iter().map(|c| c.path.as_str()).collect();
    assert_eq!(channel_paths, vec!["pal.depth_r", "pal.u", "pal.v"]);

    // Even v1 gold_spiral.frac automatically infers its 5 palette vars as GpuOnly!
    let iface_v1 = nf_v1.pattern_interface.as_ref().expect("v1 pattern_interface");
    for pname in ["out_spiral", "in_spiral", "out_edge", "in_edge", "depth_color"] {
        let p = iface_v1.params.iter().find(|p| p.name == pname)
            .unwrap_or_else(|| panic!("v1 missing inferred param {pname}"));
        assert!(p.inferred_from_state);
        assert_eq!(p.stage, ParamStage::GpuOnly);
    }
}

#[test]
fn on_split_and_child_subset_selectors_work() {
    let src = r#"
tile quad {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

partition quad.split {
    edge m_s = (0.5, 0.0)
    edge m_e = (1.0, 0.5)
    edge m_n = (0.5, 1.0)
    edge m_w = (0.0, 0.5)
    interior c = (0.5, 0.5)

    cut c -- m_s
    cut c -- m_e
    cut c -- m_n
    cut c -- m_w

    child 0 = bl
    child 1 = tl
    child 2 = br
    child 3 = tr
}

scheme Counter {
    params {
        step: float(0..1) = 0.25
    }

    state {
        r: float = 0.0
        g: float = 0.0
        b: float = 0.0
    }

    on_split {
        r = r + step
    }

    mut fn bump_g(v: float) { g = g + v }
    mut fn bump_b(v: float) { b = b + v }

    shade {
        rgba(r, g, b, 1.0)
    }
}

pattern {
    root quad
    use Counter as ctr
    shade ctr

    rule quad -> quad.split {
        child *     { ctr.bump_g(0.1) }
        child !tr   { ctr.bump_b(0.2) }
        child bl,tl { ctr.bump_g(0.3) }
    }
}
"#;
    assert_round_trip(src);
    let nf = parse_and_normalize(src);
    let cfg = EvalConfig { max_depth: 1, rng_seed: 0, min_size: None };
    let tree = evaluate(&nf, &cfg);
    assert_eq!(tree.tiles.len(), 4);

    // Every child got on_split (r = 0.25) and child * (g += 0.1).
    // bl(0) and tl(1) got !tr (b = 0.2) and bl,tl (g += 0.3 → 0.4).
    // br(2) got !tr (b = 0.2) and g = 0.1.
    // tr(3) got b = 0.0 and g = 0.1.
    assert!((tree.tiles[0].color[0] - 0.25).abs() < 1e-9);
    assert!((tree.tiles[0].color[1] - 0.40).abs() < 1e-9);
    assert!((tree.tiles[0].color[2] - 0.20).abs() < 1e-9);

    assert!((tree.tiles[1].color[0] - 0.25).abs() < 1e-9);
    assert!((tree.tiles[1].color[1] - 0.40).abs() < 1e-9);
    assert!((tree.tiles[1].color[2] - 0.20).abs() < 1e-9);

    assert!((tree.tiles[2].color[0] - 0.25).abs() < 1e-9);
    assert!((tree.tiles[2].color[1] - 0.10).abs() < 1e-9);
    assert!((tree.tiles[2].color[2] - 0.20).abs() < 1e-9);

    assert!((tree.tiles[3].color[0] - 0.25).abs() < 1e-9);
    assert!((tree.tiles[3].color[1] - 0.10).abs() < 1e-9);
    assert!((tree.tiles[3].color[2] - 0.00).abs() < 1e-9);
}

#[test]
fn local_uv_in_shade_sets_uses_local() {
    let src = r#"
tile quad {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}
partition quad.split {
    cut v0 -- v2
    child 0 = a
    child 1 = b
}
tile tri {
    sides 3
    canonical (0, 0) (1, 0) (1, 1)
}
partition tri.split {
    edge m = (0.5, 0.5)
    cut m -- v1
}
pattern {
    root quad
    params {
        ring: float(0..1) = 0.5
    }
    shade {
        let d = length(local - vec2(0.5, 0.5))
        let k = smoothstep(ring - 0.1, ring + 0.1, d)
        rgba(k, local.x, local.y, 1.0)
    }
    rule quad -> quad.split {}
}
"#;
    assert_round_trip(src);
    let nf = parse_and_normalize(src);
    let iface = nf.pattern_interface.as_ref().unwrap();
    assert!(iface.uses_local, "shade references `local`");
    assert_eq!(iface.params[0].stage, ParamStage::GpuOnly);
}

#[test]
fn v2_diagnostics_catch_errors() {
    // 1. Mutating an immutable param
    let src_imm = r#"
tile q { sides 4 canonical (0,0) (1,0) (1,1) (0,1) }
partition q.s { edge a=(0.5,0) edge b=(0.5,1) cut a -- b }
scheme S {
    params { k: float = 1.0 }
    mut fn bad() { k = 2.0 }
    shade { rgb(k, 0, 0) }
}
pattern { root q use S as s shade s rule q -> q.s {} }
"#;
    let (f, pe) = parse(src_imm);
    assert!(pe.is_empty(), "{pe:#?}");
    let errs = normalize(f).err().unwrap_or_default();
    assert!(errs.iter().any(|e| matches!(e, NormalizeError::ImmutableParam { name, .. } if name == "k")),
        "expected ImmutableParam; got {errs:#?}");

    // 2. Cyclic struct
    let src_cyc = r#"
struct A { b: B }
struct B { a: A }
"#;
    let (f, pe) = parse(src_cyc);
    assert!(pe.is_empty());
    let errs = normalize(f).err().unwrap_or_default();
    assert!(errs.iter().any(|e| matches!(e, NormalizeError::CyclicStruct { .. })),
        "expected CyclicStruct; got {errs:#?}");

    // 3. Mutability mismatch + MissingShade + UnknownParam
    let src_misc = r#"
tile q { sides 4 canonical (0,0) (1,0) (1,1) (0,1) }
partition q.s { edge a=(0.5,0) edge b=(0.5,1) cut a -- b }
scheme NoShade {
    params { x: float = 1.0 }
    state { v: float = 0.0 }
    fn pure_f() -> float { v }
    mut fn mut_f() { v = v + 1.0 }
}
pattern {
    root q
    use NoShade as ns { bogus = 2.0 }
    shade ns
    rule q -> q.s {
        child 0 { ns.pure_f() }
        child 1 { ns.v = ns.mut_f() }
    }
}
"#;
    let (f, pe) = parse(src_misc);
    assert!(pe.is_empty(), "{pe:#?}");
    let errs = normalize(f).err().unwrap_or_default();
    assert!(errs.iter().any(|e| matches!(e, NormalizeError::UnknownParam { name, .. } if name == "bogus")),
        "expected UnknownParam; got {errs:#?}");
    assert!(errs.iter().any(|e| matches!(e, NormalizeError::MissingShade { scheme, .. } if scheme == "NoShade")),
        "expected MissingShade; got {errs:#?}");
    assert!(errs.iter().any(|e| matches!(e, NormalizeError::MutabilityMismatch { expected_mut: true, .. })),
        "expected MutabilityMismatch(true); got {errs:#?}");
    assert!(errs.iter().any(|e| matches!(e, NormalizeError::MutabilityMismatch { expected_mut: false, .. })),
        "expected MutabilityMismatch(false); got {errs:#?}");
}

#[test]
fn gold_spiral2_file_matches_original_v1_exactly() {
    let v1_src = r#"
tile square{
    sides 4
    canonical (0,0) (1,0) (1,1) (0,1)
}
tile gold_rect {
    sides 4
    canonical (0,0) (1.61803398875,0) (1.61803398875,1) (0,1)
}
tile cut_tri {
    sides 3
    canonical (0,0) (1,0) (0,1)
}
partition gold_rect.gold_split {
    edge top = (1,0)
    edge bot = (1,1)
    cut top -- bot
    child 0 = sq : square
    child 1 = rc : gold_rect
}
partition square.corner_cut {
    cut v1 -- v3
    child 0 = corner : cut_tri
    child 1 = inner : cut_tri
}
partition cut_tri.cut_more {
    edge m_s = (0.5, 0.0)
    edge m_w = (0.0, 0.5)
    interior half = (0.25, 0.25)
    cut m_s -- half
    cut m_w -- half
    cut half -- v1
    cut half -- v2
    child 0 = left_cut : cut_tri
    child 1 = corner : cut_tri
    child 2 = inner : cut_tri
    child 3 = right_cut : cut_tri
}
fn step_in(range, t) { [range[0], l_lerp(range, t)] }
fn step_out(range, t) { [l_lerp(range, t), range[1]] }
fn l_lerp(range, t) { lerp(range[0], range[1], t) }
fn avg(range) { (range[0] + range[1])/2 }
fn color_lerp(c1, c2, t) { [lerp(c1[0], c2[0], t), lerp(c1[1], c2[1], t), lerp(c1[2], c2[2], t)] }
fn compound_lerp(c1, c2, c3, c4, t1, t2){ color_lerp(color_lerp(c1, c2, t1), color_lerp(c3, c4, t1), t2) }
fn color_f(out_spiral, in_spiral, out_edge, in_edge, spiral, in) {
    compound_lerp(out_spiral, in_spiral, out_edge, in_edge, avg(spiral), avg(in))
}
pattern {
    root gold_rect
    state {
        out_spiral = [0.7, 0.5, 0]
        in_spiral = [1, 1, 1]
        out_edge = [0, 0.2, 0.8]
        in_edge = [0, 0, 0.2]
        spiral = [0, 1]
        in = [0, 1]
    }
    color (color_f(out_spiral, in_spiral, out_edge, in_edge, spiral, in)[0]?1,
           color_f(out_spiral, in_spiral, out_edge, in_edge, spiral, in)[1]?0,
           color_f(out_spiral, in_spiral, out_edge, in_edge, spiral, in)[2]?1, 1)
    rule gold_rect {
        -> gold_rect.gold_split {
            child sq { spiral = step_in(spiral, 0.3) }
            child rc { spiral = step_out(spiral, 0.3) alignment = d4.r180 }
        }
    }
    rule square {
        -> square.corner_cut {
            child corner {}
            child inner { in = step_out(in, 0.3) alignment = d3.r120 }
        }
    }
    rule cut_tri {
        -> cut_tri.cut_more {
            child corner { in = step_out(in, 0.2) alignment = d3.r120 }
            child inner { in = step_out(in, 0.2) alignment = d3.r120 }
            child left_cut { spiral = step_in(spiral, 0.5) in = step_in(in, 0.9) }
            child right_cut { spiral = step_out(spiral, 0.5) in = step_in(in, 0.9) }
        }
    }
}
"#;

    let v2_src = r#"
tile square { sides 4 canonical (0, 0) (1, 0) (1, 1) (0, 1) }
tile gold_rect { sides 4 canonical (0, 0) (1.61803398875, 0) (1.61803398875, 1) (0, 1) }
tile cut_tri { sides 3 canonical (0, 0) (1, 0) (0, 1) }
partition gold_rect.gold_split { edge top = (1, 0) edge bot = (1, 1) cut top -- bot child 0 = sq : square child 1 = rc : gold_rect }
partition square.corner_cut { cut v1 -- v3 child 0 = corner : cut_tri child 1 = inner : cut_tri }
partition cut_tri.cut_more {
    edge m_s = (0.5, 0.0) edge m_w = (0.0, 0.5) interior half = (0.25, 0.25)
    cut m_s -- half cut m_w -- half cut half -- v1 cut half -- v2
    child 0 = left_cut : cut_tri child 1 = corner : cut_tri child 2 = inner : cut_tri child 3 = right_cut : cut_tri
}
struct Interval {
    lo: float = 0.0
    hi: float = 1.0
    mut fn step_in(t: float(0..1) = 0.5) { hi = lerp(lo, hi, t) }
    mut fn step_out(t: float(0..1) = 0.5) { lo = lerp(lo, hi, t) }
    fn mid() -> float { (lo + hi) * 0.5 }
}
scheme BilinearPalette {
    params {
        out_spiral: color = rgb(0.7, 0.5, 0.0)
        in_spiral:  color = rgb(1.0, 1.0, 1.0)
        out_edge:   color = rgb(0.0, 0.2, 0.8)
        in_edge:    color = rgb(0.0, 0.0, 0.2)
    }
    state { spiral: Interval; in: Interval }
    shade {
        let s = spiral.mid()
        let t = in.mid()
        rgba(lerp(lerp(out_spiral, in_spiral, s), lerp(out_edge, in_edge, s), t), 1.0)
    }
}
pattern {
    root gold_rect
    use BilinearPalette as pal
    shade pal
    rule gold_rect -> gold_rect.gold_split {
        child sq { pal.spiral.step_in(0.3) }
        child rc { pal.spiral.step_out(0.3); alignment = d4.r180 }
    }
    rule square -> square.corner_cut {
        child inner { pal.in.step_out(0.3); alignment = d3.r120 }
    }
    rule cut_tri -> cut_tri.cut_more {
        child corner, inner       { pal.in.step_out(0.2); alignment = d3.r120 }
        child left_cut, right_cut { pal.in.step_in(0.9) }
        child left_cut            { pal.spiral.step_in(0.5) }
        child right_cut           { pal.spiral.step_out(0.5) }
    }
}
"#;
    assert_round_trip(v2_src);

    let nf_v1 = parse_and_normalize(v1_src);
    let nf_v2 = parse_and_normalize(v2_src);

    let cfg = EvalConfig { max_depth: 7, rng_seed: 0, min_size: None };
    let t1 = evaluate(&nf_v1, &cfg);
    let t2 = evaluate(&nf_v2, &cfg);
    assert!(t1.tiles.len() > 2000, "expected >2000 tiles at depth 7, got {}", t1.tiles.len());
    assert_trees_equivalent(&t1, &t2, 1e-9);

    let iface = nf_v2.pattern_interface.as_ref().expect("pattern_interface");
    assert!(!iface.uses_local);
    for pname in ["pal.out_spiral", "pal.in_spiral", "pal.out_edge", "pal.in_edge"] {
        let p = iface.params.iter().find(|p| p.name == pname).unwrap();
        assert_eq!(p.stage, ParamStage::GpuOnly);
    }
    let ch: Vec<&str> = iface.leaf_channels.iter().map(|c| c.path.as_str()).collect();
    assert_eq!(ch, vec!["pal.in", "pal.spiral"]);
}
