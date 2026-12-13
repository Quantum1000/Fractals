//! Pure Ruler & Compass geometric construction helpers and Tile Stamp / Packing
//! logic that emit exact symbolic `.frac` expressions (`lerp`, `foot`,
//! `intersect`, `parallel`, etc.).

use frac_lang::api::{preview_partition, resolve_file_geometry_preview};
use frac_lang::ast::{
    Cut, File, GeomBinOp, GeomPoint, GeomScalar, GeomVertRef, PartitionDecl, PartitionVertex,
    Point, Span, Spanned, VertexKind, VertexRef,
};
use frac_lang::normalizer::geom;

use super::geom_editor::{
    collect_tiles, find_boundary_edge_idx, find_partition_mut, next_vertex_name, round6, round9,
    update_child_binding,
};

const DUMMY_SPAN: Span = Span { start: 0, end: 0 };

/// Controls whether a ruler-and-compass construction emits a face-splitting `cut`,
/// a non-splitting dashed construction `guide` line, or only the constructed point.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ConstructOutput {
    #[default]
    Cut,
    Guide,
    PointOnly,
}

impl ConstructOutput {
    pub fn label(self) -> &'static str {
        match self {
            ConstructOutput::Cut => "Cut",
            ConstructOutput::Guide => "Guide",
            ConstructOutput::PointOnly => "Pt Only",
        }
    }
}

fn vref(name: &str) -> Box<GeomPoint> {
    Box::new(GeomPoint::Ref(GeomVertRef::Local(name.to_string())))
}

/// Probe the resolved coordinates of a symbolic `GeomPoint` expression without mutating `file`.
fn probe_expr_position(
    file: &File,
    part_tile: &str,
    part_name: &str,
    prefix: &str,
    expr: &GeomPoint,
) -> Option<(String, [f64; 2])> {
    let mut probe = file.clone();
    let vname = {
        let p = find_partition_mut(&mut probe, part_tile, part_name)?;
        let nm = next_vertex_name(p, prefix);
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind: VertexKind::Aux,
                name: VertexRef(Spanned::new(nm.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: 0.0, y: 0.0 }, DUMMY_SPAN),
                expr: Some(expr.clone()),
            },
            DUMMY_SPAN,
        ));
        nm
    };
    let resolved = resolve_file_geometry_preview(&probe);
    let pos = resolved.items.iter().find_map(|i| match &i.node {
        frac_lang::ast::Item::Partition(p)
            if p.tile.0.node == part_tile && p.name.0.node == part_name =>
        {
            p.vertices
                .iter()
                .find(|v| v.node.name.0.node == vname)
                .map(|v| [v.node.pos.node.x, v.node.pos.node.y])
        }
        _ => None,
    })?;
    if !pos[0].is_finite() || !pos[1].is_finite() {
        return None;
    }
    Some((vname, pos))
}

fn classify_vertex_kind(pos: [f64; 2], parent_poly: &[[f64; 2]], prefer_aux: bool) -> VertexKind {
    if prefer_aux {
        return VertexKind::Aux;
    }
    if point_strictly_on_boundary(pos, parent_poly) {
        VertexKind::Edge
    } else if point_in_poly_strict(pos, parent_poly) {
        VertexKind::Interior
    } else {
        VertexKind::Aux
    }
}

/// Ensure vertex `name` is valid as a cut endpoint (canonical `vN`, `Edge`, or `Interior`).
/// Upgrades an `Aux` vertex to `Edge` or `Interior` if it lies on or inside `parent_poly`.
/// Returns `false` if the vertex lies strictly outside `parent_poly`.
fn ensure_cut_ready(p: &mut PartitionDecl, name: &str, parent_poly: &[[f64; 2]]) -> bool {
    let Some(pv) = p.vertices.iter_mut().find(|v| v.node.name.0.node == name) else {
        // Canonical boundary corner (`v0..vN`)
        return true;
    };
    if pv.node.kind != VertexKind::Aux {
        return true;
    }
    let pos = [pv.node.pos.node.x, pv.node.pos.node.y];
    if point_strictly_on_boundary(pos, parent_poly) {
        pv.node.kind = VertexKind::Edge;
        true
    } else if point_in_poly_strict(pos, parent_poly) {
        pv.node.kind = VertexKind::Interior;
        true
    } else {
        false
    }
}

fn push_unique_segment(list: &mut Vec<Spanned<Cut>>, from: &str, to: &str) -> bool {
    if from == to {
        return false;
    }
    let dup = list.iter().any(|c| {
        let a = &c.node.from.0.node;
        let b = &c.node.to.0.node;
        (a == from && b == to) || (a == to && b == from)
    });
    if dup {
        return false;
    }
    list.push(Spanned::new(
        Cut {
            from: VertexRef(Spanned::new(from.to_string(), DUMMY_SPAN)),
            to: VertexRef(Spanned::new(to.to_string(), DUMMY_SPAN)),
            curve: frac_lang::ast::EdgeCurve::Line,
        },
        DUMMY_SPAN,
    ));
    true
}

fn emit_constructed_segment(
    p: &mut PartitionDecl,
    parent_poly: &[[f64; 2]],
    from: &str,
    to: &str,
    emit: ConstructOutput,
) {
    match emit {
        ConstructOutput::PointOnly => {}
        ConstructOutput::Guide => {
            push_unique_segment(&mut p.guides, from, to);
        }
        ConstructOutput::Cut => {
            if ensure_cut_ready(p, from, parent_poly) && ensure_cut_ready(p, to, parent_poly) {
                push_unique_segment(&mut p.cuts, from, to);
            } else {
                // Endpoint lies outside the parent polygon — emit a guide line instead of an invalid cut.
                push_unique_segment(&mut p.guides, from, to);
            }
        }
    }
}

/// Add a non-splitting construction guide line `guide from -- to` (deduplicated).
pub fn add_guide_line(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    from: &str,
    to: &str,
) -> bool {
    let Some(p) = find_partition_mut(file, part_tile, part_name) else {
        return false;
    };
    push_unique_segment(&mut p.guides, from, to)
}

/// Promote `guides[guide_idx]` into a face-splitting `cut`, auto-promoting any `aux`
/// endpoints that lie on or inside `parent_poly` to `edge` or `interior`.
pub fn convert_guide_to_cut(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    guide_idx: usize,
) -> bool {
    let Some(p) = find_partition_mut(file, part_tile, part_name) else {
        return false;
    };
    if guide_idx >= p.guides.len() {
        return false;
    }
    let from = p.guides[guide_idx].node.from.0.node.clone();
    let to = p.guides[guide_idx].node.to.0.node.clone();
    if !ensure_cut_ready(p, &from, parent_poly) || !ensure_cut_ready(p, &to, parent_poly) {
        return false;
    }
    p.guides.remove(guide_idx);
    push_unique_segment(&mut p.cuts, &from, &to);
    true
}

/// Demote `cuts[cut_idx]` into a non-splitting dashed construction `guide` line.
pub fn convert_cut_to_guide(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    cut_idx: usize,
) -> bool {
    let Some(p) = find_partition_mut(file, part_tile, part_name) else {
        return false;
    };
    if cut_idx >= p.cuts.len() {
        return false;
    }
    let cut = p.cuts.remove(cut_idx);
    push_unique_segment(&mut p.guides, &cut.node.from.0.node, &cut.node.to.0.node);
    true
}

/// Build an exact symbolic `GeomScalar` for common smart ratios (`1/4`, `1/3`, `1 - 1/phi`, `1/2`, `1/phi`, `2/3`, `3/4`).
pub fn smart_ratio_scalar(ratio: f64) -> GeomScalar {
    let near = |target: f64| (ratio - target).abs() < 1e-3;
    if near(0.25) {
        GeomScalar::BinOp {
            op: GeomBinOp::Div,
            lhs: Box::new(GeomScalar::Number(1.0)),
            rhs: Box::new(GeomScalar::Number(4.0)),
        }
    } else if near(1.0 / 3.0) {
        GeomScalar::BinOp {
            op: GeomBinOp::Div,
            lhs: Box::new(GeomScalar::Number(1.0)),
            rhs: Box::new(GeomScalar::Number(3.0)),
        }
    } else if near(0.3819660112501051) {
        GeomScalar::BinOp {
            op: GeomBinOp::Sub,
            lhs: Box::new(GeomScalar::Number(1.0)),
            rhs: Box::new(GeomScalar::BinOp {
                op: GeomBinOp::Div,
                lhs: Box::new(GeomScalar::Number(1.0)),
                rhs: Box::new(GeomScalar::Ident("phi".into())),
            }),
        }
    } else if near(0.5) {
        GeomScalar::Number(0.5)
    } else if near(0.6180339887498949) {
        GeomScalar::BinOp {
            op: GeomBinOp::Div,
            lhs: Box::new(GeomScalar::Number(1.0)),
            rhs: Box::new(GeomScalar::Ident("phi".into())),
        }
    } else if near(2.0 / 3.0) {
        GeomScalar::BinOp {
            op: GeomBinOp::Div,
            lhs: Box::new(GeomScalar::Number(2.0)),
            rhs: Box::new(GeomScalar::Number(3.0)),
        }
    } else if near(0.75) {
        GeomScalar::BinOp {
            op: GeomBinOp::Div,
            lhs: Box::new(GeomScalar::Number(3.0)),
            rhs: Box::new(GeomScalar::Number(4.0)),
        }
    } else {
        GeomScalar::Number(round6(ratio))
    }
}

/// Add a symbolic `edge e = lerp(v_i, v_{i+1}, t_expr)` vertex onto boundary edge `edge_idx`.
pub fn add_edge_point_expr(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    edge_idx: usize,
    t_expr: GeomScalar,
) -> Option<String> {
    let n = parent_poly.len();
    if n < 3 || edge_idx >= n {
        return None;
    }
    let v_a = format!("v{edge_idx}");
    let v_b = format!("v{}", (edge_idx + 1) % n);
    let expr = GeomPoint::Lerp {
        a: vref(&v_a),
        b: vref(&v_b),
        t: Box::new(t_expr),
    };
    let name = {
        let p = find_partition_mut(file, part_tile, part_name)?;
        let nm = next_vertex_name(p, "e");
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind: VertexKind::Edge,
                name: VertexRef(Spanned::new(nm.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: 0.0, y: 0.0 }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
        nm
    };
    *file = resolve_file_geometry_preview(file);
    Some(name)
}

/// Divide parent boundary edge `edge_idx` into `n` equal segments (`n >= 2`),
/// emitting exact symbolic `lerp(v_i, v_{i+1}, k / n)` edge vertices.
pub fn divide_boundary_edge(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    edge_idx: usize,
    n: usize,
) -> bool {
    if n < 2 || edge_idx >= parent_poly.len() {
        return false;
    }
    for k in 1..n {
        let t_expr = GeomScalar::BinOp {
            op: GeomBinOp::Div,
            lhs: Box::new(GeomScalar::Number(k as f64)),
            rhs: Box::new(GeomScalar::Number(n as f64)),
        };
        if add_edge_point_expr(file, part_tile, part_name, parent_poly, edge_idx, t_expr).is_none() {
            return false;
        }
    }
    true
}

/// Construct perpendicular altitude foot `foot(from_vert, line_a -- line_b)` with
/// configurable output (`Cut`, `Guide`, or `PointOnly`).
pub fn construct_foot_line(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    from_vert: &str,
    line_a: &str,
    line_b: &str,
    emit: ConstructOutput,
) -> Option<String> {
    let expr = GeomPoint::Foot {
        p: vref(from_vert),
        a: vref(line_a),
        b: vref(line_b),
    };
    let (vname, foot_pos) = probe_expr_position(file, part_tile, part_name, "f", &expr)?;
    let kind = classify_vertex_kind(foot_pos, parent_poly, emit == ConstructOutput::Guide);

    {
        let p = find_partition_mut(file, part_tile, part_name)?;
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind,
                name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: foot_pos[0], y: foot_pos[1] }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
        emit_constructed_segment(p, parent_poly, from_vert, &vname, emit);
    }
    *file = resolve_file_geometry_preview(file);
    Some(vname)
}

/// Construct perpendicular altitude foot `foot(from_vert, line_a -- line_b)`.
/// Automatically classifies as `Edge` if the foot lands on a parent boundary edge,
/// otherwise `Interior`, and optionally connects `cut from_vert -- <foot>`.
pub fn construct_foot_cut(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    from_vert: &str,
    line_a: &str,
    line_b: &str,
    add_cut: bool,
) -> Option<String> {
    construct_foot_line(
        file,
        part_tile,
        part_name,
        parent_poly,
        from_vert,
        line_a,
        line_b,
        if add_cut {
            ConstructOutput::Cut
        } else {
            ConstructOutput::PointOnly
        },
    )
}

/// Construct the symbolic midpoint `mid(a, b)` of two vertices (or endpoints of a segment).
pub fn construct_midpoint(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    a: &str,
    b: &str,
    prefer_aux: bool,
) -> Option<String> {
    if a == b {
        return None;
    }
    let expr = GeomPoint::Mid(vref(a), vref(b));
    let (vname, pos) = probe_expr_position(file, part_tile, part_name, "m", &expr)?;
    let kind = classify_vertex_kind(pos, parent_poly, prefer_aux);
    {
        let p = find_partition_mut(file, part_tile, part_name)?;
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind,
                name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: pos[0], y: pos[1] }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
    }
    *file = resolve_file_geometry_preview(file);
    Some(vname)
}

/// Construct the symbolic intersection `intersect(a -- b, c -- d)` of ANY two lines
/// (boundary edges, cuts, or guide lines). Classifies as `Edge` / `Interior` / `Aux` automatically.
pub fn construct_line_intersection(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    a: &str,
    b: &str,
    c: &str,
    d: &str,
    prefer_aux: bool,
) -> Option<String> {
    let expr = GeomPoint::Intersect {
        a: vref(a),
        b: vref(b),
        c: vref(c),
        d: vref(d),
    };
    let (vname, pos) = probe_expr_position(file, part_tile, part_name, "x", &expr)?;
    let kind = classify_vertex_kind(pos, parent_poly, prefer_aux);
    {
        let p = find_partition_mut(file, part_tile, part_name)?;
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind,
                name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: pos[0], y: pos[1] }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
    }
    *file = resolve_file_geometry_preview(file);
    Some(vname)
}

/// Construct the symbolic intersection `interior x = intersect(a -- b, c -- d)` of two cuts.
pub fn construct_cut_intersection(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    cut1_idx: usize,
    cut2_idx: usize,
) -> Option<String> {
    if cut1_idx == cut2_idx {
        return None;
    }
    let (a, b, c, d) = {
        let p = find_partition_mut(file, part_tile, part_name)?;
        let c1 = p.cuts.get(cut1_idx)?;
        let c2 = p.cuts.get(cut2_idx)?;
        (
            c1.node.from.0.node.clone(),
            c1.node.to.0.node.clone(),
            c2.node.from.0.node.clone(),
            c2.node.to.0.node.clone(),
        )
    };
    let expr = GeomPoint::Intersect {
        a: vref(&a),
        b: vref(&b),
        c: vref(&c),
        d: vref(&d),
    };
    let vname = {
        let p = find_partition_mut(file, part_tile, part_name)?;
        let nm = next_vertex_name(p, "x");
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind: VertexKind::Interior,
                name: VertexRef(Spanned::new(nm.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: 0.0, y: 0.0 }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
        nm
    };
    *file = resolve_file_geometry_preview(file);
    Some(vname)
}

/// Construct a line through `through_vert` parallel to `ref_a -- ref_b`, ending at
/// `target_a -- target_b` via `parallel(P, A -- B, E0 -- E1)`.
#[allow(clippy::too_many_arguments)]
pub fn construct_parallel_line(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    through_vert: &str,
    ref_a: &str,
    ref_b: &str,
    target_a: &str,
    target_b: &str,
    emit: ConstructOutput,
) -> Option<String> {
    let expr = GeomPoint::Parallel {
        p: vref(through_vert),
        a: vref(ref_a),
        b: vref(ref_b),
        e0: vref(target_a),
        e1: vref(target_b),
    };
    let (vname, pos) = probe_expr_position(file, part_tile, part_name, "q", &expr)?;
    let kind = classify_vertex_kind(pos, parent_poly, emit == ConstructOutput::Guide);
    {
        let p = find_partition_mut(file, part_tile, part_name)?;
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind,
                name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: pos[0], y: pos[1] }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
        emit_constructed_segment(p, parent_poly, through_vert, &vname, emit);
    }
    *file = resolve_file_geometry_preview(file);
    Some(vname)
}

/// Construct a cut through `through_vert` parallel to `ref_a -- ref_b`, ending at
/// boundary edge `target_edge_idx` via `edge q = parallel(P, A -- B, v_k -- v_{k+1})`.
pub fn construct_parallel_cut(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    through_vert: &str,
    ref_a: &str,
    ref_b: &str,
    target_edge_idx: usize,
) -> Option<String> {
    let n = parent_poly.len();
    if n < 3 || target_edge_idx >= n {
        return None;
    }
    let e0 = format!("v{target_edge_idx}");
    let e1 = format!("v{}", (target_edge_idx + 1) % n);
    construct_parallel_line(
        file,
        part_tile,
        part_name,
        parent_poly,
        through_vert,
        ref_a,
        ref_b,
        &e0,
        &e1,
        ConstructOutput::Cut,
    )
}

/// Construct the exact internal angle bisector of `∠ a - apex - c` landing on segment `a -- c`
/// using the Angle Bisector Theorem:
/// `lerp(a, c, dist(apex, a) / (dist(apex, a) + dist(apex, c)))`.
pub fn construct_angle_bisector(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    a: &str,
    apex: &str,
    c: &str,
    emit: ConstructOutput,
) -> Option<String> {
    if a == apex || c == apex || a == c {
        return None;
    }
    let da = GeomScalar::Dist(vref(apex), vref(a));
    let dc = GeomScalar::Dist(vref(apex), vref(c));
    let t = GeomScalar::BinOp {
        op: GeomBinOp::Div,
        lhs: Box::new(da.clone()),
        rhs: Box::new(GeomScalar::BinOp {
            op: GeomBinOp::Add,
            lhs: Box::new(da),
            rhs: Box::new(dc),
        }),
    };
    let expr = GeomPoint::Lerp {
        a: vref(a),
        b: vref(c),
        t: Box::new(t),
    };
    let (vname, pos) = probe_expr_position(file, part_tile, part_name, "b", &expr)?;
    let kind = classify_vertex_kind(pos, parent_poly, emit == ConstructOutput::Guide);
    {
        let p = find_partition_mut(file, part_tile, part_name)?;
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind,
                name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: pos[0], y: pos[1] }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
        emit_constructed_segment(p, parent_poly, apex, &vname, emit);
    }
    *file = resolve_file_geometry_preview(file);
    Some(vname)
}

/// Construct a compass circle–line intersection:
/// `circle_line(center, dist(center, rad_pt), line_a -- line_b, ±)`.
#[allow(clippy::too_many_arguments)]
pub fn construct_circle_line(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    center: &str,
    rad_pt: &str,
    line_a: &str,
    line_b: &str,
    sign: i8,
    emit: ConstructOutput,
) -> Option<String> {
    let expr = GeomPoint::CircleLine {
        c: vref(center),
        r: Box::new(GeomScalar::Dist(vref(center), vref(rad_pt))),
        a: vref(line_a),
        b: vref(line_b),
        sign: if sign < 0 { -1 } else { 1 },
    };
    let (vname, pos) = probe_expr_position(file, part_tile, part_name, "c", &expr)?;
    let kind = classify_vertex_kind(pos, parent_poly, emit == ConstructOutput::Guide);
    {
        let p = find_partition_mut(file, part_tile, part_name)?;
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind,
                name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: pos[0], y: pos[1] }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
        emit_constructed_segment(p, parent_poly, center, &vname, emit);
    }
    *file = resolve_file_geometry_preview(file);
    Some(vname)
}

/// Construct a compass circle–circle intersection:
/// `circle_hit(c1, dist(c1, r1_pt), c2, dist(c2, r2_pt), ±)`.
#[allow(clippy::too_many_arguments)]
pub fn construct_circle_circle(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    c1: &str,
    r1_pt: &str,
    c2: &str,
    r2_pt: &str,
    sign: i8,
    emit: ConstructOutput,
) -> Option<String> {
    let expr = GeomPoint::CircleHit {
        c1: vref(c1),
        r1: Box::new(GeomScalar::Dist(vref(c1), vref(r1_pt))),
        c2: vref(c2),
        r2: Box::new(GeomScalar::Dist(vref(c2), vref(r2_pt))),
        sign: if sign < 0 { -1 } else { 1 },
    };
    let (vname, pos) = probe_expr_position(file, part_tile, part_name, "c", &expr)?;
    let kind = classify_vertex_kind(pos, parent_poly, emit == ConstructOutput::Guide);
    {
        let p = find_partition_mut(file, part_tile, part_name)?;
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind,
                name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: pos[0], y: pos[1] }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
        emit_constructed_segment(p, parent_poly, c1, &vname, emit);
        if emit != ConstructOutput::PointOnly {
            emit_constructed_segment(p, parent_poly, c2, &vname, emit);
        }
    }
    *file = resolve_file_geometry_preview(file);
    Some(vname)
}

/// Construct a rotated point `rot(target_pt, origin, deg(angle_deg))`.
#[allow(clippy::too_many_arguments)]
pub fn construct_rotated_point(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    origin: &str,
    target_pt: &str,
    angle_deg: f64,
    emit: ConstructOutput,
) -> Option<String> {
    if origin == target_pt {
        return None;
    }
    let expr = GeomPoint::Rot {
        p: vref(target_pt),
        origin: vref(origin),
        angle: Box::new(GeomScalar::Call {
            func: "deg".into(),
            args: vec![GeomScalar::Number(round6(angle_deg))],
        }),
    };
    let (vname, pos) = probe_expr_position(file, part_tile, part_name, "r", &expr)?;
    let kind = classify_vertex_kind(pos, parent_poly, emit == ConstructOutput::Guide);
    {
        let p = find_partition_mut(file, part_tile, part_name)?;
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind,
                name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: pos[0], y: pos[1] }, DUMMY_SPAN),
                expr: Some(expr),
            },
            DUMMY_SPAN,
        ));
        emit_constructed_segment(p, parent_poly, origin, &vname, emit);
    }
    *file = resolve_file_geometry_preview(file);
    Some(vname)
}

// ---------------------------------------------------------------------------
// Pure live-preview geometry helpers (canonical coordinates)
// ---------------------------------------------------------------------------

pub fn preview_line_intersection(
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    d: [f64; 2],
) -> Option<[f64; 2]> {
    let r = geom::sub(b, a);
    let s = geom::sub(d, c);
    let denom = geom::cross(r, s);
    if denom.abs() < 1e-12 {
        return None;
    }
    let t = geom::cross(geom::sub(c, a), s) / denom;
    let pt = geom::add(a, geom::scale(r, t));
    if pt[0].is_finite() && pt[1].is_finite() {
        Some(pt)
    } else {
        None
    }
}

pub fn preview_parallel_hit(
    p: [f64; 2],
    ref_a: [f64; 2],
    ref_b: [f64; 2],
    e0: [f64; 2],
    e1: [f64; 2],
) -> Option<[f64; 2]> {
    let dir = geom::sub(ref_b, ref_a);
    preview_line_intersection(p, geom::add(p, dir), e0, e1)
}

pub fn preview_angle_bisector_hit(a: [f64; 2], apex: [f64; 2], c: [f64; 2]) -> Option<[f64; 2]> {
    let da = geom::dist(apex, a);
    let dc = geom::dist(apex, c);
    let sum = da + dc;
    if sum < 1e-12 {
        return None;
    }
    Some(geom::lerp(a, c, da / sum))
}

/// Returns `(neg_pt, pos_pt)` matching `geom_eval.rs`'s `CircleLine` sign convention (`-` vs `+`).
pub fn preview_circle_line_hits(
    c: [f64; 2],
    rad: f64,
    a: [f64; 2],
    b: [f64; 2],
) -> Option<([f64; 2], [f64; 2])> {
    let ab = geom::sub(b, a);
    let len = geom::dot(ab, ab).sqrt();
    if len < 1e-12 || rad <= 1e-12 {
        return None;
    }
    let dir = geom::scale(ab, 1.0 / len);
    let t = geom::dot(geom::sub(c, a), dir);
    let foot = geom::add(a, geom::scale(dir, t));
    let dsq = geom::dist_sq(c, foot);
    if dsq > rad * rad + 1e-9 {
        return None;
    }
    let h = (rad * rad - dsq).max(0.0).sqrt();
    let neg = geom::add(foot, geom::scale(dir, -h));
    let pos = geom::add(foot, geom::scale(dir, h));
    Some((neg, pos))
}

/// Returns `(neg_pt, pos_pt)` matching `geom_eval.rs`'s `CircleHit` sign convention (`-` vs `+`).
pub fn preview_circle_circle_hits(
    p1: [f64; 2],
    r1: f64,
    p2: [f64; 2],
    r2: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let d = geom::dist(p1, p2);
    if d < 1e-12 || r1 <= 1e-12 || r2 <= 1e-12 {
        return None;
    }
    if d > r1 + r2 + 1e-9 || d < (r1 - r2).abs() - 1e-9 {
        return None;
    }
    let a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
    let h = (r1 * r1 - a * a).max(0.0).sqrt();
    let dir = geom::scale(geom::sub(p2, p1), 1.0 / d);
    let perp = [-dir[1], dir[0]];
    let mid = geom::add(p1, geom::scale(dir, a));
    let neg = geom::add(mid, geom::scale(perp, -h));
    let pos = geom::add(mid, geom::scale(perp, h));
    Some((neg, pos))
}

pub fn preview_rotated_point(origin: [f64; 2], target: [f64; 2], angle_deg: f64) -> [f64; 2] {
    let rad = angle_deg.to_radians();
    let rel = geom::sub(target, origin);
    geom::add(origin, geom::rotate(rel, rad))
}

/// Compute the vertices of a regular `sides`-gon whose first edge is `p0 -> p1`.
/// When `flipped` is false, turns counter-clockwise (`+2π/sides`); when true, turns clockwise.
pub fn compute_regular_ngon_from_edge(
    p0: [f64; 2],
    p1: [f64; 2],
    sides: usize,
    flipped: bool,
) -> Option<Vec<[f64; 2]>> {
    if sides < 3 {
        return None;
    }
    let mut step = geom::sub(p1, p0);
    if geom::dot(step, step) < 1e-12 {
        return None;
    }
    let turn = std::f64::consts::TAU / (sides as f64) * if flipped { -1.0 } else { 1.0 };
    let mut pts = Vec::with_capacity(sides);
    pts.push(p0);
    pts.push(p1);
    for _ in 2..sides {
        step = geom::rotate(step, turn);
        let prev = *pts.last().unwrap();
        pts.push(geom::add(prev, step));
    }
    Some(pts)
}

/// Compute the 2-point edge-snapped world polygon of `stamp_canonical` when its canonical
/// edge `edge_idx -> (edge_idx+1)%n` is mapped by uniform scale + rotation (and optional mirror
/// reflection across the edge if `flipped == true`) onto `p0 -> p1`.
pub fn compute_stamp_polygon(
    stamp_canonical: &[[f64; 2]],
    edge_idx: usize,
    flipped: bool,
    p0: [f64; 2],
    p1: [f64; 2],
) -> Option<Vec<[f64; 2]>> {
    let n = stamp_canonical.len();
    if n < 3 {
        return None;
    }
    let ei = edge_idx % n;
    let a = stamp_canonical[ei];
    let b = stamp_canonical[(ei + 1) % n];
    let ab = geom::sub(b, a);
    let len_ab = geom::dot(ab, ab).sqrt();
    let dst = geom::sub(p1, p0);
    let len_dst = geom::dot(dst, dst).sqrt();
    if len_ab < 1e-9 || len_dst < 1e-6 {
        return None;
    }

    let scale = len_dst / len_ab;
    let u_src = [ab[0] / len_ab, ab[1] / len_ab];
    let v_src = [-u_src[1], u_src[0]];
    let u_dst = [dst[0] / len_dst, dst[1] / len_dst];
    let v_dst = if flipped {
        [u_dst[1], -u_dst[0]]
    } else {
        [-u_dst[1], u_dst[0]]
    };

    let mut out = Vec::with_capacity(n);
    for &pt in stamp_canonical {
        let rel = geom::sub(pt, a);
        let lx = geom::dot(rel, u_src) * scale;
        let ly = geom::dot(rel, v_src) * scale;
        out.push([
            p0[0] + lx * u_dst[0] + ly * v_dst[0],
            p0[1] + lx * u_dst[1] + ly * v_dst[1],
        ]);
    }
    Some(out)
}

/// Commit a stamped polygon `stamped_poly` into partition `(part_tile, part_name)`:
/// - Reuses any existing canonical or partition vertex within `1e-3`.
/// - Creates `Edge` vertices (as symbolic `lerp(v_i, v_{i+1}, t)`!) for stamped corners
///   on the parent boundary and `Interior` vertices for interior corners.
/// - Adds `cut` segments for every non-boundary edge of `stamped_poly` (skipping duplicates).
/// - Binds explicit `: <stamp_tile_name>` on the newly formed child face whose centroid
///   matches `stamped_poly`.
pub fn commit_tile_stamp(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    parent_poly: &[[f64; 2]],
    stamp_tile_name: &str,
    stamped_poly: &[[f64; 2]],
) -> bool {
    let n_stamp = stamped_poly.len();
    if n_stamp < 3 || parent_poly.len() < 3 {
        return false;
    }

    // Snapshot existing `child N = ... : ...` bindings by face centroid + arity BEFORE
    // adding new cuts, so inserting new faces never shifts an existing `: tile` override
    // onto a different face (such as a newly formed gap triangle).
    let prev_bindings: Vec<([f64; 2], usize, Option<frac_lang::ast::ChildNameRef>, Option<frac_lang::ast::TileRef>)> = {
        let tiles_before = collect_tiles(file);
        if let Some(p_before) = super::geom_editor::find_partition(file, part_tile, part_name) {
            let pv_before = preview_partition(p_before, parent_poly, &tiles_before);
            p_before
                .child_names
                .iter()
                .filter_map(|cn| {
                    let f = pv_before.faces.iter().find(|f| f.index == cn.node.index.node)?;
                    Some((
                        geom::centroid(&f.polygon),
                        f.polygon.len(),
                        cn.node.name.clone(),
                        cn.node.tile_override.clone(),
                    ))
                })
                .collect()
        } else {
            Vec::new()
        }
    };

    let mut corner_names: Vec<String> = Vec::with_capacity(n_stamp);
    {
        let Some(p) = find_partition_mut(file, part_tile, part_name) else {
            return false;
        };

        for &sp in stamped_poly {
            // 1. Check canonical corners
            if let Some(ci) = parent_poly.iter().position(|&cp| geom::dist(cp, sp) < 1e-3) {
                corner_names.push(format!("v{ci}"));
                continue;
            }
            // 2. Check existing partition vertices
            if let Some(existing) = p
                .vertices
                .iter()
                .find(|v| geom::dist([v.node.pos.node.x, v.node.pos.node.y], sp) < 1e-3)
            {
                corner_names.push(existing.node.name.0.node.clone());
                continue;
            }
            // 3. Create new Edge (symbolic lerp!) or Interior vertex
            if point_strictly_on_boundary(sp, parent_poly) {
                let ei = find_boundary_edge_idx(sp, parent_poly).unwrap_or(0);
                let n = parent_poly.len();
                let a = parent_poly[ei];
                let b = parent_poly[(ei + 1) % n];
                let ab = geom::sub(b, a);
                let t = (geom::dot(geom::sub(sp, a), ab) / geom::dot(ab, ab).max(1e-12)).clamp(0.005, 0.995);
                let nm = next_vertex_name(p, "s");
                let expr = GeomPoint::Lerp {
                    a: vref(&format!("v{ei}")),
                    b: vref(&format!("v{}", (ei + 1) % n)),
                    t: Box::new(smart_ratio_scalar(t)),
                };
                p.vertices.push(Spanned::new(
                    PartitionVertex {
                        kind: VertexKind::Edge,
                        name: VertexRef(Spanned::new(nm.clone(), DUMMY_SPAN)),
                        pos: Spanned::new(Point { x: sp[0], y: sp[1] }, DUMMY_SPAN),
                        expr: Some(expr),
                    },
                    DUMMY_SPAN,
                ));
                corner_names.push(nm);
            } else {
                let nm = next_vertex_name(p, "s");
                p.vertices.push(Spanned::new(
                    PartitionVertex {
                        kind: VertexKind::Interior,
                        name: VertexRef(Spanned::new(nm.clone(), DUMMY_SPAN)),
                        pos: Spanned::new(Point { x: round9(sp[0]), y: round9(sp[1]) }, DUMMY_SPAN),
                        expr: None,
                    },
                    DUMMY_SPAN,
                ));
                corner_names.push(nm);
            }
        }

        // Add cut segments for every edge of the stamped polygon that does not lie along a parent boundary edge
        for i in 0..n_stamp {
            let j = (i + 1) % n_stamp;
            let pa = stamped_poly[i];
            let pb = stamped_poly[j];
            let mid = geom::lerp(pa, pb, 0.5);
            if point_on_any_boundary(mid, parent_poly) {
                continue;
            }
            let na = &corner_names[i];
            let nb = &corner_names[j];
            if na == nb {
                continue;
            }
            let dup = p.cuts.iter().any(|c| {
                let f = &c.node.from.0.node;
                let t = &c.node.to.0.node;
                (f == na && t == nb) || (f == nb && t == na)
            });
            if !dup {
                p.cuts.push(Spanned::new(
                    Cut {
                        from: VertexRef(Spanned::new(na.clone(), DUMMY_SPAN)),
                        to: VertexRef(Spanned::new(nb.clone(), DUMMY_SPAN)),
                        curve: frac_lang::ast::EdgeCurve::Line,
                    },
                    DUMMY_SPAN,
                ));
            }
        }
    }

    // Resolve, remap any preserved `child_names` by centroid+arity, and bind `: stamp_tile_name`
    // on the newly stamped face if automatic matching didn't already pick `stamp_tile_name`.
    *file = resolve_file_geometry_preview(file);
    let tiles = collect_tiles(file);
    if let Some(part_decl) = super::geom_editor::find_partition(file, part_tile, part_name) {
        let mut clean_part = part_decl.clone();
        clean_part.child_names.clear();
        let pv = preview_partition(&clean_part, parent_poly, &tiles);

        // 1. Re-attach preserved child bindings to their updated indices (matching centroid + arity)
        let mut remapped: Vec<Spanned<frac_lang::ast::ChildName>> = Vec::new();
        for (old_c, old_arity, old_name, old_override) in prev_bindings {
            if let Some(nf) = pv
                .faces
                .iter()
                .filter(|f| f.polygon.len() == old_arity)
                .min_by(|a, b| {
                    geom::dist(geom::centroid(&a.polygon), old_c)
                        .total_cmp(&geom::dist(geom::centroid(&b.polygon), old_c))
                })
            {
                if geom::dist(geom::centroid(&nf.polygon), old_c) < 0.02
                    && !remapped.iter().any(|cn| cn.node.index.node == nf.index)
                {
                    remapped.push(Spanned::new(
                        frac_lang::ast::ChildName {
                            index: Spanned::new(nf.index, DUMMY_SPAN),
                            name: old_name,
                            tile_override: old_override,
                        },
                        DUMMY_SPAN,
                    ));
                }
            }
        }
        remapped.sort_by_key(|cn| cn.node.index.node);
        if let Some(p_mut) = find_partition_mut(file, part_tile, part_name) {
            p_mut.child_names = remapped;
        }

        // 2. Bind `: stamp_tile_name` on the newly stamped face when disambiguation is needed
        let target_c = geom::centroid(stamped_poly);
        if let Some(best_face) = pv
            .faces
            .iter()
            .filter(|f| f.polygon.len() == n_stamp)
            .min_by(|a, b| {
                geom::dist(geom::centroid(&a.polygon), target_c)
                    .total_cmp(&geom::dist(geom::centroid(&b.polygon), target_c))
            })
        {
            if geom::dist(geom::centroid(&best_face.polygon), target_c) < 0.05 {
                let needs_override = best_face.matched_tile.as_deref() != Some(stamp_tile_name)
                    || tiles.iter().filter(|(_, p)| p.len() == n_stamp).count() > 1;
                if needs_override {
                    let idx = best_face.index;
                    update_child_binding(
                        file,
                        part_tile,
                        part_name,
                        idx,
                        None,
                        Some(Some(stamp_tile_name.to_string())),
                    );
                }
            }
        }
    }
    true
}

fn point_on_any_boundary(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ab = geom::sub(b, a);
        let len = geom::dot(ab, ab).sqrt();
        if len < 1e-12 {
            continue;
        }
        let ap = geom::sub(pt, a);
        let perp = geom::cross(ab, ap).abs() / len;
        let t = geom::dot(ap, ab) / (len * len);
        if perp < 1e-3 && (-1e-3..=1.0 + 1e-3).contains(&t) {
            return true;
        }
    }
    false
}

fn point_strictly_on_boundary(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    if poly.iter().any(|&c| geom::dist(c, pt) < 1e-3) {
        return false;
    }
    point_on_any_boundary(pt, poly)
}

fn point_in_poly_strict(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 || point_on_any_boundary(pt, poly) {
        return false;
    }
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        let intersects = ((pi[1] > pt[1]) != (pj[1] > pt[1]))
            && (pt[0] < (pj[0] - pi[0]) * (pt[1] - pi[1]) / (pj[1] - pi[1]) + pi[0]);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}
