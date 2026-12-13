//! Ordered symbolic & parametric geometry evaluator for `.frac` files.
//!
//! Evaluates `TileDecl.canonical_exprs` and `PartitionDecl.vertices` strictly in
//! declaration order (no global solver required!), plus a multi-pass DAG resolver
//! for cross-partition `parent.<v>`, `child.<c>.<v>`, and `sibling.<c>.<v>`
//! vertex references.

use std::collections::HashMap;

use crate::ast::{
    EdgeCurve, File, GeomBinOp, GeomPoint, GeomScalar, GeomVertRef, Item, PartitionDecl, Point,
    Span,
};
use super::geom::{self, Point2};
use super::topology::preview_partition;
use super::NormalizeError;

const PHI: f64 = 1.6180339887498948482;

#[derive(Clone)]
struct ResolvedPart {
    verts: HashMap<String, Point2>,
    /// `(child_index, child_name, matched_tile, child_to_parent_xform)`
    children: Vec<(u32, Option<String>, String, [f64; 6])>,
}

/// Evaluate all symbolic geometry expressions in `file` in-place, updating every
/// `TileDecl.canonical[i].node` and `PartitionVertex.pos.node` with exact `f64`
/// coordinates while preserving the symbolic `expr` AST untouched.
pub fn resolve_file_geometry(file: &mut File, errors: &mut Vec<NormalizeError>) {
    let scalar_params = collect_pattern_float_params(file);

    // ── Pass 1: Resolve all Tile canonical vertices & curved edge expressions ──
    for item in &mut file.items {
        let Item::Tile(td) = &mut item.node else { continue };
        let tile_name = td.name.0.node.clone();
        let mut local_verts: HashMap<String, Point2> = HashMap::new();
        for i in 0..td.canonical.len() {
            if let Some(Some(expr)) = td.canonical_exprs.get(i).cloned() {
                let env = EvalEnv {
                    local_verts: &local_verts,
                    scalar_params: &scalar_params,
                    tile_name: &tile_name,
                    part_name: "",
                    resolved_parts: None,
                    tile_canonicals: &[],
                };
                match eval_point(&expr, &env) {
                    Ok(pt) => {
                        td.canonical[i].node = Point { x: pt[0], y: pt[1] };
                        local_verts.insert(format!("v{i}"), pt);
                    }
                    Err(reason) => {
                        errors.push(NormalizeError::InvalidPartitionVertex {
                            partition: (tile_name.clone(), "canonical".into()),
                            name: format!("v{i}"),
                            reason,
                            span: td.canonical[i].span,
                        });
                        local_verts.insert(format!("v{i}"), [td.canonical[i].node.x, td.canonical[i].node.y]);
                    }
                }
            } else {
                let p = td.canonical[i].node;
                local_verts.insert(format!("v{i}"), [p.x, p.y]);
            }
        }
        // Resolve symbolic curve parameters on tile boundary edges (`edge i arc <expr>` / `bezier ...`)
        if !td.edge_curves.is_empty() {
            let env = EvalEnv {
                local_verts: &local_verts,
                scalar_params: &scalar_params,
                tile_name: &tile_name,
                part_name: "",
                resolved_parts: None,
                tile_canonicals: &[],
            };
            for ec in &mut td.edge_curves {
                resolve_edge_curve_in_place(&mut ec.node.curve, &env);
            }
        }
    }

    // Collect resolved tile canonical polygons for partition previews & cross-partition transport.
    let tile_canonicals: Vec<(String, Vec<Point2>)> = file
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
    let tile_map: HashMap<String, Vec<Point2>> = tile_canonicals.iter().cloned().collect();

    // ── Pass 2: Multi-pass DAG evaluation of Partition vertices ──────────────
    let mut resolved_parts: HashMap<(String, String), ResolvedPart> = HashMap::new();
    let part_count = file
        .items
        .iter()
        .filter(|i| matches!(i.node, Item::Partition(_)))
        .count();
    let max_passes = (part_count + 3).max(4);

    let mut final_errors: Vec<(String, String, String, String, Span)> = Vec::new();

    for pass in 0..max_passes {
        let mut progress = false;
        let mut any_unresolved = false;
        final_errors.clear();

        // Snapshot current resolved partitions for cross-partition lookups in this pass.
        let snapshot_parts = resolved_parts.clone();

        for item in &mut file.items {
            let Item::Partition(p) = &mut item.node else { continue };
            let tname = p.tile.0.node.clone();
            let pname = p.name.0.node.clone();
            let key = (tname.clone(), pname.clone());

            let mut local_verts: HashMap<String, Point2> = HashMap::new();
            if let Some(poly) = tile_map.get(&tname) {
                for (i, &pt) in poly.iter().enumerate() {
                    local_verts.insert(format!("v{i}"), pt);
                }
            }

            let mut part_ok = true;
            for pv in &mut p.vertices {
                let vname = pv.node.name.0.node.clone();
                if let Some(ref expr) = pv.node.expr {
                    let env = EvalEnv {
                        local_verts: &local_verts,
                        scalar_params: &scalar_params,
                        tile_name: &tname,
                        part_name: &pname,
                        resolved_parts: Some(&snapshot_parts),
                        tile_canonicals: &tile_canonicals,
                    };
                    match eval_point(expr, &env) {
                        Ok(pt) => {
                            let prev = [pv.node.pos.node.x, pv.node.pos.node.y];
                            if geom::dist(prev, pt) > 1e-12 || !snapshot_parts.contains_key(&key) {
                                progress = true;
                            }
                            pv.node.pos.node = Point { x: pt[0], y: pt[1] };
                            local_verts.insert(vname, pt);
                        }
                        Err(reason) => {
                            part_ok = false;
                            any_unresolved = true;
                            final_errors.push((tname.clone(), pname.clone(), vname, reason, pv.node.pos.span));
                        }
                    }
                } else {
                    local_verts.insert(vname, [pv.node.pos.node.x, pv.node.pos.node.y]);
                }
            }

            if part_ok {
                let env = EvalEnv {
                    local_verts: &local_verts,
                    scalar_params: &scalar_params,
                    tile_name: &tname,
                    part_name: &pname,
                    resolved_parts: Some(&snapshot_parts),
                    tile_canonicals: &tile_canonicals,
                };
                for c in &mut p.cuts {
                    resolve_edge_curve_in_place(&mut c.node.curve, &env);
                }
                for g in &mut p.guides {
                    resolve_edge_curve_in_place(&mut g.node.curve, &env);
                }
                let children = compute_resolved_children(p, tile_map.get(&tname), &tile_canonicals);
                let prev_had = resolved_parts.contains_key(&key);
                resolved_parts.insert(
                    key,
                    ResolvedPart {
                        verts: local_verts,
                        children,
                    },
                );
                if !prev_had {
                    progress = true;
                }
            }
        }

        if !any_unresolved || (!progress && pass > 0) {
            break;
        }
    }

    for (tname, pname, vname, reason, span) in final_errors {
        errors.push(NormalizeError::InvalidPartitionVertex {
            partition: (tname, pname),
            name: vname,
            reason,
            span,
        });
    }
}

/// Non-mutating helper for Studio live preview: returns a clone of `file` with all
/// resolvable symbolic geometry expressions evaluated into `Point { x, y }`.
pub fn resolve_file_geometry_preview(file: &File) -> File {
    let mut cloned = file.clone();
    let mut ignored = Vec::new();
    resolve_file_geometry(&mut cloned, &mut ignored);
    cloned
}

/// Evaluate a standalone scalar geometry expression (using built-in constants `phi`, `pi`, `tau`).
pub fn eval_standalone_scalar(gs: &GeomScalar) -> Result<f64, String> {
    let empty_verts = HashMap::new();
    let empty_params = HashMap::new();
    let env = EvalEnv {
        local_verts: &empty_verts,
        scalar_params: &empty_params,
        tile_name: "",
        part_name: "",
        resolved_parts: None,
        tile_canonicals: &[],
    };
    eval_scalar(gs, &env)
}

fn compute_resolved_children(
    part: &PartitionDecl,
    parent_poly: Option<&Vec<Point2>>,
    tile_canonicals: &[(String, Vec<Point2>)],
) -> Vec<(u32, Option<String>, String, [f64; 6])> {
    let Some(poly) = parent_poly else {
        return Vec::new();
    };
    let pv = preview_partition(part, poly, tile_canonicals);
    pv.faces
        .into_iter()
        .filter_map(|f| {
            let t = f.matched_tile?;
            let xf = f.similarity_transform?;
            Some((f.index, f.name, t, xf))
        })
        .collect()
}

fn collect_pattern_float_params(file: &File) -> HashMap<String, f64> {
    let mut map = HashMap::new();
    for item in &file.items {
        if let Item::Pattern(pat) = &item.node {
            if let Some(ref pb) = pat.params {
                for pm in &pb.node.params {
                    if let Some(ref def) = pm.node.default {
                        if let Some(v) = eval_const_ast_expr(&def.node) {
                            map.insert(pm.node.name.0.node.clone(), v);
                        }
                    }
                }
            }
        }
    }
    map
}

fn eval_const_ast_expr(expr: &crate::ast::Expr) -> Option<f64> {
    use crate::ast::Expr;
    match expr {
        Expr::Float(v) => Some(*v),
        Expr::Neg(inner) => eval_const_ast_expr(&inner.node).map(|v| -v),
        Expr::Add(a, b) => Some(eval_const_ast_expr(&a.node)? + eval_const_ast_expr(&b.node)?),
        Expr::Sub(a, b) => Some(eval_const_ast_expr(&a.node)? - eval_const_ast_expr(&b.node)?),
        Expr::Mul(a, b) => Some(eval_const_ast_expr(&a.node)? * eval_const_ast_expr(&b.node)?),
        Expr::Div(a, b) => {
            let bv = eval_const_ast_expr(&b.node)?;
            if bv.abs() > 1e-15 { Some(eval_const_ast_expr(&a.node)? / bv) } else { None }
        }
        Expr::Sqrt(a) => {
            let av = eval_const_ast_expr(&a.node)?;
            if av >= 0.0 { Some(av.sqrt()) } else { None }
        }
        _ => None,
    }
}

struct EvalEnv<'a> {
    local_verts: &'a HashMap<String, Point2>,
    scalar_params: &'a HashMap<String, f64>,
    tile_name: &'a str,
    part_name: &'a str,
    resolved_parts: Option<&'a HashMap<(String, String), ResolvedPart>>,
    tile_canonicals: &'a [(String, Vec<Point2>)],
}

fn eval_point(gp: &GeomPoint, env: &EvalEnv<'_>) -> Result<Point2, String> {
    match gp {
        GeomPoint::Coords(ex, ey) => {
            let x = eval_scalar(ex, env)?;
            let y = eval_scalar(ey, env)?;
            if !x.is_finite() || !y.is_finite() {
                return Err("geometry coordinates evaluated to non-finite value".into());
            }
            Ok([x, y])
        }
        GeomPoint::Ref(r) => eval_vert_ref(r, env),
        GeomPoint::Lerp { a, b, t } => {
            let pa = eval_point(a, env)?;
            let pb = eval_point(b, env)?;
            let tv = eval_scalar(t, env)?;
            Ok(geom::lerp(pa, pb, tv))
        }
        GeomPoint::Mid(a, b) => {
            let pa = eval_point(a, env)?;
            let pb = eval_point(b, env)?;
            Ok(geom::lerp(pa, pb, 0.5))
        }
        GeomPoint::Foot { p, a, b } => {
            let pp = eval_point(p, env)?;
            let pa = eval_point(a, env)?;
            let pb = eval_point(b, env)?;
            let ab = geom::sub(pb, pa);
            let lsq = geom::dot(ab, ab);
            if lsq < 1e-15 {
                return Err("foot(): target line is degenerate".into());
            }
            let t = geom::dot(geom::sub(pp, pa), ab) / lsq;
            Ok(geom::add(pa, geom::scale(ab, t)))
        }
        GeomPoint::Intersect { a, b, c, d } => {
            let pa = eval_point(a, env)?;
            let pb = eval_point(b, env)?;
            let pc = eval_point(c, env)?;
            let pd = eval_point(d, env)?;
            line_line_intersect(pa, pb, pc, pd)
        }
        GeomPoint::Parallel { p, a, b, e0, e1 } => {
            let pp = eval_point(p, env)?;
            let pa = eval_point(a, env)?;
            let pb = eval_point(b, env)?;
            let pe0 = eval_point(e0, env)?;
            let pe1 = eval_point(e1, env)?;
            let dir = geom::sub(pb, pa);
            line_line_intersect(pp, geom::add(pp, dir), pe0, pe1)
        }
        GeomPoint::Offset { p, a, b, d } => {
            let pp = eval_point(p, env)?;
            let pa = eval_point(a, env)?;
            let pb = eval_point(b, env)?;
            let dist_v = eval_scalar(d, env)?;
            let ab = geom::sub(pb, pa);
            let len = geom::dot(ab, ab).sqrt();
            if len < 1e-15 {
                return Err("offset(): reference axis is degenerate".into());
            }
            let normal = [-ab[1] / len, ab[0] / len];
            Ok(geom::add(pp, geom::scale(normal, dist_v)))
        }
        GeomPoint::CircleHit { c1, r1, c2, r2, sign } => {
            let p1 = eval_point(c1, env)?;
            let rad1 = eval_scalar(r1, env)?;
            let p2 = eval_point(c2, env)?;
            let rad2 = eval_scalar(r2, env)?;
            if rad1 < 0.0 || rad2 < 0.0 {
                return Err("circle_hit(): radius must be non-negative".into());
            }
            let d = geom::dist(p1, p2);
            if d < 1e-12 {
                return Err("circle_hit(): circles are concentric".into());
            }
            if d > rad1 + rad2 + 1e-9 || d < (rad1 - rad2).abs() - 1e-9 {
                return Err(format!("circle_hit(): circles do not intersect (d={d:.4}, r1={rad1:.4}, r2={rad2:.4})"));
            }
            let a = (rad1 * rad1 - rad2 * rad2 + d * d) / (2.0 * d);
            let h = (rad1 * rad1 - a * a).max(0.0).sqrt();
            let dir = geom::scale(geom::sub(p2, p1), 1.0 / d);
            let perp = [-dir[1], dir[0]];
            let mid = geom::add(p1, geom::scale(dir, a));
            let s = if *sign < 0 { -1.0 } else { 1.0 };
            Ok(geom::add(mid, geom::scale(perp, s * h)))
        }
        GeomPoint::CircleLine { c, r, a, b, sign } => {
            let pc = eval_point(c, env)?;
            let rad = eval_scalar(r, env)?;
            let pa = eval_point(a, env)?;
            let pb = eval_point(b, env)?;
            if rad < 0.0 {
                return Err("circle_line(): radius must be non-negative".into());
            }
            let ab = geom::sub(pb, pa);
            let len = geom::dot(ab, ab).sqrt();
            if len < 1e-15 {
                return Err("circle_line(): line is degenerate".into());
            }
            let dir = geom::scale(ab, 1.0 / len);
            let t = geom::dot(geom::sub(pc, pa), dir);
            let foot = geom::add(pa, geom::scale(dir, t));
            let dsq = geom::dist_sq(pc, foot);
            if dsq > rad * rad + 1e-9 {
                return Err("circle_line(): circle does not intersect line".into());
            }
            let h = (rad * rad - dsq).max(0.0).sqrt();
            let s = if *sign < 0 { -1.0 } else { 1.0 };
            Ok(geom::add(foot, geom::scale(dir, s * h)))
        }
        GeomPoint::Rot { p, origin, angle } => {
            let pp = eval_point(p, env)?;
            let po = eval_point(origin, env)?;
            let ang = eval_scalar(angle, env)?;
            let rel = geom::sub(pp, po);
            Ok(geom::add(po, geom::rotate(rel, ang)))
        }
        GeomPoint::Add(a, b) => Ok(geom::add(eval_point(a, env)?, eval_point(b, env)?)),
        GeomPoint::Sub(a, b) => Ok(geom::sub(eval_point(a, env)?, eval_point(b, env)?)),
    }
}

fn eval_vert_ref(r: &GeomVertRef, env: &EvalEnv<'_>) -> Result<Point2, String> {
    match r {
        GeomVertRef::Local(name) => env
            .local_verts
            .get(name)
            .copied()
            .ok_or_else(|| format!("vertex `{name}` is not defined before this point")),
        GeomVertRef::Parent(vname) => {
            let resolved = env
                .resolved_parts
                .ok_or_else(|| "parent vertex reference is only valid inside a partition".to_string())?;
            for ((pt, pp), rp) in resolved {
                if pt == env.tile_name && pp == env.part_name {
                    continue;
                }
                if let Some((_, _, _, child_to_parent)) =
                    rp.children.iter().find(|(_, _, ct, _)| ct == env.tile_name)
                {
                    if let Some(&parent_pt) = rp.verts.get(vname) {
                        if let Some(inv) = invert_affine(child_to_parent) {
                            return Ok(geom::apply_transform(&inv, parent_pt));
                        }
                    }
                }
            }
            Err(format!("could not resolve `parent.{vname}` (no resolved parent partition containing `{}` with vertex `{vname}`)", env.tile_name))
        }
        GeomVertRef::Sibling { sibling, vertex } => {
            let resolved = env
                .resolved_parts
                .ok_or_else(|| "sibling vertex reference is only valid inside a partition".to_string())?;
            for ((pt, pp), rp) in resolved {
                if pt == env.tile_name && pp == env.part_name {
                    continue;
                }
                let Some((_, _, _, my_xf)) =
                    rp.children.iter().find(|(_, _, ct, _)| ct == env.tile_name)
                else {
                    continue;
                };
                let Some((_, _, sib_tile, sib_xf)) = rp.children.iter().find(|(ci, cn, _, _)| {
                    cn.as_deref() == Some(sibling.as_str()) || ci.to_string() == *sibling
                }) else {
                    continue;
                };
                if let Some(sib_pt) = lookup_tile_vertex(sib_tile, vertex, resolved, env.tile_canonicals) {
                    if let Some(inv_me) = invert_affine(my_xf) {
                        let in_parent = geom::apply_transform(sib_xf, sib_pt);
                        return Ok(geom::apply_transform(&inv_me, in_parent));
                    }
                }
            }
            Err(format!("could not resolve `sibling.{sibling}.{vertex}`"))
        }
        GeomVertRef::Child { child, vertex } => {
            let resolved = env
                .resolved_parts
                .ok_or_else(|| "child vertex reference is only valid inside a partition".to_string())?;
            if let Some(self_rp) = resolved.get(&(env.tile_name.to_string(), env.part_name.to_string())) {
                if let Some((_, _, child_tile, child_xf)) = self_rp.children.iter().find(|(ci, cn, _, _)| {
                    cn.as_deref() == Some(child.as_str()) || ci.to_string() == *child
                }) {
                    if let Some(child_pt) = lookup_tile_vertex(child_tile, vertex, resolved, env.tile_canonicals) {
                        return Ok(geom::apply_transform(child_xf, child_pt));
                    }
                }
            }
            Err(format!("could not resolve `child.{child}.{vertex}`"))
        }
    }
}

fn lookup_tile_vertex(
    tile_name: &str,
    vertex: &str,
    resolved: &HashMap<(String, String), ResolvedPart>,
    tile_canonicals: &[(String, Vec<Point2>)],
) -> Option<Point2> {
    // Check canonical corner v0..vN first
    if let Some(rest) = vertex.strip_prefix('v') {
        if let Ok(i) = rest.parse::<usize>() {
            if let Some((_, poly)) = tile_canonicals.iter().find(|(n, _)| n == tile_name) {
                if let Some(&pt) = poly.get(i) {
                    return Some(pt);
                }
            }
        }
    }
    // Otherwise check any resolved partition of `tile_name`
    for ((t, _), rp) in resolved {
        if t == tile_name {
            if let Some(&pt) = rp.verts.get(vertex) {
                return Some(pt);
            }
        }
    }
    None
}

fn eval_scalar(gs: &GeomScalar, env: &EvalEnv<'_>) -> Result<f64, String> {
    match gs {
        GeomScalar::Number(v) => Ok(*v),
        GeomScalar::Ident(name) => match name.as_str() {
            "phi" => Ok(PHI),
            "pi" => Ok(std::f64::consts::PI),
            "tau" => Ok(std::f64::consts::TAU),
            _ => env
                .scalar_params
                .get(name)
                .copied()
                .ok_or_else(|| format!("unknown geometry constant or param `{name}`")),
        },
        GeomScalar::Neg(inner) => Ok(-eval_scalar(inner, env)?),
        GeomScalar::BinOp { op, lhs, rhs } => {
            let a = eval_scalar(lhs, env)?;
            let b = eval_scalar(rhs, env)?;
            match op {
                GeomBinOp::Add => Ok(a + b),
                GeomBinOp::Sub => Ok(a - b),
                GeomBinOp::Mul => Ok(a * b),
                GeomBinOp::Div => {
                    if b.abs() < 1e-15 {
                        Err("division by zero in geometry expression".into())
                    } else {
                        Ok(a / b)
                    }
                }
            }
        }
        GeomScalar::Dist(a, b) => Ok(geom::dist(eval_point(a, env)?, eval_point(b, env)?)),
        GeomScalar::Angle(a, b) => {
            let pa = eval_point(a, env)?;
            let pb = eval_point(b, env)?;
            Ok((pb[1] - pa[1]).atan2(pb[0] - pa[0]))
        }
        GeomScalar::CoordX(p) => Ok(eval_point(p, env)?[0]),
        GeomScalar::CoordY(p) => Ok(eval_point(p, env)?[1]),
        GeomScalar::Call { func, args } => {
            let vals: Result<Vec<f64>, String> = args.iter().map(|a| eval_scalar(a, env)).collect();
            let vals = vals?;
            match (func.as_str(), vals.as_slice()) {
                ("sqrt", [x]) if *x >= 0.0 => Ok(x.sqrt()),
                ("sqrt", [_]) => Err("sqrt() argument must be non-negative".into()),
                ("sin", [x]) => Ok(x.sin()),
                ("cos", [x]) => Ok(x.cos()),
                ("tan", [x]) => Ok(x.tan()),
                ("asin", [x]) => Ok(x.clamp(-1.0, 1.0).asin()),
                ("acos", [x]) => Ok(x.clamp(-1.0, 1.0).acos()),
                ("atan", [x]) => Ok(x.atan()),
                ("atan2", [y, x]) => Ok(y.atan2(*x)),
                ("deg", [x]) => Ok(x.to_radians()),
                ("rad", [x]) => Ok(*x),
                ("abs", [x]) => Ok(x.abs()),
                ("min", [a, b]) => Ok(a.min(*b)),
                ("max", [a, b]) => Ok(a.max(*b)),
                ("pow", [a, b]) => Ok(a.powf(*b)),
                _ => Err(format!("unknown geometry scalar function `{func}` with {} arg(s)", vals.len())),
            }
        }
    }
}

fn line_line_intersect(a: Point2, b: Point2, c: Point2, d: Point2) -> Result<Point2, String> {
    let ab = geom::sub(b, a);
    let cd = geom::sub(d, c);
    let denom = geom::cross(ab, cd);
    if denom.abs() < 1e-12 {
        return Err("intersect(): lines are parallel or degenerate".into());
    }
    let ac = geom::sub(c, a);
    let t = geom::cross(ac, cd) / denom;
    Ok(geom::add(a, geom::scale(ab, t)))
}

fn invert_affine(t: &[f64; 6]) -> Option<[f64; 6]> {
    let det = t[0] * t[4] - t[1] * t[3];
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let a = t[4] * inv;
    let b = -t[1] * inv;
    let d = -t[3] * inv;
    let e = t[0] * inv;
    let c = -(a * t[2] + b * t[5]);
    let f = -(d * t[2] + e * t[5]);
    Some([a, b, c, d, e, f])
}

fn resolve_edge_curve_in_place(curve: &mut EdgeCurve, env: &EvalEnv<'_>) {
    match curve {
        EdgeCurve::Line => {}
        EdgeCurve::Arc { bulge, bulge_expr } => {
            if let Some(expr) = bulge_expr {
                if let Ok(v) = eval_scalar(expr, env) {
                    *bulge = v;
                }
            }
        }
        EdgeCurve::Bezier { c1, c2, c1_expr, c2_expr } => {
            if let Some(expr) = c1_expr {
                if let Ok(pt) = eval_point(expr, env) {
                    *c1 = Point { x: pt[0], y: pt[1] };
                }
            }
            if let Some(expr) = c2_expr {
                if let Ok(pt) = eval_point(expr, env) {
                    *c2 = Point { x: pt[0], y: pt[1] };
                }
            }
        }
    }
}
