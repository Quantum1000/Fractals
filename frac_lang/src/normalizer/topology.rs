/// Partition topology: planar graph construction + face enumeration.
///
/// Given a partition declaration (named vertices + cuts) and the parent tile's
/// canonical polygon, this module:
///   1. Builds a planar graph (with implicit intersection vertices).
///   2. Enumerates faces using half-edge traversal.
///   3. Discards the outer face.
///   4. Matches each inner face to a tile type by direct affine fitting.
///   5. Records the affine transform and anchor vertex for each child.
///   6. Assigns child indices and names.

use std::collections::HashMap;
use crate::ast::{EdgeCurve, File, Item, PartitionDecl, Span, TileEdgeCurve, VertexKind};
use crate::warp::{build_canonical_curve_warp, CurveEdge, WarpChain};
use super::{NormalizeError, ChildInfo, NormalizedPartition, geom};
use super::geom::Point2;

const EPS: f64 = 1e-9;
const MATCH_TOL: f64 = 1e-5;

/// An ordered list of (tile_name, canonical_polygon), in source declaration
/// order.  Iteration order is deterministic; first affine match wins.
type TileCanonicals = Vec<(String, Vec<Point2>)>;

// ── Public entry point ────────────────────────────────────────────────────────

pub fn compute_partitions(
    file: &File,
    tile_canonicals: &TileCanonicals,
    errors: &mut Vec<NormalizeError>,
) -> HashMap<(String, String), NormalizedPartition> {
    let mut result = HashMap::new();

    let tile_polygons: HashMap<&str, &[Point2]> = tile_canonicals
        .iter()
        .map(|(n, p)| (n.as_str(), p.as_slice()))
        .collect();

    let tile_edge_curves: HashMap<&str, &[crate::ast::Spanned<TileEdgeCurve>]> = file
        .items
        .iter()
        .filter_map(|i| match &i.node {
            Item::Tile(t) => Some((t.name.0.node.as_str(), t.edge_curves.as_slice())),
            _ => None,
        })
        .collect();

    for item in &file.items {
        let part = match &item.node {
            Item::Partition(p) => p,
            _ => continue,
        };

        let tile_name = part.tile.0.node.clone();
        let part_name = part.name.0.node.clone();
        let key = (tile_name.clone(), part_name.clone());

        let parent_poly = match tile_polygons.get(tile_name.as_str()) {
            Some(p) => p.to_vec(),
            None => {
                errors.push(NormalizeError::UnknownTile {
                    name: tile_name.clone(),
                    span: part.tile.0.span,
                });
                continue;
            }
        };
        let parent_curves = tile_edge_curves
            .get(tile_name.as_str())
            .copied()
            .unwrap_or(&[]);

        match compute_one_partition(
            part,
            &parent_poly,
            parent_curves,
            tile_canonicals,
            &key,
            errors,
        ) {
            Some(np) => { result.insert(key, np); }
            None => {}
        }
    }

    result
}

// ── Per-partition computation ─────────────────────────────────────────────────

fn compute_one_partition(
    part: &PartitionDecl,
    parent_poly: &[Point2],
    parent_edge_curves: &[crate::ast::Spanned<TileEdgeCurve>],
    tile_canonicals: &TileCanonicals,
    key: &(String, String),
    errors: &mut Vec<NormalizeError>,
) -> Option<NormalizedPartition> {
    // ── Step 1: collect all vertices ─────────────────────────────────────────
    // Start with canonical boundary vertices.
    let mut verts: Vec<Point2> = parent_poly.to_vec();
    let boundary_count = verts.len();

    // Build vertex name → index map.
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();

    // Canonical boundary vertices are referenced as v0, v1, ….
    for i in 0..boundary_count {
        name_to_idx.insert(format!("v{i}"), i);
    }

    // Named partition vertices
    for pv in &part.vertices {
        let pos: Point2 = [pv.node.pos.node.x, pv.node.pos.node.y];
        let vname = pv.node.name.0.node.clone();

        if name_to_idx.contains_key(&vname) {
            errors.push(NormalizeError::InvalidPartitionVertex {
                partition: key.clone(),
                name: vname.clone(),
                reason: format!(
                    "name '{vname}' shadows a canonical vertex of the parent tile"
                ),
                span: pv.node.name.0.span,
            });
            return None;
        }

        if pv.node.kind == VertexKind::Edge {
            // Find which boundary edge this vertex lies on and insert it there.
            // We store it as a regular vertex; the boundary edge will be split
            // when we build the planar graph edges.
            match find_boundary_edge(pos, parent_poly) {
                Some(_) => {}
                None => {
                    errors.push(NormalizeError::InvalidPartitionVertex {
                        partition: key.clone(),
                        name: vname.clone(),
                        reason: "edge vertex does not lie on any boundary edge".into(),
                        span: pv.node.pos.span,
                    });
                    return None;
                }
            }
        }

        let idx = verts.len();
        verts.push(pos);
        name_to_idx.insert(vname, idx);
    }

    // ── Step 2: build initial edges ──────────────────────────────────────────
    // Boundary edges (will be split where edge vertices lie on them).
    let mut edges: Vec<(usize, usize)> = Vec::new();
    build_boundary_edges(parent_poly, &verts[boundary_count..], &name_to_idx, part, &mut edges);

    // Cut edges + curved cut lookup
    let mut directed_curves: HashMap<(usize, usize), CurveEdge> = HashMap::new();
    // Register any parent tile boundary edge curves (when edge is unsplit)
    for ec in parent_edge_curves {
        let ei = ec.node.edge_index.node as usize;
        if ei < boundary_count && ec.node.curve != EdgeCurve::Line {
            let ej = (ei + 1) % boundary_count;
            let ce = edge_curve_to_warp(verts[ei], verts[ej], &ec.node.curve);
            directed_curves.insert((ei, ej), ce.clone());
            directed_curves.insert((ej, ei), ce.reversed());
        }
    }
    for cut in &part.cuts {
        let from = cut.node.from.0.node.as_str();
        let to   = cut.node.to.0.node.as_str();
        let fi = match name_to_idx.get(from) {
            Some(&i) => i,
            None => {
                errors.push(NormalizeError::InvalidPartitionVertex {
                    partition: key.clone(),
                    name: from.to_string(),
                    reason: "unknown vertex name in cut".into(),
                    span: cut.node.from.0.span,
                });
                return None;
            }
        };
        let ti = match name_to_idx.get(to) {
            Some(&i) => i,
            None => {
                errors.push(NormalizeError::InvalidPartitionVertex {
                    partition: key.clone(),
                    name: to.to_string(),
                    reason: "unknown vertex name in cut".into(),
                    span: cut.node.to.0.span,
                });
                return None;
            }
        };
        edges.push((fi, ti));
        if cut.node.curve != EdgeCurve::Line {
            let ce = edge_curve_to_warp(verts[fi], verts[ti], &cut.node.curve);
            directed_curves.insert((fi, ti), ce.clone());
            directed_curves.insert((ti, fi), ce.reversed());
        }
    }

    // ── Step 3: subdivide intersecting cut edges ──────────────────────────────
    let (verts, edges) = subdivide_intersections(verts, edges);

    // ── Step 4: half-edge DCEL + face enumeration ────────────────────────────
    let faces = enumerate_faces(&verts, &edges);

    // Filter out the outer face (largest by area, or negative signed area).
    let inner_faces: Vec<Vec<usize>> = faces.into_iter()
        .filter(|f| {
            let poly: Vec<Point2> = f.iter().map(|&i| verts[i]).collect();
            geom::signed_area(&poly) > EPS
        })
        .collect();

    let header_span = Span {
        start: part.tile.0.span.start,
        end: part.name.0.span.end,
    };

    if inner_faces.is_empty() {
        errors.push(NormalizeError::PartitionIncomplete {
            partition: key.clone(),
            reason: "no inner faces were produced — the declared cuts do not enclose any region".into(),
            span: header_span,
        });
        return None;
    }

    // Child areas must sum to parent area. If they don't, the declared cuts
    // failed to partition the tile (e.g. a cut doesn't reach the boundary),
    // so we surface a NoTileMatch rather than panicking — the LSP relies on
    // this code path for partially-written source.
    {
        let parent_area = geom::area(parent_poly);
        let child_sum: f64 = inner_faces.iter()
            .map(|f| geom::area(&f.iter().map(|&i| verts[i]).collect::<Vec<_>>()))
            .sum();
        if (child_sum - parent_area).abs() >= parent_area * 1e-6 {
            errors.push(NormalizeError::PartitionIncomplete {
                partition: key.clone(),
                reason: format!(
                    "child face areas sum to {child_sum:.6} but parent area is {parent_area:.6} \
                     — a cut may not reach the boundary, or two declared vertices may coincide"
                ),
                span: header_span,
            });
            return None;
        }
    }

    // ── Step 5: match each face to a tile type ────────────────────────────────
    // Build child name lookup from author-assigned names, and a tile-override
    // lookup for `child N [= name] : tile` annotations (§4.6).
    let mut index_to_name: HashMap<u32, String> = HashMap::new();
    let mut index_to_override: HashMap<u32, crate::ast::Spanned<String>> = HashMap::new();
    for cn in &part.child_names {
        if let Some(ref nm) = cn.node.name {
            index_to_name.insert(cn.node.index.node, nm.0.node.clone());
        }
        if let Some(ref tr) = cn.node.tile_override {
            index_to_override.insert(cn.node.index.node, tr.0.clone());
        }
    }

    // Collapse runs of colinear vertices on each face: a vertex shared with
    // another face (e.g. the foot of a cut) appears in this face's boundary
    // even when it lies on a straight edge here. Matching tile types by
    // vertex arity requires the simplified polygon.
    let inner_faces: Vec<Vec<usize>> = inner_faces
        .into_iter()
        .map(|f| dedup_colinear(&f, &verts))
        .collect();

    // Sort faces for stable canonical ordering: by centroid (x first, then y).
    let mut sorted_faces: Vec<Vec<usize>> = inner_faces;
    sorted_faces.sort_by(|a, b| {
        let ca = geom::centroid(&a.iter().map(|&i| verts[i]).collect::<Vec<_>>());
        let cb = geom::centroid(&b.iter().map(|&i| verts[i]).collect::<Vec<_>>());
        ca[0].partial_cmp(&cb[0]).unwrap_or(std::cmp::Ordering::Equal)
            .then(ca[1].partial_cmp(&cb[1]).unwrap_or(std::cmp::Ordering::Equal))
    });

    // Validate child_names indices (includes finite faces + peel children).
    let total_child_count = sorted_faces.len() + part.peels.len();
    for cn in &part.child_names {
        let idx = cn.node.index.node as usize;
        if idx >= total_child_count {
            errors.push(NormalizeError::ChildNameOutOfRange {
                partition: key.clone(),
                declared_index: cn.node.index.node,
                child_count: total_child_count,
                span: cn.node.index.span,
            });
        }
    }

    let mut children = Vec::new();
    for (i, face_indices) in sorted_faces.iter().enumerate() {
        let polygon: Vec<Point2> = face_indices.iter().map(|&j| verts[j]).collect();

        // If the author explicitly annotated this child with `: tile`, use that
        // specific tile and only fail if its canonical cannot be affine-mapped
        // onto the face.  Otherwise, fall back to first-declared-match order.
        // Affine matching alone cannot distinguish quads from quads (e.g. a
        // square from a golden rectangle), so the override is the only way to
        // disambiguate same-arity tiles.
        let mut matched: Option<(String, [f64; 6], usize)> = None;
        if let Some(spanned) = index_to_override.get(&(i as u32)) {
            let tname = &spanned.node;
            match tile_canonicals.iter().find(|(n, _)| n == tname) {
                None => {
                    errors.push(NormalizeError::UnknownTile {
                        name: tname.clone(),
                        span: spanned.span,
                    });
                    return None;
                }
                Some((_, canonical)) => {
                    if canonical.len() == polygon.len() {
                        if let Some((transform, anchor)) =
                            geom::fit_affine_to_polygon(canonical, &polygon)
                        {
                            matched = Some((tname.clone(), transform, anchor));
                        }
                    } else if part.cuts.is_empty()
                        && canonical.len() == 4
                        && (!part.peels.is_empty() || part.child_names.len() == 1)
                    {
                        // Chart-space binding on a non-quad containing tile (e.g. circle, triangle,
                        // pentagon, or 5-sided circle-square with `concentric` / `log_polar`):
                        // bind the 4-sided fundamental chart cell `[0, 1]^2`.
                        let unit_sq = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                        if let Some((transform, anchor)) =
                            geom::fit_affine_to_polygon(canonical, &unit_sq)
                        {
                            matched = Some((tname.clone(), transform, anchor));
                        }
                    }
                }
            }
        } else {
            for (tname, canonical) in tile_canonicals {
                if canonical.len() != polygon.len() { continue; }
                if let Some((transform, anchor)) =
                    geom::fit_affine_to_polygon(canonical, &polygon)
                {
                    matched = Some((tname.clone(), transform, anchor));
                    break;
                }
            }
        }

        match matched {
            None => {
                errors.push(NormalizeError::NoTileMatch {
                    partition: key.clone(),
                    child_index: i,
                    polygon: polygon.clone(),
                    span: header_span,
                });
                return None;
            }
            Some((tile_type, similarity_transform, anchor_vertex)) => {
                let (edge_curves, curve_warp) = build_child_curve_warp(
                    face_indices,
                    &verts,
                    &directed_curves,
                    anchor_vertex,
                    tile_canonicals
                        .iter()
                        .find(|(n, _)| n == &tile_type)
                        .map(|(_, c)| c.as_slice())
                        .unwrap_or(&[]),
                );
                children.push(ChildInfo {
                    tile_type,
                    polygon,
                    similarity_transform,
                    anchor_vertex,
                    index: i as u32,
                    name: index_to_name.get(&(i as u32)).cloned(),
                    edge_curves,
                    curve_warp,
                    is_peel: false,
                });
            }
        }
    }

    // Append any self-similar infinite-space `peel (dx, dy) [as name] [: tile]` remainders.
    let base_idx = children.len();
    for (p_off, peel) in part.peels.iter().enumerate() {
        let idx = (base_idx + p_off) as u32;
        let dx = peel.node.shift.node.x;
        let dy = peel.node.shift.node.y;
        let target_tile_name = peel
            .node
            .tile
            .as_ref()
            .map(|t| t.0.node.clone())
            .or_else(|| index_to_override.get(&idx).map(|s| s.node.clone()))
            .unwrap_or_else(|| key.0.clone());

        let Some((_, target_canonical)) = tile_canonicals.iter().find(|(n, _)| n == &target_tile_name) else {
            let span = peel.node.tile.as_ref().map(|t| t.0.span).unwrap_or(peel.span);
            errors.push(NormalizeError::UnknownTile {
                name: target_tile_name,
                span,
            });
            return None;
        };

        let shifted_poly: Vec<Point2> = parent_poly
            .iter()
            .map(|&[x, y]| [x + dx, y + dy])
            .collect();

        let shift_xf = [1.0, 0.0, dx, 0.0, 1.0, dy];
        let similarity_transform = if target_tile_name == key.0 {
            shift_xf
        } else if let Some((fit_xf, _)) = geom::fit_affine_to_polygon(target_canonical, parent_poly) {
            geom::compose_transforms(&shift_xf, &fit_xf)
        } else {
            shift_xf
        };

        let name = peel
            .node
            .name
            .as_ref()
            .map(|n| n.0.node.clone())
            .or_else(|| index_to_name.get(&idx).cloned());

        children.push(ChildInfo {
            tile_type: target_tile_name,
            polygon: shifted_poly,
            similarity_transform,
            anchor_vertex: 0,
            index: idx,
            name,
            edge_curves: Vec::new(),
            curve_warp: None,
            is_peel: true,
        });
    }

    Some(NormalizedPartition { children })
}

/// Lightweight preview result for interactive partition editing — never
/// panics and still returns any enclosed faces even when cuts are incomplete
/// or a face does not yet match a declared tile.
#[derive(Clone, Debug)]
pub struct PreviewFace {
    pub index: u32,
    pub polygon: Vec<Point2>,
    pub matched_tile: Option<String>,
    pub anchor_vertex: Option<usize>,
    pub similarity_transform: Option<[f64; 6]>,
    pub name: Option<String>,
    /// Curved boundary edges for this face (empty when all edges are straight).
    pub edge_curves: Vec<CurveEdge>,
    /// True when this child is a shifted infinite-space `peel` remainder.
    pub is_peel: bool,
}

#[derive(Clone, Debug)]
pub struct PartitionPreview {
    pub faces: Vec<PreviewFace>,
    pub area_complete: bool,
    pub error: Option<String>,
}

/// Preview the faces produced by `part` on `parent_poly` against `tile_canonicals`,
/// tolerating unfinished cuts and unmatched faces for live visual studio feedback.
pub fn preview_partition(
    part: &PartitionDecl,
    parent_poly: &[Point2],
    tile_canonicals: &[(String, Vec<Point2>)],
) -> PartitionPreview {
    if parent_poly.len() < 3 {
        return PartitionPreview {
            faces: Vec::new(),
            area_complete: false,
            error: Some("parent tile has fewer than 3 vertices".into()),
        };
    }

    let mut verts: Vec<Point2> = parent_poly.to_vec();
    let boundary_count = verts.len();
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    for i in 0..boundary_count {
        name_to_idx.insert(format!("v{i}"), i);
    }

    let mut warn: Option<String> = None;
    for pv in &part.vertices {
        let pos: Point2 = [pv.node.pos.node.x, pv.node.pos.node.y];
        let vname = pv.node.name.0.node.clone();
        if name_to_idx.contains_key(&vname) {
            warn = Some(format!("duplicate or shadowed vertex '{vname}'"));
            continue;
        }
        if pv.node.kind == VertexKind::Edge && find_boundary_edge(pos, parent_poly).is_none() {
            warn = Some(format!("edge vertex '{vname}' is not on the boundary"));
        }
        let idx = verts.len();
        verts.push(pos);
        name_to_idx.insert(vname, idx);
    }

    let mut edges: Vec<(usize, usize)> = Vec::new();
    build_boundary_edges(parent_poly, &verts[boundary_count..], &name_to_idx, part, &mut edges);

    let mut preview_curves: HashMap<(usize, usize), CurveEdge> = HashMap::new();
    for cut in &part.cuts {
        if let (Some(&fi), Some(&ti)) = (
            name_to_idx.get(cut.node.from.0.node.as_str()),
            name_to_idx.get(cut.node.to.0.node.as_str()),
        ) {
            if fi != ti && geom::dist(verts[fi], verts[ti]) > EPS {
                edges.push((fi, ti));
                if cut.node.curve != EdgeCurve::Line {
                    let ce = edge_curve_to_warp(verts[fi], verts[ti], &cut.node.curve);
                    preview_curves.insert((fi, ti), ce.clone());
                    preview_curves.insert((ti, fi), ce.reversed());
                }
            }
        }
    }

    // Deduplicate undirected edges before intersection subdivision to keep DCEL healthy.
    let mut unique_edges: Vec<(usize, usize)> = Vec::with_capacity(edges.len());
    for (a, b) in edges {
        if a == b || geom::dist(verts[a], verts[b]) <= EPS {
            continue;
        }
        let exists = unique_edges.iter().any(|&(u, v)| (u == a && v == b) || (u == b && v == a));
        if !exists {
            unique_edges.push((a, b));
        }
    }

    let (verts, raw_edges) = subdivide_intersections(verts, unique_edges);
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(raw_edges.len());
    for (a, b) in raw_edges {
        if a == b || geom::dist(verts[a], verts[b]) <= EPS {
            continue;
        }
        let exists = edges.iter().any(|&(u, v)| (u == a && v == b) || (u == b && v == a));
        if !exists {
            edges.push((a, b));
        }
    }

    let faces = enumerate_faces(&verts, &edges);
    let inner_faces: Vec<Vec<usize>> = faces
        .into_iter()
        .filter(|f| {
            let poly: Vec<Point2> = f.iter().map(|&i| verts[i]).collect();
            geom::signed_area(&poly) > EPS
        })
        .collect();

    let parent_area = geom::area(parent_poly);
    let child_sum: f64 = inner_faces
        .iter()
        .map(|f| geom::area(&f.iter().map(|&i| verts[i]).collect::<Vec<_>>()))
        .sum();
    let area_complete = !inner_faces.is_empty() && (child_sum - parent_area).abs() < parent_area * 1e-4;

    let mut index_to_name: HashMap<u32, String> = HashMap::new();
    let mut index_to_override: HashMap<u32, String> = HashMap::new();
    for cn in &part.child_names {
        if let Some(ref nm) = cn.node.name {
            index_to_name.insert(cn.node.index.node, nm.0.node.clone());
        }
        if let Some(ref tr) = cn.node.tile_override {
            index_to_override.insert(cn.node.index.node, tr.0.node.clone());
        }
    }

    let mut sorted_faces: Vec<Vec<usize>> = inner_faces
        .into_iter()
        .map(|f| dedup_colinear(&f, &verts))
        .collect();
    sorted_faces.sort_by(|a, b| {
        let ca = geom::centroid(&a.iter().map(|&i| verts[i]).collect::<Vec<_>>());
        let cb = geom::centroid(&b.iter().map(|&i| verts[i]).collect::<Vec<_>>());
        ca[0].partial_cmp(&cb[0]).unwrap_or(std::cmp::Ordering::Equal)
            .then(ca[1].partial_cmp(&cb[1]).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut preview_faces = Vec::with_capacity(sorted_faces.len());
    for (i, face_indices) in sorted_faces.iter().enumerate() {
        let polygon: Vec<Point2> = face_indices.iter().map(|&j| verts[j]).collect();
        let mut matched: Option<(String, [f64; 6], usize)> = None;
        if let Some(tname) = index_to_override.get(&(i as u32)) {
            if let Some((_, canonical)) = tile_canonicals.iter().find(|(n, _)| n == tname) {
                if canonical.len() == polygon.len() {
                    if let Some((xform, anchor)) = geom::fit_affine_to_polygon(canonical, &polygon) {
                        matched = Some((tname.clone(), xform, anchor));
                    }
                }
            }
        } else {
            for (tname, canonical) in tile_canonicals {
                if canonical.len() != polygon.len() {
                    continue;
                }
                if let Some((xform, anchor)) = geom::fit_affine_to_polygon(canonical, &polygon) {
                    matched = Some((tname.clone(), xform, anchor));
                    break;
                }
            }
        }

        let (matched_tile, similarity_transform, anchor_vertex) = match matched {
            Some((t, xf, anc)) => (Some(t), Some(xf), Some(anc)),
            None => (None, None, None),
        };
        let face_edge_curves = extract_face_edge_curves(face_indices, &verts, &preview_curves, 0);
        preview_faces.push(PreviewFace {
            index: i as u32,
            polygon,
            matched_tile,
            anchor_vertex,
            similarity_transform,
            name: index_to_name.get(&(i as u32)).cloned(),
            edge_curves: face_edge_curves,
            is_peel: false,
        });
    }

    // Append preview entries for any `peel (dx, dy)` infinite remainders so Blueprint & Rules show them!
    let base_idx = preview_faces.len();
    for (p_off, peel) in part.peels.iter().enumerate() {
        let idx = (base_idx + p_off) as u32;
        let dx = peel.node.shift.node.x;
        let dy = peel.node.shift.node.y;
        let target_name = peel
            .node
            .tile
            .as_ref()
            .map(|t| t.0.node.clone())
            .or_else(|| index_to_override.get(&idx).cloned())
            .unwrap_or_else(|| part.tile.0.node.clone());
        let shifted_poly: Vec<Point2> = parent_poly
            .iter()
            .map(|&[x, y]| [x + dx, y + dy])
            .collect();
        let shift_xf = [1.0, 0.0, dx, 0.0, 1.0, dy];
        let matched = tile_canonicals.iter().find(|(n, _)| n == &target_name);
        let xf = if target_name == part.tile.0.node {
            Some(shift_xf)
        } else if let Some((_, tc)) = matched {
            Some(
                geom::fit_affine_to_polygon(tc, parent_poly)
                    .map(|(f, _)| geom::compose_transforms(&shift_xf, &f))
                    .unwrap_or(shift_xf),
            )
        } else {
            None
        };
        let name = peel
            .node
            .name
            .as_ref()
            .map(|n| n.0.node.clone())
            .or_else(|| index_to_name.get(&idx).cloned());
        preview_faces.push(PreviewFace {
            index: idx,
            polygon: shifted_poly,
            matched_tile: matched.map(|_| target_name),
            anchor_vertex: Some(0),
            similarity_transform: xf,
            name,
            edge_curves: Vec::new(),
            is_peel: true,
        });
    }

    let error = warn.or_else(|| {
        if !area_complete {
            Some("Incomplete cuts: inner faces do not cover parent tile".into())
        } else if preview_faces.iter().any(|f| f.matched_tile.is_none()) {
            Some("Some faces don't match any declared tile type".into())
        } else {
            None
        }
    });

    PartitionPreview {
        faces: preview_faces,
        area_complete,
        error,
    }
}

// ── Boundary edge construction ────────────────────────────────────────────────

/// Find which boundary segment (a, a+1) the point `pos` lies on.
fn find_boundary_edge(pos: Point2, poly: &[Point2]) -> Option<usize> {
    let n = poly.len();
    for i in 0..n {
        if geom::point_on_segment(pos, poly[i], poly[(i+1)%n]) {
            return Some(i);
        }
    }
    None
}

/// Build boundary edges, inserting named edge vertices as subdivision points.
fn build_boundary_edges(
    parent_poly: &[Point2],
    _named_verts_slice: &[Point2],
    name_to_idx: &HashMap<String, usize>,
    part: &PartitionDecl,
    edges: &mut Vec<(usize, usize)>,
) {
    let n = parent_poly.len();

    // For each boundary edge, collect any edge-kind vertices that lie on it,
    // sorted by their parameter t along the edge.
    let mut subdivisions: Vec<Vec<(f64, usize)>> = vec![Vec::new(); n];

    for pv in &part.vertices {
        if pv.node.kind != VertexKind::Edge { continue; }
        let pos: Point2 = [pv.node.pos.node.x, pv.node.pos.node.y];
        let vname = &pv.node.name.0.node;
        let vidx = match name_to_idx.get(vname.as_str()) {
            Some(&i) => i,
            None => continue,
        };

        if let Some(edge_i) = find_boundary_edge(pos, parent_poly) {
            let a = parent_poly[edge_i];
            let b = parent_poly[(edge_i+1)%n];
            let len = geom::dist(a, b);
            let t = if len > EPS { geom::dist(a, pos) / len } else { 0.0 };
            subdivisions[edge_i].push((t, vidx));
        }
    }

    // Build edges for each boundary segment with its subdivision points.
    for i in 0..n {
        let mut pts = subdivisions[i].clone();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut prev_idx = i; // index into verts = the i-th canonical vertex
        for (_, vidx) in pts {
            edges.push((prev_idx, vidx));
            prev_idx = vidx;
        }
        edges.push((prev_idx, (i+1)%n));
    }
}

// ── Edge intersection subdivision ─────────────────────────────────────────────

/// Find all intersection points among edges, insert them as new vertices,
/// and subdivide the intersecting edges.
fn subdivide_intersections(
    mut verts: Vec<Point2>,
    edges: Vec<(usize, usize)>,
) -> (Vec<Point2>, Vec<(usize, usize)>) {
    let mut result_edges: Vec<(usize, usize)> = Vec::new();

    // For each edge, collect the subdivision events (t, new_vertex_idx).
    let mut subdivs: Vec<Vec<(f64, usize)>> = vec![Vec::new(); edges.len()];

    for i in 0..edges.len() {
        for j in (i+1)..edges.len() {
            let a = verts[edges[i].0];
            let b = verts[edges[i].1];
            let c = verts[edges[j].0];
            let d = verts[edges[j].1];

            if let Some((t, u)) = geom::segment_intersection(a, b, c, d) {
                let p = geom::lerp(a, b, t);
                // Check if this point is already a vertex (within tolerance).
                let existing = verts.iter().position(|&v| geom::dist(v, p) < MATCH_TOL);
                let vidx = existing.unwrap_or_else(|| {
                    let idx = verts.len();
                    verts.push(p);
                    idx
                });
                subdivs[i].push((t, vidx));
                subdivs[j].push((u, vidx));
            }
        }
    }

    // Reconstruct edge lists with subdivision points inserted.
    for (i, (from, to)) in edges.iter().enumerate() {
        let mut pts = subdivs[i].clone();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        pts.dedup_by(|a, b| (a.0 - b.0).abs() < EPS);

        let mut prev = *from;
        for (_, vidx) in &pts {
            result_edges.push((prev, *vidx));
            prev = *vidx;
        }
        result_edges.push((prev, *to));
    }

    (verts, result_edges)
}

// ── Colinear vertex removal ───────────────────────────────────────────────────

/// Drop any vertex that lies on the straight segment between its two neighbors.
fn dedup_colinear(face: &[usize], verts: &[Point2]) -> Vec<usize> {
    let n = face.len();
    if n < 3 { return face.to_vec(); }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = verts[face[(i + n - 1) % n]];
        let b = verts[face[i]];
        let c = verts[face[(i + 1) % n]];
        if geom::cross(geom::sub(b, a), geom::sub(c, b)).abs() > EPS {
            out.push(face[i]);
        }
    }
    if out.len() < 3 { face.to_vec() } else { out }
}

// ── Half-edge face enumeration (DCEL) ─────────────────────────────────────────

/// Enumerate all faces of the planar graph.  Returns each face as a CCW list
/// of vertex indices.  The outer (unbounded) face is included — callers filter
/// it by sign of area.
fn enumerate_faces(verts: &[Point2], edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let nhe = edges.len() * 2;
    // Half-edge i*2   = edges[i].0 → edges[i].1
    // Half-edge i*2+1 = edges[i].1 → edges[i].0  (twin)

    let he_from = |h: usize| -> usize {
        if h % 2 == 0 { edges[h/2].0 } else { edges[h/2].1 }
    };
    let he_to = |h: usize| -> usize {
        if h % 2 == 0 { edges[h/2].1 } else { edges[h/2].0 }
    };
    let twin = |h: usize| -> usize { h ^ 1 };

    // For each vertex, sort outgoing half-edges by angle CCW.
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
    for h in 0..nhe {
        outgoing[he_from(h)].push(h);
    }
    for v in 0..verts.len() {
        outgoing[v].sort_by(|&a, &b| {
            let va = verts[he_to(a)];
            let vv = verts[v];
            let vb = verts[he_to(b)];
            let aa = geom::angle(geom::sub(va, vv));
            let ab = geom::angle(geom::sub(vb, vv));
            aa.partial_cmp(&ab).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    // Build sorted position lookup: for vertex v and outgoing half-edge h,
    // what position is h in v's sorted list?
    let mut he_pos: Vec<usize> = vec![0; nhe];
    for v in 0..verts.len() {
        for (pos, &h) in outgoing[v].iter().enumerate() {
            he_pos[h] = pos;
        }
    }

    // next(h): go to head of h (= he_to(h) = v), look at twin(h) among v's outgoing.
    // next(h) = the outgoing edge before twin(h) in CCW order at v.
    let next = |h: usize| -> usize {
        let v = he_to(h);
        let tw = twin(h);
        let pos = he_pos[tw];
        let k = outgoing[v].len();
        outgoing[v][(pos + k - 1) % k]
    };

    // Walk all faces.
    let mut visited = vec![false; nhe];
    let mut faces = Vec::new();

    for start in 0..nhe {
        if visited[start] { continue; }
        let mut face = Vec::new();
        let mut h = start;
        loop {
            visited[h] = true;
            face.push(he_from(h));
            h = next(h);
            if h == start { break; }
            if face.len() > nhe + 1 { break; } // safety: shouldn't happen
        }
        if face.len() >= 3 {
            faces.push(face);
        }
    }

    faces
}

// ── Curved edge & boundary-conforming child warp helpers ──────────────────────

pub(crate) fn edge_curve_to_warp(a: Point2, b: Point2, curve: &EdgeCurve) -> CurveEdge {
    match *curve {
        EdgeCurve::Line => CurveEdge::Line { a, b },
        EdgeCurve::Arc { bulge, .. } => {
            if bulge.abs() < 1e-9 {
                CurveEdge::Line { a, b }
            } else {
                CurveEdge::Arc { a, b, bulge }
            }
        }
        EdgeCurve::Bezier { c1, c2, .. } => CurveEdge::Bezier {
            a,
            c1: [c1.x, c1.y],
            c2: [c2.x, c2.y],
            b,
        },
    }
}

fn extract_face_edge_curves(
    face_indices: &[usize],
    verts: &[Point2],
    directed_curves: &HashMap<(usize, usize), CurveEdge>,
    anchor_vertex: usize,
) -> Vec<CurveEdge> {
    let m = face_indices.len();
    if m < 3 || directed_curves.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(m);
    let mut any_curved = false;
    for k in 0..m {
        let i0 = face_indices[(anchor_vertex + k) % m];
        let i1 = face_indices[(anchor_vertex + k + 1) % m];
        if let Some(ce) = directed_curves.get(&(i0, i1)) {
            if !ce.is_straight() {
                any_curved = true;
            }
            out.push(ce.clone());
        } else {
            out.push(CurveEdge::Line { a: verts[i0], b: verts[i1] });
        }
    }
    if any_curved { out } else { Vec::new() }
}

fn build_child_curve_warp(
    face_indices: &[usize],
    verts: &[Point2],
    directed_curves: &HashMap<(usize, usize), CurveEdge>,
    anchor_vertex: usize,
    child_canonical: &[Point2],
) -> (Vec<CurveEdge>, Option<WarpChain>) {
    let edge_curves = extract_face_edge_curves(face_indices, verts, directed_curves, anchor_vertex);
    if edge_curves.is_empty() {
        return (Vec::new(), None);
    }
    let m = edge_curves.len();
    if child_canonical.len() != m {
        return (edge_curves, None);
    }
    let Some(op) = build_canonical_curve_warp(child_canonical, &edge_curves) else {
        return (edge_curves, None);
    };
    let to_unit = match m {
        4 => geom::fit_affine_3(
            [child_canonical[0], child_canonical[1], child_canonical[3]],
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        ),
        3 => geom::fit_affine_3(
            [child_canonical[0], child_canonical[1], child_canonical[2]],
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        ),
        _ => None,
    };
    let warp = match to_unit {
        Some(xf) => WarpChain::from_op(op).compose_affine(&xf),
        None => WarpChain::from_op(op),
    };
    (edge_curves, Some(warp))
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a simple square divided into 4 equal quads by two cuts through
    /// the edge midpoints and center.
    fn simple_quad_partition() -> (Vec<Point2>, Vec<(usize, usize)>) {
        // Canonical square: 0=(0,0) 1=(1,0) 2=(1,1) 3=(0,1)
        let verts: Vec<Point2> = vec![
            [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], // canonical boundary
            [0.5, 0.0], // edge mid-bottom  (idx 4)
            [1.0, 0.5], // edge mid-right   (idx 5)
            [0.5, 1.0], // edge mid-top     (idx 6)
            [0.0, 0.5], // edge mid-left    (idx 7)
            [0.5, 0.5], // interior center  (idx 8)
        ];
        // Boundary edges (with midpoint subdivisions)
        let edges: Vec<(usize, usize)> = vec![
            (0,4),(4,1), // bottom
            (1,5),(5,2), // right
            (2,6),(6,3), // top
            (3,7),(7,0), // left
            // cuts
            (4,8),(5,8),(6,8),(7,8),
        ];
        (verts, edges)
    }

    #[test]
    fn test_face_count_quad_split() {
        let (verts, edges) = simple_quad_partition();
        let faces = enumerate_faces(&verts, &edges);
        // Should have 4 inner faces + 1 outer face = 5 total
        let inner: Vec<_> = faces.iter()
            .filter(|f| {
                let poly: Vec<Point2> = f.iter().map(|&i| verts[i]).collect();
                geom::signed_area(&poly) > 1e-9
            })
            .collect();
        assert_eq!(inner.len(), 4, "expected 4 inner faces, got {}", inner.len());
    }

    #[test]
    fn test_face_areas_sum_to_parent() {
        let (verts, edges) = simple_quad_partition();
        let faces = enumerate_faces(&verts, &edges);
        let inner_area: f64 = faces.iter()
            .map(|f| {
                let poly: Vec<Point2> = f.iter().map(|&i| verts[i]).collect();
                geom::signed_area(&poly).max(0.0)
            })
            .sum();
        assert!((inner_area - 1.0).abs() < 1e-9, "inner area sum = {inner_area}");
    }

    #[test]
    fn test_subdivide_intersections_diagonal() {
        // Two diagonals of the unit square cross at (0.5, 0.5).
        let verts: Vec<Point2> = vec![[0.0,0.0],[1.0,1.0],[1.0,0.0],[0.0,1.0]];
        let edges: Vec<(usize, usize)> = vec![(0,1),(2,3)];
        let (v2, e2) = subdivide_intersections(verts, edges);
        // Should have a new vertex at (0.5, 0.5) and 4 edges.
        assert_eq!(v2.len(), 5);
        assert_eq!(e2.len(), 4);
    }
}
