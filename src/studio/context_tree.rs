//! Multi-partition local context engine for the Unified Blueprint Studio.
//!
//! Given a focused partition `(tile, part)` placed at the identity transform in
//! blueprint world space, computes:
//! - Descendant partitions up to `down_depth` (accounting for rule alignments).
//! - Ancestor & sibling partitions up to `up_depth`, using the explicit
//!   `focus_stack` when the user stepped down from a parent, or canonical
//!   incoming parent occurrences when at the top of the stack.

use std::collections::{HashMap, VecDeque};

use frac_lang::api::{preview_partition, File, NormalizedFile, PartitionPreview};
use frac_lang::ast::{ChildRef, ChildSelector, Expr, Item, PartitionDecl, RuleBody, Substitution};
use frac_lang::normalizer::geom;

/// One frame on the user's downward navigation stack.
#[derive(Clone, Debug)]
pub struct FocusFrame {
    pub parent_tile: String,
    pub parent_part: String,
    pub child_idx: u32,
    pub child_name: Option<String>,
    /// Affine transform mapping the focused child's canonical space into `parent_tile`'s canonical space.
    pub child_to_parent: [f64; 6],
}

/// An incoming occurrence where `parent_tile.parent_part` produces a child matching `target_tile`.
#[derive(Clone, Debug)]
pub struct ParentOccurrence {
    pub parent_tile: String,
    pub parent_part: String,
    pub child_idx: u32,
    pub child_name: Option<String>,
    pub child_to_parent: [f64; 6],
}

impl ParentOccurrence {
    pub fn display_label(&self) -> String {
        match &self.child_name {
            Some(nm) => format!("{}.{} [#{}: {nm}]", self.parent_tile, self.parent_part, self.child_idx),
            None => format!("{}.{} [#{}]", self.parent_tile, self.parent_part, self.child_idx),
        }
    }
}

/// One partition instance placed in blueprint world coordinates.
#[derive(Clone, Debug)]
pub struct ContextNode {
    pub tile_name: String,
    pub part_name: String,
    /// Relative depth from focused partition (`0` = focus or sibling, `< 0` = ancestor, `> 0` = descendant).
    pub rel_depth: i32,
    pub is_focus: bool,
    pub is_ancestor: bool,
    /// Affine transform mapping this tile's canonical coordinates into blueprint world space.
    pub to_world: [f64; 6],
    /// Boundary polygon in blueprint world space.
    pub world_poly: Vec<[f64; 2]>,
    /// Cut segments in blueprint world space.
    pub world_cuts: Vec<([f64; 2], [f64; 2])>,
    /// Construction guide lines in blueprint world space.
    pub world_guides: Vec<([f64; 2], [f64; 2])>,
    /// Named & canonical vertices in blueprint world space `(name, world_pos)`.
    pub world_verts: Vec<(String, [f64; 2])>,
    pub label: String,
}

/// Complete local context snapshot around the focused partition.
#[derive(Clone, Debug)]
pub struct LocalContext {
    pub nodes: Vec<ContextNode>,
    /// Affine transform mapping the focused tile's canonical coordinates into blueprint world space.
    /// In In-Place (World) Frame, the stack root stays at `IDENTITY` so parent/sibling shapes never warp.
    /// In Canonical Frame, `focus_to_world` is `IDENTITY`.
    pub focus_to_world: [f64; 6],
    /// Incoming parent occurrences for the top-of-stack tile (used for "Go Up" & parent switcher).
    pub parent_occurrences: Vec<ParentOccurrence>,
    pub active_parent_idx: usize,
    /// `[min_x, min_y, max_x, max_y]` of the focused tile in blueprint world space.
    pub focus_bounds: [f64; 4],
    /// `[min_x, min_y, max_x, max_y]` of all context nodes combined in blueprint world space.
    pub full_bounds: [f64; 4],
}

/// Invert a 2D affine transform `[a, b, c, d, e, f]`.
pub fn invert_affine(t: &[f64; 6]) -> Option<[f64; 6]> {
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

/// Pick the preferred partition name for `tile_name` (from `pattern` rule first, else first declared partition).
pub fn default_partition_for_tile(file: &File, tile_name: &str) -> Option<String> {
    if let Some(pat) = file.items.iter().find_map(|i| match &i.node {
        Item::Pattern(p) => Some(p),
        _ => None,
    }) {
        if let Some(rule) = pat.rules.iter().find(|r| r.node.tile.0.node == tile_name) {
            if let Some(sub) = first_substitution(&rule.node.body.node) {
                if sub.tile.0.node == tile_name {
                    return Some(sub.partition.0.node.clone());
                }
            }
        }
    }
    file.items.iter().find_map(|i| match &i.node {
        Item::Partition(p) if p.tile.0.node == tile_name => Some(p.name.0.node.clone()),
        _ => None,
    })
}

/// Compute the effective child-to-parent transform for a face, incorporating any rule `alignment`.
pub fn effective_child_transform(
    file: &File,
    normalized: Option<&NormalizedFile>,
    parent_tile: &str,
    parent_part: &str,
    child_idx: u32,
    child_name: Option<&str>,
    child_tile: &str,
    base_xf: [f64; 6],
    tile_map: &HashMap<&str, &[[f64; 2]]>,
) -> [f64; 6] {
    let Some(nf) = normalized else {
        return base_xf;
    };
    let Some(elem_name) = find_rule_alignment_for_child(file, parent_tile, parent_part, child_idx, child_name) else {
        return base_xf;
    };
    let Some(&child_canon) = tile_map.get(child_tile) else {
        return base_xf;
    };
    if let Some(rot) = compute_alignment_matrix(nf, child_tile, &elem_name, child_canon) {
        geom::compose_transforms(&base_xf, &rot)
    } else {
        base_xf
    }
}

/// Find every `(parent_tile, parent_part, child_idx)` across the file that produces a child of `target_tile`.
pub fn find_parent_occurrences(
    file: &File,
    normalized: Option<&NormalizedFile>,
    tile_list: &[(String, Vec<[f64; 2]>)],
    target_tile: &str,
) -> Vec<ParentOccurrence> {
    let tile_map: HashMap<&str, &[[f64; 2]]> = tile_list
        .iter()
        .map(|(n, p)| (n.as_str(), p.as_slice()))
        .collect();
    let mut out = Vec::new();
    for item in &file.items {
        let Item::Partition(p) = &item.node else { continue };
        let pt = p.tile.0.node.as_str();
        let pp = p.name.0.node.as_str();
        let Some(&parent_poly) = tile_map.get(pt) else { continue };
        let pv = preview_partition(p, parent_poly, tile_list);
        for face in &pv.faces {
            if face.matched_tile.as_deref() == Some(target_tile) {
                if let Some(base_xf) = face.similarity_transform {
                    let xf = effective_child_transform(
                        file,
                        normalized,
                        pt,
                        pp,
                        face.index,
                        face.name.as_deref(),
                        target_tile,
                        base_xf,
                        &tile_map,
                    );
                    out.push(ParentOccurrence {
                        parent_tile: pt.to_string(),
                        parent_part: pp.to_string(),
                        child_idx: face.index,
                        child_name: face.name.clone(),
                        child_to_parent: xf,
                    });
                }
            }
        }
    }
    out
}

/// Build the multi-partition local context around `(focus_tile, focus_part)`.
///
/// When `canonical_frame == false` (**In-Place World Frame**, default), the root of
/// `focus_stack` stays fixed at `IDENTITY` so parent & sibling polygons never warp or
/// shear when you step down into a child!
/// When `canonical_frame == true` (**Canonical Frame**), the focused tile is placed at
/// `IDENTITY` and ancestors are mapped via inverse affine transforms.
#[allow(clippy::too_many_arguments)]
pub fn build_local_context(
    file: &File,
    normalized: Option<&NormalizedFile>,
    tile_list: &[(String, Vec<[f64; 2]>)],
    focus_tile: &str,
    focus_part: &str,
    focus_stack: &[FocusFrame],
    parent_choice_idx: usize,
    up_depth: usize,
    down_depth: usize,
    canonical_frame: bool,
) -> LocalContext {
    let tile_map: HashMap<&str, &[[f64; 2]]> = tile_list
        .iter()
        .map(|(n, p)| (n.as_str(), p.as_slice()))
        .collect();
    let part_map: HashMap<(&str, &str), &PartitionDecl> = file
        .items
        .iter()
        .filter_map(|i| match &i.node {
            Item::Partition(p) => Some(((p.tile.0.node.as_str(), p.name.0.node.as_str()), p)),
            _ => None,
        })
        .collect();

    let mut nodes: Vec<ContextNode> = Vec::new();
    let mut preview_cache: HashMap<(String, String), PartitionPreview> = HashMap::new();
    const MAX_CONTEXT_NODES: usize = 2048;

    // Precompute prefix transforms along `focus_stack` so In-Place Frame places the stack root at IDENTITY
    // with zero matrix inversion drift.
    let mut stack_world_xforms: Vec<[f64; 6]> = Vec::with_capacity(focus_stack.len() + 1);
    let mut accum = geom::IDENTITY_TRANSFORM;
    stack_world_xforms.push(accum);
    for frame in focus_stack {
        accum = geom::compose_transforms(&accum, &frame.child_to_parent);
        stack_world_xforms.push(accum);
    }

    let focus_to_world = if canonical_frame || focus_stack.is_empty() {
        geom::IDENTITY_TRANSFORM
    } else {
        *stack_world_xforms.last().unwrap()
    };

    // 1. Focused partition at `focus_to_world`
    let has_focus = if let (Some(&poly), Some(&part)) =
        (tile_map.get(focus_tile), part_map.get(&(focus_tile, focus_part)))
    {
        nodes.push(make_context_node(
            focus_tile,
            focus_part,
            poly,
            part,
            0,
            true,
            false,
            focus_to_world,
            format!("{focus_tile}.{focus_part}"),
        ));
        true
    } else {
        false
    };

    // Incoming parent occurrences for the top-most tile on the stack (or focus_tile if stack is empty)
    let top_tile = focus_stack
        .first()
        .map(|f| f.parent_tile.as_str())
        .unwrap_or(focus_tile);
    let parent_occurrences = find_parent_occurrences(file, normalized, tile_list, top_tile);
    let active_parent_idx = if parent_occurrences.is_empty() {
        0
    } else {
        parent_choice_idx % parent_occurrences.len()
    };

    // 2. Recurse UP into ancestors FIRST so parents/siblings are NEVER evicted by deep descendants.
    let mut cur_tile = focus_tile.to_string();
    let mut cur_to_world = focus_to_world;
    let mut stack_cursor = focus_stack.len();
    let mut ancestor_sibling_jobs: Vec<(String, String, [f64; 6], i32, usize, u32)> = Vec::new();

    for step in 1..=up_depth {
        let (pt, pp, skip_child_idx, parent_to_world) = if stack_cursor > 0 {
            stack_cursor -= 1;
            let f = &focus_stack[stack_cursor];
            let p_world = if !canonical_frame {
                stack_world_xforms[stack_cursor]
            } else {
                let Some(inv_xf) = invert_affine(&f.child_to_parent) else {
                    break;
                };
                geom::compose_transforms(&cur_to_world, &inv_xf)
            };
            (
                f.parent_tile.clone(),
                f.parent_part.clone(),
                f.child_idx,
                p_world,
            )
        } else {
            let occs = if step == 1 && focus_stack.is_empty() {
                parent_occurrences.clone()
            } else {
                find_parent_occurrences(file, normalized, tile_list, &cur_tile)
            };
            if occs.is_empty() {
                break;
            }
            let idx = if step == 1 && focus_stack.is_empty() {
                active_parent_idx
            } else {
                0
            };
            let o = &occs[idx % occs.len()];
            let Some(inv_xf) = invert_affine(&o.child_to_parent) else {
                break;
            };
            let p_world = geom::compose_transforms(&cur_to_world, &inv_xf);
            (
                o.parent_tile.clone(),
                o.parent_part.clone(),
                o.child_idx,
                p_world,
            )
        };

        if let (Some(&poly), Some(&part)) =
            (tile_map.get(pt.as_str()), part_map.get(&(pt.as_str(), pp.as_str())))
        {
            nodes.push(make_context_node(
                &pt,
                &pp,
                poly,
                part,
                -(step as i32),
                false,
                true,
                parent_to_world,
                format!("{pt}.{pp}"),
            ));

            let sibling_down = down_depth.saturating_sub(step.saturating_sub(1)).min(1);
            if sibling_down > 0 {
                ancestor_sibling_jobs.push((
                    pt.clone(),
                    pp.clone(),
                    parent_to_world,
                    -(step as i32) + 1,
                    sibling_down,
                    skip_child_idx,
                ));
            }
        }

        cur_tile = pt;
        cur_to_world = parent_to_world;
    }

    // 3. Expand immediate sibling tiles around ancestors (before deep descendants)
    for (pt, pp, parent_to_world, rel_depth, sibling_down, skip_child_idx) in ancestor_sibling_jobs {
        if nodes.len() >= MAX_CONTEXT_NODES {
            break;
        }
        expand_down_bfs(
            file,
            normalized,
            tile_list,
            &tile_map,
            &part_map,
            &mut preview_cache,
            &pt,
            &pp,
            parent_to_world,
            rel_depth,
            sibling_down,
            Some(skip_child_idx),
            &mut nodes,
            MAX_CONTEXT_NODES,
        );
    }

    // 4. Expand DOWN breadth-first into children/grandchildren of the focused partition so
    //    every shallower depth level finishes completely before deeper levels are added.
    if has_focus && down_depth > 0 && nodes.len() < MAX_CONTEXT_NODES {
        expand_down_bfs(
            file,
            normalized,
            tile_list,
            &tile_map,
            &part_map,
            &mut preview_cache,
            focus_tile,
            focus_part,
            focus_to_world,
            1,
            down_depth,
            None,
            &mut nodes,
            MAX_CONTEXT_NODES,
        );
    }

    let focus_bounds = nodes
        .first()
        .map(|n| poly_bounds(&n.world_poly))
        .unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let mut full_bounds = focus_bounds;
    for n in &nodes {
        let b = poly_bounds(&n.world_poly);
        full_bounds[0] = full_bounds[0].min(b[0]);
        full_bounds[1] = full_bounds[1].min(b[1]);
        full_bounds[2] = full_bounds[2].max(b[2]);
        full_bounds[3] = full_bounds[3].max(b[3]);
    }

    LocalContext {
        nodes,
        focus_to_world,
        parent_occurrences,
        active_parent_idx,
        focus_bounds,
        full_bounds,
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_down_bfs(
    file: &File,
    normalized: Option<&NormalizedFile>,
    tile_list: &[(String, Vec<[f64; 2]>)],
    tile_map: &HashMap<&str, &[[f64; 2]]>,
    part_map: &HashMap<(&str, &str), &PartitionDecl>,
    preview_cache: &mut HashMap<(String, String), PartitionPreview>,
    root_tile: &str,
    root_part: &str,
    root_to_world: [f64; 6],
    start_rel_depth: i32,
    max_depth: usize,
    root_skip_child: Option<u32>,
    out: &mut Vec<ContextNode>,
    max_nodes: usize,
) {
    if max_depth == 0 || out.len() >= max_nodes {
        return;
    }

    struct BfsItem {
        parent_tile: String,
        parent_part: String,
        parent_to_world: [f64; 6],
        rel_depth: i32,
        remaining_depth: usize,
        skip_child: Option<u32>,
    }

    let mut queue = VecDeque::new();
    queue.push_back(BfsItem {
        parent_tile: root_tile.to_string(),
        parent_part: root_part.to_string(),
        parent_to_world: root_to_world,
        rel_depth: start_rel_depth,
        remaining_depth: max_depth,
        skip_child: root_skip_child,
    });

    while let Some(item) = queue.pop_front() {
        if item.remaining_depth == 0 || out.len() >= max_nodes {
            break;
        }
        let key = (item.parent_tile.clone(), item.parent_part.clone());
        if !preview_cache.contains_key(&key) {
            let (Some(&parent_poly), Some(&part_decl)) = (
                tile_map.get(item.parent_tile.as_str()),
                part_map.get(&(item.parent_tile.as_str(), item.parent_part.as_str())),
            ) else {
                continue;
            };
            preview_cache.insert(key.clone(), preview_partition(part_decl, parent_poly, tile_list));
        }
        let Some(pv) = preview_cache.get(&key) else {
            continue;
        };

        for face in &pv.faces {
            if out.len() >= max_nodes {
                break;
            }
            if item.skip_child == Some(face.index) {
                continue;
            }
            let (Some(child_tile), Some(base_xf)) =
                (face.matched_tile.as_deref(), face.similarity_transform)
            else {
                continue;
            };
            let child_to_parent = effective_child_transform(
                file,
                normalized,
                &item.parent_tile,
                &item.parent_part,
                face.index,
                face.name.as_deref(),
                child_tile,
                base_xf,
                tile_map,
            );
            let child_to_world = geom::compose_transforms(&item.parent_to_world, &child_to_parent);
            let Some(child_part) = default_partition_for_tile(file, child_tile) else {
                continue;
            };
            let (Some(&child_poly), Some(&child_part_decl)) = (
                tile_map.get(child_tile),
                part_map.get(&(child_tile, child_part.as_str())),
            ) else {
                continue;
            };

            let label = match &face.name {
                Some(nm) => format!("{nm} ({child_tile})"),
                None => format!("#{} ({child_tile})", face.index),
            };
            out.push(make_context_node(
                child_tile,
                &child_part,
                child_poly,
                child_part_decl,
                item.rel_depth,
                false,
                false,
                child_to_world,
                label,
            ));

            if item.remaining_depth > 1 {
                queue.push_back(BfsItem {
                    parent_tile: child_tile.to_string(),
                    parent_part: child_part,
                    parent_to_world: child_to_world,
                    rel_depth: item.rel_depth + 1,
                    remaining_depth: item.remaining_depth - 1,
                    skip_child: None,
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_context_node(
    tile_name: &str,
    part_name: &str,
    canonical: &[[f64; 2]],
    part: &PartitionDecl,
    rel_depth: i32,
    is_focus: bool,
    is_ancestor: bool,
    to_world: [f64; 6],
    label: String,
) -> ContextNode {
    let world_poly: Vec<[f64; 2]> = canonical
        .iter()
        .map(|&p| geom::apply_transform(&to_world, p))
        .collect();

    let mut local_verts: HashMap<String, [f64; 2]> = HashMap::new();
    let mut world_verts: Vec<(String, [f64; 2])> = Vec::new();
    for (i, &p) in canonical.iter().enumerate() {
        let name = format!("v{i}");
        local_verts.insert(name.clone(), p);
        world_verts.push((name, geom::apply_transform(&to_world, p)));
    }
    for pv in &part.vertices {
        let p = [pv.node.pos.node.x, pv.node.pos.node.y];
        let name = pv.node.name.0.node.clone();
        local_verts.insert(name.clone(), p);
        world_verts.push((name, geom::apply_transform(&to_world, p)));
    }

    let mut world_cuts = Vec::with_capacity(part.cuts.len());
    for cut in &part.cuts {
        if let (Some(&pa), Some(&pb)) = (
            local_verts.get(&cut.node.from.0.node),
            local_verts.get(&cut.node.to.0.node),
        ) {
            world_cuts.push((
                geom::apply_transform(&to_world, pa),
                geom::apply_transform(&to_world, pb),
            ));
        }
    }

    let mut world_guides = Vec::with_capacity(part.guides.len());
    for g in &part.guides {
        if let (Some(&pa), Some(&pb)) = (
            local_verts.get(&g.node.from.0.node),
            local_verts.get(&g.node.to.0.node),
        ) {
            world_guides.push((
                geom::apply_transform(&to_world, pa),
                geom::apply_transform(&to_world, pb),
            ));
        }
    }

    ContextNode {
        tile_name: tile_name.to_string(),
        part_name: part_name.to_string(),
        rel_depth,
        is_focus,
        is_ancestor,
        to_world,
        world_poly,
        world_cuts,
        world_guides,
        world_verts,
        label,
    }
}

fn poly_bounds(poly: &[[f64; 2]]) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in poly {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    if !min_x.is_finite() {
        [0.0, 0.0, 1.0, 1.0]
    } else {
        [min_x, min_y, max_x, max_y]
    }
}

fn first_substitution(body: &RuleBody) -> Option<&Substitution> {
    match body {
        RuleBody::Substitute(s) => Some(&s.node),
        RuleBody::If { then_branch, .. } => first_substitution(&then_branch.node),
    }
}

fn find_rule_alignment_for_child(
    file: &File,
    parent_tile: &str,
    parent_part: &str,
    child_idx: u32,
    child_name: Option<&str>,
) -> Option<String> {
    let pat = file.items.iter().find_map(|i| match &i.node {
        Item::Pattern(p) => Some(p),
        _ => None,
    })?;
    let rule = pat.rules.iter().find(|r| r.node.tile.0.node == parent_tile)?;

    fn find_sub<'a>(body: &'a RuleBody, tile: &str, part: &str) -> Option<&'a Substitution> {
        match body {
            RuleBody::Substitute(s) => {
                if s.node.tile.0.node == tile && s.node.partition.0.node == part {
                    Some(&s.node)
                } else {
                    None
                }
            }
            RuleBody::If { then_branch, else_branch, .. } => {
                find_sub(&then_branch.node, tile, part).or_else(|| find_sub(&else_branch.node, tile, part))
            }
        }
    }

    let sub = find_sub(&rule.node.body.node, parent_tile, parent_part)?;
    let mut result = None;
    for inj in &sub.child_injections {
        let matches = match &inj.node.selector.node {
            ChildSelector::All => true,
            ChildSelector::List(l) => l.iter().any(|r| match &r.node {
                ChildRef::Index(i) => *i == child_idx,
                ChildRef::Name(n) => child_name == Some(n.0.node.as_str()),
            }),
            ChildSelector::Except(l) => !l.iter().any(|r| match &r.node {
                ChildRef::Index(i) => *i == child_idx,
                ChildRef::Name(n) => child_name == Some(n.0.node.as_str()),
            }),
        };
        if matches {
            if let Some(ref al) = inj.node.alignment {
                if let Expr::GroupElem { element, .. } = &al.node {
                    result = Some(element.node.clone());
                }
            }
        }
    }
    result
}

fn compute_alignment_matrix(
    nf: &NormalizedFile,
    tile_name: &str,
    elem_name: &str,
    canonical: &[[f64; 2]],
) -> Option<[f64; 6]> {
    let nt = nf.tiles.get(tile_name)?;
    let entry = nt.group_perm.iter().find(|e| e.name == elem_name)?;
    if entry.perm.len() != canonical.len() || canonical.len() < 3 {
        return None;
    }
    let permuted: Vec<[f64; 2]> = entry.perm.iter().map(|&idx| canonical[idx]).collect();
    let (xf, _) = geom::fit_affine_to_polygon(canonical, &permuted)?;
    Some(xf)
}
