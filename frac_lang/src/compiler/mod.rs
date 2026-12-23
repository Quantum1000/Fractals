//! Compiled flat-slot VM, viewport culling, ear-clipping triangulation, and
//! WGSL shader codegen for `frac_lang`.

pub mod ir;
pub mod vm;
pub mod wgsl;

use crate::ast::Item;
use crate::normalizer::{geom, NormalizedFile};

pub use ir::{
    CompiledChild, CompiledPartition, CompiledSlot, CompiledTile, CompiledUniform, IrShade,
    IrWarpCall, PartitionId, SlotId, SlotVal, TileId, UniformId,
};
pub use vm::{
    compute_blueprint_warp_context, eval_root_warp_op, evaluate_pixel_exact,
    evaluate_shaded_preview, evaluate_shaded_preview_warped, evaluate_task,
    evaluate_task_cancelable, evaluate_task_streaming, evaluate_task_with_counter,
    expand_seed_tasks, pick_tile_at, render_reference_option_a_rgba, trace_child_path_slots,
    BlueprintWarpContext, EvalScratch, EvalTask, IncrementalEvaluator, PickedStep, PickedTile,
    ShadedPreviewPoly, WarpedAncestorContext,
};
pub use wgsl::{
    pack_uniform_vec4, GpuShadePlan, GpuUniformBinding, LeafChannelBinding, MAX_LEAF_FLOATS,
};

/// One leaf tile instance ready for GPU instanced rendering (88 bytes, C layout).
///
/// Matches WGSL `VsIn` vertex attributes `@location(1..=6)`:
/// - `xform0`: `(a, b, c)` for `world_x = a*u + b*v + c`
/// - `xform1`: `(d, e, f)` for `world_y = d*u + e*v + f`
/// - `channels`: up to 16 `f32` leaf channel values (`ch0..ch3`), or pre-shaded RGBA in `0..4`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TileInstance {
    pub xform0: [f32; 3],
    pub xform1: [f32; 3],
    pub channels: [f32; MAX_LEAF_FLOATS],
}

/// One tessellated vertex of a warped/curved leaf tile ready for GPU rendering.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WarpedVertex {
    pub world_pos: [f32; 2],
    pub local_uv: [f32; 2],
    pub outward_dir: [f32; 2],
    pub channels: [f32; MAX_LEAF_FLOATS],
}

/// Instanced affine leaf tiles + adaptive tessellated warped/curved leaf meshes.
#[derive(Clone, Debug)]
pub struct RenderBatches {
    pub by_tile: Vec<Vec<TileInstance>>,
    /// Tessellated vertices for leaves under non-affine warps or curved edges.
    pub warped_vertices: Vec<WarpedVertex>,
    /// Triangle indices into `warped_vertices` (3 indices per triangle).
    pub warped_indices: Vec<u32>,
    /// Number of warped leaf tiles represented in `warped_vertices`.
    pub warped_tile_count: usize,
    /// True if evaluation hit `FastEvalConfig::max_instances` and stopped early.
    pub truncated: bool,
}

impl RenderBatches {
    pub fn new(tile_count: usize) -> Self {
        Self {
            by_tile: vec![Vec::new(); tile_count],
            warped_vertices: Vec::new(),
            warped_indices: Vec::new(),
            warped_tile_count: 0,
            truncated: false,
        }
    }

    pub fn total_instances(&self) -> usize {
        self.by_tile.iter().map(|v| v.len()).sum::<usize>() + self.warped_tile_count
    }

    /// Clear all emitted instances while retaining allocated `Vec` capacity for streaming reuse.
    pub fn clear(&mut self) {
        for v in &mut self.by_tile {
            v.clear();
        }
        self.warped_vertices.clear();
        self.warped_indices.clear();
        self.warped_tile_count = 0;
        self.truncated = false;
    }

    pub fn merge(&mut self, mut other: RenderBatches) {
        self.truncated |= other.truncated;
        for (dst, mut src) in self.by_tile.iter_mut().zip(other.by_tile) {
            dst.append(&mut src);
        }
        if !other.warped_indices.is_empty() {
            let base = self.warped_vertices.len() as u32;
            self.warped_vertices.append(&mut other.warped_vertices);
            self.warped_indices.reserve(other.warped_indices.len());
            for idx in other.warped_indices {
                self.warped_indices.push(base + idx);
            }
            self.warped_tile_count += other.warped_tile_count;
        }
    }
}

/// Optional world-space viewport rectangle used to prune offscreen subtrees.
#[derive(Clone, Copy, Debug)]
pub struct EvalViewport {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

/// How tile size is measured when `FastEvalConfig::min_size` is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SizeMetric {
    /// Minimum thickness: smallest singular value `σ_min(T) * canonical_min_width`.
    /// Stops sheared/thin slivers as soon as their thickness drops below `min_size`.
    #[default]
    MinThickness,
    /// Area-equivalent size: `sqrt(|det(T)| * canonical_area)`.
    AreaScale,
}

#[derive(Clone, Debug)]
pub struct FastEvalConfig {
    pub max_depth: u32,
    pub min_size: Option<f64>,
    pub size_metric: SizeMetric,
    pub viewport: Option<EvalViewport>,
    /// Hard safety cap on emitted leaf instances to protect GPU buffer limits.
    pub max_instances: Option<usize>,
    /// Approximate screen/export pixel density (`pixels / world_unit`) used to choose
    /// adaptive curve subdivision for warped/curved tiles.
    pub px_per_world: f64,
    /// When `true`, skip `prog.root_warp` during evaluation so tiles are emitted in flat
    /// rectilinear `(u, v)` strip coordinates (used by the GPU inverse-pullback renderer),
    /// while still scaling `min_size` cutoffs by the real `root_warp` Jacobian!
    pub skip_root_warp: bool,
}

impl Default for FastEvalConfig {
    fn default() -> Self {
        Self {
            max_depth: 7,
            min_size: None,
            size_metric: SizeMetric::MinThickness,
            viewport: None,
            max_instances: Some(1_500_000),
            px_per_world: 800.0,
            skip_root_warp: false,
        }
    }
}

/// A compiled `.frac` pattern ready for fast CPU evaluation and `wgpu` rendering.
#[derive(Clone, Debug)]
pub struct CompiledProgram {
    pub root_tile: TileId,
    /// Optional outer pattern warp (`warp <kind>(...)` inside `pattern`).
    pub root_warp: Option<IrWarpCall>,
    /// `[min_x, min_y, max_x, max_y]` of the root tile (including default outer warp if any).
    pub root_bounds: [f64; 4],
    pub tiles: Vec<CompiledTile>,
    pub partitions: Vec<CompiledPartition>,
    pub group_elem_names: Vec<String>,
    pub slots: Vec<CompiledSlot>,
    pub initial_slots: Vec<SlotVal>,
    pub uniforms: Vec<CompiledUniform>,
    pub shade: IrShade,
    pub gpu_shade: GpuShadePlan,
    pub local_count: usize,
    pub needs_pos: bool,
    pub needs_geom_decomp: bool,
    pub needs_random: bool,
}

impl CompiledProgram {
    /// Default uniform values vector (clone and mutate in UI to tweak params).
    pub fn default_uniforms(&self) -> Vec<SlotVal> {
        self.uniforms.iter().map(|u| u.default.clone()).collect()
    }

    /// Pack the uniform `params` array for `FrameUniforms` on GPU (`param_vec4_count × [f32; 4]`).
    pub fn pack_gpu_params(&self, uniform_values: &[SlotVal]) -> Vec<[f32; 4]> {
        let mut out = vec![[0.0f32; 4]; self.gpu_shade.param_vec4_count];
        for binding in &self.gpu_shade.uniform_bindings {
            if let Some(val) = uniform_values.get(binding.uniform_id) {
                out[binding.vec4_index] = pack_uniform_vec4(val);
            }
        }
        out
    }

    /// Exact containing clip shape `∂T` for the root tile when a Type-2 chart `root_warp`
    /// (`log_polar`, `perimeter_spiral`) is active.
    ///
    /// Guarantees chart warps respect ANY tile boundary (circle, square, triangle, pentagon,
    /// curved tile) without ever distorting `∂T`!
    pub fn root_clip_shape(&self, uniform_values: &[SlotVal]) -> Option<crate::warp::ClipShape> {
        let op = vm::eval_root_warp_op(self, uniform_values)?;
        let root_tile = &self.tiles[self.root_tile as usize];
        match op {
            crate::warp::WarpOp::LogPolar { .. }
            | crate::warp::WarpOp::PerimeterSpiral { .. } => {
                Some(crate::warp::ClipShape::from_tile(
                    &root_tile.canonical,
                    &root_tile.edge_curves,
                    root_tile.circle,
                ))
            }
            _ => None,
        }
    }

    /// Compute effective world-space root bounds under the active uniform values
    /// (accounts for outer pattern `warp` / root tile `warp` / curved root edges / infinite peels).
    pub fn effective_root_bounds(&self, uniform_values: &[SlotVal]) -> [f64; 4] {
        if let Some(clip) = self.root_clip_shape(uniform_values) {
            return clip.bounds();
        }
        let root_warp = vm::build_root_warp(self, uniform_values);
        let root_tile = &self.tiles[self.root_tile as usize];
        let root_pts = &root_tile.canonical;
        if root_warp.is_pure_affine() {
            compute_bounds(root_pts)
        } else {
            let mut b = root_warp.conservative_bounds(root_pts);
            if !root_tile.peel_shifts.is_empty() {
                let c = root_tile.canonical_centroid;
                for &[du, dv] in &root_tile.peel_shifts {
                    for &s in &[1.0, 3.0, 8.0, 16.0] {
                        let p = root_warp.eval([c[0] + s * du, c[1] + s * dv]);
                        if p[0].is_finite() && p[1].is_finite() {
                            b[0] = b[0].min(p[0]);
                            b[1] = b[1].min(p[1]);
                            b[2] = b[2].max(p[0]);
                            b[3] = b[3].max(p[1]);
                        }
                    }
                }
            }
            b
        }
    }
}

/// Compile a `NormalizedFile` into a `CompiledProgram` (returns `None` if there is no `pattern`).
pub fn compile(nf: &NormalizedFile) -> Option<CompiledProgram> {
    let pattern = nf.file.items.iter().find_map(|i| {
        if let Item::Pattern(p) = &i.node { Some(p) } else { None }
    })?;

    let mut c = ir::Compiler::new(nf);

    // 1. Assign dense TileIds and collect canonical polygons + curved edges + circles + tile warps.
    let mut tile_canonicals: Vec<(
        String,
        Vec<[f64; 2]>,
        Vec<crate::warp::CurveEdge>,
        Option<([f64; 2], f64)>,
        Option<crate::ast::WarpCall>,
    )> = Vec::new();
    for item in &nf.file.items {
        if let Item::Tile(t) = &item.node {
            let name = t.name.0.node.clone();
            let id = tile_canonicals.len() as TileId;
            let pts: Vec<[f64; 2]> = t.canonical.iter().map(|p| [p.node.x, p.node.y]).collect();
            let mut edges = Vec::new();
            if !t.edge_curves.is_empty() && pts.len() >= 3 {
                edges = (0..pts.len())
                    .map(|i| crate::warp::CurveEdge::Line {
                        a: pts[i],
                        b: pts[(i + 1) % pts.len()],
                    })
                    .collect();
                for ec in &t.edge_curves {
                    let ei = ec.node.edge_index.node as usize;
                    if ei < pts.len() {
                        edges[ei] = crate::normalizer::topology::edge_curve_to_warp(
                            pts[ei],
                            pts[(ei + 1) % pts.len()],
                            &ec.node.curve,
                        );
                    }
                }
            }
            let circle = t.circle.as_ref().map(|c| ([c.node.center.x, c.node.center.y], c.node.radius));
            c.tile_ids.insert(name.clone(), id);
            tile_canonicals.push((name, pts, edges, circle, t.warp.as_ref().map(|w| w.node.clone())));
        }
    }

    let root_tile = *c.tile_ids.get(&pattern.root.0.node)?;

    // 2. Assign dense PartitionIds and build CompiledPartitions.
    let is_chart_warp_name = |k: &str| {
        matches!(
            k,
            "log_polar"
                | "spiral"
                | "log_polar_square"
                | "conformal_square_spiral"
                | "perimeter_spiral"
                | "tile_spiral"
                | "square_spiral"
                | "polar"
                | "bipolar"
                | "concentric"
                | "radial_perimeter"
                | "circle_square"
        )
    };
    let root_is_chart = pattern
        .warp
        .as_ref()
        .map_or(false, |w| is_chart_warp_name(w.node.kind.node.as_str()));
    let root_tile_name = pattern.root.0.node.as_str();
    let unit_sq_pts = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    let mut part_keys: Vec<(String, String)> = nf.partitions.keys().cloned().collect();
    part_keys.sort();
    let mut partitions = Vec::with_capacity(part_keys.len());
    for (idx, key) in part_keys.into_iter().enumerate() {
        c.part_ids.insert(key.clone(), idx as PartitionId);
        let npart = &nf.partitions[&key];
        let tile_has_chart = (root_is_chart && key.0 == root_tile_name)
            || c.tile_ids
                .get(&key.0)
                .and_then(|&tid| tile_canonicals[tid as usize].4.as_ref())
                .map_or(false, |w| is_chart_warp_name(w.kind.node.as_str()));
        let non_peel_count = npart.children.iter().filter(|ch| !ch.is_peel).count();
        let is_chart_cell_binding = tile_has_chart
            && non_peel_count == 1
            && (npart.children.iter().any(|ch| ch.is_peel)
                || npart
                    .children
                    .iter()
                    .find(|ch| !ch.is_peel)
                    .map_or(false, |ch| ch.tile_type != key.0));
        let mut peel_shifts = Vec::new();
        let children = npart.children.iter().map(|ch| {
            let tile_id = c.tile_ids.get(&ch.tile_type).copied().unwrap_or(0);
            if ch.is_peel {
                peel_shifts.push([ch.similarity_transform[2], ch.similarity_transform[5]]);
            }
            let (polygon, similarity_transform, curve_warp) = if is_chart_cell_binding && !ch.is_peel {
                // In chart space Ω = (u, v), the root peel band covers the clean unit strip [0, 1]^2
                // regardless of whether the containing clip shape ∂T is a circle, triangle, or pentagon!
                let child_pts = &tile_canonicals[tile_id as usize].1;
                let xf = if child_pts.len() == 4 {
                    geom::fit_affine_3(
                        [child_pts[0], child_pts[1], child_pts[3]],
                        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                    )
                    .unwrap_or(geom::IDENTITY_TRANSFORM)
                } else {
                    geom::IDENTITY_TRANSFORM
                };
                (unit_sq_pts.clone(), xf, None)
            } else {
                (ch.polygon.clone(), ch.similarity_transform, ch.curve_warp.clone())
            };
            CompiledChild {
                tile_id,
                polygon,
                similarity_transform,
                curve_warp,
                index: ch.index,
                name: ch.name.clone(),
                is_peel: ch.is_peel,
            }
        }).collect();
        let part_label = format!("{}.{}", key.0, key.1);
        partitions.push(CompiledPartition { name: part_label, children, peel_shifts });
    }

    // 3. Flatten uniforms and state slots.
    c.setup_pattern_layout(pattern);

    // 3b. Lower optional outer pattern warp.
    let root_warp = pattern.warp.as_ref().map(|w| c.lower_warp_call(&w.node));

    // 4. Lower rules (one per tile type).
    let mut tile_rules: Vec<Option<ir::IrRuleBody>> = vec![None; tile_canonicals.len()];
    for rule in &pattern.rules {
        if let Some(&tid) = c.tile_ids.get(&rule.node.tile.0.node) {
            tile_rules[tid as usize] = Some(c.lower_rule_body(&rule.node.body.node, pattern));
        }
    }

    // 5. Lower shade & compile WGSL.
    let shade = c.lower_shade(pattern);
    let gpu_shade = wgsl::compile_wgsl(&shade, &c.slots, &c.uniforms);

    // 6. Build CompiledTiles with ear-clipped triangulation and precomputed alignment matrices.
    let mut tiles = Vec::with_capacity(tile_canonicals.len());
    for (idx, (name, canonical, edge_curves, circle, tile_warp_ast)) in tile_canonicals.into_iter().enumerate() {
        let centroid = circle.map(|(c, _)| c).unwrap_or_else(|| geom::interior_point(&canonical));
        let radius = circle.map(|(_, r)| r).unwrap_or_else(|| {
            canonical.iter()
                .map(|&p| geom::dist(p, centroid))
                .fold(0.0f64, f64::max)
        });
        let canonical_min_width = compute_min_width(&canonical);
        let canonical_area = geom::area(&canonical);
        let (tri_vertices, tri_indices) = triangulate_polygon(&canonical);
        let (tri_prev_vertices, tri_next_vertices) = compute_ccw_neighbors(&canonical);
        let alignment_matrices: Vec<Option<[f64; 6]>> = c.group_elem_names.iter()
            .map(|ename| ir::compute_alignment_matrix(&name, ename, &canonical, nf))
            .collect();
        let group_perms: Vec<Option<Vec<u8>>> = c.group_elem_names.iter()
            .map(|ename| ir::lookup_group_perm(&name, ename, nf))
            .collect();
        let curve_warp = crate::warp::build_canonical_curve_warp(&canonical, &edge_curves).map(|op| {
            let to_unit = match canonical.len() {
                4 => geom::fit_affine_3(
                    [canonical[0], canonical[1], canonical[3]],
                    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                ),
                3 => geom::fit_affine_3(
                    [canonical[0], canonical[1], canonical[2]],
                    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                ),
                _ => None,
            };
            match to_unit {
                Some(xf) => crate::warp::WarpChain::from_op(op).compose_affine(&xf),
                None => crate::warp::WarpChain::from_op(op),
            }
        });
        let warp = tile_warp_ast.as_ref().map(|w| c.lower_warp_call(w));
        let rule = tile_rules[idx].take();
        let mut tile_peel_shifts = Vec::new();
        if let Some(ref rb) = rule {
            collect_rule_peel_shifts(rb, &partitions, &mut tile_peel_shifts);
        }
        tiles.push(CompiledTile {
            id: idx as TileId,
            name,
            canonical,
            canonical_centroid: centroid,
            canonical_radius: radius,
            canonical_min_width,
            canonical_area,
            tri_vertices,
            tri_prev_vertices,
            tri_next_vertices,
            tri_indices,
            alignment_matrices,
            group_perms,
            edge_curves,
            circle,
            curve_warp,
            warp,
            peel_shifts: tile_peel_shifts,
            rule,
        });
    }

    let initial_slots = c.slots.iter().map(|s| s.initial.clone()).collect();

    let mut prog = CompiledProgram {
        root_tile,
        root_warp,
        root_bounds: [0.0, 0.0, 1.0, 1.0],
        tiles,
        partitions,
        group_elem_names: c.group_elem_names,
        slots: c.slots,
        initial_slots,
        uniforms: c.uniforms,
        shade,
        gpu_shade,
        local_count: c.next_local.max(1),
        needs_pos: c.needs_pos,
        needs_geom_decomp: c.needs_geom_decomp,
        needs_random: c.needs_random,
    };
    let defaults = prog.default_uniforms();
    prog.root_bounds = prog.effective_root_bounds(&defaults);
    Some(prog)
}

/// Evaluate a `CompiledProgram` synchronously on a single thread.
pub fn evaluate_batches(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
) -> RenderBatches {
    let mut batches = RenderBatches::new(prog.tiles.len());
    let mut scratch = EvalScratch::new(prog.local_count);
    let root = EvalTask {
        tile_id: prog.root_tile,
        warp: vm::build_root_warp_for_cfg(prog, uniforms, cfg),
        slots: prog.initial_slots.clone(),
        depth: 0,
    };
    evaluate_task(prog, uniforms, cfg, &root, &mut scratch, &mut batches);
    batches
}

fn compute_bounds(pts: &[[f64; 2]]) -> [f64; 4] {
    if pts.is_empty() {
        return [0.0, 0.0, 1.0, 1.0];
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in pts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    [min_x, min_y, max_x, max_y]
}

/// Compute `(prev, next)` boundary neighbors for each canonical vertex,
/// oriented so that `prev → curr → next` always runs CCW around the polygon
/// interior (even if the input canonical list was CW).
fn compute_ccw_neighbors(poly: &[[f64; 2]]) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let n = poly.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let ccw = geom::signed_area(poly) >= 0.0;
    let mut prevs = Vec::with_capacity(n);
    let mut nexts = Vec::with_capacity(n);
    for i in 0..n {
        let p = poly[(i + n - 1) % n];
        let nx = poly[(i + 1) % n];
        if ccw {
            prevs.push([p[0] as f32, p[1] as f32]);
            nexts.push([nx[0] as f32, nx[1] as f32]);
        } else {
            prevs.push([nx[0] as f32, nx[1] as f32]);
            nexts.push([p[0] as f32, p[1] as f32]);
        }
    }
    (prevs, nexts)
}

/// Effective thickness of a polygon for `SizeMetric::MinThickness` cutoffs.
///
/// For convex polygons, computes the minimum bounding width (altitude) across
/// all edge normals. For concave polygons, caps that width by the diameter of
/// the largest inscribed circle (`2 * pole_of_inaccessibility().1`) so thin
/// concave arms stop subdividing at their true interior thickness rather than
/// the convex hull width.
fn compute_min_width(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut min_w = f64::INFINITY;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let len = (ex * ex + ey * ey).sqrt();
        if len < 1e-12 {
            continue;
        }
        // Unit normal to edge (a, b)
        let nx = -ey / len;
        let ny = ex / len;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &[px, py] in pts {
            let proj = px * nx + py * ny;
            lo = lo.min(proj);
            hi = hi.max(proj);
        }
        min_w = min_w.min(hi - lo);
    }
    let outer_w = if min_w.is_finite() { min_w } else { 0.0 };
    if geom::is_convex(pts) {
        outer_w
    } else {
        let (_, r_max) = geom::pole_of_inaccessibility(pts);
        if r_max > 0.0 {
            outer_w.min(2.0 * r_max)
        } else {
            outer_w
        }
    }
}

/// Ear-clipping triangulation of a simple (convex or concave) polygon.
/// Handles both CCW and CW winding. Returns `(vertices_f32, triangle_indices)`.
pub fn triangulate_polygon(poly: &[[f64; 2]]) -> (Vec<[f32; 2]>, Vec<u32>) {
    let verts: Vec<[f32; 2]> = poly.iter().map(|&[x, y]| [x as f32, y as f32]).collect();
    let indices = geom::triangulate_indices(poly);
    (verts, indices)
}

fn collect_rule_peel_shifts(
    body: &ir::IrRuleBody,
    partitions: &[CompiledPartition],
    out: &mut Vec<[f64; 2]>,
) {
    match body {
        ir::IrRuleBody::Substitute(sub) => {
            if let Some(p) = partitions.get(sub.partition_id as usize) {
                for &s in &p.peel_shifts {
                    if !out.contains(&s) {
                        out.push(s);
                    }
                }
            }
        }
        ir::IrRuleBody::If { then_b, else_b, .. } => {
            collect_rule_peel_shifts(then_b, partitions, out);
            collect_rule_peel_shifts(else_b, partitions, out);
        }
    }
}
