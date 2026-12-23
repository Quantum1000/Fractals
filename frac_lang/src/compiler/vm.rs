//! Fast flat-slot VM for expanding a `CompiledProgram` into GPU-ready
//! `RenderBatches` (one flat `Vec<TileInstance>` per `TileId`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use crate::normalizer::geom;
use crate::warp::{
    sample_warped_boundary, tessellate_warped_polygon, tessellate_warped_polygon_adaptive,
    WarpChain, WarpOp, WarpedTessVertex,
};
use super::ir::*;
use super::wgsl::{pack_leaf_slot, MAX_LEAF_FLOATS};
use super::{
    CompiledProgram, EvalViewport, FastEvalConfig, RenderBatches, SizeMetric, TileInstance,
    WarpedVertex,
};

/// A suspended subtree node used for parallel fan-out (native `rayon`) and
/// time-sliced incremental evaluation (WASM).
#[derive(Clone, Debug)]
pub struct EvalTask {
    pub tile_id: TileId,
    pub warp: WarpChain,
    pub slots: Vec<SlotVal>,
    pub depth: u32,
}

/// Reusable per-thread scratch space so evaluation allocates almost nothing.
pub struct EvalScratch {
    locals: Vec<SlotVal>,
    tess_verts: Vec<WarpedTessVertex>,
    tess_indices: Vec<u32>,
    /// Cached real `root_warp` when `cfg.skip_root_warp = true`, so `min_size` cutoffs in
    /// flat `(u, v)` pullback evaluation match real world-space screen density identically to Option A!
    root_warp_cutoff: Option<Option<WarpChain>>,
}

impl EvalScratch {
    pub fn new(local_count: usize) -> Self {
        Self {
            locals: vec![SlotVal::None; local_count],
            tess_verts: Vec::new(),
            tess_indices: Vec::new(),
            root_warp_cutoff: None,
        }
    }

    #[inline]
    fn get_root_warp_for_cutoff<'a>(
        &'a mut self,
        prog: &CompiledProgram,
        uniforms: &[SlotVal],
        cfg: &FastEvalConfig,
    ) -> Option<&'a WarpChain> {
        if !cfg.skip_root_warp || prog.root_warp.is_none() {
            return None;
        }
        self.root_warp_cutoff
            .get_or_insert_with(|| Some(build_root_warp(prog, uniforms)))
            .as_ref()
    }
}

struct GeomInputs {
    pos: [f64; 2],
    local: [f64; 2],
    scale: f64,
    orientation: f64,
    shear: f64,
    stretch: f64,
    depth: u32,
    random: f64,
    child_index: u32,
}

/// Evaluate a constant `IrExpr` during compilation (no geometric context).
pub(crate) fn eval_ir_const(
    expr: &IrExpr,
    slots: &[SlotVal],
    uniforms: &[SlotVal],
) -> SlotVal {
    let mut locals = vec![SlotVal::None; 64];
    let geom = GeomInputs {
        pos: [0.0, 0.0],
        local: [0.5, 0.5],
        scale: 1.0,
        orientation: 0.0,
        shear: 0.0,
        stretch: 1.0,
        depth: 0,
        random: 0.0,
        child_index: 0,
    };
    eval_expr(expr, slots, uniforms, &mut locals, &geom)
}

/// Expand the root tile down to `seed_depth` (or until `min_tasks` are queued)
/// to produce independent subtrees for parallel (`rayon`) or budgeted execution.
pub fn expand_seed_tasks(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    target_tasks: usize,
) -> (Vec<EvalTask>, RenderBatches) {
    let mut batches = RenderBatches::new(prog.tiles.len());
    let mut scratch = EvalScratch::new(prog.local_count);

    let root = EvalTask {
        tile_id: prog.root_tile,
        warp: build_root_warp_for_cfg(prog, uniforms, cfg),
        slots: prog.initial_slots.clone(),
        depth: 0,
    };

    let mut queue = std::collections::VecDeque::new();
    queue.push_back(root);

    while !queue.is_empty() && queue.len() < target_tasks {
        let task = queue.pop_front().unwrap();
        if let Some(children) = step_one(prog, uniforms, cfg, &task, &mut scratch, &mut batches) {
            for c in children {
                queue.push_back(c);
            }
        }
    }

    (queue.into_iter().collect(), batches)
}

/// Evaluate a single `EvalTask` subtree completely into `batches`.
pub fn evaluate_task(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    task: &EvalTask,
    scratch: &mut EvalScratch,
    batches: &mut RenderBatches,
) {
    let counter = AtomicUsize::new(batches.total_instances());
    evaluate_task_with_counter(prog, uniforms, cfg, task, scratch, batches, &counter);
}

/// Stream-evaluate a single `EvalTask` subtree, invoking `on_chunk(&RenderBatches)` whenever
/// `batches` reaches `chunk_tiles` leaves (and once at the end for any remainder).
///
/// Peak RAM stays `O(chunk_tiles)` regardless of total emitted tiles (enabling 50M–100M+ tile
/// renders/exports with zero cap). Stops early if `cancel` is set or `on_chunk` returns `Err`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_task_streaming<F>(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    task: &EvalTask,
    scratch: &mut EvalScratch,
    batches: &mut RenderBatches,
    chunk_tiles: usize,
    cancel: &AtomicBool,
    on_chunk: &mut F,
) -> Result<u64, String>
where
    F: FnMut(&RenderBatches) -> Result<(), String>,
{
    let chunk_limit = chunk_tiles.max(1024);
    let mut emitted_total = 0u64;
    let mut buffered = batches.total_instances();
    expand_rec_streaming(
        prog,
        uniforms,
        cfg,
        task.tile_id,
        &task.warp,
        &task.slots,
        task.depth,
        scratch,
        batches,
        chunk_limit,
        &mut buffered,
        &mut emitted_total,
        cancel,
        on_chunk,
    )?;
    if buffered > 0 && !cancel.load(Ordering::Relaxed) {
        on_chunk(batches)?;
        batches.clear();
    }
    Ok(emitted_total)
}

#[allow(clippy::too_many_arguments)]
fn expand_rec_streaming<F>(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    tile_id: TileId,
    warp: &WarpChain,
    slots: &[SlotVal],
    depth: u32,
    scratch: &mut EvalScratch,
    batches: &mut RenderBatches,
    chunk_limit: usize,
    buffered: &mut usize,
    emitted_total: &mut u64,
    cancel: &AtomicBool,
    on_chunk: &mut F,
) -> Result<(), String>
where
    F: FnMut(&RenderBatches) -> Result<(), String>,
{
    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    let tile = &prog.tiles[tile_id as usize];
    if !visible_in_viewport(tile, warp, cfg.viewport.as_ref(), cfg.skip_root_warp) {
        return Ok(());
    }

    let scale = compute_scale_warp(tile, warp);
    let g = build_geom_warp(prog, tile, warp, depth, scale);

    let cutoff_size = cfg.min_size.map(|_| {
        let rw = scratch.get_root_warp_for_cutoff(prog, uniforms, cfg);
        compute_cutoff_size_effective(tile, warp, rw, cfg.size_metric)
    });
    let should_stop = depth >= cfg.max_depth
        || cfg.min_size.zip(cutoff_size).map_or(false, |(ms, sz)| sz < ms);

    let sub_opt = if should_stop {
        None
    } else {
        tile.rule
            .as_ref()
            .and_then(|rule| find_sub(rule, slots, uniforms, &mut scratch.locals, &g))
    };

    let Some(sub) = sub_opt else {
        emit_leaf(prog, tile_id, warp, slots, uniforms, cfg, scratch, &g, batches);
        *buffered += 1;
        *emitted_total += 1;
        if *buffered >= chunk_limit {
            on_chunk(batches)?;
            batches.clear();
            *buffered = 0;
        }
        return Ok(());
    };

    let mut parent_slots = slots.to_vec();
    exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);

    let part = &prog.partitions[sub.partition_id as usize];
    let slot_perm = resolve_slot_order(prog, part, sub, &parent_slots, uniforms, &mut scratch.locals, &g);
    let mut child_slots = Vec::with_capacity(parent_slots.len());

    for (slot_idx, slot) in part.children.iter().enumerate() {
        let canon_idx = slot_perm.as_ref().map_or(slot_idx, |sp| sp.get(slot_idx));
        let child = &part.children[canon_idx];
        child_slots.clear();
        child_slots.extend_from_slice(&parent_slots);

        let cg = GeomInputs { child_index: slot_idx as u32, ..g };
        let actions = sub.child_actions.get(child.index as usize);
        if let Some(act) = actions {
            exec_stmts(&act.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
        }
        let child_warp = compose_child_warp(
            prog,
            warp,
            slot,
            child,
            actions,
            &child_slots,
            uniforms,
            &mut scratch.locals,
            &cg,
            None,
        );

        expand_rec_streaming(
            prog,
            uniforms,
            cfg,
            child.tile_id,
            &child_warp,
            &child_slots,
            depth + 1,
            scratch,
            batches,
            chunk_limit,
            buffered,
            emitted_total,
            cancel,
            on_chunk,
        )?;
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
    }
    Ok(())
}

/// Evaluate a single `EvalTask` subtree with a shared atomic leaf counter for
/// global `max_instances` capping across parallel (`rayon`) workers.
pub fn evaluate_task_with_counter(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    task: &EvalTask,
    scratch: &mut EvalScratch,
    batches: &mut RenderBatches,
    counter: &AtomicUsize,
) {
    expand_rec(
        prog,
        uniforms,
        cfg,
        task.tile_id,
        &task.warp,
        &task.slots,
        task.depth,
        scratch,
        batches,
        counter,
        None,
    );
}

/// Evaluate a single `EvalTask` subtree with both a global `max_instances` counter
/// and a cooperative `cancel` flag (returns early if `cancel` is set to `true`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_task_cancelable(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    task: &EvalTask,
    scratch: &mut EvalScratch,
    batches: &mut RenderBatches,
    counter: &AtomicUsize,
    cancel: &AtomicBool,
) {
    expand_rec(
        prog,
        uniforms,
        cfg,
        task.tile_id,
        &task.warp,
        &task.slots,
        task.depth,
        scratch,
        batches,
        counter,
        Some(cancel),
    );
}

/// Incremental / time-sliced evaluator for non-blocking WASM execution.
pub struct IncrementalEvaluator {
    stack: Vec<EvalTask>,
    scratch: EvalScratch,
    pub batches: RenderBatches,
    root_initialized: bool,
}

impl IncrementalEvaluator {
    pub fn new(prog: &CompiledProgram) -> Self {
        Self {
            stack: Vec::new(),
            scratch: EvalScratch::new(prog.local_count),
            batches: RenderBatches::new(prog.tiles.len()),
            root_initialized: false,
        }
    }

    pub fn is_done(&self) -> bool {
        self.root_initialized && self.stack.is_empty()
    }

    /// Process up to `node_budget` tree nodes; returns `true` when complete.
    pub fn step(
        &mut self,
        prog: &CompiledProgram,
        uniforms: &[SlotVal],
        cfg: &FastEvalConfig,
        node_budget: usize,
    ) -> bool {
        if !self.root_initialized {
            self.root_initialized = true;
            self.stack.push(EvalTask {
                tile_id: prog.root_tile,
                warp: build_root_warp_for_cfg(prog, uniforms, cfg),
                slots: prog.initial_slots.clone(),
                depth: 0,
            });
        }
        let mut processed = 0usize;
        while processed < node_budget {
            let Some(task) = self.stack.pop() else {
                return true;
            };
            processed += 1;
            if let Some(children) = step_one(prog, uniforms, cfg, &task, &mut self.scratch, &mut self.batches) {
                for c in children.into_iter().rev() {
                    self.stack.push(c);
                }
            }
        }
        self.stack.is_empty()
    }
}

/// Conservative bounding-box check against an optional world viewport (handles both affine and warped tiles).
const UNIT_CHART_SQUARE: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

#[inline]
fn warp_ends_with_chart(warp: &WarpChain) -> bool {
    match warp {
        WarpChain::Affine(_) => false,
        WarpChain::Chain(ops) => ops.last().map_or(false, |op| op.is_chart_warp()),
    }
}

/// Input domain polygon for `tile` under `warp`: when `warp` ends with a chart warp
/// (`log_polar`, `concentric`, `perimeter_spiral`, `polar`, `bipolar`), its input domain is
/// `[0, 1]^2` even when `tile` itself is a non-quad (`circle_square`, `disk`, or a clipped N-gon).
#[inline]
fn effective_domain_poly<'a>(tile: &'a CompiledTile, warp: &WarpChain) -> &'a [[f64; 2]] {
    if warp_ends_with_chart(warp) && (tile.canonical.len() != 4 || tile.circle.is_some()) {
        &UNIT_CHART_SQUARE
    } else {
        &tile.canonical
    }
}

#[inline]
fn effective_domain_centroid(tile: &CompiledTile, warp: &WarpChain) -> [f64; 2] {
    if warp_ends_with_chart(warp) && (tile.canonical.len() != 4 || tile.circle.is_some()) {
        [0.5, 0.5]
    } else {
        tile.canonical_centroid
    }
}

#[inline]
fn visible_in_viewport(
    tile: &CompiledTile,
    warp: &WarpChain,
    viewport: Option<&EvalViewport>,
    skip_root_warp: bool,
) -> bool {
    let Some(vp) = viewport else { return true; };
    let [mut min_x, mut min_y, mut max_x, mut max_y] = if let Some(t) = warp.as_affine() {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &[px, py] in &tile.canonical {
            let wx = t[0] * px + t[1] * py + t[2];
            let wy = t[3] * px + t[4] * py + t[5];
            min_x = min_x.min(wx);
            min_y = min_y.min(wy);
            max_x = max_x.max(wx);
            max_y = max_y.max(wy);
        }
        [min_x, min_y, max_x, max_y]
    } else {
        let dom_poly = effective_domain_poly(tile, warp);
        let mut b = warp.conservative_bounds(dom_poly);
        if !tile.peel_shifts.is_empty() {
            let c = effective_domain_centroid(tile, warp);
            for &[du, dv] in &tile.peel_shifts {
                for &s in &[1.0, 4.0, 12.0] {
                    let p = warp.eval([c[0] + s * du, c[1] + s * dv]);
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
    };
    // In unwarped pullback `(u, v)` space, a peel tile's descendants extend infinitely along
    // `(du, dv)`, so only cull once the peeled tile itself has marched past the viewport!
    if skip_root_warp && !tile.peel_shifts.is_empty() {
        for &[du, dv] in &tile.peel_shifts {
            if du > 1e-6 { max_x = f64::INFINITY; }
            if du < -1e-6 { min_x = f64::NEG_INFINITY; }
            if dv > 1e-6 { max_y = f64::INFINITY; }
            if dv < -1e-6 { min_y = f64::NEG_INFINITY; }
        }
    }
    max_x >= vp.min_x && min_x <= vp.max_x && max_y >= vp.min_y && min_y <= vp.max_y
}

#[inline]
fn compute_scale(t: &[f64; 6]) -> f64 {
    let col0_sq = t[0] * t[0] + t[3] * t[3];
    let col1_sq = t[1] * t[1] + t[4] * t[4];
    (col0_sq * col1_sq).sqrt().sqrt()
}

#[inline]
fn compute_scale_warp(tile: &CompiledTile, warp: &WarpChain) -> f64 {
    if let Some(t) = warp.as_affine() {
        compute_scale(&t)
    } else {
        warp.diff_metrics(effective_domain_centroid(tile, warp)).scale
    }
}

/// Geometric size of a transformed tile according to `metric`.
#[inline]
fn compute_cutoff_size(tile: &CompiledTile, t: &[f64; 6], metric: SizeMetric) -> f64 {
    let det = (t[0] * t[4] - t[1] * t[3]).abs();
    match metric {
        SizeMetric::AreaScale => (det * tile.canonical_area).sqrt(),
        SizeMetric::MinThickness => {
            let s1 = t[0] * t[0] + t[1] * t[1] + t[3] * t[3] + t[4] * t[4];
            let a = (s1 + 2.0 * det).sqrt();
            let b = (s1 - 2.0 * det).max(0.0).sqrt();
            let sigma_min = 0.5 * (a - b);
            sigma_min * tile.canonical_min_width
        }
    }
}

#[inline]
fn compute_cutoff_size_warp(tile: &CompiledTile, warp: &WarpChain, metric: SizeMetric) -> f64 {
    if let Some(t) = warp.as_affine() {
        compute_cutoff_size(tile, &t, metric)
    } else {
        let m = warp.boundary_diff_metrics(effective_domain_centroid(tile, warp));
        let (area, min_w) = if warp_ends_with_chart(warp) && (tile.canonical.len() != 4 || tile.circle.is_some()) {
            (1.0, 1.0)
        } else {
            (tile.canonical_area, tile.canonical_min_width)
        };
        match metric {
            SizeMetric::AreaScale => (m.det.abs() * area).sqrt(),
            SizeMetric::MinThickness => m.sigma_min * min_w,
        }
    }
}

/// Screen-density-matched cutoff size: when `skip_root_warp = true` (Option B pullback),
/// composes the real `root_warp` Jacobian at the tile's `(u, v)` centroid so outer rings
/// subdivide to native screen pixels and inner exponential rings stop identically to Option A!
#[inline]
fn compute_cutoff_size_effective(
    tile: &CompiledTile,
    warp: &WarpChain,
    root_warp_cutoff: Option<&WarpChain>,
    metric: SizeMetric,
) -> f64 {
    let base = compute_cutoff_size_warp(tile, warp, metric);
    let Some(rw) = root_warp_cutoff else {
        return base;
    };
    let uv_c = warp.eval(tile.canonical_centroid);
    let rm = rw.diff_metrics(uv_c);
    let factor = match metric {
        SizeMetric::AreaScale => rm.det.abs().sqrt(),
        SizeMetric::MinThickness => rm.sigma_min,
    };
    if factor.is_finite() {
        base * factor
    } else {
        base
    }
}

fn build_geom_warp(
    prog: &CompiledProgram,
    tile: &CompiledTile,
    warp: &WarpChain,
    depth: u32,
    scale: f64,
) -> GeomInputs {
    if let Some(t) = warp.as_affine() {
        return build_geom(prog, tile, &t, depth, scale);
    }
    let dom_c = effective_domain_centroid(tile, warp);
    let pos = if prog.needs_pos || prog.needs_random {
        warp.eval(dom_c)
    } else {
        [0.0, 0.0]
    };
    let (orientation, shear, stretch) = if prog.needs_geom_decomp {
        let m = warp.diff_metrics(dom_c);
        (m.orientation.to_degrees(), m.shear, m.stretch)
    } else {
        (0.0, 0.0, 1.0)
    };
    let random = if prog.needs_random {
        let bits = (pos[0].to_bits() ^ pos[1].to_bits())
            .wrapping_mul(6364136223846793005)
            .wrapping_add((depth as u64).wrapping_mul(1442695040888963407));
        (bits >> 11) as f64 / (1u64 << 53) as f64
    } else {
        0.0
    };
    GeomInputs {
        pos,
        local: tile.canonical_centroid,
        scale,
        orientation,
        shear,
        stretch,
        depth,
        random,
        child_index: 0,
    }
}

fn build_geom(prog: &CompiledProgram, tile: &CompiledTile, t: &[f64; 6], depth: u32, scale: f64) -> GeomInputs {
    let pos = if prog.needs_pos {
        geom::apply_transform(t, tile.canonical_centroid)
    } else {
        [0.0, 0.0]
    };
    let (orientation, shear, stretch) = if prog.needs_geom_decomp {
        let col0_len = (t[0] * t[0] + t[3] * t[3]).sqrt();
        let col1_len = (t[1] * t[1] + t[4] * t[4]).sqrt();
        let orientation = t[3].atan2(t[0]).to_degrees();
        let shear = geom::shear_of(t);
        let stretch = if col0_len > 1e-15 { col1_len / col0_len } else { 1.0 };
        (orientation, shear, stretch)
    } else {
        (0.0, 0.0, 1.0)
    };
    let random = if prog.needs_random {
        let bits = (t[2].to_bits() ^ t[5].to_bits())
            .wrapping_mul(6364136223846793005)
            .wrapping_add((depth as u64).wrapping_mul(1442695040888963407));
        (bits >> 11) as f64 / (1u64 << 53) as f64
    } else {
        0.0
    };
    GeomInputs {
        pos,
        local: tile.canonical_centroid,
        scale,
        orientation,
        shear,
        stretch,
        depth,
        random,
        child_index: 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_leaf(
    prog: &CompiledProgram,
    tile_id: TileId,
    warp: &WarpChain,
    slots: &[SlotVal],
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    scratch: &mut EvalScratch,
    g: &GeomInputs,
    batches: &mut RenderBatches,
) {
    let mut channels = [0.0f32; MAX_LEAF_FLOATS];
    if prog.gpu_shade.is_gpu_shaded {
        for lb in &prog.gpu_shade.leaf_bindings {
            pack_leaf_slot(&slots[lb.slot_id], lb.float_offset, lb.lanes, &mut channels);
        }
    } else {
        let rgba = eval_shade_cpu(&prog.shade, slots, uniforms, &mut scratch.locals, g);
        channels[0] = rgba[0] as f32;
        channels[1] = rgba[1] as f32;
        channels[2] = rgba[2] as f32;
        channels[3] = rgba[3] as f32;
    }

    let tile = &prog.tiles[tile_id as usize];
    if let Some(t) = warp.as_affine() {
        // When an infinite-peel tile stops (due to `min_size` or `max_depth`) in flat `(u, v)`
        // pullback space, extend its affine leaf across the remaining viewport along its peel
        // direction so the inner core fills cleanly to exact center with ZERO hole!
        if cfg.skip_root_warp && !tile.peel_shifts.is_empty() {
            if let Some(vp) = cfg.viewport {
                let mut u0 = t[2];
                let mut u1 = t[2] + t[0];
                for &[du, _dv] in &tile.peel_shifts {
                    if du > 1e-6 && t[0] > 1e-6 {
                        u1 = u1.max(vp.max_x + 0.5);
                    } else if du < -1e-6 && t[0] > 1e-6 {
                        u0 = u0.min(vp.min_x - 0.5);
                    }
                }
                // Emit an exact rectilinear strip quad covering [u0, u1] × [0, 1] in chart space
                // (works even when the root tile's world shape ∂T is a circle, triangle, or pentagon!)
                let base_v = batches.warped_vertices.len() as u32;
                let pts = [
                    ([u0 as f32, 0.0], [0.0, 0.0], [-1.0, -1.0]),
                    ([u1 as f32, 0.0], [1.0, 0.0], [1.0, -1.0]),
                    ([u1 as f32, 1.0], [1.0, 1.0], [1.0, 1.0]),
                    ([u0 as f32, 1.0], [0.0, 1.0], [-1.0, 1.0]),
                ];
                for (wp, uv, od) in pts {
                    batches.warped_vertices.push(WarpedVertex {
                        world_pos: wp,
                        local_uv: uv,
                        outward_dir: od,
                        channels,
                    });
                }
                batches.warped_indices.extend_from_slice(&[
                    base_v,
                    base_v + 1,
                    base_v + 2,
                    base_v,
                    base_v + 2,
                    base_v + 3,
                ]);
                batches.warped_tile_count += 1;
                return;
            }
        }
        batches.by_tile[tile_id as usize].push(TileInstance {
            xform0: [t[0] as f32, t[1] as f32, t[2] as f32],
            xform1: [t[3] as f32, t[4] as f32, t[5] as f32],
            channels,
        });
    } else {
        scratch.tess_verts.clear();
        scratch.tess_indices.clear();
        tessellate_warped_polygon_adaptive(
            effective_domain_poly(tile, warp),
            warp,
            cfg.px_per_world,
            32,
            &mut scratch.tess_verts,
            &mut scratch.tess_indices,
        );
        let base_v = batches.warped_vertices.len() as u32;
        batches.warped_vertices.reserve(scratch.tess_verts.len());
        for tv in &scratch.tess_verts {
            batches.warped_vertices.push(WarpedVertex {
                world_pos: tv.world_pos,
                local_uv: tv.local_uv,
                outward_dir: tv.outward_dir,
                channels,
            });
        }
        batches.warped_indices.reserve(scratch.tess_indices.len());
        for &idx in &scratch.tess_indices {
            batches.warped_indices.push(base_v + idx);
        }
        batches.warped_tile_count += 1;
    }
}

/// Evaluate `prog.root_warp` into a concrete `WarpOp` (if present and single-op),
/// for GPU inverse-pullback rendering and Blueprint unwarped boundary-curve overlays.
pub fn eval_root_warp_op(prog: &CompiledProgram, uniforms: &[SlotVal]) -> Option<WarpOp> {
    let rw = prog.root_warp.as_ref()?;
    let tile = &prog.tiles[prog.root_tile as usize];
    let mut locals = vec![SlotVal::None; prog.local_count];
    let g = GeomInputs {
        pos: tile.canonical_centroid,
        local: tile.canonical_centroid,
        scale: 1.0,
        orientation: 0.0,
        shear: 0.0,
        stretch: 1.0,
        depth: 0,
        random: 0.0,
        child_index: 0,
    };
    match eval_warp_call(rw, tile, &prog.initial_slots, uniforms, &mut locals, &g)? {
        WarpChain::Chain(mut ops) if ops.len() == 1 => Some(ops.pop().unwrap()),
        _ => None,
    }
}

/// Build the root tile's initial `WarpChain`, respecting `cfg.skip_root_warp`.
pub(crate) fn build_root_warp_for_cfg(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
) -> WarpChain {
    if !cfg.skip_root_warp {
        return build_root_warp(prog, uniforms);
    }
    let tile = &prog.tiles[prog.root_tile as usize];
    let mut locals = vec![SlotVal::None; prog.local_count];
    let g = GeomInputs {
        pos: tile.canonical_centroid,
        local: tile.canonical_centroid,
        scale: 1.0,
        orientation: 0.0,
        shear: 0.0,
        stretch: 1.0,
        depth: 0,
        random: 0.0,
        child_index: 0,
    };
    let has_chart_root = eval_root_warp_op(prog, uniforms).map_or(false, |op| op.is_chart_warp());
    let mut w = WarpChain::identity();
    if !has_chart_root {
        if let Some(ref cw) = tile.curve_warp {
            w = w.compose_chain(cw);
        }
    }
    if let Some(ref tw) = tile.warp {
        if let Some(op_chain) = eval_warp_call(tw, tile, &prog.initial_slots, uniforms, &mut locals, &g) {
            w = w.compose_chain(&op_chain);
        }
    }
    w
}

/// Build the root tile's initial `WarpChain` (combining `pattern.warp`, root `tile.curve_warp`, and root `tile.warp`).
pub(crate) fn build_root_warp(prog: &CompiledProgram, uniforms: &[SlotVal]) -> WarpChain {
    let tile = &prog.tiles[prog.root_tile as usize];
    let mut locals = vec![SlotVal::None; prog.local_count];
    let g = GeomInputs {
        pos: tile.canonical_centroid,
        local: tile.canonical_centroid,
        scale: 1.0,
        orientation: 0.0,
        shear: 0.0,
        stretch: 1.0,
        depth: 0,
        random: 0.0,
        child_index: 0,
    };
    let mut w = WarpChain::identity();
    let mut has_chart_root = false;
    if let Some(ref rw) = prog.root_warp {
        if let Some(op_chain) = eval_warp_call(rw, tile, &prog.initial_slots, uniforms, &mut locals, &g) {
            if let WarpChain::Chain(ref ops) = op_chain {
                has_chart_root = ops.iter().any(|op| op.is_chart_warp());
            }
            w = w.compose_chain(&op_chain);
        }
    }
    if !has_chart_root {
        if let Some(ref cw) = tile.curve_warp {
            w = w.compose_chain(cw);
        }
    }
    if let Some(ref tw) = tile.warp {
        if let Some(op_chain) = eval_warp_call(tw, tile, &prog.initial_slots, uniforms, &mut locals, &g) {
            w = w.compose_chain(&op_chain);
        }
    }
    w
}

/// Compose a child tile's `WarpChain` from its parent warp, partition slot (`curve_warp` or affine),
/// symmetry alignment, child tile's intrinsic `curve_warp` / `warp`, and optional recursive `child { warp ... }`.
#[allow(clippy::too_many_arguments)]
fn compose_child_warp(
    prog: &CompiledProgram,
    parent_warp: &WarpChain,
    slot: &CompiledChild,
    child: &CompiledChild,
    actions: Option<&IrChildActions>,
    child_slots: &[SlotVal],
    uniforms: &[SlotVal],
    locals: &mut [SlotVal],
    cg: &GeomInputs,
    mut out_align_name: Option<&mut Option<String>>,
) -> WarpChain {
    let child_tile = &prog.tiles[child.tile_id as usize];
    let child_has_chart_warp = child_tile.warp.as_ref().map_or(false, |w| {
        matches!(
            w.kind.as_str(),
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
    });

    let mut child_warp = if child.tile_id == slot.tile_id {
        if !child_has_chart_warp {
            if let Some(ref cw) = slot.curve_warp {
                parent_warp.compose_chain(cw)
            } else {
                parent_warp.compose_affine(&slot.similarity_transform)
            }
        } else {
            // Chart-warped child tiles map their own [0,1]^2 chart onto `child_tile.edge_curves`,
            // so compose only the affine slot placement (never double-bend via `slot.curve_warp`!).
            parent_warp.compose_affine(&slot.similarity_transform)
        }
    } else {
        let local_xf = slot_local_transform(prog, slot, child);
        parent_warp.compose_affine(&local_xf)
    };

    if let Some(act) = actions {
        if let Some(ref align_ir) = act.alignment {
            if let SlotVal::GroupElem(elem_id) = eval_expr(align_ir, child_slots, uniforms, locals, cg) {
                if let Some(dst) = out_align_name.as_deref_mut() {
                    *dst = prog.group_elem_names.get(elem_id as usize).cloned();
                }
                if let Some(Some(rot)) = child_tile.alignment_matrices.get(elem_id as usize) {
                    child_warp = child_warp.compose_affine(rot);
                }
            }
        }
    }
    // Avoid double-bending: skip `child_tile.curve_warp` when `slot.curve_warp` already applied
    // the exact curved face boundary, when `child.is_peel` translates in chart space, or when
    // `child_tile.warp` is itself a chart warp (`concentric`/`perimeter_spiral`/`log_polar`).
    if !child.is_peel && !child_has_chart_warp && slot.curve_warp.is_none() {
        if let Some(ref cw) = child_tile.curve_warp {
            child_warp = child_warp.compose_chain(cw);
        }
    }
    if let Some(ref tw) = child_tile.warp {
        if !child.is_peel {
            if let Some(op_chain) = eval_warp_call(tw, child_tile, child_slots, uniforms, locals, cg) {
                child_warp = child_warp.compose_chain(&op_chain);
            }
        }
    }
    if let Some(act) = actions {
        if let Some(ref cw) = act.warp {
            if let Some(op_chain) = eval_warp_call(cw, child_tile, child_slots, uniforms, locals, cg) {
                child_warp = child_warp.compose_chain(&op_chain);
            }
        }
    }
    child_warp
}

/// Evaluate a `.frac` `warp <kind>(args...)` call into a `WarpChain`.
fn eval_warp_call(
    w: &IrWarpCall,
    tile: &CompiledTile,
    slots: &[SlotVal],
    uniforms: &[SlotVal],
    locals: &mut [SlotVal],
    g: &GeomInputs,
) -> Option<WarpChain> {
    let mut vals: Vec<(Option<&str>, SlotVal)> = Vec::with_capacity(w.args.len());
    for (name, expr) in &w.args {
        vals.push((name.as_deref(), eval_expr(expr, slots, uniforms, locals, g)));
    }
    let get_f = |name: &str, pos: usize, default: f64| -> f64 {
        if let Some((_, v)) = vals.iter().find(|(n, _)| *n == Some(name)) {
            if let Some(f) = v.as_f64() {
                return f;
            }
        }
        let mut p_idx = 0usize;
        for (n, v) in &vals {
            if n.is_none() {
                if p_idx == pos {
                    if let Some(f) = v.as_f64() {
                        return f;
                    }
                }
                p_idx += 1;
            }
        }
        default
    };
    let get_b = |name: &str, default: bool| -> bool {
        if let Some((_, v)) = vals.iter().find(|(n, _)| *n == Some(name)) {
            if let Some(b) = v.as_bool() {
                return b;
            }
        }
        default
    };

    let op = match w.kind.as_str() {
        "log_polar" | "spiral" => {
            // Default growth = 4 * ln(phi) -> exact Golden Spiral per full turn!
            // When `cx`/`cy`/`radial_offset` are omitted, auto-center on the containing tile's
            // centroid and set `r_outer = canonical_radius` so `u = 0` starts cleanly at the
            // tile's outer rim (whether circular disk, square, triangle, or pentagon) and clips
            // universally to `∂T` without distorting any vertex!
            let turns = get_f("turns", 0, 1.0);
            let growth_mag = get_f("growth", 1, 1.9248473002384139 * turns.abs().max(0.25));
            let strip_angle = get_f("strip_angle", 2, std::f64::consts::TAU);
            let has_explicit_offset = vals
                .iter()
                .any(|(n, _)| *n == Some("radial_offset"))
                || vals.iter().filter(|(n, _)| n.is_none()).count() > 3;
            let default_r_max = tile.canonical_radius.max(1e-4);
            let (growth, radial_offset) = if has_explicit_offset {
                (growth_mag, get_f("radial_offset", 3, -growth_mag))
            } else {
                (-growth_mag.abs(), default_r_max.ln())
            };
            let angle_offset = get_f("angle_offset", 4, 0.0);
            let cx = get_f("cx", 5, tile.canonical_centroid[0]);
            let cy = get_f("cy", 6, tile.canonical_centroid[1]);
            WarpOp::LogPolar {
                turns,
                growth,
                strip_angle,
                radial_offset,
                angle_offset,
                origin: [cx, cy],
            }
        }
        "log_polar_square" | "conformal_square_spiral" => {
            // Legacy alias for `log_polar` — now unified into `WarpOp::LogPolar` + universal `ClipShape`!
            let turns = get_f("turns", 0, 0.5);
            let growth = get_f("growth", 1, 1.4).abs().max(0.05);
            let angle_offset = get_f("angle_offset", 2, 0.0);
            let cx = get_f("cx", 3, tile.canonical_centroid[0]);
            let cy = get_f("cy", 4, tile.canonical_centroid[1]);
            let half_size = get_f("half_size", 5, 0.5).abs().max(0.05);
            let r_max = half_size * std::f64::consts::SQRT_2;
            WarpOp::LogPolar {
                turns,
                growth: -growth,
                strip_angle: std::f64::consts::TAU,
                radial_offset: r_max.ln(),
                angle_offset,
                origin: [cx, cy],
            }
        }
        "perimeter_spiral" | "tile_spiral" | "square_spiral" => {
            let turns = get_f("turns", 0, 0.5);
            let growth = get_f("growth", 1, 1.5);
            let roundness = get_f("roundness", 2, 0.45);
            let angle_offset = get_f("angle_offset", 3, 0.0);
            let edges = if !tile.edge_curves.is_empty() {
                tile.edge_curves.clone()
            } else {
                let n = tile.canonical.len();
                (0..n)
                    .map(|i| crate::warp::CurveEdge::Line {
                        a: tile.canonical[i],
                        b: tile.canonical[(i + 1) % n],
                    })
                    .collect()
            };
            WarpOp::perimeter_spiral(
                edges,
                tile.canonical_centroid,
                turns,
                growth,
                roundness,
                angle_offset,
            )
        }
        "polar" => {
            let r0 = get_f("r0", 0, 0.15);
            let r1 = get_f("r1", 1, 1.0);
            let a0 = get_f("a0", 2, 0.0);
            let a1 = get_f("a1", 3, std::f64::consts::TAU);
            let cx = get_f("cx", 4, 0.0);
            let cy = get_f("cy", 5, 0.0);
            WarpOp::Polar { r0, r1, a0, a1, origin: [cx, cy] }
        }
        "mobius" => {
            let ar = get_f("ar", 0, 1.0);
            let ai = get_f("ai", 1, 0.0);
            let br = get_f("br", 2, 0.0);
            let bi = get_f("bi", 3, 0.0);
            let cr = get_f("cr", 4, 0.0);
            let ci = get_f("ci", 5, 0.0);
            let dr = get_f("dr", 6, 1.0);
            let di = get_f("di", 7, 0.0);
            let conj = get_b("conj", false);
            WarpOp::Mobius { a: [ar, ai], b: [br, bi], c: [cr, ci], d: [dr, di], conj }
        }
        "invert" | "circle_inversion" => {
            let cx = get_f("cx", 0, 0.0);
            let cy = get_f("cy", 1, 0.0);
            let r = get_f("r", 2, 1.0);
            WarpOp::circle_inversion([cx, cy], r)
        }
        "bipolar" => {
            let focus = get_f("focus", 0, 1.0);
            let scale_u = get_f("scale_u", 1, 2.4);
            let scale_v = get_f("scale_v", 2, std::f64::consts::PI);
            let twist = get_f("twist", 3, 0.0);
            let cx = get_f("cx", 4, 0.0);
            let cy = get_f("cy", 5, 0.0);
            WarpOp::Bipolar { focus, scale_u, scale_v, twist, origin: [cx, cy] }
        }
        "swirl" => {
            let strength = get_f("strength", 0, 1.5);
            let falloff = get_f("falloff", 1, 0.65);
            let cx = get_f("cx", 2, tile.canonical_centroid[0]);
            let cy = get_f("cy", 3, tile.canonical_centroid[1]);
            WarpOp::Swirl {
                strength,
                falloff,
                origin: [cx, cy],
                boundary: tile.canonical.clone(),
            }
        }
        "pinch" | "bulge" | "lens" => {
            let strength = get_f("strength", 0, 0.8);
            let cx = get_f("cx", 1, tile.canonical_centroid[0]);
            let cy = get_f("cy", 2, tile.canonical_centroid[1]);
            WarpOp::Pinch {
                strength,
                origin: [cx, cy],
                boundary: tile.canonical.clone(),
            }
        }
        "wave" | "ripple" => {
            let strength = get_f("strength", 0, 0.8);
            let freq = get_f("freq", 1, 1.5);
            let phase = get_f("phase", 2, 0.0);
            let cx = get_f("cx", 3, tile.canonical_centroid[0]);
            let cy = get_f("cy", 4, tile.canonical_centroid[1]);
            WarpOp::Wave {
                strength,
                freq,
                phase,
                origin: [cx, cy],
                boundary: tile.canonical.clone(),
            }
        }
        "circle_square" => {
            // Backward-compatible alias for the classic 3/4-circle + 1/4-square concentric warp.
            let radius = get_f("radius", 0, 1.0);
            let roundness = get_f("roundness", 1, 0.0);
            let twist = get_f("twist", 2, 0.0);
            WarpOp::circle_square_mix(radius, roundness, twist)
        }
        "concentric" | "radial_perimeter" => {
            // Universal perimeter-parallel concentric warp on ANY tile shape (straight or curved)!
            let roundness = get_f("roundness", 0, 0.0);
            let twist = get_f("twist", 1, 0.0);
            let cx = get_f("cx", 2, tile.canonical_centroid[0]);
            let cy = get_f("cy", 3, tile.canonical_centroid[1]);
            let edges = if !tile.edge_curves.is_empty() {
                tile.edge_curves.clone()
            } else {
                let n = tile.canonical.len();
                (0..n)
                    .map(|i| crate::warp::CurveEdge::Line {
                        a: tile.canonical[i],
                        b: tile.canonical[(i + 1) % n],
                    })
                    .collect()
            };
            WarpOp::radial_perimeter(edges, [cx, cy], roundness, twist)
        }
        _ => return None,
    };

    let chain = WarpChain::from_op(op);
    // Optional `fit = true`: frame the warp's output bounding box cleanly inside the tile's canonical box!
    if get_b("fit", false) && !tile.canonical.is_empty() {
        let [w_min_x, w_min_y, w_max_x, w_max_y] = chain.conservative_bounds(&tile.canonical);
        let ww = (w_max_x - w_min_x).max(1e-9);
        let wh = (w_max_y - w_min_y).max(1e-9);
        let mut c_min_x = f64::INFINITY;
        let mut c_min_y = f64::INFINITY;
        let mut c_max_x = f64::NEG_INFINITY;
        let mut c_max_y = f64::NEG_INFINITY;
        for &[x, y] in &tile.canonical {
            c_min_x = c_min_x.min(x);
            c_min_y = c_min_y.min(y);
            c_max_x = c_max_x.max(x);
            c_max_y = c_max_y.max(y);
        }
        let cw = (c_max_x - c_min_x).max(1e-9);
        let ch = (c_max_y - c_min_y).max(1e-9);
        let s = (cw / ww).min(ch / wh);
        let w_cx = 0.5 * (w_min_x + w_max_x);
        let w_cy = 0.5 * (w_min_y + w_max_y);
        let c_cx = 0.5 * (c_min_x + c_max_x);
        let c_cy = 0.5 * (c_min_y + c_max_y);
        let frame = [s, 0.0, c_cx - s * w_cx, 0.0, s, c_cy - s * w_cy];
        return Some(WarpChain::Affine(frame).compose_chain(&chain));
    }
    Some(chain)
}

/// Stack-backed slot permutation (`slot_idx -> canonical_child_idx`) to avoid
/// heap allocations for partitions with <= 16 children.
enum SlotPerm {
    Inline { len: usize, data: [usize; 16] },
    Heap(Vec<usize>),
}

impl SlotPerm {
    #[inline]
    fn get(&self, idx: usize) -> usize {
        match self {
            SlotPerm::Inline { len, data } => if idx < *len { data[idx] } else { idx },
            SlotPerm::Heap(v) => v.get(idx).copied().unwrap_or(idx),
        }
    }
}

#[inline]
fn slot_local_transform(
    prog: &CompiledProgram,
    slot: &CompiledChild,
    child: &CompiledChild,
) -> [f64; 6] {
    if child.tile_id == slot.tile_id {
        slot.similarity_transform
    } else {
        let canonical = &prog.tiles[child.tile_id as usize].canonical;
        geom::fit_affine_to_polygon(canonical, &slot.polygon)
            .map(|(t, _)| t)
            .unwrap_or(slot.similarity_transform)
    }
}

/// Resolve `sub.slot_orders` in source order (spec §8.2).
/// Returns `None` when there are no `slot_order` declarations (identity mapping).
fn resolve_slot_order(
    prog: &CompiledProgram,
    part: &CompiledPartition,
    sub: &IrSub,
    slots: &[SlotVal],
    uniforms: &[SlotVal],
    locals: &mut [SlotVal],
    g: &GeomInputs,
) -> Option<SlotPerm> {
    if sub.slot_orders.is_empty() {
        return None;
    }
    let n = part.children.len();
    if n <= 16 {
        let mut perm = [0usize; 16];
        for i in 0..n {
            perm[i] = i;
        }
        apply_slot_orders(prog, part, sub, &mut perm[..n], slots, uniforms, locals, g);
        Some(SlotPerm::Inline { len: n, data: perm })
    } else {
        let mut perm: Vec<usize> = (0..n).collect();
        apply_slot_orders(prog, part, sub, &mut perm, slots, uniforms, locals, g);
        Some(SlotPerm::Heap(perm))
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_slot_orders(
    prog: &CompiledProgram,
    part: &CompiledPartition,
    sub: &IrSub,
    perm: &mut [usize],
    slots: &[SlotVal],
    uniforms: &[SlotVal],
    locals: &mut [SlotVal],
    g: &GeomInputs,
) {
    let n = perm.len();
    // Fast path for the common single `slot_order = perm_expr` case.
    if sub.slot_orders.len() == 1 && matches!(sub.slot_orders[0].target, IrSlotOrderTarget::All) {
        let val = eval_expr(&sub.slot_orders[0].value, slots, uniforms, locals, g);
        match val {
            SlotVal::Perm { len, elems } if len as usize == n => {
                if elems[..n].iter().all(|&e| (e as usize) < n) {
                    for k in 0..n {
                        perm[k] = elems[k] as usize;
                    }
                }
            }
            SlotVal::GroupElem(elem_id) if n > 0 => {
                let tid = part.children[0].tile_id;
                if let Some(Some(gp)) = prog.tiles[tid as usize].group_perms.get(elem_id as usize) {
                    if gp.len() == n && gp.iter().all(|&e| (e as usize) < n) {
                        for k in 0..n {
                            perm[k] = gp[k] as usize;
                        }
                    }
                }
            }
            _ => {}
        }
        return;
    }

    let mut claimed_tiles: Vec<TileId> = Vec::new();
    let mut targets: Vec<usize> = Vec::with_capacity(n);
    let mut snapshot: Vec<usize> = Vec::with_capacity(n);

    for so in &sub.slot_orders {
        targets.clear();
        match &so.target {
            IrSlotOrderTarget::All => targets.extend(0..n),
            IrSlotOrderTarget::Tile(tid) => {
                if !claimed_tiles.contains(tid) {
                    claimed_tiles.push(*tid);
                }
                for (s, &cidx) in perm.iter().enumerate() {
                    if part.children[cidx].tile_id == *tid {
                        targets.push(s);
                    }
                }
            }
            IrSlotOrderTarget::Class(members) => {
                for (s, &cidx) in perm.iter().enumerate() {
                    let tid = part.children[cidx].tile_id;
                    if members.contains(&tid) && !claimed_tiles.contains(&tid) {
                        targets.push(s);
                    }
                }
            }
        }

        let tlen = targets.len();
        if tlen == 0 {
            continue;
        }

        let val = eval_expr(&so.value, slots, uniforms, locals, g);
        match val {
            SlotVal::Perm { len, elems } if len as usize == tlen => {
                if elems[..tlen].iter().all(|&e| (e as usize) < tlen) {
                    snapshot.clear();
                    snapshot.extend(targets.iter().map(|&s| perm[s]));
                    for (k, &slot_s) in targets.iter().enumerate() {
                        perm[slot_s] = snapshot[elems[k] as usize];
                    }
                }
            }
            SlotVal::GroupElem(elem_id) => {
                let tid = part.children[perm[targets[0]]].tile_id;
                if let Some(Some(gp)) = prog.tiles[tid as usize].group_perms.get(elem_id as usize) {
                    if gp.len() == tlen && gp.iter().all(|&e| (e as usize) < tlen) {
                        snapshot.clear();
                        snapshot.extend(targets.iter().map(|&s| perm[s]));
                        for (k, &slot_s) in targets.iter().enumerate() {
                            perm[slot_s] = snapshot[gp[k] as usize];
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn step_one(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    task: &EvalTask,
    scratch: &mut EvalScratch,
    batches: &mut RenderBatches,
) -> Option<Vec<EvalTask>> {
    let tile = &prog.tiles[task.tile_id as usize];
    if !visible_in_viewport(tile, &task.warp, cfg.viewport.as_ref(), cfg.skip_root_warp) {
        return None;
    }

    let scale = compute_scale_warp(tile, &task.warp);
    let g = build_geom_warp(prog, tile, &task.warp, task.depth, scale);

    if let Some(limit) = cfg.max_instances {
        if batches.total_instances() >= limit {
            batches.truncated = true;
            emit_leaf(prog, task.tile_id, &task.warp, &task.slots, uniforms, cfg, scratch, &g, batches);
            return None;
        }
    }

    let cutoff_size = cfg.min_size.map(|_| {
        let rw = scratch.get_root_warp_for_cutoff(prog, uniforms, cfg);
        compute_cutoff_size_effective(tile, &task.warp, rw, cfg.size_metric)
    });
    let should_stop = task.depth >= cfg.max_depth
        || cfg.min_size.zip(cutoff_size).map_or(false, |(ms, sz)| sz < ms);
    if should_stop {
        emit_leaf(prog, task.tile_id, &task.warp, &task.slots, uniforms, cfg, scratch, &g, batches);
        return None;
    }

    let Some(rule) = &tile.rule else {
        emit_leaf(prog, task.tile_id, &task.warp, &task.slots, uniforms, cfg, scratch, &g, batches);
        return None;
    };

    let Some(sub) = find_sub(rule, &task.slots, uniforms, &mut scratch.locals, &g) else {
        emit_leaf(prog, task.tile_id, &task.warp, &task.slots, uniforms, cfg, scratch, &g, batches);
        return None;
    };

    let mut parent_slots = task.slots.clone();
    exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);

    let part = &prog.partitions[sub.partition_id as usize];
    let slot_perm = resolve_slot_order(prog, part, sub, &parent_slots, uniforms, &mut scratch.locals, &g);
    let mut out_children = Vec::with_capacity(part.children.len());

    for (slot_idx, slot) in part.children.iter().enumerate() {
        let canon_idx = slot_perm.as_ref().map_or(slot_idx, |sp| sp.get(slot_idx));
        let child = &part.children[canon_idx];
        let mut child_slots = parent_slots.clone();
        let cg = GeomInputs { child_index: slot_idx as u32, ..g };

        let actions = sub.child_actions.get(child.index as usize);
        if let Some(act) = actions {
            exec_stmts(&act.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
        }
        let child_warp = compose_child_warp(
            prog,
            &task.warp,
            slot,
            child,
            actions,
            &child_slots,
            uniforms,
            &mut scratch.locals,
            &cg,
            None,
        );

        out_children.push(EvalTask {
            tile_id: child.tile_id,
            warp: child_warp,
            slots: child_slots,
            depth: task.depth + 1,
        });
    }

    Some(out_children)
}

#[allow(clippy::too_many_arguments)]
fn expand_rec(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    tile_id: TileId,
    warp: &WarpChain,
    slots: &[SlotVal],
    depth: u32,
    scratch: &mut EvalScratch,
    batches: &mut RenderBatches,
    counter: &AtomicUsize,
    cancel: Option<&AtomicBool>,
) {
    if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
        return;
    }
    let tile = &prog.tiles[tile_id as usize];
    if !visible_in_viewport(tile, warp, cfg.viewport.as_ref(), cfg.skip_root_warp) {
        return;
    }

    let capped = cfg.max_instances.map_or(false, |limit| counter.load(Ordering::Relaxed) >= limit);
    let scale = compute_scale_warp(tile, warp);
    let g = build_geom_warp(prog, tile, warp, depth, scale);

    if capped {
        batches.truncated = true;
        emit_leaf(prog, tile_id, warp, slots, uniforms, cfg, scratch, &g, batches);
        return;
    }

    let cutoff_size = cfg.min_size.map(|_| {
        let rw = scratch.get_root_warp_for_cutoff(prog, uniforms, cfg);
        compute_cutoff_size_effective(tile, warp, rw, cfg.size_metric)
    });
    let should_stop = depth >= cfg.max_depth
        || cfg.min_size.zip(cutoff_size).map_or(false, |(ms, sz)| sz < ms);
    if should_stop {
        counter.fetch_add(1, Ordering::Relaxed);
        emit_leaf(prog, tile_id, warp, slots, uniforms, cfg, scratch, &g, batches);
        return;
    }

    let Some(rule) = &tile.rule else {
        counter.fetch_add(1, Ordering::Relaxed);
        emit_leaf(prog, tile_id, warp, slots, uniforms, cfg, scratch, &g, batches);
        return;
    };

    let Some(sub) = find_sub(rule, slots, uniforms, &mut scratch.locals, &g) else {
        counter.fetch_add(1, Ordering::Relaxed);
        emit_leaf(prog, tile_id, warp, slots, uniforms, cfg, scratch, &g, batches);
        return;
    };

    let mut parent_slots = slots.to_vec();
    exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);

    let part = &prog.partitions[sub.partition_id as usize];
    let slot_perm = resolve_slot_order(prog, part, sub, &parent_slots, uniforms, &mut scratch.locals, &g);
    let mut child_slots = Vec::with_capacity(parent_slots.len());

    for (slot_idx, slot) in part.children.iter().enumerate() {
        let canon_idx = slot_perm.as_ref().map_or(slot_idx, |sp| sp.get(slot_idx));
        let child = &part.children[canon_idx];
        child_slots.clear();
        child_slots.extend_from_slice(&parent_slots);

        let cg = GeomInputs { child_index: slot_idx as u32, ..g };
        let actions = sub.child_actions.get(child.index as usize);
        if let Some(act) = actions {
            exec_stmts(&act.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
        }
        let child_warp = compose_child_warp(
            prog,
            warp,
            slot,
            child,
            actions,
            &child_slots,
            uniforms,
            &mut scratch.locals,
            &cg,
            None,
        );

        expand_rec(
            prog,
            uniforms,
            cfg,
            child.tile_id,
            &child_warp,
            &child_slots,
            depth + 1,
            scratch,
            batches,
            counter,
            cancel,
        );
    }
}

fn find_sub<'a>(
    rule: &'a IrRuleBody,
    slots: &[SlotVal],
    uniforms: &[SlotVal],
    locals: &mut [SlotVal],
    g: &GeomInputs,
) -> Option<&'a IrSub> {
    match rule {
        IrRuleBody::Substitute(sub) => Some(sub),
        IrRuleBody::If { cond, then_b, else_b } => {
            let v = eval_expr(cond, slots, uniforms, locals, g);
            if v.as_bool().unwrap_or(false) {
                find_sub(then_b, slots, uniforms, locals, g)
            } else {
                find_sub(else_b, slots, uniforms, locals, g)
            }
        }
    }
}

fn exec_stmts(
    stmts: &[IrStmt],
    slots: &mut [SlotVal],
    uniforms: &[SlotVal],
    locals: &mut [SlotVal],
    g: &GeomInputs,
) {
    for st in stmts {
        match st {
            IrStmt::Let { local, value } => {
                let v = eval_expr(value, slots, uniforms, locals, g);
                locals[*local] = v;
            }
            IrStmt::AssignSlot { slot, value } => {
                let v = eval_expr(value, slots, uniforms, locals, g);
                slots[*slot] = v;
            }
            IrStmt::AssignComponent { slot, comp, value } => {
                if let Some(f) = eval_expr(value, slots, uniforms, locals, g).as_f64() {
                    let c = (*comp as usize).min(3);
                    match &mut slots[*slot] {
                        SlotVal::Vec2(v) if c < 2 => v[c] = f,
                        SlotVal::Vec3(v) if c < 3 => v[c] = f,
                        SlotVal::Vec4(v) | SlotVal::Color(v) => v[c] = f,
                        _ => {}
                    }
                }
            }
            IrStmt::If { cond, then_s, else_s } => {
                let v = eval_expr(cond, slots, uniforms, locals, g);
                if v.as_bool().unwrap_or(false) {
                    exec_stmts(then_s, slots, uniforms, locals, g);
                } else {
                    exec_stmts(else_s, slots, uniforms, locals, g);
                }
            }
        }
    }
}

/// Evaluate `IrShade` on CPU (used for CPU fallback & equivalence testing).
pub fn eval_shade_cpu_for_slots(
    prog: &CompiledProgram,
    slots: &[SlotVal],
    uniforms: &[SlotVal],
    local: [f64; 2],
) -> [f64; 4] {
    let mut locals = vec![SlotVal::None; prog.local_count.max(1)];
    let g = GeomInputs {
        pos: [0.0, 0.0],
        local,
        scale: 1.0,
        orientation: 0.0,
        shear: 0.0,
        stretch: 1.0,
        depth: 0,
        random: 0.0,
        child_index: 0,
    };
    eval_shade_cpu(&prog.shade, slots, uniforms, &mut locals, &g)
}

fn eval_shade_cpu(
    shade: &IrShade,
    slots: &[SlotVal],
    uniforms: &[SlotVal],
    locals: &mut [SlotVal],
    g: &GeomInputs,
) -> [f64; 4] {
    match shade {
        IrShade::LegacyRgba([r, g_e, b, a]) => [
            eval_expr(r, slots, uniforms, locals, g).as_f64().unwrap_or(0.0).clamp(0.0, 1.0),
            eval_expr(g_e, slots, uniforms, locals, g).as_f64().unwrap_or(0.0).clamp(0.0, 1.0),
            eval_expr(b, slots, uniforms, locals, g).as_f64().unwrap_or(0.0).clamp(0.0, 1.0),
            eval_expr(a, slots, uniforms, locals, g).as_f64().unwrap_or(1.0).clamp(0.0, 1.0),
        ],
        IrShade::ColorExpr(e) => match eval_expr(e, slots, uniforms, locals, g) {
            SlotVal::Color([r, g, b, a]) | SlotVal::Vec4([r, g, b, a]) => [
                r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), a.clamp(0.0, 1.0),
            ],
            SlotVal::Vec3([r, g, b]) => [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0],
            _ => [1.0, 0.0, 1.0, 1.0],
        },
    }
}

fn eval_expr(
    expr: &IrExpr,
    slots: &[SlotVal],
    uniforms: &[SlotVal],
    locals: &mut [SlotVal],
    g: &GeomInputs,
) -> SlotVal {
    use IrExpr::*;
    match expr {
        Const(v) => v.clone(),
        Slot(id) => slots[*id].clone(),
        Uniform(id) => uniforms[*id].clone(),
        LocalVar(id) => locals[*id].clone(),

        PosX => SlotVal::Float(g.pos[0]),
        PosY => SlotVal::Float(g.pos[1]),
        LocalUv => SlotVal::Vec2(g.local),
        Scale => SlotVal::Float(g.scale),
        Orientation => SlotVal::Float(g.orientation),
        Shear => SlotVal::Float(g.shear),
        Stretch => SlotVal::Float(g.stretch),
        Depth => SlotVal::Float(g.depth as f64),
        Random => SlotVal::Float(g.random),
        ChildIndex => SlotVal::Float(g.child_index as f64),
        ChildOrientation => SlotVal::Float(0.0),

        Vec2(a, b) => match (eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g)) {
            (SlotVal::Float(x), SlotVal::Float(y)) => SlotVal::Vec2([x, y]),
            _ => SlotVal::None,
        },
        Vec3(a, b, c) => match (
            eval_expr(a, slots, uniforms, locals, g),
            eval_expr(b, slots, uniforms, locals, g),
            eval_expr(c, slots, uniforms, locals, g),
        ) {
            (SlotVal::Float(x), SlotVal::Float(y), SlotVal::Float(z)) => SlotVal::Vec3([x, y, z]),
            _ => SlotVal::None,
        },
        Vec4(a, b, c, d) => match (
            eval_expr(a, slots, uniforms, locals, g),
            eval_expr(b, slots, uniforms, locals, g),
            eval_expr(c, slots, uniforms, locals, g),
            eval_expr(d, slots, uniforms, locals, g),
        ) {
            (SlotVal::Float(x), SlotVal::Float(y), SlotVal::Float(z), SlotVal::Float(w)) => {
                SlotVal::Vec4([x, y, z, w])
            }
            _ => SlotVal::None,
        },
        Rgb(r, gr, b) => match (
            eval_expr(r, slots, uniforms, locals, g),
            eval_expr(gr, slots, uniforms, locals, g),
            eval_expr(b, slots, uniforms, locals, g),
        ) {
            (SlotVal::Float(r), SlotVal::Float(gr), SlotVal::Float(b)) => SlotVal::Color([r, gr, b, 1.0]),
            _ => SlotVal::None,
        },
        Rgba2(c, a) => match (eval_expr(c, slots, uniforms, locals, g), eval_expr(a, slots, uniforms, locals, g)) {
            (SlotVal::Color([r, gr, b, _]) | SlotVal::Vec4([r, gr, b, _]), SlotVal::Float(a)) => {
                SlotVal::Color([r, gr, b, a])
            }
            (SlotVal::Vec3([r, gr, b]), SlotVal::Float(a)) => SlotVal::Color([r, gr, b, a]),
            _ => SlotVal::None,
        },
        Rgba4(r, gr, b, a) => match (
            eval_expr(r, slots, uniforms, locals, g),
            eval_expr(gr, slots, uniforms, locals, g),
            eval_expr(b, slots, uniforms, locals, g),
            eval_expr(a, slots, uniforms, locals, g),
        ) {
            (SlotVal::Float(r), SlotVal::Float(gr), SlotVal::Float(b), SlotVal::Float(a)) => {
                SlotVal::Color([r, gr, b, a])
            }
            _ => SlotVal::None,
        },

        Swizzle(base, comp) => {
            let c = *comp as usize;
            match eval_expr(base, slots, uniforms, locals, g) {
                SlotVal::Vec2(v) if c < 2 => SlotVal::Float(v[c]),
                SlotVal::Vec3(v) if c < 3 => SlotVal::Float(v[c]),
                SlotVal::Vec4(v) | SlotVal::Color(v) if c < 4 => SlotVal::Float(v[c]),
                _ => SlotVal::None,
            }
        }

        Neg(e) => map_unary(eval_expr(e, slots, uniforms, locals, g), |x| -x),
        Not(e) => match eval_expr(e, slots, uniforms, locals, g).as_bool() {
            Some(b) => SlotVal::Bool(!b),
            None => SlotVal::None,
        },
        Add(a, b) => map_binary(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), |x, y| x + y),
        Sub(a, b) => map_binary(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), |x, y| x - y),
        Mul(a, b) => map_binary(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), |x, y| x * y),
        Div(a, b) => map_binary(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), |x, y| {
            if y.abs() < 1e-15 { 0.0 } else { x / y }
        }),

        Lt(a, b) => cmp_f(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), |x, y| x < y),
        Gt(a, b) => cmp_f(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), |x, y| x > y),
        Le(a, b) => cmp_f(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), |x, y| x <= y),
        Ge(a, b) => cmp_f(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), |x, y| x >= y),
        Eq(a, b) => {
            let va = eval_expr(a, slots, uniforms, locals, g);
            let vb = eval_expr(b, slots, uniforms, locals, g);
            if matches!(va, SlotVal::None) || matches!(vb, SlotVal::None) {
                SlotVal::None
            } else {
                SlotVal::Bool(va == vb)
            }
        }
        Ne(a, b) => {
            let va = eval_expr(a, slots, uniforms, locals, g);
            let vb = eval_expr(b, slots, uniforms, locals, g);
            if matches!(va, SlotVal::None) || matches!(vb, SlotVal::None) {
                SlotVal::None
            } else {
                SlotVal::Bool(va != vb)
            }
        }
        And(a, b) => match eval_expr(a, slots, uniforms, locals, g).as_bool() {
            Some(false) => SlotVal::Bool(false),
            Some(true) => eval_expr(b, slots, uniforms, locals, g).as_bool().map_or(SlotVal::None, SlotVal::Bool),
            None => SlotVal::None,
        },
        Or(a, b) => match eval_expr(a, slots, uniforms, locals, g).as_bool() {
            Some(true) => SlotVal::Bool(true),
            Some(false) => eval_expr(b, slots, uniforms, locals, g).as_bool().map_or(SlotVal::None, SlotVal::Bool),
            None => SlotVal::None,
        },
        NullCoalesce(x, def) => {
            let v = eval_expr(x, slots, uniforms, locals, g);
            if matches!(v, SlotVal::None) { eval_expr(def, slots, uniforms, locals, g) } else { v }
        }

        Sin(e) => map_unary(eval_expr(e, slots, uniforms, locals, g), |x| x.to_radians().sin()),
        Cos(e) => map_unary(eval_expr(e, slots, uniforms, locals, g), |x| x.to_radians().cos()),
        Exp(e) => map_unary(eval_expr(e, slots, uniforms, locals, g), |x| x.exp()),
        Sqrt(e) => map_unary(eval_expr(e, slots, uniforms, locals, g), |x| x.max(0.0).sqrt()),
        Abs(e) => map_unary(eval_expr(e, slots, uniforms, locals, g), |x| x.abs()),
        Log(e) => map_unary(eval_expr(e, slots, uniforms, locals, g), |x| x.max(f64::EPSILON).ln()),
        Length(e) => match eval_expr(e, slots, uniforms, locals, g) {
            SlotVal::Float(x) => SlotVal::Float(x.abs()),
            SlotVal::Vec2([x, y]) => SlotVal::Float((x * x + y * y).sqrt()),
            SlotVal::Vec3([x, y, z]) => SlotVal::Float((x * x + y * y + z * z).sqrt()),
            SlotVal::Vec4([x, y, z, w]) | SlotVal::Color([x, y, z, w]) => {
                SlotVal::Float((x * x + y * y + z * z + w * w).sqrt())
            }
            _ => SlotVal::None,
        },
        Dot(a, b) => match (eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g)) {
            (SlotVal::Float(x), SlotVal::Float(y)) => SlotVal::Float(x * y),
            (SlotVal::Vec2(u), SlotVal::Vec2(v)) => SlotVal::Float(u[0] * v[0] + u[1] * v[1]),
            (SlotVal::Vec3(u), SlotVal::Vec3(v)) => SlotVal::Float(u[0] * v[0] + u[1] * v[1] + u[2] * v[2]),
            (SlotVal::Vec4(u), SlotVal::Vec4(v)) | (SlotVal::Color(u), SlotVal::Color(v)) => {
                SlotVal::Float(u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3])
            }
            _ => SlotVal::None,
        },
        Min(a, b) => map_binary(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), f64::min),
        Max(a, b) => map_binary(eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g), f64::max),
        Lerp(a, b, t) => eval_lerp(
            eval_expr(a, slots, uniforms, locals, g),
            eval_expr(b, slots, uniforms, locals, g),
            eval_expr(t, slots, uniforms, locals, g),
        ),
        Clamp(x, lo, hi) => eval_clamp(
            eval_expr(x, slots, uniforms, locals, g),
            eval_expr(lo, slots, uniforms, locals, g),
            eval_expr(hi, slots, uniforms, locals, g),
        ),
        Smoothstep(e0, e1, x) => match (
            eval_expr(e0, slots, uniforms, locals, g),
            eval_expr(e1, slots, uniforms, locals, g),
            eval_expr(x, slots, uniforms, locals, g),
        ) {
            (SlotVal::Float(v0), SlotVal::Float(v1), SlotVal::Float(vx)) => {
                let d = v1 - v0;
                let t = if d.abs() < 1e-15 { 0.0 } else { ((vx - v0) / d).clamp(0.0, 1.0) };
                SlotVal::Float(t * t * (3.0 - 2.0 * t))
            }
            _ => SlotVal::None,
        },
        If { cond, then_e, else_e } => match eval_expr(cond, slots, uniforms, locals, g).as_bool() {
            Some(true) => eval_expr(then_e, slots, uniforms, locals, g),
            Some(false) => eval_expr(else_e, slots, uniforms, locals, g),
            None => SlotVal::None,
        },
        Block { lets, expr } => {
            for (lid, val_ir) in lets {
                let v = eval_expr(val_ir, slots, uniforms, locals, g);
                locals[*lid] = v;
            }
            eval_expr(expr, slots, uniforms, locals, g)
        }

        Compose(a, b) => match (eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g)) {
            (SlotVal::Perm { len: la, elems: pa }, SlotVal::Perm { len: lb, elems: pb }) if la == lb => {
                let mut out = [0u8; 16];
                for i in 0..(la as usize) {
                    out[i] = pa[pb[i] as usize];
                }
                SlotVal::Perm { len: la, elems: out }
            }
            _ => SlotVal::None,
        },
        Inverse(e) => match eval_expr(e, slots, uniforms, locals, g) {
            SlotVal::Perm { len, elems } => {
                let mut inv = [0u8; 16];
                for i in 0..(len as usize) {
                    inv[elems[i] as usize] = i as u8;
                }
                SlotVal::Perm { len, elems: inv }
            }
            _ => SlotVal::None,
        },

        ListLit(es) => {
            let items = es.iter().map(|e| eval_expr(e, slots, uniforms, locals, g)).collect();
            SlotVal::List(items)
        }
        ListIndex(x, i) => match (eval_expr(x, slots, uniforms, locals, g), eval_expr(i, slots, uniforms, locals, g)) {
            (SlotVal::List(v), SlotVal::Float(idx)) if idx.is_finite() && idx >= 0.0 && idx.fract() == 0.0 => {
                v.get(idx as usize).cloned().unwrap_or(SlotVal::None)
            }
            _ => SlotVal::None,
        },
        ListLen(x) => match eval_expr(x, slots, uniforms, locals, g) {
            SlotVal::List(v) => SlotVal::Float(v.len() as f64),
            _ => SlotVal::None,
        },
        ListConcat(a, b) => match (eval_expr(a, slots, uniforms, locals, g), eval_expr(b, slots, uniforms, locals, g)) {
            (SlotVal::List(mut la), SlotVal::List(lb)) => { la.extend(lb); SlotVal::List(la) }
            _ => SlotVal::None,
        },
        ListAppend(x, e) => {
            let v = eval_expr(x, slots, uniforms, locals, g);
            let ev = eval_expr(e, slots, uniforms, locals, g);
            match v {
                SlotVal::List(mut l) => { l.push(ev); SlotVal::List(l) }
                _ => SlotVal::None,
            }
        }
    }
}

#[inline]
fn map_unary(v: SlotVal, f: impl Fn(f64) -> f64) -> SlotVal {
    match v {
        SlotVal::Float(x) => SlotVal::Float(f(x)),
        SlotVal::Vec2([a, b]) => SlotVal::Vec2([f(a), f(b)]),
        SlotVal::Vec3([a, b, c]) => SlotVal::Vec3([f(a), f(b), f(c)]),
        SlotVal::Vec4([a, b, c, d]) => SlotVal::Vec4([f(a), f(b), f(c), f(d)]),
        SlotVal::Color([a, b, c, d]) => SlotVal::Color([f(a), f(b), f(c), f(d)]),
        _ => SlotVal::None,
    }
}

#[inline]
fn map_binary(a: SlotVal, b: SlotVal, f: impl Fn(f64, f64) -> f64) -> SlotVal {
    match (a, b) {
        (SlotVal::Float(x), SlotVal::Float(y)) => SlotVal::Float(f(x, y)),
        (SlotVal::Vec2(u), SlotVal::Vec2(v)) => SlotVal::Vec2([f(u[0], v[0]), f(u[1], v[1])]),
        (SlotVal::Vec2(u), SlotVal::Float(s)) => SlotVal::Vec2([f(u[0], s), f(u[1], s)]),
        (SlotVal::Float(s), SlotVal::Vec2(u)) => SlotVal::Vec2([f(s, u[0]), f(s, u[1])]),
        (SlotVal::Vec3(u), SlotVal::Vec3(v)) => SlotVal::Vec3([f(u[0], v[0]), f(u[1], v[1]), f(u[2], v[2])]),
        (SlotVal::Vec3(u), SlotVal::Float(s)) => SlotVal::Vec3([f(u[0], s), f(u[1], s), f(u[2], s)]),
        (SlotVal::Float(s), SlotVal::Vec3(u)) => SlotVal::Vec3([f(s, u[0]), f(s, u[1]), f(s, u[2])]),
        (SlotVal::Vec4(u), SlotVal::Vec4(v)) => SlotVal::Vec4([f(u[0], v[0]), f(u[1], v[1]), f(u[2], v[2]), f(u[3], v[3])]),
        (SlotVal::Vec4(u), SlotVal::Float(s)) => SlotVal::Vec4([f(u[0], s), f(u[1], s), f(u[2], s), f(u[3], s)]),
        (SlotVal::Float(s), SlotVal::Vec4(u)) => SlotVal::Vec4([f(s, u[0]), f(s, u[1]), f(s, u[2]), f(s, u[3])]),
        (SlotVal::Color(u), SlotVal::Color(v)) => SlotVal::Color([f(u[0], v[0]), f(u[1], v[1]), f(u[2], v[2]), f(u[3], v[3])]),
        (SlotVal::Color(u), SlotVal::Float(s)) => SlotVal::Color([f(u[0], s), f(u[1], s), f(u[2], s), f(u[3], s)]),
        (SlotVal::Float(s), SlotVal::Color(u)) => SlotVal::Color([f(s, u[0]), f(s, u[1]), f(s, u[2]), f(s, u[3])]),
        _ => SlotVal::None,
    }
}

#[inline]
fn cmp_f(a: SlotVal, b: SlotVal, f: impl Fn(f64, f64) -> bool) -> SlotVal {
    match (a, b) {
        (SlotVal::Float(x), SlotVal::Float(y)) => SlotVal::Bool(f(x, y)),
        _ => SlotVal::None,
    }
}

#[inline]
fn lerp1(a: f64, b: f64, t: f64) -> f64 { a + (b - a) * t }

#[inline]
fn eval_lerp(a: SlotVal, b: SlotVal, t: SlotVal) -> SlotVal {
    match (a, b, t) {
        (SlotVal::Float(x), SlotVal::Float(y), SlotVal::Float(s)) => SlotVal::Float(lerp1(x, y, s)),
        (SlotVal::Vec2(u), SlotVal::Vec2(v), SlotVal::Float(s)) => {
            SlotVal::Vec2([lerp1(u[0], v[0], s), lerp1(u[1], v[1], s)])
        }
        (SlotVal::Vec2(u), SlotVal::Vec2(v), SlotVal::Vec2(s)) => {
            SlotVal::Vec2([lerp1(u[0], v[0], s[0]), lerp1(u[1], v[1], s[1])])
        }
        (SlotVal::Vec3(u), SlotVal::Vec3(v), SlotVal::Float(s)) => {
            SlotVal::Vec3([lerp1(u[0], v[0], s), lerp1(u[1], v[1], s), lerp1(u[2], v[2], s)])
        }
        (SlotVal::Vec4(u), SlotVal::Vec4(v), SlotVal::Float(s)) => SlotVal::Vec4([
            lerp1(u[0], v[0], s), lerp1(u[1], v[1], s),
            lerp1(u[2], v[2], s), lerp1(u[3], v[3], s),
        ]),
        (SlotVal::Color(u), SlotVal::Color(v), SlotVal::Float(s)) => SlotVal::Color([
            lerp1(u[0], v[0], s), lerp1(u[1], v[1], s),
            lerp1(u[2], v[2], s), lerp1(u[3], v[3], s),
        ]),
        _ => SlotVal::None,
    }
}

#[inline]
fn eval_clamp(x: SlotVal, lo: SlotVal, hi: SlotVal) -> SlotVal {
    match (x, lo, hi) {
        (SlotVal::Float(v), SlotVal::Float(l), SlotVal::Float(h)) => SlotVal::Float(v.clamp(l, h)),
        (SlotVal::Vec2(v), SlotVal::Float(l), SlotVal::Float(h)) => SlotVal::Vec2([v[0].clamp(l, h), v[1].clamp(l, h)]),
        (SlotVal::Vec3(v), SlotVal::Float(l), SlotVal::Float(h)) => SlotVal::Vec3([v[0].clamp(l, h), v[1].clamp(l, h), v[2].clamp(l, h)]),
        (SlotVal::Vec4(v), SlotVal::Float(l), SlotVal::Float(h)) => SlotVal::Vec4([v[0].clamp(l, h), v[1].clamp(l, h), v[2].clamp(l, h), v[3].clamp(l, h)]),
        (SlotVal::Color(v), SlotVal::Float(l), SlotVal::Float(h)) => SlotVal::Color([v[0].clamp(l, h), v[1].clamp(l, h), v[2].clamp(l, h), v[3].clamp(l, h)]),
        _ => SlotVal::None,
    }
}

// ── Click-to-inspect hierarchical tile picking ────────────────────────────────

/// One ancestor step from the root tile down to a picked leaf tile.
#[derive(Clone, Debug)]
pub struct PickedStep {
    pub depth: u32,
    pub tile_id: TileId,
    pub tile_name: String,
    /// Partition applied by this step's parent (`None` for the root tile).
    pub from_partition: Option<String>,
    pub child_index: Option<u32>,
    pub child_name: Option<String>,
    pub alignment: Option<String>,
    pub transform: [f64; 6],
    pub world_polygon: Vec<[f64; 2]>,
    pub min_thickness: f64,
    pub area_scale: f64,
    pub slots: Vec<SlotVal>,
}

/// Complete inspection payload returned by `pick_tile_at`.
#[derive(Clone, Debug)]
pub struct PickedTile {
    pub world_pt: [f64; 2],
    pub local_uv: [f64; 2],
    pub rgba: [f64; 4],
    /// Ancestry from `depth = 0` (root) down to the picked leaf (last element).
    pub ancestry: Vec<PickedStep>,
}

#[inline]
fn point_in_bounding_circle(tile: &CompiledTile, t: &[f64; 6], pt: [f64; 2]) -> bool {
    let cx = t[0] * tile.canonical_centroid[0] + t[1] * tile.canonical_centroid[1] + t[2];
    let cy = t[3] * tile.canonical_centroid[0] + t[4] * tile.canonical_centroid[1] + t[5];
    let col0 = (t[0] * t[0] + t[3] * t[3]).sqrt();
    let col1 = (t[1] * t[1] + t[4] * t[4]).sqrt();
    let r = tile.canonical_radius * (col0 + col1) + 1e-7;
    let dx = pt[0] - cx;
    let dy = pt[1] - cy;
    dx * dx + dy * dy <= r * r
}

fn point_in_polygon(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = poly[i];
        let b = poly[j];
        // Boundary hit tolerance so clicking directly on a shared edge still picks a tile.
        if point_to_segment_dist_sq(pt, a, b) <= 1e-18 {
            return true;
        }
        let cond = (a[1] > pt[1]) != (b[1] > pt[1]);
        if cond {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[inline]
fn point_to_segment_dist_sq(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1e-24 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return dx * dx + dy * dy;
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0);
    let dx = p[0] - (a[0] + t * abx);
    let dy = p[1] - (a[1] + t * aby);
    dx * dx + dy * dy
}

#[inline]
fn invert_affine_point(t: &[f64; 6], pt: [f64; 2]) -> [f64; 2] {
    let det = t[0] * t[4] - t[1] * t[3];
    if det.abs() < 1e-20 {
        return [0.0, 0.0];
    }
    let dx = pt[0] - t[2];
    let dy = pt[1] - t[5];
    [(t[4] * dx - t[1] * dy) / det, (-t[3] * dx + t[0] * dy) / det]
}

/// Top-down hierarchical point-picking debugger: finds the leaf tile containing
/// `world_pt` under `cfg` and returns its complete ancestry, per-depth state
/// snapshots, local UV, and shaded RGBA color in O(depth) time.
pub fn pick_tile_at(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    world_pt: [f64; 2],
) -> Option<PickedTile> {
    let mut scratch = EvalScratch::new(prog.local_count);
    let mut ancestry = Vec::new();
    let root_warp = build_root_warp(prog, uniforms);
    pick_rec(
        prog,
        uniforms,
        cfg,
        world_pt,
        prog.root_tile,
        &root_warp,
        &prog.initial_slots,
        0,
        None,
        None,
        None,
        None,
        &mut scratch,
        &mut ancestry,
    )
}

#[allow(clippy::too_many_arguments)]
fn pick_rec(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    world_pt: [f64; 2],
    tile_id: TileId,
    warp: &WarpChain,
    slots: &[SlotVal],
    depth: u32,
    from_partition: Option<String>,
    child_index: Option<u32>,
    child_name: Option<String>,
    alignment: Option<String>,
    scratch: &mut EvalScratch,
    ancestry: &mut Vec<PickedStep>,
) -> Option<PickedTile> {
    let tile = &prog.tiles[tile_id as usize];
    let dom_poly = effective_domain_poly(tile, warp);
    if let Some(t) = warp.as_affine() {
        if !point_in_bounding_circle(tile, &t, world_pt) {
            return None;
        }
    } else {
        let [min_x, min_y, max_x, max_y] = warp.conservative_bounds(dom_poly);
        if world_pt[0] < min_x || world_pt[0] > max_x || world_pt[1] < min_y || world_pt[1] > max_y {
            return None;
        }
    }
    let bnd_steps = if warp_ends_with_chart(warp) { 48 } else { 8 };
    let world_polygon = sample_warped_boundary(dom_poly, warp, bnd_steps);
    if !point_in_polygon(world_pt, &world_polygon) {
        return None;
    }

    let scale = compute_scale_warp(tile, warp);
    let min_thickness = compute_cutoff_size_warp(tile, warp, SizeMetric::MinThickness);
    let area_scale = compute_cutoff_size_warp(tile, warp, SizeMetric::AreaScale);
    let g = build_geom_warp(prog, tile, warp, depth, scale);
    let approx_xf = warp.as_affine().unwrap_or_else(|| {
        let [a, b, d, e] = warp.jacobian(tile.canonical_centroid);
        let c = warp.eval(tile.canonical_centroid);
        [a, b, c[0], d, e, c[1]]
    });

    ancestry.push(PickedStep {
        depth,
        tile_id,
        tile_name: tile.name.clone(),
        from_partition,
        child_index,
        child_name,
        alignment,
        transform: approx_xf,
        world_polygon,
        min_thickness,
        area_scale,
        slots: slots.to_vec(),
    });

    let cutoff_size = cfg.min_size.map(|_| {
        let rw = scratch.get_root_warp_for_cutoff(prog, uniforms, cfg);
        compute_cutoff_size_effective(tile, warp, rw, cfg.size_metric)
    });
    let should_stop = depth >= cfg.max_depth
        || cfg.min_size.zip(cutoff_size).map_or(false, |(ms, sz)| sz < ms);

    let sub_opt = if should_stop {
        None
    } else {
        tile.rule.as_ref().and_then(|rule| find_sub(rule, slots, uniforms, &mut scratch.locals, &g))
    };

    if let Some(sub) = sub_opt {
        let mut parent_slots = slots.to_vec();
        exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);

        let part = &prog.partitions[sub.partition_id as usize];
        let slot_perm = resolve_slot_order(prog, part, sub, &parent_slots, uniforms, &mut scratch.locals, &g);
        let mut child_states = Vec::with_capacity(part.children.len());
        for (slot_idx, slot) in part.children.iter().enumerate() {
            let canon_idx = slot_perm.as_ref().map_or(slot_idx, |sp| sp.get(slot_idx));
            let child = &part.children[canon_idx];
            let mut child_slots = parent_slots.clone();
            let cg = GeomInputs { child_index: slot_idx as u32, ..g };
            let mut align_name: Option<String> = None;

            let actions = sub.child_actions.get(child.index as usize);
            if let Some(act) = actions {
                exec_stmts(&act.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
            }
            let child_warp = compose_child_warp(
                prog,
                warp,
                slot,
                child,
                actions,
                &child_slots,
                uniforms,
                &mut scratch.locals,
                &cg,
                Some(&mut align_name),
            );
            child_states.push((child, child_warp, child_slots, align_name));
        }

        for (child, child_warp, child_slots, align_name) in child_states.into_iter().rev() {
            if let Some(found) = pick_rec(
                prog,
                uniforms,
                cfg,
                world_pt,
                child.tile_id,
                &child_warp,
                &child_slots,
                depth + 1,
                Some(part.name.clone()),
                Some(child.index),
                child.name.clone(),
                align_name,
                scratch,
                ancestry,
            ) {
                return Some(found);
            }
        }
    }

    let local_uv = warp
        .as_affine()
        .map(|t| invert_affine_point(&t, world_pt))
        .unwrap_or(tile.canonical_centroid);
    let leaf_g = GeomInputs { local: local_uv, ..g };
    let rgba = eval_shade_cpu(&prog.shade, slots, uniforms, &mut scratch.locals, &leaf_g);
    Some(PickedTile {
        world_pt,
        local_uv,
        rgba,
        ancestry: ancestry.clone(),
    })
}

/// One shaded polygon produced by shallow CPU color evaluation (for Blueprint color preview).
#[derive(Clone, Debug)]
pub struct ShadedPreviewPoly {
    pub tile_id: TileId,
    pub polygon: Vec<[f64; 2]>,
    /// Optional 2D parametric triangulation `(world_verts, tri_indices)` for warped/annular tiles
    /// so Blueprint Colors mode never suffers 1D ear-clipping artifacts across periodic seams!
    pub mesh_tris: Option<(Vec<[f64; 2]>, Vec<u32>)>,
    pub rgba: [f32; 4],
    pub depth: u32,
    /// True if expansion stopped early because this tile has no `rule` in `pattern`.
    pub stopped_no_rule: bool,
}

/// Trace exact scheme/state slot values along a path of canonical child indices starting
/// from `(start_tile_name, start_transform, prog.initial_slots)`.
///
/// Returns one slot vector per step (`[root_slots, child0_slots, ...]`), stopping early if
/// any step lacks a rule or matching child index.
pub fn trace_child_path_slots(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    start_tile_name: &str,
    start_transform: [f64; 6],
    child_indices: &[u32],
) -> Vec<Vec<SlotVal>> {
    let mut out = vec![prog.initial_slots.clone()];
    let Some(mut cur_tid) = prog.tiles.iter().position(|t| t.name == start_tile_name).map(|i| i as TileId) else {
        return out;
    };
    let mut cur_xf = start_transform;
    let mut cur_slots = prog.initial_slots.clone();
    let mut scratch = EvalScratch::new(prog.local_count);

    for (depth, &target_child_idx) in child_indices.iter().enumerate() {
        let tile = &prog.tiles[cur_tid as usize];
        let scale = compute_scale(&cur_xf);
        let g = build_geom(prog, tile, &cur_xf, depth as u32, scale);
        let Some(sub) = tile
            .rule
            .as_ref()
            .and_then(|rule| find_sub(rule, &cur_slots, uniforms, &mut scratch.locals, &g))
        else {
            break;
        };

        let mut parent_slots = cur_slots.clone();
        exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);

        let part = &prog.partitions[sub.partition_id as usize];
        let slot_perm = resolve_slot_order(prog, part, sub, &parent_slots, uniforms, &mut scratch.locals, &g);

        let mut found = None;
        for (slot_idx, slot) in part.children.iter().enumerate() {
            let canon_idx = slot_perm.as_ref().map_or(slot_idx, |sp| sp.get(slot_idx));
            let child = &part.children[canon_idx];
            if child.index != target_child_idx {
                continue;
            }
            let local_xf = slot_local_transform(prog, slot, child);
            let mut child_xf = geom::compose_transforms(&cur_xf, &local_xf);
            let mut child_slots = parent_slots.clone();
            let cg = GeomInputs { child_index: slot_idx as u32, ..g };
            if let Some(actions) = sub.child_actions.get(child.index as usize) {
                exec_stmts(&actions.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
                if let Some(ref align_ir) = actions.alignment {
                    if let SlotVal::GroupElem(elem_id) =
                        eval_expr(align_ir, &child_slots, uniforms, &mut scratch.locals, &cg)
                    {
                        let child_tile = &prog.tiles[child.tile_id as usize];
                        if let Some(Some(rot)) = child_tile.alignment_matrices.get(elem_id as usize) {
                            child_xf = geom::compose_transforms(&child_xf, rot);
                        }
                    }
                }
            }
            found = Some((child.tile_id, child_xf, child_slots));
            break;
        }
        let Some((next_tid, next_xf, next_slots)) = found else {
            break;
        };
        cur_tid = next_tid;
        cur_xf = next_xf;
        cur_slots = next_slots.clone();
        out.push(next_slots);
    }

    out
}

/// Evaluate exact shaded leaf polygons starting from `(start_tile_name, start_transform)`
/// down to `max_depth` (breadth-first, capped at `max_polys`).
///
/// Tiles without a `rule` stop early with `stopped_no_rule = true`, faithfully reflecting
/// what the GPU fractal renderer produces at that depth.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_shaded_preview(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    start_tile_name: &str,
    start_transform: [f64; 6],
    initial_slots: Option<&[SlotVal]>,
    start_depth: u32,
    max_depth: u32,
    skip_root_child: Option<u32>,
    max_polys: usize,
) -> Vec<ShadedPreviewPoly> {
    let Some(start_tid) = prog.tiles.iter().position(|t| t.name == start_tile_name).map(|i| i as TileId) else {
        return Vec::new();
    };
    let mut scratch = EvalScratch::new(prog.local_count);
    let mut out = Vec::new();

    struct Node {
        tile_id: TileId,
        transform: [f64; 6],
        slots: Vec<SlotVal>,
        depth: u32,
        rel_depth: u32,
        skip_child: Option<u32>,
    }

    let mut queue = std::collections::VecDeque::new();
    queue.push_back(Node {
        tile_id: start_tid,
        transform: start_transform,
        slots: initial_slots.unwrap_or(&prog.initial_slots).to_vec(),
        depth: start_depth,
        rel_depth: 0,
        skip_child: skip_root_child,
    });

    while let Some(node) = queue.pop_front() {
        let tile = &prog.tiles[node.tile_id as usize];
        let scale = compute_scale(&node.transform);
        let g = build_geom(prog, tile, &node.transform, node.depth, scale);

        let sub_opt = if node.rel_depth >= max_depth {
            None
        } else {
            tile.rule
                .as_ref()
                .and_then(|rule| find_sub(rule, &node.slots, uniforms, &mut scratch.locals, &g))
        };

        if let Some(sub) = sub_opt {
            let mut parent_slots = node.slots.clone();
            exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);

            let part = &prog.partitions[sub.partition_id as usize];
            let slot_perm = resolve_slot_order(prog, part, sub, &parent_slots, uniforms, &mut scratch.locals, &g);

            // If adding this level would exceed max_polys, shade the current node instead of half-expanding.
            if out.len() + queue.len() + part.children.len() > max_polys {
                let world_poly: Vec<[f64; 2]> = tile
                    .canonical
                    .iter()
                    .map(|&p| geom::apply_transform(&node.transform, p))
                    .collect();
                let leaf_g = GeomInputs { local: tile.canonical_centroid, ..g };
                let rgba = eval_shade_cpu(&prog.shade, &node.slots, uniforms, &mut scratch.locals, &leaf_g);
                out.push(ShadedPreviewPoly {
                    tile_id: node.tile_id,
                    polygon: world_poly,
                    mesh_tris: None,
                    rgba: [rgba[0] as f32, rgba[1] as f32, rgba[2] as f32, rgba[3] as f32],
                    depth: node.rel_depth,
                    stopped_no_rule: false,
                });
                continue;
            }

            for (slot_idx, slot) in part.children.iter().enumerate() {
                let canon_idx = slot_perm.as_ref().map_or(slot_idx, |sp| sp.get(slot_idx));
                let child = &part.children[canon_idx];
                if node.skip_child == Some(child.index) {
                    continue;
                }
                let local_xf = slot_local_transform(prog, slot, child);
                let mut child_xf = geom::compose_transforms(&node.transform, &local_xf);
                let mut child_slots = parent_slots.clone();
                let cg = GeomInputs { child_index: slot_idx as u32, ..g };
                if let Some(actions) = sub.child_actions.get(child.index as usize) {
                    exec_stmts(&actions.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
                    if let Some(ref align_ir) = actions.alignment {
                        if let SlotVal::GroupElem(elem_id) =
                            eval_expr(align_ir, &child_slots, uniforms, &mut scratch.locals, &cg)
                        {
                            let child_tile = &prog.tiles[child.tile_id as usize];
                            if let Some(Some(rot)) = child_tile.alignment_matrices.get(elem_id as usize) {
                                child_xf = geom::compose_transforms(&child_xf, rot);
                            }
                        }
                    }
                }
                queue.push_back(Node {
                    tile_id: child.tile_id,
                    transform: child_xf,
                    slots: child_slots,
                    depth: node.depth + 1,
                    rel_depth: node.rel_depth + 1,
                    skip_child: None,
                });
            }
        } else {
            let world_poly: Vec<[f64; 2]> = tile
                .canonical
                .iter()
                .map(|&p| geom::apply_transform(&node.transform, p))
                .collect();
            let leaf_g = GeomInputs { local: tile.canonical_centroid, ..g };
            let rgba = eval_shade_cpu(&prog.shade, &node.slots, uniforms, &mut scratch.locals, &leaf_g);
            out.push(ShadedPreviewPoly {
                tile_id: node.tile_id,
                polygon: world_poly,
                mesh_tris: None,
                rgba: [rgba[0] as f32, rgba[1] as f32, rgba[2] as f32, rgba[3] as f32],
                depth: node.rel_depth,
                stopped_no_rule: node.rel_depth < max_depth && tile.rule.is_none(),
            });
        }
    }

    out
}

/// One warped ancestor level above the focused tile in Blueprint Warped mode
/// (`rel_depth = -1` for immediate parent, `-2` for grandparent, etc.).
#[derive(Clone, Debug)]
pub struct WarpedAncestorContext {
    pub rel_depth: i32,
    pub tile_name: String,
    pub part_name: String,
    pub warp: WarpChain,
    pub canonical: Vec<[f64; 2]>,
    pub slots: Vec<SlotVal>,
    pub depth: u32,
    pub focused_child_idx: u32,
    /// Surrounding sibling slots: `(child_index, sibling_warp, sibling_canonical, label, is_peel)`.
    pub siblings: Vec<(u32, WarpChain, Vec<[f64; 2]>, String, bool)>,
}

/// Active warp context for a focused Blueprint tile/partition, including per-child composed warps,
/// warped ancestors/siblings, and interior warp metadata for drawing implicit coordinate grids.
#[derive(Clone, Debug)]
pub struct BlueprintWarpContext {
    /// Exact composed `WarpChain` mapping the focused tile's canonical domain -> world space.
    pub focus_warp: WarpChain,
    /// True when the root, ancestor path, focused tile, or any child has a non-affine warp or curved cut.
    pub has_any_warp: bool,
    /// Per-child warp info: `(child_index, world_warp, child_canonical, has_interior_warp, is_peel)`.
    pub child_warps: Vec<(u32, WarpChain, Vec<[f64; 2]>, bool, bool)>,
    /// Slot values at the focused tile (for accurate Colors mode shading).
    pub focus_slots: Vec<SlotVal>,
    /// Warped ancestor levels (`rel_depth = -1, -2, ...`) with sibling boundaries & slots.
    pub ancestors: Vec<WarpedAncestorContext>,
}

/// Compute the active `BlueprintWarpContext` for `(focus_tile_name, focus_part_name)` given the
/// user's downward `focus_stack_child_indices` from the root (or finding the first occurrence of
/// `focus_tile_name` from the root via BFS up to depth 4 when `focus_stack_child_indices` is empty).
pub fn compute_blueprint_warp_context(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    focus_tile_name: &str,
    focus_part_name: &str,
    focus_stack_child_indices: &[u32],
) -> BlueprintWarpContext {
    let root_warp = build_root_warp(prog, uniforms);
    let mut cur_tid = prog.root_tile;
    let mut cur_warp = root_warp.clone();
    let mut cur_slots = prog.initial_slots.clone();
    let mut scratch = EvalScratch::new(prog.local_count);
    let mut raw_ancestors: Vec<(TileId, String, WarpChain, Vec<SlotVal>, u32, u32, Vec<(u32, WarpChain, Vec<[f64; 2]>, String, bool)>)> =
        Vec::new();

    // Helper: walk a known sequence of child indices from root, recording every ancestor & sibling!
    let walk_path = |path: &[u32],
                     cur_tid: &mut TileId,
                     cur_warp: &mut WarpChain,
                     cur_slots: &mut Vec<SlotVal>,
                     scratch: &mut EvalScratch,
                     raw_anc: &mut Vec<(TileId, String, WarpChain, Vec<SlotVal>, u32, u32, Vec<(u32, WarpChain, Vec<[f64; 2]>, String, bool)>)>| {
        for (depth, &target_child_idx) in path.iter().enumerate() {
            let tile = &prog.tiles[*cur_tid as usize];
            let scale = compute_scale_warp(tile, cur_warp);
            let g = build_geom_warp(prog, tile, cur_warp, depth as u32, scale);
            let Some(sub) = tile
                .rule
                .as_ref()
                .and_then(|rule| find_sub(rule, cur_slots, uniforms, &mut scratch.locals, &g))
            else {
                break;
            };
            let mut parent_slots = cur_slots.clone();
            exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);
            let part = &prog.partitions[sub.partition_id as usize];
            let slot_perm = resolve_slot_order(prog, part, sub, &parent_slots, uniforms, &mut scratch.locals, &g);
            let mut found = None;
            let mut siblings = Vec::new();
            for (slot_idx, slot) in part.children.iter().enumerate() {
                let canon_idx = slot_perm.as_ref().map_or(slot_idx, |sp| sp.get(slot_idx));
                let child = &part.children[canon_idx];
                let mut child_slots = parent_slots.clone();
                let cg = GeomInputs { child_index: slot_idx as u32, ..g };
                let actions = sub.child_actions.get(child.index as usize);
                if let Some(act) = actions {
                    exec_stmts(&act.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
                }
                let child_warp = compose_child_warp(
                    prog,
                    cur_warp,
                    slot,
                    child,
                    actions,
                    &child_slots,
                    uniforms,
                    &mut scratch.locals,
                    &cg,
                    None,
                );
                if child.index == target_child_idx && found.is_none() {
                    found = Some((child.tile_id, child_warp, child_slots));
                } else {
                    let sib_tile = &prog.tiles[child.tile_id as usize];
                    let lbl = match &child.name {
                        Some(nm) => format!("{}: {nm}", child.index),
                        None => format!("{}: {}", child.index, sib_tile.name),
                    };
                    siblings.push((child.index, child_warp, sib_tile.canonical.clone(), lbl, child.is_peel));
                }
            }
            if let Some((nt, nw, ns)) = found {
                let part_short = part
                    .name
                    .split_once('.')
                    .map(|(_, p)| p.to_string())
                    .unwrap_or_else(|| part.name.clone());
                raw_anc.push((
                    *cur_tid,
                    part_short,
                    cur_warp.clone(),
                    cur_slots.clone(),
                    depth as u32,
                    target_child_idx,
                    siblings,
                ));
                *cur_tid = nt;
                *cur_warp = nw;
                *cur_slots = ns;
            } else {
                break;
            }
        }
    };

    // 1. Walk explicit focus_stack if non-empty, else BFS from root to find a live warped occurrence
    if !focus_stack_child_indices.is_empty() {
        walk_path(
            focus_stack_child_indices,
            &mut cur_tid,
            &mut cur_warp,
            &mut cur_slots,
            &mut scratch,
            &mut raw_ancestors,
        );
    } else if prog.tiles[cur_tid as usize].name != focus_tile_name {
        let mut q = std::collections::VecDeque::new();
        q.push_back((cur_tid, cur_warp.clone(), cur_slots.clone(), Vec::<u32>::new()));
        let mut found_path: Option<Vec<u32>> = None;
        while let Some((tid, w, sl, path)) = q.pop_front() {
            if prog.tiles[tid as usize].name == focus_tile_name {
                found_path = Some(path);
                break;
            }
            if path.len() >= 4 {
                continue;
            }
            let tile = &prog.tiles[tid as usize];
            let scale = compute_scale_warp(tile, &w);
            let g = build_geom_warp(prog, tile, &w, path.len() as u32, scale);
            let Some(sub) = tile
                .rule
                .as_ref()
                .and_then(|rule| find_sub(rule, &sl, uniforms, &mut scratch.locals, &g))
            else {
                continue;
            };
            let mut parent_slots = sl.clone();
            exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);
            let part = &prog.partitions[sub.partition_id as usize];
            for (slot_idx, slot) in part.children.iter().enumerate() {
                let mut child_slots = parent_slots.clone();
                let cg = GeomInputs { child_index: slot_idx as u32, ..g };
                let actions = sub.child_actions.get(slot.index as usize);
                if let Some(act) = actions {
                    exec_stmts(&act.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
                }
                let child_warp = compose_child_warp(
                    prog,
                    &w,
                    slot,
                    slot,
                    actions,
                    &child_slots,
                    uniforms,
                    &mut scratch.locals,
                    &cg,
                    None,
                );
                let mut next_path = path.clone();
                next_path.push(slot.index);
                q.push_back((slot.tile_id, child_warp, child_slots, next_path));
            }
        }
        if let Some(path) = found_path {
            walk_path(
                &path,
                &mut cur_tid,
                &mut cur_warp,
                &mut cur_slots,
                &mut scratch,
                &mut raw_ancestors,
            );
        }
    }

    let anc_total = raw_ancestors.len();
    let ancestors: Vec<WarpedAncestorContext> = raw_ancestors
        .into_iter()
        .enumerate()
        .map(|(i, (tid, part_name, warp, slots, depth, focused_child_idx, siblings))| {
            let t = &prog.tiles[tid as usize];
            WarpedAncestorContext {
                rel_depth: -((anc_total - i) as i32),
                tile_name: t.name.clone(),
                part_name,
                warp,
                canonical: t.canonical.clone(),
                slots,
                depth,
                focused_child_idx,
                siblings,
            }
        })
        .collect();

    // If `focus_tile_name` still wasn't reached from root, build its standalone intrinsic warp.
    if prog.tiles[cur_tid as usize].name != focus_tile_name {
        if let Some(tid) = prog.tiles.iter().position(|t| t.name == focus_tile_name).map(|i| i as TileId) {
            cur_tid = tid;
            let tile = &prog.tiles[tid as usize];
            let mut w = WarpChain::identity();
            if let Some(ref cw) = tile.curve_warp {
                w = w.compose_chain(cw);
            }
            if let Some(ref tw) = tile.warp {
                let g = build_geom_warp(prog, tile, &w, 0, 1.0);
                if let Some(op_chain) = eval_warp_call(tw, tile, &prog.initial_slots, uniforms, &mut scratch.locals, &g) {
                    w = w.compose_chain(&op_chain);
                }
            }
            cur_warp = w;
            cur_slots = prog.initial_slots.clone();
        }
    }

    // 2. Compute per-child warps for `(focus_tile_name, focus_part_name)`
    let mut child_warps = Vec::new();
    let mut has_any_warp = !cur_warp.is_pure_affine();
    let part_label = format!("{focus_tile_name}.{focus_part_name}");
    if let Some(part_id) = prog.partitions.iter().position(|p| p.name == part_label) {
        let tile = &prog.tiles[cur_tid as usize];
        let part = &prog.partitions[part_id];
        let scale = compute_scale_warp(tile, &cur_warp);
        let g = build_geom_warp(prog, tile, &cur_warp, focus_stack_child_indices.len() as u32, scale);
        let sub_opt = tile
            .rule
            .as_ref()
            .and_then(|rule| find_sub(rule, &cur_slots, uniforms, &mut scratch.locals, &g))
            .filter(|s| s.partition_id as usize == part_id);
        let mut parent_slots = cur_slots.clone();
        if let Some(sub) = sub_opt {
            exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);
        }
        for (slot_idx, slot) in part.children.iter().enumerate() {
            let mut child_slots = parent_slots.clone();
            let cg = GeomInputs { child_index: slot_idx as u32, ..g };
            let actions = sub_opt.and_then(|s| s.child_actions.get(slot.index as usize));
            if let Some(act) = actions {
                exec_stmts(&act.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
            }
            let cw = compose_child_warp(
                prog,
                &cur_warp,
                slot,
                slot,
                actions,
                &child_slots,
                uniforms,
                &mut scratch.locals,
                &cg,
                None,
            );
            let child_tile = &prog.tiles[slot.tile_id as usize];
            let has_interior_warp = child_tile.warp.is_some()
                || actions.and_then(|a| a.warp.as_ref()).is_some();
            if !cw.is_pure_affine() || has_interior_warp || slot.is_peel {
                has_any_warp = true;
            }
            child_warps.push((slot.index, cw, child_tile.canonical.clone(), has_interior_warp, slot.is_peel));
        }
    }

    BlueprintWarpContext {
        focus_warp: cur_warp,
        has_any_warp,
        child_warps,
        focus_slots: cur_slots,
        ancestors,
    }
}

/// Warp-aware shaded preview evaluator for Blueprint Colors mode.
/// Preserves curved edges, outer warps (`log_polar`, `perimeter_spiral`, `circle_square`, `bipolar`),
/// and boundary-fixing interior warps (`swirl`, `pinch`, `wave`) up to `max_depth`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_shaded_preview_warped(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    start_tile_name: &str,
    start_warp: &WarpChain,
    initial_slots: Option<&[SlotVal]>,
    start_depth: u32,
    max_depth: u32,
    skip_root_child: Option<u32>,
    max_polys: usize,
) -> Vec<ShadedPreviewPoly> {
    let Some(start_tid) = prog.tiles.iter().position(|t| t.name == start_tile_name).map(|i| i as TileId) else {
        return Vec::new();
    };
    let mut scratch = EvalScratch::new(prog.local_count);
    let mut out = Vec::new();

    struct Node {
        tile_id: TileId,
        warp: WarpChain,
        slots: Vec<SlotVal>,
        depth: u32,
        rel_depth: u32,
        skip_child: Option<u32>,
    }

    let mut queue = std::collections::VecDeque::new();
    queue.push_back(Node {
        tile_id: start_tid,
        warp: start_warp.clone(),
        slots: initial_slots.unwrap_or(&prog.initial_slots).to_vec(),
        depth: start_depth,
        rel_depth: 0,
        skip_child: skip_root_child,
    });

    while let Some(node) = queue.pop_front() {
        let tile = &prog.tiles[node.tile_id as usize];
        let scale = compute_scale_warp(tile, &node.warp);
        let g = build_geom_warp(prog, tile, &node.warp, node.depth, scale);

        let sub_opt = if node.rel_depth >= max_depth {
            None
        } else {
            tile.rule
                .as_ref()
                .and_then(|rule| find_sub(rule, &node.slots, uniforms, &mut scratch.locals, &g))
        };

        let emit_node = |out: &mut Vec<ShadedPreviewPoly>, scratch: &mut EvalScratch, stopped_no_rule: bool| {
            let world_poly = sample_warped_boundary(&tile.canonical, &node.warp, 10);
            let mesh_tris = if !node.warp.is_pure_affine() {
                scratch.tess_verts.clear();
                scratch.tess_indices.clear();
                tessellate_warped_polygon(
                    &tile.canonical,
                    &node.warp,
                    12,
                    &mut scratch.tess_verts,
                    &mut scratch.tess_indices,
                );
                let verts: Vec<[f64; 2]> = scratch
                    .tess_verts
                    .iter()
                    .map(|v| [v.world_pos[0] as f64, v.world_pos[1] as f64])
                    .collect();
                Some((verts, scratch.tess_indices.clone()))
            } else {
                None
            };
            let leaf_g = GeomInputs { local: tile.canonical_centroid, ..g };
            let rgba = eval_shade_cpu(&prog.shade, &node.slots, uniforms, &mut scratch.locals, &leaf_g);
            out.push(ShadedPreviewPoly {
                tile_id: node.tile_id,
                polygon: world_poly,
                mesh_tris,
                rgba: [rgba[0] as f32, rgba[1] as f32, rgba[2] as f32, rgba[3] as f32],
                depth: node.rel_depth,
                stopped_no_rule,
            });
        };

        if let Some(sub) = sub_opt {
            let mut parent_slots = node.slots.clone();
            exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);

            let part = &prog.partitions[sub.partition_id as usize];
            let slot_perm = resolve_slot_order(prog, part, sub, &parent_slots, uniforms, &mut scratch.locals, &g);

            if out.len() + queue.len() + part.children.len() > max_polys {
                emit_node(&mut out, &mut scratch, false);
                continue;
            }

            for (slot_idx, slot) in part.children.iter().enumerate() {
                let canon_idx = slot_perm.as_ref().map_or(slot_idx, |sp| sp.get(slot_idx));
                let child = &part.children[canon_idx];
                if node.skip_child == Some(child.index) {
                    continue;
                }
                let mut child_slots = parent_slots.clone();
                let cg = GeomInputs { child_index: slot_idx as u32, ..g };
                let actions = sub.child_actions.get(child.index as usize);
                if let Some(act) = actions {
                    exec_stmts(&act.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
                }
                let child_warp = compose_child_warp(
                    prog,
                    &node.warp,
                    slot,
                    child,
                    actions,
                    &child_slots,
                    uniforms,
                    &mut scratch.locals,
                    &cg,
                    None,
                );
                queue.push_back(Node {
                    tile_id: child.tile_id,
                    warp: child_warp,
                    slots: child_slots,
                    depth: node.depth + 1,
                    rel_depth: node.rel_depth + 1,
                    skip_child: None,
                });
            }
        } else {
            emit_node(&mut out, &mut scratch, node.rel_depth < max_depth && tile.rule.is_none());
        }
    }

    out
}

// ── Option A: Exact Per-Pixel Inverse Reference Evaluator (Zero-Gap Ground Truth Oracle) ──

/// Signed exterior distance from point `pt` to polygon `poly` (returns `0.0` if inside,
/// else Euclidean distance to the nearest boundary edge).
fn poly_exterior_dist(poly: &[[f64; 2]], pt: [f64; 2]) -> f64 {
    if point_in_polygon(pt, poly) {
        return 0.0;
    }
    let n = poly.len();
    let mut best_sq = f64::INFINITY;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let abx = b[0] - a[0];
        let aby = b[1] - a[1];
        let len_sq = abx * abx + aby * aby;
        let t = if len_sq > 1e-18 {
            (((pt[0] - a[0]) * abx + (pt[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = a[0] + t * abx;
        let py = a[1] + t * aby;
        let dx = pt[0] - px;
        let dy = pt[1] - py;
        best_sq = best_sq.min(dx * dx + dy * dy);
    }
    best_sq.sqrt()
}

fn canonical_bounds(poly: &[[f64; 2]]) -> [f64; 4] {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for &[x, y] in poly {
        b[0] = b[0].min(x);
        b[1] = b[1].min(y);
        b[2] = b[2].max(x);
        b[3] = b[3].max(y);
    }
    if b[0].is_finite() { b } else { [0.0, 0.0, 1.0, 1.0] }
}

/// Option A (Exact Per-Pixel Inverse Reference Evaluator):
///
/// Evaluates the exact `.frac` color at `world_pt` in `f64` precision by inverting the outer
/// warp and descending directly through the exact child partition/curve/interior-warp tree
/// (including arbitrary-depth infinite `peel` shifts) with ZERO mesh tessellation and ZERO
/// texture quantization.
///
/// Returns `Some([r, g, b, a])` for any point inside the root domain, or `None` outside.
pub fn evaluate_pixel_exact(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    world_pt: [f64; 2],
    scratch: &mut EvalScratch,
) -> Option<[f64; 4]> {
    // Universal containing-shape clip: Type-2 chart warps NEVER distort the containing tile ∂T!
    if let Some(clip) = prog.root_clip_shape(uniforms) {
        if !clip.contains(world_pt) {
            return None;
        }
    }
    let root_tile = &prog.tiles[prog.root_tile as usize];
    let root_warp = build_root_warp(prog, uniforms);
    let is_chart = eval_root_warp_op(prog, uniforms).map_or(false, |op| op.is_chart_warp());
    let root_bounds = if is_chart {
        [0.0, 0.0, 1.0, 1.0]
    } else {
        canonical_bounds(&root_tile.canonical)
    };
    let (root_local, inside_warp) = root_warp.invert_exact(world_pt, root_bounds)?;
    if !inside_warp {
        return None;
    }
    if root_tile.peel_shifts.is_empty() {
        if is_chart {
            // In chart coordinates Ω, the fundamental cell is [0, 1] × [0, 1]
            if root_local[0] < -1e-5 || root_local[0] > 1.0 + 1e-5 || root_local[1] < -1e-5 || root_local[1] > 1.0 + 1e-5 {
                return None;
            }
        } else if poly_exterior_dist(&root_tile.canonical, root_local) > 1e-5 {
            return None;
        }
    }
    let slots = prog.initial_slots.clone();
    descend_pixel_exact(
        prog,
        uniforms,
        cfg,
        prog.root_tile,
        &root_warp,
        root_local,
        &slots,
        0,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn descend_pixel_exact(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    tile_id: TileId,
    world_warp: &WarpChain,
    local_pt: [f64; 2],
    slots: &[SlotVal],
    depth: u32,
    scratch: &mut EvalScratch,
) -> Option<[f64; 4]> {
    let tile = &prog.tiles[tile_id as usize];
    let scale = compute_scale_warp(tile, world_warp);
    let g = build_geom_warp(prog, tile, world_warp, depth, scale);

    let cutoff_size = cfg.min_size.map(|_| compute_cutoff_size_warp(tile, world_warp, cfg.size_metric));
    let should_stop = depth >= cfg.max_depth
        || cfg.min_size.zip(cutoff_size).map_or(false, |(ms, sz)| sz < ms);

    let sub_opt = if should_stop {
        None
    } else {
        tile.rule
            .as_ref()
            .and_then(|rule| find_sub(rule, slots, uniforms, &mut scratch.locals, &g))
    };

    let Some(sub) = sub_opt else {
        let leaf_g = GeomInputs { local: local_pt, ..g };
        return Some(eval_shade_cpu(&prog.shade, slots, uniforms, &mut scratch.locals, &leaf_g));
    };

    let mut parent_slots = slots.to_vec();
    exec_stmts(&sub.tile_stmts, &mut parent_slots, uniforms, &mut scratch.locals, &g);

    let part = &prog.partitions[sub.partition_id as usize];
    let slot_perm = resolve_slot_order(prog, part, sub, &parent_slots, uniforms, &mut scratch.locals, &g);

    let parent_dist = poly_exterior_dist(effective_domain_poly(tile, world_warp), local_pt);
    let mut best_finite: Option<(f64, TileId, WarpChain, [f64; 2], Vec<SlotVal>)> = None;
    let mut best_peel: Option<(f64, TileId, WarpChain, [f64; 2], Vec<SlotVal>)> = None;

    for (slot_idx, slot) in part.children.iter().enumerate() {
        let canon_idx = slot_perm.as_ref().map_or(slot_idx, |sp| sp.get(slot_idx));
        let child = &part.children[canon_idx];
        let mut child_slots = parent_slots.clone();
        let cg = GeomInputs { child_index: slot_idx as u32, ..g };
        let actions = sub.child_actions.get(child.index as usize);
        if let Some(act) = actions {
            exec_stmts(&act.stmts, &mut child_slots, uniforms, &mut scratch.locals, &cg);
        }

        // Local warp from child canonical -> parent canonical
        let local_child_warp = compose_child_warp(
            prog,
            &WarpChain::identity(),
            slot,
            child,
            actions,
            &child_slots,
            uniforms,
            &mut scratch.locals,
            &cg,
            None,
        );
        let child_tile = &prog.tiles[child.tile_id as usize];
        let child_dom = effective_domain_poly(child_tile, &local_child_warp);
        let c_bounds = canonical_bounds(child_dom);
        let Some((cand_local, _)) = local_child_warp.invert_exact(local_pt, c_bounds) else {
            continue;
        };

        let d = poly_exterior_dist(child_dom, cand_local);
        if child.is_peel {
            // Accept peel shift when it strictly moves `local_pt` closer to `child_tile.canonical`
            if d + 1e-9 < parent_dist || (d == 0.0 && parent_dist > 1e-9) {
                let child_world = world_warp.compose_chain(&local_child_warp);
                if best_peel.as_ref().map_or(true, |b| d < b.0) {
                    best_peel = Some((d, child.tile_id, child_world, cand_local, child_slots));
                }
            }
        } else {
            // Forward-verify residual so non-injective Newton seeds outside the child don't false-match
            let fwd = local_child_warp.eval(cand_local);
            let fwd_err = geom::dist(fwd, local_pt);
            let c_span = (c_bounds[2] - c_bounds[0]).max(c_bounds[3] - c_bounds[1]).max(1e-4);
            if fwd_err < c_span * 1e-2 {
                if d == 0.0 {
                    let child_world = world_warp.compose_chain(&local_child_warp);
                    return descend_pixel_exact(
                        prog,
                        uniforms,
                        cfg,
                        child.tile_id,
                        &child_world,
                        cand_local,
                        &child_slots,
                        depth + 1,
                        scratch,
                    );
                }
                if best_finite.as_ref().map_or(true, |b| d < b.0) {
                    let child_world = world_warp.compose_chain(&local_child_warp);
                    best_finite = Some((d, child.tile_id, child_world, cand_local, child_slots));
                }
            }
        }
    }

    // Prefer peel if point is outside the finite cell and peel brings it strictly closer,
    // else pick nearest finite child within boundary seam tolerance (zero seam misses!).
    if let Some((_, cid, cw, cl, cslots)) = best_peel {
        if best_finite.as_ref().map_or(true, |bf| bf.0 > 1e-4) {
            return descend_pixel_exact(prog, uniforms, cfg, cid, &cw, cl, &cslots, depth + 1, scratch);
        }
    }
    if let Some((d, cid, cw, cl, cslots)) = best_finite {
        if d < 0.05 {
            return descend_pixel_exact(prog, uniforms, cfg, cid, &cw, cl, &cslots, depth + 1, scratch);
        }
    }

    // Fallback: shade parent if a degenerate boundary point escaped every child
    let leaf_g = GeomInputs { local: local_pt, ..g };
    Some(eval_shade_cpu(&prog.shade, slots, uniforms, &mut scratch.locals, &leaf_g))
}

/// Render an exact Option A reference RGBA8 image (`width × height`) over `world_bounds`
/// `[min_x, min_y, max_x, max_y]`.
///
/// Pixels outside the fractal domain receive `[0, 0, 0, 0]` (sentinel alpha = 0); every pixel
/// inside receives `[r, g, b, 255]` evaluated directly in `f64`.
pub fn render_reference_option_a_rgba(
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &FastEvalConfig,
    world_bounds: [f64; 4],
    width: u32,
    height: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; (width as usize) * (height as usize) * 4];
    let mut scratch = EvalScratch::new(prog.local_count);
    let [min_x, min_y, max_x, max_y] = world_bounds;
    let bw = max_x - min_x;
    let bh = max_y - min_y;
    for py in 0..height {
        // Match GPU top-down image coordinates (py = 0 is top = max_y)
        let wy = max_y - ((py as f64 + 0.5) / height as f64) * bh;
        for px in 0..width {
            let wx = min_x + ((px as f64 + 0.5) / width as f64) * bw;
            if let Some(rgba) = evaluate_pixel_exact(prog, uniforms, cfg, [wx, wy], &mut scratch) {
                let idx = ((py as usize) * (width as usize) + (px as usize)) * 4;
                out[idx] = (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[idx + 1] = (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[idx + 2] = (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[idx + 3] = (rgba[3].clamp(0.0, 1.0) * 255.0).round().max(1.0) as u8;
            }
        }
    }
    out
}
