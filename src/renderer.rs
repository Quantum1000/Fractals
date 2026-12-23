//! `wgpu` instanced renderer for `frac_lang::compiler::CompiledProgram`.
//!
//! Compatible with native (Vulkan/Metal/DX12), WebGPU, and WebGL2 fallback:
//! - Standard instanced vertex/fragment shaders (no compute shaders required)
//! - 16-byte std140-aligned `FrameUniforms` (`view_xform` + `px_info` + `params`)
//! - `cull_mode: None` so reflected/mirrored tiles (`det < 0`) render cleanly
//! - Zero CPU re-evaluation when panning, zooming, or tweaking `GpuOnly` params

use std::sync::Arc;
use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu;
use wgpu::util::DeviceExt;

use frac_lang::api::{
    eval_root_warp_op, CompiledProgram, EvalViewport, FastEvalConfig, RenderBatches, SizeMetric,
    SlotVal, TileInstance, WarpOp, WarpedVertex,
};
#[cfg(not(target_arch = "wasm32"))]
use frac_lang::api::{evaluate_task_streaming, expand_seed_tasks, EvalScratch};
#[cfg(target_arch = "wasm32")]
use frac_lang::api::IncrementalEvaluator;

/// Outward pixel-space dilation (in physical pixels) applied to each tile edge
/// in the vertex shader to close floating-point hairline cracks and T-junctions.
pub const DEFAULT_DILATE_PX: f32 = 0.35;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuVertex {
    local_pos: [f32; 2],
    prev_pos: [f32; 2],
    next_pos: [f32; 2],
}

/// Byte stride of a compact GPU instance for `used_channel_vec4s` (`0..=4`):
/// `xform0 (12 B) + xform1 (12 B) + used_channel_vec4s * 16 B` = 24 / 40 / 56 / 72 / 88 bytes.
#[inline]
pub fn instance_stride_bytes(used_channel_vec4s: usize) -> usize {
    24 + 16 * used_channel_vec4s.min(4)
}

/// Pack `instances` into tight `6 + 4 * used_channel_vec4s` f32s per instance using `scratch`.
fn pack_instances_compact<'a>(
    instances: &[TileInstance],
    used_channel_vec4s: usize,
    scratch: &'a mut Vec<f32>,
) -> &'a [u8] {
    let ch_vec4s = used_channel_vec4s.min(4);
    let ch_floats = ch_vec4s * 4;
    let floats_per_inst = 6 + ch_floats;
    scratch.clear();
    scratch.reserve(instances.len() * floats_per_inst);
    for inst in instances {
        scratch.extend_from_slice(&inst.xform0);
        scratch.extend_from_slice(&inst.xform1);
        if ch_floats > 0 {
            scratch.extend_from_slice(&inst.channels[..ch_floats]);
        }
    }
    bytemuck::cast_slice(scratch.as_slice())
}

/// Byte stride of a compact GPU warped vertex for `used_channel_vec4s` (`0..=4`):
/// `world_pos (8 B) + local_uv (8 B) + outward_dir (8 B) + used_channel_vec4s * 16 B` = 24 / 40 / 56 / 72 / 88 bytes.
#[inline]
pub fn warped_vertex_stride_bytes(used_channel_vec4s: usize) -> usize {
    24 + 16 * used_channel_vec4s.min(4)
}

/// Pack `verts` into tight `6 + 4 * used_channel_vec4s` f32s per vertex using `scratch`.
fn pack_warped_vertices_compact<'a>(
    verts: &[WarpedVertex],
    used_channel_vec4s: usize,
    scratch: &'a mut Vec<f32>,
) -> &'a [u8] {
    let ch_vec4s = used_channel_vec4s.min(4);
    let ch_floats = ch_vec4s * 4;
    let floats_per_v = 6 + ch_floats;
    scratch.clear();
    scratch.reserve(verts.len() * floats_per_v);
    for v in verts {
        scratch.extend_from_slice(&v.world_pos);
        scratch.extend_from_slice(&v.local_uv);
        scratch.extend_from_slice(&v.outward_dir);
        if ch_floats > 0 {
            scratch.extend_from_slice(&v.channels[..ch_floats]);
        }
    }
    bytemuck::cast_slice(scratch.as_slice())
}

struct InstanceChunk {
    buf: wgpu::Buffer,
    capacity: usize,
    count: u32,
}

struct TileGpuMesh {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    chunks: Vec<InstanceChunk>,
}

/// Specification for 2-pass GPU Inverse-Pullback rendering (`W_root^{-1}(world_xy) -> (u, v)`).
///
/// Pass 1 renders the fractal cleanly in flat rectilinear `(u, v)` coordinates into a high-res
/// GPU texture (`pullback_tex`); Pass 2 evaluates the exact analytical inverse warp per pixel
/// with 4-tap RGSS supersampling and universal containing-shape clipping (`inside_clip`).
#[derive(Clone, Debug, PartialEq)]
pub struct PullbackSpec {
    /// 1 = LogPolar (universally clipped to any tile shape), 3 = PerimeterSpiral (square), 4 = Polar, 5 = Bipolar
    pub mode: u32,
    pub params0: [f32; 4],
    pub params1: [f32; 4],
    /// Rectilinear `(u, v)` bounds rendered into `pullback_tex`: `[u_min, v_min, u_max, v_max]`.
    pub uv_bounds: [f32; 4],
    /// `[u_dom_min, u_dom_max, wrap_v (1.0 if periodic [0,1]), clamp_u_hi (1.0 if infinite peel)]`.
    pub domain_info: [f32; 4],
    /// Optional split point `u_split` between outer high-density Band 0 (`[u_min, u_split]`)
    /// and inner Band 1 (`[u_split, u_max]`) in the 4096×4096 pullback texture.
    pub band_split_u: Option<f32>,
    /// Universal containing-shape clip `∂T`: `[vert_count, is_circle, circle_cx, circle_cy]`.
    pub clip_info: [f32; 4],
    /// `[circle_r, clip_enabled (1.0 if active), 0.0, 0.0]`.
    pub clip_extra: [f32; 4],
    /// Up to 64 boundary vertices packed 2 per `vec4<f32>` (`(x0, y0, x1, y1)`).
    pub clip_verts: [[f32; 4]; 32],
}

impl PullbackSpec {
    /// Inspect `prog` and `uniforms` to build an exact GPU Inverse-Pullback spec covering
    /// `visible_world` (`[min_x, min_y, max_x, max_y]`) at `ppw` pixels/world, if supported.
    pub fn from_program(
        prog: &CompiledProgram,
        uniforms: &[SlotVal],
        visible_world: [f64; 4],
        ppw: f64,
    ) -> Option<Self> {
        let root_tile = &prog.tiles[prog.root_tile as usize];
        if root_tile.warp.is_some() {
            return None;
        }
        let op = eval_root_warp_op(prog, uniforms)?;
        let has_pos_peel = root_tile.peel_shifts.iter().any(|&[du, _]| du > 0.25);
        let has_neg_peel = root_tile.peel_shifts.iter().any(|&[du, _]| du < -0.25);

        let (mode, params0, params1, domain_info, growth_abs, center_pt, is_periodic_v) = match op {
            WarpOp::LogPolar {
                turns,
                growth,
                strip_angle,
                radial_offset,
                angle_offset,
                origin,
            } => {
                if growth.abs() < 1e-6 || strip_angle.abs() < 1e-6 {
                    return None;
                }
                let inward_pos = growth < 0.0;
                let infinite_inward = if inward_pos { has_pos_peel } else { has_neg_peel };
                let (u_dom_min, u_dom_max, clamp_hi) = if inward_pos {
                    (0.0_f32, 1.0_f32, if infinite_inward { 1.0_f32 } else { 0.0_f32 })
                } else {
                    (if infinite_inward { -1e6_f32 } else { 0.0_f32 }, 1.0_f32, 0.0_f32)
                };
                let periodic = (strip_angle.abs() - std::f64::consts::TAU).abs() < 1e-3;
                (
                    1u32,
                    [turns as f32, growth as f32, angle_offset as f32, radial_offset as f32],
                    [origin[0] as f32, origin[1] as f32, strip_angle as f32, 0.0],
                    [u_dom_min, u_dom_max, if periodic { 1.0 } else { 0.0 }, clamp_hi],
                    growth.abs(),
                    Some(origin),
                    periodic,
                )
            }
            WarpOp::PerimeterSpiral {
                ref edges,
                center,
                mean_radius,
                turns,
                growth,
                core_roundness,
                angle_offset,
                ..
            } => {
                // Fast exact square inverse when perimeter is the standard axis-aligned 4-edge square
                if edges.len() != 4 || !edges.iter().all(|e| e.is_straight()) {
                    return None;
                }
                let mut min_x = f64::INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for e in edges {
                    let a = e.start();
                    min_x = min_x.min(a[0]);
                    min_y = min_y.min(a[1]);
                    max_x = max_x.max(a[0]);
                    max_y = max_y.max(a[1]);
                }
                let hx = 0.5 * (max_x - min_x);
                let hy = 0.5 * (max_y - min_y);
                if (hx - hy).abs() > 1e-4
                    || hx < 1e-4
                    || (center[0] - 0.5 * (min_x + max_x)).abs() > 1e-4
                    || (center[1] - 0.5 * (min_y + max_y)).abs() > 1e-4
                {
                    return None;
                }
                let g = growth.abs().max(0.05);
                let clamp_hi = if has_pos_peel { 1.0_f32 } else { 0.0_f32 };
                (
                    3u32,
                    [turns as f32, g as f32, angle_offset as f32, core_roundness as f32],
                    [center[0] as f32, center[1] as f32, hx as f32, mean_radius as f32],
                    [0.0, 1.0, 1.0, clamp_hi],
                    g,
                    Some(center),
                    true,
                )
            }
            WarpOp::Polar { r0, r1, a0, a1, origin } => {
                if (r1 - r0).abs() < 1e-6 || (a1 - a0).abs() < 1e-6 {
                    return None;
                }
                let periodic = ((a1 - a0).abs() - std::f64::consts::TAU).abs() < 1e-3;
                (
                    4u32,
                    [r0 as f32, r1 as f32, a0 as f32, a1 as f32],
                    [origin[0] as f32, origin[1] as f32, 0.0, 0.0],
                    [0.0, 1.0, if periodic { 1.0 } else { 0.0 }, 0.0],
                    1.0,
                    Some(origin),
                    periodic,
                )
            }
            WarpOp::Bipolar { focus, scale_u, scale_v, twist, origin } => {
                if focus.abs() < 1e-6 || scale_u.abs() < 1e-6 || scale_v.abs() < 1e-6 {
                    return None;
                }
                let u_lo = if has_neg_peel { -6.0_f32 } else { 0.0_f32 };
                let u_hi = if has_pos_peel { 7.0_f32 } else { 1.0_f32 };
                (
                    5u32,
                    [focus as f32, scale_u as f32, scale_v as f32, twist as f32],
                    [origin[0] as f32, origin[1] as f32, 0.0, 0.0],
                    [u_lo, u_hi, 0.0, 0.0],
                    1.0,
                    None,
                    false,
                )
            }
            _ => return None,
        };

        // Compute tight rectilinear (u, v) bounds to render into Pass 1's texture!
        let (u_min, u_max, v_min, v_max) = match mode {
            1 | 3 => {
                let c = center_pt.unwrap_or([0.0, 0.0]);
                let [vx0, vy0, vx1, vy1] = visible_world;
                let center_in_view = c[0] >= vx0 && c[0] <= vx1 && c[1] >= vy0 && c[1] <= vy1;
                // Find min & max distance from center across the visible world rectangle
                let mut r_min = if center_in_view { 0.0_f64 } else { f64::INFINITY };
                let mut r_max = 0.0_f64;
                let corners = [[vx0, vy0], [vx1, vy0], [vx1, vy1], [vx0, vy1]];
                for &[x, y] in &corners {
                    let d = ((x - c[0]).powi(2) + (y - c[1]).powi(2)).sqrt();
                    r_max = r_max.max(d);
                    r_min = r_min.min(d);
                }
                // Closest point on visible rect to center
                let clx = c[0].clamp(vx0, vx1);
                let cly = c[1].clamp(vy0, vy1);
                r_min = r_min.min(((clx - c[0]).powi(2) + (cly - c[1]).powi(2)).sqrt());

                let r_outer = match mode {
                    3 => (params1[2] as f64) * std::f64::consts::SQRT_2,
                    _ => {
                        if params0[1] < 0.0 {
                            (params0[3] as f64).exp()
                        } else {
                            ((params0[3] + params0[1]) as f64).exp()
                        }
                    }
                };
                let r_pixel_floor = (0.45 / ppw.max(1.0)).max(1e-5);
                let eff_r_min = r_min.max(r_pixel_floor);
                let eff_r_max = r_max.min(r_outer).max(eff_r_min * 1.05);

                let (mut u0, mut u1) = if mode == 1 && params0[1] > 0.0 {
                    // Outward +u LogPolar
                    let ro = params0[3] as f64;
                    let g = params0[1] as f64;
                    ((eff_r_min.ln() - ro) / g, (eff_r_max.ln() - ro) / g)
                } else {
                    // Inward +u spiral (u = 0 at r_outer, u -> +inf at center)
                    let u_outer = (-(eff_r_max / r_outer).ln() / growth_abs).max(0.0);
                    let u_inner = (-(eff_r_min / r_outer).ln() / growth_abs).max(u_outer + 0.25);
                    (u_outer, u_inner)
                };

                if domain_info[3] > 0.5 {
                    // Infinite inward peel: cap span cleanly while reaching sub-pixel center
                    u0 = (u0 - 0.1).max(0.0);
                    u1 = (u1 + 0.5).min(u0 + 18.0).max(u0 + 1.0);
                } else {
                    u0 = u0.max(domain_info[0] as f64).min(domain_info[1] as f64 - 0.05);
                    u1 = u1.min(domain_info[1] as f64).max(u0 + 0.05);
                }
                (u0 as f32, u1 as f32, 0.0_f32, 1.0_f32)
            }
            4 => (0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32),
            5 => (domain_info[0], domain_info[1], 0.0_f32, 1.0_f32),
            _ => (0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32),
        };

        let mut dom = domain_info;
        if !is_periodic_v {
            dom[2] = 0.0;
        }
        // Enable 2-band screen-density-matched radial packing for exponential spirals spanning > 2.2 u-units:
        // Band 0 (left 2048px) holds the outer high-area rings at >1.5x 1080p native density;
        // Band 1 (right 2048px) holds all inner rings down to exact center!
        let band_split_u = if (mode == 1 || mode == 3) && (u_max - u_min) > 2.2 {
            let b0_span = (1.5 / growth_abs.max(0.4)).clamp(0.9, ((u_max - u_min) as f64) * 0.45);
            Some(u_min + b0_span as f32)
        } else {
            None
        };
        // Pack universal containing-shape clip `∂T` (circle or up to 64-vertex polygon loop)
        let mut clip_info = [0.0f32; 4];
        let mut clip_extra = [0.0f32; 4];
        let mut clip_verts = [[0.0f32; 4]; 32];
        if let Some(clip) = prog.root_clip_shape(uniforms) {
            match clip {
                frac_lang::api::ClipShape::Circle { center, radius } => {
                    clip_info = [0.0, 1.0, center[0] as f32, center[1] as f32];
                    clip_extra = [radius as f32, 1.0, 0.0, 0.0];
                }
                frac_lang::api::ClipShape::Polygon(poly) => {
                    let pts: Vec<[f64; 2]> = if poly.len() <= 64 {
                        poly
                    } else {
                        frac_lang::api::ClipShape::Polygon(poly).sample_boundary(64)
                    };
                    let n = pts.len().min(64);
                    clip_info = [n as f32, 0.0, 0.0, 0.0];
                    clip_extra = [0.0, 1.0, 0.0, 0.0];
                    for i in 0..n {
                        let slot = i / 2;
                        if i % 2 == 0 {
                            clip_verts[slot][0] = pts[i][0] as f32;
                            clip_verts[slot][1] = pts[i][1] as f32;
                        } else {
                            clip_verts[slot][2] = pts[i][0] as f32;
                            clip_verts[slot][3] = pts[i][1] as f32;
                        }
                    }
                }
            }
        }

        Some(Self {
            mode,
            params0,
            params1,
            uv_bounds: [u_min, v_min, u_max, v_max],
            domain_info: dom,
            band_split_u,
            clip_info,
            clip_extra,
            clip_verts,
        })
    }

    /// Build the GPU `band_info` vec4 (`[u_split, margin_tx, 0.0, enabled]`) for `tex_size`.
    pub fn gpu_band_info(&self, tex_size: u32) -> [f32; 4] {
        if let Some(u_split) = self.band_split_u {
            let margin_tx = 4.0 / (tex_size.max(64) as f32);
            [u_split, margin_tx, 0.0, 1.0]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        }
    }

    /// Rectilinear `(u, v)` `EvalViewport` corresponding to `self.uv_bounds` (with small safety margin).
    pub fn eval_viewport(&self) -> EvalViewport {
        let pad_u = ((self.uv_bounds[2] - self.uv_bounds[0]) as f64) * 0.02 + 0.02;
        let pad_v = ((self.uv_bounds[3] - self.uv_bounds[1]) as f64) * 0.02 + 0.02;
        EvalViewport {
            min_x: self.uv_bounds[0] as f64 - pad_u,
            min_y: self.uv_bounds[1] as f64 - pad_v,
            max_x: self.uv_bounds[2] as f64 + pad_u,
            max_y: self.uv_bounds[3] as f64 + pad_v,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PullbackUniforms {
    view_xform: [f32; 4],
    px_info: [f32; 4],
    params0: [f32; 4],
    params1: [f32; 4],
    uv_bounds: [f32; 4],
    domain_info: [f32; 4],
    band_info: [f32; 4],
    clip_info: [f32; 4],
    clip_extra: [f32; 4],
    clip_verts: [[f32; 4]; 32],
}

const PULLBACK_WGSL: &str = r#"
struct PullbackUniforms {
    view_xform: vec4<f32>,
    px_info: vec4<f32>,
    params0: vec4<f32>,
    params1: vec4<f32>,
    uv_bounds: vec4<f32>,
    domain_info: vec4<f32>,
    band_info: vec4<f32>,
    clip_info: vec4<f32>,
    clip_extra: vec4<f32>,
    clip_verts: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var<uniform> pb: PullbackUniforms;
@group(0) @binding(1) var pb_tex: texture_2d<f32>;
@group(0) @binding(2) var pb_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var verts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = verts[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

const TAU: f32 = 6.28318530718;
const SQRT_2: f32 = 1.41421356237;

fn invert_root(p: vec2<f32>) -> vec3<f32> {
    let mode = i32(pb.px_info.z + 0.5);
    if (mode == 1) {
        // LogPolar
        let turns = pb.params0.x;
        let growth = pb.params0.y;
        let angle_offset = pb.params0.z;
        let radial_offset = pb.params0.w;
        let d = p - pb.params1.xy;
        let strip_angle = pb.params1.z;
        let r = max(length(d), 1e-6);
        let u = (log(r) - radial_offset) / growth;
        let ang = atan2(d.y, d.x);
        let v_raw = (ang - angle_offset - TAU * turns * u) / strip_angle;
        let v = v_raw - floor(v_raw);
        let ok = u >= pb.domain_info.x && (pb.domain_info.w > 0.5 || u <= pb.domain_info.y);
        return vec3<f32>(u, v, select(0.0, 1.0, ok));
    } else if (mode == 3) {
        // PerimeterSpiral on axis-aligned square [cx±h] x [cy±h]
        let turns = pb.params0.x;
        let growth = pb.params0.y;
        let angle_offset = pb.params0.z;
        let cr = pb.params0.w;
        let d = p - pb.params1.xy;
        let h = pb.params1.z;
        let mean_r = pb.params1.w;
        let ax = abs(d.x);
        let ay = abs(d.y);
        let in_sq = ax <= h && ay <= h;
        let r = max(length(d), 1e-6);
        let m = max(max(ax, ay), 1e-6);
        let r_perim = r * (h / m);
        let a = cr * (r_perim - mean_r);
        let b = r_perim * (1.0 - cr) + mean_r * cr;
        var s = r / max(b, 1e-6);
        if (abs(a) > 1e-5) {
            s = (-b + sqrt(max(b * b + 4.0 * a * r, 0.0))) / (2.0 * a);
        }
        let u = -log(max(s, 1e-6)) / growth;
        let q = d * (h / m);
        var v_perim = 0.0;
        let inv8h = 1.0 / (8.0 * h);
        if (ay >= ax && q.y < 0.0) {
            v_perim = (q.x + h) * inv8h;
        } else if (ax >= ay && q.x > 0.0) {
            v_perim = 0.25 + (q.y + h) * inv8h;
        } else if (ay >= ax && q.y >= 0.0) {
            v_perim = 0.5 + (h - q.x) * inv8h;
        } else {
            v_perim = 0.75 + (h - q.y) * inv8h;
        }
        let v_raw = v_perim - turns * u - angle_offset / TAU;
        let v = v_raw - floor(v_raw);
        let ok = in_sq && u >= pb.domain_info.x && (pb.domain_info.w > 0.5 || u <= pb.domain_info.y);
        return vec3<f32>(u, v, select(0.0, 1.0, ok));
    } else if (mode == 4) {
        // Polar
        let r0 = pb.params0.x;
        let r1 = pb.params0.y;
        let a0 = pb.params0.z;
        let a1 = pb.params0.w;
        let d = p - pb.params1.xy;
        let r = length(d);
        let u = (r - r0) / (r1 - r0);
        let ang = atan2(d.y, d.x);
        var da = ang - a0;
        da = da - floor(da / TAU) * TAU;
        let v = da / (a1 - a0);
        let ok = u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0;
        return vec3<f32>(u, v, select(0.0, 1.0, ok));
    } else {
        // Bipolar: w = atanh((p - origin) / focus) * exp(-i * twist)
        let focus = pb.params0.x;
        let su = pb.params0.y;
        let sv = pb.params0.z;
        let twist = pb.params0.w;
        let z = (p - pb.params1.xy) / focus;
        let num = vec2<f32>(1.0 + z.x, z.y);
        let den = vec2<f32>(1.0 - z.x, -z.y);
        let d2 = max(den.x * den.x + den.y * den.y, 1e-12);
        let q = vec2<f32>((num.x * den.x + num.y * den.y) / d2, (num.y * den.x - num.x * den.y) / d2);
        let w = vec2<f32>(0.5 * log(max(length(q), 1e-6)), 0.5 * atan2(q.y, q.x));
        let ct = cos(-twist);
        let st = sin(-twist);
        let du = w.x * ct - w.y * st;
        let dv = w.x * st + w.y * ct;
        let u = du / su + 0.5;
        let v = dv / sv + 0.5;
        let ok = u >= pb.domain_info.x && u <= pb.domain_info.y && v >= 0.0 && v <= 1.0;
        return vec3<f32>(u, v, select(0.0, 1.0, ok));
    }
}

fn get_clip_vert(idx: u32) -> vec2<f32> {
    let slot = pb.clip_verts[idx >> 1u];
    if ((idx & 1u) == 0u) {
        return slot.xy;
    }
    return slot.zw;
}

fn inside_clip(p: vec2<f32>) -> bool {
    if (pb.clip_extra.y < 0.5) {
        return true;
    }
    if (pb.clip_info.y > 0.5) {
        return length(p - pb.clip_info.zw) <= pb.clip_extra.x + 1e-6;
    }
    let n = u32(pb.clip_info.x + 0.5);
    if (n < 3u) {
        return true;
    }
    var inside = false;
    var j = n - 1u;
    for (var i = 0u; i < n; i = i + 1u) {
        let vi = get_clip_vert(i);
        let vj = get_clip_vert(j);
        let cond = (vi.y > p.y) != (vj.y > p.y);
        if (cond) {
            let x_int = (vj.x - vi.x) * (p.y - vi.y) / (vj.y - vi.y) + vi.x;
            if (p.x < x_int) {
                inside = !inside;
            }
        }
        j = i;
    }
    return inside;
}

fn sample_one(ndc_pt: vec2<f32>) -> vec4<f32> {
    let world = (ndc_pt - pb.view_xform.zw) / pb.view_xform.xy;
    if (!inside_clip(world)) {
        let bg_a = select(1.0, 0.0, pb.px_info.w > 0.5);
        return vec4<f32>(0.0, 0.0, 0.0, bg_a);
    }
    let res = invert_root(world);
    if (res.z < 0.5) {
        let bg_a = select(1.0, 0.0, pb.px_info.w > 0.5);
        return vec4<f32>(0.0, 0.0, 0.0, bg_a);
    }
    let u_span = max(pb.uv_bounds.z - pb.uv_bounds.x, 1e-6);
    let v_span = max(pb.uv_bounds.w - pb.uv_bounds.y, 1e-6);
    var tx: f32;
    if (pb.band_info.w > 0.5) {
        let u_split = pb.band_info.x;
        let margin = pb.band_info.y;
        let half_usable = 0.5 - 2.0 * margin;
        if (res.x <= u_split) {
            let f = clamp((res.x - pb.uv_bounds.x) / max(u_split - pb.uv_bounds.x, 1e-6), 0.0, 1.0);
            tx = margin + f * half_usable;
        } else {
            let f = clamp((res.x - u_split) / max(pb.uv_bounds.z - u_split, 1e-6), 0.0, 1.0);
            tx = 0.5 + margin + f * half_usable;
        }
    } else {
        tx = clamp((res.x - pb.uv_bounds.x) / u_span, 0.0, 1.0);
    }
    let ty = (res.y - pb.uv_bounds.y) / v_span;
    let ty_final = select(clamp(ty, 0.0, 1.0), ty, pb.domain_info.z > 0.5);
    return textureSampleLevel(pb_tex, pb_samp, vec2<f32>(tx, ty_final), 0.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (pb.px_info.w > 0.5) {
        // Strict 1-tap unfiltered audit mode: never masks 1px cracks!
        return sample_one(in.ndc);
    }
    // 4-tap Rotated Grid Supersampling (RGSS) for razor-sharp, gap-free curves & corners
    let px_ndc = 2.0 / max(pb.px_info.xy, vec2<f32>(1.0, 1.0));
    let c0 = sample_one(in.ndc + vec2<f32>( 0.375,  0.125) * px_ndc);
    let c1 = sample_one(in.ndc + vec2<f32>(-0.125,  0.375) * px_ndc);
    let c2 = sample_one(in.ndc + vec2<f32>(-0.375, -0.125) * px_ndc);
    let c3 = sample_one(in.ndc + vec2<f32>( 0.125, -0.375) * px_ndc);
    return 0.25 * (c0 + c1 + c2 + c3);
}
"#;

struct PullbackGpuState {
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    tex_size: u32,
    tex: wgpu::Texture,
    tex_view: wgpu::TextureView,
    bg_repeat_v: wgpu::BindGroup,
    bg_clamp_v: wgpu::BindGroup,
    bg_repeat_v_nearest: wgpu::BindGroup,
    bg_clamp_v_nearest: wgpu::BindGroup,
    /// Cache key for Pass 1 so pan/zoom within the same `(u, v)` window skips Pass 1!
    cached_program_id: u64,
    cached_batches_id: u64,
    cached_uv_bounds: [f32; 4],
    cached_gpu_params: Vec<[f32; 4]>,
}

struct WarpedMeshChunk {
    vb: wgpu::Buffer,
    vb_cap: usize,
    ib: wgpu::Buffer,
    ib_cap: usize,
    index_count: u32,
}

/// Persistent GPU resources stored inside `egui_wgpu::CallbackResources`.
pub struct FracGpuResources {
    target_format: wgpu::TextureFormat,
    program_id: u64,
    batches_id: u64,
    pipeline: Option<wgpu::RenderPipeline>,
    warped_pipeline: Option<wgpu::RenderPipeline>,
    bind_group: Option<wgpu::BindGroup>,
    uniform_buf: Option<wgpu::Buffer>,
    bind_group_band1: Option<wgpu::BindGroup>,
    uniform_buf_band1: Option<wgpu::Buffer>,
    param_vec4_count: usize,
    used_channel_vec4s: usize,
    tile_meshes: Vec<TileGpuMesh>,
    warped_chunks: Vec<WarpedMeshChunk>,
    pack_scratch: Vec<f32>,
    idx_scratch: Vec<u32>,
    pullback: Option<PullbackGpuState>,
    active_pullback_wrap_v: bool,
    active_use_pullback: bool,
}

impl FracGpuResources {
    pub fn new(target_format: wgpu::TextureFormat) -> Self {
        Self {
            target_format,
            program_id: 0,
            batches_id: 0,
            pipeline: None,
            warped_pipeline: None,
            bind_group: None,
            uniform_buf: None,
            bind_group_band1: None,
            uniform_buf_band1: None,
            param_vec4_count: 1,
            used_channel_vec4s: 4,
            tile_meshes: Vec::new(),
            warped_chunks: Vec::new(),
            pack_scratch: Vec::new(),
            idx_scratch: Vec::new(),
            pullback: None,
            active_pullback_wrap_v: false,
            active_use_pullback: false,
        }
    }

    fn ensure_pullback(&mut self, device: &wgpu::Device) {
        if self.pullback.is_some() {
            return;
        }
        let tex_size = device.limits().max_texture_dimension_2d.min(4096).max(1024);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("frac_pullback_tex"),
            size: wgpu::Extent3d { width: tex_size, height: tex_size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let samp_repeat_v = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("frac_pullback_samp_repeat_v"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let samp_clamp_v = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("frac_pullback_samp_clamp_v"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let samp_repeat_v_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("frac_pullback_samp_repeat_v_nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let samp_clamp_v_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("frac_pullback_samp_clamp_v_nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frac_pullback_uniforms"),
            size: std::mem::size_of::<PullbackUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frac_pullback_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bg_repeat_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frac_pullback_bg_repeat"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tex_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&samp_repeat_v) },
            ],
        });
        let bg_clamp_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frac_pullback_bg_clamp"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tex_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&samp_clamp_v) },
            ],
        });
        let bg_repeat_v_nearest = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frac_pullback_bg_repeat_nearest"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tex_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&samp_repeat_v_nearest) },
            ],
        });
        let bg_clamp_v_nearest = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frac_pullback_bg_clamp_nearest"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tex_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&samp_clamp_v_nearest) },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("frac_pullback_shader"),
            source: wgpu::ShaderSource::Wgsl(PULLBACK_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frac_pullback_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("frac_pullback_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        self.pullback = Some(PullbackGpuState {
            pipeline,
            uniform_buf,
            tex_size,
            tex,
            tex_view,
            bg_repeat_v,
            bg_clamp_v,
            bg_repeat_v_nearest,
            bg_clamp_v_nearest,
            cached_program_id: 0,
            cached_batches_id: 0,
            cached_uv_bounds: [0.0; 4],
            cached_gpu_params: Vec::new(),
        });
    }

    fn draw_pullback(&self, rpass: &mut wgpu::RenderPass<'_>) {
        self.draw_pullback_mode(rpass, false);
    }

    fn draw_pullback_mode(&self, rpass: &mut wgpu::RenderPass<'_>, nearest: bool) {
        let Some(pb) = &self.pullback else { return };
        rpass.set_pipeline(&pb.pipeline);
        let bg = match (self.active_pullback_wrap_v, nearest) {
            (true, false) => &pb.bg_repeat_v,
            (false, false) => &pb.bg_clamp_v,
            (true, true) => &pb.bg_repeat_v_nearest,
            (false, true) => &pb.bg_clamp_v_nearest,
        };
        rpass.set_bind_group(0, bg, &[]);
        rpass.draw(0..3, 0..1);
    }

    fn rebuild_program(&mut self, device: &wgpu::Device, prog: &CompiledProgram, program_id: u64) {
        self.program_id = program_id;
        self.batches_id = 0;
        self.param_vec4_count = prog.gpu_shade.param_vec4_count.max(1);
        self.used_channel_vec4s = prog.gpu_shade.used_channel_vec4s.min(4);

        let (pipeline, bind_group_layout) = build_pipeline(
            device,
            &prog.gpu_shade.wgsl,
            self.target_format,
            self.used_channel_vec4s,
        );
        let warped_pipeline = build_warped_pipeline(
            device,
            &prog.gpu_shade.warped_wgsl,
            &bind_group_layout,
            self.target_format,
            self.used_channel_vec4s,
        );

        let uniform_bytes = (2 + self.param_vec4_count) * 16;
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frac_frame_uniforms"),
            size: uniform_bytes as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frac_bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let mut tile_meshes = Vec::with_capacity(prog.tiles.len());
        for tile in &prog.tiles {
            let verts: Vec<GpuVertex> = tile.tri_vertices.iter()
                .zip(tile.tri_prev_vertices.iter())
                .zip(tile.tri_next_vertices.iter())
                .map(|((&local_pos, &prev_pos), &next_pos)| GpuVertex {
                    local_pos,
                    prev_pos,
                    next_pos,
                })
                .collect();
            let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("frac_tile_vb_{}", tile.name)),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("frac_tile_ib_{}", tile.name)),
                contents: bytemuck::cast_slice(&tile.tri_indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            tile_meshes.push(TileGpuMesh {
                vertex_buf,
                index_buf,
                index_count: tile.tri_indices.len() as u32,
                chunks: Vec::new(),
            });
        }

        let uniform_buf_band1 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frac_frame_uniforms_band1"),
            size: uniform_bytes as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_band1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frac_frame_bg_band1"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf_band1.as_entire_binding(),
            }],
        });

        self.pipeline = Some(pipeline);
        self.warped_pipeline = Some(warped_pipeline);
        self.bind_group = Some(bind_group);
        self.uniform_buf = Some(uniform_buf);
        self.bind_group_band1 = Some(bind_group_band1);
        self.uniform_buf_band1 = Some(uniform_buf_band1);
        self.tile_meshes = tile_meshes;
        for ch in &mut self.warped_chunks {
            ch.index_count = 0;
        }
    }

    fn upload_batches(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batches: &RenderBatches,
        batches_id: u64,
    ) {
        self.batches_id = batches_id;
        let max_buf_bytes = device.limits().max_buffer_size as usize;
        let inst_size = instance_stride_bytes(self.used_channel_vec4s);
        // Keep each individual GPU buffer safely within `max_buffer_size` and <= 1M instances
        // so giant batches split seamlessly across multiple chunk buffers.
        let max_per_chunk = (max_buf_bytes / inst_size).min(1_000_000).max(1);
        let ch_vec4s = self.used_channel_vec4s;

        for (mesh, list) in self.tile_meshes.iter_mut().zip(batches.by_tile.iter()) {
            let mut chunk_idx = 0usize;
            for slice in list.chunks(max_per_chunk) {
                let count = slice.len();
                let bytes = pack_instances_compact(slice, ch_vec4s, &mut self.pack_scratch);
                if chunk_idx < mesh.chunks.len() && count <= mesh.chunks[chunk_idx].capacity {
                    let ch = &mut mesh.chunks[chunk_idx];
                    queue.write_buffer(&ch.buf, 0, bytes);
                    ch.count = count as u32;
                } else {
                    let cap = count.next_power_of_two().max(64).min(max_per_chunk);
                    let byte_size = (cap * inst_size) as u64;
                    let buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("frac_instance_chunk"),
                        size: byte_size,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    queue.write_buffer(&buf, 0, bytes);
                    let new_chunk = InstanceChunk {
                        buf,
                        capacity: cap,
                        count: count as u32,
                    };
                    if chunk_idx < mesh.chunks.len() {
                        mesh.chunks[chunk_idx] = new_chunk;
                    } else {
                        mesh.chunks.push(new_chunk);
                    }
                }
                chunk_idx += 1;
            }
            // Zero out any unused trailing chunks (keeping 1 cached buffer to avoid churn, dropping extras).
            for ch in &mut mesh.chunks[chunk_idx..] {
                ch.count = 0;
            }
            if mesh.chunks.len() > chunk_idx.max(1) {
                mesh.chunks.truncate(chunk_idx.max(1));
            }
        }

        // Upload tessellated warped/curved mesh vertices & indices split into safe GPU buffer
        // chunks strictly below `device.limits().max_buffer_size` (never panicking on large curved meshes!).
        let mut chunk_idx = 0usize;
        if !batches.warped_indices.is_empty() && !batches.warped_vertices.is_empty() {
            let v_stride = warped_vertex_stride_bytes(ch_vec4s);
            let safe_bytes = max_buf_bytes.min(64 * 1024 * 1024);
            let max_verts_per_chunk = (safe_bytes / v_stride).max(4096);
            let max_indices_per_chunk = ((safe_bytes / std::mem::size_of::<u32>()) / 3 * 3).max(12288);
            let total_verts = batches.warped_vertices.len();

            let mut flush_chunk = |v_start: usize, v_end: usize, local_indices: &[u32]| {
                if local_indices.is_empty() || v_end <= v_start {
                    return;
                }
                let v_slice = &batches.warped_vertices[v_start..v_end];
                let v_count = v_slice.len();
                let i_count = local_indices.len();
                let v_bytes = pack_warped_vertices_compact(v_slice, ch_vec4s, &mut self.pack_scratch);
                let i_bytes: &[u8] = bytemuck::cast_slice(local_indices);

                if chunk_idx < self.warped_chunks.len()
                    && v_count <= self.warped_chunks[chunk_idx].vb_cap
                    && i_count <= self.warped_chunks[chunk_idx].ib_cap
                {
                    let ch = &mut self.warped_chunks[chunk_idx];
                    queue.write_buffer(&ch.vb, 0, v_bytes);
                    queue.write_buffer(&ch.ib, 0, i_bytes);
                    ch.index_count = i_count as u32;
                } else {
                    let v_cap = v_count.next_power_of_two().max(256).min(max_verts_per_chunk).max(v_count);
                    let i_cap = i_count.next_power_of_two().max(256).min(max_indices_per_chunk).max(i_count);
                    let vb = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("frac_warped_vb_chunk"),
                        size: (v_cap * v_stride) as u64,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let ib = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("frac_warped_ib_chunk"),
                        size: (i_cap * std::mem::size_of::<u32>()) as u64,
                        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    queue.write_buffer(&vb, 0, v_bytes);
                    queue.write_buffer(&ib, 0, i_bytes);
                    let new_ch = WarpedMeshChunk {
                        vb,
                        vb_cap: v_cap,
                        ib,
                        ib_cap: i_cap,
                        index_count: i_count as u32,
                    };
                    if chunk_idx < self.warped_chunks.len() {
                        self.warped_chunks[chunk_idx] = new_ch;
                    } else {
                        self.warped_chunks.push(new_ch);
                    }
                }
                chunk_idx += 1;
            };

            let mut cur_v_start = usize::MAX;
            let mut cur_v_end = 0usize;
            self.idx_scratch.clear();

            for tri in batches.warped_indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= total_verts || i1 >= total_verts || i2 >= total_verts {
                    continue;
                }
                let t_min = i0.min(i1).min(i2);
                let t_max = i0.max(i1).max(i2) + 1;
                if cur_v_start == usize::MAX {
                    cur_v_start = t_min;
                    cur_v_end = t_max;
                } else {
                    let cand_start = cur_v_start.min(t_min);
                    let cand_end = cur_v_end.max(t_max);
                    if cand_end - cand_start > max_verts_per_chunk
                        || self.idx_scratch.len() + 3 > max_indices_per_chunk
                    {
                        // Rebase accumulated indices by cur_v_start before flushing
                        let base = cur_v_start as u32;
                        for idx in &mut self.idx_scratch {
                            *idx -= base;
                        }
                        flush_chunk(cur_v_start, cur_v_end, &self.idx_scratch);
                        self.idx_scratch.clear();
                        cur_v_start = t_min;
                        cur_v_end = t_max;
                    } else {
                        cur_v_start = cand_start;
                        cur_v_end = cand_end;
                    }
                }
                self.idx_scratch.push(i0 as u32);
                self.idx_scratch.push(i1 as u32);
                self.idx_scratch.push(i2 as u32);
            }
            if !self.idx_scratch.is_empty() && cur_v_start != usize::MAX {
                let base = cur_v_start as u32;
                for idx in &mut self.idx_scratch {
                    *idx -= base;
                }
                flush_chunk(cur_v_start, cur_v_end, &self.idx_scratch);
                self.idx_scratch.clear();
            }
        }
        for ch in &mut self.warped_chunks[chunk_idx..] {
            ch.index_count = 0;
        }
        if self.warped_chunks.len() > chunk_idx.max(1) {
            self.warped_chunks.truncate(chunk_idx.max(1));
        }
    }

    fn draw_all(&self, rpass: &mut wgpu::RenderPass<'_>) {
        if let Some(bg) = &self.bind_group {
            self.draw_all_with_bg(rpass, bg);
        }
    }

    fn draw_all_with_bg(&self, rpass: &mut wgpu::RenderPass<'_>, bg: &wgpu::BindGroup) {
        let Some(pipeline) = &self.pipeline else { return };
        rpass.set_pipeline(pipeline);
        rpass.set_bind_group(0, bg, &[]);
        for mesh in &self.tile_meshes {
            if mesh.index_count == 0 {
                continue;
            }
            for chunk in &mesh.chunks {
                if chunk.count == 0 {
                    continue;
                }
                rpass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                rpass.set_vertex_buffer(1, chunk.buf.slice(..));
                rpass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..mesh.index_count, 0, 0..chunk.count);
            }
        }
        if let Some(wp) = &self.warped_pipeline {
            let mut bound = false;
            for ch in &self.warped_chunks {
                if ch.index_count == 0 {
                    continue;
                }
                if !bound {
                    rpass.set_pipeline(wp);
                    rpass.set_bind_group(0, bg, &[]);
                    bound = true;
                }
                rpass.set_vertex_buffer(0, ch.vb.slice(..));
                rpass.set_index_buffer(ch.ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..ch.index_count, 0, 0..1);
            }
        }
    }

    fn write_uniforms_to(
        &self,
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
        view_xform: [f32; 4],
        px_info: [f32; 4],
        params: &[[f32; 4]],
    ) {
        let mut data = Vec::with_capacity(2 + self.param_vec4_count);
        data.push(view_xform);
        data.push(px_info);
        for i in 0..self.param_vec4_count {
            data.push(params.get(i).copied().unwrap_or([0.0; 4]));
        }
        queue.write_buffer(buf, 0, bytemuck::cast_slice(&data));
    }

    fn write_uniforms(
        &self,
        queue: &wgpu::Queue,
        view_xform: [f32; 4],
        px_info: [f32; 4],
        params: &[[f32; 4]],
    ) {
        if let Some(buf) = &self.uniform_buf {
            self.write_uniforms_to(queue, buf, view_xform, px_info, params);
        }
    }

    /// Execute Pass 1 of 2-pass GPU Inverse-Pullback (either 1 full band or 2 screen-density-matched
    /// radial bands side-by-side in `pullback_tex`, each with 4-texel padding to prevent seam bleed).
    fn render_pullback_pass1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        spec: &PullbackSpec,
        gpu_params: &[[f32; 4]],
        clear_alpha: f64,
    ) {
        let Some(pb) = &self.pullback else { return };
        let tex_size = pb.tex_size;
        let [u0, v0, u1, v1] = spec.uv_bounds;
        let vh = (v1 - v0).max(1e-6);
        let sy = -2.0 / vh;
        let oy = -((v0 + v1) * 0.5) * sy;

        if let Some(u_split) = spec.band_split_u {
            let half_w = tex_size / 2;
            let usable_px = (half_w as f32 - 8.0).max(1.0);
            let pad0 = (u_split - u0).max(1e-6) * (4.0 / usable_px);
            let pad1 = (u1 - u_split).max(1e-6) * (4.0 / usable_px);

            let (b0_lo, b0_hi) = (u0 - pad0, u_split + pad0);
            let sx0 = 2.0 / (b0_hi - b0_lo).max(1e-6);
            let ox0 = -((b0_lo + b0_hi) * 0.5) * sx0;
            self.write_uniforms(
                queue,
                [sx0, sy, ox0, oy],
                [half_w as f32, tex_size as f32, DEFAULT_DILATE_PX, 0.0],
                gpu_params,
            );

            let (b1_lo, b1_hi) = (u_split - pad1, u1 + pad1);
            let sx1 = 2.0 / (b1_hi - b1_lo).max(1e-6);
            let ox1 = -((b1_lo + b1_hi) * 0.5) * sx1;
            if let Some(buf1) = &self.uniform_buf_band1 {
                self.write_uniforms_to(
                    queue,
                    buf1,
                    [sx1, sy, ox1, oy],
                    [half_w as f32, tex_size as f32, DEFAULT_DILATE_PX, 0.0],
                    gpu_params,
                );
            }

            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("frac_pullback_pass1_2band"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &pb.tex_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: clear_alpha }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            // Left half: outer high-density Band 0
            rpass.set_viewport(0.0, 0.0, half_w as f32, tex_size as f32, 0.0, 1.0);
            rpass.set_scissor_rect(0, 0, half_w, tex_size);
            if let Some(bg0) = &self.bind_group {
                self.draw_all_with_bg(&mut rpass, bg0);
            }
            // Right half: inner spiral Band 1
            rpass.set_viewport(half_w as f32, 0.0, half_w as f32, tex_size as f32, 0.0, 1.0);
            rpass.set_scissor_rect(half_w, 0, tex_size - half_w, tex_size);
            if let Some(bg1) = &self.bind_group_band1 {
                self.draw_all_with_bg(&mut rpass, bg1);
            }
        } else {
            let uw = (u1 - u0).max(1e-6);
            let sx = 2.0 / uw;
            let ox = -((u0 + u1) * 0.5) * sx;
            self.write_uniforms(
                queue,
                [sx, sy, ox, oy],
                [tex_size as f32, tex_size as f32, DEFAULT_DILATE_PX, 0.0],
                gpu_params,
            );
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("frac_pullback_pass1"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &pb.tex_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: clear_alpha }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.draw_all(&mut rpass);
        }
    }
}

/// Paint callback submitted to `egui::Painter` every frame.
pub struct FracPaintCallback {
    pub program: Arc<CompiledProgram>,
    pub program_id: u64,
    pub batches: Arc<RenderBatches>,
    pub batches_id: u64,
    /// `[scale_x, scale_y, offset_x, offset_y]` mapping world `(x, y)` → NDC `[-1, 1]`.
    pub view_xform: [f32; 4],
    /// `[viewport_w_px, viewport_h_px, dilate_px, 0.0]` in physical pixels.
    pub px_info: [f32; 4],
    pub gpu_params: Vec<[f32; 4]>,
    /// Optional 2-pass GPU Inverse-Pullback spec (when `batches` were evaluated in flat `(u, v)` space).
    pub pullback: Option<PullbackSpec>,
}

impl egui_wgpu::CallbackTrait for FracPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<FracGpuResources>() else {
            return Vec::new();
        };
        if res.program_id != self.program_id {
            res.rebuild_program(device, &self.program, self.program_id);
        }
        if res.batches_id != self.batches_id {
            res.upload_batches(device, queue, &self.batches, self.batches_id);
        }
        if let Some(ref spec) = self.pullback {
            res.ensure_pullback(device);
            res.active_use_pullback = true;
            res.active_pullback_wrap_v = spec.domain_info[2] > 0.5;
            let (needs_pass1, tex_size) = {
                let pb = res.pullback.as_ref().unwrap();
                let dirty = pb.cached_program_id != self.program_id
                    || pb.cached_batches_id != self.batches_id
                    || pb.cached_uv_bounds != spec.uv_bounds
                    || pb.cached_gpu_params != self.gpu_params;
                (dirty, pb.tex_size)
            };
            if needs_pass1 {
                res.render_pullback_pass1(egui_encoder, queue, spec, &self.gpu_params, 1.0);
                let pb = res.pullback.as_mut().unwrap();
                pb.cached_program_id = self.program_id;
                pb.cached_batches_id = self.batches_id;
                pb.cached_uv_bounds = spec.uv_bounds;
                pb.cached_gpu_params = self.gpu_params.clone();
            }
            let pb = res.pullback.as_ref().unwrap();
            let pb_u = PullbackUniforms {
                view_xform: self.view_xform,
                px_info: [self.px_info[0], self.px_info[1], spec.mode as f32, 0.0],
                params0: spec.params0,
                params1: spec.params1,
                uv_bounds: spec.uv_bounds,
                domain_info: spec.domain_info,
                band_info: spec.gpu_band_info(tex_size),
                clip_info: spec.clip_info,
                clip_extra: spec.clip_extra,
                clip_verts: spec.clip_verts,
            };
            queue.write_buffer(&pb.uniform_buf, 0, bytemuck::bytes_of(&pb_u));
        } else {
            res.active_use_pullback = false;
            res.write_uniforms(queue, self.view_xform, self.px_info, &self.gpu_params);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<FracGpuResources>() else { return };
        if res.active_use_pullback {
            res.draw_pullback(render_pass);
        } else {
            res.draw_all(render_pass);
        }
    }
}

fn build_pipeline(
    device: &wgpu::Device,
    wgsl_source: &str,
    target_format: wgpu::TextureFormat,
    used_channel_vec4s: usize,
) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("frac_shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("frac_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("frac_pipeline_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });

    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 8,
                shader_location: 7,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 16,
                shader_location: 8,
                format: wgpu::VertexFormat::Float32x2,
            },
        ],
    };

    const ALL_INSTANCE_ATTRS: [wgpu::VertexAttribute; 6] = [
        wgpu::VertexAttribute { offset: 0,  shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
        wgpu::VertexAttribute { offset: 12, shader_location: 2, format: wgpu::VertexFormat::Float32x3 },
        wgpu::VertexAttribute { offset: 24, shader_location: 3, format: wgpu::VertexFormat::Float32x4 },
        wgpu::VertexAttribute { offset: 40, shader_location: 4, format: wgpu::VertexFormat::Float32x4 },
        wgpu::VertexAttribute { offset: 56, shader_location: 5, format: wgpu::VertexFormat::Float32x4 },
        wgpu::VertexAttribute { offset: 72, shader_location: 6, format: wgpu::VertexFormat::Float32x4 },
    ];
    let attr_count = 2 + used_channel_vec4s.min(4);
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: instance_stride_bytes(used_channel_vec4s) as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ALL_INSTANCE_ATTRS[..attr_count],
    };

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("frac_render_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[vertex_layout, instance_layout],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            // Disabled so mirrored/reflected tiles (det < 0) always render!
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    (pipeline, bind_group_layout)
}

fn build_warped_pipeline(
    device: &wgpu::Device,
    wgsl_source: &str,
    bind_group_layout: &wgpu::BindGroupLayout,
    target_format: wgpu::TextureFormat,
    used_channel_vec4s: usize,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("frac_warped_shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("frac_warped_pipeline_layout"),
        bind_group_layouts: &[bind_group_layout],
        push_constant_ranges: &[],
    });

    const ALL_WARPED_ATTRS: [wgpu::VertexAttribute; 7] = [
        wgpu::VertexAttribute { offset: 0,  shader_location: 0, format: wgpu::VertexFormat::Float32x2 },
        wgpu::VertexAttribute { offset: 8,  shader_location: 1, format: wgpu::VertexFormat::Float32x2 },
        wgpu::VertexAttribute { offset: 16, shader_location: 6, format: wgpu::VertexFormat::Float32x2 },
        wgpu::VertexAttribute { offset: 24, shader_location: 2, format: wgpu::VertexFormat::Float32x4 },
        wgpu::VertexAttribute { offset: 40, shader_location: 3, format: wgpu::VertexFormat::Float32x4 },
        wgpu::VertexAttribute { offset: 56, shader_location: 4, format: wgpu::VertexFormat::Float32x4 },
        wgpu::VertexAttribute { offset: 72, shader_location: 5, format: wgpu::VertexFormat::Float32x4 },
    ];
    let attr_count = 3 + used_channel_vec4s.min(4);
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: warped_vertex_stride_bytes(used_channel_vec4s) as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ALL_WARPED_ATTRS[..attr_count],
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("frac_warped_render_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[vertex_layout],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

/// Compute `view_xform = [scale_x, scale_y, offset_x, offset_y]` mapping world
/// coordinates `(wx, wy)` into NDC `[-1, 1]` with `world_center` centered in the
/// viewport, using top-down screen orientation (`+Y` downward).
pub fn compute_view_xform(
    world_center: [f64; 2],
    pixels_per_world: f64,
    viewport_px: [f32; 2],
) -> [f32; 4] {
    let vw = (viewport_px[0] as f64).max(1.0);
    let vh = (viewport_px[1] as f64).max(1.0);
    let sx = (2.0 * pixels_per_world / vw) as f32;
    let sy = -(2.0 * pixels_per_world / vh) as f32;
    let ox = -(world_center[0] as f32) * sx;
    let oy = -(world_center[1] as f32) * sy;
    [sx, sy, ox, oy]
}

/// Compute `(width, height)` in pixels matching the aspect ratio of `root_bounds`
/// (`[min_x, min_y, max_x, max_y]`) with the longest edge equal to `max_edge`.
pub fn export_dimensions_for_bounds(root_bounds: [f64; 4], max_edge: u32) -> (u32, u32) {
    let max_edge = max_edge.max(1);
    let bw = (root_bounds[2] - root_bounds[0]).max(1e-6);
    let bh = (root_bounds[3] - root_bounds[1]).max(1e-6);
    if bw >= bh {
        let h = ((max_edge as f64) * (bh / bw))
            .round()
            .clamp(1.0, max_edge as f64) as u32;
        (max_edge, h)
    } else {
        let w = ((max_edge as f64) * (bw / bh))
            .round()
            .clamp(1.0, max_edge as f64) as u32;
        (w, max_edge)
    }
}

/// Offscreen GPU PNG render (native) — renders `batches` at the exact aspect ratio
/// of `prog.root_bounds` (with longest edge `max_edge`) fitting edge-to-edge!
#[cfg(not(target_arch = "wasm32"))]
pub fn render_offscreen_rgba_for_export(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prog: &CompiledProgram,
    batches: &RenderBatches,
    uniforms: &[SlotVal],
    max_edge: u32,
) -> Result<(u32, u32, Vec<u8>), String> {
    render_offscreen_rgba_for_bounds(
        device,
        queue,
        prog,
        batches,
        uniforms,
        prog.root_bounds,
        max_edge,
    )
}

/// Offscreen GPU PNG render (native) — renders an arbitrary world-space rectangle
/// `bounds = [min_x, min_y, max_x, max_y]` at its exact aspect ratio with longest edge `max_edge`.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn render_offscreen_rgba_for_bounds(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prog: &CompiledProgram,
    batches: &RenderBatches,
    uniforms: &[SlotVal],
    bounds: [f64; 4],
    max_edge: u32,
) -> Result<(u32, u32, Vec<u8>), String> {
    let (width, height) = export_dimensions_for_bounds(bounds, max_edge);
    let rgba = render_offscreen_rgba_bounds(
        device,
        queue,
        prog,
        batches,
        uniforms,
        bounds,
        width,
        height,
        DEFAULT_DILATE_PX,
        1.0,
    )?;
    Ok((width, height, rgba))
}

/// Offscreen GPU PNG render (native) — renders `batches` into a square `size×size`
/// image with a small 2% margin (`0.98` fit).
#[cfg(not(target_arch = "wasm32"))]
pub fn render_offscreen_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prog: &CompiledProgram,
    batches: &RenderBatches,
    uniforms: &[SlotVal],
    size: u32,
) -> Result<Vec<u8>, String> {
    render_offscreen_rgba_with_dilate(device, queue, prog, batches, uniforms, size, DEFAULT_DILATE_PX)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn render_offscreen_rgba_with_dilate(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prog: &CompiledProgram,
    batches: &RenderBatches,
    uniforms: &[SlotVal],
    size: u32,
    dilate_px: f32,
) -> Result<Vec<u8>, String> {
    render_offscreen_rgba_rect(device, queue, prog, batches, uniforms, size, size, dilate_px, 0.98)
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn render_offscreen_rgba_rect(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prog: &CompiledProgram,
    batches: &RenderBatches,
    uniforms: &[SlotVal],
    width: u32,
    height: u32,
    dilate_px: f32,
    fill_ratio: f64,
) -> Result<Vec<u8>, String> {
    render_offscreen_rgba_bounds(
        device,
        queue,
        prog,
        batches,
        uniforms,
        prog.root_bounds,
        width,
        height,
        dilate_px,
        fill_ratio,
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn render_offscreen_rgba_bounds(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prog: &CompiledProgram,
    batches: &RenderBatches,
    uniforms: &[SlotVal],
    bounds: [f64; 4],
    width: u32,
    height: u32,
    dilate_px: f32,
    fill_ratio: f64,
) -> Result<Vec<u8>, String> {
    let width = width.max(1);
    let height = height.max(1);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("frac_export_tex"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let mut res = FracGpuResources::new(format);
    res.rebuild_program(device, prog, 1);
    res.upload_batches(device, queue, batches, 1);

    let [min_x, min_y, max_x, max_y] = bounds;
    let bw = (max_x - min_x).max(1e-6);
    let bh = (max_y - min_y).max(1e-6);
    let center = [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5];
    let ppw = ((width as f64 / bw).min(height as f64 / bh)) * fill_ratio;
    let view_xform = compute_view_xform(center, ppw, [width as f32, height as f32]);
    let px_info = [width as f32, height as f32, dilate_px, 0.0];
    let params = prog.pack_gpu_params(uniforms);
    res.write_uniforms(queue, view_xform, px_info, &params);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("frac_export_encoder"),
    });
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("frac_export_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        res.draw_all(&mut rpass);
    }

    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("frac_export_readback"),
        size: (padded_bpr * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );

    queue.submit(std::iter::once(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("GPU readback channel error: {e}"))?
        .map_err(|e| format!("GPU buffer map error: {e:?}"))?;

    let mapped = slice.get_mapped_range();
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..(height as usize) {
        let start = row * (padded_bpr as usize);
        out.extend_from_slice(&mapped[start..start + (unpadded_bpr as usize)]);
    }
    drop(mapped);
    readback.unmap();
    Ok(out)
}

/// Configuration for streamed, tiled, unlimited-tile ultra-high-quality PNG export.
#[derive(Clone, Debug)]
pub struct StreamedExportConfig {
    pub bounds: [f64; 4],
    pub max_edge: u32,
    /// `1` = native resolution, `2` = 2× supersampled anti-aliasing (4 subpixels per pixel).
    pub supersample: u32,
    pub max_depth: u32,
    /// When `Some(px)`, stops subdividing tiles smaller than `px` output pixels.
    pub min_size_px: Option<f64>,
    pub size_metric: SizeMetric,
    pub dilate_px: f32,
    /// Optional cap on GPU tile dimension (defaults to `device.limits().max_texture_dimension_2d.min(4096)`).
    pub max_gpu_tile_dim: Option<u32>,
}

/// Live progress snapshot reported during a streamed export.
#[derive(Clone, Debug, Default)]
pub struct ExportProgress {
    pub tile_index: usize,
    pub tile_total: usize,
    pub rendered_instances: u64,
    pub output_width: u32,
    pub output_height: u32,
}

/// Copy a mapped GPU tile into `out_rgba`, applying a 2×2 box downsample when `ss == 2`.
#[allow(clippy::too_many_arguments)]
fn blit_tile_rgba(
    mapped: &[u8],
    bpr: usize,
    ss: u32,
    out_w: u32,
    out_x0: u32,
    out_y0: u32,
    tw_w_out: u32,
    tw_h_out: u32,
    out_rgba: &mut [u8],
) {
    if ss == 1 {
        let row_bytes = (tw_w_out as usize) * 4;
        for y in 0..(tw_h_out as usize) {
            let src_start = y * bpr;
            let dst_start = (((out_y0 as usize) + y) * (out_w as usize) + (out_x0 as usize)) * 4;
            out_rgba[dst_start..dst_start + row_bytes]
                .copy_from_slice(&mapped[src_start..src_start + row_bytes]);
        }
    } else {
        for y in 0..(tw_h_out as usize) {
            let sy0 = (y * 2) * bpr;
            let sy1 = (y * 2 + 1) * bpr;
            let dst_row = (((out_y0 as usize) + y) * (out_w as usize) + (out_x0 as usize)) * 4;
            for x in 0..(tw_w_out as usize) {
                let sx0 = x * 8;
                let sx1 = sx0 + 4;
                let dst = dst_row + x * 4;
                for c in 0..4 {
                    let sum = mapped[sy0 + sx0 + c] as u32
                        + mapped[sy0 + sx1 + c] as u32
                        + mapped[sy1 + sx0 + c] as u32
                        + mapped[sy1 + sx1 + c] as u32;
                    out_rgba[dst + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
    }
}

/// Streamed, tiled, unlimited-tile offscreen GPU export (native).
///
/// - Evaluates subtrees in parallel across CPU cores (`rayon`) and streams bounded chunks
///   (~131k tiles each) directly to the GPU using `LoadOp::Load`, keeping peak RAM & VRAM
///   constant (~30–60 MB) even for **50M–100M+ tiles**.
/// - Automatically splits exports larger than `max_gpu_tile_dim` (4096px) into seamless GPU
///   tiles, supporting **8K / 16K** and **2× supersampled anti-aliasing (SSAA)** on any GPU.
#[cfg(not(target_arch = "wasm32"))]
pub fn render_streamed_export_rgba<F>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prog: &CompiledProgram,
    uniforms: &[SlotVal],
    cfg: &StreamedExportConfig,
    cancel: &std::sync::atomic::AtomicBool,
    mut on_progress: F,
) -> Result<(u32, u32, Vec<u8>, u64), String>
where
    F: FnMut(ExportProgress),
{
    use std::sync::atomic::Ordering;
    use rayon::prelude::*;

    let (out_w, out_h) = export_dimensions_for_bounds(cfg.bounds, cfg.max_edge);
    let ss = cfg.supersample.clamp(1, 2);
    let max_tex = device.limits().max_texture_dimension_2d.min(4096);
    let max_gpu_tile = cfg
        .max_gpu_tile_dim
        .map(|d| d.clamp(64, max_tex))
        .unwrap_or(max_tex);
    // Output pixels per GPU tile (ensuring `tile_out * ss <= max_gpu_tile`)
    let tile_out_step = (max_gpu_tile / ss).max(32);

    let tiles_x = out_w.div_ceil(tile_out_step) as usize;
    let tiles_y = out_h.div_ceil(tile_out_step) as usize;
    let tile_total = tiles_x * tiles_y;

    let [b_min_x, b_min_y, b_max_x, b_max_y] = cfg.bounds;
    let bw = (b_max_x - b_min_x).max(1e-9);
    let bh = (b_max_y - b_min_y).max(1e-9);
    let out_ppw = (out_w as f64 / bw).min(out_h as f64 / bh);
    let min_size_world = cfg.min_size_px.map(|px| px / out_ppw);

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut res = FracGpuResources::new(format);
    res.rebuild_program(device, prog, 1);
    let gpu_params = prog.pack_gpu_params(uniforms);

    let mut out_rgba = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
    let mut total_rendered_instances = 0u64;
    let mut batch_seq = 1u64;

    // Reusable offscreen GPU texture + staging buffer (reallocated only when a tile changes size)
    let mut cur_tex_size = (0u32, 0u32);
    let mut cur_tex: Option<(wgpu::Texture, wgpu::TextureView, wgpu::Buffer, u32)> = None;

    const STREAM_CHUNK_TILES: usize = 131_072;

    for ty in 0..tiles_y {
        let out_y0 = (ty as u32) * tile_out_step;
        let out_y1 = (out_y0 + tile_out_step).min(out_h);
        let tw_h_out = out_y1 - out_y0;
        let sub_min_y = b_min_y + bh * (out_y0 as f64 / out_h as f64);
        let sub_max_y = b_min_y + bh * (out_y1 as f64 / out_h as f64);

        for tx in 0..tiles_x {
            if cancel.load(Ordering::Relaxed) {
                return Err("Export cancelled".to_string());
            }
            let tile_idx = ty * tiles_x + tx;
            let out_x0 = (tx as u32) * tile_out_step;
            let out_x1 = (out_x0 + tile_out_step).min(out_w);
            let tw_w_out = out_x1 - out_x0;
            let sub_min_x = b_min_x + bw * (out_x0 as f64 / out_w as f64);
            let sub_max_x = b_min_x + bw * (out_x1 as f64 / out_w as f64);

            let rw = tw_w_out * ss;
            let rh = tw_h_out * ss;

            if cur_tex_size != (rw, rh) {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("frac_stream_export_tex"),
                    size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                let unpadded_bpr = rw * 4;
                let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let padded_bpr = unpadded_bpr.div_ceil(align) * align;
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frac_stream_export_readback"),
                    size: (padded_bpr * rh) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                cur_tex = Some((texture, view, readback, padded_bpr));
                cur_tex_size = (rw, rh);
            }
            let (texture, view, readback, padded_bpr) = cur_tex.as_ref().unwrap();

            let sub_w = (sub_max_x - sub_min_x).max(1e-9);
            let sub_h = (sub_max_y - sub_min_y).max(1e-9);
            let sub_center = [(sub_min_x + sub_max_x) * 0.5, (sub_min_y + sub_max_y) * 0.5];
            // Exact edge-to-edge NDC mapping so adjacent tiles meet seamlessly at sub_min/sub_max.
            let sx = (2.0 / sub_w) as f32;
            let sy = -(2.0 / sub_h) as f32;
            let ox = -(sub_center[0] as f32) * sx;
            let oy = -(sub_center[1] as f32) * sy;
            let view_xform = [sx, sy, ox, oy];
            let px_info = [rw as f32, rh as f32, cfg.dilate_px, 0.0];
            res.write_uniforms(queue, view_xform, px_info, &gpu_params);

            // Clear the GPU tile once before streaming chunks with LoadOp::Load.
            {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frac_stream_clear_enc"),
                });
                let _rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("frac_stream_clear_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                drop(_rpass);
                queue.submit(std::iter::once(enc.finish()));
            }

            let pad_world = 2.0 / out_ppw;
            let eval_cfg = FastEvalConfig {
                max_depth: cfg.max_depth,
                min_size: min_size_world,
                size_metric: cfg.size_metric,
                viewport: Some(EvalViewport {
                    min_x: sub_min_x - pad_world,
                    min_y: sub_min_y - pad_world,
                    max_x: sub_max_x + pad_world,
                    max_y: sub_max_y + pad_world,
                }),
                max_instances: None,
                px_per_world: out_ppw * (ss as f64),
                skip_root_warp: false,
            };

            let flush_chunk = |res: &mut FracGpuResources,
                               batch_seq: &mut u64,
                               total_rendered: &mut u64,
                               chunk: &RenderBatches| {
                let n = chunk.total_instances();
                if n == 0 {
                    return;
                }
                *batch_seq += 1;
                res.upload_batches(device, queue, chunk, *batch_seq);
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frac_stream_chunk_enc"),
                });
                {
                    let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("frac_stream_chunk_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    res.draw_all(&mut rpass);
                }
                queue.submit(std::iter::once(enc.finish()));
                *total_rendered += n as u64;
            };

            let (seed_tasks, base_batches) = expand_seed_tasks(prog, uniforms, &eval_cfg, 128);
            flush_chunk(&mut res, &mut batch_seq, &mut total_rendered_instances, &base_batches);
            on_progress(ExportProgress {
                tile_index: tile_idx,
                tile_total,
                rendered_instances: total_rendered_instances,
                output_width: out_w,
                output_height: out_h,
            });

            if !seed_tasks.is_empty() && !cancel.load(Ordering::Relaxed) {
                let tile_count = prog.tiles.len();
                let (chunk_tx, chunk_rx) = std::sync::mpsc::sync_channel::<RenderBatches>(4);

                let prod_res: Result<(), String> = std::thread::scope(|s| {
                    let tx_outer = chunk_tx;
                    let producer = s.spawn(move || {
                        let res_par: Result<(), String> = seed_tasks
                            .par_iter()
                            .try_for_each_init(
                                || (EvalScratch::new(prog.local_count), RenderBatches::new(tile_count), tx_outer.clone()),
                                |(scratch, local_batches, tx), task| -> Result<(), String> {
                                    if cancel.load(Ordering::Relaxed) {
                                        return Ok(());
                                    }
                                    evaluate_task_streaming(
                                        prog,
                                        uniforms,
                                        &eval_cfg,
                                        task,
                                        scratch,
                                        local_batches,
                                        STREAM_CHUNK_TILES,
                                        cancel,
                                        &mut |chunk| {
                                            if chunk.total_instances() > 0 {
                                                tx.send(chunk.clone())
                                                    .map_err(|_| "GPU consumer stopped".to_string())?;
                                            }
                                            Ok(())
                                        },
                                    )?;
                                    Ok(())
                                },
                            );
                        drop(tx_outer);
                        res_par
                    });

                    while let Ok(chunk) = chunk_rx.recv() {
                        if cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        flush_chunk(&mut res, &mut batch_seq, &mut total_rendered_instances, &chunk);
                        on_progress(ExportProgress {
                            tile_index: tile_idx,
                            tile_total,
                            rendered_instances: total_rendered_instances,
                            output_width: out_w,
                            output_height: out_h,
                        });
                    }
                    drop(chunk_rx);
                    producer
                        .join()
                        .map_err(|_| "Export worker thread panicked".to_string())?
                });
                prod_res?;
            }

            if cancel.load(Ordering::Relaxed) {
                return Err("Export cancelled".to_string());
            }

            // Copy finished GPU tile to readback buffer and map synchronously
            let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frac_stream_readback_enc"),
            });
            copy_enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(*padded_bpr),
                        rows_per_image: Some(rh),
                    },
                },
                wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            );
            queue.submit(std::iter::once(copy_enc.finish()));

            let slice = readback.slice(..);
            let (map_tx, map_rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = map_tx.send(r);
            });
            device.poll(wgpu::Maintain::Wait);
            map_rx
                .recv()
                .map_err(|e| format!("GPU readback channel error: {e}"))?
                .map_err(|e| format!("GPU buffer map error: {e:?}"))?;

            let mapped = slice.get_mapped_range();
            let bpr = *padded_bpr as usize;

            // Blit into final output image (with crisp 2×2 box downsample if supersample == 2)
            blit_tile_rgba(
                &mapped,
                bpr,
                ss,
                out_w,
                out_x0,
                out_y0,
                tw_w_out,
                tw_h_out,
                &mut out_rgba,
            );

            drop(mapped);
            readback.unmap();

            on_progress(ExportProgress {
                tile_index: tile_idx + 1,
                tile_total,
                rendered_instances: total_rendered_instances,
                output_width: out_w,
                output_height: out_h,
            });
        }
    }

    Ok((out_w, out_h, out_rgba, total_rendered_instances))
}

/// Yield one browser task (`setTimeout(0)`) so egui can repaint progress and handle Cancel clicks
/// even while a multi-tile WASM export is running (works even in background tabs).
#[cfg(target_arch = "wasm32")]
pub async fn yield_to_browser() {
    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        if let Some(win) = web_sys::window() {
            let _ = win.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 0);
        } else {
            let _ = resolve.call0(&wasm_bindgen::JsValue::NULL);
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
}

/// Async streamed, tiled, unlimited-tile offscreen GPU export for WASM (WebGPU & WebGL2).
///
/// Mirrors native `render_streamed_export_rgba`:
/// - Splits large exports (up to 8K / 16K) and 2× SSAA into bounded GPU sub-tiles (≤ 2048px)
/// - Evaluates incrementally in ~10 ms time-slices and flushes bounded instance chunks
///   (≤ 65k tiles) via `LoadOp::Load` so VRAM stays small and the browser stays responsive
/// - Reports live `ExportProgress` and checks `cancel` between slices and tiles
#[cfg(target_arch = "wasm32")]
#[allow(clippy::too_many_arguments)]
pub async fn render_streamed_export_rgba_async<F>(
    device: wgpu::Device,
    queue: wgpu::Queue,
    prog: Arc<CompiledProgram>,
    uniforms: Vec<SlotVal>,
    cfg: StreamedExportConfig,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    mut on_progress: F,
) -> Result<(u32, u32, Vec<u8>, u64), String>
where
    F: FnMut(ExportProgress),
{
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::Ordering;
    use std::sync::Mutex;
    use std::task::{Context, Poll, Waker};

    struct MapFuture {
        state: Arc<Mutex<(Option<Result<(), wgpu::BufferAsyncError>>, Option<Waker>)>>,
    }
    impl Future for MapFuture {
        type Output = Result<(), wgpu::BufferAsyncError>;
        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let mut guard = self.state.lock().unwrap();
            if let Some(res) = guard.0.take() {
                Poll::Ready(res)
            } else {
                guard.1 = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }

    let (out_w, out_h) = export_dimensions_for_bounds(cfg.bounds, cfg.max_edge);
    let ss = cfg.supersample.clamp(1, 2);
    // Keep each GPU tile <= 2048px on WASM so textures + readback stay <= 32 MB on WebGL2/WebGPU
    // and progress updates stay smooth.
    let max_tex = device.limits().max_texture_dimension_2d.min(2048);
    let max_gpu_tile = cfg
        .max_gpu_tile_dim
        .map(|d| d.clamp(64, max_tex))
        .unwrap_or(max_tex);
    let tile_out_step = (max_gpu_tile / ss).max(32);

    let tiles_x = out_w.div_ceil(tile_out_step) as usize;
    let tiles_y = out_h.div_ceil(tile_out_step) as usize;
    let tile_total = tiles_x * tiles_y;

    let out_bytes = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| format!("Export dimensions {out_w}×{out_h} overflow browser memory"))?;
    let mut out_rgba = Vec::new();
    out_rgba.try_reserve_exact(out_bytes).map_err(|_| {
        format!(
            "Not enough browser memory for {out_w}×{out_h} export — try a smaller resolution or Export Section"
        )
    })?;
    out_rgba.resize(out_bytes, 0u8);

    let [b_min_x, b_min_y, b_max_x, b_max_y] = cfg.bounds;
    let bw = (b_max_x - b_min_x).max(1e-9);
    let bh = (b_max_y - b_min_y).max(1e-9);
    let out_ppw = (out_w as f64 / bw).min(out_h as f64 / bh);
    let min_size_world = cfg.min_size_px.map(|px| px / out_ppw);

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut res = FracGpuResources::new(format);
    res.rebuild_program(&device, &prog, 1);
    let gpu_params = prog.pack_gpu_params(&uniforms);

    let mut total_rendered_instances = 0u64;
    let mut batch_seq = 1u64;
    let mut cur_tex_size = (0u32, 0u32);
    let mut cur_tex: Option<(wgpu::Texture, wgpu::TextureView, wgpu::Buffer, u32)> = None;

    const WASM_STREAM_CHUNK_TILES: usize = 65_536;

    for ty in 0..tiles_y {
        let out_y0 = (ty as u32) * tile_out_step;
        let out_y1 = (out_y0 + tile_out_step).min(out_h);
        let tw_h_out = out_y1 - out_y0;
        let sub_min_y = b_min_y + bh * (out_y0 as f64 / out_h as f64);
        let sub_max_y = b_min_y + bh * (out_y1 as f64 / out_h as f64);

        for tx in 0..tiles_x {
            if cancel.load(Ordering::Relaxed) {
                return Err("Export cancelled".to_string());
            }
            let tile_idx = ty * tiles_x + tx;
            let out_x0 = (tx as u32) * tile_out_step;
            let out_x1 = (out_x0 + tile_out_step).min(out_w);
            let tw_w_out = out_x1 - out_x0;
            let sub_min_x = b_min_x + bw * (out_x0 as f64 / out_w as f64);
            let sub_max_x = b_min_x + bw * (out_x1 as f64 / out_w as f64);

            let rw = tw_w_out * ss;
            let rh = tw_h_out * ss;

            if cur_tex_size != (rw, rh) {
                // Drop old texture/buffer before allocating new size to keep peak VRAM low.
                cur_tex = None;
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("frac_wasm_stream_export_tex"),
                    size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                let unpadded_bpr = rw * 4;
                let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let padded_bpr = unpadded_bpr.div_ceil(align) * align;
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frac_wasm_stream_export_readback"),
                    size: (padded_bpr * rh) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                cur_tex = Some((texture, view, readback, padded_bpr));
                cur_tex_size = (rw, rh);
            }
            let (texture, view, readback, padded_bpr) = cur_tex.as_ref().unwrap();

            let sub_w = (sub_max_x - sub_min_x).max(1e-9);
            let sub_h = (sub_max_y - sub_min_y).max(1e-9);
            let sub_center = [(sub_min_x + sub_max_x) * 0.5, (sub_min_y + sub_max_y) * 0.5];
            let sx = (2.0 / sub_w) as f32;
            let sy = -(2.0 / sub_h) as f32;
            let ox = -(sub_center[0] as f32) * sx;
            let oy = -(sub_center[1] as f32) * sy;
            let view_xform = [sx, sy, ox, oy];
            let px_info = [rw as f32, rh as f32, cfg.dilate_px, 0.0];
            res.write_uniforms(&queue, view_xform, px_info, &gpu_params);

            // Clear tile once before streaming chunks with LoadOp::Load
            {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frac_wasm_stream_clear_enc"),
                });
                let _rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("frac_wasm_stream_clear_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                drop(_rpass);
                queue.submit(std::iter::once(enc.finish()));
            }

            let pad_world = 2.0 / out_ppw;
            let eval_cfg = FastEvalConfig {
                max_depth: cfg.max_depth,
                min_size: min_size_world,
                size_metric: cfg.size_metric,
                viewport: Some(EvalViewport {
                    min_x: sub_min_x - pad_world,
                    min_y: sub_min_y - pad_world,
                    max_x: sub_max_x + pad_world,
                    max_y: sub_max_y + pad_world,
                }),
                max_instances: None,
                px_per_world: out_ppw * (ss as f64),
                skip_root_warp: false,
            };

            on_progress(ExportProgress {
                tile_index: tile_idx,
                tile_total,
                rendered_instances: total_rendered_instances,
                output_width: out_w,
                output_height: out_h,
            });

            let mut inc = IncrementalEvaluator::new(&prog);
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Export cancelled".to_string());
                }
                let slice_t0 = crate::platform::now_ms();
                let mut done = false;
                while !done {
                    done = inc.step(&prog, &uniforms, &eval_cfg, 4_000);
                    if inc.batches.total_instances() >= WASM_STREAM_CHUNK_TILES
                        || (crate::platform::now_ms() - slice_t0) >= 12.0
                    {
                        break;
                    }
                }

                let pending = inc.batches.total_instances();
                if pending >= WASM_STREAM_CHUNK_TILES || (done && pending > 0) {
                    batch_seq += 1;
                    res.upload_batches(&device, &queue, &inc.batches, batch_seq);
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("frac_wasm_stream_chunk_enc"),
                    });
                    {
                        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("frac_wasm_stream_chunk_pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        res.draw_all(&mut rpass);
                    }
                    queue.submit(std::iter::once(enc.finish()));
                    total_rendered_instances += pending as u64;
                    inc.batches.clear();
                    on_progress(ExportProgress {
                        tile_index: tile_idx,
                        tile_total,
                        rendered_instances: total_rendered_instances,
                        output_width: out_w,
                        output_height: out_h,
                    });
                }

                if done {
                    break;
                }
                yield_to_browser().await;
            }

            if cancel.load(Ordering::Relaxed) {
                return Err("Export cancelled".to_string());
            }

            let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frac_wasm_stream_readback_enc"),
            });
            copy_enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(*padded_bpr),
                        rows_per_image: Some(rh),
                    },
                },
                wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            );
            queue.submit(std::iter::once(copy_enc.finish()));

            let state = Arc::new(Mutex::new((None, None::<Waker>)));
            let state_cb = state.clone();
            let slice = readback.slice(..);
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let mut guard = state_cb.lock().unwrap();
                guard.0 = Some(r);
                if let Some(w) = guard.1.take() {
                    w.wake();
                }
            });
            device.poll(wgpu::Maintain::Poll);
            MapFuture { state }
                .await
                .map_err(|e| format!("Web GPU buffer map error: {e:?}"))?;

            let mapped = slice.get_mapped_range();
            blit_tile_rgba(
                &mapped,
                *padded_bpr as usize,
                ss,
                out_w,
                out_x0,
                out_y0,
                tw_w_out,
                tw_h_out,
                &mut out_rgba,
            );
            drop(mapped);
            readback.unmap();

            on_progress(ExportProgress {
                tile_index: tile_idx + 1,
                tile_total,
                rendered_instances: total_rendered_instances,
                output_width: out_w,
                output_height: out_h,
            });
            yield_to_browser().await;
        }
    }

    // Release temporary GPU tile buffers before PNG encoding.
    drop(cur_tex);
    drop(res);

    Ok((out_w, out_h, out_rgba, total_rendered_instances))
}

/// Offscreen 2-pass GPU Inverse-Pullback render (native):
/// Pass 1 renders `rectilinear_batches` (evaluated with `skip_root_warp = true` over
/// `spec.eval_viewport()`) into a crisp GPU texture, then Pass 2 samples it per pixel
/// via analytical `W_root^{-1}(world_xy)` with 4-tap RGSS anti-aliasing!
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn render_offscreen_pullback_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prog: &CompiledProgram,
    rectilinear_batches: &RenderBatches,
    uniforms: &[SlotVal],
    spec: &PullbackSpec,
    bounds: [f64; 4],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut res = FracGpuResources::new(format);
    res.rebuild_program(device, prog, 1);
    res.upload_batches(device, queue, rectilinear_batches, 1);
    res.ensure_pullback(device);
    let gpu_params = prog.pack_gpu_params(uniforms);

    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("frac_offscreen_pullback_out"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let tex_size = res.pullback.as_ref().unwrap().tex_size;
    let [b0, b1, b2, b3] = bounds;
    let bw = (b2 - b0).max(1e-9);
    let bh = (b3 - b1).max(1e-9);
    let sx2 = (2.0 / bw) as f32;
    let sy2 = (2.0 / bh) as f32;
    let ox2 = -(((b0 + b2) * 0.5) as f32) * sx2;
    let oy2 = -(((b1 + b3) * 0.5) as f32) * sy2;

    res.active_pullback_wrap_v = spec.domain_info[2] > 0.5;
    let pb_u = PullbackUniforms {
        view_xform: [sx2, sy2, ox2, oy2],
        px_info: [width as f32, height as f32, spec.mode as f32, 0.0],
        params0: spec.params0,
        params1: spec.params1,
        uv_bounds: spec.uv_bounds,
        domain_info: spec.domain_info,
        band_info: spec.gpu_band_info(tex_size),
        clip_info: spec.clip_info,
        clip_extra: spec.clip_extra,
        clip_verts: spec.clip_verts,
    };
    queue.write_buffer(&res.pullback.as_ref().unwrap().uniform_buf, 0, bytemuck::bytes_of(&pb_u));

    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("frac_offscreen_pullback_rb"),
        size: (padded_bpr * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("frac_offscreen_pullback_enc"),
    });
    // Pass 1: rectilinear (u, v) -> pullback_tex (1-band or 2-band radial density matched)
    res.render_pullback_pass1(&mut enc, queue, spec, &gpu_params, 1.0);
    // Pass 2: fullscreen inverse-pullback -> out_tex
    {
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("frac_offscreen_pullback_p2"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        res.draw_pullback(&mut rpass);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &out_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    queue.submit(std::iter::once(enc.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;

    let mapped = slice.get_mapped_range();
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for y in 0..height as usize {
        let src = &mapped[y * padded_bpr as usize..y * padded_bpr as usize + unpadded_bpr as usize];
        rgba[y * unpadded_bpr as usize..(y + 1) * unpadded_bpr as usize].copy_from_slice(src);
    }
    drop(mapped);
    readback.unmap();
    Ok(rgba)
}

/// Strict unfiltered sentinel-alpha (`alpha = 0`) GPU gap-audit render for 2-pass Pullback.
///
/// Clears BOTH Pass 1 (`pullback_tex`) and Pass 2 (`out_tex`) to transparent `[0, 0, 0, 0]`,
/// samples Pass 1 with `FilterMode::Nearest` and 1-tap (no RGSS smoothing), and returns:
/// `(pass1_rgba, pass1_dim, pass2_rgba)` so tests can catch even a single 1-pixel crack!
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn render_offscreen_pullback_audit_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prog: &CompiledProgram,
    rectilinear_batches: &RenderBatches,
    uniforms: &[SlotVal],
    spec: &PullbackSpec,
    bounds: [f64; 4],
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, u32, Vec<u8>), String> {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut res = FracGpuResources::new(format);
    res.rebuild_program(device, prog, 1);
    res.upload_batches(device, queue, rectilinear_batches, 1);
    res.ensure_pullback(device);
    let gpu_params = prog.pack_gpu_params(uniforms);

    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("frac_offscreen_pullback_audit_out"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let tex_size = res.pullback.as_ref().unwrap().tex_size;
    let [b0, b1, b2, b3] = bounds;
    let bw = (b2 - b0).max(1e-9);
    let bh = (b3 - b1).max(1e-9);
    let sx2 = (2.0 / bw) as f32;
    let sy2 = (2.0 / bh) as f32;
    let ox2 = -(((b0 + b2) * 0.5) as f32) * sx2;
    let oy2 = -(((b1 + b3) * 0.5) as f32) * sy2;

    res.active_pullback_wrap_v = spec.domain_info[2] > 0.5;
    let pb_u = PullbackUniforms {
        view_xform: [sx2, sy2, ox2, oy2],
        px_info: [width as f32, height as f32, spec.mode as f32, 1.0], // 1.0 = strict 1-tap audit
        params0: spec.params0,
        params1: spec.params1,
        uv_bounds: spec.uv_bounds,
        domain_info: spec.domain_info,
        band_info: spec.gpu_band_info(tex_size),
        clip_info: spec.clip_info,
        clip_extra: spec.clip_extra,
        clip_verts: spec.clip_verts,
    };
    queue.write_buffer(&res.pullback.as_ref().unwrap().uniform_buf, 0, bytemuck::bytes_of(&pb_u));

    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let p1_unpadded = tex_size * 4;
    let p1_padded = p1_unpadded.div_ceil(align) * align;
    let p1_rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("frac_audit_p1_rb"),
        size: (p1_padded * tex_size) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let p2_unpadded = width * 4;
    let p2_padded = p2_unpadded.div_ceil(align) * align;
    let p2_rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("frac_audit_p2_rb"),
        size: (p2_padded * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("frac_audit_enc"),
    });
    // Pass 1: sentinel transparent clear (alpha = 0)
    res.render_pullback_pass1(&mut enc, queue, spec, &gpu_params, 0.0);
    // Pass 2: sentinel transparent clear + strict 1-tap Nearest sampling
    {
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("frac_audit_p2"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        res.draw_pullback_mode(&mut rpass, true);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &res.pullback.as_ref().unwrap().tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &p1_rb,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(p1_padded),
                rows_per_image: Some(tex_size),
            },
        },
        wgpu::Extent3d { width: tex_size, height: tex_size, depth_or_array_layers: 1 },
    );
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &out_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &p2_rb,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(p2_padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    queue.submit(std::iter::once(enc.finish()));

    let read_buf = |buf: &wgpu::Buffer, w: u32, h: u32, unpadded: u32, padded: u32| -> Result<Vec<u8>, String> {
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;
        let mapped = slice.get_mapped_range();
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            let src = &mapped[y * padded as usize..y * padded as usize + unpadded as usize];
            rgba[y * unpadded as usize..(y + 1) * unpadded as usize].copy_from_slice(src);
        }
        drop(mapped);
        buf.unmap();
        Ok(rgba)
    };

    let p1 = read_buf(&p1_rb, tex_size, tex_size, p1_unpadded, p1_padded)?;
    let p2 = read_buf(&p2_rb, width, height, p2_unpadded, p2_padded)?;
    Ok((p1, tex_size, p2))
}
