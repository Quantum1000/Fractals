//! WGSL shader codegen for `CompiledProgram`'s `shade` stage.
//!
//! Produces WebGPU + WebGL2 compatible WGSL shaders (std140 16-byte uniform
//! alignment, <= 9 vertex attribute locations).
//!
//! - When `shade` uses only GPU-compatible ops (`float`, `bool`, `vec2`–`vec4`,
//!   `color`, `let`, `if/else`, math, `lerp`, `clamp`, `smoothstep`, `local`,
//!   uniforms, and up to 16 floats of leaf state channels), `compile_wgsl`
//!   emits a specialized WGSL shader so `GpuOnly` uniform tweaks take <1 ms
//!   with zero CPU re-evaluation.
//! - Otherwise, falls back to `DEFAULT_FALLBACK_WGSL`, which reads pre-shaded
//!   RGBA from `ch0: vec4<f32>`.

use std::collections::{HashMap, HashSet};
use crate::normalizer::Type;
use super::ir::{collect_ir_refs, CompiledSlot, CompiledUniform, IrExpr, IrShade, SlotId, SlotVal, UniformId};

/// Maximum number of `f32` leaf channel values packed per GPU instance (`4 × vec4<f32>`).
pub const MAX_LEAF_FLOATS: usize = 16;

/// Where a leaf `SlotId` is packed inside an instance's `channels: [f32; 16]`.
#[derive(Clone, Debug)]
pub struct LeafChannelBinding {
    pub slot_id: SlotId,
    pub ty: Type,
    /// Offset in `0..16` (guaranteed not to straddle a `vec4` boundary).
    pub float_offset: usize,
    pub lanes: usize,
}

/// Where a `UniformId` is packed inside `FrameUniforms.params: array<vec4<f32>, N>`.
#[derive(Clone, Debug)]
pub struct GpuUniformBinding {
    pub uniform_id: UniformId,
    pub ty: Type,
    /// Index into `params: array<vec4<f32>, N>`.
    pub vec4_index: usize,
}

#[derive(Clone, Debug)]
pub struct GpuShadePlan {
    /// Complete WGSL source for instanced affine tiles (`vs_main` / `fs_main`).
    pub wgsl: String,
    /// Complete WGSL source for adaptive tessellated warped/curved tiles (`vs_main` / `fs_main`),
    /// sharing the exact same `FrameUniforms` and compiled `eval_shade`.
    pub warped_wgsl: String,
    /// True if shading runs in WGSL directly from `leaf_bindings` + `uniform_bindings`.
    /// False if shading fell back to CPU RGBA in `ch0`.
    pub is_gpu_shaded: bool,
    /// True if `shade` reads `local` (runs per-pixel in fragment shader).
    pub uses_local: bool,
    /// Number of `vec4<f32>` slots in `FrameUniforms.params` (always >= 1).
    pub param_vec4_count: usize,
    /// Number of per-instance `vec4<f32>` channel attributes (`ch0..ch{k-1}`) actually read by WGSL (`0..=4`).
    pub used_channel_vec4s: usize,
    pub uniform_bindings: Vec<GpuUniformBinding>,
    pub leaf_bindings: Vec<LeafChannelBinding>,
}

/// Shared WGSL vertex helper that maps a canonical vertex to NDC and applies
/// outward pixel-space miter dilation (`u.px_info.z` physical pixels) so
/// adjacent tiles with T-junctions or floating-point edge differences never
/// leave single-pixel background cracks.
const WGSL_DILATE_HELPERS: &str = r#"fn tile_to_ndc(p: vec2<f32>, xform0: vec3<f32>, xform1: vec3<f32>) -> vec2<f32> {
    let wx = xform0.x * p.x + xform0.y * p.y + xform0.z;
    let wy = xform1.x * p.x + xform1.y * p.y + xform1.z;
    return vec2<f32>(wx, wy) * u.view_xform.xy + u.view_xform.zw;
}

fn dilate_ndc(
    local_pos: vec2<f32>,
    prev_pos: vec2<f32>,
    next_pos: vec2<f32>,
    xform0: vec3<f32>,
    xform1: vec3<f32>,
) -> vec2<f32> {
    let ndc = tile_to_ndc(local_pos, xform0, xform1);
    let pad = u.px_info.z;
    if (pad <= 0.0) {
        return ndc;
    }
    let half_vp = max(u.px_info.xy * 0.5, vec2<f32>(1.0, 1.0));
    let px = ndc * half_vp;
    let px_prev = tile_to_ndc(prev_pos, xform0, xform1) * half_vp;
    let px_next = tile_to_ndc(next_pos, xform0, xform1) * half_vp;

    let det_px = (xform0.x * xform1.y - xform0.y * xform1.x)
        * u.view_xform.x * u.view_xform.y;
    let s = select(-1.0, 1.0, det_px >= 0.0);

    let e1 = px - px_prev;
    let e2 = px_next - px;
    let l1 = length(e1);
    let l2 = length(e2);

    var off_px = vec2<f32>(0.0, 0.0);
    if (l1 > 1e-5 && l2 > 1e-5) {
        let n1 = vec2<f32>(e1.y * s, -e1.x * s) / l1;
        let n2 = vec2<f32>(e2.y * s, -e2.x * s) / l2;
        let bis = n1 + n2;
        let blen = length(bis);
        if (blen > 1e-4) {
            let dir = bis / blen;
            let cos_half = max(dot(dir, n1), 0.35);
            off_px = dir * (pad / cos_half);
        } else {
            off_px = (e1 / l1) * pad;
        }
    } else if (l1 > 1e-5) {
        off_px = (vec2<f32>(e1.y * s, -e1.x * s) / l1) * pad;
    } else if (l2 > 1e-5) {
        off_px = (vec2<f32>(e2.y * s, -e2.x * s) / l2) * pad;
    }

    return ndc + off_px / half_vp;
}"#;

/// Default instanced WGSL shader used when CPU fallback computes RGBA into `ch0`.
pub const DEFAULT_FALLBACK_WGSL: &str = r#"
struct FrameUniforms {
    view_xform: vec4<f32>,
    px_info: vec4<f32>,
    params: array<vec4<f32>, 1>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VsIn {
    @location(0) local_pos: vec2<f32>,
    @location(1) xform0: vec3<f32>,
    @location(2) xform1: vec3<f32>,
    @location(3) ch0: vec4<f32>,
    @location(7) prev_pos: vec2<f32>,
    @location(8) next_pos: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

fn tile_to_ndc(p: vec2<f32>, xform0: vec3<f32>, xform1: vec3<f32>) -> vec2<f32> {
    let wx = xform0.x * p.x + xform0.y * p.y + xform0.z;
    let wy = xform1.x * p.x + xform1.y * p.y + xform1.z;
    return vec2<f32>(wx, wy) * u.view_xform.xy + u.view_xform.zw;
}

fn dilate_ndc(
    local_pos: vec2<f32>,
    prev_pos: vec2<f32>,
    next_pos: vec2<f32>,
    xform0: vec3<f32>,
    xform1: vec3<f32>,
) -> vec2<f32> {
    let ndc = tile_to_ndc(local_pos, xform0, xform1);
    let pad = u.px_info.z;
    if (pad <= 0.0) {
        return ndc;
    }
    let half_vp = max(u.px_info.xy * 0.5, vec2<f32>(1.0, 1.0));
    let px = ndc * half_vp;
    let px_prev = tile_to_ndc(prev_pos, xform0, xform1) * half_vp;
    let px_next = tile_to_ndc(next_pos, xform0, xform1) * half_vp;

    let det_px = (xform0.x * xform1.y - xform0.y * xform1.x)
        * u.view_xform.x * u.view_xform.y;
    let s = select(-1.0, 1.0, det_px >= 0.0);

    let e1 = px - px_prev;
    let e2 = px_next - px;
    let l1 = length(e1);
    let l2 = length(e2);

    var off_px = vec2<f32>(0.0, 0.0);
    if (l1 > 1e-5 && l2 > 1e-5) {
        let n1 = vec2<f32>(e1.y * s, -e1.x * s) / l1;
        let n2 = vec2<f32>(e2.y * s, -e2.x * s) / l2;
        let bis = n1 + n2;
        let blen = length(bis);
        if (blen > 1e-4) {
            let dir = bis / blen;
            let cos_half = max(dot(dir, n1), 0.35);
            off_px = dir * (pad / cos_half);
        } else {
            off_px = (e1 / l1) * pad;
        }
    } else if (l1 > 1e-5) {
        off_px = (vec2<f32>(e1.y * s, -e1.x * s) / l1) * pad;
    } else if (l2 > 1e-5) {
        off_px = (vec2<f32>(e2.y * s, -e2.x * s) / l2) * pad;
    }

    return ndc + off_px / half_vp;
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let ndc = dilate_ndc(in.local_pos, in.prev_pos, in.next_pos, in.xform0, in.xform1);
    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.color = in.ch0;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

/// Default warped-vertex WGSL shader used when CPU fallback computes RGBA into `ch0`.
pub const DEFAULT_WARPED_FALLBACK_WGSL: &str = r#"
struct FrameUniforms {
    view_xform: vec4<f32>,
    px_info: vec4<f32>,
    params: array<vec4<f32>, 1>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VsIn {
    @location(0) world_pos: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(6) outward_dir: vec2<f32>,
    @location(2) ch0: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

fn dilate_warped_ndc(world_pos: vec2<f32>, outward_dir: vec2<f32>) -> vec2<f32> {
    let ndc = world_pos * u.view_xform.xy + u.view_xform.zw;
    let pad = u.px_info.z;
    if (pad <= 0.0) {
        return ndc;
    }
    let half_vp = max(u.px_info.xy * 0.5, vec2<f32>(1.0, 1.0));
    let dir_px = outward_dir * u.view_xform.xy * half_vp;
    let dlen = length(dir_px);
    if (dlen <= 1e-6) {
        return ndc;
    }
    return ndc + (dir_px / dlen) * (pad / half_vp);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let ndc = dilate_warped_ndc(in.world_pos, in.outward_dir);
    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.color = in.ch0;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

pub fn compile_wgsl(
    shade: &IrShade,
    slots: &[CompiledSlot],
    uniforms: &[CompiledUniform],
) -> GpuShadePlan {
    match try_compile_wgsl(shade, slots, uniforms) {
        Some(plan) => plan,
        None => GpuShadePlan {
            wgsl: DEFAULT_FALLBACK_WGSL.to_string(),
            warped_wgsl: DEFAULT_WARPED_FALLBACK_WGSL.to_string(),
            is_gpu_shaded: false,
            uses_local: false,
            param_vec4_count: 1,
            used_channel_vec4s: 1,
            uniform_bindings: Vec::new(),
            leaf_bindings: Vec::new(),
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WgslTy {
    F32,
    Bool,
    Vec2,
    Vec3,
    Vec4,
}

impl WgslTy {
    fn from_type(ty: &Type) -> Option<Self> {
        match ty {
            Type::Float => Some(WgslTy::F32),
            Type::Bool => Some(WgslTy::Bool),
            Type::Vec2 => Some(WgslTy::Vec2),
            Type::Vec3 => Some(WgslTy::Vec3),
            Type::Vec4 | Type::Color => Some(WgslTy::Vec4),
            _ => None,
        }
    }

    fn wgsl_name(self) -> &'static str {
        match self {
            WgslTy::F32 => "f32",
            WgslTy::Bool => "bool",
            WgslTy::Vec2 => "vec2<f32>",
            WgslTy::Vec3 => "vec3<f32>",
            WgslTy::Vec4 => "vec4<f32>",
        }
    }

    fn broadcast(self, scalar_expr: &str) -> String {
        match self {
            WgslTy::F32 => scalar_expr.to_string(),
            WgslTy::Vec2 => format!("vec2<f32>({scalar_expr})"),
            WgslTy::Vec3 => format!("vec3<f32>({scalar_expr})"),
            WgslTy::Vec4 => format!("vec4<f32>({scalar_expr})"),
            WgslTy::Bool => scalar_expr.to_string(),
        }
    }
}

fn try_compile_wgsl(
    shade: &IrShade,
    slots: &[CompiledSlot],
    uniforms: &[CompiledUniform],
) -> Option<GpuShadePlan> {
    // 1. Collect referenced slots, uniforms, and `uses_local`.
    let mut used_slots = HashSet::new();
    let mut used_uniforms = HashSet::new();
    let mut uses_local = false;
    match shade {
        IrShade::LegacyRgba(comps) => {
            for e in comps {
                collect_ir_refs(e, &mut used_slots, &mut used_uniforms, &mut uses_local);
            }
        }
        IrShade::ColorExpr(e) => {
            collect_ir_refs(e, &mut used_slots, &mut used_uniforms, &mut uses_local);
        }
    }

    // 2. Pack used leaf slots into `ch0..ch3` without straddling `vec4` boundaries.
    let mut sorted_slots: Vec<SlotId> = used_slots.into_iter().collect();
    sorted_slots.sort_unstable();

    let mut leaf_bindings = Vec::new();
    let mut slot_exprs: HashMap<SlotId, (String, WgslTy)> = HashMap::new();
    let mut cur_offset = 0usize;

    for sid in sorted_slots {
        let slot = slots.get(sid)?;
        let lanes = SlotVal::gpu_lanes(&slot.ty)?;
        let wty = WgslTy::from_type(&slot.ty)?;
        // Align so a multi-lane vector doesn't cross a 4-float boundary.
        let rem = cur_offset % 4;
        if rem != 0 && rem + lanes > 4 {
            cur_offset += 4 - rem;
        }
        if cur_offset + lanes > MAX_LEAF_FLOATS {
            return None; // too many leaf channels for 4x vec4 → CPU fallback
        }
        let vec_idx = cur_offset / 4;
        let lane = cur_offset % 4;
        let swiz = swizzle_str(lane, lanes);
        let access = if wty == WgslTy::Bool {
            format!("(ch{vec_idx}.{swiz} != 0.0)")
        } else if lanes == 4 {
            format!("ch{vec_idx}")
        } else {
            format!("ch{vec_idx}.{swiz}")
        };
        leaf_bindings.push(LeafChannelBinding {
            slot_id: sid,
            ty: slot.ty.clone(),
            float_offset: cur_offset,
            lanes,
        });
        slot_exprs.insert(sid, (access, wty));
        cur_offset += lanes;
    }

    // 3. Pack used uniforms into `u.params[vec4_index]`.
    let mut sorted_uniforms: Vec<UniformId> = used_uniforms.into_iter().collect();
    sorted_uniforms.sort_unstable();

    let mut uniform_bindings = Vec::new();
    let mut uniform_exprs: HashMap<UniformId, (String, WgslTy)> = HashMap::new();
    for (vec4_index, uid) in sorted_uniforms.into_iter().enumerate() {
        let uni = uniforms.get(uid)?;
        let wty = WgslTy::from_type(&uni.ty)?;
        let access = match wty {
            WgslTy::F32 => format!("u.params[{vec4_index}].x"),
            WgslTy::Bool => format!("(u.params[{vec4_index}].x != 0.0)"),
            WgslTy::Vec2 => format!("u.params[{vec4_index}].xy"),
            WgslTy::Vec3 => format!("u.params[{vec4_index}].xyz"),
            WgslTy::Vec4 => format!("u.params[{vec4_index}]"),
        };
        uniform_bindings.push(GpuUniformBinding {
            uniform_id: uid,
            ty: uni.ty.clone(),
            vec4_index,
        });
        uniform_exprs.insert(uid, (access, wty));
    }

    let param_vec4_count = uniform_bindings.len().max(1);

    // 4. Emit the `eval_shade(...) -> vec4<f32>` WGSL function body.
    let mut gen = WgslEmitter {
        slot_exprs: &slot_exprs,
        uniform_exprs: &uniform_exprs,
        local_vars: HashMap::new(),
        stmts: Vec::new(),
        tmp_counter: 0,
    };

    let color_expr = match shade {
        IrShade::LegacyRgba([r, g, b, a]) => {
            let (rs, rt) = gen.emit(r)?;
            let (gs, gt) = gen.emit(g)?;
            let (bs, bt) = gen.emit(b)?;
            let (as_, at) = gen.emit(a)?;
            if rt != WgslTy::F32 || gt != WgslTy::F32 || bt != WgslTy::F32 || at != WgslTy::F32 {
                return None;
            }
            format!("vec4<f32>({rs}, {gs}, {bs}, {as_})")
        }
        IrShade::ColorExpr(e) => {
            let (es, et) = gen.emit(e)?;
            match et {
                WgslTy::Vec4 => es,
                WgslTy::Vec3 => format!("vec4<f32>({es}, 1.0)"),
                _ => return None,
            }
        }
    };

    let mut body = String::new();
    for st in &gen.stmts {
        body.push_str("    ");
        body.push_str(st);
        body.push('\n');
    }
    body.push_str(&format!("    return clamp({color_expr}, vec4<f32>(0.0), vec4<f32>(1.0));\n"));

    let used_channel_vec4s = (cur_offset + 3) / 4;

    let mut vs_in_channels = String::new();
    let mut vs_out_channels = String::new();
    let mut vs_copy_channels = String::new();
    let mut call_in_args = Vec::with_capacity(4);
    let mut call_fs_args = Vec::with_capacity(4);
    for k in 0..4 {
        if k < used_channel_vec4s {
            let loc = 3 + k;
            let out_loc = 1 + k;
            vs_in_channels.push_str(&format!("    @location({loc}) ch{k}: vec4<f32>,\n"));
            vs_out_channels.push_str(&format!("    @location({out_loc}) @interpolate(flat) ch{k}: vec4<f32>,\n"));
            vs_copy_channels.push_str(&format!("    out.ch{k} = in.ch{k};\n"));
            call_in_args.push(format!("in.ch{k}"));
            call_fs_args.push(format!("in.ch{k}"));
        } else {
            call_in_args.push("vec4<f32>(0.0)".to_string());
            call_fs_args.push("vec4<f32>(0.0)".to_string());
        }
    }
    let call_in_str = call_in_args.join(", ");
    let call_fs_str = call_fs_args.join(", ");

    let wgsl = if uses_local {
        format!(
r#"struct FrameUniforms {{
    view_xform: vec4<f32>,
    px_info: vec4<f32>,
    params: array<vec4<f32>, {param_vec4_count}>,
}};

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VsIn {{
    @location(0) local_pos: vec2<f32>,
    @location(1) xform0: vec3<f32>,
    @location(2) xform1: vec3<f32>,
{vs_in_channels}    @location(7) prev_pos: vec2<f32>,
    @location(8) next_pos: vec2<f32>,
}};

struct VsOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
{vs_out_channels}}};

{WGSL_DILATE_HELPERS}

fn eval_shade(local_uv: vec2<f32>, ch0: vec4<f32>, ch1: vec4<f32>, ch2: vec4<f32>, ch3: vec4<f32>) -> vec4<f32> {{
{body}}}

@vertex
fn vs_main(in: VsIn) -> VsOut {{
    let ndc = dilate_ndc(in.local_pos, in.prev_pos, in.next_pos, in.xform0, in.xform1);
    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_uv = in.local_pos;
{vs_copy_channels}    return out;
}}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {{
    return eval_shade(in.local_uv, {call_fs_str});
}}
"#)
    } else {
        format!(
r#"struct FrameUniforms {{
    view_xform: vec4<f32>,
    px_info: vec4<f32>,
    params: array<vec4<f32>, {param_vec4_count}>,
}};

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VsIn {{
    @location(0) local_pos: vec2<f32>,
    @location(1) xform0: vec3<f32>,
    @location(2) xform1: vec3<f32>,
{vs_in_channels}    @location(7) prev_pos: vec2<f32>,
    @location(8) next_pos: vec2<f32>,
}};

struct VsOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}};

{WGSL_DILATE_HELPERS}

fn eval_shade(local_uv: vec2<f32>, ch0: vec4<f32>, ch1: vec4<f32>, ch2: vec4<f32>, ch3: vec4<f32>) -> vec4<f32> {{
{body}}}

@vertex
fn vs_main(in: VsIn) -> VsOut {{
    let ndc = dilate_ndc(in.local_pos, in.prev_pos, in.next_pos, in.xform0, in.xform1);
    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.color = eval_shade(in.local_pos, {call_in_str});
    return out;
}}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {{
    return in.color;
}}
"#)
    };

    let mut warped_in_channels = String::new();
    for k in 0..used_channel_vec4s {
        let loc = 2 + k;
        warped_in_channels.push_str(&format!("    @location({loc}) ch{k}: vec4<f32>,\n"));
    }

    let warped_wgsl = if uses_local {
        format!(
r#"struct FrameUniforms {{
    view_xform: vec4<f32>,
    px_info: vec4<f32>,
    params: array<vec4<f32>, {param_vec4_count}>,
}};

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VsIn {{
    @location(0) world_pos: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(6) outward_dir: vec2<f32>,
{warped_in_channels}}};

struct VsOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
{vs_out_channels}}};

fn eval_shade(local_uv: vec2<f32>, ch0: vec4<f32>, ch1: vec4<f32>, ch2: vec4<f32>, ch3: vec4<f32>) -> vec4<f32> {{
{body}}}

fn dilate_warped_ndc(world_pos: vec2<f32>, outward_dir: vec2<f32>) -> vec2<f32> {{
    let ndc = world_pos * u.view_xform.xy + u.view_xform.zw;
    let pad = u.px_info.z;
    if (pad <= 0.0) {{
        return ndc;
    }}
    let half_vp = max(u.px_info.xy * 0.5, vec2<f32>(1.0, 1.0));
    let dir_px = outward_dir * u.view_xform.xy * half_vp;
    let dlen = length(dir_px);
    if (dlen <= 1e-6) {{
        return ndc;
    }}
    return ndc + (dir_px / dlen) * (pad / half_vp);
}}

@vertex
fn vs_main(in: VsIn) -> VsOut {{
    let ndc = dilate_warped_ndc(in.world_pos, in.outward_dir);
    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_uv = in.local_uv;
{vs_copy_channels}    return out;
}}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {{
    return eval_shade(in.local_uv, {call_fs_str});
}}
"#)
    } else {
        format!(
r#"struct FrameUniforms {{
    view_xform: vec4<f32>,
    px_info: vec4<f32>,
    params: array<vec4<f32>, {param_vec4_count}>,
}};

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VsIn {{
    @location(0) world_pos: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(6) outward_dir: vec2<f32>,
{warped_in_channels}}};

struct VsOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}};

fn eval_shade(local_uv: vec2<f32>, ch0: vec4<f32>, ch1: vec4<f32>, ch2: vec4<f32>, ch3: vec4<f32>) -> vec4<f32> {{
{body}}}

fn dilate_warped_ndc(world_pos: vec2<f32>, outward_dir: vec2<f32>) -> vec2<f32> {{
    let ndc = world_pos * u.view_xform.xy + u.view_xform.zw;
    let pad = u.px_info.z;
    if (pad <= 0.0) {{
        return ndc;
    }}
    let half_vp = max(u.px_info.xy * 0.5, vec2<f32>(1.0, 1.0));
    let dir_px = outward_dir * u.view_xform.xy * half_vp;
    let dlen = length(dir_px);
    if (dlen <= 1e-6) {{
        return ndc;
    }}
    return ndc + (dir_px / dlen) * (pad / half_vp);
}}

@vertex
fn vs_main(in: VsIn) -> VsOut {{
    let ndc = dilate_warped_ndc(in.world_pos, in.outward_dir);
    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.color = eval_shade(in.local_uv, {call_in_str});
    return out;
}}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {{
    return in.color;
}}
"#)
    };

    Some(GpuShadePlan {
        wgsl,
        warped_wgsl,
        is_gpu_shaded: true,
        uses_local,
        param_vec4_count,
        used_channel_vec4s,
        uniform_bindings,
        leaf_bindings,
    })
}

fn swizzle_str(lane: usize, lanes: usize) -> &'static str {
    const ALL: &str = "xyzw";
    &ALL[lane..(lane + lanes)]
}

struct WgslEmitter<'a> {
    slot_exprs: &'a HashMap<SlotId, (String, WgslTy)>,
    uniform_exprs: &'a HashMap<UniformId, (String, WgslTy)>,
    local_vars: HashMap<usize, (String, WgslTy)>,
    stmts: Vec<String>,
    tmp_counter: usize,
}

impl<'a> WgslEmitter<'a> {
    fn next_var(&mut self) -> String {
        let id = self.tmp_counter;
        self.tmp_counter += 1;
        format!("_v{id}")
    }

    fn emit(&mut self, expr: &IrExpr) -> Option<(String, WgslTy)> {
        use IrExpr::*;
        match expr {
            Const(v) => match *v {
                SlotVal::Float(f) => Some((fmt_f32(f as f32), WgslTy::F32)),
                SlotVal::Bool(b) => Some((b.to_string(), WgslTy::Bool)),
                SlotVal::Vec2([x, y]) => Some((format!("vec2<f32>({}, {})", fmt_f32(x as f32), fmt_f32(y as f32)), WgslTy::Vec2)),
                SlotVal::Vec3([x, y, z]) => Some((format!("vec3<f32>({}, {}, {})", fmt_f32(x as f32), fmt_f32(y as f32), fmt_f32(z as f32)), WgslTy::Vec3)),
                SlotVal::Vec4([x, y, z, w]) | SlotVal::Color([x, y, z, w]) => Some((
                    format!("vec4<f32>({}, {}, {}, {})", fmt_f32(x as f32), fmt_f32(y as f32), fmt_f32(z as f32), fmt_f32(w as f32)),
                    WgslTy::Vec4,
                )),
                _ => None,
            },
            Slot(sid) => self.slot_exprs.get(sid).cloned(),
            Uniform(uid) => self.uniform_exprs.get(uid).cloned(),
            LocalVar(lid) => self.local_vars.get(lid).cloned(),
            LocalUv => Some(("local_uv".to_string(), WgslTy::Vec2)),

            Vec2(a, b) => {
                let (sa, ta) = self.emit(a)?;
                let (sb, tb) = self.emit(b)?;
                if ta != WgslTy::F32 || tb != WgslTy::F32 { return None; }
                Some((format!("vec2<f32>({sa}, {sb})"), WgslTy::Vec2))
            }
            Vec3(a, b, c) => {
                let (sa, ta) = self.emit(a)?;
                let (sb, tb) = self.emit(b)?;
                let (sc, tc) = self.emit(c)?;
                if ta != WgslTy::F32 || tb != WgslTy::F32 || tc != WgslTy::F32 { return None; }
                Some((format!("vec3<f32>({sa}, {sb}, {sc})"), WgslTy::Vec3))
            }
            Vec4(a, b, c, d) | Rgba4(a, b, c, d) => {
                let (sa, ta) = self.emit(a)?;
                let (sb, tb) = self.emit(b)?;
                let (sc, tc) = self.emit(c)?;
                let (sd, td) = self.emit(d)?;
                if ta != WgslTy::F32 || tb != WgslTy::F32 || tc != WgslTy::F32 || td != WgslTy::F32 { return None; }
                Some((format!("vec4<f32>({sa}, {sb}, {sc}, {sd})"), WgslTy::Vec4))
            }
            Rgb(r, g, b) => {
                let (sr, tr) = self.emit(r)?;
                let (sg, tg) = self.emit(g)?;
                let (sb, tb) = self.emit(b)?;
                if tr != WgslTy::F32 || tg != WgslTy::F32 || tb != WgslTy::F32 { return None; }
                Some((format!("vec4<f32>({sr}, {sg}, {sb}, 1.0)"), WgslTy::Vec4))
            }
            Rgba2(c, a) => {
                let (sc, tc) = self.emit(c)?;
                let (sa, ta) = self.emit(a)?;
                if ta != WgslTy::F32 { return None; }
                match tc {
                    WgslTy::Vec4 => Some((format!("vec4<f32>(({sc}).xyz, {sa})"), WgslTy::Vec4)),
                    WgslTy::Vec3 => Some((format!("vec4<f32>({sc}, {sa})"), WgslTy::Vec4)),
                    _ => None,
                }
            }

            Swizzle(base, comp) => {
                let (sb, tb) = self.emit(base)?;
                if matches!(tb, WgslTy::F32 | WgslTy::Bool) { return None; }
                let ch = ["x", "y", "z", "w"][(*comp as usize).min(3)];
                Some((format!("({sb}).{ch}"), WgslTy::F32))
            }

            Neg(e) => {
                let (se, te) = self.emit(e)?;
                if te == WgslTy::Bool { return None; }
                Some((format!("(-({se}))"), te))
            }
            Not(e) => {
                let (se, te) = self.emit(e)?;
                if te != WgslTy::Bool { return None; }
                Some((format!("(!({se}))"), WgslTy::Bool))
            }

            Add(a, b) => self.emit_binop(a, b, "+"),
            Sub(a, b) => self.emit_binop(a, b, "-"),
            Mul(a, b) => self.emit_binop(a, b, "*"),
            Div(a, b) => self.emit_binop(a, b, "/"),

            Lt(a, b) => self.emit_cmp(a, b, "<"),
            Gt(a, b) => self.emit_cmp(a, b, ">"),
            Le(a, b) => self.emit_cmp(a, b, "<="),
            Ge(a, b) => self.emit_cmp(a, b, ">="),
            Eq(a, b) => self.emit_cmp(a, b, "=="),
            Ne(a, b) => self.emit_cmp(a, b, "!="),

            And(a, b) => {
                let (sa, ta) = self.emit(a)?;
                let (sb, tb) = self.emit(b)?;
                if ta != WgslTy::Bool || tb != WgslTy::Bool { return None; }
                Some((format!("(({sa}) && ({sb}))"), WgslTy::Bool))
            }
            Or(a, b) => {
                let (sa, ta) = self.emit(a)?;
                let (sb, tb) = self.emit(b)?;
                if ta != WgslTy::Bool || tb != WgslTy::Bool { return None; }
                Some((format!("(({sa}) || ({sb}))"), WgslTy::Bool))
            }

            // NullCoalesce: in GPU shade, values are non-null (verified by normalizer)
            NullCoalesce(x, _) => self.emit(x),

            Sin(e) => {
                let (se, te) = self.emit(e)?;
                if te == WgslTy::Bool { return None; }
                Some((format!("sin(({se}) * 0.01745329252)"), te))
            }
            Cos(e) => {
                let (se, te) = self.emit(e)?;
                if te == WgslTy::Bool { return None; }
                Some((format!("cos(({se}) * 0.01745329252)"), te))
            }
            Exp(e) => {
                let (se, te) = self.emit(e)?;
                if te == WgslTy::Bool { return None; }
                Some((format!("exp({se})"), te))
            }
            Sqrt(e) => {
                let (se, te) = self.emit(e)?;
                if te == WgslTy::Bool { return None; }
                let zero = te.broadcast("0.0");
                Some((format!("sqrt(max({se}, {zero}))"), te))
            }
            Abs(e) => {
                let (se, te) = self.emit(e)?;
                if te == WgslTy::Bool { return None; }
                Some((format!("abs({se})"), te))
            }
            Log(e) => {
                let (se, te) = self.emit(e)?;
                if te == WgslTy::Bool { return None; }
                let eps = te.broadcast("1e-30");
                Some((format!("log(max({se}, {eps}))"), te))
            }
            Length(e) => {
                let (se, te) = self.emit(e)?;
                match te {
                    WgslTy::F32 => Some((format!("abs({se})"), WgslTy::F32)),
                    WgslTy::Vec2 | WgslTy::Vec3 | WgslTy::Vec4 => Some((format!("length({se})"), WgslTy::F32)),
                    WgslTy::Bool => None,
                }
            }
            Dot(a, b) => {
                let (sa, ta) = self.emit(a)?;
                let (sb, tb) = self.emit(b)?;
                if ta != tb || ta == WgslTy::Bool { return None; }
                if ta == WgslTy::F32 {
                    Some((format!("(({sa}) * ({sb}))"), WgslTy::F32))
                } else {
                    Some((format!("dot({sa}, {sb})"), WgslTy::F32))
                }
            }
            Min(a, b) => self.emit_vec_fn2(a, b, "min"),
            Max(a, b) => self.emit_vec_fn2(a, b, "max"),

            Lerp(a, b, t) => {
                let (sa, ta) = self.emit(a)?;
                let (sb, tb) = self.emit(b)?;
                let (st, tt) = self.emit(t)?;
                if ta != tb || ta == WgslTy::Bool { return None; }
                let t_expr = if tt == ta {
                    st
                } else if tt == WgslTy::F32 {
                    ta.broadcast(&st)
                } else {
                    return None;
                };
                Some((format!("mix({sa}, {sb}, {t_expr})"), ta))
            }
            Clamp(x, lo, hi) => {
                let (sx, tx) = self.emit(x)?;
                let (slo, tlo) = self.emit(lo)?;
                let (shi, thi) = self.emit(hi)?;
                if tx == WgslTy::Bool { return None; }
                let lo_e = if tlo == tx { slo } else if tlo == WgslTy::F32 { tx.broadcast(&slo) } else { return None };
                let hi_e = if thi == tx { shi } else if thi == WgslTy::F32 { tx.broadcast(&shi) } else { return None };
                Some((format!("clamp({sx}, {lo_e}, {hi_e})"), tx))
            }
            Smoothstep(e0, e1, x) => {
                let (s0, t0) = self.emit(e0)?;
                let (s1, t1) = self.emit(e1)?;
                let (sx, tx) = self.emit(x)?;
                if t0 != WgslTy::F32 || t1 != WgslTy::F32 || tx != WgslTy::F32 { return None; }
                Some((format!("smoothstep({s0}, {s1}, {sx})"), WgslTy::F32))
            }
            If { cond, then_e, else_e } => {
                let (sc, tc) = self.emit(cond)?;
                let (st, tt) = self.emit(then_e)?;
                let (se, te) = self.emit(else_e)?;
                if tc != WgslTy::Bool || tt != te { return None; }
                Some((format!("select({se}, {st}, {sc})"), tt))
            }
            Block { lets, expr } => {
                for (lid, val_ir) in lets {
                    let (sv, tv) = self.emit(val_ir)?;
                    let vname = self.next_var();
                    self.stmts.push(format!("let {vname}: {} = {sv};", tv.wgsl_name()));
                    self.local_vars.insert(*lid, (vname, tv));
                }
                self.emit(expr)
            }

            // Unsupported in GPU shade → gracefully fall back to CPU shade!
            PosX | PosY | Scale | Orientation | Shear | Stretch | Depth | Random
            | ChildIndex | ChildOrientation | Compose(..) | Inverse(..)
            | ListLit(..) | ListIndex(..) | ListLen(..) | ListConcat(..) | ListAppend(..) => None,
        }
    }

    fn emit_binop(&mut self, a: &IrExpr, b: &IrExpr, op: &str) -> Option<(String, WgslTy)> {
        let (sa, ta) = self.emit(a)?;
        let (sb, tb) = self.emit(b)?;
        if ta == WgslTy::Bool || tb == WgslTy::Bool { return None; }
        if ta == tb {
            Some((format!("(({sa}) {op} ({sb}))"), ta))
        } else if tb == WgslTy::F32 {
            let rhs = if op == "*" || op == "/" { sb } else { ta.broadcast(&sb) };
            Some((format!("(({sa}) {op} ({rhs}))"), ta))
        } else if ta == WgslTy::F32 {
            let lhs = if op == "*" { sa } else { tb.broadcast(&sa) };
            Some((format!("(({lhs}) {op} ({sb}))"), tb))
        } else {
            None
        }
    }

    fn emit_vec_fn2(&mut self, a: &IrExpr, b: &IrExpr, func: &str) -> Option<(String, WgslTy)> {
        let (sa, ta) = self.emit(a)?;
        let (sb, tb) = self.emit(b)?;
        if ta == WgslTy::Bool || tb == WgslTy::Bool { return None; }
        if ta == tb {
            Some((format!("{func}({sa}, {sb})"), ta))
        } else if tb == WgslTy::F32 {
            Some((format!("{func}({sa}, {})", ta.broadcast(&sb)), ta))
        } else if ta == WgslTy::F32 {
            Some((format!("{func}({}, {sb})", tb.broadcast(&sa)), tb))
        } else {
            None
        }
    }

    fn emit_cmp(&mut self, a: &IrExpr, b: &IrExpr, op: &str) -> Option<(String, WgslTy)> {
        let (sa, ta) = self.emit(a)?;
        let (sb, tb) = self.emit(b)?;
        if ta != tb { return None; }
        if ta != WgslTy::F32 && !matches!(op, "==" | "!=") { return None; }
        Some((format!("(({sa}) {op} ({sb}))"), WgslTy::Bool))
    }
}

fn fmt_f32(f: f32) -> String {
    if !f.is_finite() {
        return "0.0".to_string();
    }
    let s = format!("{f:?}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

/// Pack a `SlotVal` into 4 `f32` lanes for a GPU uniform buffer slot.
pub fn pack_uniform_vec4(val: &SlotVal) -> [f32; 4] {
    match *val {
        SlotVal::Float(f) => [f as f32, 0.0, 0.0, 0.0],
        SlotVal::Bool(b) => [if b { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        SlotVal::Vec2([x, y]) => [x as f32, y as f32, 0.0, 0.0],
        SlotVal::Vec3([x, y, z]) => [x as f32, y as f32, z as f32, 0.0],
        SlotVal::Vec4([x, y, z, w]) | SlotVal::Color([x, y, z, w]) => [x as f32, y as f32, z as f32, w as f32],
        _ => [0.0; 4],
    }
}

/// Pack a `SlotVal` into `out[offset..offset+lanes]`.
pub fn pack_leaf_slot(val: &SlotVal, offset: usize, lanes: usize, out: &mut [f32; MAX_LEAF_FLOATS]) {
    match (val, lanes) {
        (SlotVal::Float(f), 1) => { out[offset] = *f as f32; }
        (SlotVal::Bool(b), 1) => { out[offset] = if *b { 1.0 } else { 0.0 }; }
        (SlotVal::Vec2([x, y]), 2) => {
            out[offset] = *x as f32;
            out[offset + 1] = *y as f32;
        }
        (SlotVal::Vec3([x, y, z]), 3) => {
            out[offset] = *x as f32;
            out[offset + 1] = *y as f32;
            out[offset + 2] = *z as f32;
        }
        (SlotVal::Vec4([x, y, z, w]) | SlotVal::Color([x, y, z, w]), 4) => {
            out[offset] = *x as f32;
            out[offset + 1] = *y as f32;
            out[offset + 2] = *z as f32;
            out[offset + 3] = *w as f32;
        }
        _ => {}
    }
}
