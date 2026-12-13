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
    CompiledProgram, EvalViewport, FastEvalConfig, RenderBatches, SizeMetric, SlotVal,
    TileInstance, WarpedVertex,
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
/// `world_pos (8 B) + local_uv (8 B) + used_channel_vec4s * 16 B` = 16 / 32 / 48 / 64 / 80 bytes.
#[inline]
pub fn warped_vertex_stride_bytes(used_channel_vec4s: usize) -> usize {
    16 + 16 * used_channel_vec4s.min(4)
}

/// Pack `verts` into tight `4 + 4 * used_channel_vec4s` f32s per vertex using `scratch`.
fn pack_warped_vertices_compact<'a>(
    verts: &[WarpedVertex],
    used_channel_vec4s: usize,
    scratch: &'a mut Vec<f32>,
) -> &'a [u8] {
    let ch_vec4s = used_channel_vec4s.min(4);
    let ch_floats = ch_vec4s * 4;
    let floats_per_v = 4 + ch_floats;
    scratch.clear();
    scratch.reserve(verts.len() * floats_per_v);
    for v in verts {
        scratch.extend_from_slice(&v.world_pos);
        scratch.extend_from_slice(&v.local_uv);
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

/// Persistent GPU resources stored inside `egui_wgpu::CallbackResources`.
pub struct FracGpuResources {
    target_format: wgpu::TextureFormat,
    program_id: u64,
    batches_id: u64,
    pipeline: Option<wgpu::RenderPipeline>,
    warped_pipeline: Option<wgpu::RenderPipeline>,
    bind_group: Option<wgpu::BindGroup>,
    uniform_buf: Option<wgpu::Buffer>,
    param_vec4_count: usize,
    used_channel_vec4s: usize,
    tile_meshes: Vec<TileGpuMesh>,
    warped_vb: Option<wgpu::Buffer>,
    warped_vb_cap: usize,
    warped_ib: Option<wgpu::Buffer>,
    warped_ib_cap: usize,
    warped_index_count: u32,
    pack_scratch: Vec<f32>,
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
            param_vec4_count: 1,
            used_channel_vec4s: 4,
            tile_meshes: Vec::new(),
            warped_vb: None,
            warped_vb_cap: 0,
            warped_ib: None,
            warped_ib_cap: 0,
            warped_index_count: 0,
            pack_scratch: Vec::new(),
        }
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

        self.pipeline = Some(pipeline);
        self.warped_pipeline = Some(warped_pipeline);
        self.bind_group = Some(bind_group);
        self.uniform_buf = Some(uniform_buf);
        self.tile_meshes = tile_meshes;
        self.warped_index_count = 0;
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

        // Upload tessellated warped/curved mesh vertices & indices (if any)
        if !batches.warped_indices.is_empty() && !batches.warped_vertices.is_empty() {
            let v_stride = warped_vertex_stride_bytes(ch_vec4s);
            let v_count = batches.warped_vertices.len();
            let i_count = batches.warped_indices.len();
            let v_bytes = pack_warped_vertices_compact(
                &batches.warped_vertices,
                ch_vec4s,
                &mut self.pack_scratch,
            );
            let i_bytes: &[u8] = bytemuck::cast_slice(&batches.warped_indices);

            if v_count <= self.warped_vb_cap && self.warped_vb.is_some() {
                queue.write_buffer(self.warped_vb.as_ref().unwrap(), 0, v_bytes);
            } else {
                let cap = v_count.next_power_of_two().max(256);
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frac_warped_vb"),
                    size: (cap * v_stride) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&buf, 0, v_bytes);
                self.warped_vb = Some(buf);
                self.warped_vb_cap = cap;
            }

            if i_count <= self.warped_ib_cap && self.warped_ib.is_some() {
                queue.write_buffer(self.warped_ib.as_ref().unwrap(), 0, i_bytes);
            } else {
                let cap = i_count.next_power_of_two().max(256);
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frac_warped_ib"),
                    size: (cap * std::mem::size_of::<u32>()) as u64,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&buf, 0, i_bytes);
                self.warped_ib = Some(buf);
                self.warped_ib_cap = cap;
            }

            self.warped_index_count = i_count as u32;
        } else {
            self.warped_index_count = 0;
        }
    }

    fn draw_all(&self, rpass: &mut wgpu::RenderPass<'_>) {
        let (Some(pipeline), Some(bg)) = (&self.pipeline, &self.bind_group) else { return };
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
        if self.warped_index_count > 0 {
            if let (Some(wp), Some(vb), Some(ib)) =
                (&self.warped_pipeline, &self.warped_vb, &self.warped_ib)
            {
                rpass.set_pipeline(wp);
                rpass.set_bind_group(0, bg, &[]);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.warped_index_count, 0, 0..1);
            }
        }
    }

    fn write_uniforms(
        &self,
        queue: &wgpu::Queue,
        view_xform: [f32; 4],
        px_info: [f32; 4],
        params: &[[f32; 4]],
    ) {
        let Some(buf) = &self.uniform_buf else { return };
        let mut data = Vec::with_capacity(2 + self.param_vec4_count);
        data.push(view_xform);
        data.push(px_info);
        for i in 0..self.param_vec4_count {
            data.push(params.get(i).copied().unwrap_or([0.0; 4]));
        }
        queue.write_buffer(buf, 0, bytemuck::cast_slice(&data));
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
}

impl egui_wgpu::CallbackTrait for FracPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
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
        res.write_uniforms(queue, self.view_xform, self.px_info, &self.gpu_params);
        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<FracGpuResources>() else { return };
        res.draw_all(render_pass);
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

    const ALL_WARPED_ATTRS: [wgpu::VertexAttribute; 6] = [
        wgpu::VertexAttribute { offset: 0,  shader_location: 0, format: wgpu::VertexFormat::Float32x2 },
        wgpu::VertexAttribute { offset: 8,  shader_location: 1, format: wgpu::VertexFormat::Float32x2 },
        wgpu::VertexAttribute { offset: 16, shader_location: 2, format: wgpu::VertexFormat::Float32x4 },
        wgpu::VertexAttribute { offset: 32, shader_location: 3, format: wgpu::VertexFormat::Float32x4 },
        wgpu::VertexAttribute { offset: 48, shader_location: 4, format: wgpu::VertexFormat::Float32x4 },
        wgpu::VertexAttribute { offset: 64, shader_location: 5, format: wgpu::VertexFormat::Float32x4 },
    ];
    let attr_count = 2 + used_channel_vec4s.min(4);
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
