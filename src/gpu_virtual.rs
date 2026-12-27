//! GPU execution for virtual geometry + virtual texturing
//! and the frame-graph node that consumes the CPU policy
//! layers (v0.14.0, engine Track B).
//!
//! What was CPU-policy-only in v0.13.0 runs on the device
//! here:
//! - [`ClusterCullPass`] dispatches `CLUSTER_CULL_WGSL`
//!   (frustum + projected-error + Hi-Z occlusion) over a
//!   LOD cut and compacts the survivors into indexed
//!   indirect-draw arguments a render pass can consume
//!   with `multi_draw_indexed_indirect`.
//! - [`VirtualTextureGpu`] owns the physical atlas texture,
//!   uploads decoded pages (PNG/JPEG via the `image` crate
//!   or raw RGBA, border-replicated) into allocator slots,
//!   and dispatches `VIRTUAL_TEXTURE_WGSL`'s `vt_resolve`
//!   compute entry: page-table resolve + feedback append.
//! - [`VirtualizedFrameGraph`] is the frame-graph node:
//!   CPU policy decides (streaming LOD cut + page residency
//!   plan, HLOD cell representation with hysteresis, Hi-Z
//!   batch occlusion, upload-queue byte budget), GPU
//!   passes execute (cull, indirect compaction, VT
//!   resolve), feedback returns to the CPU allocator.
//! - [`validate_wgsl`] runs naga parse + validation over
//!   generated WGSL (shader graph modules and every public
//!   engine WGSL constant) so codegen bugs fail tests, not
//!   devices.
//!
//! v0.17.0: the atlas is block-compressed when the device
//! supports it — BC3 pages transcoded on upload by
//! `block_compression` (BC1 selectable), ASTC 4x4 pages
//! uploaded pre-encoded from cook (no ASTC encoder in the
//! engine yet; selection labels that fallback honestly),
//! RGBA8 otherwise. Hi-Z is generated on GPU from the
//! previous frame's depth buffer (`depth_pyramid_gpu`)
//! when the caller supplies it; the CPU pyramid upload
//! remains the labeled fallback.
//!
//! Honest limits: readback APIs (`*_blocking`) stall the
//! queue and exist for tests/tools/benchmarks — the frame
//! path encodes into the caller's command encoder and
//! never reads back. No adapter = honest `Err`, never a
//! fake success. GF65 proof still owed; CI runs these
//! passes on llvmpipe.

use std::collections::HashMap;

use wgpu::util::DeviceExt;

use crate::block_compression::{
    decode_bc1_image, decode_bc3_image, encode_bc1_image, encode_bc3_image, select_atlas_format,
    validate_compressed_payload, AtlasFormat, AtlasKnobs, EncodeEffort,
};
use crate::depth_pyramid_gpu::{DepthPyramidKnobs, GpuDepthPyramid};
use crate::math3::{Vec2, Vec3};
use crate::mesh::Mat4;
use crate::streaming_maturity::{
    cell_representation, plan_hlod_cell, CellRepresentation, DepthPyramid, HlodCell, ScreenAabb,
    StreamingCounters, StreamingQuality, UploadQueue,
};
use crate::virtual_geometry::{
    plan_streaming, select_lod_cut_culled, Cluster, ClusterDag, LodCut, PageCache, PageInfo, Plane,
    StreamingPlan, CLUSTER_CULL_WGSL,
};
use crate::virtual_texture::{
    PageId, RequestOutcome, VirtualTextureConfig, VirtualTextureDesc, VirtualTextureSystem,
    VIRTUAL_TEXTURE_WGSL,
};

// ---------------------------------------------------------------- naga validation

/// Parse + validate WGSL with naga (the same front-end
/// wgpu uses). Returns the diagnostic on failure.
pub fn validate_wgsl(source: &str) -> Result<(), String> {
    let module =
        wgpu::naga::front::wgsl::parse_str(source).map_err(|e| format!("wgsl parse: {e}"))?;
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("wgsl validate: {e}"))?;
    Ok(())
}

/// Every public WGSL constant in the engine, by name, for
/// validation harnesses. Fragments that splice into other
/// shaders are included only when they are complete
/// modules (bindings declared).
pub fn engine_wgsl_modules() -> Vec<(&'static str, &'static str)> {
    vec![
        ("cluster_cull", CLUSTER_CULL_WGSL),
        ("virtual_texture", VIRTUAL_TEXTURE_WGSL),
        ("cluster_assign", crate::clustered::CLUSTER_ASSIGN_WGSL),
        ("probe_gi", crate::probe_gi::PROBE_GI_WGSL),
        ("skinning", crate::skinning::WGSL_SKINNING),
        ("ssr", crate::ssr::SSR_WGSL),
        (
            "volumetric",
            crate::reflection_volumetric::VOLUMETRIC_SHADER,
        ),
        (
            "vol_composite",
            crate::reflection_volumetric::VOL_COMPOSITE_SHADER,
        ),
        ("mip", crate::reflection_volumetric::MIP_SHADER),
        ("indirect_compact", INDIRECT_COMPACT_WGSL),
        ("depth_copy", crate::depth_pyramid_gpu::DEPTH_COPY_WGSL),
        (
            "depth_copy_float",
            crate::depth_pyramid_gpu::DEPTH_COPY_FLOAT_WGSL,
        ),
        (
            "depth_downsample",
            crate::depth_pyramid_gpu::DEPTH_DOWNSAMPLE_WGSL,
        ),
    ]
}

/// Validate a shader-graph material module end to end:
/// graph -> WGSL module -> naga.
pub fn validate_shader_graph(
    graph: &crate::shader_graph::ShaderGraph,
    group: u32,
) -> Result<String, String> {
    let wgsl = graph
        .compile_module(group)
        .map_err(|e| format!("shader graph compile: {e:?}"))?;
    validate_wgsl(&wgsl)?;
    Ok(wgsl)
}

// ---------------------------------------------------------------- shared helpers

fn storage_buffer<T: Copy>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra_usage,
    })
}

fn readback<T: Copy + Default>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, String> {
    let size = (count * std::mem::size_of::<T>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sevyn-readback"),
        size: size.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sevyn-readback"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..size);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| "gpu readback channel closed".to_string())?
        .map_err(|e| format!("gpu readback map failed: {e:?}"))?;
    let data = slice.get_mapped_range();
    let mut out = vec![T::default(); count];
    let out_bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, size as usize) };
    out_bytes.copy_from_slice(&data[..size as usize]);
    drop(data);
    staging.unmap();
    Ok(out)
}

// ---------------------------------------------------------------- cluster cull

/// GPU cluster record; layout must match `GpuCluster` in
/// `CLUSTER_CULL_WGSL` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuClusterInput {
    pub bounds_center: [f32; 3],
    pub bounds_radius: f32,
    pub geometric_error: f32,
    pub triangle_count: u32,
    pub page_id: u32,
    pub _pad: u32,
}

impl From<&Cluster> for GpuClusterInput {
    fn from(c: &Cluster) -> Self {
        Self {
            bounds_center: c.bounds_center.to_array(),
            bounds_radius: c.bounds_radius,
            geometric_error: c.geometric_error,
            triangle_count: c.triangle_count() as u32,
            page_id: c.page_id,
            _pad: 0,
        }
    }
}

/// Cull uniform block; layout must match `CullParams` in
/// `CLUSTER_CULL_WGSL` (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CullParams {
    pub view_proj: Mat4,
    pub camera_pos: [f32; 3],
    pub error_threshold_px: f32,
    pub proj_factor: f32,
    pub cluster_count: u32,
    pub screen_size: [f32; 2],
    pub hiz_levels: u32,
    pub hiz_enabled: u32,
    pub _pad: [f32; 2],
}

impl CullParams {
    /// `proj_factor` converts geometric error to pixels:
    /// `error_px = error * proj_factor / distance` with
    /// `proj_factor = screen_h / (2 * tan(fov_y / 2))`,
    /// matching `virtual_geometry::projected_error_px`.
    pub fn new(
        view_proj: Mat4,
        camera_pos: Vec3,
        screen_size: [f32; 2],
        fov_y_rad: f32,
        error_threshold_px: f32,
        cluster_count: u32,
    ) -> Self {
        Self {
            view_proj,
            camera_pos: camera_pos.to_array(),
            error_threshold_px,
            proj_factor: screen_size[1] / (2.0 * (fov_y_rad * 0.5).tan().max(1e-4)),
            cluster_count,
            screen_size,
            hiz_levels: 0,
            hiz_enabled: 0,
            _pad: [0.0; 2],
        }
    }
}

const _: () = assert!(std::mem::size_of::<GpuClusterInput>() == 32);
const _: () = assert!(std::mem::size_of::<CullParams>() == 112);

/// Indirect compaction: draw_list + per-cluster indexed
/// indirect args -> compacted args for
/// `multi_draw_indexed_indirect`.
pub const INDIRECT_COMPACT_WGSL: &str = r#"
// Sevyn virtual geometry: compact culled clusters into
// indexed indirect draw arguments.
struct CompactParams {
    cluster_count: u32,
    _pad: vec3<u32>,
};
@group(0) @binding(0) var<uniform> params: CompactParams;
@group(0) @binding(1) var<storage, read> draw_list: array<u32>;
@group(0) @binding(2) var<storage, read> draw_count: atomic<u32>;
@group(0) @binding(3) var<storage, read> cluster_args: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> indirect_args: array<vec4<u32>>;

@compute @workgroup_size(64)
fn compact_indirect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    let count = min(atomicLoad(&draw_count), params.cluster_count);
    if (slot >= count) { return; }
    let cluster = draw_list[slot];
    if (cluster >= params.cluster_count) { return; }
    // cluster_args / indirect_args pack DrawIndexedIndirect
    // as (index_count, instance_count, first_index,
    // base_vertex|first_instance packed by host in w).
    indirect_args[slot] = cluster_args[cluster];
}
"#;

/// CPU mirror of indirect compaction (tests, tools, and
/// the no-GPU fallback path): survivors' args in draw-list
/// order.
pub fn compact_indirect_args_cpu(draw_list: &[u32], cluster_args: &[[u32; 4]]) -> Vec<[u32; 4]> {
    draw_list
        .iter()
        .filter_map(|&i| cluster_args.get(i as usize).copied())
        .collect()
}

/// Buffers produced by one cull encode, consumed by the
/// render pass (indirect args + count) or read back by
/// tools.
pub struct CullBuffers {
    pub draw_list: wgpu::Buffer,
    pub draw_count: wgpu::Buffer,
    pub indirect_args: wgpu::Buffer,
    pub cluster_count: u32,
}

/// GPU cluster culling pass (pipeline owner).
pub struct ClusterCullPass {
    cull_pipeline: wgpu::ComputePipeline,
    compact_pipeline: wgpu::ComputePipeline,
    dummy_hiz_view: wgpu::TextureView,
}

impl ClusterCullPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-cluster-cull"),
            source: wgpu::ShaderSource::Wgsl(CLUSTER_CULL_WGSL.into()),
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sevyn-cluster-cull"),
            layout: None,
            module: &cull_shader,
            entry_point: Some("cluster_cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let compact_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-indirect-compact"),
            source: wgpu::ShaderSource::Wgsl(INDIRECT_COMPACT_WGSL.into()),
        });
        let compact_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sevyn-indirect-compact"),
            layout: None,
            module: &compact_shader,
            entry_point: Some("compact_indirect"),
            compilation_options: Default::default(),
            cache: None,
        });
        let dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-hiz-dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        Self {
            cull_pipeline,
            compact_pipeline,
            dummy_hiz_view: dummy.create_view(&Default::default()),
        }
    }

    /// Upload a CPU depth pyramid as the Hi-Z texture
    /// (R32Float, one mip per pyramid level).
    pub fn upload_hiz(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pyramid: &DepthPyramid,
    ) -> wgpu::Texture {
        let (w, h, _) = pyramid.levels[0];
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-hiz"),
            size: wgpu::Extent3d {
                width: w as u32,
                height: h as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: pyramid.levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, (lw, lh, data)) in pyramid.levels.iter().enumerate() {
            // GPU mip dims are base >> level; the CPU
            // pyramid ceil-halves. Copy the intersection
            // (edge texels differ by at most one row/col).
            let mip_w = (w >> level).max(1);
            let mip_h = (h >> level).max(1);
            let copy_w = (*lw).min(mip_w);
            let copy_h = (*lh).min(mip_h);
            let mut cropped = vec![0.0f32; mip_w * mip_h];
            for y in 0..copy_h {
                for x in 0..copy_w {
                    cropped[y * mip_w + x] = data[y * lw + x];
                }
            }
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(cropped.as_ptr() as *const u8, cropped.len() * 4)
            };
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mip_w as u32 * 4),
                    rows_per_image: Some(mip_h as u32),
                },
                wgpu::Extent3d {
                    width: mip_w as u32,
                    height: mip_h as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
        texture
    }

    /// Encode cull + indirect compaction into `encoder`.
    /// `cluster_args[i]` is cluster i's indexed indirect
    /// args packed as `[index_count, instance_count,
    /// first_index, base_vertex_bits]` (host packs
    /// base_vertex/first_instance per its draw layout).
    /// `hiz` overrides the dummy texture and enables the
    /// Hi-Z test with `hiz_levels` mips.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        clusters: &[GpuClusterInput],
        cluster_args: &[[u32; 4]],
        mut params: CullParams,
        hiz: Option<(&wgpu::TextureView, u32)>,
    ) -> CullBuffers {
        let count = clusters.len() as u32;
        params.cluster_count = count;
        match hiz {
            Some((_, levels)) => {
                params.hiz_enabled = 1;
                params.hiz_levels = levels;
            }
            None => {
                params.hiz_enabled = 0;
                params.hiz_levels = 0;
            }
        }
        let params_buf = storage_buffer(
            device,
            "sevyn-cull-params",
            &[params],
            wgpu::BufferUsages::UNIFORM,
        );
        // Uniform buffers need UNIFORM usage; recreate with
        // the right usage (storage_buffer adds STORAGE,
        // which uniform binding also accepts in wgpu when
        // the layout is inferred from the shader).
        // Empty cut still needs a valid (dummy) binding;
        // params.cluster_count = 0 makes the dispatch a no-op.
        let dummy_cluster = [GpuClusterInput::default()];
        let clusters_slice: &[GpuClusterInput] = if clusters.is_empty() {
            &dummy_cluster
        } else {
            clusters
        };
        let clusters_buf = storage_buffer(
            device,
            "sevyn-clusters",
            clusters_slice,
            wgpu::BufferUsages::empty(),
        );
        let draw_list = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sevyn-draw-list"),
            size: (count.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_count = storage_buffer(
            device,
            "sevyn-draw-count",
            &[0u32],
            wgpu::BufferUsages::COPY_SRC,
        );
        let hiz_view = match hiz {
            Some((view, _)) => view,
            None => &self.dummy_hiz_view,
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sevyn-cluster-cull"),
            layout: &self.cull_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: clusters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: draw_list.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: draw_count.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(hiz_view),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sevyn-cluster-cull"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cull_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(count.div_ceil(64).max(1), 1, 1);
        }
        // Indirect compaction.
        let dummy_arg = [[0u32; 4]];
        let args_slice: &[[u32; 4]] = if cluster_args.is_empty() {
            &dummy_arg
        } else {
            cluster_args
        };
        let args_buf = storage_buffer(
            device,
            "sevyn-cluster-args",
            args_slice,
            wgpu::BufferUsages::empty(),
        );
        let indirect_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sevyn-indirect-args"),
            size: (count.max(1) * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // 32 bytes: vec3<u32> pad aligns to 16 in uniform
        // address space, so the struct is 32 bytes.
        let compact_params = storage_buffer(
            device,
            "sevyn-compact-params",
            &[[count, 0, 0, 0, 0, 0, 0, 0]],
            wgpu::BufferUsages::UNIFORM,
        );
        let compact_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sevyn-indirect-compact"),
            layout: &self.compact_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: compact_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: draw_list.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: draw_count.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: indirect_args.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sevyn-indirect-compact"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compact_pipeline);
            pass.set_bind_group(0, &compact_bind, &[]);
            pass.dispatch_workgroups(count.div_ceil(64).max(1), 1, 1);
        }
        let _ = queue;
        CullBuffers {
            draw_list,
            draw_count,
            indirect_args,
            cluster_count: count,
        }
    }

    /// Blocking cull for tests/tools: returns surviving
    /// cluster indices, sorted (GPU atomic append order is
    /// nondeterministic; sorting makes tool output stable).
    pub fn cull_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        clusters: &[GpuClusterInput],
        params: CullParams,
        hiz: Option<(&wgpu::TextureView, u32)>,
    ) -> Result<Vec<u32>, String> {
        let args: Vec<[u32; 4]> = clusters
            .iter()
            .map(|c| [c.triangle_count * 3, 1, 0, 0])
            .collect();
        let mut encoder = device.create_command_encoder(&Default::default());
        let buffers = self.encode(device, queue, &mut encoder, clusters, &args, params, hiz);
        queue.submit([encoder.finish()]);
        let count = readback::<u32>(device, queue, &buffers.draw_count, 1)?[0] as usize;
        let mut drawn = readback::<u32>(device, queue, &buffers.draw_list, clusters.len())?;
        drawn.truncate(count.min(clusters.len()));
        drawn.sort_unstable();
        Ok(drawn)
    }
}

// ---------------------------------------------------------------- virtual texture GPU

/// Page payload as provided by cook/host.
#[derive(Clone, Debug)]
pub enum PagePayload {
    /// Raw RGBA8 inner-page texels (inner_page_size^2 * 4).
    RawRgba(Vec<u8>),
    /// Encoded image (PNG/JPEG) of the inner page; decoded
    /// and resized to the inner page size on upload.
    Encoded(Vec<u8>),
    /// Pre-encoded BC3 full page (page_size^2 texels,
    /// border included) from cook.
    Bc3(Vec<u8>),
    /// Pre-encoded ASTC 4x4 full page from cook. The
    /// engine has no ASTC encoder/decoder yet: this only
    /// uploads into an ASTC atlas, anything else is an
    /// honest error, never a silent drop.
    Astc4x4(Vec<u8>),
}

/// Expand inner-page RGBA texels to a full page with
/// border replication (edge texels duplicated into the
/// gutter so bilinear filtering does not bleed).
pub fn expand_page_border(
    inner_rgba: &[u8],
    inner_size: u32,
    page_size: u32,
    border: u32,
) -> Result<Vec<u8>, String> {
    let inner = inner_size as usize;
    if inner_rgba.len() != inner * inner * 4 {
        return Err(format!(
            "page payload {} bytes, expected {} ({}x{} RGBA)",
            inner_rgba.len(),
            inner * inner * 4,
            inner,
            inner
        ));
    }
    let page = page_size as usize;
    let border = border as usize;
    let mut out = vec![0u8; page * page * 4];
    for y in 0..page {
        let sy = y.saturating_sub(border).min(inner - 1);
        for x in 0..page {
            let sx = x.saturating_sub(border).min(inner - 1);
            let src = (sy * inner + sx) * 4;
            let dst = (y * page + x) * 4;
            out[dst..dst + 4].copy_from_slice(&inner_rgba[src..src + 4]);
        }
    }
    Ok(out)
}

/// Decode an encoded page image to inner-page RGBA
/// (nearest resize when the source size differs; cook is
/// expected to emit exact inner size, resize is the
/// declared fallback).
pub fn decode_page_image(bytes: &[u8], inner_size: u32) -> Result<Vec<u8>, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("page image decode: {e}"))?
        .to_rgba8();
    if img.width() == inner_size && img.height() == inner_size {
        return Ok(img.into_raw());
    }
    let resized = image::imageops::resize(
        &img,
        inner_size,
        inner_size,
        image::imageops::FilterType::Triangle,
    );
    Ok(resized.into_raw())
}

/// One resolved VT sample from the GPU pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuResolvedSample {
    pub atlas_uv: [f32; 2],
    /// 1 = resident at desired mip, 2 = ancestor fallback,
    /// 0 = nothing resident.
    pub flag: u32,
    pub resident_mip: u32,
}

/// Physical atlas + resolve pipeline.
pub struct VirtualTextureGpu {
    pub config: VirtualTextureConfig,
    /// Physical atlas format actually in use.
    pub atlas_format: AtlasFormat,
    /// Why that format (selection/fallback label).
    pub format_reason: &'static str,
    /// Encode effort for BC transcode on upload.
    pub effort: EncodeEffort,
    atlas: wgpu::Texture,
    pub atlas_view: wgpu::TextureView,
    resolve_pipeline: wgpu::ComputePipeline,
    pub uploads: u64,
    pub upload_bytes: u64,
    /// Uploads transcoded RGBA -> BC on the way in.
    pub transcoded_uploads: u64,
    /// Bytes saved vs RGBA8 by compressed uploads.
    pub compression_saved_bytes: u64,
    pub resolve_dispatches: u64,
    pub feedback_samples: u64,
}

/// wgpu format for an atlas format.
pub fn atlas_wgpu_format(format: AtlasFormat) -> wgpu::TextureFormat {
    match format {
        AtlasFormat::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
        AtlasFormat::Bc1 => wgpu::TextureFormat::Bc1RgbaUnorm,
        AtlasFormat::Bc3 => wgpu::TextureFormat::Bc3RgbaUnorm,
        AtlasFormat::Astc4x4 => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B4x4,
            channel: wgpu::AstcChannel::Unorm,
        },
    }
}

impl VirtualTextureGpu {
    /// RGBA8 atlas (compatibility constructor).
    pub fn new(device: &wgpu::Device, config: VirtualTextureConfig) -> Self {
        Self::new_with_format(
            device,
            config,
            AtlasFormat::Rgba8,
            "rgba8-explicit",
            EncodeEffort::Balanced,
        )
    }

    /// Adaptive atlas: format selected from device features
    /// + tier knobs, fallback labeled in `format_reason`.
    pub fn new_adaptive(
        device: &wgpu::Device,
        config: VirtualTextureConfig,
        knobs: AtlasKnobs,
        payloads_preencoded_astc: bool,
    ) -> Self {
        let features = device.features();
        let selection = select_atlas_format(
            &knobs,
            features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
            features.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC),
            payloads_preencoded_astc,
        );
        Self::new_with_format(
            device,
            config,
            selection.format,
            selection.reason,
            knobs.effort,
        )
    }

    pub fn new_with_format(
        device: &wgpu::Device,
        config: VirtualTextureConfig,
        mut format: AtlasFormat,
        mut format_reason: &'static str,
        effort: EncodeEffort,
    ) -> Self {
        // Compressed blocks need page_size multiple of 4;
        // otherwise fall back honestly instead of failing
        // texture creation.
        if format.is_compressed() && config.clamped().page_size % 4 != 0 {
            format = AtlasFormat::Rgba8;
            format_reason = "rgba8-fallback-page-not-multiple-of-4";
        }
        let mut config = config.clamped();
        // Cap the atlas texture at the device limit
        // (downlevel GL: 2048) by reducing slot capacity;
        // the CPU allocator must use this same config
        // (VirtualizedFrameGraph does).
        let max_edge = device.limits().max_texture_dimension_2d;
        let max_edge_slots = (max_edge / config.page_size).max(1);
        let max_slots = (max_edge_slots as usize).pow(2);
        if config.atlas_slots > max_slots {
            config.atlas_slots = max_slots;
        }
        let edge_px = config.atlas_edge_slots() * config.page_size;
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-vt-atlas"),
            size: wgpu::Extent3d {
                width: edge_px,
                height: edge_px,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: atlas_wgpu_format(format),
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let atlas_view = atlas.create_view(&Default::default());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-vt-resolve"),
            source: wgpu::ShaderSource::Wgsl(VIRTUAL_TEXTURE_WGSL.into()),
        });
        let resolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sevyn-vt-resolve"),
            layout: None,
            module: &shader,
            entry_point: Some("vt_resolve"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            config,
            atlas_format: format,
            format_reason,
            effort,
            atlas,
            atlas_view,
            resolve_pipeline,
            uploads: 0,
            upload_bytes: 0,
            transcoded_uploads: 0,
            compression_saved_bytes: 0,
            resolve_dispatches: 0,
            feedback_samples: 0,
        }
    }

    pub fn atlas_edge_px(&self) -> u32 {
        self.config.atlas_edge_slots() * self.config.page_size
    }

    /// Decode (if needed), border-expand, transcode to
    /// the atlas format and upload one page into its slot.
    /// BC atlas: RGBA pages are BC-encoded here (real
    /// transcode, counted). ASTC atlas: only pre-encoded
    /// ASTC pages upload — no ASTC encoder exists yet and
    /// that is an error, not a fake. RGBA8 atlas: BC3
    /// pages decode back to RGBA; ASTC pages error (no
    /// decoder).
    pub fn upload_page(
        &mut self,
        queue: &wgpu::Queue,
        slot: usize,
        payload: &PagePayload,
    ) -> Result<(), String> {
        let page_size = self.config.page_size;
        let rgba_page = |this: &Self| -> Result<Vec<u8>, String> {
            let inner = this.config.inner_page_size();
            let inner_rgba = match payload {
                PagePayload::RawRgba(bytes) => bytes.clone(),
                PagePayload::Encoded(bytes) => decode_page_image(bytes, inner)?,
                _ => unreachable!(),
            };
            expand_page_border(&inner_rgba, inner, page_size, this.config.border)
        };
        let mut transcoded = false;
        let bytes: Vec<u8> = match (self.atlas_format, payload) {
            (AtlasFormat::Rgba8, PagePayload::RawRgba(_))
            | (AtlasFormat::Rgba8, PagePayload::Encoded(_)) => rgba_page(self)?,
            (AtlasFormat::Rgba8, PagePayload::Bc3(data)) => {
                validate_compressed_payload(AtlasFormat::Bc3, data, page_size, page_size)?;
                decode_bc3_image(data, page_size, page_size)?
            }
            (AtlasFormat::Rgba8, PagePayload::Astc4x4(_)) => {
                return Err(
                    "astc page into rgba8 atlas: no ASTC decoder in engine yet".to_string(),
                )
            }
            (AtlasFormat::Bc3, PagePayload::RawRgba(_))
            | (AtlasFormat::Bc3, PagePayload::Encoded(_)) => {
                transcoded = true;
                encode_bc3_image(&rgba_page(self)?, page_size, page_size, self.effort)?
            }
            (AtlasFormat::Bc1, PagePayload::RawRgba(_))
            | (AtlasFormat::Bc1, PagePayload::Encoded(_)) => {
                transcoded = true;
                encode_bc1_image(&rgba_page(self)?, page_size, page_size, self.effort)?
            }
            (AtlasFormat::Bc3, PagePayload::Bc3(data)) => {
                validate_compressed_payload(AtlasFormat::Bc3, data, page_size, page_size)?;
                data.clone()
            }
            (AtlasFormat::Bc1, PagePayload::Bc3(data)) => {
                validate_compressed_payload(AtlasFormat::Bc3, data, page_size, page_size)?;
                transcoded = true;
                let rgba = decode_bc3_image(data, page_size, page_size)?;
                encode_bc1_image(&rgba, page_size, page_size, self.effort)?
            }
            (AtlasFormat::Astc4x4, PagePayload::Astc4x4(data)) => {
                validate_compressed_payload(AtlasFormat::Astc4x4, data, page_size, page_size)?;
                data.clone()
            }
            (format, _) => {
                return Err(format!(
                    "page payload does not match {} atlas ({}); astc pages need an astc atlas, rgba/bc pages cannot enter an astc atlas without an ASTC encoder",
                    format.label(),
                    self.format_reason
                ))
            }
        };
        let edge = self.config.atlas_edge_slots();
        let slot_x = slot as u32 % edge;
        let slot_y = slot as u32 / edge;
        let blocks_x = page_size.div_ceil(self.atlas_format.block_width());
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: slot_x * page_size,
                    y: slot_y * page_size,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(blocks_x * self.atlas_format.bytes_per_block() as u32),
                rows_per_image: Some(page_size.div_ceil(self.atlas_format.block_height())),
            },
            wgpu::Extent3d {
                width: page_size,
                height: page_size,
                depth_or_array_layers: 1,
            },
        );
        self.uploads += 1;
        self.upload_bytes += bytes.len() as u64;
        if transcoded {
            self.transcoded_uploads += 1;
        }
        let rgba_bytes = AtlasFormat::Rgba8.bytes_for(page_size, page_size);
        if bytes.len() < rgba_bytes {
            self.compression_saved_bytes += (rgba_bytes - bytes.len()) as u64;
        }
        Ok(())
    }

    /// Read back one atlas texel (tests/tools; stalls).
    pub fn read_atlas_texel(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        x: u32,
        y: u32,
    ) -> Result<[u8; 4], String> {
        if self.atlas_format.is_compressed() {
            // Decode the containing slot on CPU (BC only;
            // ASTC has no decoder yet — honest error).
            let page = self.config.page_size;
            let edge = self.config.atlas_edge_slots();
            let slot = ((y / page) * edge + (x / page)) as usize;
            let rgba = self.read_atlas_page_rgba(device, queue, slot)?;
            let lx = (x % page) as usize;
            let ly = (y % page) as usize;
            let i = (ly * page as usize + lx) * 4;
            return Ok([rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]);
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sevyn-atlas-readback"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..4);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "atlas readback channel closed".to_string())?
            .map_err(|e| format!("atlas readback map failed: {e:?}"))?;
        let data = slice.get_mapped_range();
        let texel = [data[0], data[1], data[2], data[3]];
        drop(data);
        staging.unmap();
        Ok(texel)
    }

    /// Read back one atlas slot decoded to RGBA
    /// (tests/tools; stalls). Compressed slots
    /// sample-decode on GPU (BC and ASTC).
    pub fn read_atlas_page_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: usize,
    ) -> Result<Vec<u8>, String> {
        let page = self.config.page_size;
        let edge = self.config.atlas_edge_slots();
        let origin = wgpu::Origin3d {
            x: (slot as u32 % edge) * page,
            y: (slot as u32 / edge) * page,
            z: 0,
        };
        if self.atlas_format.is_compressed() {
            // Copying a compressed texture to a buffer
            // silently yields zeros on the GL backend
            // (measured llvmpipe); sample-decode on GPU
            // instead — works for BC and ASTC alike, no
            // CPU decoder needed. Tools/tests path.
            return self.sample_atlas_page_rgba(device, queue, slot);
        }
        let row_bytes = page.div_ceil(self.atlas_format.block_width())
            * self.atlas_format.bytes_per_block() as u32;
        let rows = page.div_ceil(self.atlas_format.block_height());
        let padded_row = row_bytes.div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sevyn-atlas-page-readback"),
            size: (padded_row * rows) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(rows),
                },
            },
            wgpu::Extent3d {
                width: page,
                height: page,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "atlas page readback channel closed".to_string())?
            .map_err(|e| format!("atlas page readback map failed: {e:?}"))?;
        let data = slice.get_mapped_range();
        let mut packed = Vec::with_capacity((row_bytes * rows) as usize);
        for r in 0..rows as usize {
            let start = r * padded_row as usize;
            packed.extend_from_slice(&data[start..start + row_bytes as usize]);
        }
        drop(data);
        staging.unmap();
        match self.atlas_format {
            AtlasFormat::Rgba8 => Ok(packed),
            AtlasFormat::Bc1 => decode_bc1_image(&packed, page, page),
            AtlasFormat::Bc3 => decode_bc3_image(&packed, page, page),
            AtlasFormat::Astc4x4 => {
                Err("astc atlas readback: no ASTC decoder in engine yet".to_string())
            }
        }
    }

    /// GPU sample-decode one atlas slot to RGBA
    /// (compressed formats; tools/tests, stalls).
    fn sample_atlas_page_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: usize,
    ) -> Result<Vec<u8>, String> {
        const SAMPLE_WGSL: &str = r#"
struct Params { origin: vec2<u32>, page: u32, _pad: u32 }
@group(0) @binding(0) var atlas: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= params.page || id.y >= params.page) { return; }
  let c = textureLoad(atlas, vec2<i32>(params.origin + id.xy), 0);
  let q = vec4<u32>(round(clamp(c, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
  out[id.y * params.page + id.x] = q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}
"#;
        let page = self.config.page_size;
        let edge = self.config.atlas_edge_slots();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-atlas-sample"),
            source: wgpu::ShaderSource::Wgsl(SAMPLE_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sevyn-atlas-sample"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = storage_buffer(
            device,
            "sevyn-atlas-sample-params",
            &[[slot as u32 % edge * page, slot as u32 / edge * page, page, 0]],
            wgpu::BufferUsages::UNIFORM,
        );
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sevyn-atlas-sample-out"),
            size: (page as u64) * (page as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sevyn-atlas-sample"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(page.div_ceil(8), page.div_ceil(8), 1);
        }
        queue.submit([encoder.finish()]);
        let packed = readback::<u32>(device, queue, &out, (page * page) as usize)?;
        let mut rgba = Vec::with_capacity(packed.len() * 4);
        for v in packed {
            rgba.extend_from_slice(&v.to_le_bytes());
        }
        Ok(rgba)
    }

    /// Encode a resolve dispatch for `samples` (uv, mip) of
    /// one texture into `encoder`; returns the resolved +
    /// feedback buffers for the caller to consume/read.
    pub fn encode_resolve(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        system: &VirtualTextureSystem,
        texture: u32,
        samples: &[([f32; 2], u8)],
        feedback_capacity: u32,
    ) -> Result<ResolveBuffers, String> {
        let table = system
            .gpu_page_table(texture)
            .ok_or_else(|| format!("vt resolve: unknown texture {texture}"))?;
        let desc = system.texture_desc(texture).unwrap();
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            page_size: f32,
            border: f32,
            atlas_edge_slots: f32,
            feedback_capacity: u32,
            texture_id: u32,
            mip_count: u32,
            sample_count: u32,
            _pad: u32,
        }
        let params = Params {
            page_size: self.config.page_size as f32,
            border: self.config.border as f32,
            atlas_edge_slots: self.config.atlas_edge_slots() as f32,
            feedback_capacity,
            texture_id: texture,
            mip_count: desc.mip_count() as u32,
            sample_count: samples.len() as u32,
            _pad: 0,
        };
        let params_buf = storage_buffer(
            device,
            "sevyn-vt-params",
            &[params],
            wgpu::BufferUsages::UNIFORM,
        );
        let table_buf = storage_buffer(
            device,
            "sevyn-vt-page-table",
            &table.entries,
            wgpu::BufferUsages::empty(),
        );
        let mip_info: Vec<[u32; 4]> = table
            .mip_offsets
            .iter()
            .zip(&table.mip_pages)
            .map(|(offset, pages)| [*offset, pages[0], pages[1], 0])
            .collect();
        let mip_info_buf = storage_buffer(
            device,
            "sevyn-vt-mip-info",
            &mip_info,
            wgpu::BufferUsages::empty(),
        );
        let sample_data: Vec<[f32; 4]> = samples
            .iter()
            .map(|(uv, mip)| [uv[0], uv[1], *mip as f32, 0.0])
            .collect();
        // Samples buffer is overwritten in place with
        // resolved results (4-storage-buffer budget).
        let resolved = storage_buffer(
            device,
            "sevyn-vt-samples-resolved",
            &sample_data,
            wgpu::BufferUsages::COPY_SRC,
        );
        // Feedback: header (count, pad) + packed entries.
        let feedback_data = vec![[0u32; 2]; feedback_capacity.max(1) as usize + 1];
        let feedback = storage_buffer(
            device,
            "sevyn-vt-feedback",
            &feedback_data,
            wgpu::BufferUsages::COPY_SRC,
        );
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sevyn-vt-resolve"),
            layout: &self.resolve_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: mip_info_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: resolved.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: feedback.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sevyn-vt-resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((samples.len() as u32).div_ceil(64).max(1), 1, 1);
        }
        self.resolve_dispatches += 1;
        Ok(ResolveBuffers {
            resolved,
            feedback,
            sample_count: samples.len(),
            feedback_capacity,
        })
    }

    /// Blocking resolve for tests/tools: resolved samples +
    /// packed feedback page ids (`PageId::pack` layout).
    pub fn resolve_blocking(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        system: &VirtualTextureSystem,
        texture: u32,
        samples: &[([f32; 2], u8)],
    ) -> Result<(Vec<GpuResolvedSample>, Vec<u64>), String> {
        let capacity = (samples.len() as u32).max(1);
        let mut encoder = device.create_command_encoder(&Default::default());
        let buffers =
            self.encode_resolve(device, &mut encoder, system, texture, samples, capacity)?;
        queue.submit([encoder.finish()]);
        let raw = readback::<[f32; 4]>(device, queue, &buffers.resolved, samples.len())?;
        let resolved = raw
            .iter()
            .map(|r| GpuResolvedSample {
                atlas_uv: [r[0], r[1]],
                flag: r[2] as u32,
                resident_mip: r[3] as u32,
            })
            .collect();
        let fb_raw = readback::<[u32; 2]>(
            device,
            queue,
            &buffers.feedback,
            buffers.feedback_capacity as usize + 1,
        )?;
        let fb_count = fb_raw.first().map(|h| h[0]).unwrap_or(0) as usize;
        let feedback: Vec<u64> = fb_raw
            .iter()
            .skip(1)
            .take(fb_count.min(buffers.feedback_capacity as usize))
            .map(|[lo, hi]| (*lo as u64) | ((*hi as u64) << 32))
            .collect();
        self.feedback_samples += feedback.len() as u64;
        Ok((resolved, feedback))
    }
}

/// Buffers from one resolve encode.
pub struct ResolveBuffers {
    /// Samples overwritten in place with resolved results.
    pub resolved: wgpu::Buffer,
    /// Header (count, pad) + packed feedback entries.
    pub feedback: wgpu::Buffer,
    pub sample_count: usize,
    pub feedback_capacity: u32,
}

// ---------------------------------------------------------------- frame graph

/// Adaptive knobs for the virtualized frame graph. The VT
/// atlas config here is GPU-feasible (texture size), which
/// is smaller than the CPU residency model's ceiling.
#[derive(Clone, Copy, Debug)]
pub struct VirtualizedKnobs {
    pub tier: u8,
    pub vt_config: VirtualTextureConfig,
    pub streaming: StreamingQuality,
    pub feedback_capacity: u32,
    pub hiz_enabled: bool,
    pub atlas: AtlasKnobs,
    pub depth_pyramid: DepthPyramidKnobs,
}

impl VirtualizedKnobs {
    pub fn for_tier(tier: u8) -> Self {
        let vt_config = match tier {
            0 => VirtualTextureConfig {
                page_size: 128,
                border: 4,
                atlas_slots: 256,
                requests_per_frame: 16,
                mip_bias: 1.0,
            },
            1 => VirtualTextureConfig {
                page_size: 128,
                border: 4,
                atlas_slots: 1024,
                requests_per_frame: 32,
                mip_bias: 0.0,
            },
            _ => VirtualTextureConfig {
                page_size: 256,
                border: 4,
                atlas_slots: 1024,
                requests_per_frame: 64,
                mip_bias: 0.0,
            },
        };
        Self {
            tier,
            vt_config,
            streaming: StreamingQuality::for_tier(tier),
            feedback_capacity: match tier {
                0 => 1024,
                1 => 4096,
                _ => 16384,
            },
            hiz_enabled: true,
            atlas: AtlasKnobs::for_tier(tier),
            depth_pyramid: DepthPyramidKnobs::for_tier(tier),
        }
    }
}

/// Per-frame counters the adaptive controller / benchmark
/// profiles consume.
#[derive(Clone, Copy, Debug, Default)]
pub struct VirtualizedStats {
    pub frames: u64,
    pub clusters_in_cut: u64,
    pub clusters_culled_frustum: u64,
    pub pages_requested: u64,
    pub pages_uploaded: u64,
    pub upload_bytes: u64,
    pub vt_feedback_pages: u64,
    pub hlod_full_cells: u64,
    pub hlod_proxy_cells: u64,
    pub hlod_culled_cells: u64,
    pub hiz_occluded_cells: u64,
    /// GPU depth-pyramid generations encoded.
    pub gpu_pyramid_generations: u64,
    /// Hi-Z source last frame: "gpu-depth",
    /// "gpu-float-depth", "cpu-upload", or "none".
    pub hiz_source_label: &'static str,
    /// Atlas format label actually in use.
    pub atlas_format_label: &'static str,
    pub atlas_format_reason: &'static str,
    pub transcoded_uploads: u64,
    pub compression_saved_bytes: u64,
}

/// Previous-frame depth source for GPU Hi-Z generation.
#[derive(Clone, Copy)]
pub enum GpuDepthSource<'a> {
    /// Depth32Float (or other depth format) view.
    Depth {
        view: &'a wgpu::TextureView,
        width: u32,
        height: u32,
    },
    /// Float view holding [0,1] depth (R16Float linear
    /// depth normalized by caller, R32Float, ...).
    Float {
        view: &'a wgpu::TextureView,
        width: u32,
        height: u32,
    },
}

impl<'a> GpuDepthSource<'a> {
    pub fn dims(&self) -> (u32, u32) {
        match self {
            GpuDepthSource::Depth { width, height, .. }
            | GpuDepthSource::Float { width, height, .. } => (*width, *height),
        }
    }
}

/// Inputs for one virtualized frame.
pub struct FrameInput<'a> {
    pub dag: &'a ClusterDag,
    pub camera_pos: Vec3,
    pub view_proj: Mat4,
    pub screen_size: [f32; 2],
    pub fov_y_rad: f32,
    pub frustum_planes: Option<&'a [Plane; 6]>,
    pub hlod_cells: &'a [HlodCell],
    pub cull_distance_m: f32,
    /// Previous frame depth pyramid for Hi-Z (CPU model;
    /// used for CPU HLOD occlusion and as the labeled
    /// upload fallback when no GPU depth is supplied).
    pub depth_pyramid: Option<&'a DepthPyramid>,
    /// Previous frame depth texture: Hi-Z pyramid is
    /// generated on GPU from this (preferred path).
    pub gpu_depth: Option<GpuDepthSource<'a>>,
    /// VT samples to resolve this frame: (texture, uv, mip).
    pub vt_samples: &'a [(u32, [f32; 2], u8)],
}

/// CPU plan for one frame (policy output).
#[derive(Clone, Debug)]
pub struct FramePlan {
    pub cut: LodCut,
    pub streaming: StreamingPlan,
    pub hlod: Vec<(usize, CellRepresentation)>,
    pub hiz_occluded: Vec<usize>,
}

/// The virtualized frame-graph node: CPU policy + GPU
/// passes + feedback/upload servicing.
pub struct VirtualizedFrameGraph {
    pub knobs: VirtualizedKnobs,
    pub cull: ClusterCullPass,
    pub vt_gpu: VirtualTextureGpu,
    pub vt_system: VirtualTextureSystem,
    pub page_cache: PageCache,
    pub upload_queue: UploadQueue,
    pub counters: StreamingCounters,
    pub stats: VirtualizedStats,
    gpu_pyramid: Option<GpuDepthPyramid>,
    payloads: HashMap<PageId, PagePayload>,
    pending_uploads: HashMap<u64, PageId>,
    hlod_previous: HashMap<(i64, i64), CellRepresentation>,
}

impl VirtualizedFrameGraph {
    pub fn new(device: &wgpu::Device, tier: u8) -> Self {
        let knobs = VirtualizedKnobs::for_tier(tier);
        let vt_gpu = VirtualTextureGpu::new_adaptive(device, knobs.vt_config, knobs.atlas, false);
        let vt_system = VirtualTextureSystem::new(vt_gpu.config);
        Self {
            cull: ClusterCullPass::new(device),
            vt_gpu,
            vt_system,
            page_cache: PageCache::new(
                crate::virtual_geometry::VirtualGeometryConfig::for_tier(tier)
                    .residency_budget_bytes,
            ),
            upload_queue: UploadQueue::new(knobs.streaming.upload_bytes_per_frame),
            counters: StreamingCounters::default(),
            stats: VirtualizedStats::default(),
            gpu_pyramid: None,
            payloads: HashMap::new(),
            pending_uploads: HashMap::new(),
            hlod_previous: HashMap::new(),
            knobs,
        }
    }

    pub fn register_texture(&mut self, desc: VirtualTextureDesc) -> Result<u32, String> {
        self.vt_system.register_texture(desc)
    }

    /// Provide page content (cook output). Pages upload
    /// when feedback requests them and the upload queue
    /// drains them within the frame byte budget.
    pub fn provide_page(&mut self, page: PageId, payload: PagePayload) {
        self.payloads.insert(page, payload);
    }

    /// CPU policy for one frame: LOD cut (frustum-culled),
    /// VG streaming plan against the residency cache, HLOD
    /// representation per cell with hysteresis, Hi-Z batch
    /// occlusion for HLOD cells. No GPU work.
    pub fn plan_frame(&mut self, input: &FrameInput) -> FramePlan {
        let threshold = input.dag.config.error_threshold_px;
        let cut = select_lod_cut_culled(
            input.dag,
            input.camera_pos,
            input.screen_size[1],
            input.fov_y_rad,
            threshold,
            input.frustum_planes,
        );
        let streaming = plan_streaming(input.dag, &cut, &self.page_cache);
        // Admit requested VG pages into residency (payload
        // load is the host's streaming IO; residency here is
        // the budget decision).
        for &page_id in &streaming.requests {
            if let Some(page) = input.dag.page(page_id) {
                self.page_cache.request(
                    page_id,
                    PageInfo {
                        size_bytes: page.size_bytes,
                    },
                );
            }
        }
        self.stats.pages_requested += streaming.requests.len() as u64;
        self.stats.clusters_in_cut += cut.selected.len() as u64;
        self.stats.clusters_culled_frustum += cut.culled as u64;

        let hlod_cfg = self
            .knobs
            .streaming
            .hlod_config(input.screen_size[1], input.fov_y_rad);
        let mut hlod = Vec::with_capacity(input.hlod_cells.len());
        let mut screen_aabbs: Vec<ScreenAabb> = Vec::new();
        let mut aabb_cell: Vec<usize> = Vec::new();
        for (i, cell) in input.hlod_cells.iter().enumerate() {
            let plan = plan_hlod_cell(cell, &hlod_cfg);
            let dist = cell.centre().distance(input.camera_pos);
            let previous = self
                .hlod_previous
                .get(&(cell.cell_x, cell.cell_z))
                .copied()
                .unwrap_or(CellRepresentation::Full);
            let rep = cell_representation(dist, &plan, previous, input.cull_distance_m);
            self.hlod_previous.insert((cell.cell_x, cell.cell_z), rep);
            match rep {
                CellRepresentation::Full => self.stats.hlod_full_cells += 1,
                CellRepresentation::HlodProxy | CellRepresentation::Impostor => {
                    self.stats.hlod_proxy_cells += 1
                }
                CellRepresentation::Culled => self.stats.hlod_culled_cells += 1,
            }
            hlod.push((i, rep));
            if rep != CellRepresentation::Culled {
                if let Some(aabb) = cell_screen_aabb(cell, &input.view_proj) {
                    screen_aabbs.push(aabb);
                    aabb_cell.push(i);
                }
            }
        }
        let mut hiz_occluded = Vec::new();
        if self.knobs.hiz_enabled {
            if let Some(pyramid) = input.depth_pyramid {
                let verdicts = pyramid.test_batch(&screen_aabbs, &mut self.counters);
                for (k, occluded) in verdicts.iter().enumerate() {
                    if *occluded {
                        hiz_occluded.push(aabb_cell[k]);
                    }
                }
                self.stats.hiz_occluded_cells += hiz_occluded.len() as u64;
            }
        }
        FramePlan {
            cut,
            streaming,
            hlod,
            hiz_occluded,
        }
    }

    /// Encode the frame's GPU passes into `encoder`: cluster
    /// cull (+ Hi-Z when a pyramid is supplied) with
    /// indirect compaction over the plan's draw list, and
    /// VT resolve for the frame's samples grouped by
    /// texture. Returns the plan and GPU buffers.
    pub fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input: &FrameInput,
    ) -> (FramePlan, CullBuffers, Vec<ResolveBuffers>) {
        let plan = self.plan_frame(input);
        self.stats.frames += 1;
        let draw_ids = &plan.streaming.draw;
        let clusters: Vec<GpuClusterInput> = draw_ids
            .iter()
            .filter_map(|id| input.dag.get(*id))
            .map(GpuClusterInput::from)
            .collect();
        // Indirect args: index offsets accumulate over the
        // draw list (host builds the combined index buffer
        // in the same order).
        let mut first_index = 0u32;
        let args: Vec<[u32; 4]> = clusters
            .iter()
            .map(|c| {
                let arg = [c.triangle_count * 3, 1, first_index, 0];
                first_index += c.triangle_count * 3;
                arg
            })
            .collect();
        let params = CullParams::new(
            input.view_proj,
            input.camera_pos,
            input.screen_size,
            input.fov_y_rad,
            // Cut already applied the error threshold; the
            // GPU gate re-checks with headroom so clusters
            // near the threshold are not double-culled by
            // the approximate radius.
            input.dag.config.error_threshold_px * 4.0,
            clusters.len() as u32,
        );
        // Hi-Z: GPU-generated pyramid from previous-frame
        // depth when supplied (encoded into this encoder
        // before the cull dispatch); CPU pyramid upload is
        // the labeled fallback.
        let mut hiz_texture = None;
        let mut hiz_gpu: Option<(wgpu::TextureView, u32)> = None;
        if self.knobs.hiz_enabled {
            if let Some(source) = input.gpu_depth {
                let (sw, sh) = source.dims();
                let stale = self
                    .gpu_pyramid
                    .as_ref()
                    .map(|p| {
                        p.width
                            != sw
                                .div_ceil(self.knobs.depth_pyramid.base_divisor.max(1))
                                .max(1)
                            || p.height
                                != sh
                                    .div_ceil(self.knobs.depth_pyramid.base_divisor.max(1))
                                    .max(1)
                    })
                    .unwrap_or(true);
                if stale {
                    self.gpu_pyramid = Some(GpuDepthPyramid::new(
                        device,
                        sw,
                        sh,
                        self.knobs.depth_pyramid,
                    ));
                }
                let pyramid = self.gpu_pyramid.as_mut().unwrap();
                match source {
                    GpuDepthSource::Depth { view, width, height } => {
                        pyramid.encode_from_depth(device, encoder, view, width, height)
                    }
                    GpuDepthSource::Float { view, width, height } => {
                        pyramid.encode_from_float(device, encoder, view, width, height)
                    }
                }
                self.stats.gpu_pyramid_generations = pyramid.generations;
                self.stats.hiz_source_label = pyramid.last_source_label;
                hiz_gpu = Some((pyramid.view.clone(), pyramid.levels));
            } else if let Some(p) = input.depth_pyramid {
                hiz_texture = Some(ClusterCullPass::upload_hiz(device, queue, p));
                self.stats.hiz_source_label = "cpu-upload";
            } else {
                self.stats.hiz_source_label = "none";
            }
        }
        let hiz_view = hiz_texture
            .as_ref()
            .map(|t| t.create_view(&Default::default()));
        let hiz_arg = match (&hiz_gpu, &hiz_view, input.depth_pyramid) {
            (Some((view, levels)), _, _) => Some((view, *levels)),
            (None, Some(view), Some(pyramid)) => Some((view, pyramid.levels.len() as u32)),
            _ => None,
        };
        self.stats.atlas_format_label = self.vt_gpu.atlas_format.label();
        self.stats.atlas_format_reason = self.vt_gpu.format_reason;
        self.stats.transcoded_uploads = self.vt_gpu.transcoded_uploads;
        self.stats.compression_saved_bytes = self.vt_gpu.compression_saved_bytes;
        let cull_buffers = self
            .cull
            .encode(device, queue, encoder, &clusters, &args, params, hiz_arg);
        // VT resolve grouped by texture.
        let mut resolves = Vec::new();
        let mut by_texture: HashMap<u32, Vec<([f32; 2], u8)>> = HashMap::new();
        for (texture, uv, mip) in input.vt_samples {
            by_texture.entry(*texture).or_default().push((*uv, *mip));
        }
        let mut textures: Vec<u32> = by_texture.keys().copied().collect();
        textures.sort_unstable();
        for texture in textures {
            let samples = &by_texture[&texture];
            if let Ok(buffers) = self.vt_gpu.encode_resolve(
                device,
                encoder,
                &self.vt_system,
                texture,
                samples,
                self.knobs.feedback_capacity,
            ) {
                resolves.push(buffers);
            }
        }
        (plan, cull_buffers, resolves)
    }

    /// Feed GPU feedback (packed page ids) into the CPU
    /// allocator; newly allocated pages with provided
    /// payloads enter the upload queue under the frame
    /// byte budget. Returns pages queued for upload.
    pub fn process_feedback(&mut self, packed: &[u64]) -> Vec<PageId> {
        let to_load = self.vt_system.process_feedback(packed);
        self.stats.vt_feedback_pages += to_load.len() as u64;
        let page_bytes = self
            .vt_gpu
            .atlas_format
            .bytes_for(self.knobs.vt_config.page_size, self.knobs.vt_config.page_size);
        let mut queued = Vec::new();
        for (rank, page) in to_load.iter().enumerate() {
            if self.payloads.contains_key(page) {
                let key = page.pack();
                self.pending_uploads.insert(key, *page);
                // Earlier feedback rank = higher priority.
                self.upload_queue
                    .enqueue(key, page_bytes, 1.0 / (1.0 + rank as f32));
                queued.push(*page);
            }
        }
        queued
    }

    /// Drain the upload queue within this frame's byte
    /// budget: decode + upload pages, mark resident.
    /// Returns pages uploaded this call.
    pub fn service_uploads(&mut self, queue: &wgpu::Queue) -> Vec<PageId> {
        let drained = self.upload_queue.drain_frame();
        let mut uploaded = Vec::new();
        for request in drained {
            let Some(page) = self.pending_uploads.remove(&request.page_id) else {
                continue;
            };
            let slot = match self.vt_system.request_page(page) {
                RequestOutcome::Resident { slot }
                | RequestOutcome::Pending { slot }
                | RequestOutcome::Allocated { slot, .. } => Some(slot),
                RequestOutcome::AtlasFull | RequestOutcome::InvalidPage => None,
            };
            let (Some(slot), Some(payload)) = (slot, self.payloads.get(&page).cloned()) else {
                continue;
            };
            if self.vt_gpu.upload_page(queue, slot, &payload).is_ok() {
                self.vt_system.mark_resident(page);
                self.stats.pages_uploaded += 1;
                self.stats.upload_bytes += request.bytes as u64;
                uploaded.push(page);
            }
        }
        uploaded
    }
}

/// Screen AABB for an HLOD cell from its centre + cell
/// radius projected through `view_proj`. `None` when the
/// centre is behind the camera.
fn cell_screen_aabb(cell: &HlodCell, view_proj: &Mat4) -> Option<ScreenAabb> {
    let centre = cell.centre();
    let clip = crate::mesh::mat_clip_point(view_proj, centre.to_array());
    if clip[3] <= 0.0 {
        return None;
    }
    let ndc = [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]];
    let radius_m = cell.cell_size_m * 0.75;
    let dist = clip[3].max(0.1);
    let r_ndc = radius_m / dist;
    let uv = Vec2::new(ndc[0] * 0.5 + 0.5, 0.5 - ndc[1] * 0.5);
    Some(ScreenAabb::new(
        uv.x - r_ndc * 0.5,
        uv.y - r_ndc * 0.5,
        uv.x + r_ndc * 0.5,
        uv.y + r_ndc * 0.5,
        (ndc[2] - r_ndc * 0.5).clamp(0.0, 1.0),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader_graph::{NodeKind, ShaderGraph};

    fn device_or_skip() -> Option<(wgpu::Device, wgpu::Queue, String)> {
        let renderer = match crate::wgpu_backend::WgpuRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP gpu_virtual test: {e}");
                return None;
            }
        };
        let info = format!(
            "{} {} software={}",
            renderer.info.backend, renderer.info.name, renderer.info.software
        );
        eprintln!("gpu_virtual adapter: {info}");
        Some((renderer.device().clone(), renderer.queue().clone(), info))
    }

    #[test]
    fn naga_validates_all_engine_wgsl() {
        for (name, source) in engine_wgsl_modules() {
            validate_wgsl(source).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    #[test]
    fn naga_validates_shader_graph_modules() {
        // Material with params, texture, fresnel, swizzle,
        // normal unpack, append, mix/clamp/saturate.
        let mut g = ShaderGraph::new();
        let uv = g.add(NodeKind::Uv, vec![]);
        let tex = g.add(
            NodeKind::TextureSample {
                name: "albedo".into(),
            },
            vec![Some(uv)],
        );
        let tint = g.add(
            NodeKind::ParameterVec3 {
                name: "tint".into(),
                default: [1.0, 0.9, 0.8],
            },
            vec![],
        );
        let tex_rgb = g.add(NodeKind::Swizzle("rgb".into()), vec![Some(tex)]);
        let base = g.add(NodeKind::Multiply, vec![Some(tex_rgb), Some(tint)]);
        let rough_param = g.add(
            NodeKind::Parameter {
                name: "roughness".into(),
                default: 0.4,
            },
            vec![],
        );
        let rough = g.add(NodeKind::Saturate, vec![Some(rough_param)]);
        let normal_tex = g.add(
            NodeKind::TextureSample {
                name: "normal_map".into(),
            },
            vec![Some(uv)],
        );
        let normal_rgb = g.add(NodeKind::Swizzle("rgb".into()), vec![Some(normal_tex)]);
        let normal = g.add(NodeKind::NormalUnpack, vec![Some(normal_rgb)]);
        let world_n = g.add(NodeKind::WorldNormal, vec![]);
        let view = g.add(NodeKind::ViewDir, vec![]);
        let power = g.add(NodeKind::Constant(3.0), vec![]);
        let fresnel = g.add(
            NodeKind::Fresnel,
            vec![Some(world_n), Some(view), Some(power)],
        );
        let emissive = g.add(
            NodeKind::AppendVec3,
            vec![Some(fresnel), Some(fresnel), Some(fresnel)],
        );
        let alpha = g.add(NodeKind::Swizzle("a".into()), vec![Some(tex)]);
        let metallic = g.add(NodeKind::Constant(0.1), vec![]);
        g.add(
            NodeKind::PbrOutput,
            vec![
                Some(base),
                Some(metallic),
                Some(rough),
                Some(normal),
                Some(emissive),
                Some(alpha),
            ],
        );
        let wgsl = validate_shader_graph(&g, 2).expect("graph module validates");
        assert!(wgsl.contains("evaluate_surface"));

        // Minimal graph (defaults only) and a math-heavy one.
        let mut minimal = ShaderGraph::new();
        minimal.add(NodeKind::PbrOutput, vec![]);
        validate_shader_graph(&minimal, 0).expect("minimal graph validates");

        let mut math = ShaderGraph::new();
        let time = math.add(NodeKind::Time, vec![]);
        let s = math.add(NodeKind::Sin, vec![Some(time)]);
        let zero = math.add(NodeKind::Constant(0.0), vec![]);
        let one = math.add(NodeKind::Constant(1.0), vec![]);
        let c = math.add(NodeKind::Clamp, vec![Some(s), Some(zero), Some(one)]);
        let pos = math.add(NodeKind::WorldPosition, vec![]);
        let len = math.add(NodeKind::Length, vec![Some(pos)]);
        let red = math.add(NodeKind::ConstantVec3([1.0, 0.0, 0.0]), vec![]);
        let blue = math.add(NodeKind::ConstantVec3([0.0, 0.0, 1.0]), vec![]);
        let mixed = math.add(NodeKind::Mix, vec![Some(red), Some(blue), Some(c)]);
        let _ = len;
        math.add(
            NodeKind::PbrOutput,
            vec![Some(mixed), None, Some(c), None, None, None],
        );
        validate_shader_graph(&math, 1).expect("math graph validates");

        // Invalid WGSL is rejected, not waved through.
        assert!(validate_wgsl("fn broken( {").is_err());
        assert!(validate_wgsl("@compute @workgroup_size(1) fn m() { let x: u64 = 1u; }").is_err());
    }

    #[test]
    fn page_border_expansion_and_decode() {
        // 2x2 inner, page 6, border 2: corners replicate.
        let inner: Vec<u8> = vec![
            255, 0, 0, 255, 0, 255, 0, 255, // row 0: red, green
            0, 0, 255, 255, 255, 255, 0, 255, // row 1: blue, yellow
        ];
        let page = expand_page_border(&inner, 2, 6, 2).unwrap();
        assert_eq!(page.len(), 6 * 6 * 4);
        assert_eq!(&page[0..4], &[255, 0, 0, 255]); // top-left border = red
        let center = (2 * 6 + 2) * 4;
        assert_eq!(&page[center..center + 4], &[255, 0, 0, 255]);
        let bottom_right = (5 * 6 + 5) * 4;
        assert_eq!(&page[bottom_right..bottom_right + 4], &[255, 255, 0, 255]);
        assert!(expand_page_border(&inner, 4, 8, 2).is_err());

        // PNG round-trip through the decoder.
        let mut png = Vec::new();
        {
            let img = image::RgbaImage::from_raw(4, 4, vec![10u8; 4 * 4 * 4]).unwrap();
            let mut cursor = std::io::Cursor::new(&mut png);
            img.write_to(&mut cursor, image::ImageFormat::Png).unwrap();
        }
        let decoded = decode_page_image(&png, 4).unwrap();
        assert_eq!(decoded.len(), 4 * 4 * 4);
        assert!(decoded.iter().all(|&b| b == 10));
        assert!(decode_page_image(b"not an image", 4).is_err());
    }

    #[test]
    fn indirect_compaction_cpu_mirror() {
        let args = vec![[30, 1, 0, 0], [60, 1, 30, 0], [90, 1, 90, 0]];
        assert_eq!(
            compact_indirect_args_cpu(&[2, 0], &args),
            vec![[90, 1, 90, 0], [30, 1, 0, 0]]
        );
        assert!(compact_indirect_args_cpu(&[99], &args).is_empty());
    }

    fn test_clusters() -> Vec<GpuClusterInput> {
        // One in front, one behind, one far off-axis, one
        // with huge geometric error at close range.
        vec![
            GpuClusterInput {
                bounds_center: [0.0, 0.0, -10.0],
                bounds_radius: 1.0,
                geometric_error: 0.0,
                triangle_count: 10,
                page_id: 0,
                _pad: 0,
            },
            GpuClusterInput {
                bounds_center: [0.0, 0.0, 10.0],
                bounds_radius: 1.0,
                geometric_error: 0.0,
                triangle_count: 10,
                page_id: 0,
                _pad: 0,
            },
            GpuClusterInput {
                bounds_center: [100.0, 0.0, -10.0],
                bounds_radius: 1.0,
                geometric_error: 0.0,
                triangle_count: 10,
                page_id: 0,
                _pad: 0,
            },
            GpuClusterInput {
                bounds_center: [1.0, 0.0, -10.0],
                bounds_radius: 1.0,
                geometric_error: 5.0,
                triangle_count: 10,
                page_id: 0,
                _pad: 0,
            },
        ]
    }

    fn test_view_proj() -> Mat4 {
        let view = crate::mesh::mat_look_at([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
        let proj = crate::mesh::mat_perspective(1.047, 16.0 / 9.0, 0.1, 100.0);
        crate::mesh::mat_mul(&proj, &view)
    }

    #[test]
    fn gpu_cluster_cull_dispatch_or_skip() {
        let Some((device, queue, _)) = device_or_skip() else {
            return;
        };
        let pass = ClusterCullPass::new(&device);
        let clusters = test_clusters();
        let params = CullParams::new(
            test_view_proj(),
            Vec3::ZERO,
            [1920.0, 1080.0],
            1.047,
            1.0,
            clusters.len() as u32,
        );
        let drawn = pass
            .cull_blocking(&device, &queue, &clusters, params, None)
            .unwrap();
        assert_eq!(drawn, vec![0], "only the front low-error cluster survives");

        // Hi-Z: full-screen near occluder (depth 0.1) culls
        // the front cluster too; far depth (1.0) keeps it.
        let near = DepthPyramid::build(64, 36, &vec![0.1; 64 * 36]);
        let near_tex = ClusterCullPass::upload_hiz(&device, &queue, &near);
        let near_view = near_tex.create_view(&Default::default());
        let drawn_hiz = pass
            .cull_blocking(
                &device,
                &queue,
                &clusters,
                params,
                Some((&near_view, near.levels.len() as u32)),
            )
            .unwrap();
        assert!(drawn_hiz.is_empty(), "Hi-Z occludes: {drawn_hiz:?}");
        let far = DepthPyramid::build(64, 36, &vec![1.0; 64 * 36]);
        let far_tex = ClusterCullPass::upload_hiz(&device, &queue, &far);
        let far_view = far_tex.create_view(&Default::default());
        let drawn_far = pass
            .cull_blocking(
                &device,
                &queue,
                &clusters,
                params,
                Some((&far_view, far.levels.len() as u32)),
            )
            .unwrap();
        assert_eq!(drawn_far, vec![0]);
    }

    #[test]
    fn gpu_virtual_texture_resolve_upload_feedback_or_skip() {
        let Some((device, queue, _)) = device_or_skip() else {
            return;
        };
        let config = VirtualTextureConfig {
            page_size: 64,
            border: 4,
            atlas_slots: 64,
            requests_per_frame: 32,
            mip_bias: 0.0,
        };
        let mut system = VirtualTextureSystem::new(config);
        let tex = system
            .register_texture(VirtualTextureDesc {
                width: 4096,
                height: 4096,
                bytes_per_texel: 4,
            })
            .unwrap();
        let mut gpu = VirtualTextureGpu::new(&device, config);
        // Make the coarsest mip + one fine page resident and
        // upload a solid red page into the fine slot.
        let coarse = PageId {
            texture: tex,
            mip: 12,
            x: 0,
            y: 0,
        };
        system.make_resident(coarse);
        let fine = system.page_for_uv(tex, [0.0, 0.0], 0).unwrap();
        let slot = match system.make_resident(fine) {
            RequestOutcome::Allocated { slot, .. } => slot,
            other => panic!("expected allocation, got {other:?}"),
        };
        let inner = config.inner_page_size();
        let red = vec![255u8, 0, 0, 255].repeat((inner * inner) as usize);
        gpu.upload_page(&queue, slot, &PagePayload::RawRgba(red))
            .unwrap();
        // Atlas texel at the slot centre is red.
        let edge = config.atlas_edge_slots();
        let cx = (slot as u32 % edge) * config.page_size + config.page_size / 2;
        let cy = (slot as u32 / edge) * config.page_size + config.page_size / 2;
        assert_eq!(
            gpu.read_atlas_texel(&device, &queue, cx, cy).unwrap(),
            [255, 0, 0, 255]
        );

        // Resolve: fine resident (flag 1), neighbour falls
        // back to coarse ancestor (flag 2) + feedback.
        let samples = [([0.001, 0.001], 0u8), ([0.5, 0.5], 0u8)];
        let (resolved, feedback) = gpu
            .resolve_blocking(&device, &queue, &system, tex, &samples)
            .unwrap();
        assert_eq!(resolved[0].flag, 1);
        assert_eq!(resolved[0].resident_mip, 0);
        assert_eq!(resolved[1].flag, 2);
        assert_eq!(resolved[1].resident_mip, 12);
        assert_eq!(feedback.len(), 1, "one non-resident page requested");
        let requested = PageId::unpack(feedback[0]);
        assert_eq!(requested, system.page_for_uv(tex, [0.5, 0.5], 0).unwrap());
        // CPU allocator consumes the GPU feedback.
        let to_load = system.process_feedback(&feedback);
        assert_eq!(to_load, vec![requested]);
    }

    #[test]
    fn frame_graph_plan_and_encode_or_skip() {
        // CPU plan runs without a device; encode needs one.
        let (pos, idx) = {
            let n = 16usize;
            let mut positions = Vec::new();
            for z in 0..=n {
                for x in 0..=n {
                    positions.push([x as f32, (x as f32 * 0.3).sin(), z as f32]);
                }
            }
            let mut indices = Vec::new();
            let w = n + 1;
            for z in 0..n {
                for x in 0..n {
                    let a = (z * w + x) as u32;
                    indices.extend_from_slice(&[
                        a,
                        a + w as u32,
                        a + 1,
                        a + 1,
                        a + w as u32,
                        a + w as u32 + 1,
                    ]);
                }
            }
            (positions, indices)
        };
        let dag = crate::virtual_geometry::build_cluster_dag(
            &pos,
            &idx,
            crate::virtual_geometry::VirtualGeometryConfig::for_tier(1),
        )
        .unwrap();
        let cells = crate::streaming_maturity::cluster_into_cells(
            &[
                crate::streaming_maturity::ClusterObject {
                    position: Vec3::new(8.0, 0.0, 8.0),
                    stats: crate::streaming_maturity::CellObjectStats {
                        triangles: 5000,
                        material_id: 0,
                        radius_m: 4.0,
                    },
                },
                crate::streaming_maturity::ClusterObject {
                    position: Vec3::new(800.0, 0.0, 800.0),
                    stats: crate::streaming_maturity::CellObjectStats {
                        triangles: 5000,
                        material_id: 0,
                        radius_m: 4.0,
                    },
                },
            ],
            64.0,
        );
        let camera = Vec3::new(8.0, 6.0, -20.0);
        let view = crate::mesh::mat_look_at(camera.to_array(), [8.0, 0.0, 8.0], [0.0, 1.0, 0.0]);
        let proj = crate::mesh::mat_perspective(1.047, 16.0 / 9.0, 0.1, 2000.0);
        let view_proj = crate::mesh::mat_mul(&proj, &view);
        let pyramid = DepthPyramid::build(64, 36, &vec![1.0; 64 * 36]);
        let input = FrameInput {
            dag: &dag,
            camera_pos: camera,
            view_proj,
            screen_size: [1920.0, 1080.0],
            fov_y_rad: 1.047,
            frustum_planes: None,
            hlod_cells: &cells,
            cull_distance_m: 500.0,
            depth_pyramid: Some(&pyramid),
            gpu_depth: None,
            vt_samples: &[],
        };
        let Some((device, queue, _)) = device_or_skip() else {
            return;
        };
        let mut graph = VirtualizedFrameGraph::new(&device, 1);
        let tex = graph
            .register_texture(VirtualTextureDesc {
                width: 2048,
                height: 2048,
                bytes_per_texel: 4,
            })
            .unwrap();
        // Provide + request a page through feedback/upload.
        let page = graph.vt_system.page_for_uv(tex, [0.0, 0.0], 0).unwrap();
        let inner = graph.knobs.vt_config.inner_page_size();
        graph.provide_page(
            page,
            PagePayload::RawRgba(vec![0u8, 255, 0, 255].repeat((inner * inner) as usize)),
        );
        let queued = graph.process_feedback(&[page.pack()]);
        assert_eq!(queued, vec![page]);
        let uploaded = graph.service_uploads(&queue);
        assert_eq!(uploaded, vec![page]);
        assert!(
            graph.vt_system.page_state(page) == Some(crate::virtual_texture::PageState::Resident)
        );

        // Streaming warm-up frame: first plan requests the
        // cut's pages into residency; the encode frame then
        // draws the resident set.
        let warm = graph.plan_frame(&input);
        assert!(!warm.streaming.requests.is_empty());
        let mut encoder = device.create_command_encoder(&Default::default());
        let input = FrameInput {
            vt_samples: &[(tex, [0.001, 0.001], 0)],
            ..input
        };
        let (plan, cull_buffers, resolves) =
            graph.encode_frame(&device, &queue, &mut encoder, &input);
        queue.submit([encoder.finish()]);
        assert!(!plan.cut.selected.is_empty());
        assert_eq!(plan.hlod.len(), 2);
        assert_eq!(plan.hlod[1].1, CellRepresentation::Culled);
        assert_eq!(resolves.len(), 1);
        let count = readback::<u32>(&device, &queue, &cull_buffers.draw_count, 1).unwrap()[0];
        assert!(count > 0 && (count as usize) <= plan.streaming.draw.len());
        assert_eq!(graph.stats.frames, 1);
        assert!(graph.stats.pages_uploaded >= 1);
    }

    #[test]
    fn gpu_bc3_atlas_transcode_upload_readback_or_skip() {
        let Some((device, queue, _)) = device_or_skip() else {
            return;
        };
        let config = VirtualTextureConfig {
            page_size: 64,
            border: 4,
            atlas_slots: 16,
            requests_per_frame: 8,
            mip_bias: 0.0,
        };
        if !device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        {
            eprintln!("SKIP bc3 atlas: no TEXTURE_COMPRESSION_BC");
            let gpu = VirtualTextureGpu::new_adaptive(
                &device,
                config,
                AtlasKnobs::for_tier(1),
                false,
            );
            assert_eq!(gpu.atlas_format, AtlasFormat::Rgba8);
            assert!(gpu.format_reason.starts_with("rgba8-fallback"));
            return;
        }
        let mut gpu =
            VirtualTextureGpu::new_adaptive(&device, config, AtlasKnobs::for_tier(1), false);
        assert_eq!(gpu.atlas_format, AtlasFormat::Bc3);
        assert_eq!(gpu.format_reason, "bc3-transcode");
        let inner = config.inner_page_size();
        let mut rgba = vec![0u8; (inner * inner * 4) as usize];
        for y in 0..inner {
            for x in 0..inner {
                let i = ((y * inner + x) * 4) as usize;
                rgba[i] = (x * 255 / inner.max(1)) as u8;
                rgba[i + 1] = (y * 255 / inner.max(1)) as u8;
                rgba[i + 2] = 128;
                rgba[i + 3] = 255;
            }
        }
        gpu.upload_page(&queue, 3, &PagePayload::RawRgba(rgba))
            .unwrap();
        assert_eq!(gpu.transcoded_uploads, 1);
        assert_eq!(
            gpu.upload_bytes,
            AtlasFormat::Bc3.bytes_for(64, 64) as u64
        );
        assert!(gpu.compression_saved_bytes > 0);
        let texel = gpu
            .read_atlas_texel(&device, &queue, 3 * 64 + 32, 32)
            .unwrap();
        assert!(texel[2].abs_diff(128) <= 16, "bc3 centre {texel:?}");
        assert_eq!(texel[3], 255);
        let astc = vec![0u8; AtlasFormat::Astc4x4.bytes_for(64, 64)];
        assert!(gpu
            .upload_page(&queue, 0, &PagePayload::Astc4x4(astc))
            .is_err());
        if device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC)
        {
            let mut astc_gpu = VirtualTextureGpu::new_with_format(
                &device,
                config,
                AtlasFormat::Astc4x4,
                "astc4x4-preencoded",
                EncodeEffort::Balanced,
            );
            let inner_rgba = vec![9u8; (inner * inner * 4) as usize];
            assert!(astc_gpu
                .upload_page(&queue, 0, &PagePayload::RawRgba(inner_rgba))
                .is_err());
            let zeros = vec![0u8; AtlasFormat::Astc4x4.bytes_for(64, 64)];
            astc_gpu
                .upload_page(&queue, 0, &PagePayload::Astc4x4(zeros))
                .unwrap();
            assert_eq!(astc_gpu.uploads, 1);
        }
    }

    #[test]
    fn virtualized_knobs_tiers() {
        let low = VirtualizedKnobs::for_tier(0);
        let high = VirtualizedKnobs::for_tier(2);
        assert!(low.vt_config.atlas_slots < high.vt_config.atlas_slots);
        assert!(low.feedback_capacity < high.feedback_capacity);
        assert!(low.streaming.upload_bytes_per_frame < high.streaming.upload_bytes_per_frame);
        assert_eq!(low.depth_pyramid.base_divisor, 2);
        assert_eq!(high.depth_pyramid.base_divisor, 1);
        assert!(low.atlas.prefer_compressed && high.atlas.prefer_compressed);
    }
}
