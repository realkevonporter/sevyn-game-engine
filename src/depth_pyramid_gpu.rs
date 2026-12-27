//! GPU depth-pyramid (Hi-Z) generation (v0.14.0 tree).
//!
//! Replaces the CPU-uploaded Hi-Z path
//! (`gpu_virtual::ClusterCullPass::upload_hiz`, which copies
//! a `streaming_maturity::DepthPyramid` built on the CPU
//! into an R32Float texture every frame) with generation on
//! the device: one compute dispatch copies the depth source
//! into mip 0, then one dispatch per level max-downsamples
//! the previous mip. The result is the same R32Float mip
//! chain the cluster-cull Hi-Z test already samples
//! (`texture_2d<f32>`, `textureLoad` per mip), so consumers
//! bind [`GpuDepthPyramid::view`] + [`GpuDepthPyramid::levels`]
//! exactly where they bound the uploaded texture.
//!
//! Depth convention matches
//! `streaming_maturity::DepthPyramid`: 0 = near, 1 = far
//! (standard depth, not reverse-Z), and every pyramid texel
//! stores the *maximum* (farthest) depth of its footprint.
//! An object whose nearest depth is farther than the
//! farthest occluder texel under its screen rect is
//! provably hidden; max propagation is what makes that
//! test conservative. Reverse-Z sources are NOT handled:
//! they would need min-downsampling and flipped comparisons
//! end to end.
//!
//! Honest limits:
//! - Previous-frame semantics are unchanged. This module
//!   only generates the pyramid; the caller still feeds it
//!   last frame's depth (or a depth pre-pass) and culls
//!   this frame against it. Nothing here removes the
//!   one-frame occlusion lag or the disocclusion cost when
//!   the camera moves fast.
//! - Mip dimensions are hardware floor-halving
//!   (`max(1, base >> level)`), unlike the CPU pyramid's
//!   ceil-halving, so GPU and CPU level dims differ by one
//!   row/column on odd sizes. To stay conservative under
//!   floor dims, the downsample shader folds the trailing
//!   edge column/row into the last texel of an axis when
//!   the source dimension is odd (a 2x2 block becomes 2x3,
//!   3x2, or 3x3 at the corner) instead of dropping it.
//!   Consumers must read per-mip dims from the texture
//!   (`textureDimensions`), not assume CPU-pyramid dims.
//! - Tier 0 (`base_divisor = 2`) starts the pyramid at
//!   half resolution. The copy dispatch max-reduces each
//!   destination texel's full source footprint (2x2 at
//!   divisor 2), so it stays conservative, but spatial
//!   precision is halved: occlusion verdicts get coarser
//!   and fewer clusters cull. That is the tier-0 trade.
//! - The copy footprint is uncapped: a pyramid much
//!   smaller than its source makes each mip-0 texel loop
//!   over a large source block. Size the pyramid from the
//!   source size and the knobs' divisor, as `new` expects.
//! - `encode_from_float` clamps to [0, 1]: a linear-depth
//!   source must already be normalized (depth / far), raw
//!   metres would clamp to far everywhere. NaN source
//!   texels are not sanitized beyond that clamp.
//! - Per encode, bind groups, uniform buffers, and per-mip
//!   views are created fresh (not pooled). That is a
//!   handful of small allocations per generation; pooling
//!   is future work if profiling on real hardware asks.
//! - Downsample sources are staged through a scratch
//!   texture (one `copy_texture_to_texture` per level,
//!   counted in `scratch_copies`): binding the same
//!   texture as sampled mip N and storage mip N+1 in one
//!   dispatch is legal disjoint-subresource use on Vulkan,
//!   but measured on GL/llvmpipe it silently produces
//!   zeros (GL feedback-loop rules do not track mip
//!   disjointness). The scratch copy costs one extra
//!   read+write of each mip per generation; removing it
//!   needs a backend check this module does not have.
//! - `readback_level` blocks and stalls the queue; it is
//!   for tests/tools only, never the frame path.
//! - GF65 proof still owed. CI exercises these passes on
//!   llvmpipe; timings and driver behaviour on the GF65's
//!   real GPU are unproven. Backend note, measured in the
//!   sandbox: on the GL backend (Mesa llvmpipe, the
//!   backend the SevynOS image stages) naga's GLSL writer
//!   rejects `textureLoad` from depth textures, so the
//!   [`DEPTH_COPY_WGSL`] pipeline fails to create there.
//!   `new` detects that with a validation error scope and
//!   falls back to an internal comparison-sampling variant:
//!   GL shadow samplers only answer depth comparisons, so
//!   each texel's depth is reconstructed by 20-step binary
//!   search over `textureSampleCompareLevel`, returning
//!   the upper bound (true depth + at most 2^-20, still
//!   conservative for max Hi-Z, at 20 samples per source
//!   texel). `depth_copy_compare_fallback` reports which
//!   path is live. The public shader constant and
//!   bindings are unchanged; Vulkan uses the
//!   `textureLoad` path as specified. Prefer
//!   `encode_from_float` on GL when a float depth source
//!   exists: it is exact and one sample per texel.

use wgpu::util::DeviceExt;

/// Uniform block shared by all three shaders: source and
/// destination sizes in texels (16 bytes, matching the
/// WGSL `Params` struct in each module below).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PyramidParams {
    src_size: [u32; 2],
    dst_size: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<PyramidParams>() == 16);

impl PyramidParams {
    fn to_bytes(self) -> [u8; 16] {
        let mut bytes = [0u8; 16];
        for (i, v) in [
            self.src_size[0],
            self.src_size[1],
            self.dst_size[0],
            self.dst_size[1],
        ]
        .iter()
        .enumerate()
        {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        bytes
    }
}

/// Copy a hardware depth texture into pyramid mip 0
/// (R32Float storage). Binding 0 is `texture_depth_2d`
/// (the view must expose the depth aspect), binding 1 the
/// mip-0 storage view, binding 2 the `Params` uniform.
///
/// Each destination texel max-reduces the source footprint
/// it maps to under the src/dst size ratio (1 texel at
/// divisor 1, 2x2 at divisor 2), clamped to [0, 1].
/// Destination texels that map outside the source write
/// 1.0 (far), which is conservative for max Hi-Z: far
/// occluders cull nothing.
pub const DEPTH_COPY_WGSL: &str = r#"
// Sevyn depth pyramid: hardware depth -> mip 0 (max-reduce
// of the mapped source footprint, clamped, outside = far).
struct Params {
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
};
@group(0) @binding(0) var src: texture_depth_2d;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn copy_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.xy;
    if (d.x >= params.dst_size.x || d.y >= params.dst_size.y) { return; }
    if (params.src_size.x == 0u || params.src_size.y == 0u) {
        textureStore(dst, vec2<i32>(d), vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let x0 = (d.x * params.src_size.x) / params.dst_size.x;
    let y0 = (d.y * params.src_size.y) / params.dst_size.y;
    if (x0 >= params.src_size.x || y0 >= params.src_size.y) {
        textureStore(dst, vec2<i32>(d), vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let x1 = min(max(((d.x + 1u) * params.src_size.x) / params.dst_size.x, x0 + 1u), params.src_size.x);
    let y1 = min(max(((d.y + 1u) * params.src_size.y) / params.dst_size.y, y0 + 1u), params.src_size.y);
    var m = 0.0;
    var found = false;
    for (var sy = y0; sy < y1; sy += 1u) {
        for (var sx = x0; sx < x1; sx += 1u) {
            let v = clamp(textureLoad(src, vec2<i32>(vec2<u32>(sx, sy)), 0), 0.0, 1.0);
            m = max(m, v);
            found = true;
        }
    }
    textureStore(dst, vec2<i32>(d), vec4<f32>(select(1.0, m, found), 0.0, 0.0, 0.0));
}
"#;

/// Internal fallback for backends whose shader compiler
/// rejects `textureLoad` on depth textures (measured: GL /
/// Mesa llvmpipe via naga's GLSL writer, where shadow
/// samplers answer comparisons only and depth-to-float
/// texture copies are not copy-compatible). Same footprint
/// max-reduce as [`DEPTH_COPY_WGSL`]; each texel depth is
/// reconstructed by binary search over comparison samples
/// at the texel centre, returning the conservative upper
/// bound (error <= 2^-20). Binding 3 is the comparison
/// sampler. Not part of the public shader contract.
const DEPTH_COPY_COMPARE_WGSL: &str = r#"
// Sevyn depth pyramid: hardware depth -> mip 0, comparison
// reconstruction variant for GL backends (module docs).
struct Params {
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
};
@group(0) @binding(0) var src: texture_depth_2d;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var samp: sampler_comparison;

@compute @workgroup_size(8, 8)
fn copy_depth_compare(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.xy;
    if (d.x >= params.dst_size.x || d.y >= params.dst_size.y) { return; }
    if (params.src_size.x == 0u || params.src_size.y == 0u) {
        textureStore(dst, vec2<i32>(d), vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let x0 = (d.x * params.src_size.x) / params.dst_size.x;
    let y0 = (d.y * params.src_size.y) / params.dst_size.y;
    if (x0 >= params.src_size.x || y0 >= params.src_size.y) {
        textureStore(dst, vec2<i32>(d), vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let x1 = min(max(((d.x + 1u) * params.src_size.x) / params.dst_size.x, x0 + 1u), params.src_size.x);
    let y1 = min(max(((d.y + 1u) * params.src_size.y) / params.dst_size.y, y0 + 1u), params.src_size.y);
    var m = 0.0;
    var found = false;
    for (var sy = y0; sy < y1; sy += 1u) {
        for (var sx = x0; sx < x1; sx += 1u) {
            let uv = (vec2<f32>(vec2<u32>(sx, sy)) + vec2<f32>(0.5)) / vec2<f32>(params.src_size);
            // Comparison sampler is LessEqual: sample is
            // 1.0 while mid <= texel depth. Binary-search
            // the boundary; hi is the conservative bound.
            var lo = 0.0;
            var hi = 1.0;
            for (var i = 0u; i < 20u; i += 1u) {
                let mid = (lo + hi) * 0.5;
                if (textureSampleCompareLevel(src, samp, uv, mid) > 0.5) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let v = hi;
            m = max(m, v);
            found = true;
        }
    }
    textureStore(dst, vec2<i32>(d), vec4<f32>(select(1.0, m, found), 0.0, 0.0, 0.0));
}
"#;

/// Copy a float depth texture (R16Float linear depth,
/// R32Float, or any single-channel float format) into
/// pyramid mip 0. Same bindings, footprint max-reduce, and
/// outside-is-far rule as [`DEPTH_COPY_WGSL`]; values are
/// clamped to [0, 1], so the source must be normalized
/// depth, not raw metres.
pub const DEPTH_COPY_FLOAT_WGSL: &str = r#"
// Sevyn depth pyramid: float depth -> mip 0 (max-reduce of
// the mapped source footprint, clamped, outside = far).
struct Params {
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
};
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn copy_float(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.xy;
    if (d.x >= params.dst_size.x || d.y >= params.dst_size.y) { return; }
    if (params.src_size.x == 0u || params.src_size.y == 0u) {
        textureStore(dst, vec2<i32>(d), vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let x0 = (d.x * params.src_size.x) / params.dst_size.x;
    let y0 = (d.y * params.src_size.y) / params.dst_size.y;
    if (x0 >= params.src_size.x || y0 >= params.src_size.y) {
        textureStore(dst, vec2<i32>(d), vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let x1 = min(max(((d.x + 1u) * params.src_size.x) / params.dst_size.x, x0 + 1u), params.src_size.x);
    let y1 = min(max(((d.y + 1u) * params.src_size.y) / params.dst_size.y, y0 + 1u), params.src_size.y);
    var m = 0.0;
    var found = false;
    for (var sy = y0; sy < y1; sy += 1u) {
        for (var sx = x0; sx < x1; sx += 1u) {
            let v = clamp(textureLoad(src, vec2<i32>(vec2<u32>(sx, sy)), 0).r, 0.0, 1.0);
            m = max(m, v);
            found = true;
        }
    }
    textureStore(dst, vec2<i32>(d), vec4<f32>(select(1.0, m, found), 0.0, 0.0, 0.0));
}
"#;

/// Max-downsample one pyramid mip into the next. Binding 0
/// is the previous mip (single-mip sampled view), binding 1
/// the destination mip storage view, binding 2 `Params`
/// with src = previous mip dims, dst = this mip dims
/// (floor-halved, min 1).
///
/// Each destination texel is the max of its 2x2 source
/// block; when a source dimension is odd and the texel is
/// the last in that axis, the trailing edge column/row is
/// folded in too (block grows to 3 in that axis), so no
/// source texel is ever dropped by floor mip dims. An
/// empty footprint (degenerate sizes) writes 1.0 (far).
pub const DEPTH_DOWNSAMPLE_WGSL: &str = r#"
// Sevyn depth pyramid: mip N -> mip N+1 max downsample,
// edge-inclusive under floor mip dimensions.
struct Params {
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
};
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn downsample_max(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.xy;
    if (d.x >= params.dst_size.x || d.y >= params.dst_size.y) { return; }
    if (params.src_size.x == 0u || params.src_size.y == 0u) {
        textureStore(dst, vec2<i32>(d), vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let x0 = min(d.x * 2u, params.src_size.x);
    let y0 = min(d.y * 2u, params.src_size.y);
    var x1 = min(d.x * 2u + 2u, params.src_size.x);
    var y1 = min(d.y * 2u + 2u, params.src_size.y);
    if ((params.src_size.x % 2u) == 1u && d.x + 1u == params.dst_size.x) {
        x1 = min(d.x * 2u + 3u, params.src_size.x);
    }
    if ((params.src_size.y % 2u) == 1u && d.y + 1u == params.dst_size.y) {
        y1 = min(d.y * 2u + 3u, params.src_size.y);
    }
    var m = 0.0;
    var found = false;
    for (var sy = y0; sy < y1; sy += 1u) {
        for (var sx = x0; sx < x1; sx += 1u) {
            let v = clamp(textureLoad(src, vec2<i32>(vec2<u32>(sx, sy)), 0).r, 0.0, 1.0);
            m = max(m, v);
            found = true;
        }
    }
    textureStore(dst, vec2<i32>(d), vec4<f32>(select(1.0, m, found), 0.0, 0.0, 0.0));
}
"#;

/// Quality-tier knobs for pyramid generation. Tier 0 is
/// the low-end/software-adapter tier: half-resolution base
/// and a shallower chain. Tiers 1 and 2+ run at full
/// resolution; tier 2+ allows the full chain for large
/// framebuffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthPyramidKnobs {
    pub tier: u8,
    pub max_levels: u32,
    pub base_divisor: u32,
}

impl DepthPyramidKnobs {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => Self {
                tier,
                max_levels: 8,
                base_divisor: 2,
            },
            1 => Self {
                tier,
                max_levels: 12,
                base_divisor: 1,
            },
            _ => Self {
                tier,
                max_levels: 16,
                base_divisor: 1,
            },
        }
    }
}

/// Base (mip 0) dims for a `width`x`height` source under
/// `base_divisor`: ceil-divided, min 1 per axis. A zero
/// divisor is treated as 1.
fn base_dims(width: u32, height: u32, base_divisor: u32) -> (u32, u32) {
    let divisor = base_divisor.max(1);
    (
        width.div_ceil(divisor).max(1),
        height.div_ceil(divisor).max(1),
    )
}

/// Mip count for base dims: `floor(log2(max(w, h))) + 1`
/// (enough to reach 1x1), capped by `max_levels` and at
/// least 1.
fn level_count(base_w: u32, base_h: u32, max_levels: u32) -> u32 {
    let longest = base_w.max(base_h).max(1);
    let full = 32 - longest.leading_zeros();
    full.min(max_levels.max(1)).max(1)
}

/// Floor-halved dims of `level` for base dims, min 1.
fn level_dims_for(base_w: u32, base_h: u32, level: u32) -> (u32, u32) {
    let shift = level.min(31);
    ((base_w >> shift).max(1), (base_h >> shift).max(1))
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    entry_point: &str,
    src_sample_type: wgpu::TextureSampleType,
    with_sampler: bool,
) -> wgpu::ComputePipeline {
    let mut entries = vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: src_sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::R32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(16),
            },
            count: None,
        },
    ];
    if with_sampler {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            count: None,
        });
    }
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// GPU-generated Hi-Z depth pyramid: an R32Float texture
/// with a full mip chain, the three generation pipelines,
/// and honest counters (dispatches / texels / generations
/// actually encoded, plus which source kind fed the last
/// generation).
pub struct GpuDepthPyramid {
    pub texture: wgpu::Texture,
    /// Full-chain view for consumers (cluster-cull Hi-Z
    /// sampling). Per-mip views are created per encode.
    pub view: wgpu::TextureView,
    /// Mip-0 (base) width: `ceil(source_width / divisor)`.
    pub width: u32,
    /// Mip-0 (base) height: `ceil(source_height / divisor)`.
    pub height: u32,
    pub levels: u32,
    pub knobs: DepthPyramidKnobs,
    /// Compute dispatches encoded so far (copy + one
    /// downsample per additional level, per generation).
    pub dispatches: u64,
    /// Destination texels written across all dispatches.
    pub texels_processed: u64,
    pub generations: u64,
    /// Scratch staging copies encoded (one per downsample
    /// level per generation; see module docs).
    pub scratch_copies: u64,
    /// `"gpu-depth"`, `"gpu-float-depth"`, or `"none"`
    /// before the first generation.
    pub last_source_label: &'static str,
    /// True when the backend rejected `textureLoad` on
    /// depth textures (GL/llvmpipe) and the internal
    /// comparison-reconstruction variant is live instead
    /// (depth error <= 2^-20, conservative). Module docs.
    pub depth_copy_compare_fallback: bool,
    /// Downsample source staging (module docs: GL
    /// same-texture sampled+storage feedback).
    scratch: wgpu::Texture,
    scratch_view: wgpu::TextureView,
    copy_depth_pipeline: wgpu::ComputePipeline,
    copy_depth_sampler: Option<wgpu::Sampler>,
    copy_float_pipeline: wgpu::ComputePipeline,
    downsample_pipeline: wgpu::ComputePipeline,
}

impl GpuDepthPyramid {
    /// Allocate the pyramid for a `width`x`height` depth
    /// source under `knobs`. Base dims are ceil-divided by
    /// `knobs.base_divisor` (min 1); levels reach 1x1
    /// unless `knobs.max_levels` caps the chain first.
    /// Recreate on source resize, like other frame targets.
    pub fn new(device: &wgpu::Device, width: u32, height: u32, knobs: DepthPyramidKnobs) -> Self {
        let (base_w, base_h) = base_dims(width, height, knobs.base_divisor);
        let levels = level_count(base_w, base_h, knobs.max_levels);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-depth-pyramid"),
            size: wgpu::Extent3d {
                width: base_w,
                height: base_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("sevyn-depth-pyramid"),
            ..Default::default()
        });
        // GL backends reject textureLoad on depth textures
        // at pipeline creation (module docs). Detect under
        // an error scope instead of panicking in new(), and
        // fall back to the sampler variant there.
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let copy_depth_pipeline = make_pipeline(
            device,
            "sevyn-depth-copy",
            DEPTH_COPY_WGSL,
            "copy_depth",
            wgpu::TextureSampleType::Depth,
            false,
        );
        let depth_copy_error = pollster::block_on(device.pop_error_scope());
        let (copy_depth_pipeline, copy_depth_sampler, depth_copy_compare_fallback) =
            if depth_copy_error.is_some() {
                let pipeline = make_pipeline(
                    device,
                    "sevyn-depth-copy-compare",
                    DEPTH_COPY_COMPARE_WGSL,
                    "copy_depth_compare",
                    wgpu::TextureSampleType::Depth,
                    true,
                );
                let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("sevyn-depth-copy-compare"),
                    mag_filter: wgpu::FilterMode::Nearest,
                    min_filter: wgpu::FilterMode::Nearest,
                    mipmap_filter: wgpu::FilterMode::Nearest,
                    compare: Some(wgpu::CompareFunction::LessEqual),
                    ..Default::default()
                });
                (pipeline, Some(sampler), true)
            } else {
                (copy_depth_pipeline, None, false)
            };
        let scratch = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-depth-pyramid-scratch"),
            size: wgpu::Extent3d {
                width: base_w,
                height: base_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let scratch_view = scratch.create_view(&wgpu::TextureViewDescriptor {
            label: Some("sevyn-depth-pyramid-scratch"),
            ..Default::default()
        });
        Self {
            texture,
            scratch,
            scratch_view,
            view,
            width: base_w,
            height: base_h,
            levels,
            knobs,
            dispatches: 0,
            texels_processed: 0,
            generations: 0,
            scratch_copies: 0,
            last_source_label: "none",
            copy_depth_pipeline,
            copy_depth_sampler,
            depth_copy_compare_fallback,
            copy_float_pipeline: make_pipeline(
                device,
                "sevyn-depth-copy-float",
                DEPTH_COPY_FLOAT_WGSL,
                "copy_float",
                wgpu::TextureSampleType::Float { filterable: false },
                false,
            ),
            downsample_pipeline: make_pipeline(
                device,
                "sevyn-depth-downsample",
                DEPTH_DOWNSAMPLE_WGSL,
                "downsample_max",
                wgpu::TextureSampleType::Float { filterable: false },
                false,
            ),
        }
    }

    /// Floor-halved dims of `level`, min 1 per axis.
    /// Levels past the chain still report 1x1-ish floor
    /// dims; consumers should stay within `levels`.
    pub fn level_dims(&self, level: u32) -> (u32, u32) {
        level_dims_for(self.width, self.height, level)
    }

    fn mip_view(&self, level: u32, usage: wgpu::TextureUsages) -> wgpu::TextureView {
        self.texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("sevyn-depth-pyramid-mip"),
            usage: Some(usage),
            base_mip_level: level,
            mip_level_count: Some(1),
            ..Default::default()
        })
    }

    fn dispatch(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        label: &str,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        src_size: (u32, u32),
        dst_size: (u32, u32),
        sampler: Option<&wgpu::Sampler>,
    ) {
        let params = PyramidParams {
            src_size: [src_size.0, src_size.1],
            dst_size: [dst_size.0, dst_size.1],
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &params.to_bytes(),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(src_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(dst_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params_buf.as_entire_binding(),
            },
        ];
        if let Some(sampler) = sampler {
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            });
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        // One compute pass per dispatch: the pass boundary
        // is the barrier that makes mip N visible to the
        // mip N+1 dispatch reading it.
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(
            dst_size.0.div_ceil(8).max(1),
            dst_size.1.div_ceil(8).max(1),
            1,
        );
        drop(pass);
        self.dispatches += 1;
        self.texels_processed += dst_size.0 as u64 * dst_size.1 as u64;
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        copy_pipeline: &wgpu::ComputePipeline,
        copy_sampler: Option<&wgpu::Sampler>,
        src_view: &wgpu::TextureView,
        src_width: u32,
        src_height: u32,
        label: &'static str,
    ) {
        let mip0 = self.mip_view(0, wgpu::TextureUsages::STORAGE_BINDING);
        // Clone the pipeline handle so the &mut self
        // counter updates in dispatch() do not fight the
        // borrow of the pipeline field.
        let copy_pipeline = copy_pipeline.clone();
        self.dispatch(
            device,
            encoder,
            &copy_pipeline,
            "sevyn-depth-copy",
            src_view,
            &mip0,
            (src_width, src_height),
            (self.width, self.height),
            copy_sampler,
        );
        for level in 1..self.levels {
            // Stage mip level-1 through scratch so the
            // dispatch never binds the pyramid texture as
            // both sampled source and storage destination
            // (silent zeros on GL; module docs). Only the
            // previous mip's region is copied; the shader
            // reads within src_size.
            let (sw, sh) = self.level_dims(level - 1);
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: level - 1,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.scratch,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: sw,
                    height: sh,
                    depth_or_array_layers: 1,
                },
            );
            self.scratch_copies += 1;
            let src = self.scratch_view.clone();
            let dst = self.mip_view(level, wgpu::TextureUsages::STORAGE_BINDING);
            let pipeline = self.downsample_pipeline.clone();
            self.dispatch(
                device,
                encoder,
                &pipeline,
                "sevyn-depth-downsample",
                &src,
                &dst,
                self.level_dims(level - 1),
                self.level_dims(level),
                None,
            );
        }
        self.generations += 1;
        self.last_source_label = label;
    }

    /// Generate the full pyramid from a hardware depth
    /// texture view (depth aspect, e.g. Depth32Float with
    /// TEXTURE_BINDING usage) of `src_width`x`src_height`.
    /// Encodes into the caller's encoder; submission and
    /// previous-frame bookkeeping stay with the caller.
    pub fn encode_from_depth(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        src_width: u32,
        src_height: u32,
    ) {
        let pipeline = self.copy_depth_pipeline.clone();
        let sampler = self.copy_depth_sampler.clone();
        self.encode(
            device,
            encoder,
            &pipeline,
            sampler.as_ref(),
            depth_view,
            src_width,
            src_height,
            "gpu-depth",
        );
    }

    /// Generate the full pyramid from a float depth texture
    /// view (R16Float / R32Float normalized depth) of
    /// `src_width`x`src_height`. Same contract as
    /// [`Self::encode_from_depth`].
    pub fn encode_from_float(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        src_width: u32,
        src_height: u32,
    ) {
        let pipeline = self.copy_float_pipeline.clone();
        self.encode(
            device,
            encoder,
            &pipeline,
            None,
            src_view,
            src_width,
            src_height,
            "gpu-float-depth",
        );
    }

    /// Blocking readback of one mip level as
    /// `(width, height, row-major texels)`. Tools/tests
    /// only: stalls the queue, and only sees generations
    /// the caller has already submitted.
    pub fn readback_level(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        level: u32,
    ) -> Result<(u32, u32, Vec<f32>), String> {
        if level >= self.levels {
            return Err(format!(
                "depth pyramid readback: level {level} out of range ({} levels)",
                self.levels
            ));
        }
        let (w, h) = self.level_dims(level);
        let bytes_per_row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sevyn-depth-pyramid-readback"),
            size: bytes_per_row as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sevyn-depth-pyramid-readback"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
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
            .map_err(|_| "depth pyramid readback channel closed".to_string())?
            .map_err(|e| format!("depth pyramid readback map failed: {e:?}"))?;
        let data = slice.get_mapped_range();
        let mut out = vec![0.0f32; (w * h) as usize];
        for y in 0..h as usize {
            let row =
                &data[y * bytes_per_row as usize..y * bytes_per_row as usize + w as usize * 4];
            for x in 0..w as usize {
                out[y * w as usize + x] = f32::from_le_bytes([
                    row[x * 4],
                    row[x * 4 + 1],
                    row[x * 4 + 2],
                    row[x * 4 + 3],
                ]);
            }
        }
        drop(data);
        staging.unmap();
        Ok((w, h, out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device_or_skip() -> Option<(wgpu::Device, wgpu::Queue, String)> {
        let renderer = match crate::wgpu_backend::WgpuRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP depth_pyramid_gpu test: {e}");
                return None;
            }
        };
        let info = format!(
            "{} {} software={}",
            renderer.info.backend, renderer.info.name, renderer.info.software
        );
        eprintln!("depth_pyramid_gpu adapter: {info}");
        Some((renderer.device().clone(), renderer.queue().clone(), info))
    }

    #[test]
    fn naga_validates_depth_pyramid_wgsl() {
        for (name, source) in [
            ("depth_copy", DEPTH_COPY_WGSL),
            ("depth_copy_float", DEPTH_COPY_FLOAT_WGSL),
            ("depth_downsample", DEPTH_DOWNSAMPLE_WGSL),
            ("depth_copy_compare_fallback", DEPTH_COPY_COMPARE_WGSL),
        ] {
            crate::gpu_virtual::validate_wgsl(source).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    #[test]
    fn knobs_and_level_math() {
        assert_eq!(
            DepthPyramidKnobs::for_tier(0),
            DepthPyramidKnobs {
                tier: 0,
                max_levels: 8,
                base_divisor: 2
            }
        );
        assert_eq!(
            DepthPyramidKnobs::for_tier(1),
            DepthPyramidKnobs {
                tier: 1,
                max_levels: 12,
                base_divisor: 1
            }
        );
        for tier in [2u8, 3, 255] {
            let k = DepthPyramidKnobs::for_tier(tier);
            assert_eq!(k.tier, tier);
            assert_eq!(k.max_levels, 16);
            assert_eq!(k.base_divisor, 1);
        }

        // Base dims: ceil-divide, min 1.
        assert_eq!(base_dims(1920, 1080, 2), (960, 540));
        assert_eq!(base_dims(65, 37, 2), (33, 19));
        assert_eq!(base_dims(64, 36, 1), (64, 36));
        assert_eq!(base_dims(1, 1, 2), (1, 1));
        assert_eq!(base_dims(64, 36, 0), (64, 36));

        // Level counts reach 1x1 unless capped.
        assert_eq!(level_count(64, 36, 12), 7);
        assert_eq!(level_count(1, 1, 16), 1);
        assert_eq!(level_count(960, 540, 8), 8);
        assert_eq!(level_count(1920, 1080, 16), 11);
        assert_eq!(level_count(64, 36, 0), 1);

        // Floor-halved dims, min 1.
        let dims: Vec<(u32, u32)> = (0..7).map(|l| level_dims_for(64, 36, l)).collect();
        assert_eq!(
            dims,
            vec![(64, 36), (32, 18), (16, 9), (8, 4), (4, 2), (2, 1), (1, 1)]
        );
        let odd: Vec<(u32, u32)> = (0..7).map(|l| level_dims_for(65, 37, l)).collect();
        assert_eq!(
            odd,
            vec![(65, 37), (32, 18), (16, 9), (8, 4), (4, 2), (2, 1), (1, 1)]
        );
        assert_eq!(level_dims_for(64, 36, 40), (1, 1));
    }

    /// Independent CPU expectation for one downsample step:
    /// floor dims, 2x2 max, trailing edge column/row folded
    /// into the last texel when the source dim is odd.
    fn expected_downsample(sw: u32, sh: u32, src: &[f32]) -> (u32, u32, Vec<f32>) {
        let dw = (sw / 2).max(1);
        let dh = (sh / 2).max(1);
        let mut out = vec![0.0f32; (dw * dh) as usize];
        for y in 0..dh {
            for x in 0..dw {
                let x0 = (x * 2).min(sw);
                let y0 = (y * 2).min(sh);
                let mut x1 = (x * 2 + 2).min(sw);
                let mut y1 = (y * 2 + 2).min(sh);
                if sw % 2 == 1 && x + 1 == dw {
                    x1 = (x * 2 + 3).min(sw);
                }
                if sh % 2 == 1 && y + 1 == dh {
                    y1 = (y * 2 + 3).min(sh);
                }
                let mut m: Option<f32> = None;
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let v = src[(sy * sw + sx) as usize].clamp(0.0, 1.0);
                        m = Some(m.map_or(v, |cur: f32| cur.max(v)));
                    }
                }
                out[(y * dw + x) as usize] = m.unwrap_or(1.0);
            }
        }
        (dw, dh, out)
    }

    fn upload_float_depth(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        data: &[f32],
    ) -> wgpu::Texture {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-test-float-depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        texture
    }

    /// Generate from a float source and compare every level
    /// against the independent CPU expectation. Level 0 is
    /// the clamped source itself (divisor 1).
    fn check_float_pyramid(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        pattern: &[f32],
    ) -> GpuDepthPyramid {
        let src = upload_float_depth(device, queue, w, h, pattern);
        let src_view = src.create_view(&Default::default());
        let mut pyramid = GpuDepthPyramid::new(device, w, h, DepthPyramidKnobs::for_tier(1));
        assert_eq!((pyramid.width, pyramid.height), (w, h));
        assert_eq!(pyramid.last_source_label, "none");
        let mut encoder = device.create_command_encoder(&Default::default());
        pyramid.encode_from_float(device, &mut encoder, &src_view, w, h);
        queue.submit([encoder.finish()]);

        assert_eq!(pyramid.generations, 1);
        assert_eq!(pyramid.dispatches, pyramid.levels as u64);
        assert_eq!(pyramid.scratch_copies, (pyramid.levels - 1) as u64);
        assert_eq!(pyramid.last_source_label, "gpu-float-depth");
        let expected_texels: u64 = (0..pyramid.levels)
            .map(|l| {
                let (lw, lh) = pyramid.level_dims(l);
                lw as u64 * lh as u64
            })
            .sum();
        assert_eq!(pyramid.texels_processed, expected_texels);

        let (mut ew, mut eh, mut expected) = (
            w,
            h,
            pattern
                .iter()
                .map(|v| v.clamp(0.0, 1.0))
                .collect::<Vec<f32>>(),
        );
        for level in 0..pyramid.levels {
            let (rw, rh, got) = pyramid
                .readback_level(device, queue, level)
                .unwrap_or_else(|e| panic!("readback level {level}: {e}"));
            assert_eq!((rw, rh), (ew, eh), "level {level} dims");
            assert_eq!((rw, rh), pyramid.level_dims(level));
            assert_eq!(got, expected, "level {level} texels");
            let next = expected_downsample(ew, eh, &expected);
            ew = next.0;
            eh = next.1;
            expected = next.2;
        }
        // Farthest texel propagates to the 1x1 tail.
        let global_max = pattern.iter().fold(0.0f32, |a, v| a.max(v.clamp(0.0, 1.0)));
        let (_, _, tail) = pyramid
            .readback_level(device, queue, pyramid.levels - 1)
            .expect("tail readback");
        assert_eq!(tail, vec![global_max]);
        pyramid
    }

    #[test]
    fn gpu_float_pyramid_matches_cpu_max_downsample() {
        let Some((device, queue, _)) = device_or_skip() else {
            return;
        };

        // 64x36: varying mid-depth field, a near wall, a far
        // patch, and a unique-max bottom row. The bottom
        // row only survives the 9 -> 4 height step if the
        // edge row is folded in, so the CPU comparison
        // catches a dropped edge.
        let (w, h) = (64u32, 36u32);
        let mut pattern = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let mut v = 0.30 + 0.005 * ((x * 7 + y * 13) % 40) as f32;
                if (8..24).contains(&x) && (8..20).contains(&y) {
                    v = 0.10; // near wall
                }
                if (40..48).contains(&x) && (4..12).contains(&y) {
                    v = 0.90; // far patch
                }
                if y == h - 1 {
                    v = 0.97; // unique max, bottom edge row
                }
                pattern[(y * w + x) as usize] = v;
            }
        }
        let pyramid = check_float_pyramid(&device, &queue, w, h, &pattern);
        assert_eq!(pyramid.levels, 7);
        assert!(pyramid
            .readback_level(&device, &queue, pyramid.levels)
            .is_err());

        // 65x37 (odd both axes): unique max in the last
        // column, second in the last row; both must fold
        // into the floor-dim chain instead of dropping.
        let (w, h) = (65u32, 37u32);
        let mut pattern = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let mut v = 0.25 + 0.004 * ((x * 11 + y * 5) % 50) as f32;
                if (16..32).contains(&x) && (10..24).contains(&y) {
                    v = 0.08; // near wall
                }
                if y == h - 1 {
                    v = 0.96;
                }
                if x == w - 1 {
                    v = 0.98; // unique max, right edge column
                }
                pattern[(y * w + x) as usize] = v;
            }
        }
        let pyramid = check_float_pyramid(&device, &queue, w, h, &pattern);
        assert_eq!(pyramid.levels, 7);

        // Tier 0 divisor 2: mip 0 is the 2x2 max-reduce of
        // the 64x36 source above the wall/far/edge pattern,
        // not a point sample.
        let (w, h) = (64u32, 36u32);
        let mut pattern = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let mut v = 0.20 + 0.006 * ((x * 3 + y * 17) % 60) as f32;
                if x == 63 && y == 35 {
                    v = 0.99;
                }
                pattern[(y * w + x) as usize] = v;
            }
        }
        let src = upload_float_depth(&device, &queue, w, h, &pattern);
        let src_view = src.create_view(&Default::default());
        let mut pyramid = GpuDepthPyramid::new(&device, w, h, DepthPyramidKnobs::for_tier(0));
        assert_eq!((pyramid.width, pyramid.height), (32, 18));
        assert_eq!(pyramid.levels, 6);
        let mut encoder = device.create_command_encoder(&Default::default());
        pyramid.encode_from_float(&device, &mut encoder, &src_view, w, h);
        queue.submit([encoder.finish()]);
        let (rw, rh, got) = pyramid
            .readback_level(&device, &queue, 0)
            .expect("tier0 mip0");
        assert_eq!((rw, rh), (32, 18));
        let mut expected = vec![0.0f32; (rw * rh) as usize];
        for y in 0..rh {
            for x in 0..rw {
                let mut m = 0.0f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        m = m.max(pattern[((y * 2 + dy) * w + x * 2 + dx) as usize]);
                    }
                }
                expected[(y * rw + x) as usize] = m;
            }
        }
        assert_eq!(got, expected, "tier0 mip0 is the 2x2 max-reduce");
        let (_, _, tail) = pyramid
            .readback_level(&device, &queue, pyramid.levels - 1)
            .expect("tier0 tail");
        assert_eq!(tail, vec![0.99]);
    }

    #[test]
    fn gpu_depth_pyramid_from_hardware_depth() {
        let Some((device, queue, _)) = device_or_skip() else {
            return;
        };
        // Populate a Depth32Float texture for real: clear to
        // 0.75, draw a fullscreen triangle at depth 0.25
        // scissored to the left half. No queue.write_texture
        // on depth formats, no faked source.
        let (w, h) = (32u32, 18u32);
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-test-depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&Default::default());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-test-depth-triangle"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(pos[i], 0.25, 1.0);
}
@fragment
fn fs() {}
"#
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sevyn-test-depth-triangle"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-test-depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.75),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_scissor_rect(0, 0, w / 2, h);
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);

        let mut pyramid = GpuDepthPyramid::new(&device, w, h, DepthPyramidKnobs::for_tier(1));
        let mut encoder = device.create_command_encoder(&Default::default());
        pyramid.encode_from_depth(&device, &mut encoder, &depth_view, w, h);
        queue.submit([encoder.finish()]);
        assert_eq!(pyramid.last_source_label, "gpu-depth");
        eprintln!(
            "depth copy compare fallback (GL textureLoad-depth): {}",
            pyramid.depth_copy_compare_fallback
        );
        assert_eq!(pyramid.generations, 1);
        assert_eq!(pyramid.dispatches, pyramid.levels as u64);

        let (rw, rh, got) = pyramid
            .readback_level(&device, &queue, 0)
            .expect("depth mip0");
        assert_eq!((rw, rh), (w, h));
        let mut expected = vec![0.75f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w / 2 {
                expected[(y * w + x) as usize] = 0.25;
            }
        }
        if pyramid.depth_copy_compare_fallback {
            // Reconstructed depth: conservative upper bound,
            // true value + at most 2^-20.
            for (g, e) in got.iter().zip(expected.iter()) {
                assert!(
                    *g >= *e && *g <= *e + 0.000002,
                    "fallback depth {g} vs expected {e}"
                );
            }
        } else {
            assert_eq!(got, expected, "left half 0.25, right half clear 0.75");
        }
        let (_, _, tail) = pyramid
            .readback_level(&device, &queue, pyramid.levels - 1)
            .expect("depth tail");
        assert_eq!(tail.len(), 1);
        assert!(
            tail[0] >= 0.75 && tail[0] <= 0.75 + 0.000002,
            "farthest depth reaches 1x1: {}",
            tail[0]
        );
    }
}
