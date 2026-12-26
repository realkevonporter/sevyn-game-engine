//! wgpu backend behind the draw-list (slice 2, 2026-12-25).
//!
//! Renders the same painter-ordered draw-list the RN Views
//! fallback draws, as instanced quads on a real GPU device:
//! Vulkan where an ICD exists, GL (Mesa EGL/GLES — what the
//! SevynOS image stages today) otherwise, and a software adapter
//! (llvmpipe/SwiftShader class) only as the last resort. The
//! adapter actually chosen is reported verbatim (backend, device
//! name, device type, software flag) so the app labels the
//! surface honestly — a CPU adapter is never dressed as GPU.
//!
//! Presentation: the frame renders into an offscreen texture and
//! is read back to RGBA for the surface host (sevyn-gamed), which
//! publishes it into the /sevyn-game-<id> SHM segment the Fabric
//! SevynGameView composites — the MapFrame/WebFrame pattern, not
//! a WebView/canvas disguise. A direct wl_subsurface swapchain
//! is the follow-up once Genesis exposes subsurface placement to
//! app windows; until then this is the smallest real surface.
//!
//! Shader: instanced quad, rounded-corner SDF (coins/player read
//! round, same radius the draw-list carries), top-light vertical
//! gradient as the directional term, fog already applied CPU-side
//! in instance.rs. Depth test off, draw in list order: painter's
//! algorithm identical to the RN Views path.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::instance::{instances_from_draw_list, parse_hex_color, InstanceQuad, SKY_HEX};
use crate::mesh::{mat_mul, Camera3d, Mat4, Model};
use crate::render::Quad;

const SHADER: &str = r#"
struct Viewport { size: vec2<f32>, _pad: vec2<f32> };
@group(0) @binding(0) var<uniform> viewport: Viewport;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) local: vec2<f32>,
  @location(2) half_size: vec2<f32>,
  @location(3) radius: f32,
  @location(4) shade: f32,
  @location(5) material: f32,
  @location(6) phase: f32,
  @location(7) uv: vec2<f32>,
  @location(8) screen: vec2<f32>,
};

@vertex
fn vs_main(
  @builtin(vertex_index) vi: u32,
  @location(0) rect: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) extra: vec4<f32>,
) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
  );
  let c = corners[vi];
  let px = rect.xy + c * rect.zw;
  var out: VsOut;
  out.pos = vec4<f32>(
    px.x / viewport.size.x * 2.0 - 1.0,
    1.0 - px.y / viewport.size.y * 2.0,
    0.0, 1.0,
  );
  out.color = color;
  out.local = (c - vec2<f32>(0.5, 0.5)) * rect.zw;
  out.half_size = rect.zw * 0.5;
  out.radius = extra.x;
  out.shade = extra.y;
  out.material = extra.z;
  out.phase = extra.w;
  out.uv = c;
  out.screen = px / viewport.size;
  return out;
}

fn hash(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}
fn grain(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2<f32>(1.0, 0.0)), u.x),
    mix(hash(i + vec2<f32>(0.0, 1.0)), hash(i + vec2<f32>(1.0, 1.0)), u.x),
    u.y,
  );
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let r = min(in.radius, min(in.half_size.x, in.half_size.y));
  let q = abs(in.local) - (in.half_size - vec2<f32>(r, r));
  let d = length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
  let coverage = clamp(0.5 - d, 0.0, 1.0);
  if (coverage <= 0.0) { discard; }
  let mat = i32(in.material + 0.5);
  var rgb = in.color.rgb;
  var alpha = in.color.a;
  let t = clamp(in.local.y / max(in.half_size.y, 1.0) * 0.5 + 0.5, 0.0, 1.0);
  var light = mix(1.08, 0.88, t) * in.shade;

  if (mat == 4) {
    let top = vec3<f32>(0.36, 0.66, 0.92);
    let horizon = vec3<f32>(0.84, 0.95, 1.0);
    rgb = mix(top, horizon, clamp(in.screen.y / 0.62, 0.0, 1.0));
    let sun_d = distance(in.screen * vec2<f32>(1.6, 1.0), vec2<f32>(1.25, 0.16));
    rgb += vec3<f32>(1.0, 0.92, 0.66) * pow(clamp(1.0 - sun_d, 0.0, 1.0), 3.0) * 0.55;
    light = 1.0;
  } else if (mat == 1) {
    let n = grain(vec2<f32>(in.local.x * 0.32, in.local.y * 0.32 + in.phase * 7.0));
    let speckle = hash(floor(vec2<f32>(in.local.x * 0.9, in.local.y * 0.9 + in.phase * 19.0)));
    rgb *= 0.80 + n * 0.34 + step(0.93, speckle) * 0.28;
    let wear = smoothstep(0.30, 0.0, abs(fract(in.uv.x * 3.0) - 0.5));
    rgb *= 1.0 - wear * 0.10;
  } else if (mat == 2) {
    let blades = grain(vec2<f32>(in.local.x * 1.4 + in.phase * 2.0, in.local.y * 0.22));
    let patches = grain(vec2<f32>(in.uv.x * 9.0, in.phase * 0.55));
    rgb *= 0.72 + blades * 0.36 + patches * 0.12;
    rgb = mix(rgb, rgb * vec3<f32>(0.82, 1.08, 0.78), patches * 0.6);
  } else if (mat == 3) {
    let chip = grain(vec2<f32>(in.local.x * 0.7, in.local.y * 0.7 + in.phase * 11.0));
    alpha *= 0.72 + chip * 0.28;
    rgb *= 0.90 + chip * 0.14;
  } else if (mat == 5) {
    let c = in.local / max(in.half_size, vec2<f32>(1.0, 1.0));
    let dist = length(c);
    let rim = smoothstep(0.68, 0.80, dist) * smoothstep(1.0, 0.92, dist);
    rgb = mix(rgb, rgb * vec3<f32>(0.72, 0.52, 0.10), rim * 0.85);
    let shine = pow(clamp(1.0 - distance(c, vec2<f32>(-0.34, -0.38)), 0.0, 1.0), 2.4);
    rgb += vec3<f32>(1.0, 0.94, 0.72) * shine * (0.35 + 0.30 * abs(sin(in.phase)));
    let emboss = smoothstep(0.05, 0.0, abs(dist - 0.52));
    rgb *= 1.0 - emboss * 0.16;
    light = mix(1.04, 0.96, t) * in.shade;
  } else if (mat == 6 || mat == 7 || mat == 8) {
    let stripe = step(0.5, fract((in.local.x + in.local.y) / 15.0));
    let dark = vec3<f32>(0.10, 0.11, 0.14);
    if (mat == 8) {
      rgb = mix(rgb, rgb * 1.35 + vec3<f32>(0.08, 0.03, 0.14), stripe * 0.75);
    } else {
      rgb = mix(rgb, dark, stripe * 0.82);
    }
    let frame = step(in.uv.x, 0.045) + step(0.955, in.uv.x)
      + step(in.uv.y, 0.07) + step(0.93, in.uv.y);
    rgb *= 1.0 - clamp(frame, 0.0, 1.0) * 0.30;
  } else if (mat == 9) {
    let leaves = grain(vec2<f32>(in.local.x * 0.30 + in.phase, in.local.y * 0.30));
    let clumps = grain(vec2<f32>(in.local.x * 0.08 + in.phase * 0.4, in.local.y * 0.08));
    rgb *= 0.66 + leaves * 0.55 + clumps * 0.28;
    rgb = mix(rgb, rgb * vec3<f32>(0.80, 1.14, 0.76), (1.0 - t) * 0.45);
  } else if (mat == 10) {
    let bark = 0.78 + 0.22 * sin(in.local.x * 1.7 + in.phase)
      + grain(vec2<f32>(in.local.x * 0.6, in.local.y * 0.18)) * 0.18;
    rgb *= bark;
  } else if (mat == 11) {
    let seam = smoothstep(0.035, 0.0, abs(in.uv.x - 0.5));
    rgb *= 0.94 + grain(in.local * 0.55) * 0.10 - seam * 0.14;
    rgb *= 0.86 + 0.14 * sin(in.uv.x * 3.14159);
  } else if (mat == 12) {
    let c = in.local / max(in.half_size, vec2<f32>(1.0, 1.0));
    alpha *= clamp(1.15 - length(c), 0.0, 1.0);
    light = 1.0;
  } else if (mat == 13) {
    let c = in.local / max(in.half_size, vec2<f32>(1.0, 1.0));
    alpha *= clamp(1.1 - length(c), 0.0, 1.0);
    light = 1.0;
  }
  return vec4<f32>(rgb * light, alpha * coverage);
}
"#;


/// What adapter the backend actually got — reported to the app
/// so the surface label is honest (software is labeled software).
#[derive(Clone, Debug)]
pub struct AdapterInfo {
    pub backend: String,    // "Vulkan" | "Gl" | ...
    pub name: String,       // device name from the driver
    pub device_type: String, // "DiscreteGpu" | "IntegratedGpu" | "Cpu" | ...
    pub software: bool,     // device_type == Cpu
}

pub struct WgpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    // Slice 4 textured-mesh path.
    mesh_pipeline: wgpu::RenderPipeline,
    mesh_pipeline_double: wgpu::RenderPipeline,
    wire_pipeline: wgpu::RenderPipeline,
    mesh_bind_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white_texture: wgpu::TextureView,
    gpu_models: Mutex<HashMap<u64, Arc<GpuModel>>>,
    pub info: AdapterInfo,
}

/// One mesh instance to draw this frame. `cache_key` identifies
/// the model's GPU buffers across frames (daemon: hash of path
/// + mtime + size; 0 = upload fresh, still correct).
pub struct MeshDraw<'a> {
    pub model: &'a Model,
    pub cache_key: u64,
    pub transform: Mat4,
    pub wireframe: bool,
    pub tint: [f32; 4],
    /// Painter depth for interleaving with draw-list quads
    /// (smaller = farther, same convention as Quad.z).
    pub sort_z: f32,
}

struct GpuSubMesh {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    line_index_buf: wgpu::Buffer,
    index_count: u32,
    line_index_count: u32,
    base_color: [f32; 4],
    double_sided: bool,
    texture_view: Option<wgpu::TextureView>,
}

struct GpuModel {
    submeshes: Vec<GpuSubMesh>,
}

const MESH_SHADER: &str = r#"
struct Uniforms {
  mvp: mat4x4<f32>,
  model: mat4x4<f32>,
  light_dir: vec4<f32>,
  cam_pos: vec4<f32>,
  tint: vec4<f32>,
  base_color: vec4<f32>,
  flags: vec4<f32>, // x: wireframe
};
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) world: vec3<f32>,
};

@vertex
fn vs_mesh(
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
) -> VsOut {
  var out: VsOut;
  out.pos = u.mvp * vec4<f32>(position, 1.0);
  let world = u.model * vec4<f32>(position, 1.0);
  out.world = world.xyz;
  out.normal = normalize((u.model * vec4<f32>(normal, 0.0)).xyz);
  out.uv = uv;
  return out;
}

@fragment
fn fs_mesh(in: VsOut) -> @location(0) vec4<f32> {
  if (u.flags.x > 0.5) {
    return vec4<f32>(u.tint.rgb, 1.0);
  }
  let texel = textureSample(tex, samp, in.uv);
  let albedo = texel.rgb * u.base_color.rgb * u.tint.rgb;
  let n = normalize(in.normal);
  let l = normalize(u.light_dir.xyz);
  let diffuse = max(dot(n, l), 0.0);
  let view_dir = normalize(u.cam_pos.xyz - in.world);
  let half_dir = normalize(l + view_dir);
  let spec = pow(max(dot(n, half_dir), 0.0), 42.0) * 0.35;
  // Directional sun + hemisphere-ish ambient: the same warm
  // key light the procedural quad shader fakes with gradients.
  let lit = albedo * (0.38 + 0.82 * diffuse) + vec3<f32>(1.0, 0.95, 0.82) * spec;
  return vec4<f32>(lit, texel.a * u.base_color.a * u.tint.a);
}
"#;


fn request_adapter(instance: &wgpu::Instance, fallback: bool) -> Option<wgpu::Adapter> {
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: fallback,
        compatible_surface: None,
    }))
}

impl WgpuRenderer {
    /// Create the renderer on the best adapter available. Err
    /// (with the reason) when no adapter/device exists at all —
    /// the caller falls back to RN Views and labels it.
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        // Real GPU first; software adapter only if nothing else.
        let adapter = request_adapter(&instance, false)
            .or_else(|| request_adapter(&instance, true))
            .ok_or_else(|| "no wgpu adapter (Vulkan/GL unavailable)".to_string())?;
        let ai = adapter.get_info();
        let info = AdapterInfo {
            backend: format!("{:?}", ai.backend),
            name: ai.name.clone(),
            device_type: format!("{:?}", ai.device_type),
            software: ai.device_type == wgpu::DeviceType::Cpu,
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("sevyn-game-engine"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("wgpu device request failed: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-game-quads"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewport"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bind_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });
        // Instance layout: rect(4) + color(4) + radius/shade/material/phase(4).
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: 48,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 16,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 2,
                },
            ],
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sevyn-game-quads"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[instance_layout],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        // ---- Slice 4: textured mesh pipelines ----
        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-game-mesh"),
            source: wgpu::ShaderSource::Wgsl(MESH_SHADER.into()),
        });
        let mesh_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mesh-bind"),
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
        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh-layout"),
            bind_group_layouts: &[&mesh_bind_layout],
            push_constant_ranges: &[],
        });
        // Vertex: pos(3) + normal(3) + uv(2) = 32 bytes.
        let mesh_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: 32,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: 2,
                },
            ],
        };
        let make_mesh_pipeline = |label: &str,
                                  topology: wgpu::PrimitiveTopology,
                                  cull: Option<wgpu::Face>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&mesh_layout),
                vertex: wgpu::VertexState {
                    module: &mesh_shader,
                    entry_point: Some("vs_mesh"),
                    compilation_options: Default::default(),
                    buffers: &[mesh_vertex_layout.clone()],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &mesh_shader,
                    entry_point: Some("fs_mesh"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let mesh_pipeline = make_mesh_pipeline(
            "mesh",
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::Face::Back),
        );
        let mesh_pipeline_double =
            make_mesh_pipeline("mesh-double", wgpu::PrimitiveTopology::TriangleList, None);
        let wire_pipeline =
            make_mesh_pipeline("mesh-wire", wgpu::PrimitiveTopology::LineList, None);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mesh-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let white = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mesh-white"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &white,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let white_texture = white.create_view(&Default::default());
        Ok(Self {
            device,
            queue,
            pipeline,
            uniform,
            bind_group,
            mesh_pipeline,
            mesh_pipeline_double,
            wire_pipeline,
            mesh_bind_layout,
            sampler,
            white_texture,
            gpu_models: Mutex::new(HashMap::new()),
            info,
        })
    }

    /// Render one draw-list frame at w x h into RGBA bytes
    /// (row-major, alpha 255). Sky clears the frame.
    pub fn render(&self, quads: &[Quad], width: u32, height: u32) -> Result<Vec<u8>, String> {
        let instances = instances_from_draw_list(quads);
        self.render_instances(&instances, width, height)
    }

    pub fn render_instances(
        &self,
        instances: &[InstanceQuad],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        self.render_ops(instances, &[], None, width, height)
    }

    /// Slice 4: quads + textured glTF mesh instances in one
    /// frame. Mesh draws interleave with the painter-ordered
    /// quads by sort_z (a coin behind an obstacle is covered by
    /// it; a coin in front covers it), and meshes depth-test
    /// against each other. Camera required when draws non-empty.
    pub fn render_frame(
        &self,
        quads: &[Quad],
        draws: &[MeshDraw],
        camera: Option<Camera3d>,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        if !draws.is_empty() && camera.is_none() {
            return Err("mesh draws require a camera".into());
        }
        let instances = instances_from_draw_list(quads);
        self.render_ops(&instances, draws, camera, width, height)
    }

    fn gpu_model(&self, draw: &MeshDraw) -> Arc<GpuModel> {
        if draw.cache_key != 0 {
            if let Some(hit) = self.gpu_models.lock().unwrap().get(&draw.cache_key) {
                return hit.clone();
            }
        }
        let mut submeshes = Vec::new();
        for mesh in &draw.model.meshes {
            let mut vbytes = Vec::with_capacity(mesh.vertices.len() * 32);
            for v in &mesh.vertices {
                for f in v.pos.iter().chain(v.normal.iter()).chain(v.uv.iter()) {
                    vbytes.extend_from_slice(&f.to_le_bytes());
                }
            }
            let vertex_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mesh-vertices"),
                size: vbytes.len().max(32) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !vbytes.is_empty() {
                self.queue.write_buffer(&vertex_buf, 0, &vbytes);
            }
            let ibytes: Vec<u8> = mesh
                .indices
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect();
            let index_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mesh-indices"),
                size: ibytes.len().max(4) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !ibytes.is_empty() {
                self.queue.write_buffer(&index_buf, 0, &ibytes);
            }
            // Wireframe edges from the triangle list (real edges,
            // deduplication skipped — overdraw is invisible).
            let mut line_indices: Vec<u32> = Vec::with_capacity(mesh.indices.len() * 2);
            for tri in mesh.indices.chunks_exact(3) {
                line_indices.extend_from_slice(&[tri[0], tri[1], tri[1], tri[2], tri[2], tri[0]]);
            }
            let lbytes: Vec<u8> = line_indices
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect();
            let line_index_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mesh-lines"),
                size: lbytes.len().max(4) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !lbytes.is_empty() {
                self.queue.write_buffer(&line_index_buf, 0, &lbytes);
            }
            let texture_view = mesh.texture.as_ref().map(|tex| {
                let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("mesh-texture"),
                    size: wgpu::Extent3d {
                        width: tex.width,
                        height: tex.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    // Authored values as-is, matching the quad
                    // path's colour handling (no gamma split).
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &tex.rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(tex.width * 4),
                        rows_per_image: Some(tex.height),
                    },
                    wgpu::Extent3d {
                        width: tex.width,
                        height: tex.height,
                        depth_or_array_layers: 1,
                    },
                );
                texture.create_view(&Default::default())
            });
            submeshes.push(GpuSubMesh {
                vertex_buf,
                index_buf,
                line_index_buf,
                index_count: mesh.indices.len() as u32,
                line_index_count: line_indices.len() as u32,
                base_color: mesh.base_color,
                double_sided: mesh.double_sided,
                texture_view,
            });
        }
        let gpu = Arc::new(GpuModel { submeshes });
        if draw.cache_key != 0 {
            let mut cache = self.gpu_models.lock().unwrap();
            if cache.len() > 64 {
                cache.clear();
            }
            cache.insert(draw.cache_key, gpu.clone());
        }
        gpu
    }

    fn render_ops(
        &self,
        instances: &[InstanceQuad],
        draws: &[MeshDraw],
        camera: Option<Camera3d>,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 || width > 1920 || height > 1080 {
            return Err(format!("bad frame size {width}x{height}"));
        }
        let sky = parse_hex_color(SKY_HEX).unwrap();
        self.queue.write_buffer(
            &self.uniform,
            0,
            &[
                (width as f32).to_le_bytes(),
                (height as f32).to_le_bytes(),
                [0u8; 4],
                [0u8; 4],
            ]
            .concat(),
        );
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-game-frame"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let depth_view = if draws.is_empty() {
            None
        } else {
            let depth = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sevyn-game-depth"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            Some(depth.create_view(&Default::default()))
        };

        // Instance buffer (48 bytes per instance).
        let mut bytes = Vec::with_capacity(instances.len() * 48);
        for i in instances {
            for v in i.rect.iter().chain(i.color.iter()) {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            bytes.extend_from_slice(&i.radius.to_le_bytes());
            bytes.extend_from_slice(&i.shade.to_le_bytes());
            bytes.extend_from_slice(&i.material.to_le_bytes());
            bytes.extend_from_slice(&i.phase.to_le_bytes());
        }
        let instance_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: bytes.len().max(48) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !bytes.is_empty() {
            self.queue.write_buffer(&instance_buf, 0, &bytes);
        }

        // Prepare mesh draws: GPU model + per-draw uniform/bind
        // groups (one per submesh: base colour differs).
        struct Prepared<'a> {
            draw: &'a MeshDraw<'a>,
            gpu: Arc<GpuModel>,
            bind_groups: Vec<wgpu::BindGroup>,
            _uniforms: Vec<wgpu::Buffer>,
        }
        let aspect = width as f32 / height as f32;
        let view_proj = camera.map(|c| c.view_proj(aspect));
        let mut prepared: Vec<Prepared> = Vec::new();
        for draw in draws {
            let gpu = self.gpu_model(draw);
            let cam = camera.unwrap();
            let mvp = mat_mul(&view_proj.unwrap(), &draw.transform);
            let mut bind_groups = Vec::new();
            let mut uniforms = Vec::new();
            for sub in &gpu.submeshes {
                let mut data: Vec<u8> = Vec::with_capacity(256);
                for f in mvp.iter().chain(draw.transform.iter()) {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                // Sun direction (normalized in shader), camera
                // position, tint, base colour, flags.
                for f in [0.45f32, 0.85, 0.55, 0.0] {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in [cam.eye[0], cam.eye[1], cam.eye[2], 1.0] {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in draw.tint {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in sub.base_color {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in [if draw.wireframe { 1.0f32 } else { 0.0 }, 0.0, 0.0, 0.0] {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mesh-uniform"),
                    size: data.len() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue.write_buffer(&uniform, 0, &data);
                let tex_view = sub.texture_view.as_ref().unwrap_or(&self.white_texture);
                bind_groups.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mesh-bind"),
                    layout: &self.mesh_bind_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(tex_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                }));
                uniforms.push(uniform);
            }
            prepared.push(Prepared {
                draw,
                gpu,
                bind_groups,
                _uniforms: uniforms,
            });
        }
        // Far-to-near mesh order for painter interleave.
        let mut mesh_order: Vec<usize> = (0..prepared.len()).collect();
        mesh_order.sort_by(|&a, &b| {
            prepared[a]
                .draw
                .sort_z
                .partial_cmp(&prepared[b].draw.sort_z)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let padded_row = (width * 4).div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Ops: quad batches and mesh draws interleaved by z.
        // First op clears colour; first mesh op clears depth.
        let mut cleared = false;
        let mut depth_cleared = false;
        let mut quad_at = 0usize;
        let run_quads = |encoder: &mut wgpu::CommandEncoder,
                         cleared: &mut bool,
                         from: usize,
                         to: usize| {
            if from >= to && *cleared {
                return;
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-game-quads"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if *cleared {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(wgpu::Color {
                                r: sky[0] as f64,
                                g: sky[1] as f64,
                                b: sky[2] as f64,
                                a: 1.0,
                            })
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            *cleared = true;
            if to > from {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, instance_buf.slice(..));
                pass.draw(0..6, from as u32..to as u32);
            }
        };
        for &mi in &mesh_order {
            let prep = &prepared[mi];
            // Quads at or behind this mesh first.
            let mut to = quad_at;
            while to < instances.len() && instances[to].z <= prep.draw.sort_z {
                to += 1;
            }
            run_quads(&mut encoder, &mut cleared, quad_at, to);
            quad_at = to;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-game-mesh"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if cleared {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(wgpu::Color {
                                r: sky[0] as f64,
                                g: sky[1] as f64,
                                b: sky[2] as f64,
                                a: 1.0,
                            })
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|dv| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view: dv,
                        depth_ops: Some(wgpu::Operations {
                            load: if depth_cleared {
                                wgpu::LoadOp::Load
                            } else {
                                wgpu::LoadOp::Clear(1.0)
                            },
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            cleared = true;
            depth_cleared = true;
            for (si, sub) in prep.gpu.submeshes.iter().enumerate() {
                let pipeline = if prep.draw.wireframe {
                    &self.wire_pipeline
                } else if sub.double_sided {
                    &self.mesh_pipeline_double
                } else {
                    &self.mesh_pipeline
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &prep.bind_groups[si], &[]);
                pass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                if prep.draw.wireframe {
                    pass.set_index_buffer(
                        sub.line_index_buf.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..sub.line_index_count, 0, 0..1);
                } else {
                    pass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..sub.index_count, 0, 0..1);
                }
            }
        }
        run_quads(&mut encoder, &mut cleared, quad_at, instances.len());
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
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "wgpu readback channel closed".to_string())?
            .map_err(|e| format!("wgpu readback map failed: {e:?}"))?;
        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height {
            let start = (row * padded_row) as usize;
            out.extend_from_slice(&data[start..start + (width * 4) as usize]);
        }
        drop(data);
        readback.unmap();
        // Opaque surface: force alpha (SDF fringe blends colour,
        // the segment contract is alpha 255).
        for px in out.chunks_exact_mut(4) {
            px[3] = 255;
        }
        Ok(out)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::draw_list;
    use crate::runner::{Input, Runner, FIXED_DT};

    /// Real wgpu render when an adapter exists; honest skip (not
    /// a fake pass) when the test box has no Vulkan/GL adapter.
    #[test]
    fn wgpu_renders_draw_list_or_reports_no_adapter() {
        let renderer = match WgpuRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP wgpu render test: {e}");
                return;
            }
        };
        eprintln!(
            "wgpu adapter: {} {} {} software={}",
            renderer.info.backend, renderer.info.name, renderer.info.device_type,
            renderer.info.software
        );
        let mut r = Runner::new(7, 0);
        r.advance(0.0, Input { start: true, ..Default::default() });
        for _ in 0..60 {
            r.advance(FIXED_DT, Input::default());
        }
        let quads = draw_list(&r, 320.0, 240.0);
        let rgba = renderer.render(&quads, 320, 240).expect("render");
        assert_eq!(rgba.len(), 320 * 240 * 4);
        // Sky gradient at top, track/player below: not blank.
        // (Slice 3 sky bands shade procedurally; the top row is
        // the gradient top, bluer than the flat SKY clear.)
        let sky = parse_hex_color(SKY_HEX).unwrap();
        let top = &rgba[0..4];
        assert!(top[2] > top[0], "sky gradient blue-dominant: {top:?}");
        let non_sky = rgba
            .chunks_exact(4)
            .filter(|p| (p[0] as f32 / 255.0 - sky[0]).abs() > 0.05)
            .count();
        assert!(non_sky > 1000, "track/entities painted: {non_sky}");
        assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
    }
    #[test]
    fn wgpu_renders_textured_gltf_coin_or_reports_no_adapter() {
        let renderer = match WgpuRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP wgpu mesh test: {e}");
                return;
            }
        };
        // Real pipeline: authored coin.glb bytes -> loader ->
        // textured mesh draw with depth + lighting.
        let model = crate::gltf::load_model_embedded(
            "coin.glb",
            &crate::showcase::coin_glb(),
        )
        .unwrap();
        assert!(model.meshes[0].texture.is_some(), "face texture decoded");
        let camera = crate::mesh::Camera3d {
            eye: [0.0, 0.4, 2.2],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 50.0,
            near: 0.01,
            far: 50.0,
        };
        let draw = |wireframe: bool| MeshDraw {
            model: &model,
            cache_key: 42,
            transform: crate::mesh::mat_instance([0.0, 0.0, 0.0], 0.5, 0.0, 1.0),
            wireframe,
            tint: [1.0, 1.0, 1.0, 1.0],
            sort_z: 0.0,
        };
        let rgba = renderer
            .render_frame(&[], &[draw(false)], Some(camera), 320, 240)
            .expect("mesh render");
        let gold = rgba
            .chunks_exact(4)
            .filter(|p| p[0] > 170 && p[1] > 110 && p[2] < 140)
            .count();
        assert!(gold > 800, "textured gold coin painted: {gold} px");
        // Wireframe paints edges only: far fewer gold pixels.
        let wire = renderer
            .render_frame(&[], &[draw(true)], Some(camera), 320, 240)
            .expect("wireframe render");
        let wire_gold = wire
            .chunks_exact(4)
            .filter(|p| p[0] > 170 && p[1] > 110 && p[2] < 140)
            .count();
        assert!(wire_gold < gold / 3, "wireframe sparse: {wire_gold} vs {gold}");
        // Depth: a nearer coin occludes a farther, larger one —
        // centre pixel stays the near coin's gold either order.
        let near = MeshDraw {
            model: &model,
            cache_key: 42,
            transform: crate::mesh::mat_instance([0.0, 0.0, 0.8], 0.0, 0.0, 0.7),
            wireframe: false,
            tint: [1.0, 1.0, 1.0, 1.0],
            sort_z: 0.8,
        };
        let far = MeshDraw {
            model: &model,
            cache_key: 42,
            transform: crate::mesh::mat_instance([0.0, 0.0, -1.5], 0.0, 0.0, 2.2),
            wireframe: false,
            tint: [0.2, 0.2, 1.0, 1.0],
            sort_z: -1.5,
        };
        let both = renderer
            .render_frame(&[], &[near, far], Some(camera), 320, 240)
            .expect("depth render");
        let centre = &both[((120 * 320 + 160) * 4)..((120 * 320 + 160) * 4) + 4];
        assert!(
            centre[0] > centre[2],
            "near gold coin wins centre over far blue: {centre:?}"
        );
    }
}
