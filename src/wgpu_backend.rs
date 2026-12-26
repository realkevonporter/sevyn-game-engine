//! wgpu backend behind the draw-list (slice 2, 2026-12-25;
//! PBR/lighting/shadows + direct-present in engine completion).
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
//! Mesh path (slice 4 + completion): glTF meshes shaded with
//! metallic-roughness PBR (GGX, normal maps via derivative TBN,
//! emissive, alpha MASK/BLEND), directional shadow map with
//! PCF, point/spot lights with inverse-square attenuation,
//! hemisphere ambient, ACES tone mapping. One shadow cascade
//! fitted by the caller (SceneLights.shadow_center/radius).
//!
//! Presentation: SHM readback (render_frame -> RGBA bytes for
//! sevyn-gamed's /sevyn-game-<id> segment) or direct swapchain
//! (render_frame_to_view into a wgpu surface texture the daemon
//! presents to Genesis — no readback; see present.rs). The SHM
//! path remains the labeled fallback when no surface exists.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::instance::{instances_from_draw_list, parse_hex_color, InstanceQuad, SKY_HEX};
use crate::light::{SceneLights, MAX_POINT_SPOT};
use crate::mesh::{mat_mul, AlphaMode, Camera3d, DrawMesh, Mat4, Model};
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
  } else if (mat == 14) {
    // Night sky: deep gradient, hash stars, moon glow.
    let top = vec3<f32>(0.015, 0.025, 0.075);
    let horizon = vec3<f32>(0.10, 0.13, 0.26);
    rgb = mix(top, horizon, clamp(in.screen.y / 0.62, 0.0, 1.0));
    let star_cell = floor(in.screen * vec2<f32>(420.0, 260.0));
    let star = step(0.997, hash(star_cell));
    rgb += vec3<f32>(0.9, 0.95, 1.0) * star * (1.0 - clamp(in.screen.y, 0.0, 1.0));
    let moon_d = distance(in.screen * vec2<f32>(1.6, 1.0), vec2<f32>(1.22, 0.14));
    rgb += vec3<f32>(0.85, 0.90, 1.0) * pow(clamp(1.0 - moon_d, 0.0, 1.0), 6.0) * 0.8;
    rgb += vec3<f32>(0.95, 0.97, 1.0) * smoothstep(0.045, 0.038, moon_d);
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
    pub backend: String,     // "Vulkan" | "Gl" | ...
    pub name: String,        // device name from the driver
    pub device_type: String, // "DiscreteGpu" | "IntegratedGpu" | "Cpu" | ...
    pub software: bool,      // device_type == Cpu
}

/// One mesh instance to draw this frame. `cache_key` identifies
/// the model's GPU buffers across frames (daemon: hash of path
/// + mtime + size; 0 = upload fresh, still correct — animated
/// poses use 0 because vertices change every frame).
pub struct MeshDraw<'a> {
    pub model: &'a Model,
    pub cache_key: u64,
    pub transform: Mat4,
    pub wireframe: bool,
    pub tint: [f32; 4],
    /// Painter depth for interleaving with draw-list quads
    /// (smaller = farther, same convention as Quad.z).
    pub sort_z: f32,
    pub cast_shadow: bool,
    /// Per-instance colours for paint/neon material slots
    /// (sRGB 0..1). Paint replaces albedo on "paint" materials;
    /// neon is the emissive on "neon" materials.
    pub paint: [f32; 3],
    pub neon: [f32; 3],
}

struct GpuSubMesh {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    line_index_buf: wgpu::Buffer,
    index_count: u32,
    line_index_count: u32,
    base_color: [f32; 4],
    double_sided: bool,
    metallic: f32,
    roughness: f32,
    normal_scale: f32,
    emissive: [f32; 3],
    paint_slot: u8,
    alpha_mode: AlphaMode,
    alpha_cutoff: f32,
    texture_view: Option<wgpu::TextureView>,
    mr_texture_view: Option<wgpu::TextureView>,
    normal_texture_view: Option<wgpu::TextureView>,
    emissive_texture_view: Option<wgpu::TextureView>,
}

struct GpuModel {
    submeshes: Vec<GpuSubMesh>,
}

/// Pipelines for one colour-target format (SHM readback is
/// Rgba8Unorm; a swapchain may be Bgra8Unorm/Srgb).
struct Pipelines {
    quad: wgpu::RenderPipeline,
    mesh: wgpu::RenderPipeline,
    mesh_double: wgpu::RenderPipeline,
    wire: wgpu::RenderPipeline,
    post_bright: wgpu::RenderPipeline,
    post_blur: wgpu::RenderPipeline,
    post_composite: wgpu::RenderPipeline,
}

pub struct WgpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    quad_shader: wgpu::ShaderModule,
    mesh_shader: wgpu::ShaderModule,
    shadow_shader: wgpu::ShaderModule,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    quad_bind_layout: wgpu::BindGroupLayout,
    mesh_bind_layout: wgpu::BindGroupLayout,
    lights_bind_layout: wgpu::BindGroupLayout,
    shadow_pipeline: wgpu::RenderPipeline,
    shadow_bind_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    shadow_sampler: wgpu::Sampler,
    post_shader: wgpu::ShaderModule,
    post_bind_layout: wgpu::BindGroupLayout,
    post_sampler: wgpu::Sampler,
    white_texture: wgpu::TextureView,
    flat_normal_texture: wgpu::TextureView,
    black_texture: wgpu::TextureView,
    pipelines: Mutex<HashMap<wgpu::TextureFormat, Arc<Pipelines>>>,
    gpu_models: Mutex<HashMap<u64, Arc<GpuModel>>>,
    pub info: AdapterInfo,
    /// The adapter the device came from (surface capability
    /// checks for direct present).
    pub adapter: wgpu::Adapter,
}

const MESH_SHADER: &str = r#"
struct DrawUniforms {
  mvp: mat4x4<f32>,
  model: mat4x4<f32>,
  tint: vec4<f32>,
  base_color: vec4<f32>,
  // x metallic, y roughness, z normal_scale, w alpha_cutoff
  material: vec4<f32>,
  // xyz emissive, w alpha_mode (0 opaque, 1 mask, 2 blend)
  emissive: vec4<f32>,
  // x wireframe, y output_is_srgb_target, z shadow_bias, w unused
  flags: vec4<f32>,
  // rgb instance paint colour, w slot (0 none, 1 paint, 2 neon)
  paint: vec4<f32>,
  // rgb instance neon colour
  neon: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: DrawUniforms;
@group(0) @binding(1) var base_tex: texture_2d<f32>;
@group(0) @binding(2) var mr_tex: texture_2d<f32>;
@group(0) @binding(3) var normal_tex: texture_2d<f32>;
@group(0) @binding(4) var emissive_tex: texture_2d<f32>;
@group(0) @binding(5) var samp: sampler;

struct PointLight { pos_range: vec4<f32>, color_intensity: vec4<f32> };
struct SpotLight {
  pos_range: vec4<f32>,
  color_intensity: vec4<f32>,
  // xyz direction, w cos(outer)
  dir_cos_outer: vec4<f32>,
  // x cos(inner)
  cone: vec4<f32>,
};
struct Lights {
  // xyz direction TO light, w intensity (0 = no directional)
  dir_light: vec4<f32>,
  // rgb colour, w shadow enabled
  dir_color: vec4<f32>,
  ambient_sky: vec4<f32>,    // rgb, w intensity
  ambient_ground: vec4<f32>, // rgb, w exposure
  cam_pos: vec4<f32>,
  shadow_vp: mat4x4<f32>,
  // x point count, y spot count, z/w viewport px
  counts: vec4<f32>,
  // rgb fog colour (linear), w exp2 density per metre
  fog: vec4<f32>,
  // x wetness 0..1, y bloom strength, z time seconds
  atmo: vec4<f32>,
  points: array<PointLight, 8>,
  spots: array<SpotLight, 8>,
};
@group(1) @binding(0) var<uniform> lights: Lights;
@group(1) @binding(1) var shadow_map: texture_depth_2d;
@group(1) @binding(2) var shadow_samp: sampler_comparison;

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

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
  return pow(c, vec3<f32>(2.2));
}
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}
fn aces(x: vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
               vec3<f32>(0.0), vec3<f32>(1.0));
}
fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
  return a2 / max(3.14159265 * d * d, 1e-7);
}
fn geometry_schlick(n_dot_v: f32, roughness: f32) -> f32 {
  let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
  return n_dot_v / (n_dot_v * (1.0 - k) + k);
}
fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// One light's PBR contribution. l = direction TO the light,
// radiance already includes colour * intensity * attenuation.
fn pbr_light(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>,
             albedo: vec3<f32>, metallic: f32, roughness: f32) -> vec3<f32> {
  let h = normalize(l + v);
  let n_dot_l = max(dot(n, l), 0.0);
  if (n_dot_l <= 0.0) { return vec3<f32>(0.0); }
  let n_dot_v = max(dot(n, v), 0.001);
  let n_dot_h = max(dot(n, h), 0.0);
  let v_dot_h = max(dot(v, h), 0.0);
  let f0 = mix(vec3<f32>(0.04), albedo, metallic);
  let d = distribution_ggx(n_dot_h, roughness);
  let g = geometry_schlick(n_dot_v, roughness) * geometry_schlick(n_dot_l, roughness);
  let f = fresnel_schlick(v_dot_h, f0);
  let spec = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 0.001);
  let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
  return (kd * albedo / 3.14159265 + spec) * radiance * n_dot_l;
}

fn attenuation(distance: f32, range: f32) -> f32 {
  var a = 1.0 / max(distance * distance, 0.0001);
  if (range > 0.0) {
    let f = clamp(1.0 - pow(distance / range, 4.0), 0.0, 1.0);
    a *= f * f;
  }
  return a;
}

fn shadow_factor(world: vec3<f32>, n: vec3<f32>, l: vec3<f32>) -> f32 {
  if (lights.dir_color.w < 0.5) { return 1.0; }
  let clip = lights.shadow_vp * vec4<f32>(world, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
    return 1.0; // outside the cascade: lit (labeled limit)
  }
  let bias = max(0.0025 * (1.0 - dot(n, l)), 0.0006);
  let depth = ndc.z - bias;
  // 3x3 PCF.
  var sum = 0.0;
  let texel = 1.0 / 1024.0;
  for (var dx = -1; dx <= 1; dx++) {
    for (var dy = -1; dy <= 1; dy++) {
      sum += textureSampleCompare(
        shadow_map, shadow_samp,
        uv + vec2<f32>(f32(dx) * texel, f32(dy) * texel), depth);
    }
  }
  return sum / 9.0;
}

fn hash2(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

// Procedural night environment: dark zenith, neon-lit horizon
// band with azimuth striping (signs/windows across the street).
// Reflected by paint, glass and wet asphalt — the cheap env
// probe that makes clearcoat read at night.
fn env_color(dir: vec3<f32>) -> vec3<f32> {
  let horizon = 1.0 - smoothstep(0.0, 0.55, abs(dir.y));
  let az = atan2(dir.z, dir.x);
  let stripe = hash2(vec2<f32>(floor((az + 3.14159) * 9.0), 3.0));
  var neon = vec3<f32>(0.10, 0.16, 0.30);
  if (stripe > 0.72) { neon = vec3<f32>(0.55, 0.14, 0.34); }
  else if (stripe > 0.45) { neon = vec3<f32>(0.08, 0.42, 0.52); }
  else if (stripe > 0.25) { neon = vec3<f32>(0.50, 0.32, 0.10); }
  let zenith = vec3<f32>(0.015, 0.025, 0.06);
  let ground = vec3<f32>(0.02, 0.02, 0.03);
  var col = mix(ground, zenith, smoothstep(-0.25, 0.6, dir.y));
  col += neon * horizon * 0.85;
  return col;
}

// Wet-road specular streak: elongated highlight toward the
// viewer on up-facing, low-roughness (puddle-mask) areas.
// radiance is the light's colour*intensity*attenuation.
fn wet_streak(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>,
              roughness: f32, world: vec3<f32>) -> vec3<f32> {
  let wet = lights.atmo.x;
  if (wet <= 0.01) { return vec3<f32>(0.0); }
  let up = smoothstep(0.55, 0.92, n.y);
  if (up <= 0.0) { return vec3<f32>(0.0); }
  let puddle = smoothstep(0.55, 0.10, roughness);
  // Rain-rippled micro-normal jitter breaks the streak up.
  let jitter = hash2(floor(world.xz * 14.0) + floor(lights.atmo.z * 7.0));
  let nn = normalize(n + vec3<f32>((jitter - 0.5) * 0.045, 0.0,
                                   (hash2(floor(world.zx * 11.0)) - 0.5) * 0.045));
  let r = reflect(-l, nn);
  let spec = pow(max(dot(r, v), 0.0), 64.0);
  let sheen = pow(max(dot(r, v), 0.0), 7.0) * 0.16;
  return radiance * (spec * 1.9 + sheen) * wet * up * (0.25 + 0.75 * puddle);
}

@fragment
fn fs_mesh(in: VsOut) -> @location(0) vec4<f32> {
  if (u.flags.x > 0.5) {
    return vec4<f32>(u.tint.rgb, 1.0);
  }
  let base = textureSample(base_tex, samp, in.uv);
  let alpha = base.a * u.base_color.a * u.tint.a;
  if (u.emissive.w > 0.5 && u.emissive.w < 1.5 && alpha < u.material.w) {
    discard; // alpha MASK
  }
  var albedo = srgb_to_linear(base.rgb * u.base_color.rgb * u.tint.rgb);
  if (u.paint.w > 0.5 && u.paint.w < 1.5) {
    // Paint slot: instance colour is the albedo (texture still
    // modulates for panel detail authored into the base map).
    albedo = srgb_to_linear(base.rgb * u.paint.rgb);
  }
  let mr = textureSample(mr_tex, samp, in.uv);
  let roughness = clamp(u.material.y * mr.g, 0.04, 1.0);
  let metallic = clamp(u.material.x * mr.b, 0.0, 1.0);

  // Normal mapping with derivative TBN (no tangent attribute).
  var n = normalize(in.normal);
  let n_tex = textureSample(normal_tex, samp, in.uv).xyz * 2.0 - 1.0;
  if (abs(n_tex.z) < 0.999 || length(n_tex.xy) > 0.001) {
    let dp1 = dpdx(in.world);
    let dp2 = dpdy(in.world);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) > 1e-8) {
      let tangent = normalize((dp1 * duv2.y - dp2 * duv1.y) / det);
      let bitangent = normalize(cross(n, tangent));
      let mapped = tangent * (n_tex.x * u.material.z)
        + bitangent * (n_tex.y * u.material.z)
        + n * n_tex.z;
      n = normalize(mapped);
    }
  }
  let v = normalize(lights.cam_pos.xyz - in.world);
  var color = vec3<f32>(0.0);

  // Directional sun + shadow.
  if (lights.dir_light.w > 0.0) {
    let l = normalize(lights.dir_light.xyz);
    let shadow = shadow_factor(in.world, n, l);
    color += pbr_light(n, v, l,
      lights.dir_color.rgb * lights.dir_light.w * shadow,
      albedo, metallic, roughness);
  }
  // Point lights.
  let point_count = i32(lights.counts.x + 0.5);
  for (var i = 0; i < 8; i++) {
    if (i >= point_count) { break; }
    let light = lights.points[i];
    let to_light = light.pos_range.xyz - in.world;
    let distance = length(to_light);
    let l = to_light / max(distance, 0.0001);
    let radiance = light.color_intensity.rgb * light.color_intensity.w
      * attenuation(distance, light.pos_range.w);
    color += pbr_light(n, v, l, radiance, albedo, metallic, roughness);
    color += wet_streak(n, v, l, radiance, roughness, in.world);
    if (u.paint.w > 0.5 && u.paint.w < 1.5) {
      // Clearcoat lobe over the paint slot.
      color += pbr_light(n, v, l, radiance, vec3<f32>(0.04), 1.0, 0.07);
    }
  }
  // Spot lights.
  let spot_count = i32(lights.counts.y + 0.5);
  for (var i = 0; i < 8; i++) {
    if (i >= spot_count) { break; }
    let light = lights.spots[i];
    let to_light = light.pos_range.xyz - in.world;
    let distance = length(to_light);
    let l = to_light / max(distance, 0.0001);
    let cos_angle = dot(-l, normalize(light.dir_cos_outer.xyz));
    let cos_outer = light.dir_cos_outer.w;
    let cos_inner = light.cone.x;
    var cone = 0.0;
    if (cos_inner > cos_outer) {
      cone = clamp((cos_angle - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
    } else if (cos_angle >= cos_outer) {
      cone = 1.0;
    }
    let radiance = light.color_intensity.rgb * light.color_intensity.w
      * attenuation(distance, light.pos_range.w) * cone;
    color += pbr_light(n, v, l, radiance, albedo, metallic, roughness);
    color += wet_streak(n, v, l, radiance, roughness, in.world);
    if (u.paint.w > 0.5 && u.paint.w < 1.5) {
      color += pbr_light(n, v, l, radiance, vec3<f32>(0.04), 1.0, 0.07);
    }
  }
  // Hemisphere ambient (diffuse IBL approximation) + env spec.
  let hemi = mix(lights.ambient_ground.rgb, lights.ambient_sky.rgb, n.y * 0.5 + 0.5);
  color += albedo * hemi * lights.ambient_sky.w * (1.0 - metallic * 0.6);
  let f0 = mix(vec3<f32>(0.04), albedo, metallic);
  let fresnel = fresnel_schlick(max(dot(n, v), 0.0), f0);
  color += hemi * fresnel * (1.0 - roughness) * lights.ambient_sky.w * 0.6;
  // Emissive.
  let emissive_texel = textureSample(emissive_tex, samp, in.uv).rgb;
  if (u.paint.w > 1.5) {
    // Neon slot: instance colour glows (texture modulates).
    color += srgb_to_linear(emissive_texel) * u.neon.rgb * 2.2;
  } else {
    color += srgb_to_linear(emissive_texel) * u.emissive.xyz;
  }

  // Environment reflection (paint/glass/wet ground): fresnel-
  // weighted procedural night env, roughness-blurred by mixing
  // toward the hemisphere average.
  {
    let refl = reflect(-v, n);
    let env = env_color(refl);
    let blur_mix = clamp(roughness * 1.15, 0.0, 1.0);
    let env_blurred = mix(env, hemi * 0.7, blur_mix);
    let wet_boost = 0.35 + 0.50 * lights.atmo.x * smoothstep(0.5, 0.92, n.y);
    let env_strength = fresnel * (1.0 - roughness) * (1.0 - roughness)
      * wet_boost * max(lights.ambient_sky.w, 0.35);
    color += env_blurred * env_strength * 1.15;
  }
  // Distance fog / haze (exp2), pre-tonemap.
  if (lights.fog.w > 0.0) {
    let dist = length(lights.cam_pos.xyz - in.world);
    let d = lights.fog.w * dist;
    let f = clamp(1.0 - exp(-d * d), 0.0, 1.0);
    color = mix(color, lights.fog.rgb, f);
  }
  var mapped = aces(color * lights.ambient_ground.w);
  // Vignette on atmosphere scenes (fog/bloom/wet night rigs).
  if (lights.fog.w > 0.0 || lights.atmo.y > 0.01) {
    let uv = in.pos.xy / max(lights.counts.zw, vec2<f32>(1.0));
    let vd = distance(uv, vec2<f32>(0.5, 0.5));
    mapped *= 1.0 - 0.34 * smoothstep(0.42, 0.95, vd);
  }
  if (u.flags.y < 0.5) {
    mapped = linear_to_srgb(mapped);
  }
  return vec4<f32>(mapped, alpha);
}
"#;

const SHADOW_SHADER: &str = r#"
struct ShadowUniforms { light_mvp: mat4x4<f32> };
@group(0) @binding(0) var<uniform> u: ShadowUniforms;
@vertex
fn vs_shadow(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
  return u.light_mvp * vec4<f32>(position, 1.0);
}
"#;

const POST_SHADER: &str = r#"
// Bloom post: soft-knee bright pass, separable gaussian blur,
// additive composite. Params: xy texel size, z threshold or
// strength, w unused.
struct PostParams { texel: vec2<f32>, amount: f32, _pad: f32 };
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;
@group(0) @binding(2) var<uniform> params: PostParams;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>;

struct PostOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex
fn vs_post(@builtin(vertex_index) i: u32) -> PostOut {
  var out: PostOut;
  let x = f32(i32(i & 1u) * 4 - 1);
  let y = f32(i32(i >> 1u) * 4 - 1);
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}
@fragment
fn fs_bright(in: PostOut) -> @location(0) vec4<f32> {
  let c = textureSample(src_tex, src_samp, in.uv).rgb;
  let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  let knee = 0.18;
  let soft = clamp((lum - params.amount + knee) / (2.0 * knee), 0.0, 1.0);
  let weight = max(lum - params.amount, 0.0) + soft * soft * knee;
  return vec4<f32>(c * (weight / max(lum, 0.0001)), 1.0);
}
@fragment
fn fs_blur(in: PostOut) -> @location(0) vec4<f32> {
  let dir = params.texel;
  var sum = textureSample(src_tex, src_samp, in.uv).rgb * 0.227027;
  sum += textureSample(src_tex, src_samp, in.uv + dir * 1.3846).rgb * 0.3162162;
  sum += textureSample(src_tex, src_samp, in.uv - dir * 1.3846).rgb * 0.3162162;
  sum += textureSample(src_tex, src_samp, in.uv + dir * 3.2308).rgb * 0.0702703;
  sum += textureSample(src_tex, src_samp, in.uv - dir * 3.2308).rgb * 0.0702703;
  return vec4<f32>(sum, 1.0);
}
@fragment
fn fs_composite(in: PostOut) -> @location(0) vec4<f32> {
  let scene = textureSample(src_tex, src_samp, in.uv).rgb;
  let bloom = textureSample(bloom_tex, src_samp, in.uv).rgb;
  return vec4<f32>(scene + bloom * params.amount, 1.0);
}
"#;

pub const SHADOW_MAP_SIZE: u32 = 1024;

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
        Self::with_instance(None)
    }

    /// Renderer bound to an existing wgpu Instance (direct
    /// swapchain present: the surface and device must share an
    /// instance). `instance` None = create our own.
    pub fn with_instance(instance: Option<wgpu::Instance>) -> Result<Self, String> {
        let instance = instance.unwrap_or_else(|| {
            wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
                ..Default::default()
            })
        });
        let adapter = request_adapter(&instance, false)
            .or_else(|| request_adapter(&instance, true))
            .ok_or_else(|| "no wgpu adapter (Vulkan/GL unavailable)".to_string())?;
        Self::from_adapter(adapter)
    }

    pub fn from_adapter(adapter: wgpu::Adapter) -> Result<Self, String> {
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

        let quad_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-game-quads"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-game-mesh-pbr"),
            source: wgpu::ShaderSource::Wgsl(MESH_SHADER.into()),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-game-shadow"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_SHADER.into()),
        });
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-game-bloom-post"),
            source: wgpu::ShaderSource::Wgsl(POST_SHADER.into()),
        });
        let post_tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let post_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-bind"),
            entries: &[
                post_tex_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                post_tex_entry(3),
            ],
        });
        let post_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewport"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let quad_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
            layout: &quad_bind_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mesh_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let lights_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("lights-bind"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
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
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                ],
            });
        let shadow_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow-bind"),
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
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow-layout"),
            bind_group_layouts: &[&shadow_bind_layout],
            push_constant_ranges: &[],
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 32,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    }],
                }],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mesh-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let solid = |label: &str, rgba: [u8; 4]| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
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
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba,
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
            texture.create_view(&Default::default())
        };
        Ok(Self {
            white_texture: solid("mesh-white", [255, 255, 255, 255]),
            flat_normal_texture: solid("mesh-flat-normal", [128, 128, 255, 255]),
            black_texture: solid("mesh-black", [0, 0, 0, 255]),
            device,
            queue,
            quad_shader,
            mesh_shader,
            shadow_shader,
            uniform,
            bind_group,
            quad_bind_layout,
            mesh_bind_layout,
            lights_bind_layout,
            shadow_pipeline,
            shadow_bind_layout,
            sampler,
            shadow_sampler,
            post_shader,
            post_bind_layout,
            post_sampler,
            pipelines: Mutex::new(HashMap::new()),
            gpu_models: Mutex::new(HashMap::new()),
            info,
            adapter,
        })
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    fn pipelines(&self, format: wgpu::TextureFormat) -> Arc<Pipelines> {
        if let Some(hit) = self.pipelines.lock().unwrap().get(&format) {
            return hit.clone();
        }
        let device = &self.device;
        let quad_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&self.quad_bind_layout],
            push_constant_ranges: &[],
        });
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
        let quad = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sevyn-game-quads"),
            layout: Some(&quad_layout),
            vertex: wgpu::VertexState {
                module: &self.quad_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[instance_layout],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.quad_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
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
        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh-layout"),
            bind_group_layouts: &[&self.mesh_bind_layout, &self.lights_bind_layout],
            push_constant_ranges: &[],
        });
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
        let make_mesh =
            |label: &str, topology: wgpu::PrimitiveTopology, cull: Option<wgpu::Face>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&mesh_layout),
                    vertex: wgpu::VertexState {
                        module: &self.mesh_shader,
                        entry_point: Some("vs_mesh"),
                        compilation_options: Default::default(),
                        buffers: &[mesh_vertex_layout.clone()],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &self.mesh_shader,
                        entry_point: Some("fs_mesh"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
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
        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post-layout"),
            bind_group_layouts: &[&self.post_bind_layout],
            push_constant_ranges: &[],
        });
        let make_post = |label: &str, entry: &str, target: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&post_layout),
                vertex: wgpu::VertexState {
                    module: &self.post_shader,
                    entry_point: Some("vs_post"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.post_shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let pipelines = Arc::new(Pipelines {
            post_bright: make_post("post-bright", "fs_bright", wgpu::TextureFormat::Rgba8Unorm),
            post_blur: make_post("post-blur", "fs_blur", wgpu::TextureFormat::Rgba8Unorm),
            post_composite: make_post("post-composite", "fs_composite", format),
            quad,
            mesh: make_mesh(
                "mesh-pbr",
                wgpu::PrimitiveTopology::TriangleList,
                Some(wgpu::Face::Back),
            ),
            mesh_double: make_mesh(
                "mesh-pbr-double",
                wgpu::PrimitiveTopology::TriangleList,
                None,
            ),
            wire: make_mesh("mesh-wire", wgpu::PrimitiveTopology::LineList, None),
        });
        self.pipelines
            .lock()
            .unwrap()
            .insert(format, pipelines.clone());
        pipelines
    }

    /// Render one draw-list frame at w x h into RGBA bytes
    /// (row-major, alpha 255). Sky clears the frame.
    pub fn render(&self, quads: &[Quad], width: u32, height: u32) -> Result<Vec<u8>, String> {
        let instances = instances_from_draw_list(quads);
        self.render_ops(
            &instances,
            &[],
            None,
            &SceneLights::default(),
            width,
            height,
            None,
        )
    }

    pub fn render_instances(
        &self,
        instances: &[InstanceQuad],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        self.render_ops(
            instances,
            &[],
            None,
            &SceneLights::default(),
            width,
            height,
            None,
        )
    }

    /// Quads + PBR glTF mesh instances in one frame, read back
    /// to RGBA (SHM path). Mesh draws interleave with the
    /// painter-ordered quads by sort_z; meshes depth-test
    /// against each other; blend materials draw after opaque.
    pub fn render_frame(
        &self,
        quads: &[Quad],
        draws: &[MeshDraw],
        camera: Option<Camera3d>,
        lights: &SceneLights,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        if !draws.is_empty() && camera.is_none() {
            return Err("mesh draws require a camera".into());
        }
        let instances = instances_from_draw_list(quads);
        self.render_ops(&instances, draws, camera, lights, width, height, None)
    }

    /// Same frame rendered into an external view (direct
    /// swapchain present — no readback). The caller presents.
    pub fn render_frame_to_view(
        &self,
        quads: &[Quad],
        draws: &[MeshDraw],
        camera: Option<Camera3d>,
        lights: &SceneLights,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        if !draws.is_empty() && camera.is_none() {
            return Err("mesh draws require a camera".into());
        }
        let instances = instances_from_draw_list(quads);
        self.render_ops(
            &instances,
            draws,
            camera,
            lights,
            width,
            height,
            Some((view, format)),
        )
        .map(|_| ())
    }

    fn upload_texture(&self, tex: &crate::mesh::TextureImage) -> wgpu::TextureView {
        // Full CPU mip chain (box filter) so road/facade textures
        // stay clean at grazing angles; sampler adds anisotropy.
        let mut levels: Vec<(u32, u32, Vec<u8>)> = vec![(tex.width, tex.height, tex.rgba.clone())];
        while levels
            .last()
            .map(|(w, h, _)| *w > 1 || *h > 1)
            .unwrap_or(false)
        {
            let (w, h, data) = levels.last().unwrap();
            let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
            let mut next = vec![0u8; (nw * nh * 4) as usize];
            for y in 0..nh {
                for x in 0..nw {
                    for c in 0..4 {
                        let mut sum = 0u32;
                        let mut count = 0u32;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let sx = (x * 2 + dx).min(w - 1);
                                let sy = (y * 2 + dy).min(h - 1);
                                sum += data[((sy * w + sx) * 4) as usize + c] as u32;
                                count += 1;
                            }
                        }
                        next[((y * nw + x) * 4) as usize + c] = (sum / count) as u8;
                    }
                }
            }
            levels.push((nw, nh, next));
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mesh-texture"),
            size: wgpu::Extent3d {
                width: tex.width,
                height: tex.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, (w, h, data)) in levels.iter().enumerate() {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(*h),
                },
                wgpu::Extent3d {
                    width: *w,
                    height: *h,
                    depth_or_array_layers: 1,
                },
            );
        }
        texture.create_view(&Default::default())
    }

    fn gpu_submesh(&self, mesh: &DrawMesh) -> GpuSubMesh {
        let mut vbytes = Vec::with_capacity(mesh.vertices.len() * 32);
        for v in &mesh.vertices {
            for f in v.pos.iter().chain(v.normal.iter()).chain(v.uv.iter()) {
                vbytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let make_buffer = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len().max(32) as u64,
                usage,
                mapped_at_creation: false,
            });
            if !bytes.is_empty() {
                self.queue.write_buffer(&buffer, 0, bytes);
            }
            buffer
        };
        let vertex_buf = make_buffer(
            "mesh-vertices",
            &vbytes,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let ibytes: Vec<u8> = mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let index_buf = make_buffer(
            "mesh-indices",
            &ibytes,
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        );
        let mut line_indices: Vec<u32> = Vec::with_capacity(mesh.indices.len() * 2);
        for tri in mesh.indices.chunks_exact(3) {
            line_indices.extend_from_slice(&[tri[0], tri[1], tri[1], tri[2], tri[2], tri[0]]);
        }
        let lbytes: Vec<u8> = line_indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let line_index_buf = make_buffer(
            "mesh-lines",
            &lbytes,
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        );
        GpuSubMesh {
            vertex_buf,
            index_buf,
            line_index_buf,
            index_count: mesh.indices.len() as u32,
            line_index_count: line_indices.len() as u32,
            base_color: mesh.base_color,
            double_sided: mesh.double_sided,
            metallic: mesh.metallic,
            roughness: mesh.roughness,
            normal_scale: mesh.normal_scale,
            emissive: mesh.emissive,
            paint_slot: mesh.paint_slot,
            alpha_mode: mesh.alpha_mode,
            alpha_cutoff: mesh.alpha_cutoff,
            texture_view: mesh.texture.as_ref().map(|t| self.upload_texture(t)),
            mr_texture_view: mesh
                .metallic_roughness_texture
                .as_ref()
                .map(|t| self.upload_texture(t)),
            normal_texture_view: mesh.normal_texture.as_ref().map(|t| self.upload_texture(t)),
            emissive_texture_view: mesh
                .emissive_texture
                .as_ref()
                .map(|t| self.upload_texture(t)),
        }
    }

    fn gpu_model(&self, draw: &MeshDraw) -> Arc<GpuModel> {
        if draw.cache_key != 0 {
            if let Some(hit) = self.gpu_models.lock().unwrap().get(&draw.cache_key) {
                return hit.clone();
            }
        }
        let gpu = Arc::new(GpuModel {
            submeshes: draw
                .model
                .meshes
                .iter()
                .map(|m| self.gpu_submesh(m))
                .collect(),
        });
        if draw.cache_key != 0 {
            let mut cache = self.gpu_models.lock().unwrap();
            if cache.len() > 64 {
                cache.clear();
            }
            cache.insert(draw.cache_key, gpu.clone());
        }
        gpu
    }

    fn lights_uniform_data(
        &self,
        lights: &SceneLights,
        camera: Option<Camera3d>,
        shadows_on: bool,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let mut data: Vec<u8> = Vec::with_capacity(1024);
        fn push4_into(data: &mut Vec<u8>, v: [f32; 4]) {
            for f in v {
                data.extend_from_slice(&f.to_le_bytes());
            }
        }
        macro_rules! push4 {
            ($v:expr) => {
                push4_into(&mut data, $v)
            };
        }
        let (dir, color, intensity) = match lights.directional {
            Some(d) => (d.direction, d.color, d.intensity),
            None => ([0.0, 1.0, 0.0], [0.0; 3], 0.0),
        };
        push4!([dir[0], dir[1], dir[2], intensity]);
        push4!([
            color[0],
            color[1],
            color[2],
            if shadows_on { 1.0 } else { 0.0 }
        ]);
        push4!([
            lights.ambient_sky[0],
            lights.ambient_sky[1],
            lights.ambient_sky[2],
            lights.ambient_intensity,
        ]);
        push4!([
            lights.ambient_ground[0],
            lights.ambient_ground[1],
            lights.ambient_ground[2],
            lights.exposure,
        ]);
        let eye = camera.map(|c| c.eye).unwrap_or([0.0, 0.0, 5.0]);
        push4!([eye[0], eye[1], eye[2], 1.0]);
        for f in lights.shadow_view_proj() {
            data.extend_from_slice(&f.to_le_bytes());
        }
        push4!([
            lights.points.len().min(MAX_POINT_SPOT) as f32,
            lights.spots.len().min(MAX_POINT_SPOT) as f32,
            width as f32,
            height as f32,
        ]);
        push4!([
            lights.fog_color[0],
            lights.fog_color[1],
            lights.fog_color[2],
            lights.fog_density,
        ]);
        push4!([lights.wetness, lights.bloom, lights.time, 0.0]);
        for i in 0..MAX_POINT_SPOT {
            match lights.points.get(i) {
                Some(p) => {
                    push4!([p.position[0], p.position[1], p.position[2], p.range]);
                    push4!([p.color[0], p.color[1], p.color[2], p.intensity]);
                }
                None => {
                    push4!([0.0; 4]);
                    push4!([0.0; 4]);
                }
            }
        }
        for i in 0..MAX_POINT_SPOT {
            match lights.spots.get(i) {
                Some(s) => {
                    push4!([s.position[0], s.position[1], s.position[2], s.range]);
                    push4!([s.color[0], s.color[1], s.color[2], s.intensity]);
                    push4!([
                        s.direction[0],
                        s.direction[1],
                        s.direction[2],
                        s.outer_cone_degrees.to_radians().cos(),
                    ]);
                    push4!([s.inner_cone_degrees.to_radians().cos(), 0.0, 0.0, 0.0]);
                }
                None => {
                    push4!([0.0; 4]);
                    push4!([0.0; 4]);
                    push4!([0.0, -1.0, 0.0, 0.0]);
                    push4!([1.0, 0.0, 0.0, 0.0]);
                }
            }
        }
        data
    }

    fn render_ops(
        &self,
        instances: &[InstanceQuad],
        draws: &[MeshDraw],
        camera: Option<Camera3d>,
        lights: &SceneLights,
        width: u32,
        height: u32,
        target: Option<(&wgpu::TextureView, wgpu::TextureFormat)>,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 || width > 3840 || height > 2160 {
            return Err(format!("bad frame size {width}x{height}"));
        }
        let format = target
            .map(|(_, f)| f)
            .unwrap_or(wgpu::TextureFormat::Rgba8Unorm);
        let output_srgb = format.is_srgb();
        let pipelines = self.pipelines(format);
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
        let owned_texture = if target.is_none() {
            Some(self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sevyn-game-frame"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }))
        } else {
            None
        };
        let owned_view = owned_texture
            .as_ref()
            .map(|t| t.create_view(&Default::default()));
        let view: &wgpu::TextureView = match target {
            Some((view, _)) => view,
            None => owned_view.as_ref().unwrap(),
        };
        // Bloom: scene renders to an intermediate, bright/blur/
        // composite writes the real target. Off = direct (the
        // Runner daytime path is byte-identical).
        let bloom_on = lights.bloom > 0.01 && !draws.is_empty();
        let scene_texture = if bloom_on {
            Some(self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sevyn-game-scene"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }))
        } else {
            None
        };
        let scene_owned_view = scene_texture
            .as_ref()
            .map(|t| t.create_view(&Default::default()));
        let scene_view: &wgpu::TextureView = match &scene_owned_view {
            Some(v) => v,
            None => view,
        };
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

        // Shadow map (only when a directional light casts and
        // something can cast).
        let shadows_on =
            lights.shadows_enabled() && draws.iter().any(|d| d.cast_shadow && !d.wireframe);
        let shadow_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-game-shadow-map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_texture.create_view(&Default::default());

        // Lights bind group (group 1).
        let lights_data = self.lights_uniform_data(lights, camera, shadows_on, width, height);
        let lights_uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lights-uniform"),
            size: lights_data.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&lights_uniform, 0, &lights_data);
        let lights_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lights-bind"),
            layout: &self.lights_bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lights_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
            ],
        });

        // Prepare mesh draws.
        struct Prepared<'a> {
            draw: &'a MeshDraw<'a>,
            gpu: Arc<GpuModel>,
            bind_groups: Vec<wgpu::BindGroup>,
            shadow_binds: Vec<wgpu::BindGroup>,
            _uniforms: Vec<wgpu::Buffer>,
            blend: bool,
        }
        let aspect = width as f32 / height as f32;
        let view_proj = camera.map(|c| c.view_proj(aspect));
        let shadow_vp = lights.shadow_view_proj();
        let mut prepared: Vec<Prepared> = Vec::new();
        for draw in draws {
            let gpu = self.gpu_model(draw);
            let mvp = mat_mul(&view_proj.unwrap(), &draw.transform);
            let light_mvp = mat_mul(&shadow_vp, &draw.transform);
            let mut bind_groups = Vec::new();
            let mut shadow_binds = Vec::new();
            let mut uniforms = Vec::new();
            let mut blend = false;
            for sub in &gpu.submeshes {
                if sub.alpha_mode == AlphaMode::Blend {
                    blend = true;
                }
                let mut data: Vec<u8> = Vec::with_capacity(256);
                for f in mvp.iter().chain(draw.transform.iter()) {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in draw.tint {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in sub.base_color {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in [
                    sub.metallic,
                    sub.roughness,
                    sub.normal_scale,
                    sub.alpha_cutoff,
                ] {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                let alpha_mode_f = match sub.alpha_mode {
                    AlphaMode::Opaque => 0.0,
                    AlphaMode::Mask => 1.0,
                    AlphaMode::Blend => 2.0,
                };
                for f in [
                    sub.emissive[0],
                    sub.emissive[1],
                    sub.emissive[2],
                    alpha_mode_f,
                ] {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in [
                    if draw.wireframe { 1.0f32 } else { 0.0 },
                    if output_srgb { 1.0 } else { 0.0 },
                    0.0,
                    0.0,
                ] {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in [
                    draw.paint[0],
                    draw.paint[1],
                    draw.paint[2],
                    sub.paint_slot as f32,
                ] {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                for f in [draw.neon[0], draw.neon[1], draw.neon[2], 0.0] {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mesh-uniform"),
                    size: data.len() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue.write_buffer(&uniform, 0, &data);
                bind_groups.push(
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("mesh-bind"),
                        layout: &self.mesh_bind_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniform.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    sub.texture_view.as_ref().unwrap_or(&self.white_texture),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(
                                    sub.mr_texture_view.as_ref().unwrap_or(&self.white_texture),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(
                                    sub.normal_texture_view
                                        .as_ref()
                                        .unwrap_or(&self.flat_normal_texture),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(
                                    sub.emissive_texture_view
                                        .as_ref()
                                        .unwrap_or(&self.white_texture),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Sampler(&self.sampler),
                            },
                        ],
                    }),
                );
                uniforms.push(uniform);
                // Shadow uniform (light MVP only).
                let mut sdata: Vec<u8> = Vec::with_capacity(64);
                for f in light_mvp {
                    sdata.extend_from_slice(&f.to_le_bytes());
                }
                let suniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("shadow-uniform"),
                    size: sdata.len() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue.write_buffer(&suniform, 0, &sdata);
                shadow_binds.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("shadow-bind"),
                    layout: &self.shadow_bind_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: suniform.as_entire_binding(),
                    }],
                }));
                uniforms.push(suniform);
            }
            prepared.push(Prepared {
                draw,
                gpu,
                bind_groups,
                shadow_binds,
                _uniforms: uniforms,
                blend,
            });
        }
        // Opaque first (far-to-near for painter interleave),
        // blend after opaque.
        let mut mesh_order: Vec<usize> = (0..prepared.len()).collect();
        mesh_order.sort_by(|&a, &b| {
            prepared[a].blend.cmp(&prepared[b].blend).then_with(|| {
                prepared[a]
                    .draw
                    .sort_z
                    .partial_cmp(&prepared[b].draw.sort_z)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });

        let padded_row = (width * 4).div_ceil(256) * 256;
        let readback = if target.is_none() {
            Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: (padded_row * height) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }))
        } else {
            None
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        // Shadow pass first.
        if shadows_on {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-game-shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.shadow_pipeline);
            for prep in &prepared {
                if !prep.draw.cast_shadow || prep.draw.wireframe {
                    continue;
                }
                for (si, sub) in prep.gpu.submeshes.iter().enumerate() {
                    if sub.alpha_mode == AlphaMode::Blend {
                        continue;
                    }
                    pass.set_bind_group(0, &prep.shadow_binds[si], &[]);
                    pass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                    pass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..sub.index_count, 0, 0..1);
                }
            }
        }

        // Main ops: quad batches + mesh draws interleaved by z.
        let mut cleared = false;
        let mut depth_cleared = false;
        let mut quad_at = 0usize;
        let sky_clear = wgpu::Color {
            r: sky[0] as f64,
            g: sky[1] as f64,
            b: sky[2] as f64,
            a: 1.0,
        };
        for &mi in &mesh_order {
            let prep = &prepared[mi];
            let mut to = quad_at;
            while to < instances.len() && instances[to].z <= prep.draw.sort_z {
                to += 1;
            }
            if to > quad_at || !cleared {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sevyn-game-quads"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: scene_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: if cleared {
                                wgpu::LoadOp::Load
                            } else {
                                wgpu::LoadOp::Clear(sky_clear)
                            },
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                cleared = true;
                if to > quad_at {
                    pass.set_pipeline(&pipelines.quad);
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.set_vertex_buffer(0, instance_buf.slice(..));
                    pass.draw(0..6, quad_at as u32..to as u32);
                }
            }
            quad_at = to;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-game-mesh"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if cleared {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(sky_clear)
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
            pass.set_bind_group(1, &lights_bind, &[]);
            for (si, sub) in prep.gpu.submeshes.iter().enumerate() {
                let pipeline = if prep.draw.wireframe {
                    &pipelines.wire
                } else if sub.double_sided {
                    &pipelines.mesh_double
                } else {
                    &pipelines.mesh
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &prep.bind_groups[si], &[]);
                pass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                if prep.draw.wireframe {
                    pass.set_index_buffer(sub.line_index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..sub.line_index_count, 0, 0..1);
                } else {
                    pass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..sub.index_count, 0, 0..1);
                }
            }
        }
        if quad_at < instances.len() || !cleared {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-game-quads"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if cleared {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(sky_clear)
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if quad_at < instances.len() {
                pass.set_pipeline(&pipelines.quad);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, instance_buf.slice(..));
                pass.draw(0..6, quad_at as u32..instances.len() as u32);
            }
        }
        if bloom_on {
            let (bw, bh) = ((width / 2).max(1), (height / 2).max(1));
            let make_bloom_tex = |label: &str| {
                let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: bw,
                        height: bh,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let v = tex.create_view(&Default::default());
                (tex, v)
            };
            let (_tex_a, view_a) = make_bloom_tex("bloom-a");
            let (_tex_b, view_b) = make_bloom_tex("bloom-b");
            let mut post_uniforms: Vec<wgpu::Buffer> = Vec::new();
            let post_pass = |encoder: &mut wgpu::CommandEncoder,
                             pipeline: &wgpu::RenderPipeline,
                             src: &wgpu::TextureView,
                             bloom_src: &wgpu::TextureView,
                             dst: &wgpu::TextureView,
                             texel: [f32; 2],
                             amount: f32,
                             uniforms: &mut Vec<wgpu::Buffer>| {
                let mut data: Vec<u8> = Vec::with_capacity(16);
                for f in [texel[0], texel[1], amount, 0.0] {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("post-uniform"),
                    size: 16,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue.write_buffer(&uniform, 0, &data);
                let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("post-bind"),
                    layout: &self.post_bind_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(src),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.post_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(bloom_src),
                        },
                    ],
                });
                uniforms.push(uniform);
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sevyn-game-bloom"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: dst,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.draw(0..3, 0..1);
            };
            let tx = 1.0 / bw as f32;
            let ty = 1.0 / bh as f32;
            post_pass(
                &mut encoder,
                &pipelines.post_bright,
                scene_view,
                &self.white_texture,
                &view_a,
                [tx, ty],
                0.55,
                &mut post_uniforms,
            );
            for spread in [1.0f32, 2.2] {
                post_pass(
                    &mut encoder,
                    &pipelines.post_blur,
                    &view_a,
                    &self.white_texture,
                    &view_b,
                    [tx * spread, 0.0],
                    0.0,
                    &mut post_uniforms,
                );
                post_pass(
                    &mut encoder,
                    &pipelines.post_blur,
                    &view_b,
                    &self.white_texture,
                    &view_a,
                    [0.0, ty * spread],
                    0.0,
                    &mut post_uniforms,
                );
            }
            post_pass(
                &mut encoder,
                &pipelines.post_composite,
                scene_view,
                &view_a,
                view,
                [tx, ty],
                lights.bloom * 1.15,
                &mut post_uniforms,
            );
        }
        if let (Some(texture), Some(readback)) = (&owned_texture, &readback) {
            encoder.copy_texture_to_buffer(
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
        }
        self.queue.submit([encoder.finish()]);

        let Some(readback) = readback else {
            return Ok(Vec::new());
        };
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
        for px in out.chunks_exact_mut(4) {
            px[3] = 255;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light::{PointLight, SpotLight};
    use crate::render::draw_list;
    use crate::runner::{Input, Runner, FIXED_DT};

    fn renderer_or_skip() -> Option<WgpuRenderer> {
        match WgpuRenderer::new() {
            Ok(r) => {
                eprintln!(
                    "wgpu adapter: {} {} {} software={}",
                    r.info.backend, r.info.name, r.info.device_type, r.info.software
                );
                Some(r)
            }
            Err(e) => {
                eprintln!("SKIP wgpu test: {e}");
                None
            }
        }
    }

    #[test]
    fn wgpu_renders_draw_list_or_reports_no_adapter() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let mut r = Runner::new(7, 0);
        r.advance(
            0.0,
            Input {
                start: true,
                ..Default::default()
            },
        );
        for _ in 0..60 {
            r.advance(FIXED_DT, Input::default());
        }
        let quads = draw_list(&r, 320.0, 240.0);
        let rgba = renderer.render(&quads, 320, 240).expect("render");
        assert_eq!(rgba.len(), 320 * 240 * 4);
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

    fn coin_draw<'a>(model: &'a Model, wireframe: bool) -> MeshDraw<'a> {
        MeshDraw {
            model,
            cache_key: 42,
            transform: crate::mesh::mat_instance([0.0, 0.0, 0.0], 0.5, 0.0, 1.0),
            wireframe,
            tint: [1.0, 1.0, 1.0, 1.0],
            sort_z: 0.0,
            cast_shadow: true,
            paint: [1.0, 1.0, 1.0],
            neon: [0.0, 0.0, 0.0],
        }
    }

    #[test]
    fn wgpu_renders_pbr_gltf_coin_or_reports_no_adapter() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let model =
            crate::gltf::load_model_embedded("coin.glb", &crate::showcase::coin_glb()).unwrap();
        let camera = Camera3d {
            eye: [0.0, 0.4, 2.2],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 50.0,
            near: 0.01,
            far: 50.0,
        };
        let lights = SceneLights {
            shadow_center: [0.0, 0.0, 0.0],
            shadow_radius: 4.0,
            ..SceneLights::default()
        };
        let rgba = renderer
            .render_frame(
                &[],
                &[coin_draw(&model, false)],
                Some(camera),
                &lights,
                320,
                240,
            )
            .expect("mesh render");
        let gold = rgba
            .chunks_exact(4)
            .filter(|p| p[0] > 140 && p[1] > 90 && p[2] < 170)
            .count();
        assert!(gold > 800, "PBR gold coin painted: {gold} px");
        let wire = renderer
            .render_frame(
                &[],
                &[coin_draw(&model, true)],
                Some(camera),
                &lights,
                320,
                240,
            )
            .expect("wireframe render");
        let wire_gold = wire
            .chunks_exact(4)
            .filter(|p| p[0] > 140 && p[1] > 90 && p[2] < 170)
            .count();
        assert!(
            wire_gold < gold / 3,
            "wireframe sparse: {wire_gold} vs {gold}"
        );
        // Depth: near coin occludes far tinted coin at centre.
        let near = MeshDraw {
            transform: crate::mesh::mat_instance([0.0, 0.0, 0.8], 0.0, 0.0, 0.7),
            sort_z: 0.8,
            ..coin_draw(&model, false)
        };
        let far = MeshDraw {
            transform: crate::mesh::mat_instance([0.0, 0.0, -1.5], 0.0, 0.0, 2.2),
            tint: [0.2, 0.2, 1.0, 1.0],
            sort_z: -1.5,
            ..coin_draw(&model, false)
        };
        let both = renderer
            .render_frame(&[], &[near, far], Some(camera), &lights, 320, 240)
            .expect("depth render");
        let centre = &both[((120 * 320 + 160) * 4)..((120 * 320 + 160) * 4) + 4];
        assert!(centre[0] > centre[2], "near gold wins centre: {centre:?}");
    }

    /// Ground plane + coin above it: shadow map must darken the
    /// ground under the coin vs the same scene with shadows off.
    #[test]
    fn shadow_map_darkens_ground() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        // Ground: big flat quad via write_glb (white material).
        let ground_verts = vec![
            crate::mesh::MeshVertex {
                pos: [-6.0, 0.0, -6.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
            },
            crate::mesh::MeshVertex {
                pos: [6.0, 0.0, -6.0],
                normal: [0.0, 1.0, 0.0],
                uv: [1.0, 0.0],
            },
            crate::mesh::MeshVertex {
                pos: [6.0, 0.0, 6.0],
                normal: [0.0, 1.0, 0.0],
                uv: [1.0, 1.0],
            },
            crate::mesh::MeshVertex {
                pos: [-6.0, 0.0, 6.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 1.0],
            },
        ];
        let ground = crate::gltf::load_model_embedded(
            "ground.glb",
            &crate::gltf::write_glb(
                "ground",
                &ground_verts,
                &[0, 2, 1, 0, 3, 2],
                [0.9, 0.9, 0.9, 1.0],
                None,
            ),
        )
        .unwrap();
        let coin =
            crate::gltf::load_model_embedded("coin.glb", &crate::showcase::coin_glb()).unwrap();
        let camera = Camera3d {
            eye: [0.0, 4.5, 6.5],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 50.0,
            near: 0.1,
            far: 60.0,
        };
        fn draws<'a>(ground: &'a Model, coin: &'a Model) -> Vec<MeshDraw<'a>> {
            vec![
                MeshDraw {
                    model: ground,
                    cache_key: 7,
                    transform: crate::mesh::mat_identity(),
                    wireframe: false,
                    tint: [1.0; 4],
                    sort_z: -1.0,
                    cast_shadow: false,
                    paint: [1.0, 1.0, 1.0],
                    neon: [0.0, 0.0, 0.0],
                },
                MeshDraw {
                    model: coin,
                    cache_key: 42,
                    transform: crate::mesh::mat_instance([0.0, 1.2, 0.0], 0.0, 0.0, 2.4),
                    wireframe: false,
                    tint: [1.0; 4],
                    sort_z: 0.0,
                    cast_shadow: true,
                    paint: [1.0, 1.0, 1.0],
                    neon: [0.0, 0.0, 0.0],
                },
            ]
        };
        let mut lights = SceneLights {
            shadow_center: [0.0, 0.0, 0.0],
            shadow_radius: 7.0,
            ..SceneLights::default()
        };
        // Sun mostly overhead so the shadow lands under the coin.
        lights.directional.as_mut().unwrap().direction = [0.25, 1.0, 0.2];
        let with_shadow = renderer
            .render_frame(&[], &draws(&ground, &coin), Some(camera), &lights, 320, 240)
            .expect("shadow render");
        lights.directional.as_mut().unwrap().cast_shadow = false;
        let without = renderer
            .render_frame(&[], &draws(&ground, &coin), Some(camera), &lights, 320, 240)
            .expect("no-shadow render");
        let lum = |img: &[u8]| -> u64 {
            img.chunks_exact(4)
                .map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64)
                .sum()
        };
        assert!(
            lum(&with_shadow) < lum(&without),
            "shadow darkens scene: {} vs {}",
            lum(&with_shadow),
            lum(&without)
        );
    }

    #[test]
    fn point_and_spot_lights_illuminate() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let coin =
            crate::gltf::load_model_embedded("coin.glb", &crate::showcase::coin_glb()).unwrap();
        let camera = Camera3d {
            eye: [0.0, 0.2, 2.4],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 50.0,
            near: 0.01,
            far: 50.0,
        };
        // Dark scene: no sun, faint ambient.
        let dark = SceneLights {
            directional: None,
            ambient_intensity: 0.03,
            ..SceneLights::default()
        };
        let dark_img = renderer
            .render_frame(
                &[],
                &[coin_draw(&coin, false)],
                Some(camera),
                &dark,
                320,
                240,
            )
            .expect("dark render");
        // Red point light beside the coin + white spot from above.
        let lit = SceneLights {
            directional: None,
            ambient_intensity: 0.03,
            points: vec![PointLight {
                position: [1.2, 0.4, 0.8],
                color: [1.0, 0.15, 0.1],
                intensity: 6.0,
                range: 0.0,
            }],
            spots: vec![SpotLight {
                position: [0.0, 3.0, 0.5],
                direction: [0.0, -1.0, -0.15],
                color: [1.0, 1.0, 1.0],
                intensity: 14.0,
                range: 0.0,
                inner_cone_degrees: 18.0,
                outer_cone_degrees: 32.0,
            }],
            ..SceneLights::default()
        };
        let lit_img = renderer
            .render_frame(
                &[],
                &[coin_draw(&coin, false)],
                Some(camera),
                &lit,
                320,
                240,
            )
            .expect("lit render");
        let centre = |img: &[u8]| {
            let at = (120 * 320 + 160) * 4;
            [img[at], img[at + 1], img[at + 2]]
        };
        let (d, l) = (centre(&dark_img), centre(&lit_img));
        assert!(
            l[0] as u32 + l[1] as u32 > d[0] as u32 + d[1] as u32 + 60,
            "point+spot light the coin: dark {d:?} lit {l:?}"
        );
    }

    #[test]
    fn animated_runner_renders_posed() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let model =
            crate::gltf::load_model_embedded("runner.glb", &crate::showcase::runner_glb()).unwrap();
        let camera = Camera3d {
            eye: [1.8, 1.3, 3.2],
            target: [0.0, 0.85, 0.0],
            fov_degrees: 50.0,
            near: 0.05,
            far: 60.0,
        };
        let lights = SceneLights {
            shadow_center: [0.0, 0.0, 0.0],
            shadow_radius: 5.0,
            ..SceneLights::default()
        };
        let render_at = |t: f32| {
            let mut mixer = crate::anim::AnimationMixer::new();
            let a = mixer.play(0, 0.0);
            mixer.actions[a].time = t;
            let mut posed = model.clone();
            posed.meshes = model.posed_meshes(&mixer, None);
            let draw = MeshDraw {
                model: &posed,
                cache_key: 0,
                transform: crate::mesh::mat_instance([0.0, 0.0, 0.0], 2.6, 0.0, 1.0),
                wireframe: false,
                tint: [1.0; 4],
                sort_z: 0.0,
                cast_shadow: true,
                paint: [1.0, 1.0, 1.0],
                neon: [0.0, 0.0, 0.0],
            };
            renderer
                .render_frame(&[], &[draw], Some(camera), &lights, 320, 240)
                .expect("runner render")
        };
        let a = render_at(0.15);
        let b = render_at(0.45);
        let kit_blue = |img: &[u8]| {
            img.chunks_exact(4)
                .filter(|p| p[2] > 90 && p[2] as i32 > p[0] as i32 + 30)
                .count()
        };
        assert!(kit_blue(&a) > 200, "blue kit painted: {}", kit_blue(&a));
        let diff = a
            .chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(x, y)| x[0].abs_diff(y[0]) > 12 || x[2].abs_diff(y[2]) > 12)
            .count();
        assert!(diff > 200, "run pose changes pixels between phases: {diff}");
    }

    #[test]
    fn bloom_wet_fog_change_the_night_frame() {
        // Realism pass: same road+car+sign scene rendered dry/
        // no-bloom vs wet+fog+bloom. Bloom must add bright halo
        // pixels around emissives; fog must lift distant pixels
        // toward the fog colour; wet streaks brighten the road.
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let models: Vec<(String, crate::mesh::Model)> =
            crate::underground_models::underground_models()
                .into_iter()
                .filter(|(n, _)| ["road.glb", "car-coupe.glb", "sign-1.glb"].contains(n))
                .map(|(n, bytes)| {
                    (
                        n.to_string(),
                        crate::gltf::load_model_embedded(n, &bytes).unwrap(),
                    )
                })
                .collect();
        let get = |name: &str| &models.iter().find(|(n, _)| n == name).unwrap().1;
        let camera = Camera3d {
            eye: [2.5, 2.6, 9.0],
            target: [0.0, 1.2, -14.0],
            fov_degrees: 62.0,
            near: 0.1,
            far: 200.0,
        };
        let draws = vec![
            MeshDraw {
                model: get("road.glb"),
                cache_key: 0,
                transform: crate::mesh::mat_instance([0.0, 0.0, -20.0], 0.0, 0.0, 1.0),
                wireframe: false,
                tint: [1.0; 4],
                sort_z: -20.0,
                cast_shadow: false,
                paint: [1.0; 3],
                neon: [0.0; 3],
            },
            MeshDraw {
                model: get("car-coupe.glb"),
                cache_key: 0,
                transform: crate::mesh::mat_instance(
                    [0.0, 0.0, 0.0],
                    std::f32::consts::PI,
                    0.0,
                    1.0,
                ),
                wireframe: false,
                tint: [1.0; 4],
                sort_z: 0.0,
                cast_shadow: true,
                paint: [0.85, 0.08, 0.12],
                neon: [0.1, 0.9, 1.0],
            },
            MeshDraw {
                model: get("sign-1.glb"),
                cache_key: 0,
                transform: crate::mesh::mat_instance([-6.0, 5.0, -18.0], 0.3, 0.0, 1.0),
                wireframe: false,
                tint: [1.0; 4],
                sort_z: -18.0,
                cast_shadow: false,
                paint: [1.0; 3],
                neon: [0.0; 3],
            },
        ];
        let base = SceneLights {
            directional: None,
            ambient_sky: [0.10, 0.13, 0.24],
            ambient_ground: [0.05, 0.05, 0.08],
            ambient_intensity: 0.85,
            points: vec![PointLight {
                position: [4.0, 6.3, -8.0],
                color: [1.0, 0.72, 0.42],
                intensity: 60.0,
                range: 44.0,
            }],
            spots: vec![SpotLight {
                position: [0.0, 0.8, -2.1],
                direction: [0.0, -0.12, -1.0],
                color: [1.0, 0.95, 0.85],
                intensity: 150.0,
                range: 75.0,
                inner_cone_degrees: 17.0,
                outer_cone_degrees: 32.0,
            }],
            exposure: 1.15,
            ..SceneLights::default()
        };
        let dry = renderer
            .render_frame(&[], &draws, Some(camera), &base, 480, 300)
            .expect("dry render");
        let mut wet = base.clone();
        wet.fog_color = [0.030, 0.045, 0.095];
        wet.fog_density = 0.006;
        wet.wetness = 0.92;
        wet.bloom = 0.6;
        wet.time = 3.0;
        let wet_img = renderer
            .render_frame(&[], &draws, Some(camera), &wet, 480, 300)
            .expect("wet render");
        let bright = |img: &[u8]| {
            img.chunks_exact(4)
                .filter(|p| p[0] as u32 + p[1] as u32 + p[2] as u32 > 420)
                .count()
        };
        let mean = |img: &[u8]| -> f64 {
            img.chunks_exact(4)
                .map(|p| (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0)
                .sum::<f64>()
                / (img.len() / 4) as f64
        };
        assert!(
            bright(&wet_img) > bright(&dry),
            "bloom adds bright pixels: wet {} vs dry {}",
            bright(&wet_img),
            bright(&dry)
        );
        assert!(
            (mean(&wet_img) - mean(&dry)).abs() > 1.0,
            "atmosphere changes the frame: wet {:.1} dry {:.1}",
            mean(&wet_img),
            mean(&dry)
        );
    }
}
