//! Post effects (all-12 realism, slice B): SSAO + tile-max
//! motion blur over the SPEC frame-graph attachments.
//!
//! INTEGRATOR CONTRACT (coordinator merges A -> B -> C):
//! Frame-graph order around these passes (SPEC steps 3-7):
//!   main scene (HDR Rgba16Float + sampled Depth32Float +
//!   normal Rgba16Float [world normal xyz, roughness w] +
//!   velocity Rg16Float [NDC delta current-prev] +
//!   linear-depth R16Float [Euclidean view distance in
//!   metres, sky = 30000; ONE attachment shared with slice
//!   C volumetrics, whose ray t is Euclidean])
//!   -> apply_ssao        (step 4, multiply into HDR)
//!   -> volumetrics       (step 5, slice C hook point)
//!   -> apply_motion_blur (step 6, after volumetrics)
//!   -> bloom             (step 7)
//!   -> composite ACES    (step 8, slice A)
//! Both apply_* calls ping-pong: `hdr_in` and `hdr_out` must be
//! DIFFERENT Rgba16Float textures at full frame size; the
//! caller swaps which one is "current" after each call that
//! returns true. A call returns false (and records no passes)
//! when the effect is disabled by quality/settings, in which
//! case hdr_in stays current. Normal must be Rgba16Float,
//! velocity Rg16Float, linear depth R16Float.
//!
//! DEVIATION FROM SPEC (evidence-based): the SPEC sampled
//! Depth32Float cannot be textureLoad-ed on the GL backend
//! (naga: "WGSL textureLoad from depth textures is not
//! supported in GLSL" — reproduced on llvmpipe, and GL is the
//! backend the SevynOS image stages). fs_mesh therefore also
//! writes planar view depth (= clip w) to an R16Float MRT
//! attachment, which these passes sample instead. Same data,
//! better precision behaviour for reconstruction, one path
//! for Vulkan + GL. Coordinator: slice A's sampled
//! Depth32Float stays for shadow/volumetric compare sampling;
//! this attachment is the SSAO/motion-blur depth source.
//! Scratch textures (AO, blur, tile-max) are allocated per call
//! like the existing bloom path; caching them by size is a
//! safe later optimisation that does not change this API.
//!
//! Integrated (A+B+C): these passes multiply/gather linear
//! HDR before bloom and the final ACES composite, unchanged
//! from the slice-B design. SSAO reconstruction uses the
//! Euclidean view distance directly (view_pos scales the
//! unprojected ray to that length -- same view position the
//! planar-depth form produced).

use crate::light::RenderQuality;
use crate::mesh::{mat_inverse, Camera3d, Mat4};
use crate::temporal::TaaSettings;

/// SSAO hemisphere kernel size (>= 16 per SPEC).
pub const SSAO_KERNEL_SIZE: usize = 32;
/// Motion-blur tile edge in pixels (SPEC: 16x16 tiles).
pub const MOTION_TILE_SIZE: u32 = 16;

/// Tunables with production defaults. Quality (resolution /
/// sample count / on-off) lives in RenderQuality; these are
/// the artistic constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostFxSettings {
    /// SSAO hemisphere radius in world units (metres).
    pub ssao_radius: f32,
    /// SSAO depth bias in world units (acne guard).
    pub ssao_bias: f32,
    /// SSAO apply strength 0..1 (v0.27.0: 0.9 -> 0.55; the
    /// plain multiply at 0.9 crushed night shadows to black.
    /// The apply shader luminance-gates AO out of direct-lit /
    /// emissive pixels — ambient-weighted in effect without an
    /// ambient buffer the frame graph does not carry).
    pub ssao_strength: f32,
    /// Motion-blur shutter: fraction of frame velocity
    /// integrated (0.5 = 180-degree shutter).
    pub shutter_scale: f32,
    /// Velocity clamp in NDC units (teleport/cut guard).
    pub motion_blur_max_ndc: f32,
    /// SSR strength ceiling 0..1 (SceneLights.ssr_strength
    /// feeds this per frame).
    pub ssr_strength: f32,
    /// SSR depth thickness (metres): how far behind a
    /// surface the ray may pass and still count as a hit.
    pub ssr_thickness: f32,
    /// Planar reflection pass ran this frame (v0.24.0):
    /// SSR early-outs up-facing pixels planar already
    /// reflects instead of double-reflecting them.
    pub planar_active: bool,
    /// Frame counter for the SSAO kernel rotation hash
    /// (v0.24.0): rotating per frame lets TAA average the
    /// kernel noise out instead of baking a static pattern.
    pub frame_index: u64,
}

impl Default for PostFxSettings {
    fn default() -> Self {
        PostFxSettings {
            ssao_radius: 0.7,
            ssao_bias: 0.025,
            ssao_strength: 0.55,
            shutter_scale: 0.5,
            motion_blur_max_ndc: 0.35,
            ssr_strength: 0.85,
            ssr_thickness: 0.6,
            planar_active: false,
            frame_index: 0,
        }
    }
}

/// Deterministic hemisphere kernel (z > 0), samples clustered
/// toward the origin (accelerating scale) so contact occlusion
/// dominates. Same distribution LearnOpenGL-style SSAO uses;
/// generated here so the shader uniform is data, not magic.
pub fn ssao_kernel() -> [[f32; 4]; SSAO_KERNEL_SIZE] {
    let mut state: u32 = 0x9e37_79b9;
    let mut rand = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut kernel = [[0.0f32; 4]; SSAO_KERNEL_SIZE];
    for (i, slot) in kernel.iter_mut().enumerate() {
        let mut v = [rand() * 2.0 - 1.0, rand() * 2.0 - 1.0, rand()];
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-5);
        let t = i as f32 / SSAO_KERNEL_SIZE as f32;
        let scale = 0.1 + 0.9 * t * t;
        for c in v.iter_mut() {
            *c = *c / len * scale;
        }
        *slot = [v[0], v[1], v[2], 0.0];
    }
    kernel
}

/// Linear view-space z (negative in front) from WebGPU depth.
/// proj = mat_perspective: m10 = far/(near-far),
/// m14 = near*far/(near-far); ndc_z = (m10*z + m14)/(-z)
/// => z = -m14 / (ndc_z + m10). CPU mirror of the shader.
pub fn linear_view_z(depth: f32, near: f32, far: f32) -> f32 {
    let m10 = far / (near - far);
    let m14 = (near * far) / (near - far);
    -m14 / (depth + m10)
}

/// Scaled SSAO target size for a quality scale (min 1px).
pub fn ssao_size(width: u32, height: u32, scale: f32) -> (u32, u32) {
    (
        ((width as f32 * scale).round() as u32).max(1),
        ((height as f32 * scale).round() as u32).max(1),
    )
}

/// Tile-max target size (16x16 tiles, ceil).
pub fn tile_size(width: u32, height: u32) -> (u32, u32) {
    (
        width.div_ceil(MOTION_TILE_SIZE).max(1),
        height.div_ceil(MOTION_TILE_SIZE).max(1),
    )
}

const VS_FULLSCREEN: &str = r#"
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
"#;

const SSAO_SHADER: &str = r#"
struct SsaoUniforms {
  inv_proj: mat4x4<f32>,
  proj: mat4x4<f32>,
  view: mat4x4<f32>,
  // x radius (world), y bias, z kernel count, w frame index
  params: vec4<f32>,
  // xy full size, zw ao size
  size: vec4<f32>,
  kernel: array<vec4<f32>, 32>,
};
@group(0) @binding(0) var depth_tex: texture_2d<f32>;
@group(0) @binding(1) var normal_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: SsaoUniforms;

// Reconstruct view position from Euclidean view distance
// (metres, shared linear-depth attachment) + inverse
// projection: unproject the ray, scale to that length.
fn view_pos(uv: vec2<f32>, view_dist: f32) -> vec3<f32> {
  let ndc = vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0);
  let v = u.inv_proj * vec4<f32>(ndc, 1.0);
  let ray = v.xyz / v.w;
  return ray * (view_dist / max(length(ray), 0.0001));
}
fn hash2(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

@fragment
fn fs_ssao(in: PostOut) -> @location(0) vec4<f32> {
  let full_coord = vec2<i32>(clamp(in.uv * u.size.xy,
    vec2<f32>(0.0), u.size.xy - vec2<f32>(1.0)));
  let depth = textureLoad(depth_tex, full_coord, 0).r;
  // Sky / cleared linear depth: no occluders, unoccluded.
  if (depth > 10000.0) { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
  let n_world = textureSample(normal_tex, samp, in.uv).xyz;
  // Quad/HUD pixels carry a zero normal: never occluded.
  if (length(n_world) < 0.1) { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
  let pos = view_pos(in.uv, depth);
  let n = normalize((u.view * vec4<f32>(normalize(n_world), 0.0)).xyz);
  // Per-pixel noise rotation of the kernel (hash, no
  // texture), frame-rotated (v0.24.0): the hash seed moves
  // every frame so TAA accumulation averages kernel noise
  // instead of freezing a static dither pattern into AO.
  let ao_px = floor(in.uv * u.size.zw)
    + vec2<f32>(u.params.w * 17.0, u.params.w * 29.0);
  let random_vec = normalize(vec3<f32>(
    hash2(ao_px) * 2.0 - 1.0,
    hash2(ao_px + vec2<f32>(19.0, 7.0)) * 2.0 - 1.0,
    0.0));
  let tangent = normalize(random_vec - n * dot(random_vec, n));
  let bitangent = cross(n, tangent);
  let tbn = mat3x3<f32>(tangent, bitangent, n);
  let radius = u.params.x;
  let count = i32(u.params.z + 0.5);
  var occlusion = 0.0;
  for (var i = 0; i < 32; i++) {
    if (i >= count) { break; }
    let sample_pos = pos + tbn * u.kernel[i].xyz * radius;
    var offset = u.proj * vec4<f32>(sample_pos, 1.0);
    offset = vec4<f32>(offset.xyz / offset.w, offset.w);
    let suv = vec2<f32>(offset.x * 0.5 + 0.5, 0.5 - offset.y * 0.5);
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
      continue;
    }
    let s_coord = vec2<i32>(clamp(suv * u.size.xy,
      vec2<f32>(0.0), u.size.xy - vec2<f32>(1.0)));
    let s_depth = textureLoad(depth_tex, s_coord, 0).r;
    if (s_depth > 10000.0) { continue; }
    let s_pos = view_pos(suv, s_depth);
    // Range check: far-away geometry does not occlude.
    let range = smoothstep(0.0, 1.0,
      radius / max(abs(pos.z - s_pos.z), 0.0001));
    // View z is negative in front: an occluder surface closer
    // to the camera than the sample point has greater z.
    if (s_pos.z >= sample_pos.z + u.params.y) {
      occlusion += range;
    }
  }
  let ao = clamp(1.0 - occlusion / max(u.params.z, 1.0), 0.0, 1.0);
  return vec4<f32>(ao, 0.0, 0.0, 1.0);
}
"#;

const SSAO_BLUR_SHADER: &str = r#"
struct BlurUniforms {
  // xy full size, zw ao size
  size: vec4<f32>,
  // x proj m10, y proj m14, z depth sigma (world), w unused
  params: vec4<f32>,
};
@group(0) @binding(0) var ao_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: BlurUniforms;

fn view_dist(depth: f32) -> f32 {
  // Linear-depth attachment stores Euclidean metres.
  return depth;
}

@fragment
fn fs_ssao_blur(in: PostOut) -> @location(0) vec4<f32> {
  let ao_coord = vec2<i32>(clamp(in.uv * u.size.zw,
    vec2<f32>(0.0), u.size.zw - vec2<f32>(1.0)));
  let full_coord = vec2<i32>(clamp(in.uv * u.size.xy,
    vec2<f32>(0.0), u.size.xy - vec2<f32>(1.0)));
  let center_dist = view_dist(textureLoad(depth_tex, full_coord, 0).r);
  var sum = 0.0;
  var weight_sum = 0.0;
  // 5x5 bilateral: spatial gaussian x depth-similarity, so AO
  // does not bleed across silhouettes.
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      let c = clamp(ao_coord + vec2<i32>(dx, dy),
        vec2<i32>(0), vec2<i32>(u.size.zw) - vec2<i32>(1));
      let ao = textureLoad(ao_tex, c, 0).r;
      let tap_uv = (vec2<f32>(c) + vec2<f32>(0.5)) / u.size.zw;
      let tap_full = vec2<i32>(clamp(tap_uv * u.size.xy,
        vec2<f32>(0.0), u.size.xy - vec2<f32>(1.0)));
      let tap_dist = view_dist(textureLoad(depth_tex, tap_full, 0).r);
      let spatial = exp(-f32(dx * dx + dy * dy) / 4.0);
      let dz = abs(tap_dist - center_dist);
      let depth_w = exp(-dz / max(u.params.z, 0.001));
      let w = spatial * depth_w;
      sum += ao * w;
      weight_sum += w;
    }
  }
  return vec4<f32>(sum / max(weight_sum, 0.0001), 0.0, 0.0, 1.0);
}
"#;

const SSAO_APPLY_SHADER: &str = r#"
struct ApplyUniforms {
  // x strength 0..1
  params: vec4<f32>,
};
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var ao_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: ApplyUniforms;

@fragment
fn fs_ssao_apply(in: PostOut) -> @location(0) vec4<f32> {
  let hdr = textureSample(hdr_tex, samp, in.uv);
  let ao = textureSample(ao_tex, samp, in.uv).r;
  // Multiply into HDR with a luminance gate (v0.24.0):
  // AO approximates ambient occlusion, so emissive/bright
  // pixels (neon, lamps, lit signs — HDR luminance > ~1)
  // must not be darkened by it; the gate fades AO out as
  // luminance rises past the diffuse range.
  let lum = dot(hdr.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
  let gate = 1.0 - smoothstep(0.45, 1.4, lum);
  let factor = mix(1.0, ao, clamp(u.params.x, 0.0, 1.0) * gate);
  return vec4<f32>(hdr.rgb * factor, hdr.a);
}
"#;

const TILE_SHADER: &str = r#"
struct TileUniforms {
  // xy source size, zw unused
  size: vec4<f32>,
};
@group(0) @binding(0) var vel_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u: TileUniforms;

// Dominant (max-length) velocity in each 16x16 tile.
@fragment
fn fs_tile_max(in: PostOut) -> @location(0) vec4<f32> {
  let tile = vec2<i32>(in.pos.xy);
  var best = vec2<f32>(0.0);
  var best_len = 0.0;
  for (var dy = 0; dy < 16; dy++) {
    for (var dx = 0; dx < 16; dx++) {
      let c = clamp(tile * 16 + vec2<i32>(dx, dy),
        vec2<i32>(0), vec2<i32>(u.size.xy) - vec2<i32>(1));
      let v = textureLoad(vel_tex, c, 0).xy;
      let l = length(v);
      if (l > best_len) { best_len = l; best = v; }
    }
  }
  return vec4<f32>(best, 0.0, 1.0);
}

// 3x3 neighbour-max over tiles: a fast object smears into the
// tiles it crosses, not only the tile it sits in.
@fragment
fn fs_neighbor_max(in: PostOut) -> @location(0) vec4<f32> {
  let tile = vec2<i32>(in.pos.xy);
  var best = vec2<f32>(0.0);
  var best_len = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let c = clamp(tile + vec2<i32>(dx, dy),
        vec2<i32>(0), vec2<i32>(u.size.xy) - vec2<i32>(1));
      let v = textureLoad(vel_tex, c, 0).xy;
      let l = length(v);
      if (l > best_len) { best_len = l; best = v; }
    }
  }
  return vec4<f32>(best, 0.0, 1.0);
}
"#;

const GATHER_SHADER: &str = r#"
struct GatherUniforms {
  // xy frame size, z sample count, w shutter scale
  params: vec4<f32>,
  // x max velocity NDC, y proj m10, z proj m14, w unused
  params2: vec4<f32>,
};
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var vel_tex: texture_2d<f32>;
@group(0) @binding(2) var tile_tex: texture_2d<f32>;
@group(0) @binding(3) var depth_tex: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var<uniform> u: GatherUniforms;

fn view_dist(depth: f32) -> f32 {
  return depth;
}
fn hash2(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

@fragment
fn fs_motion_gather(in: PostOut) -> @location(0) vec4<f32> {
  let center = textureSample(hdr_tex, samp, in.uv);
  let tile_coord = vec2<i32>(in.pos.xy) / 16;
  var dominant = textureLoad(tile_tex, tile_coord, 0).xy;
  let dom_len = length(dominant);
  // Sub-pixel dominant motion: sharp (player car relative to a
  // following camera lands here; the world does not).
  let pixel_ndc = 2.0 / max(u.params.x, 1.0);
  if (dom_len < pixel_ndc * 0.75) { return center; }
  if (dom_len > u.params2.x) {
    dominant = dominant * (u.params2.x / dom_len);
  }
  // NDC delta -> UV delta is half; shutter scales the streak.
  let disp_uv = dominant * 0.5 * u.params.w;
  let center_coord = vec2<i32>(clamp(in.uv * u.params.xy,
    vec2<f32>(0.0), u.params.xy - vec2<f32>(1.0)));
  let center_dist = view_dist(textureLoad(depth_tex, center_coord, 0).r);
  let samples = i32(u.params.z + 0.5);
  let jitter = hash2(floor(in.pos.xy));
  var sum = center.rgb;
  var weight_sum = 1.0;
  for (var i = 0; i < 32; i++) {
    if (i >= samples) { break; }
    let t = (f32(i) + jitter) / max(u.params.z, 1.0) - 0.5;
    let suv = clamp(in.uv + disp_uv * t, vec2<f32>(0.0), vec2<f32>(1.0));
    let s_coord = vec2<i32>(clamp(suv * u.params.xy,
      vec2<f32>(0.0), u.params.xy - vec2<f32>(1.0)));
    let s_color = textureSample(hdr_tex, samp, suv).rgb;
    let s_dist = view_dist(textureLoad(depth_tex, s_coord, 0).r);
    let s_vel = textureLoad(vel_tex, s_coord, 0).xy;
    // Depth-compare soft weighting: foreground samples smear
    // over background (full weight); background samples gathered
    // onto a foreground pixel are down-weighted so the moving
    // foreground stays solid instead of going transparent.
    let dz = s_dist - center_dist;
    let depth_w = mix(0.15, 1.0, 1.0 - smoothstep(-0.25, 1.0, dz));
    // Velocity weighting: a sample moving much slower than the
    // dominant velocity is background — down-weight it; samples
    // moving with the dominant velocity carry the streak.
    let vel_w = clamp(length(s_vel) / max(dom_len, 0.0001), 0.25, 1.0);
    let w = depth_w * vel_w;
    sum += s_color * w;
    weight_sum += w;
  }
  return vec4<f32>(sum / weight_sum, center.a);
}
"#;

// SSR (increment 2): view-space ray march over the linear
// depth attachment. CPU reference + confidence policy in
// ssr.rs (hit_confidence mirrored below). Output rgb =
// reflected HDR colour, a = confidence; apply blends
// additively over the planar/env reflection already in
// HDR, weighted by confidence x strength x (1-roughness).
// Miss = confidence 0 = fallback untouched, never black.
const SSR_SHADER: &str = r#"
struct SsrUniforms {
  inv_proj: mat4x4<f32>,
  proj: mat4x4<f32>,
  view: mat4x4<f32>,
  // x steps, y thickness (m), z max distance (m),
  // w planar reflection active (v0.24.0 early-out)
  params: vec4<f32>,
  // xy full size, zw ssr size
  size: vec4<f32>,
};
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var<uniform> u: SsrUniforms;

fn view_pos(uv: vec2<f32>, view_dist: f32) -> vec3<f32> {
  let ndc = vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0);
  let v = u.inv_proj * vec4<f32>(ndc, 1.0);
  let ray = v.xyz / v.w;
  return ray * (view_dist / max(length(ray), 0.0001));
}
fn hit_confidence(uv: vec2<f32>, roughness: f32, travel: f32) -> f32 {
  let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
  let edge_fade = smoothstep(0.0, 0.08, edge);
  let rough_fade = 1.0 - smoothstep(0.35, 0.7, roughness);
  let travel_fade = 1.0 - 0.4 * smoothstep(0.2, 0.8, travel);
  return clamp(edge_fade * rough_fade * travel_fade, 0.0, 1.0);
}

@fragment
fn fs_ssr(in: PostOut) -> @location(0) vec4<f32> {
  let full_coord = vec2<i32>(clamp(in.uv * u.size.xy,
    vec2<f32>(0.0), u.size.xy - vec2<f32>(1.0)));
  let depth = textureLoad(depth_tex, full_coord, 0).r;
  if (depth > 10000.0) { return vec4<f32>(0.0); }
  let nr = textureSample(normal_tex, samp, in.uv);
  if (length(nr.xyz) < 0.1) { return vec4<f32>(0.0); }
  let roughness = clamp(nr.w, 0.0, 1.0);
  if (roughness > 0.7) { return vec4<f32>(0.0); }
  // Planar early-out (v0.24.0): up-facing pixels are
  // already reflected by the planar pass (wet ground /
  // puddles); marching SSR there double-reflects and
  // burns the most expensive taps on the largest screen
  // area. SSR keeps walls, car paint and non-planar angles.
  if (u.params.w > 0.5 && nr.y > 0.8) { return vec4<f32>(0.0); }
  let origin = view_pos(in.uv, depth);
  let n = normalize((u.view * vec4<f32>(normalize(nr.xyz), 0.0)).xyz);
  let view_dir = normalize(origin);
  let refl = reflect(view_dir, n);
  if (refl.z > 0.2) { return vec4<f32>(0.0); } // toward camera: no data
  let steps = i32(u.params.x + 0.5);
  var step_len = 0.08;
  var traveled = 0.0;
  var prev = origin + n * 0.03;
  var pos = prev;
  for (var i = 0; i < 128; i++) {
    if (i >= steps) { break; }
    traveled += step_len;
    step_len *= 1.12;
    if (traveled > u.params.z) { break; }
    pos = origin + n * 0.03 + refl * traveled;
    let clip = u.proj * vec4<f32>(pos, 1.0);
    if (clip.w <= 0.0) { break; }
    let ndc = clip.xyz / clip.w;
    let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) { break; }
    let s_coord = vec2<i32>(clamp(suv * u.size.xy,
      vec2<f32>(0.0), u.size.xy - vec2<f32>(1.0)));
    let s_depth = textureLoad(depth_tex, s_coord, 0).r;
    if (s_depth > 10000.0) { prev = pos; continue; }
    let s_pos = view_pos(suv, s_depth);
    // View z negative in front: ray behind the surface when
    // its z is more negative than the surface z.
    let behind = s_pos.z - pos.z;
    if (behind > 0.0) {
      // Binary refinement between prev (in front) and pos.
      var lo = prev;
      var hi = pos;
      var hit_uv = suv;
      for (var r = 0; r < 5; r++) {
        let mid = (lo + hi) * 0.5;
        let mclip = u.proj * vec4<f32>(mid, 1.0);
        if (mclip.w <= 0.0) { break; }
        let mndc = mclip.xyz / mclip.w;
        let muv = vec2<f32>(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5);
        let m_coord = vec2<i32>(clamp(muv * u.size.xy,
          vec2<f32>(0.0), u.size.xy - vec2<f32>(1.0)));
        let m_depth = textureLoad(depth_tex, m_coord, 0).r;
        if (m_depth > 10000.0) { lo = mid; continue; }
        let m_pos = view_pos(muv, m_depth);
        if (m_pos.z - mid.z > 0.0) { hi = mid; hit_uv = muv; }
        else { lo = mid; }
      }
      let h_coord = vec2<i32>(clamp(hit_uv * u.size.xy,
        vec2<f32>(0.0), u.size.xy - vec2<f32>(1.0)));
      let h_depth = textureLoad(depth_tex, h_coord, 0).r;
      if (h_depth > 10000.0) { prev = pos; continue; }
      let h_pos = view_pos(hit_uv, h_depth);
      if (abs(h_pos.z - hi.z) <= u.params.y) {
        // Fresnel weight (v0.24.0): reflection strength
        // rises at grazing angles; near-normal-incidence
        // SSR was over-bright on facing surfaces. Normalized
        // Schlick (0.25 floor keeps facing reflections
        // present, grazing reaches full confidence).
        let cos_theta = clamp(dot(-view_dir, n), 0.0, 1.0);
        let fresnel_w = 0.25 + 0.75 * pow(1.0 - cos_theta, 5.0);
        let conf = hit_confidence(hit_uv, roughness, traveled / u.params.z)
          * fresnel_w;
        let reflected = textureSample(hdr_tex, samp, hit_uv).rgb;
        return vec4<f32>(reflected, conf);
      }
      // Behind a thin object: keep marching.
    }
    prev = pos;
  }
  return vec4<f32>(0.0);
}
"#;

const SSR_APPLY_SHADER: &str = r#"
struct SsrApplyUniforms {
  // x strength, y unused...
  params: vec4<f32>,
};
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var ssr_tex: texture_2d<f32>;
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var<uniform> u: SsrApplyUniforms;

@fragment
fn fs_ssr_apply(in: PostOut) -> @location(0) vec4<f32> {
  let hdr = textureSample(hdr_tex, samp, in.uv);
  let ssr = textureSample(ssr_tex, samp, in.uv);
  let roughness = clamp(textureSample(normal_tex, samp, in.uv).w, 0.0, 1.0);
  let weight = ssr.a * u.params.x * (1.0 - roughness * 0.7);
  return vec4<f32>(hdr.rgb + ssr.rgb * weight, hdr.a);
}
"#;

const TAA_SHADER: &str = r#"
struct TaaUniforms {
  // xy frame size, z history weight (warmup already folded
  // in CPU-side), w history valid (0 = first frame / cut)
  params: vec4<f32>,
  // x depth rel threshold, y max velocity uv, z/w unused
  params2: vec4<f32>,
};
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var history_tex: texture_2d<f32>;
@group(0) @binding(2) var vel_tex: texture_2d<f32>;
@group(0) @binding(3) var depth_tex: texture_2d<f32>;
@group(0) @binding(4) var history_depth_tex: texture_2d<f32>;
@group(0) @binding(5) var samp: sampler;
@group(0) @binding(6) var<uniform> u: TaaUniforms;

fn smoothstepf(a: f32, b: f32, x: f32) -> f32 {
  let t = clamp((x - a) / max(b - a, 0.000001), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}
fn luminance(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Catmull-Rom history sample (v0.24.0): 4x4 cubic kernel
// over textureLoad taps. Bilinear history resampling
// softens the accumulated image every frame (the classic
// TAA blur); Catmull-Rom preserves detail with slight
// sharpening, bounded by the variance clip below.
fn sample_history_catmull(uv: vec2<f32>, size: vec2<f32>) -> vec3<f32> {
  let pos = uv * size - vec2<f32>(0.5);
  let base = floor(pos);
  let f = pos - base;
  // Catmull-Rom weights for offsets -1, 0, 1, 2.
  let f2 = f * f;
  let f3 = f2 * f;
  let w0 = -0.5 * f3 + f2 - 0.5 * f;
  let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  let w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
  let w3 = 0.5 * f3 - 0.5 * f2;
  let wx = vec4<f32>(w0.x, w1.x, w2.x, w3.x);
  let wy = vec4<f32>(w0.y, w1.y, w2.y, w3.y);
  var sum = vec3<f32>(0.0);
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      let c = clamp(vec2<i32>(base) + vec2<i32>(i - 1, j - 1),
                    vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
      sum += textureLoad(history_tex, c, 0).rgb * wx[i] * wy[j];
    }
  }
  return sum;
}

// Temporal resolve (v0.24.0 port of the temporal_upscaler
// CPU reference): 3x3 neighbourhood mean/variance clipping
// of history (tighter than the old AABB Karis clip —
// history must lie within mean +- stddev, intersected
// with the neighbourhood box, exactly as
// neighborhood_stats + variance clipping in
// temporal_upscaler.rs), Catmull-Rom history sampling,
// Karis tonemapped blend weights (1/(1+luminance), so a
// bright firefly history texel cannot dominate the
// accumulation), closest-depth velocity dilation,
// depth/velocity disocclusion trust. Velocity is NDC
// delta current-prev, so prev_uv = uv + (-vel.x, +vel.y)/2.
@fragment
fn fs_taa(in: PostOut) -> @location(0) vec4<f32> {
  let size = u.params.xy;
  let center_coord = vec2<i32>(clamp(in.uv * size,
    vec2<f32>(0.0), size - vec2<f32>(1.0)));
  let current = textureLoad(hdr_tex, center_coord, 0);
  if (u.params.w < 0.5 || u.params.z <= 0.0) {
    return current;
  }
  var nmin = vec3<f32>(1e30);
  var nmax = vec3<f32>(-1e30);
  var mean = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  var closest_depth = 1e30;
  var closest_vel = vec2<f32>(0.0);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let c = clamp(center_coord + vec2<i32>(dx, dy),
        vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
      let col = textureLoad(hdr_tex, c, 0).rgb;
      nmin = min(nmin, col);
      nmax = max(nmax, col);
      mean += col;
      m2 += col * col;
      let d = textureLoad(depth_tex, c, 0).r;
      if (d < closest_depth) {
        closest_depth = d;
        closest_vel = textureLoad(vel_tex, c, 0).xy;
      }
    }
  }
  mean /= 9.0;
  let variance = max(m2 / 9.0 - mean * mean, vec3<f32>(0.0));
  let stddev = sqrt(variance);
  let center_depth = textureLoad(depth_tex, center_coord, 0).r;
  let prev_uv = in.uv + vec2<f32>(-closest_vel.x, closest_vel.y) * 0.5;
  if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
    return current;
  }
  let history = sample_history_catmull(prev_uv, size);
  let prev_coord = vec2<i32>(clamp(prev_uv * size,
    vec2<f32>(0.0), size - vec2<f32>(1.0)));
  let history_depth = textureLoad(history_depth_tex, prev_coord, 0).r;
  if (history_depth <= 0.0) {
    return current;
  }
  // Variance clipping (temporal_upscaler CPU reference):
  // clamp history to mean +- stddev intersected with the
  // neighbourhood AABB.
  let v_lo = max(mean - stddev, nmin);
  let v_hi = min(mean + stddev, nmax);
  let history_clamped = clamp(history, v_lo, v_hi);
  // Disocclusion trust (mirrors temporal::history_trust).
  // Sky sentinel: sky<->sky fully trusted, sky<->surface
  // half trusted (silhouette pixels alternate under jitter
  // and must accumulate; variance clipping bounds it).
  let cur_sky = center_depth > 10000.0;
  let hist_sky = history_depth > 10000.0;
  var depth_trust = 0.5;
  if (cur_sky && hist_sky) {
    depth_trust = 1.0;
  } else if (!cur_sky && !hist_sky) {
    let rel = abs(center_depth - history_depth) / max(center_depth, history_depth);
    depth_trust = 1.0 - smoothstepf(u.params2.x * 0.5, u.params2.x, rel);
  }
  let vel_uv = closest_vel * 0.5;
  let speed = length(vel_uv);
  let vel_trust = 1.0 - smoothstepf(u.params2.y * 0.7, u.params2.y, speed);
  let trust = clamp(min(depth_trust, max(vel_trust, 0.15)), 0.0, 1.0);
  let lum_diff = abs(luminance(current.rgb) - luminance(history_clamped));
  let lum_factor = 1.0 - 0.5 * smoothstepf(0.25, 1.5, lum_diff);
  let w = clamp(u.params.z * trust * lum_factor, 0.0, 0.98);
  // Karis blend: weight each side by 1/(1+luminance) in
  // tonemapped space so HDR spikes accumulate by their
  // display contribution, not their raw magnitude.
  let w_cur = (1.0 - w) / (1.0 + luminance(current.rgb));
  let w_hist = w / (1.0 + luminance(history_clamped));
  let resolved = (current.rgb * w_cur + history_clamped * w_hist)
    / max(w_cur + w_hist, 0.000001);
  return vec4<f32>(resolved, current.a);
}
"#;

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}
fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}
fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// SSAO + motion-blur pipelines. Create once per renderer
/// (device lifetime); apply_* record into the caller's encoder.
pub struct PostFx {
    sampler: wgpu::Sampler,
    ssao_layout: wgpu::BindGroupLayout,
    blur_layout: wgpu::BindGroupLayout,
    apply_layout: wgpu::BindGroupLayout,
    tile_layout: wgpu::BindGroupLayout,
    gather_layout: wgpu::BindGroupLayout,
    taa_layout: wgpu::BindGroupLayout,
    ssr_layout: wgpu::BindGroupLayout,
    ssr_apply_layout: wgpu::BindGroupLayout,
    ssao_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
    apply_pipeline: wgpu::RenderPipeline,
    tile_pipeline: wgpu::RenderPipeline,
    neighbor_pipeline: wgpu::RenderPipeline,
    gather_pipeline: wgpu::RenderPipeline,
    taa_pipeline: wgpu::RenderPipeline,
    ssr_pipeline: wgpu::RenderPipeline,
    ssr_apply_pipeline: wgpu::RenderPipeline,
}

impl PostFx {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = |label: &str, body: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{VS_FULLSCREEN}\n{body}").into()),
            })
        };
        let ssao_shader = module("postfx-ssao", SSAO_SHADER);
        let blur_shader = module("postfx-ssao-blur", SSAO_BLUR_SHADER);
        let apply_shader = module("postfx-ssao-apply", SSAO_APPLY_SHADER);
        let tile_shader = module("postfx-motion-tile", TILE_SHADER);
        let gather_shader = module("postfx-motion-gather", GATHER_SHADER);
        let taa_shader = module("postfx-taa", TAA_SHADER);
        let ssr_shader = module("postfx-ssr", SSR_SHADER);
        let ssr_apply_shader = module("postfx-ssr-apply", SSR_APPLY_SHADER);
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let ssao_layout = layout(
            "postfx-ssao-bind",
            &[
                tex_entry(0),
                tex_entry(1),
                sampler_entry(2),
                uniform_entry(3),
            ],
        );
        let blur_layout = layout(
            "postfx-blur-bind",
            &[
                tex_entry(0),
                tex_entry(1),
                sampler_entry(2),
                uniform_entry(3),
            ],
        );
        let apply_layout = layout(
            "postfx-apply-bind",
            &[
                tex_entry(0),
                tex_entry(1),
                sampler_entry(2),
                uniform_entry(3),
            ],
        );
        let tile_layout = layout("postfx-tile-bind", &[tex_entry(0), uniform_entry(1)]);
        let gather_layout = layout(
            "postfx-gather-bind",
            &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                sampler_entry(4),
                uniform_entry(5),
            ],
        );
        let ssr_layout = layout(
            "postfx-ssr-bind",
            &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                sampler_entry(3),
                uniform_entry(4),
            ],
        );
        let ssr_apply_layout = layout(
            "postfx-ssr-apply-bind",
            &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                sampler_entry(3),
                uniform_entry(4),
            ],
        );
        let taa_layout = layout(
            "postfx-taa-bind",
            &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                sampler_entry(5),
                uniform_entry(6),
            ],
        );
        let pipeline = |label: &str,
                        shader: &wgpu::ShaderModule,
                        entry: &str,
                        bind_layout: &wgpu::BindGroupLayout,
                        format: wgpu::TextureFormat| {
            let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bind_layout],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipe_layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_post"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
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
        PostFx {
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("postfx-sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            ssao_pipeline: pipeline(
                "postfx-ssao",
                &ssao_shader,
                "fs_ssao",
                &ssao_layout,
                wgpu::TextureFormat::R8Unorm,
            ),
            blur_pipeline: pipeline(
                "postfx-ssao-blur",
                &blur_shader,
                "fs_ssao_blur",
                &blur_layout,
                wgpu::TextureFormat::R8Unorm,
            ),
            apply_pipeline: pipeline(
                "postfx-ssao-apply",
                &apply_shader,
                "fs_ssao_apply",
                &apply_layout,
                wgpu::TextureFormat::Rgba16Float,
            ),
            tile_pipeline: pipeline(
                "postfx-tile-max",
                &tile_shader,
                "fs_tile_max",
                &tile_layout,
                wgpu::TextureFormat::Rg16Float,
            ),
            neighbor_pipeline: pipeline(
                "postfx-neighbor-max",
                &tile_shader,
                "fs_neighbor_max",
                &tile_layout,
                wgpu::TextureFormat::Rg16Float,
            ),
            gather_pipeline: pipeline(
                "postfx-motion-gather",
                &gather_shader,
                "fs_motion_gather",
                &gather_layout,
                wgpu::TextureFormat::Rgba16Float,
            ),
            taa_pipeline: pipeline(
                "postfx-taa",
                &taa_shader,
                "fs_taa",
                &taa_layout,
                wgpu::TextureFormat::Rgba16Float,
            ),
            ssr_pipeline: pipeline(
                "postfx-ssr",
                &ssr_shader,
                "fs_ssr",
                &ssr_layout,
                wgpu::TextureFormat::Rgba16Float,
            ),
            ssr_apply_pipeline: pipeline(
                "postfx-ssr-apply",
                &ssr_apply_shader,
                "fs_ssr_apply",
                &ssr_apply_layout,
                wgpu::TextureFormat::Rgba16Float,
            ),
            ssr_layout,
            ssr_apply_layout,
            ssao_layout,
            blur_layout,
            apply_layout,
            tile_layout,
            gather_layout,
            taa_layout,
        }
    }

    fn scratch(
        &self,
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        (texture, view)
    }

    fn uniform_buffer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[f32],
    ) -> wgpu::Buffer {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("postfx-uniform"),
            size: bytes.len().max(16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, &bytes);
        buffer
    }

    fn pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        pipeline: &wgpu::RenderPipeline,
        bind: &wgpu::BindGroup,
        dst: &wgpu::TextureView,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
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
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }

    /// SPEC step 4: SSAO at quality.ssao_scale (tier0 quarter,
    /// tier1 half, tier2 full), bilateral blur, plain multiply
    /// into HDR. Returns false when disabled (scale <= 0 or
    /// strength <= 0); hdr_in then stays current.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_ssao(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr_in: &wgpu::TextureView,
        hdr_out: &wgpu::TextureView,
        linear_depth: &wgpu::TextureView,
        normal: &wgpu::TextureView,
        width: u32,
        height: u32,
        camera: &Camera3d,
        quality: &RenderQuality,
        settings: &PostFxSettings,
    ) -> bool {
        if !quality.ssao_enabled() || settings.ssao_strength <= 0.0 || width == 0 || height == 0 {
            return false;
        }
        let (ao_w, ao_h) = ssao_size(width, height, quality.ssao_scale);
        let (_ao_tex, ao_view) = self.scratch(
            device,
            "postfx-ao",
            ao_w,
            ao_h,
            wgpu::TextureFormat::R8Unorm,
        );
        let (_blur_tex, blur_view) = self.scratch(
            device,
            "postfx-ao-blur",
            ao_w,
            ao_h,
            wgpu::TextureFormat::R8Unorm,
        );
        let aspect = width as f32 / height as f32;
        let proj: Mat4 = camera.proj_matrix(aspect);
        let inv_proj = mat_inverse(&proj);
        let view = camera.view_matrix();
        let mut data: Vec<f32> = Vec::with_capacity(16 * 3 + 8 + SSAO_KERNEL_SIZE * 4);
        data.extend_from_slice(&inv_proj);
        data.extend_from_slice(&proj);
        data.extend_from_slice(&view);
        data.extend_from_slice(&[
            settings.ssao_radius.max(0.01),
            settings.ssao_bias,
            SSAO_KERNEL_SIZE as f32,
            (settings.frame_index % 1024) as f32,
            width as f32,
            height as f32,
            ao_w as f32,
            ao_h as f32,
        ]);
        for k in ssao_kernel() {
            data.extend_from_slice(&k);
        }
        let ssao_uniform = self.uniform_buffer(device, queue, &data);
        let ssao_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postfx-ssao-bind"),
            layout: &self.ssao_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(linear_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(normal),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ssao_uniform.as_entire_binding(),
                },
            ],
        });
        self.pass(
            encoder,
            "postfx-ssao",
            &self.ssao_pipeline,
            &ssao_bind,
            &ao_view,
        );

        let m10 = camera.far / (camera.near - camera.far);
        let m14 = (camera.near * camera.far) / (camera.near - camera.far);
        let blur_uniform = self.uniform_buffer(
            device,
            queue,
            &[
                width as f32,
                height as f32,
                ao_w as f32,
                ao_h as f32,
                m10,
                m14,
                0.25, // bilateral depth sigma, world units
                0.0,
            ],
        );
        let blur_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postfx-blur-bind"),
            layout: &self.blur_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&ao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(linear_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: blur_uniform.as_entire_binding(),
                },
            ],
        });
        self.pass(
            encoder,
            "postfx-ssao-blur",
            &self.blur_pipeline,
            &blur_bind,
            &blur_view,
        );

        let apply_uniform = self.uniform_buffer(
            device,
            queue,
            &[settings.ssao_strength.clamp(0.0, 1.0), 0.0, 0.0, 0.0],
        );
        let apply_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postfx-apply-bind"),
            layout: &self.apply_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_in),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&blur_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: apply_uniform.as_entire_binding(),
                },
            ],
        });
        self.pass(
            encoder,
            "postfx-ssao-apply",
            &self.apply_pipeline,
            &apply_bind,
            hdr_out,
        );
        // Scratch textures/uniforms drop here; wgpu keeps them
        // alive until the submitted work referencing them ends
        // (same pattern as the existing bloom path).
        true
    }

    /// SSR (increment 2): march at quality.ssr_scale, then
    /// confidence-blend into HDR. Call after volumetrics,
    /// before TAA (temporal accumulation smooths it).
    /// Returns false when disabled; hdr_in stays current.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_ssr(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr_in: &wgpu::TextureView,
        hdr_out: &wgpu::TextureView,
        linear_depth: &wgpu::TextureView,
        normal: &wgpu::TextureView,
        width: u32,
        height: u32,
        camera: &Camera3d,
        quality: &RenderQuality,
        settings: &PostFxSettings,
    ) -> bool {
        if quality.ssr_scale <= 0.0
            || quality.ssr_steps == 0
            || settings.ssr_strength <= 0.0
            || width == 0
            || height == 0
        {
            return false;
        }
        let (ssr_w, ssr_h) = ssao_size(width, height, quality.ssr_scale);
        let (_ssr_tex, ssr_view) = self.scratch(
            device,
            "postfx-ssr",
            ssr_w,
            ssr_h,
            wgpu::TextureFormat::Rgba16Float,
        );
        let aspect = width as f32 / height as f32;
        let proj: Mat4 = camera.proj_matrix(aspect);
        let inv_proj = mat_inverse(&proj);
        let view = camera.view_matrix();
        let mut data: Vec<f32> = Vec::with_capacity(16 * 3 + 8);
        data.extend_from_slice(&inv_proj);
        data.extend_from_slice(&proj);
        data.extend_from_slice(&view);
        data.extend_from_slice(&[
            quality.ssr_steps as f32,
            settings.ssr_thickness.max(0.05),
            60.0, // max march distance, metres
            if settings.planar_active { 1.0 } else { 0.0 },
            width as f32,
            height as f32,
            ssr_w as f32,
            ssr_h as f32,
        ]);
        let uniform = self.uniform_buffer(device, queue, &data);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postfx-ssr-bind"),
            layout: &self.ssr_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_in),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(linear_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(normal),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        self.pass(encoder, "postfx-ssr", &self.ssr_pipeline, &bind, &ssr_view);
        let apply_uniform = self.uniform_buffer(
            device,
            queue,
            &[settings.ssr_strength.clamp(0.0, 1.0), 0.0, 0.0, 0.0],
        );
        let apply_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postfx-ssr-apply-bind"),
            layout: &self.ssr_apply_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_in),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ssr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(normal),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: apply_uniform.as_entire_binding(),
                },
            ],
        });
        self.pass(
            encoder,
            "postfx-ssr-apply",
            &self.ssr_apply_pipeline,
            &apply_bind,
            hdr_out,
        );
        true
    }

    /// SPEC step 6: tile-max (16x16) + neighbour-max + gather
    /// with quality.motion_blur_samples taps and depth-compare
    /// soft weighting, shutter from settings. Call AFTER
    /// volumetrics, BEFORE bloom. Returns false when disabled
    /// (samples == 0 or shutter <= 0); hdr_in stays current.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_motion_blur(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr_in: &wgpu::TextureView,
        hdr_out: &wgpu::TextureView,
        velocity: &wgpu::TextureView,
        linear_depth: &wgpu::TextureView,
        width: u32,
        height: u32,
        camera: &Camera3d,
        quality: &RenderQuality,
        settings: &PostFxSettings,
    ) -> bool {
        if !quality.motion_blur_enabled()
            || settings.shutter_scale <= 0.0
            || width == 0
            || height == 0
        {
            return false;
        }
        let (tile_w, tile_h) = tile_size(width, height);
        let (_tile_tex, tile_view) = self.scratch(
            device,
            "postfx-tile-max",
            tile_w,
            tile_h,
            wgpu::TextureFormat::Rg16Float,
        );
        let (_neigh_tex, neigh_view) = self.scratch(
            device,
            "postfx-neighbor-max",
            tile_w,
            tile_h,
            wgpu::TextureFormat::Rg16Float,
        );
        let tile_uniform =
            self.uniform_buffer(device, queue, &[width as f32, height as f32, 0.0, 0.0]);
        let tile_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postfx-tile-bind"),
            layout: &self.tile_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(velocity),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tile_uniform.as_entire_binding(),
                },
            ],
        });
        self.pass(
            encoder,
            "postfx-tile-max",
            &self.tile_pipeline,
            &tile_bind,
            &tile_view,
        );
        let neigh_uniform =
            self.uniform_buffer(device, queue, &[tile_w as f32, tile_h as f32, 0.0, 0.0]);
        let neigh_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postfx-neighbor-bind"),
            layout: &self.tile_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&tile_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: neigh_uniform.as_entire_binding(),
                },
            ],
        });
        self.pass(
            encoder,
            "postfx-neighbor-max",
            &self.neighbor_pipeline,
            &neigh_bind,
            &neigh_view,
        );

        let samples = quality.motion_blur_samples.clamp(1, 32);
        let m10 = camera.far / (camera.near - camera.far);
        let m14 = (camera.near * camera.far) / (camera.near - camera.far);
        let gather_uniform = self.uniform_buffer(
            device,
            queue,
            &[
                width as f32,
                height as f32,
                samples as f32,
                settings.shutter_scale,
                settings.motion_blur_max_ndc.max(0.001),
                m10,
                m14,
                0.0,
            ],
        );
        let gather_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postfx-gather-bind"),
            layout: &self.gather_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_in),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(velocity),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&neigh_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(linear_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: gather_uniform.as_entire_binding(),
                },
            ],
        });
        self.pass(
            encoder,
            "postfx-motion-gather",
            &self.gather_pipeline,
            &gather_bind,
            hdr_out,
        );
        true
    }

    /// Temporal resolve (Step 2): reproject `history`
    /// through the velocity attachment, clip to the current
    /// neighbourhood, blend by trust/warmup into hdr_out.
    /// `history_valid` false (first frame, resize, cut)
    /// writes current unchanged so the caller can seed
    /// history from hdr_out. Returns false only when TAA is
    /// disabled by quality (hdr_in stays current).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_taa(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr_in: &wgpu::TextureView,
        hdr_out: &wgpu::TextureView,
        history: &wgpu::TextureView,
        history_depth: &wgpu::TextureView,
        velocity: &wgpu::TextureView,
        linear_depth: &wgpu::TextureView,
        width: u32,
        height: u32,
        quality: &RenderQuality,
        frames_since_reset: u32,
        history_valid: bool,
    ) -> bool {
        if !quality.taa_enabled || width == 0 || height == 0 {
            return false;
        }
        let settings = TaaSettings {
            base_history_weight: quality.taa_history_weight,
            ..Default::default()
        };
        let warmup = if settings.warmup_frames == 0 {
            1.0
        } else {
            (frames_since_reset as f32 / settings.warmup_frames as f32).clamp(0.0, 1.0)
        };
        let weight = settings.base_history_weight.clamp(0.0, 0.98) * warmup;
        let uniform = self.uniform_buffer(
            device,
            queue,
            &[
                width as f32,
                height as f32,
                weight,
                if history_valid { 1.0 } else { 0.0 },
                settings.depth_rel_threshold,
                settings.max_velocity_uv,
                0.0,
                0.0,
            ],
        );
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postfx-taa-bind"),
            layout: &self.taa_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_in),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(history),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(velocity),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(linear_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(history_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        self.pass(encoder, "postfx-taa", &self.taa_pipeline, &bind, hdr_out);
        true
    }
}

// ------------------------------------------------- grade (leap C)
//
// CPU reference for the composite grade (wgpu_backend
// fs_composite mirrors this in WGSL). Replaces the flat
// saturation*1.16 + linear contrast pivot, which clipped
// neon hues and crushed shadow detail, with: restrained
// halation-tinted bloom (soft-capped so headlight/neon
// cores cannot blow out), ACES, luminance-weighted
// saturation restore (strong in mids, gentle in highlights
// where ACES already rolls off), a soft S-curve with toe
// and shoulder instead of a hard pivot, subtle split tone
// (cool shadows / warm highlights — the night-city grade),
// aspect-correct vignette, and luminance-weighted grain
// merged with the existing +-1 LSB IGN dither (strongest in
// shadows where banding lives, zero in highlights).
//
// Perf budget: composite is one fullscreen pass already;
// this adds ~20 ALU ops/pixel, no extra taps or passes.

/// Composite grade tunables. Defaults = night-city grade;
/// `strength` 0 reproduces plain ACES (daytime rigs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradeParams {
    pub exposure: f32,
    /// Overall grade strength 0..1 (saturation/S/split).
    pub strength: f32,
    /// Bloom additive strength (pre-tonemap).
    pub bloom_strength: f32,
    /// Halation warmth 0..1: warm tint on strong bloom.
    pub halation: f32,
    /// Vignette strength 0..1.
    pub vignette: f32,
    /// Grain amplitude in display units (0.0015, sub-LSB after encode).
    pub grain: f32,
}

impl Default for GradeParams {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            strength: 1.0,
            bloom_strength: 0.62,
            halation: 0.6,
            vignette: 0.22,
            grain: 0.0015,
        }
    }
}

fn grade_luma(c: [f32; 3]) -> f32 {
    c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722
}

/// Narkowicz ACES fit, per channel (mirror of light::aces).
pub fn aces_film(x: f32) -> f32 {
    let x = x.max(0.0);
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

/// Soft-knee bright-pass weight (mirror of fs_bright):
/// 0 below threshold-knee, full above threshold+knee.
pub fn bloom_soft_knee(luma: f32, threshold: f32, knee: f32) -> f32 {
    let soft = ((luma - threshold + knee) / (2.0 * knee.max(1e-4))).clamp(0.0, 1.0);
    (luma - threshold).max(0.0) + soft * soft * knee
}

/// Restrained bloom contribution: halation-warm tint that
/// grows with bloom energy, soft-capped per channel so a
/// 10x HDR core adds glow, not a white hole. This is also
/// the cheap headlight-volumetric feel: the spot cones are
/// already volumetric (reflection_volumetric.rs); warm,
/// capped halation around their cores sells the scatter
/// without another raymarch.
pub fn bloom_contribution(bloom: [f32; 3], params: &GradeParams) -> [f32; 3] {
    let energy = grade_luma(bloom).max(0.0);
    let warm = (energy / (energy + 0.6)) * params.halation.clamp(0.0, 1.0);
    let tint = [1.0 + 0.10 * warm, 1.0 - 0.04 * warm, 1.0 - 0.16 * warm];
    let mut out = [0.0; 3];
    for i in 0..3 {
        let b = bloom[i].max(0.0) * params.bloom_strength.max(0.0) * tint[i];
        out[i] = b / (1.0 + b * 0.18);
    }
    out
}

/// Soft S-curve with toe/shoulder: identity at 0, 0.5, 1,
/// slope > 1 in mids, < 1 at both ends (no hard clipping
/// of shadow detail or neon highlights like a linear pivot).
pub fn soft_s_curve(x: f32, strength: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    let s = x * x * (3.0 - 2.0 * x);
    x + (s - x) * strength.clamp(0.0, 1.0)
}

/// Aspect-correct vignette factor (mirror of fs_composite):
/// 1 at centre, ~`1 - 0.56*strength` at the corners
/// (vd normalizes to 0.707 there, inside the smoothstep).
pub fn vignette_factor(uv: (f32, f32), aspect: f32, strength: f32) -> f32 {
    let px = (uv.0 - 0.5) * aspect;
    let py = uv.1 - 0.5;
    let vd = (px * px + py * py).sqrt() * (0.7071 / (0.5 * (aspect * aspect + 1.0).sqrt()));
    let t = ((vd - 0.42) / (0.95 - 0.42)).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    1.0 - strength.clamp(0.0, 1.0) * smooth
}

/// Grain amplitude weight by display luminance: full in
/// shadows, fading through mids, zero in highlights (film
/// grain + banding both live in the dark end).
pub fn grain_weight(luma: f32) -> f32 {
    let t = ((luma.clamp(0.0, 1.0) - 0.55) / 0.35).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// Full composite grade on linear HDR scene + bloom.
/// `ign` is the interleaved-gradient-noise value 0..1 for
/// this pixel (dither+grain source). Returns display-
/// referred colour before sRGB encode, clamped [0,1].
pub fn grade_colour(
    scene: [f32; 3],
    bloom: [f32; 3],
    uv: (f32, f32),
    aspect: f32,
    ign: f32,
    params: &GradeParams,
) -> [f32; 3] {
    let add = bloom_contribution(bloom, params);
    let mut mapped = [0.0; 3];
    for i in 0..3 {
        mapped[i] = aces_film((scene[i].max(0.0) + add[i]) * params.exposure.max(0.001));
    }
    let strength = params.strength.clamp(0.0, 1.0);
    if strength > 0.001 {
        let lum = grade_luma(mapped);
        // Saturation restore: ACES desaturates most in mids;
        // highlights keep their rolloff (neon stays neon,
        // not clipped primary).
        let sat = 1.0 + 0.20 * strength * (1.0 - ((lum - 0.45) / 0.55).clamp(0.0, 1.0));
        for c in mapped.iter_mut() {
            *c = (lum + (*c - lum) * sat).clamp(0.0, 1.0);
        }
        // Soft contrast + split tone (cool shadows, warm
        // highlights), both scaled by strength.
        let lum2 = grade_luma(mapped);
        let shadow_w = (1.0 - lum2).powi(2) * strength;
        let high_w = lum2.powi(2) * strength;
        let split = [
            -0.012 * shadow_w + 0.014 * high_w,
            -0.004 * shadow_w + 0.006 * high_w,
            0.018 * shadow_w - 0.012 * high_w,
        ];
        for i in 0..3 {
            mapped[i] = (soft_s_curve(mapped[i], 0.15 * strength) + split[i]).clamp(0.0, 1.0);
        }
    }
    let vig = vignette_factor(uv, aspect, params.vignette);
    let lum = grade_luma(mapped);
    // Grain/dither amplitude is display-space (post-encode
    // in the shader); scale by the encode-derivative inverse
    // approximation so it stays ~constant after sRGB encode
    // instead of exploding in the shadows.
    let grain = (ign.clamp(0.0, 1.0) - 0.5)
        * (1.0 / 255.0 + params.grain.max(0.0) * grain_weight(lum))
        * (lum * 2.2 + 0.02);
    let mut out = [0.0; 3];
    for i in 0..3 {
        out[i] = (mapped[i] * vig + grain).clamp(0.0, 1.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_is_hemisphere_and_clustered() {
        let kernel = ssao_kernel();
        assert_eq!(kernel.len(), 32);
        for k in kernel {
            assert!(k[2] >= 0.0, "hemisphere z>=0: {k:?}");
            let len = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
            assert!(len <= 1.001 && len > 0.05, "kernel len {len}");
        }
        // Deterministic across calls (no per-frame flicker).
        assert_eq!(ssao_kernel(), kernel);
        // Early samples cluster near origin vs late samples.
        let early = (kernel[0][0].powi(2) + kernel[0][1].powi(2) + kernel[0][2].powi(2)).sqrt();
        let late = (kernel[31][0].powi(2) + kernel[31][1].powi(2) + kernel[31][2].powi(2)).sqrt();
        assert!(early < late, "clustered: {early} vs {late}");
    }

    #[test]
    fn sizes_and_linear_depth() {
        assert_eq!(ssao_size(1920, 1080, 0.5), (960, 540));
        assert_eq!(ssao_size(1920, 1080, 0.25), (480, 270));
        assert_eq!(ssao_size(3, 3, 0.25), (1, 1));
        assert_eq!(tile_size(1920, 1080), (120, 68));
        assert_eq!(tile_size(16, 16), (1, 1));
        assert_eq!(tile_size(17, 1), (2, 1));
        // Depth at near plane -> z=-near; far -> z=-far;
        // monotonic in between.
        assert!((linear_view_z(0.0, 0.1, 400.0) + 0.1).abs() < 1e-4);
        assert!((linear_view_z(1.0, 0.1, 400.0) + 400.0).abs() < 0.1);
        let mid = linear_view_z(0.99, 0.1, 400.0);
        assert!(mid < -5.0 && mid > -50.0, "mid depth z {mid}");
        assert_eq!(PostFxSettings::default().shutter_scale, 0.5);
        // v0.27.0 de-crush defaults.
        assert_eq!(PostFxSettings::default().ssao_strength, 0.55);
        assert_eq!(GradeParams::default().vignette, 0.22);
    }
    #[test]
    fn grade_aces_and_soft_s() {
        assert_eq!(aces_film(0.0), 0.0);
        assert!(aces_film(0.18) > 0.15 && aces_film(0.18) < 0.35);
        assert!(aces_film(4.0) > 0.9 && aces_film(100.0) <= 1.0);
        assert_eq!(soft_s_curve(0.0, 1.0), 0.0);
        assert_eq!(soft_s_curve(0.5, 1.0), 0.5);
        assert_eq!(soft_s_curve(1.0, 1.0), 1.0);
        assert!(soft_s_curve(0.25, 1.0) < 0.25 && soft_s_curve(0.75, 1.0) > 0.75);
        assert_eq!(soft_s_curve(0.25, 0.0), 0.25);
        // Monotonic.
        let mut prev = 0.0;
        for i in 0..=20 {
            let v = soft_s_curve(i as f32 / 20.0, 0.35);
            assert!(v >= prev);
            prev = v;
        }
    }

    #[test]
    fn grade_bloom_halation_restraint() {
        let p = GradeParams::default();
        assert_eq!(bloom_contribution([0.0; 3], &p), [0.0; 3]);
        // Huge HDR core is soft-capped, not linear blowout.
        let huge = bloom_contribution([20.0, 20.0, 20.0], &p);
        assert!(huge[0] < 6.0, "capped {huge:?}");
        // Halation warms strong bloom (r > b), weak bloom neutral.
        let strong = bloom_contribution([2.0, 2.0, 2.0], &p);
        assert!(strong[0] > strong[2] + 0.05, "warm halation {strong:?}");
        let no_hal = GradeParams { halation: 0.0, ..p };
        let neutral = bloom_contribution([2.0, 2.0, 2.0], &no_hal);
        assert!((neutral[0] - neutral[2]).abs() < 1e-6);
        // Soft knee: nothing below threshold-knee, grows above.
        assert!(bloom_soft_knee(0.5, 1.25, 0.25) < 0.01);
        assert!(bloom_soft_knee(2.0, 1.25, 0.25) > 0.7);
    }

    #[test]
    fn grade_vignette_grain_and_full_path() {
        assert_eq!(vignette_factor((0.5, 0.5), 1.78, 0.34), 1.0);
        let corner = vignette_factor((0.0, 0.0), 1.78, 0.34);
        assert!((corner - 0.81).abs() < 0.02, "corner {corner}"); // vd=0.707 at corner, smoothstep partial
        assert_eq!(grain_weight(0.0), 1.0);
        assert_eq!(grain_weight(1.0), 0.0);
        let p = GradeParams::default();
        // Black stays near-black (grain only), neon stays neon.
        let black = grade_colour([0.0; 3], [0.0; 3], (0.5, 0.5), 1.78, 0.5, &p);
        assert!(black.iter().all(|c| *c < 0.02), "{black:?}");
        let neon = grade_colour([0.1, 0.2, 3.0], [0.05, 0.1, 1.5], (0.5, 0.5), 1.78, 0.5, &p);
        assert!(
            neon[2] > 0.7 && neon[2] > neon[0] * 2.0,
            "neon survives {neon:?}"
        );
        // Strength 0 = plain ACES at centre (plus dither 0 at ign .5).
        let plain = GradeParams {
            strength: 0.0,
            vignette: 0.0,
            grain: 0.0,
            bloom_strength: 0.0,
            ..p
        };
        let c = grade_colour([0.18, 0.18, 0.18], [0.0; 3], (0.5, 0.5), 1.78, 0.5, &plain);
        assert!((c[0] - aces_film(0.18)).abs() < 0.01, "{c:?}");
        // Split tone: shadows cooler, highlights warmer than plain.
        let shadow = grade_colour([0.02, 0.02, 0.02], [0.0; 3], (0.5, 0.5), 1.78, 0.5, &p);
        assert!(shadow[2] >= shadow[0], "cool shadows {shadow:?}");
        let high = grade_colour([2.0, 2.0, 2.0], [0.0; 3], (0.5, 0.5), 1.78, 0.5, &p);
        assert!(high[0] >= high[2], "warm highlights {high:?}");
        // Bounds over a sweep.
        for i in 0..50 {
            let v = i as f32 * 0.2;
            let c = grade_colour([v, v * 0.5, v * 2.0], [v, v, v], (0.1, 0.9), 1.78, 0.9, &p);
            assert!(c.iter().all(|x| *x >= 0.0 && *x <= 1.0));
        }
    }
}
