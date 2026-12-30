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
//! hemisphere ambient. One shadow cascade fitted by the
//! caller (SceneLights.shadow_center/radius).
//!
//! PBR core (leap A, 2026-12-29): height-correlated Smith
//! visibility, energy-calibrated Burley diffuse (retro-
//! reflection on rough surfaces), multiscatter energy
//! compensation for rough metal/paint, split-sum DFG env
//! weighting + roughness-capped fresnel + horizon occlusion,
//! procedural world-space micro-detail (correlated albedo/
//! roughness variation + derivative-bump normals, distance/
//! footprint faded, paint/neon/glossy excluded), wet-surface
//! diffuse darkening, smooth animated wet-streak ripples, and
//! directional fog inscattering. CPU mirror + energy-
//! conservation integration tests: pbr.rs. No new uniforms,
//! textures or passes -- fragment ALU only, detail noise is
//! two value-noise octaves (~16 integer hashes).
//!
//! HDR frame graph (v0.10.0, all-12 realism A+B+C integrated;
//! SPEC.md in the work dir is the contract):
//!   1. Shadow maps: directional (quality-sized, wide PCF) +
//!      spot shadow array (cast_shadow spots, re-aimed/frame).
//!   2. Planar reflection (slice C): mirrored camera, Lengyel
//!      oblique clip, scene re-rendered linear HDR at
//!      quality.planar_scale + mip chain; fs_mesh samples it
//!      (group 1 binding 4, strength in lights.misc.w) for
//!      up-facing wet surfaces. Frame-time EMA auto-off.
//!   3. Main scene -> Rgba16Float HDR (linear, fs_mesh does NO
//!      tonemap), sampled Depth32Float, normal Rgba16Float
//!      (world normal + effective roughness), velocity
//!      Rg16Float (NDC delta current-prev, per-object prev MVP
//!      + prev camera; slice B), linear-depth R16Float
//!      (Euclidean view distance in metres, sky = 30000; ONE
//!      attachment shared by SSAO/motion blur and volumetrics
//!      -- sampled Depth32Float textureLoad does not translate
//!      to GLSL on the GL backend). Height fog, clearcoat,
//!      wetness-roughness, planar sample and HDR emissive all
//!      resolve in fs_mesh, pre-tonemap.
//!   4. SSAO (slice B, postfx.rs): 32-tap hemisphere, bilateral
//!      blur, plain multiply into HDR (labeled: no ambient-
//!      only weighting). HDR ping-pong from here on.
//!   5. Volumetrics (slice C, reflection_volumetric.rs):
//!      height-fog raymarch, HG phase, directional-shadowed,
//!      depth-aware, bilateral upsample, composited linear
//!      HDR (tonemap_inscatter = false).
//!   6. Motion blur (slice B): velocity tile-max + gather.
//!   7. Bloom: soft-knee bright-pass at ~1.0 linear HDR,
//!      down/up chain (>=4 levels), additive pre-tonemap.
//!   8. Composite LAST: exposure -> ACES -> vignette ->
//!      piecewise sRGB encode (skipped when the target format
//!      is sRGB; hardware encodes). Painter-order quads after
//!      the last mesh draw (HUD) render after composite,
//!      crisp; earlier quads ride the HDR scene (MRT: zero
//!      normal/velocity, sky linear depth) with their authored
//!      colours preserved through composite (inverse-ACES
//!      write). Quad-only frames keep the legacy direct path
//!      byte-identical.
//!
//! Adaptive quality (adaptive.rs): sender quality is the
//! ceiling; effective quality seeds from the adapter type
//! (Cpu tier0 scales / Integrated tier1 / Discrete ceiling)
//! and walks down/up against the frame-time EMA vs the
//! sender target (default 33.3 ms). Step order: planar ->
//! volumetric -> SSAO -> motion -> spot shadows -> render
//! scale (scene/post targets at output*render_scale,
//! composite bilinear-upscales, HUD native). Never below
//! tier0 floors, never disables a feature (planar auto-off
//! remains the only adaptive off). STATUS/FrameStats expose
//! effective quality + adaptive state.
//!
//! Presentation: SHM readback (render_frame -> RGBA bytes for
//! sevyn-gamed's /sevyn-game-<id> segment) or direct swapchain
//! (render_frame_to_view into a wgpu surface texture the daemon
//! presents to Genesis — no readback; see present.rs). The SHM
//! path remains the labeled fallback when no surface exists.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::adaptive::{AdapterClass, AdaptiveQuality, AdaptiveState};
use crate::clustered::{assign_lights, ClusterGrid, ClusterLight, LightKind, ShadowAtlas};
use crate::instance::{instances_from_draw_list, parse_hex_color, InstanceQuad, SKY_HEX};
use crate::light::{
    inverse_aces, spot_shadow_view_proj, srgb_to_linear, SceneLights, MAX_CLUSTER_LIGHTS,
    MAX_POINT_SPOT, MAX_SPOT_SHADOWS,
};
use crate::math3::Vec3;
use crate::mesh::{
    mat_identity, mat_look_at, mat_mul, mat_transform_dir, mat_transform_point, normalize, sub,
    AlphaMode, Camera3d, DrawMesh, Mat4, Model,
};
use crate::probe_gi::{bake_from_scene, ProbeGrid};
use crate::reflection_volumetric::{
    mirrored_camera, planar_view_proj, PlanarAutoOff, PlanarState, ReflectionVolumetric,
    VolumetricFrame,
};
use crate::raytrace::{RtCapability, RtPath, RtScene, RtSettings};
use crate::render::Quad;

const SHADER: &str = r#"
// size px; mode: 0 = direct to final target (authored sRGB
// values out, or linear when output_srgb = 1 and hardware
// encodes), 1 = into the HDR scene target (inverse-ACES of
// the linear colour / exposure, so composite returns the
// authored colour unchanged).
struct Viewport { size: vec2<f32>, mode: f32, exposure: f32, output_srgb: f32, _pad: f32 };
@group(0) @binding(0) var<uniform> viewport: Viewport;

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
  return select(hi, lo, c <= vec3<f32>(0.04045));
}
fn inverse_aces(y: vec3<f32>) -> vec3<f32> {
  let yy = clamp(y, vec3<f32>(0.0), vec3<f32>(0.995));
  let a = 2.43 * yy - 2.51;
  let b = 0.59 * yy - 0.03;
  let c = 0.14 * yy;
  let disc = sqrt(max(b * b - 4.0 * a * c, vec3<f32>(0.0)));
  return (-b - disc) / (2.0 * a);
}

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

fn fs_main_color(in: VsOut) -> vec4<f32> {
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
    // Night sky (leap C; CPU reference water_sky::night_sky_colour):
    // three-stop gradient + warm city-glow horizon band with
    // azimuth falloff, two magnitude-distributed star layers
    // with horizon extinction, faint Milky-Way dust, moon with
    // limb darkening/maria/two-lobe halo, and value-noise
    // clouds lit warm from below occluding stars/moon.
    // Authored colour stays <= 1 (inverse-ACES quad contract).
    let uv = in.screen;
    let aspect = viewport.size.x / max(viewport.size.y, 1.0);
    let zenith = vec3<f32>(0.012, 0.020, 0.060);
    let mid = vec3<f32>(0.035, 0.055, 0.130);
    let horizon = vec3<f32>(0.085, 0.110, 0.220);
    rgb = mix(zenith, mid, smoothstep(0.0, 0.45, uv.y));
    rgb = mix(rgb, horizon, smoothstep(0.45, 0.72, uv.y));
    let glow_band = exp(-abs(uv.y - 0.62) * 7.0)
      * (1.0 - smoothstep(0.62, 0.78, uv.y));
    let azimuth = 1.0 - 0.45 * clamp(abs(uv.x - 0.5) * 2.0, 0.0, 1.0);
    let glow = glow_band * azimuth * 0.85;
    rgb += vec3<f32>(0.50, 0.30, 0.14) * (glow * 0.65);
    rgb += vec3<f32>(0.05, 0.07, 0.11) * (glow * 0.5);
    // Clouds (coverage mask occludes stars/moon).
    let drift = fract(in.phase * 0.004) * 4.0;
    let cloud_n = grain(vec2<f32>(uv.x * 3.0 + drift, uv.y * 7.0)) * 0.65
      + grain(vec2<f32>(uv.x * 7.0 + 13.0 + drift * 1.7, uv.y * 15.0)) * 0.35;
    let cloud = smoothstep(0.60, 0.90, cloud_n)
      * (1.0 - smoothstep(0.55, 0.85, uv.y));
    let clear = 1.0 - cloud;
    // Milky-Way dust band.
    let band_d = abs(uv.x * 0.7 + uv.y - 0.55);
    let dust = exp(-band_d * band_d * 14.0)
      * grain(vec2<f32>(uv.x * 9.0 + 31.0, uv.y * 9.0))
      * (1.0 - smoothstep(0.25, 0.62, uv.y));
    rgb += vec3<f32>(0.10, 0.11, 0.14) * (dust * 0.35 * clear);
    // Stars: two jittered layers, magnitude power curve,
    // temperature spread, extinction near horizon/glow.
    let extinction = (1.0 - smoothstep(0.30, 0.68, uv.y)) * (1.0 - glow * 0.8);
    for (var layer = 0; layer < 2; layer++) {
      let cells = select(vec2<f32>(180.0, 110.0), vec2<f32>(420.0, 260.0), layer == 0);
      let density = select(0.006, 0.012, layer == 0);
      let gain = select(1.6, 1.0, layer == 0);
      let p = uv * cells;
      let cell = floor(p);
      let h = hash(cell);
      if (h >= 1.0 - density) {
        let j = vec2<f32>(hash(cell + vec2<f32>(17.0, 3.0)),
                          hash(cell + vec2<f32>(5.0, 23.0)));
        let d = length(p - cell - j);
        let mag = pow((h - (1.0 - density)) / density, 2.2);
        let core = 1.0 - smoothstep(0.0, 0.18, d);
        let twinkle = 0.85 + 0.15 * sin(in.phase * 2.0 + h * 40.0);
        let tint = mix(vec3<f32>(0.75, 0.85, 1.0),
                       vec3<f32>(1.0, 0.88, 0.72), j.x);
        rgb += tint * (core * (0.25 + 0.75 * mag) * twinkle
          * gain * extinction * clear);
      }
    }
    // Moon: two-lobe halo + limb-darkened maria disc.
    let mp = vec2<f32>(uv.x * aspect, uv.y);
    let moon_d = distance(mp, vec2<f32>(1.22, 0.14));
    let halo = (pow(clamp(1.0 - moon_d, 0.0, 1.0), 6.0) * 0.35
      + pow(clamp(1.0 - moon_d * 0.55, 0.0, 1.0), 3.0) * 0.10) * clear;
    rgb += vec3<f32>(0.80, 0.86, 1.0) * halo;
    if (moon_d < 0.045) {
      let limb = sqrt(max(1.0 - pow(moon_d / 0.045, 2.0), 0.0));
      let maria = grain(mp * 90.0);
      let disc = (0.72 + 0.28 * limb) * (0.88 + 0.12 * maria);
      rgb = mix(rgb, vec3<f32>(0.93, 0.95, 1.0) * disc, clear);
    }
    // Cloud shading: dark bodies, warm city-lit bellies.
    if (cloud > 0.001) {
      var cloud_rgb = mix(vec3<f32>(0.016, 0.022, 0.045),
        vec3<f32>(0.30, 0.19, 0.11), clamp(glow * 1.4, 0.0, 1.0));
      cloud_rgb += vec3<f32>(0.05, 0.06, 0.08) * max(cloud_n - 0.5, 0.0);
      rgb = mix(rgb, cloud_rgb, cloud * 0.85);
    }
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
  let authored = clamp(rgb * light, vec3<f32>(0.0), vec3<f32>(1.0));
  if (viewport.mode > 0.5) {
    // HDR scene target: pre-compensate exposure+ACES so the
    // composite pass returns the authored colour. Quad
    // highlights stay below the bloom threshold (honest
    // limit: only mesh emissive/lights bloom now).
    let linear = srgb_decode(authored);
    return vec4<f32>(inverse_aces(linear) / max(viewport.exposure, 0.001),
                     alpha * coverage);
  }
  if (viewport.output_srgb > 0.5) {
    // sRGB target: hardware encodes; output linear.
    return vec4<f32>(srgb_decode(authored), alpha * coverage);
  }
  return vec4<f32>(authored, alpha * coverage);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return fs_main_color(in);
}

// HDR-scene quad MRT: painter-interleaved quads write zero
// normal/velocity and sky linear depth so SSAO never occludes
// them, motion blur never smears them, and volumetrics march
// to the far plane over them (slice B).
struct QuadMrtOut {
  @location(0) color: vec4<f32>,
  @location(1) normal: vec4<f32>,
  @location(2) velocity: vec2<f32>,
  @location(3) linear_depth: f32,
};
@fragment
fn fs_main_mrt(in: VsOut) -> QuadMrtOut {
  var out: QuadMrtOut;
  out.color = fs_main_color(in);
  out.normal = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  out.velocity = vec2<f32>(0.0, 0.0);
  out.linear_depth = 30000.0;
  return out;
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
    /// Previous-frame world transform (velocity buffer, slice
    /// B). None = static object: prev transform is the current
    /// one, so velocity is camera-motion-only (correct for
    /// buildings/road). Dynamic objects (cars) pass last
    /// frame's transform; an object moving WITH the camera
    /// then has ~zero screen velocity and stays sharp under
    /// motion blur while the world smears -- no mask hack.
    pub prev_transform: Option<Mat4>,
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
    /// GPU skinning palettes (increment 2), aligned with
    /// model.skins: joint matrices per skin. Empty = CPU-
    /// posed/static path (vertices already final). When
    /// non-empty, skinned submeshes draw bind-pose vertices
    /// and the vertex shader skins from the palette
    /// (Model::gpu_skin_meshes produces the pair).
    pub skin_palettes: Vec<Vec<Mat4>>,
}

impl<'a> MeshDraw<'a> {
    /// Draw with production defaults (static, untinted, casts
    /// shadow); set fields after construction as needed.
    pub fn new(model: &'a Model, transform: Mat4) -> Self {
        MeshDraw {
            model,
            cache_key: 0,
            transform,
            prev_transform: None,
            wireframe: false,
            tint: [1.0; 4],
            sort_z: 0.0,
            cast_shadow: true,
            paint: [1.0; 3],
            neon: [0.0; 3],
            skin_palettes: Vec::new(),
        }
    }
    pub fn with_prev_transform(mut self, prev: Mat4) -> Self {
        self.prev_transform = Some(prev);
        self
    }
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
    /// Index into Model.skins when skinned (GPU palette).
    skin: Option<usize>,
}

struct GpuModel {
    submeshes: Vec<GpuSubMesh>,
}

/// Frame-time stats (EMA, alpha 0.1): CPU encode/submit time
/// per pass group, measured around command encoding in
/// render_ops. GPU timestamp queries are not wired yet
/// (gpu_ms_ema stays None — the field is the hook; GL/llvmpipe
/// timestamp support is spotty and readback would stall the
/// SHM path). planar_auto_off is slice C's flag: it sets it
/// when its frame-time budget trips; STATUS reports both.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub frames: u64,
    /// Whole render_ops CPU time (prepare + encode + submit;
    /// excludes readback wait on the SHM path).
    pub cpu_submit_ms_ema: f32,
    pub cpu_shadow_ms_ema: f32,
    pub cpu_scene_ms_ema: f32,
    pub cpu_post_ms_ema: f32,
    pub gpu_ms_ema: Option<f32>,
    pub planar_auto_off: bool,
    /// Planar auto-off frame-time EMA (ms, incl. readback
    /// wait on the SHM path); None before the first frame.
    pub planar_ema_ms: Option<f32>,
    pub planar_cooldown_frames: u32,
    /// Adaptive quality state (adaptive.rs): effective
    /// quality actually rendered, sender ceiling, EMA vs
    /// target, seed tier from the adapter type, step counts.
    pub adaptive_enabled: bool,
    pub adaptive_target_ms: f32,
    pub adaptive_ema_ms: Option<f32>,
    pub adaptive_seed_tier: Option<u8>,
    pub effective_quality: crate::light::RenderQuality,
    pub ceiling_quality: crate::light::RenderQuality,
    pub adaptive_steps_down: u64,
    pub adaptive_steps_up: u64,
    pub adaptive_cooldown_frames: u32,
    pub adaptive_last_step: Option<&'static str>,
    /// TAA/DRS state (temporal.rs): history accumulated
    /// this frame, frames since the last history reset,
    /// continuous DRS scale + saturation.
    pub taa_active: bool,
    pub taa_history_valid: bool,
    pub taa_frames_since_reset: u32,
    pub drs_scale: f32,
    pub drs_saturated_low: bool,
    /// Increment 2: clustered lights shaded this frame,
    /// per-cluster overflow drops (declared), spot shadow
    /// atlas slots filled / evictions, probe GI active,
    /// SSR pass ran, GPU-skinned submeshes drawn.
    pub cluster_lights: u32,
    pub cluster_overflow: u32,
    pub spot_shadows_active: u32,
    pub atlas_evictions: u32,
    pub probe_gi_active: bool,
    pub ssr_active: bool,
    pub gpu_skinned_submeshes: u32,
    /// Virtualized frame graph (gpu_virtual.rs, v0.14.0):
    /// cumulative counters mirrored after each
    /// encode_virtualized_frame. Zero until first use.
    pub virtualized_frames: u64,
    pub virtualized_clusters_in_cut: u64,
    pub virtualized_pages_requested: u64,
    pub virtualized_pages_uploaded: u64,
    pub virtualized_vt_feedback_pages: u64,
    pub virtualized_hiz_occluded_cells: u64,
    /// v0.17.0: GPU depth-pyramid generations, Hi-Z source
    /// label, VT atlas format label/reason, BC transcode
    /// counters. Labels empty until first virtualized frame.
    pub virtualized_gpu_pyramid_generations: u64,
    pub virtualized_hiz_source_label: &'static str,
    pub virtualized_atlas_format_label: &'static str,
    pub virtualized_atlas_format_reason: &'static str,
    pub virtualized_transcoded_uploads: u64,
    pub virtualized_compression_saved_bytes: u64,
    /// v0.21.0 draw submission: draws that reached the main
    /// pass vs frustum-culled draws (Underground submitted
    /// every building behind the camera, each with its own
    /// render pass + bind groups).
    pub draws_submitted: u32,
    pub draws_culled: u32,
    pub submeshes_submitted: u32,
    /// Wave 8 ray tracing: hardware path selected for this
    /// device (never true on GF65/llvmpipe/GL or when
    /// SEVYN_RAYTRACING is off) + the named raster-fallback
    /// reason when it is not. Selection is not proof: RT is
    /// unproven until it runs on RTX hardware.
    pub rt_hardware_selected: bool,
    pub rt_fallback_reason: Option<&'static str>,
}

impl FrameStats {
    fn ema(slot: &mut f32, sample_ms: f32, first: bool) {
        if first {
            *slot = sample_ms;
        } else {
            *slot += (sample_ms - *slot) * 0.1;
        }
    }
}

/// Pipelines for one final colour-target format (SHM readback
/// is Rgba8Unorm; a swapchain may be Bgra8Unorm/Srgb). The
/// HDR-scene pipelines (quad_hdr, mesh MRT, bloom chain) have
/// fixed Rgba16Float targets and ride along per format entry.
struct Pipelines {
    /// Quads direct to the final target (quad-only frames +
    /// HUD suffix after composite).
    quad: wgpu::RenderPipeline,
    /// Quads into the HDR scene target (painter interleave).
    quad_hdr: wgpu::RenderPipeline,
    mesh: wgpu::RenderPipeline,
    mesh_double: wgpu::RenderPipeline,
    wire: wgpu::RenderPipeline,
    post_bright: wgpu::RenderPipeline,
    post_down: wgpu::RenderPipeline,
    post_up: wgpu::RenderPipeline,
    post_composite: wgpu::RenderPipeline,
}

/// Persistent TAA history (temporal.rs): resolved HDR +
/// linear depth from the previous frame at render
/// resolution. Recreated (invalidated) on size change;
/// warmup resets on frame-index discontinuity (cut).
struct TaaHistory {
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    width: u32,
    height: u32,
    valid: bool,
    frames_since_reset: u32,
    last_frame_index: Option<u64>,
}

pub struct WgpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    quad_shader: wgpu::ShaderModule,
    mesh_shader: wgpu::ShaderModule,
    shadow_shader: wgpu::ShaderModule,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    // HDR-scene quad viewport (mode 1). Separate buffer+bind
    // group because queue.write_buffer cannot interleave with
    // passes inside one command buffer.
    uniform_hdr: wgpu::Buffer,
    bind_group_hdr: wgpu::BindGroup,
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
    gpu_model_order: Mutex<std::collections::VecDeque<u64>>,
    /// v0.20.0 frame-graph pool: scene/shadow/bloom/output
    /// targets keyed (label,w,h,format,usage) reused across
    /// frames instead of create_texture per frame. Same
    /// queue = sequential use is safe; contents are cleared
    /// or fully overwritten by their passes each frame.
    target_pool: Mutex<
        HashMap<
            (&'static str, u32, u32, wgpu::TextureFormat, u32),
            (wgpu::Texture, wgpu::TextureView),
        >,
    >,
    pub target_pool_hits: std::sync::atomic::AtomicU64,
    pub target_pool_misses: std::sync::atomic::AtomicU64,
    stats: Mutex<FrameStats>,
    /// SSAO + tile-max motion blur (slice B, src/postfx.rs).
    postfx: crate::postfx::PostFx,
    /// Planar reflection + volumetrics (slice C).
    rv: ReflectionVolumetric,
    planar_auto: Mutex<PlanarAutoOff>,
    /// Adaptive quality controller (adaptive.rs), seeded
    /// from the adapter type at construction.
    adaptive: Mutex<AdaptiveQuality>,
    taa_history: Mutex<Option<TaaHistory>>,
    /// Lazily-created virtualized frame graph
    /// (gpu_virtual.rs): VG cluster cull + VT resolve.
    /// Created on first encode_virtualized_frame at the
    /// adaptive seed tier.
    virtualized: Mutex<Option<crate::gpu_virtual::VirtualizedFrameGraph>>,
    /// 1x1 black HDR texture bound as the planar target when
    /// the pass is off (shader gates on lights.misc.w).
    black_hdr_texture: wgpu::TextureView,
    pub info: AdapterInfo,
    /// Last uncaptured wgpu error / device-lost reason
    /// (v0.19.1). Without a handler wgpu panics on
    /// validation/OOM errors — release panic=abort killed
    /// sevyn-gamed mid-frame (GF65 flash-then-dark). The
    /// handler records instead; render calls surface it as
    /// Err so the daemon can fall back to software.
    gpu_error: std::sync::Arc<Mutex<Option<String>>>,
    /// The adapter the device came from (surface capability
    /// checks for direct present).
    pub adapter: wgpu::Adapter,
    /// v0.21.0: one frame at a time through render_ops — the
    /// uniform arenas + target pool are shared scratch, and
    /// the daemon is single-threaded anyway. Serializing
    /// here makes the arena offsets sound.
    frame_lock: Mutex<()>,
    /// v0.21.0 uniform arenas: every mesh/shadow uniform of
    /// a frame packs into ONE buffer at dynamic offsets
    /// (was: a create_buffer + write_buffer + bind group per
    /// submesh per pass — ~10k creations/frame Underground,
    /// the dominant CPU cost on GF65 and llvmpipe alike).
    mesh_arena: Mutex<Option<UniformArena>>,
    shadow_arena: Mutex<Option<UniformArena>>,
    /// Shared identity bone palette (non-skinned draws).
    identity_palette: wgpu::Buffer,
    /// Cached bind groups for GPU-cached models:
    /// (cache_key, submesh, kind 0=mesh 1=shadow). The
    /// uniform content rides the dynamic offset, textures
    /// are the model's own, palette is identity — so the
    /// bind group is frame-invariant. Cleared when its
    /// arena buffer is recreated (grow).
    bind_cache: Mutex<HashMap<(u64, usize, u8), wgpu::BindGroup>>,
    /// v0.21.0: daemon-side frame overhead (parse + world
    /// expansion + SHM publish, previous frame) fed into
    /// the adaptive sample — adaptation was blind to the
    /// dominant Hero cost (cloth re-sim) because it only
    /// saw render_ops time.
    frame_overhead_ms: Mutex<f32>,
    /// Wave 8 ray tracing selection for this device, decided
    /// once at construction (raytrace.rs). Raster fallback
    /// allocates nothing RT and runs no RT pass.
    rt_settings: RtSettings,
    rt_capability: RtCapability,
    rt_path: RtPath,
}

/// One growable uniform buffer packed per frame.
struct UniformArena {
    buffer: wgpu::Buffer,
    capacity: u64,
}

/// Mesh uniform size in bytes (DrawUniforms: 96 f32).
pub const MESH_UNIFORM_BYTES: u64 = 384;
/// Shadow uniform size in bytes (80 = 20 f32).
pub const SHADOW_UNIFORM_BYTES: u64 = 80;

/// Frustum planes from a view-projection matrix
/// (Gribb-Hartmann, wgpu clip space: z in [0, w]).
/// Each plane is normalized (nx, ny, nz, d); a point is
/// inside when dot(n, p) + d >= 0 for every plane.
pub fn frustum_planes(vp: &Mat4) -> [[f32; 4]; 6] {
    let row = |i: usize| [vp[i], vp[4 + i], vp[8 + i], vp[12 + i]];
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    let combine = |a: [f32; 4], b: [f32; 4], sign: f32| {
        let p = [
            a[0] + sign * b[0],
            a[1] + sign * b[1],
            a[2] + sign * b[2],
            a[3] + sign * b[3],
        ];
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-8);
        [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
    };
    [
        combine(r3, r0, 1.0),       // left
        combine(r3, r0, -1.0),      // right
        combine(r3, r1, 1.0),       // bottom
        combine(r3, r1, -1.0),      // top
        combine(r2, [0.0; 4], 1.0), // near (z >= 0)
        combine(r3, r2, -1.0),      // far
    ]
}

/// Bounding-sphere frustum test for one draw: model bounds
/// centre transformed, radius scaled by the largest basis
/// column length. Empty bounds = always visible (never
/// cull what we cannot bound).
pub fn sphere_in_frustum(planes: &[[f32; 4]; 6], model: &Model, transform: &Mat4) -> bool {
    if model.bounds.is_empty() {
        return true;
    }
    let center = mat_transform_point(transform, model.bounds.center());
    let col_len = |c: usize| {
        (transform[c * 4] * transform[c * 4]
            + transform[c * 4 + 1] * transform[c * 4 + 1]
            + transform[c * 4 + 2] * transform[c * 4 + 2])
            .sqrt()
    };
    let radius = model.bounds.radius() * col_len(0).max(col_len(1)).max(col_len(2));
    planes
        .iter()
        .all(|p| p[0] * center[0] + p[1] * center[1] + p[2] * center[2] + p[3] >= -radius)
}

const MESH_SHADER: &str = r#"
// HDR mesh shading (v0.10.0, A+B+C): fs_mesh writes linear
// HDR colour (NO tonemap/exposure/encode -- composite owns
// those, last), world normal + effective roughness, NDC
// velocity (prev-MVP delta, slice B) and Euclidean linear
// view depth (shared SSAO/motion/volumetric input). Height
// fog, clearcoat, wetness roughness, spot shadows and the
// planar reflection sample (slice C) resolve here,
// pre-tonemap.
struct DrawUniforms {
  mvp: mat4x4<f32>,
  model: mat4x4<f32>,
  tint: vec4<f32>,
  base_color: vec4<f32>,
  // x metallic, y roughness, z normal_scale, w alpha_cutoff
  material: vec4<f32>,
  // xyz emissive, w alpha_mode (0 opaque, 1 mask, 2 blend)
  emissive: vec4<f32>,
  // x wireframe, y GPU skinning enabled, z texture mip
  // bias (v0.24.0, negative under TAA/DRS), w unused
  flags: vec4<f32>,
  // rgb instance paint colour, w slot (0 none, 1 paint, 2 neon)
  paint: vec4<f32>,
  // rgb instance neon colour
  neon: vec4<f32>,
  // Previous-frame MVP (prev view-proj * prev model) for the
  // velocity attachment (slice B). Equals mvp when static.
  prev_mvp: mat4x4<f32>,
  // Unjittered current MVP for velocity: mvp carries the
  // TAA sub-pixel jitter, velocity must not (reprojection
  // would inherit the jitter). Equals mvp when TAA is off.
  vel_mvp: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> u: DrawUniforms;
@group(0) @binding(1) var base_tex: texture_2d<f32>;
@group(0) @binding(2) var mr_tex: texture_2d<f32>;
@group(0) @binding(3) var normal_tex: texture_2d<f32>;
@group(0) @binding(4) var emissive_tex: texture_2d<f32>;
@group(0) @binding(5) var samp: sampler;
// Bone palette (increment 2 GPU skinning): joint matrices
// (bone world * inverse bind), identity 1-entry when the
// submesh is unskinned (flags.y = 0, never sampled).
@group(0) @binding(6) var<storage, read> bone_palette: array<mat4x4<f32>>;

struct PointLight { pos_range: vec4<f32>, color_intensity: vec4<f32> };
struct SpotLight {
  pos_range: vec4<f32>,
  color_intensity: vec4<f32>,
  // xyz direction, w cos(outer)
  dir_cos_outer: vec4<f32>,
  // x cos(inner), y shadow layer (-1 = no shadow map), z/w reserved
  cone: vec4<f32>,
};
struct Lights {
  // xyz direction TO light, w intensity (0 = no directional)
  dir_light: vec4<f32>,
  // rgb colour, w shadow enabled
  dir_color: vec4<f32>,
  ambient_sky: vec4<f32>,    // rgb, w intensity
  ambient_ground: vec4<f32>, // rgb, w exposure (composite)
  cam_pos: vec4<f32>,
  shadow_vp: mat4x4<f32>,
  // x point count, y spot count, z/w viewport px
  counts: vec4<f32>,
  // rgb fog colour (linear), w exp2 density per metre at ground
  fog: vec4<f32>,
  // x wetness 0..1, y bloom strength, z time seconds, w reserved
  atmo: vec4<f32>,
  // x fog height falloff /m, y ground_y, z clearcoat amount,
  // w clearcoat roughness
  fog2: vec4<f32>,
  // x frame index, y directional shadow texel (1/size),
  // z spot shadow texel (1/size), w planar strength
  // (0 = planar pass off / planar pass itself, slice C)
  misc: vec4<f32>,
  points: array<PointLight, 12>,
  spots: array<SpotLight, 12>,
  // Spot shadow view-projections, indexed by cone.y atlas slot.
  spot_vps: array<mat4x4<f32>, 8>,
  // Planar reflection projective matrix + params
  // (x max mip, y ground_y, z/w unused; slice C).
  planar_vp: mat4x4<f32>,
  planar_params: vec4<f32>,
  // Shadow atlas rects per spot_vps slot: uv offset xy,
  // uv scale zw (increment 2; shelf-packed, clustered.rs).
  spot_rects: array<vec4<f32>, 8>,
  // Clustered forward (increment 2): x enabled, y tiles_x,
  // z tiles_y, w depth slices.
  cluster_params: vec4<f32>,
  // x near, y far (log depth slicing, clustered.rs mirror).
  cluster_depth: vec4<f32>,
  // xyz camera forward (view depth for cluster slice),
  // w probe GI strength (0 = hemisphere ambient only).
  cam_forward: vec4<f32>,
  // Probe GI grid: origin xyz + dims.x.
  probe_origin: vec4<f32>,
  // inv spacing xyz + dims.y.
  probe_inv_spacing: vec4<f32>,
  // dims.z, rest unused.
  probe_dims: vec4<f32>,
};
struct ClusterLight {
  pos_range: vec4<f32>,
  color_intensity: vec4<f32>,
  // xyz direction (spots), w cos(outer)
  dir_cos_outer: vec4<f32>,
  // x cos(inner), y shadow atlas slot (-1 none), z kind
  // (0 point, 1 spot), w unused
  cone: vec4<f32>,
};
@group(1) @binding(0) var<uniform> lights: Lights;
@group(1) @binding(1) var shadow_map: texture_depth_2d;
@group(1) @binding(2) var shadow_samp: sampler_comparison;
@group(1) @binding(3) var spot_shadow_atlas: texture_depth_2d;
@group(1) @binding(4) var planar_tex: texture_2d<f32>;
@group(1) @binding(5) var planar_samp: sampler;
// Clustered forward storage (increment 2): lights, per-
// cluster (offset,count), flattened light indices. CPU
// assignment in clustered.rs; 1-entry dummies when off.
@group(1) @binding(6) var<storage, read> cluster_lights: array<ClusterLight>;
@group(1) @binding(7) var<storage, read> cluster_offsets: array<vec2<u32>>;
@group(1) @binding(8) var<storage, read> cluster_indices: array<u32>;
// Probe GI irradiance grid (rgb + validity), manual
// validity-weighted trilinear (probe_gi.rs mirror).
@group(1) @binding(9) var<storage, read> probe_grid: array<vec4<f32>>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) world: vec3<f32>,
  @location(3) cur_clip: vec4<f32>,
  @location(4) prev_clip: vec4<f32>,
};

fn skin_transform(position: vec3<f32>, normal: vec3<f32>,
                  joints: vec4<f32>, weights: vec4<f32>)
    -> vec4<f32> {
  // Returns skinned position xyz + packed nothing; normal
  // handled by skin_normal (WGSL has no out params).
  var p = vec3<f32>(0.0);
  let wsum = max(weights.x + weights.y + weights.z + weights.w, 0.0001);
  for (var i = 0; i < 4; i++) {
    let w = weights[i] / wsum;
    if (w <= 0.0) { continue; }
    let m = bone_palette[u32(joints[i] + 0.5)];
    p += (m * vec4<f32>(position, 1.0)).xyz * w;
  }
  return vec4<f32>(p, 1.0);
}
// Inverse-transpose normal transform via the cofactor
// matrix (v0.24.0): columns cross(b,c), cross(c,a),
// cross(a,b) of the model/bone 3x3. Correct under
// non-uniform scale (the old direct 3x3 skewed normals on
// scaled cars/props); the determinant factor is dropped
// because the result is normalized (its sign is carried
// by the cross products, so mirrored transforms flip
// correctly).
fn normal_transform(m: mat4x4<f32>, n: vec3<f32>) -> vec3<f32> {
  let a = m[0].xyz;
  let b = m[1].xyz;
  let c = m[2].xyz;
  let cofactor = mat3x3<f32>(cross(b, c), cross(c, a), cross(a, b));
  return cofactor * n;
}
fn skin_normal(normal: vec3<f32>, joints: vec4<f32>,
               weights: vec4<f32>) -> vec3<f32> {
  var n = vec3<f32>(0.0);
  let wsum = max(weights.x + weights.y + weights.z + weights.w, 0.0001);
  for (var i = 0; i < 4; i++) {
    let w = weights[i] / wsum;
    if (w <= 0.0) { continue; }
    let m = bone_palette[u32(joints[i] + 0.5)];
    n += normal_transform(m, normal) * w;
  }
  return normalize(n);
}

@vertex
fn vs_mesh(
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) joints: vec4<f32>,
  @location(4) joint_weights: vec4<f32>,
) -> VsOut {
  var out: VsOut;
  var pos = position;
  var nrm = normal;
  if (u.flags.y > 0.5) {
    pos = skin_transform(position, normal, joints, joint_weights).xyz;
    nrm = skin_normal(normal, joints, joint_weights);
  }
  out.pos = u.mvp * vec4<f32>(pos, 1.0);
  out.cur_clip = u.vel_mvp * vec4<f32>(pos, 1.0);
  out.prev_clip = u.prev_mvp * vec4<f32>(pos, 1.0);
  let world = u.model * vec4<f32>(pos, 1.0);
  out.world = world.xyz;
  out.normal = normalize(normal_transform(u.model, nrm));
  out.uv = uv;
  return out;
}

// Piecewise sRGB decode (matches composite encode).
fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
  let cc = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  let lo = cc / 12.92;
  let hi = pow((cc + 0.055) / 1.055, vec3<f32>(2.4));
  return select(hi, lo, cc <= vec3<f32>(0.04045));
}
fn inverse_aces(y: vec3<f32>) -> vec3<f32> {
  let yy = clamp(y, vec3<f32>(0.0), vec3<f32>(0.995));
  let a = 2.43 * yy - 2.51;
  let b = 0.59 * yy - 0.03;
  let c = 0.14 * yy;
  let disc = sqrt(max(b * b - 4.0 * a * c, vec3<f32>(0.0)));
  return (-b - disc) / (2.0 * a);
}
fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
  return a2 / max(3.14159265 * d * d, 1e-7);
}
// Height-correlated Smith visibility (leap A, replaces
// the separable Schlick-GGX product): masking and
// shadowing correlate through the microfacet height, so
// rough grazing specular keeps the energy the separable
// term leaked. V already includes 1/(4*NdotL*NdotV), so
// specular = D * V * F. Mirror: pbr::visibility_smith.
fn visibility_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let ggx_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
  let ggx_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
  return 0.5 / max(ggx_v + ggx_l, 1e-5);
}
fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}
// Lagarde roughness-aware fresnel for image-based terms
// (leap A): grazing reflectance caps at (1 - roughness)
// instead of 1, so rough asphalt/concrete no longer
// mirrors at grazing angles. Mirror: pbr::fresnel_roughness.
fn fresnel_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
  let f90 = max(vec3<f32>(1.0 - roughness), f0);
  return f0 + (f90 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}
// Energy-calibrated Burley diffuse (leap A, replaces
// Lambert): rough surfaces retro-reflect at grazing --
// asphalt toward headlights, tires, cloth -- instead of
// the flat Lambert falloff that read as matte plastic.
// FD90 coefficient 1.2, not Disney's 2.0: 2.0 integrates
// to directional albedo ~1.38 at roughness 1 / grazing
// view; 1.2 keeps every integrated configuration
// <= ~1.09 (pbr.rs tests). Mirror: pbr::burley_diffuse.
fn burley_diffuse(n_dot_v: f32, n_dot_l: f32, v_dot_h: f32,
                  roughness: f32) -> f32 {
  let fd90 = 0.5 + 1.2 * roughness * v_dot_h * v_dot_h;
  let light = 1.0 + (fd90 - 1.0) * pow(1.0 - clamp(n_dot_l, 0.0, 1.0), 5.0);
  let view = 1.0 + (fd90 - 1.0) * pow(1.0 - clamp(n_dot_v, 0.0, 1.0), 5.0);
  return light * view;
}
// Multiscatter energy compensation (leap A): single-
// scatter GGX integrates to ~0.31 for a white metal at
// roughness 1 / normal view -- rough metal and paint
// read dead black. This calibrated multiplier restores
// part of the multiscattered energy, scaled by F0
// (metals gain, dielectrics barely move) and faded at
// grazing view where single scatter already returns
// most energy. Deliberately conservative (compensated
// directional albedo <= ~1.07 integrated, pbr.rs tests):
// the analytic 1 + F0*(1/Ess - 1) form overshoots
// rough metal by 20-50% with the Karis DFG fit.
// Mirror: pbr::energy_compensation.
fn energy_compensation(f0: vec3<f32>, roughness: f32, n_dot_v: f32) -> vec3<f32> {
  let t = max((roughness - 0.35) / 0.65, 0.0);
  let k = 0.9 * t * t * (0.35 + 0.65 * clamp(n_dot_v, 0.0, 1.0));
  return vec3<f32>(1.0) + f0 * k;
}
// Karis/Lazarov analytic split-sum DFG (leap A): env
// specular weight = F0 * scale + bias, replacing the
// ad-hoc fresnel * (1-roughness)^2 weight that starved
// rough-metal env reflection and over-brightened smooth
// dielectrics at grazing. Mirror: pbr::env_brdf_approx.
fn env_brdf_approx(roughness: f32, n_dot_v: f32) -> vec2<f32> {
  let r = vec4<f32>(-1.0, -0.0275, -0.572, 0.022) * roughness
    + vec4<f32>(1.0, 0.0425, 1.04, -0.04);
  let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
  return vec2<f32>(-1.04 * a004 + r.z, 1.04 * a004 + r.w);
}

// One light's PBR contribution incl. the clearcoat lobe.
// l = direction TO the light, radiance already includes
// colour * intensity * attenuation * shadow. Clearcoat is a
// proper dielectric GGX layer (F0 0.04) over the base: its
// fresnel attenuates the base term (energy conservation) and
// adds its own specular. cc_amount 0 = no coat (non-paint
// materials, or sender turned it off).
fn pbr_light(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>,
             albedo: vec3<f32>, metallic: f32, roughness: f32,
             cc_amount: f32, cc_roughness: f32,
             spec_comp: vec3<f32>) -> vec3<f32> {
  let h = normalize(l + v);
  let n_dot_l = max(dot(n, l), 0.0);
  if (n_dot_l <= 0.0) { return vec3<f32>(0.0); }
  let n_dot_v = max(dot(n, v), 0.001);
  let n_dot_h = max(dot(n, h), 0.0);
  let v_dot_h = max(dot(v, h), 0.0);
  let f0 = mix(vec3<f32>(0.04), albedo, metallic);
  let d = distribution_ggx(n_dot_h, roughness);
  let vis = visibility_smith(n_dot_v, n_dot_l, roughness);
  let f = fresnel_schlick(v_dot_h, f0);
  let spec = spec_comp * d * vis * f;
  let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
  let diffuse = kd * albedo / 3.14159265
    * burley_diffuse(n_dot_v, n_dot_l, v_dot_h, roughness);
  var base = (diffuse + spec) * radiance * n_dot_l;
  if (cc_amount > 0.001) {
    let cc_d = distribution_ggx(n_dot_h, cc_roughness);
    let cc_vis = visibility_smith(n_dot_v, n_dot_l, cc_roughness);
    let cc_f = fresnel_schlick(v_dot_h, vec3<f32>(0.04));
    let cc_spec = cc_d * cc_vis * cc_f;
    base = base * (vec3<f32>(1.0) - cc_f * cc_amount)
      + cc_spec * cc_amount * radiance * n_dot_l;
  }
  return base;
}

fn attenuation(distance: f32, range: f32) -> f32 {
  // v0.20.0 near-field cap: a headlight 0.3 m from asphalt
  // was 11x its rated intensity (inverse-square singularity)
  // — the blown-out white pool on the GF65. Floor the
  // denominator at 0.64 (0.8 m) so close surfaces saturate
  // at ~1.56x instead of exploding. Mirror: light.rs.
  var a = 1.0 / max(distance * distance, 0.64);
  if (range > 0.0) {
    let f = clamp(1.0 - pow(distance / range, 4.0), 0.0, 1.0);
    a *= f * f;
  }
  return a;
}

// Rotated Poisson-disk PCF taps (v0.24.0, replaces the
// axis-aligned 5x5/3x3 grids whose regular pattern banded
// on grazing ground): 12 taps in a unit disk, rotated per
// pixel by an interleaved-gradient-noise angle so the
// pattern decorrelates spatially and TAA averages it out.
fn poisson_tap(i: i32) -> vec2<f32> {
  switch (i) {
    case 0: { return vec2<f32>(-0.94, -0.40); }
    case 1: { return vec2<f32>(0.94, 0.40); }
    case 2: { return vec2<f32>(-0.09, -0.93); }
    case 3: { return vec2<f32>(0.09, 0.93); }
    case 4: { return vec2<f32>(-0.71, 0.71); }
    case 5: { return vec2<f32>(0.71, -0.71); }
    case 6: { return vec2<f32>(-0.45, 0.05); }
    case 7: { return vec2<f32>(0.45, -0.05); }
    case 8: { return vec2<f32>(0.02, -0.45); }
    case 9: { return vec2<f32>(-0.02, 0.45); }
    case 10: { return vec2<f32>(-0.30, -0.30); }
    default: { return vec2<f32>(0.30, 0.30); }
  }
}
fn ign(p: vec2<f32>) -> f32 {
  // Interleaved gradient noise (Jimenez): cheap, well
  // distributed per-pixel hash for rotation/dither.
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}
fn pcf_rotation(frag: vec2<f32>) -> mat2x2<f32> {
  let ang = ign(frag) * 6.2831853;
  let c = cos(ang);
  let sn = sin(ang);
  return mat2x2<f32>(vec2<f32>(c, sn), vec2<f32>(-sn, c));
}

// Directional shadow: rotated Poisson PCF, normal-offset
// sample position (v0.24.0 — offsets along the surface
// normal by slope-scaled texels, killing grazing acne
// without the peter-panning a large depth bias causes),
// cascade edge fade to lit (no hard shadow cliff where
// the player-following cascade ends).
fn shadow_factor(world: vec3<f32>, n: vec3<f32>, l: vec3<f32>,
                 frag: vec2<f32>) -> f32 {
  if (lights.dir_color.w < 0.5) { return 1.0; }
  let n_dot_l = clamp(dot(n, l), 0.0, 1.0);
  let offset_world = world + n * (0.02 + 0.06 * (1.0 - n_dot_l));
  let clip = lights.shadow_vp * vec4<f32>(offset_world, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
    return 1.0; // outside the cascade: lit (labeled limit)
  }
  let bias = max(0.0015 * (1.0 - n_dot_l), 0.0003);
  let depth = ndc.z - bias;
  // Disk radius ~3 texels (old 5x5 span), rotated per pixel.
  let radius = lights.misc.y * 3.0;
  let rot = pcf_rotation(frag);
  var sum = 0.0;
  for (var i = 0; i < 12; i++) {
    sum += textureSampleCompare(
      shadow_map, shadow_samp,
      uv + rot * poisson_tap(i) * radius, depth);
  }
  let pcf = sum / 12.0;
  // Fade to lit at the cascade border (uv edge + far z).
  let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
  let fade = smoothstep(0.0, 0.08, edge) * (1.0 - smoothstep(0.92, 1.0, ndc.z));
  return mix(1.0, pcf, fade);
}

// Spot shadow: perspective map from the lamp, 3x3 PCF,
// normal-offset + slope bias against acne on the ground
// under the lamp. layer < 0 = this spot has no map.
fn spot_shadow_factor(slot: f32, world: vec3<f32>, n: vec3<f32>, l: vec3<f32>,
                      frag: vec2<f32>) -> f32 {
  if (slot < -0.5) { return 1.0; }
  let idx = i32(slot + 0.5);
  let offset_world = world + n * 0.03;
  let clip = lights.spot_vps[idx] * vec4<f32>(offset_world, 1.0);
  if (clip.w <= 0.0) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0
      || ndc.z < 0.0 || ndc.z > 1.0) {
    return 1.0; // outside the cone map: lit
  }
  // Atlas rect transform (increment 2). PCF taps clamp to
  // the rect so neighbouring maps never bleed in.
  let rect = lights.spot_rects[idx];
  let bias = max(0.002 * (1.0 - dot(n, l)), 0.0005);
  let depth = ndc.z - bias;
  let texel = lights.misc.z; // 1 / atlas size
  // Rotated Poisson PCF (v0.24.0), disk radius ~2 atlas
  // texels; taps clamp to the rect so neighbouring maps
  // never bleed in.
  let rot = pcf_rotation(frag);
  var sum = 0.0;
  for (var i = 0; i < 12; i++) {
    let tap = clamp(local_uv + rot * poisson_tap(i) * texel * 2.0
                      / max(rect.zw, vec2<f32>(0.0001)),
                    vec2<f32>(0.0), vec2<f32>(1.0));
    sum += textureSampleCompare(
      spot_shadow_atlas, shadow_samp,
      rect.xy + tap * rect.zw, depth);
  }
  return sum / 12.0;
}

// Probe GI sample (probe_gi.rs mirror): validity-weighted
// trilinear, coverage fade outside the grid, declared
// fallback (hemisphere) where probes do not cover.
fn sample_probes(world: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let dims = vec3<f32>(lights.probe_origin.w, lights.probe_inv_spacing.w,
                        lights.probe_dims.x);
  let local = (world - lights.probe_origin.xyz) * lights.probe_inv_spacing.xyz;
  let max_idx = dims - vec3<f32>(1.0);
  let outside = max(-local, vec3<f32>(0.0)) + max(local - max_idx, vec3<f32>(0.0));
  let fade = 1.0 - smoothstep(0.0, 1.0, length(outside));
  if (fade <= 0.0) { return fallback; }
  let clamped = clamp(local, vec3<f32>(0.0), max_idx);
  let base = vec3<i32>(floor(clamped));
  let frac = clamped - vec3<f32>(base);
  var weighted = vec3<f32>(0.0);
  var total = 0.0;
  for (var dz = 0; dz < 2; dz++) {
    for (var dy = 0; dy < 2; dy++) {
      for (var dx = 0; dx < 2; dx++) {
        let w = mix(1.0 - frac.x, frac.x, f32(dx))
              * mix(1.0 - frac.y, frac.y, f32(dy))
              * mix(1.0 - frac.z, frac.z, f32(dz));
        let coord = min(base + vec3<i32>(dx, dy, dz), vec3<i32>(max_idx));
        let idx = (coord.z * i32(dims.y) + coord.y) * i32(dims.x) + coord.x;
        let probe = probe_grid[idx];
        let weight = w * clamp(probe.w, 0.0, 1.0);
        weighted += probe.rgb * weight;
        total += weight;
      }
    }
  }
  if (total < 0.0001) { return fallback; }
  let coverage = clamp(total, 0.0, 1.0) * fade;
  return mix(fallback, weighted / total, coverage);
}

fn hash2(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

// Procedural micro-detail (leap A): world-space value
// noise so untextured / low-frequency surfaces (asphalt,
// concrete, walls, tires) stop reading as flat CG
// planes -- the single biggest "70s" tell after the
// BRDF. Integer hash (no sin-hash banding, cheap on
// integrated GPUs); two octaves in fs_mesh via
// derivative bump mapping (Mikkelsen surface gradient:
// one height evaluation, screen-space derivatives give
// the perturbation, no extra taps). Faded by distance
// and by screen footprint so it never sparkles at range
// (specular AA then widens roughness by its variance).
fn hash13(p: vec3<i32>) -> f32 {
  var n = u32(p.x) * 374761393u + u32(p.y) * 668265263u
    + u32(p.z) * 1274126177u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  return f32(n ^ (n >> 16u)) * (1.0 / 4294967295.0);
}
fn value_noise3(p: vec3<f32>) -> f32 {
  let cell = vec3<i32>(floor(p));
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let c000 = hash13(cell);
  let c100 = hash13(cell + vec3<i32>(1, 0, 0));
  let c010 = hash13(cell + vec3<i32>(0, 1, 0));
  let c110 = hash13(cell + vec3<i32>(1, 1, 0));
  let c001 = hash13(cell + vec3<i32>(0, 0, 1));
  let c101 = hash13(cell + vec3<i32>(1, 0, 1));
  let c011 = hash13(cell + vec3<i32>(0, 1, 1));
  let c111 = hash13(cell + vec3<i32>(1, 1, 1));
  return mix(mix(mix(c000, c100, u.x), mix(c010, c110, u.x), u.y),
             mix(mix(c001, c101, u.x), mix(c011, c111, u.x), u.y), u.z);
}
// Detail height: coarse octave ~17 cm features (aggregate,
// panel wear) + fine octave ~4 cm (grain). Returns
// (height, coarse) -- coarse also drives roughness and
// albedo variation so the three stay correlated (worn
// patches are rougher and lighter, crevices darker).
fn detail_height(world: vec3<f32>) -> vec2<f32> {
  // Wave 6: frequencies halved (6/24 -> 3/11 per metre). The
  // old field read as gravel/sparkle on wet asphalt at chase
  // distance; real aggregate is sub-centimetre and belongs in
  // the texture, not a world-space bump at 4 cm wavelength.
  let coarse = value_noise3(world * 3.0);
  let fine = value_noise3(world * 11.0 + vec3<f32>(17.3, 9.1, 4.7));
  return vec2<f32>(coarse * 0.72 + fine * 0.28, coarse);
}

// Procedural night environment: dark zenith, neon-lit horizon
// band with azimuth striping (signs/windows across the street).
// Reflected by paint, glass and wet asphalt — the cheap env
// probe that makes clearcoat read at night.
fn env_color(dir: vec3<f32>) -> vec3<f32> {
  // Wave 6 env probe: smooth azimuth blend (the old floor-hash
  // stripes reflected as hard pink/cyan bands on every car and
  // puddle regardless of where the signs actually were) plus a
  // fine window-light speckle in the horizon band. Local colour
  // comes from the probe-GI tint applied by the caller, which
  // is baked from the scene's real lights.
  let horizon = 1.0 - smoothstep(0.0, 0.55, abs(dir.y));
  let az = atan2(dir.z, dir.x);
  let a1 = value_noise3(vec3<f32>(cos(az) * 2.2 + 7.0, sin(az) * 2.2, 3.0));
  let a2 = value_noise3(vec3<f32>(cos(az) * 5.0, sin(az) * 5.0 + 11.0, 8.0));
  var neon = mix(vec3<f32>(0.10, 0.20, 0.42), vec3<f32>(0.10, 0.52, 0.66),
                 smoothstep(0.35, 0.75, a1));
  neon = mix(neon, vec3<f32>(0.62, 0.20, 0.42),
             smoothstep(0.62, 0.88, a2) * 0.75);
  neon = mix(neon, vec3<f32>(0.66, 0.42, 0.16),
             smoothstep(0.70, 0.92, a1 * a2 * 1.8) * 0.6);
  // Lit-window speckle: small warm points in the band, the
  // thing a real street reflection is mostly made of.
  let win = hash2(vec2<f32>(floor((az + 3.14159) * 90.0),
                            floor(dir.y * 60.0)));
  let win_band = smoothstep(0.02, 0.10, dir.y)
    * (1.0 - smoothstep(0.18, 0.42, dir.y));
  neon += vec3<f32>(0.85, 0.62, 0.34)
    * step(0.93, win) * win_band * 0.55;
  let zenith = vec3<f32>(0.022, 0.036, 0.085);
  let ground = vec3<f32>(0.030, 0.032, 0.045);
  var col = mix(ground, zenith, smoothstep(-0.25, 0.6, dir.y));
  col += neon * horizon * 0.85;
  return col;
}

// Wet-road specular streak: elongated highlight toward the
// viewer on up-facing, low-roughness (puddle-mask) areas.
// radiance is the light's colour*intensity*attenuation*shadow.
fn wet_streak(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>,
              roughness: f32, world: vec3<f32>) -> vec3<f32> {
  let wet = lights.atmo.x;
  if (wet <= 0.01) { return vec3<f32>(0.0); }
  let up = smoothstep(0.55, 0.92, n.y);
  if (up <= 0.0) { return vec3<f32>(0.0); }
  let puddle = smoothstep(0.55, 0.10, roughness);
  // Rain-rippled micro-normal jitter breaks the streak
  // up. Smooth value noise (leap A) replaces the old
  // per-cell floor-hash, whose blocky squares sparkled
  // as the camera moved; the ripple field drifts with
  // time so puddles shimmer instead of sitting static.
  let ripple = vec2<f32>(
    value_noise3(vec3<f32>(world.xz * 9.0, lights.atmo.z * 0.9)),
    value_noise3(vec3<f32>(world.zx * 9.0 + 31.7, lights.atmo.z * 0.9 + 7.3)));
  let nn = normalize(n + vec3<f32>((ripple.x - 0.5) * 0.09, 0.0,
                                   (ripple.y - 0.5) * 0.09));
  let r = reflect(-l, nn);
  // Anisotropic-feeling streak: puddle areas keep the
  // tight core, merely-damp asphalt spreads wider.
  let spec = pow(max(dot(r, v), 0.0), mix(16.0, 72.0, puddle));
  let sheen = pow(max(dot(r, v), 0.0), 5.0) * 0.28;
  return radiance * (spec * 2.0 + sheen) * wet * up * (0.35 + 0.65 * puddle);
}

// Height fog: density falls exp(-falloff * height above
// ground_y), integrated analytically along the view ray.
// Falloff 0 = the old flat exp2 exactly; density keeps its
// ground-level meaning. Mirror: SceneLights::fog_factor_height.
fn height_fog_factor(world: vec3<f32>) -> f32 {
  if (lights.fog.w <= 0.0) { return 0.0; }
  let dist = length(lights.cam_pos.xyz - world);
  let k = lights.fog2.x;
  if (k <= 0.0) {
    let d = lights.fog.w * dist;
    return clamp(1.0 - exp(-d * d), 0.0, 1.0);
  }
  let hc = max(lights.cam_pos.y - lights.fog2.y, 0.0);
  let hf = max(world.y - lights.fog2.y, 0.0);
  let x = k * (hf - hc);
  var integrated: f32;
  if (abs(x) < 0.01) {
    integrated = lights.fog.w * dist * exp(-k * (hc + hf) * 0.5)
      * (1.0 + x * x / 24.0);
  } else {
    integrated = lights.fog.w * dist * (exp(-k * hc) - exp(-k * hf)) / x;
  }
  return clamp(1.0 - exp(-integrated * integrated), 0.0, 1.0);
}

struct FsOut {
  // Linear HDR colour (alpha for blend submeshes).
  @location(0) color: vec4<f32>,
  // World normal xyz + effective roughness w (SSAO input;
  // sky/quad clear is (0,0,0,1)).
  @location(1) normal_rough: vec4<f32>,
  // NDC velocity delta current-prev (motion-blur input).
  @location(2) velocity: vec2<f32>,
  // Euclidean view distance in metres (shared linear-depth
  // attachment: SSAO + motion blur + volumetrics; sky and
  // quads clear/write 30000).
  @location(3) linear_depth: f32,
};

// Mirrors mesh::velocity_ndc exactly.
fn velocity_ndc(cur: vec4<f32>, prev: vec4<f32>) -> vec2<f32> {
  if (cur.w <= 0.000001 || prev.w <= 0.000001) {
    return vec2<f32>(0.0, 0.0);
  }
  return cur.xy / cur.w - prev.xy / prev.w;
}

@fragment
fn fs_mesh(in: VsOut, @builtin(front_facing) front_facing: bool) -> FsOut {
  var out: FsOut;
  out.velocity = velocity_ndc(in.cur_clip, in.prev_clip);
  out.linear_depth = length(lights.cam_pos.xyz - in.world);
  if (u.flags.x > 0.5) {
    // Wireframe debug: authored tint preserved through
    // composite like quads.
    out.color = vec4<f32>(
      inverse_aces(srgb_to_linear(u.tint.rgb))
        / max(lights.ambient_ground.w, 0.001), 1.0);
    out.normal_rough = vec4<f32>(normalize(in.normal), 1.0);
    return out;
  }
  let base = textureSampleBias(base_tex, samp, in.uv, u.flags.z);
  let alpha = base.a * u.base_color.a * u.tint.a;
  if (u.emissive.w > 0.5 && u.emissive.w < 1.5 && alpha < u.material.w) {
    discard; // alpha MASK
  }
  var albedo = srgb_to_linear(base.rgb * u.base_color.rgb * u.tint.rgb);
  let is_paint = u.paint.w > 0.5 && u.paint.w < 1.5;
  if (is_paint) {
    // Paint slot: instance colour is the albedo (texture still
    // modulates for panel detail authored into the base map).
    albedo = srgb_to_linear(base.rgb * u.paint.rgb);
  }
  let mr = textureSampleBias(mr_tex, samp, in.uv, u.flags.z);
  var dry_roughness = clamp(u.material.y * mr.g, 0.04, 1.0);
  let metallic = clamp(u.material.x * mr.b, 0.0, 1.0);

  // Geometric normal (pre normal-map/detail): wetness,
  // horizon occlusion and clearcoat ride this, not the
  // perturbed shading normal.
  var geo_n = normalize(in.normal);
  // Double-sided materials (v0.24.0): back faces shade with
  // the flipped normal — without this, sign/glass/foliage
  // backs lit as if facing away (black or wrong-side sun).
  if (!front_facing) { geo_n = -geo_n; }

  // Procedural micro-detail (leap A): correlated albedo /
  // roughness variation + derivative-bump normal detail
  // (applied after the normal map below). Paint and neon
  // slots stay smooth; glossy surfaces (glass, polished
  // metal) get almost none via the roughness gate.
  // Height + derivatives are evaluated unconditionally
  // (derivatives in non-uniform control flow are
  // undefined on some GL drivers); the strength fades
  // the effect out by distance and screen footprint.
  let detail = detail_height(in.world);
  let detail_dh = vec2<f32>(dpdx(detail.x), dpdy(detail.x));
  let footprint = max(length(dpdx(in.world)), length(dpdy(in.world)));
  var detail_strength = smoothstep(0.08, 0.45, dry_roughness)
    * (1.0 - smoothstep(0.03, 0.12, footprint))
    * (1.0 - smoothstep(30.0, 70.0, out.linear_depth));
  if (is_paint || u.paint.w > 1.5) { detail_strength = 0.0; }
  albedo *= mix(1.0, 0.90 + 0.20 * detail.y,
                detail_strength * 0.7 * (1.0 - metallic));
  dry_roughness = clamp(
    dry_roughness * mix(1.0, 0.80 + 0.45 * detail.y, detail_strength),
    0.04, 1.0);

  // Wet darkening (leap A): water fills surface pores and
  // kills diffuse scatter, so wet asphalt/concrete goes
  // markedly darker while its specular streaks pop --
  // previously wetness only lowered roughness, leaving a
  // bright grey road with highlights on top. Dielectrics
  // only; paint already reads wet via clearcoat.
  let wet_amount = lights.atmo.x
    * mix(0.35, 1.0, smoothstep(0.2, 0.85, geo_n.y));
  if (!is_paint) {
    albedo *= mix(1.0, 0.60, wet_amount * (1.0 - metallic));
  }

  // Normal mapping with derivative TBN (no tangent attribute).
  var n = geo_n;
  let n_tex = textureSampleBias(normal_tex, samp, in.uv, u.flags.z).xyz * 2.0 - 1.0;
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
  // Derivative bump mapping (leap A, Mikkelsen surface
  // gradient): perturb the shading normal by the detail
  // height gradient. Slope is clamped so silhouettes
  // (where the world-space footprint degenerates) cannot
  // spike; specular AA below then widens roughness by
  // the resulting normal variance, anti-sparkling it.
  if (detail_strength > 0.001) {
    let sigma_x = dpdx(in.world);
    let sigma_y = dpdy(in.world);
    let det = dot(sigma_x, cross(n, sigma_y));
    if (abs(det) > 1e-9) {
      let grad = detail_dh.x * cross(n, sigma_y)
        + detail_dh.y * cross(sigma_x, n);
      var slope = grad / abs(det) * sign(det);
      let slope_len = length(slope);
      if (slope_len > 1.5) { slope *= 1.5 / slope_len; }
      n = normalize(n - slope * (0.13 * detail_strength));
    }
  }
  // Specular AA (v0.24.0): widen roughness by the screen-
  // space normal variance (Toksvig/Kaplanyan) so sub-pixel
  // normal detail (grilles, foliage, distant paint) stops
  // sparkling under TAA jitter instead of aliasing.
  {
    let dn_dx = dpdx(n);
    let dn_dy = dpdy(n);
    let variance = 0.5 * (dot(dn_dx, dn_dx) + dot(dn_dy, dn_dy));
    let alpha = dry_roughness * dry_roughness;
    let widened = sqrt(clamp(alpha * alpha + min(2.0 * variance, 0.04), 0.0, 1.0));
    dry_roughness = clamp(sqrt(widened), 0.04, 1.0);
  }
  // Wetness roughness lerp: puddle-mask areas (low MR
  // roughness) fall to ~0.05 when wet; plain asphalt keeps
  // ~60% of its dry roughness (0.85 dry -> ~0.51 wet, and
  // stays 0.85 where the map says so when wetness is 0).
  // Up-facing surfaces wet fully, walls partially.
  let puddle = smoothstep(0.55, 0.10, dry_roughness);
  let wet_target = mix(dry_roughness * 0.6, 0.05, puddle);
  // wet_amount computed above from the geometric normal
  // (leap A: stable under normal/detail perturbation).
  let roughness = clamp(mix(dry_roughness, wet_target, wet_amount), 0.04, 1.0);

  let v = normalize(lights.cam_pos.xyz - in.world);
  // Clearcoat rides the paint slot (material opt-in); the
  // scene amount/roughness uniforms control the lobe.
  let cc_amount = select(0.0, lights.fog2.z, is_paint);
  let cc_roughness = clamp(lights.fog2.w, 0.01, 1.0);
  // Multiscatter compensation depends only on F0 /
  // roughness / NdotV: compute once, share across lights.
  let f0_base = mix(vec3<f32>(0.04), albedo, metallic);
  let spec_comp = energy_compensation(
    f0_base, roughness, max(dot(n, v), 0.0));
  var color = vec3<f32>(0.0);

  // Directional sun/moon + shadow.
  if (lights.dir_light.w > 0.0) {
    let l = normalize(lights.dir_light.xyz);
    let shadow = shadow_factor(in.world, n, l, in.pos.xy);
    color += pbr_light(n, v, l,
      lights.dir_color.rgb * lights.dir_light.w * shadow,
      albedo, metallic, roughness, cc_amount, cc_roughness,
      spec_comp);
  }
  if (lights.cluster_params.x > 0.5) {
    // Clustered forward (increment 2): this pixel shades
    // only its frustum cluster's light list (CPU assignment,
    // clustered.rs). Tile from frag coord, log depth slice
    // from view depth — exact mirror of ClusterGrid.
    let tiles = vec2<f32>(lights.cluster_params.y, lights.cluster_params.z);
    let tile = clamp(vec2<u32>(in.pos.xy / lights.counts.zw * tiles),
                     vec2<u32>(0u), vec2<u32>(tiles) - vec2<u32>(1u));
    let view_depth = max(dot(in.world - lights.cam_pos.xyz,
                             lights.cam_forward.xyz), 0.0);
    let near = lights.cluster_depth.x;
    let far = lights.cluster_depth.y;
    let slices = u32(lights.cluster_params.w + 0.5);
    var slice = 0u;
    if (view_depth > near) {
      let t = log(view_depth / near) / log(far / near);
      slice = min(u32(t * f32(slices)), slices - 1u);
    }
    let cluster_idx = (slice * u32(tiles.y) + tile.y) * u32(tiles.x) + tile.x;
    let offset_count = cluster_offsets[cluster_idx];
    for (var i = 0u; i < offset_count.y; i++) {
      let light = cluster_lights[cluster_indices[offset_count.x + i]];
      let to_light = light.pos_range.xyz - in.world;
      let distance = length(to_light);
      let l = to_light / max(distance, 0.0001);
      var cone = 1.0;
      var shadow = 1.0;
      if (light.cone.z > 0.5) {
        let cos_angle = dot(-l, normalize(light.dir_cos_outer.xyz));
        let cos_outer = light.dir_cos_outer.w;
        let cos_inner = light.cone.x;
        if (cos_inner > cos_outer) {
          let t = clamp((cos_angle - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
        cone = t * t * (3.0 - 2.0 * t); // smoothstep edge (v0.20.0)
        } else if (cos_angle >= cos_outer) {
          cone = 1.0;
        } else {
          cone = 0.0;
        }
        shadow = spot_shadow_factor(light.cone.y, in.world, n, l, in.pos.xy);
      }
      let radiance = light.color_intensity.rgb * light.color_intensity.w
        * attenuation(distance, light.pos_range.w) * cone * shadow;
      color += pbr_light(n, v, l, radiance, albedo, metallic, roughness,
                         cc_amount, cc_roughness, spec_comp);
      color += wet_streak(n, v, l, radiance, roughness, in.world);
    }
  } else {
  // Point lights (no cube shadows yet — honest limit).
  let point_count = i32(lights.counts.x + 0.5);
  for (var i = 0; i < 12; i++) {
    if (i >= point_count) { break; }
    let light = lights.points[i];
    let to_light = light.pos_range.xyz - in.world;
    let distance = length(to_light);
    let l = to_light / max(distance, 0.0001);
    let radiance = light.color_intensity.rgb * light.color_intensity.w
      * attenuation(distance, light.pos_range.w);
    color += pbr_light(n, v, l, radiance, albedo, metallic, roughness,
                       cc_amount, cc_roughness, spec_comp);
    color += wet_streak(n, v, l, radiance, roughness, in.world);
  }
  // Spot lights (+ real shadow maps where assigned).
  let spot_count = i32(lights.counts.y + 0.5);
  for (var i = 0; i < 12; i++) {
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
      let t = clamp((cos_angle - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
        cone = t * t * (3.0 - 2.0 * t); // smoothstep edge (v0.20.0)
    } else if (cos_angle >= cos_outer) {
      cone = 1.0;
    }
    let shadow = spot_shadow_factor(light.cone.y, in.world, n, l, in.pos.xy);
    let radiance = light.color_intensity.rgb * light.color_intensity.w
      * attenuation(distance, light.pos_range.w) * cone * shadow;
    color += pbr_light(n, v, l, radiance, albedo, metallic, roughness,
                       cc_amount, cc_roughness, spec_comp);
    color += wet_streak(n, v, l, radiance, roughness, in.world);
  }
  }
  // Ambient: probe GI irradiance when enabled (increment
  // 2), hemisphere as the declared fallback/coverage fade.
  let hemi = mix(lights.ambient_ground.rgb, lights.ambient_sky.rgb,
                 geo_n.y * 0.5 + 0.5);
  var irradiance = hemi * lights.ambient_sky.w;
  if (lights.cam_forward.w > 0.001) {
    irradiance = mix(irradiance,
                     sample_probes(in.world, irradiance),
                     clamp(lights.cam_forward.w, 0.0, 1.0));
  }
  // Ambient diffuse (leap A): metals have no diffuse lobe
  // (the old (1 - metallic*0.6) left 40% diffuse on pure
  // metal, washing it milky), and the diffuse share is
  // attenuated by the roughness-aware fresnel so energy
  // moves to the env specular lobe at grazing instead of
  // being counted in both.
  let n_dot_v = max(dot(n, v), 0.0);
  let fresnel = fresnel_roughness(n_dot_v, f0_base, roughness);
  color += albedo * irradiance * (1.0 - metallic)
    * (vec3<f32>(1.0) - fresnel);
  // Emissive (HDR values preserved for bloom: neon slot and
  // emissive factors above 1 stay above 1 here).
  let emissive_texel = textureSampleBias(emissive_tex, samp, in.uv, u.flags.z).rgb;
  if (u.paint.w > 1.5) {
    // Neon slot: instance colour glows (texture modulates).
    // v0.27.0: the material emissive factor multiplies too —
    // it was silently ignored, so authored neon intensity
    // (arch/shard/wall 1.35, glow cone ~1.0 warm) never
    // reached the frame. Instance colour x 2.2 is unchanged.
    color += srgb_to_linear(emissive_texel) * u.neon.rgb
      * u.emissive.xyz * 2.2;
  } else {
    color += srgb_to_linear(emissive_texel) * u.emissive.xyz;
  }

  // Planar reflection sample (slice C): up-facing wet
  // surfaces blend the mirrored-scene HDR target by puddle
  // mask x wetness x fresnel, mip level by roughness
  // (roughness-blurred). Projective coords from world pos.
  // lights.misc.w is the strength (0 in the planar pass
  // itself -- no recursion -- and when the pass is off).
  var planar_weight = 0.0;
  var planar_color = vec3<f32>(0.0);
  if (lights.misc.w > 0.001 && lights.atmo.x > 0.01) {
    let up = smoothstep(0.55, 0.92, n.y);
    let puddle_m = smoothstep(0.55, 0.10, roughness);
    if (up > 0.0 && puddle_m > 0.0) {
      let clip = lights.planar_vp * vec4<f32>(in.world, 1.0);
      if (clip.w > 0.0) {
        var puv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5,
                            0.5 - clip.y / clip.w * 0.5);
        // Rain-ripple distortion from the mapped normal.
        puv += n.xz * 0.015;
        if (puv.x > 0.001 && puv.x < 0.999 && puv.y > 0.001 && puv.y < 0.999) {
          let mip = clamp(roughness, 0.0, 1.0) * lights.planar_params.x * 0.75;
          planar_color = textureSampleLevel(planar_tex, planar_samp, puv, mip).rgb;
          // Roughness-capped fresnel (leap A): damp asphalt
          // no longer mirrors like a puddle at grazing.
          let fres = fresnel_roughness(
            n_dot_v, vec3<f32>(0.04), roughness).x;
          planar_weight = lights.misc.w * lights.atmo.x * up * puddle_m
            * mix(0.35, 1.0, fres);
        }
      }
    }
  }
  // Environment reflection (paint/glass/wet ground):
  // split-sum DFG-weighted procedural night env (leap A),
  // roughness-blurred by mixing toward the hemisphere
  // average, horizon-occluded against the geometric
  // normal so reflections cannot leak through the ground
  // plane on walls. Clearcoat adds its own env lobe at
  // coat roughness.
  {
    let refl = reflect(-v, n);
    var env = env_color(refl);
    // Wave 6: tint the procedural env by the scene-baked probe
    // irradiance at this point (normalized so brightness is
    // preserved, hue follows the local signs/streetlights).
    // Reflections beside a pink sign now lean pink; beside
    // sodium lamps, warm — the cheap stand-in for a captured
    // reflection probe until cubemap capture lands (G1 gap).
    if (lights.cam_forward.w > 0.001) {
      let probe = sample_probes(in.world, irradiance);
      let lum = max(dot(probe, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.02);
      let tint = clamp(probe / lum, vec3<f32>(0.45), vec3<f32>(2.2));
      env *= mix(vec3<f32>(1.0), tint, 0.45);
    }
    let blur_mix = clamp(roughness * 1.15, 0.0, 1.0);
    let env_blurred = mix(env, hemi * 0.7, blur_mix);
    let wet_boost = 0.35 + 0.50 * lights.atmo.x
      * smoothstep(0.5, 0.92, geo_n.y);
    let dfg = env_brdf_approx(roughness, n_dot_v);
    var env_strength = (f0_base * dfg.x + vec3<f32>(dfg.y))
      * wet_boost * max(lights.ambient_sky.w, 0.35);
    let horizon = clamp(1.0 + dot(refl, geo_n), 0.0, 1.0);
    env_strength *= horizon * horizon;
    // The real planar reflection replaces most of the
    // procedural env term where it applies (no double-count).
    env_strength *= 1.0 - 0.8 * planar_weight;
    color += env_blurred * env_strength * 1.15;
    if (cc_amount > 0.001) {
      let cc_dfg = env_brdf_approx(cc_roughness, n_dot_v);
      let cc_blur = clamp(cc_roughness * 1.15, 0.0, 1.0);
      let cc_env = mix(env, hemi * 0.7, cc_blur);
      color += cc_env * (0.04 * cc_dfg.x + cc_dfg.y) * cc_amount
        * horizon * horizon
        * max(lights.ambient_sky.w, 0.35) * 1.15;
    }
  }
  color += planar_color * planar_weight * 0.92;
  // Height fog, pre-tonemap (linear HDR in/out), with
  // directional inscattering (leap A): fog brightens
  // toward the directional light (sun/moon glow through
  // haze) instead of mixing to one flat colour in every
  // direction -- the flat mix is what made distance read
  // as a grey card.
  let fog_f = height_fog_factor(in.world);
  if (fog_f > 0.0) {
    var fog_color = lights.fog.rgb;
    if (lights.dir_light.w > 0.0) {
      let sun_amount = pow(
        max(dot(-v, normalize(lights.dir_light.xyz)), 0.0), 6.0);
      fog_color += lights.dir_color.rgb * lights.dir_light.w
        * sun_amount * 0.30;
    }
    color = mix(color, fog_color, fog_f);
  }
  out.color = vec4<f32>(color, alpha);
  out.normal_rough = vec4<f32>(n, roughness);
  return out;
}
"#;

const SHADOW_SHADER: &str = r#"
struct ShadowUniforms {
  light_mvp: mat4x4<f32>,
  // x GPU skinning enabled (increment 2)
  flags: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: ShadowUniforms;
@group(0) @binding(1) var<storage, read> bone_palette: array<mat4x4<f32>>;
@vertex
fn vs_shadow(@location(0) position: vec3<f32>,
             @location(3) joints: vec4<f32>,
             @location(4) joint_weights: vec4<f32>)
    -> @builtin(position) vec4<f32> {
  var pos = position;
  if (u.flags.x > 0.5) {
    var p = vec3<f32>(0.0);
    let wsum = max(joint_weights.x + joint_weights.y
                   + joint_weights.z + joint_weights.w, 0.0001);
    for (var i = 0; i < 4; i++) {
      let w = joint_weights[i] / wsum;
      if (w <= 0.0) { continue; }
      p += (bone_palette[u32(joints[i] + 0.5)]
            * vec4<f32>(position, 1.0)).xyz * w;
    }
    pos = p;
  }
  return u.light_mvp * vec4<f32>(pos, 1.0);
}
"#;

const POST_SHADER: &str = r#"
// HDR post chain (v0.10.0 slice A): soft-knee bright-pass on
// linear HDR (threshold ~1.0), down/up bloom chain, and the
// final composite (exposure -> ACES -> vignette -> piecewise
// sRGB; linear out when the target format is sRGB and
// hardware encodes). Params: xy texel size, z amount
// (threshold / up-weight / bloom strength), extra =
// (exposure, vignette, output_is_srgb, reserved).
struct PostParams { texel: vec2<f32>, amount: f32, _pad: f32, extra: vec4<f32> };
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
// Soft-knee bright pass on linear HDR: emissive/neon above
// ~1.0 blooms, lit diffuse below 1.0 does not.
@fragment
fn fs_bright(in: PostOut) -> @location(0) vec4<f32> {
  let c = textureSample(src_tex, src_samp, in.uv).rgb;
  let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  let knee = 0.25;
  let soft = clamp((lum - params.amount + knee) / (2.0 * knee), 0.0, 1.0);
  let weight = max(lum - params.amount, 0.0) + soft * soft * knee;
  return vec4<f32>(c * (weight / max(lum, 0.0001)), 1.0);
}
// Downsample (v0.24.0): Karis 13-tap (CoD/Jimenez) —
// centre + inner diagonal group + edge/corner groups,
// each tap Karis-weighted by 1/(1+luminance) so a single
// HDR firefly texel (neon/specular spike) cannot dominate
// the whole mip and strobe as it crosses texel centres.
// params.texel = SOURCE texel size.
fn karis_tap(uv: vec2<f32>, w: f32) -> vec4<f32> {
  let c = textureSample(src_tex, src_samp, uv).rgb;
  let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  let kw = w / (1.0 + lum);
  return vec4<f32>(c * kw, kw);
}
@fragment
fn fs_down(in: PostOut) -> @location(0) vec4<f32> {
  let t = params.texel;
  let h = t * 0.5;
  var acc = karis_tap(in.uv, 0.125);
  acc += karis_tap(in.uv + vec2<f32>(-t.x, -t.y), 0.03125);
  acc += karis_tap(in.uv + vec2<f32>(t.x, -t.y), 0.03125);
  acc += karis_tap(in.uv + vec2<f32>(-t.x, t.y), 0.03125);
  acc += karis_tap(in.uv + vec2<f32>(t.x, t.y), 0.03125);
  acc += karis_tap(in.uv + vec2<f32>(0.0, -t.y), 0.0625);
  acc += karis_tap(in.uv + vec2<f32>(-t.x, 0.0), 0.0625);
  acc += karis_tap(in.uv + vec2<f32>(t.x, 0.0), 0.0625);
  acc += karis_tap(in.uv + vec2<f32>(0.0, t.y), 0.0625);
  acc += karis_tap(in.uv + vec2<f32>(-h.x, -h.y), 0.125);
  acc += karis_tap(in.uv + vec2<f32>(h.x, -h.y), 0.125);
  acc += karis_tap(in.uv + vec2<f32>(-h.x, h.y), 0.125);
  acc += karis_tap(in.uv + vec2<f32>(h.x, h.y), 0.125);
  return vec4<f32>(acc.rgb / max(acc.a, 0.00001), 1.0);
}
// Upsample accumulate (v0.24.0): 9-tap tent filter over
// the smaller level (weights 1-2-1 / 2-4-2 / 1-2-1),
// drawn with additive blending into the next level up.
// The old single bilinear tap left diamond artifacts in
// wide glows; the tent kernel is the CoD pairing for the
// Karis downsample. params.texel = SOURCE texel size.
@fragment
fn fs_up(in: PostOut) -> @location(0) vec4<f32> {
  let t = params.texel;
  var sum = textureSample(src_tex, src_samp, in.uv).rgb * 4.0;
  sum += textureSample(src_tex, src_samp, in.uv + vec2<f32>(t.x, 0.0)).rgb * 2.0;
  sum += textureSample(src_tex, src_samp, in.uv - vec2<f32>(t.x, 0.0)).rgb * 2.0;
  sum += textureSample(src_tex, src_samp, in.uv + vec2<f32>(0.0, t.y)).rgb * 2.0;
  sum += textureSample(src_tex, src_samp, in.uv - vec2<f32>(0.0, t.y)).rgb * 2.0;
  sum += textureSample(src_tex, src_samp, in.uv + vec2<f32>(t.x, t.y)).rgb;
  sum += textureSample(src_tex, src_samp, in.uv + vec2<f32>(-t.x, t.y)).rgb;
  sum += textureSample(src_tex, src_samp, in.uv + vec2<f32>(t.x, -t.y)).rgb;
  sum += textureSample(src_tex, src_samp, in.uv + vec2<f32>(-t.x, -t.y)).rgb;
  return vec4<f32>(sum * (params.amount / 16.0), 1.0);
}
fn aces(x: vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
               vec3<f32>(0.0), vec3<f32>(1.0));
}
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
  let cc = max(c, vec3<f32>(0.0));
  let lo = cc * 12.92;
  let hi = 1.055 * pow(cc, vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(hi, lo, cc <= vec3<f32>(0.0031308));
}
// Composite LAST: HDR scene + bloom (pre-tonemap additive),
// exposure, ACES, vignette, sRGB encode.
@fragment
fn fs_composite(in: PostOut) -> @location(0) vec4<f32> {
  let scene = textureSample(src_tex, src_samp, in.uv).rgb;
  let bloom = textureSample(bloom_tex, src_samp, in.uv).rgb;
  // Leap C halation + restraint (CPU ref postfx::bloom_contribution):
  // warm tint grows with bloom energy, soft cap per channel so
  // headlight/neon cores glow instead of blowing to white.
  let bloom_energy = dot(bloom, vec3<f32>(0.2126, 0.7152, 0.0722));
  let warm = (bloom_energy / (bloom_energy + 0.6)) * 0.6;
  let bloom_tint = vec3<f32>(1.0 + 0.10 * warm, 1.0 - 0.04 * warm, 1.0 - 0.16 * warm);
  let bloom_raw = bloom * params.amount * bloom_tint;
  let bloom_add = bloom_raw / (vec3<f32>(1.0) + bloom_raw * 0.18);
  var mapped = aces((scene + bloom_add) * params.extra.x);
  // v0.21.0 CAS-style sharpening for DRS upscale (params._pad
  // = amount, 0 at native res): unsharp against the 4 render-
  // texel neighbours, clamped to the neighbour min/max so
  // it cannot halo. Half/0.67-res bilinear + TAA was the
  // Hero softness; this is the presentation half of the fix
  // (the other half: DRS floor 0.67 + cost sheds first).
  if (params._pad > 0.001) {
    let t = params.texel;
    let n0 = aces((textureSample(src_tex, src_samp, in.uv + vec2<f32>(t.x, 0.0)).rgb + bloom_add) * params.extra.x);
    let n1 = aces((textureSample(src_tex, src_samp, in.uv - vec2<f32>(t.x, 0.0)).rgb + bloom_add) * params.extra.x);
    let n2 = aces((textureSample(src_tex, src_samp, in.uv + vec2<f32>(0.0, t.y)).rgb + bloom_add) * params.extra.x);
    let n3 = aces((textureSample(src_tex, src_samp, in.uv - vec2<f32>(0.0, t.y)).rgb + bloom_add) * params.extra.x);
    let avg = (n0 + n1 + n2 + n3) * 0.25;
    // Centre included in the clamp box (v0.24.0): without
    // it a legitimately bright/dark centre texel (neon
    // edge, specular dot) was clamped INTO the neighbour
    // range, erasing exactly the detail CAS should keep.
    let lo = min(min(min(n0, n1), min(n2, n3)), mapped);
    let hi = max(max(max(n0, n1), max(n2, n3)), mapped);
    mapped = clamp(mapped + (mapped - avg) * params._pad, lo, hi);
  }
  // Night grade (extra.w, atmosphere rigs only; leap C,
  // CPU ref postfx::grade_colour): luminance-weighted
  // saturation restore (mids strong, highlights gentle so
  // neon keeps its ACES rolloff), soft S-curve with toe/
  // shoulder instead of the old linear pivot that clipped
  // shadows/highlights, subtle split tone (cool shadows,
  // warm highlights).
  if (params.extra.w > 0.5) {
    let lum = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = 1.0 + 0.20 * (1.0 - clamp((lum - 0.45) / 0.55, 0.0, 1.0));
    mapped = clamp(mix(vec3<f32>(lum), mapped, sat), vec3<f32>(0.0), vec3<f32>(1.0));
    let lum2 = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadow_w = pow(1.0 - lum2, 2.0);
    let high_w = lum2 * lum2;
    let split = vec3<f32>(
      -0.012 * shadow_w + 0.014 * high_w,
      -0.004 * shadow_w + 0.006 * high_w,
       0.018 * shadow_w - 0.012 * high_w);
    let s_curve = mapped * mapped * (vec3<f32>(3.0) - 2.0 * mapped);
    mapped = clamp(mapped + (s_curve - mapped) * 0.15 + split,
                   vec3<f32>(0.0), vec3<f32>(1.0));
  }
  // Aspect-correct vignette (v0.24.0): circular in display
  // space, not elliptical in uv space (wide screens got
  // stronger side falloff than top/bottom). Corner
  // distance normalized to the old uv-space value so the
  // authored strength is unchanged at the corners.
  let aspect = params.texel.y / max(params.texel.x, 0.00001);
  let vp = (in.uv - vec2<f32>(0.5)) * vec2<f32>(aspect, 1.0);
  let vd = length(vp) * (0.7071 / (0.5 * sqrt(aspect * aspect + 1.0)));
  mapped *= 1.0 - params.extra.y * smoothstep(0.42, 0.95, vd);
  // IGN dither +-1 LSB (v0.24.0): breaks 8-bit banding in
  // sky/fog gradients after ACES. Applied in display space
  // when this shader encodes; when hardware sRGB-encodes,
  // scaled by the local encode derivative approximation.
  let ign = fract(52.9829189 * fract(dot(in.pos.xy,
    vec2<f32>(0.06711056, 0.00583715))));
  // Leap C: luminance-weighted grain merged with the dither
  // (full in shadows where banding lives, zero in highlights;
  // sub-LSB after encode, subtle by design).
  let grain_w = 1.0 - smoothstep(0.55, 0.90,
    dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722)));
  let dither = (ign - 0.5) * (1.0 / 255.0 + 0.0015 * grain_w);
  if (params.extra.z < 0.5) {
    mapped = linear_to_srgb(mapped) + vec3<f32>(dither);
  } else {
    mapped += vec3<f32>(dither) * (mapped * 2.2 + vec3<f32>(0.02));
  }
  return vec4<f32>(mapped, 1.0);
}
"#;

pub const SHADOW_MAP_SIZE: u32 = 2048;
/// Bloom bright-pass threshold on linear HDR luminance.
pub const BLOOM_THRESHOLD: f32 = 1.25; // v0.20.0: was 1.0 — lit road/headlight pool bloomed into blowout
/// Bloom chain levels (half-res bright + downs): >= 4 mips.
pub const BLOOM_LEVELS: usize = 5;
/// HDR scene / normal target format; velocity is Rg16Float.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const VELOCITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// Shared linear-depth attachment (Euclidean view distance,
/// sky = 30000): SSAO/motion blur (B) + volumetrics (C).
pub const LINEAR_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
pub const SKY_LINEAR_DEPTH: f64 = 30000.0;

/// Is this adapter software rendering? Cpu device type, or a
/// known software rasterizer name (llvmpipe reports Cpu on GL
/// but not on every Mesa version; lavapipe is Vulkan CPU).
pub fn is_software_adapter(name: &str, device_type: wgpu::DeviceType) -> bool {
    if device_type == wgpu::DeviceType::Cpu {
        return true;
    }
    let n = name.to_ascii_lowercase();
    n.contains("llvmpipe") || n.contains("lavapipe") || n.contains("swiftshader")
}

fn request_adapter(instance: &wgpu::Instance, fallback: bool) -> Option<wgpu::Adapter> {
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: fallback,
        compatible_surface: None,
    }))
}

/// Clustered-forward per-frame storage data (increment 2).
struct ClusterFrame {
    grid: ClusterGrid,
    lights_bytes: Vec<u8>,
    offsets_bytes: Vec<u8>,
    indices_bytes: Vec<u8>,
    count: usize,
    overflow: usize,
}

/// Probe GI per-frame storage data (increment 2).
struct ProbeFrame {
    bytes: Vec<u8>,
    origin: Vec3,
    inv_spacing: Vec3,
    dims: (usize, usize, usize),
    strength: f32,
}

impl WgpuRenderer {
    /// Create the renderer on the best adapter available. Err
    /// (with the reason) when no adapter/device exists at all —
    /// the caller falls back to RN Views and labels it.
    pub fn new() -> Result<Self, String> {
        Self::with_instance(None)
    }

    /// Renderer on a REAL software adapter only (v0.19.1):
    /// GL backend only (Vulkan would pick the hardware GPU —
    /// the old LIBGL_ALWAYS_SOFTWARE env fallback never
    /// engaged on Vulkan, so a hardware render crash
    /// crash-looped), enumerate adapters, require a
    /// Cpu/llvmpipe one. No software adapter = honest Err
    /// naming what was found, never silent hardware.
    pub fn new_software() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::GL,
            ..Default::default()
        });
        let adapters = instance.enumerate_adapters(wgpu::Backends::GL);
        let mut seen: Vec<String> = Vec::new();
        for adapter in adapters {
            let ai = adapter.get_info();
            seen.push(format!("{} {:?} {:?}", ai.name, ai.backend, ai.device_type));
            if is_software_adapter(&ai.name, ai.device_type) {
                return Self::from_adapter(adapter);
            }
        }
        // force_fallback_adapter as a second chance (some
        // drivers only expose llvmpipe that way), still
        // verified software before use.
        if let Some(adapter) = request_adapter(&instance, true) {
            let ai = adapter.get_info();
            if is_software_adapter(&ai.name, ai.device_type) {
                return Self::from_adapter(adapter);
            }
            seen.push(format!("fallback {} {:?}", ai.name, ai.device_type));
        }
        Err(format!(
            "no software (llvmpipe/Cpu) GL adapter; found [{}]",
            seen.join(", ")
        ))
    }

    /// Take the last uncaptured GPU error / device-lost
    /// reason, if any (v0.19.1).
    pub fn take_gpu_error(&self) -> Option<String> {
        self.gpu_error.lock().ok().and_then(|mut g| g.take())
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
            software: is_software_adapter(&ai.name, ai.device_type),
        };
        // Wave 8: RT capability + selection before device
        // creation. Opt-in (SEVYN_RAYTRACING=auto|on); on every
        // raster-fallback path required_features gains nothing,
        // so GF65 device creation is unchanged.
        let rt_settings = RtSettings::from_env();
        let rt_capability =
            crate::raytrace_gpu::capability_from_adapter(&adapter, info.software);
        let rt_path = crate::raytrace::select_path(&rt_settings, &rt_capability);
        eprintln!(
            "GAMED {}",
            crate::raytrace_gpu::status_label(&rt_settings, &rt_capability)
        );
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("sevyn-game-engine"),
                // Block-compression features when the adapter
                // has them (VT atlas BC3/ASTC, v0.17.0);
                // absence is handled by labeled RGBA8 fallback.
                required_features: (adapter.features()
                    & (wgpu::Features::TEXTURE_COMPRESSION_BC
                        | wgpu::Features::TEXTURE_COMPRESSION_ASTC))
                    | crate::raytrace_gpu::required_features(&rt_settings, &rt_capability),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("wgpu device request failed: {e}"))?;

        // v0.19.1: uncaptured-error + device-lost handlers.
        // Default wgpu behaviour panics on validation/OOM
        // errors; with panic=abort that killed sevyn-gamed
        // after ~one frame on the GF65 and the supervisor
        // respawned into the same hardware crash forever.
        // Record the reason instead; render calls return it
        // as Err and the daemon falls back to software.
        let gpu_error: std::sync::Arc<Mutex<Option<String>>> =
            std::sync::Arc::new(Mutex::new(None));
        {
            let slot = gpu_error.clone();
            device.on_uncaptured_error(Box::new(move |e: wgpu::Error| {
                let msg = format!("gpu error: {e}");
                eprintln!("GAMED {msg}");
                if let Ok(mut g) = slot.lock() {
                    if g.is_none() {
                        *g = Some(msg);
                    }
                }
            }));
        }
        {
            let slot = gpu_error.clone();
            device.set_device_lost_callback(move |reason, message| {
                let msg = format!("gpu device lost: {reason:?} {message}");
                eprintln!("GAMED {msg}");
                if let Ok(mut g) = slot.lock() {
                    if g.is_none() {
                        *g = Some(msg);
                    }
                }
            });
        }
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
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let quad_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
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
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &quad_bind_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let uniform_hdr = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewport-hdr"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_hdr = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quad-bind-hdr"),
            layout: &quad_bind_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_hdr.as_entire_binding(),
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
                        // v0.21.0 uniform arena dynamic offset.
                        has_dynamic_offset: true,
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
                // Bone palette storage (increment 2 GPU skinning).
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // Planar reflection target (slice C; black
                    // 1x1 HDR when the pass is off).
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // Clustered lights/offsets/indices + probe
                    // grid storage (increment 2).
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let shadow_bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow-bind"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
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
                    array_stride: 64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 32,
                            shader_location: 3,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 48,
                            shader_location: 4,
                        },
                    ],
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
        // 1x1 black HDR texture bound as the planar target
        // when the pass is off (slice C).
        let black_hdr_texture = {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("planar-black-hdr"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        let identity_palette = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("identity-palette"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        {
            let mut bytes = Vec::with_capacity(64);
            for f in mat_identity() {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            queue.write_buffer(&identity_palette, 0, &bytes);
        }
        let postfx = crate::postfx::PostFx::new(&device);
        let rv = ReflectionVolumetric::new(&device);
        let renderer = Self {
            white_texture: solid("mesh-white", [255, 255, 255, 255]),
            flat_normal_texture: solid("mesh-flat-normal", [128, 128, 255, 255]),
            black_texture: solid("mesh-black", [0, 0, 0, 255]),
            black_hdr_texture,
            postfx,
            rv,
            planar_auto: Mutex::new(PlanarAutoOff::default()),
            adaptive: Mutex::new(AdaptiveQuality::new(AdapterClass::from_device_type_name(
                &info.device_type,
            ))),
            taa_history: Mutex::new(None),
            virtualized: Mutex::new(None),
            device,
            queue,
            quad_shader,
            mesh_shader,
            shadow_shader,
            uniform,
            bind_group,
            uniform_hdr,
            bind_group_hdr,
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
            gpu_model_order: Mutex::new(std::collections::VecDeque::new()),
            target_pool: Mutex::new(HashMap::new()),
            target_pool_hits: std::sync::atomic::AtomicU64::new(0),
            target_pool_misses: std::sync::atomic::AtomicU64::new(0),
            stats: Mutex::new(FrameStats::default()),
            info,
            gpu_error,
            adapter,
            frame_lock: Mutex::new(()),
            mesh_arena: Mutex::new(None),
            shadow_arena: Mutex::new(None),
            identity_palette,
            bind_cache: Mutex::new(HashMap::new()),
            frame_overhead_ms: Mutex::new(0.0),
            rt_settings,
            rt_capability,
            rt_path,
        };
        // STATUS before the first frame must already report
        // the adaptive seed/config, not FrameStats defaults.
        renderer.sync_adaptive_stats();
        Ok(renderer)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Encode one virtualized frame (gpu_virtual.rs):
    /// CPU LOD/streaming/HLOD/Hi-Z policy + GPU cluster
    /// cull with indirect compaction + VT resolve, into
    /// the caller's encoder. The graph is created lazily
    /// at the adaptive seed tier (default tier 1) and
    /// persists across frames (residency, hysteresis).
    /// Counters mirror into FrameStats. The render_ops
    /// hot path is unchanged; hosts opt in per frame.
    pub fn encode_virtualized_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &crate::gpu_virtual::FrameInput,
    ) -> (
        crate::gpu_virtual::FramePlan,
        crate::gpu_virtual::CullBuffers,
        Vec<crate::gpu_virtual::ResolveBuffers>,
    ) {
        let mut slot = self.virtualized.lock().unwrap();
        if slot.is_none() {
            let tier = self.stats.lock().unwrap().adaptive_seed_tier.unwrap_or(1);
            *slot = Some(crate::gpu_virtual::VirtualizedFrameGraph::new(
                &self.device,
                tier,
            ));
        }
        let graph = slot.as_mut().unwrap();
        let result = graph.encode_frame(&self.device, &self.queue, encoder, input);
        let g = graph.stats;
        drop(slot);
        let mut stats = self.stats.lock().unwrap();
        stats.virtualized_frames = g.frames;
        stats.virtualized_clusters_in_cut = g.clusters_in_cut;
        stats.virtualized_pages_requested = g.pages_requested;
        stats.virtualized_pages_uploaded = g.pages_uploaded;
        stats.virtualized_vt_feedback_pages = g.vt_feedback_pages;
        stats.virtualized_hiz_occluded_cells = g.hiz_occluded_cells;
        stats.virtualized_gpu_pyramid_generations = g.gpu_pyramid_generations;
        stats.virtualized_hiz_source_label = g.hiz_source_label;
        stats.virtualized_atlas_format_label = g.atlas_format_label;
        stats.virtualized_atlas_format_reason = g.atlas_format_reason;
        stats.virtualized_transcoded_uploads = g.transcoded_uploads;
        stats.virtualized_compression_saved_bytes = g.compression_saved_bytes;
        result
    }

    /// Access the virtualized frame graph for texture
    /// registration / page provision / feedback servicing,
    /// creating it at `tier` if absent. (If it already
    /// exists the tier argument is ignored.)
    pub fn with_virtualized_graph<R>(
        &self,
        tier: u8,
        f: impl FnOnce(&mut crate::gpu_virtual::VirtualizedFrameGraph) -> R,
    ) -> R {
        let mut slot = self.virtualized.lock().unwrap();
        if slot.is_none() {
            *slot = Some(crate::gpu_virtual::VirtualizedFrameGraph::new(
                &self.device,
                tier,
            ));
        }
        f(slot.as_mut().unwrap())
    }

    /// Frame-time EMA stats (CPU submit + pass groups).
    pub fn frame_stats(&self) -> FrameStats {
        let mut stats = *self.stats.lock().unwrap();
        stats.rt_hardware_selected = self.rt_path.is_hardware();
        stats.rt_fallback_reason = match self.rt_path {
            RtPath::Raster { reason } => Some(reason.label()),
            RtPath::HardwareRayQuery => None,
        };
        stats
    }

    /// Wave 8 ray-tracing status line (honest: selection is not
    /// RTX proof; fallback names its reason).
    pub fn raytracing_status(&self) -> String {
        crate::raytrace_gpu::status_label(&self.rt_settings, &self.rt_capability)
    }
    pub fn raytracing_path(&self) -> RtPath {
        self.rt_path
    }
    pub fn raytracing_settings(&self) -> RtSettings {
        self.rt_settings
    }
    pub fn raytracing_capability(&self) -> &RtCapability {
        &self.rt_capability
    }

    /// Build the GPU ray tracer for a frame's mesh draws.
    /// Raster-fallback devices get a loud Err naming the reason
    /// (callers keep SSR/planar/probe-GI/shadow-maps). Skinned
    /// meshes enter at bind pose; alpha-blend meshes are
    /// excluded and counted in the scene stats (raytrace.rs).
    /// Frame-graph compositing is the coordinator's wiring step;
    /// this is the AS + pass object it drives.
    pub fn build_ray_tracer(
        &self,
        draws: &[MeshDraw],
        max_pixels: u32,
    ) -> Result<crate::raytrace_gpu::GpuRayTracer, String> {
        if !self.rt_path.is_hardware() {
            return Err(self.raytracing_status());
        }
        let scene = RtScene::from_meshes(draws.iter().flat_map(|d| {
            d.model.meshes.iter().map(move |m| {
                (
                    m,
                    crate::math3::Mat4(d.transform),
                    d.paint,
                    d.neon,
                )
            })
        }))?;
        crate::raytrace_gpu::GpuRayTracer::new(&self.device, &self.queue, &scene, max_pixels)
    }

    /// Planar reflection auto-off state (slice C), reported
    /// in stats/STATUS: EMA frame ms, enabled verdict for the
    /// next frame, cooldown remaining.
    pub fn planar_state(&self) -> PlanarState {
        PlanarState::from(&*self.planar_auto.lock().unwrap())
    }

    /// Force the planar auto-off verdict (tests / operator
    /// override); the EMA policy resumes on the next frame
    /// update. Mirrors into FrameStats immediately.
    pub fn set_planar_auto_off(&self, off: bool) {
        self.planar_auto.lock().unwrap().enabled = !off;
        self.sync_planar_stats();
    }

    fn sync_planar_stats(&self) {
        let state = self.planar_state();
        let mut stats = self.stats.lock().unwrap();
        stats.planar_auto_off = !state.enabled;
        stats.planar_ema_ms = state.ema_ms;
        stats.planar_cooldown_frames = state.cooldown_frames;
    }

    /// Adaptive quality state (effective quality, EMA vs
    /// target, seed, steps) for stats/STATUS.
    pub fn adaptive_state(&self) -> AdaptiveState {
        self.adaptive.lock().unwrap().state()
    }

    fn sync_adaptive_stats(&self) {
        let state = self.adaptive_state();
        let mut stats = self.stats.lock().unwrap();
        stats.adaptive_enabled = state.enabled;
        stats.adaptive_target_ms = state.target_ms;
        stats.adaptive_ema_ms = state.ema_ms;
        stats.adaptive_seed_tier = state.seed_tier;
        stats.effective_quality = state.effective;
        stats.ceiling_quality = state.ceiling;
        stats.adaptive_steps_down = state.steps_down;
        stats.adaptive_steps_up = state.steps_up;
        stats.adaptive_cooldown_frames = state.cooldown_frames;
        stats.adaptive_last_step = state.last_step;
        stats.drs_scale = state.drs_scale;
        stats.drs_saturated_low = state.drs_saturated_low;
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
        let make_quad = |label: &str, target: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&quad_layout),
                vertex: wgpu::VertexState {
                    module: &self.quad_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[instance_layout.clone()],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.quad_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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
        let quad = make_quad("sevyn-game-quads", format);
        // HDR-scene quads write the full MRT set (zero
        // normal/velocity, sky linear depth; slice B).
        let quad_hdr = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sevyn-game-quads-hdr"),
            layout: Some(&quad_layout),
            vertex: wgpu::VertexState {
                module: &self.quad_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[instance_layout.clone()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.quad_shader,
                entry_point: Some("fs_main_mrt"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: NORMAL_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VELOCITY_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: LINEAR_DEPTH_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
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
            array_stride: 64,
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
                // GPU skinning (increment 2): joints as f32
                // (exact for < 2^24), weights normalized in shader.
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 3,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 48,
                    shader_location: 4,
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
                        // MRT: HDR colour (alpha-blended for
                        // blend submeshes), normal+roughness,
                        // velocity and linear depth (replace;
                        // blend glass writes its own normal --
                        // labeled limit).
                        targets: &[
                            Some(wgpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: NORMAL_FORMAT,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: VELOCITY_FORMAT,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: LINEAR_DEPTH_FORMAT,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                        ],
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
        let make_post = |label: &str,
                         entry: &str,
                         target: wgpu::TextureFormat,
                         blend: Option<wgpu::BlendState>| {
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
                        blend,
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
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let pipelines = Arc::new(Pipelines {
            post_bright: make_post("post-bright", "fs_bright", HDR_FORMAT, None),
            post_down: make_post("post-down", "fs_down", HDR_FORMAT, None),
            post_up: make_post("post-up", "fs_up", HDR_FORMAT, Some(additive)),
            post_composite: make_post("post-composite", "fs_composite", format, None),
            quad,
            quad_hdr,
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
        let out = self.render_ops(
            &instances,
            &[],
            None,
            &SceneLights::default(),
            width,
            height,
            None,
        );
        self.surface_gpu_error(out)
    }

    /// v0.19.1: an uncaptured wgpu error during a frame is
    /// a frame Err (daemon falls back to software), not a
    /// panic/abort. Poll first so async validation errors
    /// delivered on completion are seen this frame.
    fn surface_gpu_error<T>(&self, out: Result<T, String>) -> Result<T, String> {
        let _ = self.device.poll(wgpu::Maintain::Wait);
        if let Some(e) = self.take_gpu_error() {
            return Err(e);
        }
        out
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
        let out = self.render_ops(&instances, draws, camera, lights, width, height, None);
        self.surface_gpu_error(out)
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
        let out = self
            .render_ops(
                &instances,
                draws,
                camera,
                lights,
                width,
                height,
                Some((view, format)),
            )
            .map(|_| ());
        self.surface_gpu_error(out)
    }

    fn pooled_target(
        &self,
        label: &'static str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let key = (label, width, height, format, usage.bits());
        if let Some(hit) = self.target_pool.lock().unwrap().get(&key) {
            self.target_pool_hits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return hit.clone();
        }
        self.target_pool_misses
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let mut pool = self.target_pool.lock().unwrap();
        if pool.len() > 48 {
            pool.clear();
        }
        pool.insert(key, (tex.clone(), view.clone()));
        (tex, view)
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
        let mut vbytes = Vec::with_capacity(mesh.vertices.len() * 64);
        for (vi, v) in mesh.vertices.iter().enumerate() {
            for f in v.pos.iter().chain(v.normal.iter()).chain(v.uv.iter()) {
                vbytes.extend_from_slice(&f.to_le_bytes());
            }
            let joints = mesh.joints.get(vi).copied().unwrap_or([0; 4]);
            let weights = mesh
                .joint_weights
                .get(vi)
                .copied()
                .unwrap_or([1.0, 0.0, 0.0, 0.0]);
            for j in joints {
                vbytes.extend_from_slice(&(j as f32).to_le_bytes());
            }
            for w in weights {
                vbytes.extend_from_slice(&w.to_le_bytes());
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
            skin: if mesh.is_skinned() { mesh.skin } else { None },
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
            let mut order = self.gpu_model_order.lock().unwrap();
            if !cache.contains_key(&draw.cache_key) {
                order.push_back(draw.cache_key);
            }
            cache.insert(draw.cache_key, gpu.clone());
            // Evict oldest quarter past 128 (v0.20.0; was
            // clear-all, which re-uploaded the whole static
            // city the frame after crossing 64 models).
            while cache.len() > 128 {
                match order.pop_front() {
                    Some(old) => {
                        cache.remove(&old);
                    }
                    None => break,
                }
            }
        }
        gpu
    }

    /// v0.21.0: daemon frame overhead (parse/expansion/
    /// publish) added to the adaptive sample. Set before
    /// each RENDER with the previous frame's overhead.
    pub fn set_frame_overhead_ms(&self, ms: f32) {
        if ms.is_finite() && ms >= 0.0 {
            *self.frame_overhead_ms.lock().unwrap() = ms;
        }
    }

    /// Ensure a uniform arena holds `bytes`; returns a clone
    /// of its buffer. Recreating (grow) clears that kind's
    /// cached bind groups — they referenced the old buffer.
    fn arena_buffer(
        &self,
        arena: &Mutex<Option<UniformArena>>,
        bytes: u64,
        kind: u8,
        label: &'static str,
    ) -> wgpu::Buffer {
        let mut slot = arena.lock().unwrap();
        let need = bytes.max(64 * 1024).next_power_of_two();
        let recreate = match &*slot {
            Some(a) => a.capacity < bytes,
            None => true,
        };
        if recreate {
            let capacity = match &*slot {
                Some(a) => need.max(a.capacity * 2),
                None => need,
            };
            *slot = Some(UniformArena {
                buffer: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: capacity,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                capacity,
            });
            self.bind_cache
                .lock()
                .unwrap()
                .retain(|(_, _, k), _| *k != kind);
        }
        slot.as_ref().unwrap().buffer.clone()
    }

    /// Mesh bind group for one submesh against the arena
    /// buffer (dynamic offset supplies the uniform). Cached
    /// for GPU-cached, non-skinned draws; created fresh for
    /// dynamic models / real palettes.
    fn mesh_bind_group(
        &self,
        arena: &wgpu::Buffer,
        cache_key: u64,
        sub_index: usize,
        sub: &GpuSubMesh,
        palette: Option<&wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        if cache_key != 0 && palette.is_none() {
            if let Some(hit) = self
                .bind_cache
                .lock()
                .unwrap()
                .get(&(cache_key, sub_index, 0))
            {
                return hit.clone();
            }
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh-bind"),
            layout: &self.mesh_bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: arena,
                        offset: 0,
                        size: std::num::NonZeroU64::new(MESH_UNIFORM_BYTES),
                    }),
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
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: palette
                        .unwrap_or(&self.identity_palette)
                        .as_entire_binding(),
                },
            ],
        });
        if cache_key != 0 && palette.is_none() {
            let mut cache = self.bind_cache.lock().unwrap();
            if cache.len() > 8192 {
                cache.clear();
            }
            cache.insert((cache_key, sub_index, 0), bind.clone());
        }
        bind
    }

    /// Shadow bind group (arena uniform + palette), cached
    /// like mesh_bind_group.
    fn shadow_bind_group(
        &self,
        arena: &wgpu::Buffer,
        cache_key: u64,
        sub_index: usize,
        palette: Option<&wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        if cache_key != 0 && palette.is_none() {
            if let Some(hit) = self
                .bind_cache
                .lock()
                .unwrap()
                .get(&(cache_key, sub_index, 1))
            {
                return hit.clone();
            }
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow-bind"),
            layout: &self.shadow_bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: arena,
                        offset: 0,
                        size: std::num::NonZeroU64::new(SHADOW_UNIFORM_BYTES),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: palette
                        .unwrap_or(&self.identity_palette)
                        .as_entire_binding(),
                },
            ],
        });
        if cache_key != 0 && palette.is_none() {
            let mut cache = self.bind_cache.lock().unwrap();
            if cache.len() > 8192 {
                cache.clear();
            }
            cache.insert((cache_key, sub_index, 1), bind.clone());
        }
        bind
    }

    /// Clustered-forward frame data (increment 2): unified
    /// point+spot storage lights, CPU cluster assignment
    /// (clustered.rs), flattened offsets/indices. Lights
    /// beyond MAX_CLUSTER_LIGHTS keep the most important
    /// (intensity/distance^2); drops count into overflow.
    fn build_cluster_frame(
        lights: &SceneLights,
        camera: Camera3d,
        width: u32,
        height: u32,
        spot_slots: &std::collections::HashMap<usize, usize>,
    ) -> ClusterFrame {
        let quality = lights.quality.clamped();
        let grid = ClusterGrid {
            tiles_x: 16,
            tiles_y: 9,
            depth_slices: 24,
            near: camera.near.max(0.05),
            far: camera.far.max(camera.near + 1.0),
            fov_y_rad: camera.fov_degrees.to_radians(),
            aspect: width as f32 / height.max(1) as f32,
        };
        let view = mat_look_at(camera.eye, camera.target, [0.0, 1.0, 0.0]);
        let to_cluster = |world: [f32; 3]| -> Vec3 {
            let v = mat_transform_point(&view, world);
            Vec3::new(v[0], v[1], -v[2])
        };
        let influence = |range: f32, intensity: f32| -> f32 {
            if range > 0.0 {
                range
            } else {
                // Cull where inverse-square contribution falls
                // under ~0.01 (labeled approximation).
                (10.0 * intensity.max(0.0).sqrt()).clamp(1.0, 250.0)
            }
        };
        // (gpu vec4s, cluster light)
        let mut entries: Vec<([f32; 16], ClusterLight)> = Vec::new();
        for pl in &lights.points {
            let radius = influence(pl.range, pl.intensity);
            entries.push((
                [
                    pl.position[0],
                    pl.position[1],
                    pl.position[2],
                    pl.range,
                    pl.color[0],
                    pl.color[1],
                    pl.color[2],
                    pl.intensity,
                    0.0,
                    -1.0,
                    0.0,
                    -2.0,
                    1.0,
                    -1.0,
                    0.0,
                    0.0,
                ],
                ClusterLight {
                    position: to_cluster(pl.position),
                    radius,
                    intensity: pl.intensity,
                    kind: LightKind::Point,
                    casts_shadow: false,
                },
            ));
        }
        for (i, sl) in lights.spots.iter().enumerate() {
            let radius = influence(sl.range, sl.intensity);
            let dir_world = normalize(sl.direction);
            let dir_view = mat_transform_dir(&view, dir_world);
            let slot = spot_slots.get(&i).map(|s| *s as f32).unwrap_or(-1.0);
            entries.push((
                [
                    sl.position[0],
                    sl.position[1],
                    sl.position[2],
                    sl.range,
                    sl.color[0],
                    sl.color[1],
                    sl.color[2],
                    sl.intensity,
                    sl.direction[0],
                    sl.direction[1],
                    sl.direction[2],
                    sl.outer_cone_degrees.to_radians().cos(),
                    sl.inner_cone_degrees.to_radians().cos(),
                    slot,
                    1.0,
                    0.0,
                ],
                ClusterLight {
                    position: to_cluster(sl.position),
                    radius,
                    intensity: sl.intensity,
                    kind: LightKind::Spot {
                        direction: Vec3::new(dir_view[0], dir_view[1], -dir_view[2]),
                        cos_outer: sl.outer_cone_degrees.to_radians().cos(),
                    },
                    casts_shadow: sl.cast_shadow,
                },
            ));
        }
        let mut overflow = 0usize;
        if entries.len() > MAX_CLUSTER_LIGHTS {
            entries.sort_by(|a, b| {
                b.1.importance()
                    .partial_cmp(&a.1.importance())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            overflow += entries.len() - MAX_CLUSTER_LIGHTS;
            entries.truncate(MAX_CLUSTER_LIGHTS);
        }
        let cluster_lights: Vec<ClusterLight> = entries.iter().map(|e| e.1).collect();
        let assignment = assign_lights(&grid, &cluster_lights, quality.max_cluster_lights as usize);
        overflow += assignment.overflow_dropped;
        let mut lights_bytes: Vec<u8> = Vec::new();
        for (gpu, _) in &entries {
            for f in gpu {
                lights_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        if lights_bytes.is_empty() {
            lights_bytes = vec![0u8; 64];
        }
        let mut offsets_bytes: Vec<u8> = Vec::new();
        let mut indices_bytes: Vec<u8> = Vec::new();
        let mut offset = 0u32;
        for list in &assignment.lists {
            offsets_bytes.extend_from_slice(&offset.to_le_bytes());
            offsets_bytes.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for idx in list {
                indices_bytes.extend_from_slice(&idx.to_le_bytes());
            }
            offset += list.len() as u32;
        }
        if indices_bytes.is_empty() {
            indices_bytes = vec![0u8; 4];
        }
        ClusterFrame {
            grid,
            lights_bytes,
            offsets_bytes,
            indices_bytes,
            count: entries.len(),
            overflow,
        }
    }

    /// Probe GI frame data: bake + pack (probe_gi.rs).
    fn build_probe_frame(lights: &SceneLights) -> Option<ProbeFrame> {
        let quality = lights.quality.clamped();
        if !quality.probe_gi_enabled || lights.probe_gi_strength <= 0.001 {
            return None;
        }
        let dims = (8usize, 4usize, 8usize);
        let grid: ProbeGrid = bake_from_scene(
            lights,
            Vec3::from_array(lights.shadow_center),
            lights.shadow_radius,
            dims,
        );
        let mut bytes: Vec<u8> = Vec::new();
        for probe in &grid.probes {
            for f in [
                probe.irradiance.x,
                probe.irradiance.y,
                probe.irradiance.z,
                probe.validity,
            ] {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        Some(ProbeFrame {
            bytes,
            origin: grid.origin,
            inv_spacing: Vec3::new(
                1.0 / grid.spacing.x.max(1e-6),
                1.0 / grid.spacing.y.max(1e-6),
                1.0 / grid.spacing.z.max(1e-6),
            ),
            dims,
            strength: lights.probe_gi_strength.clamp(0.0, 2.0),
        })
    }

    /// Lights uniform bytes, layout = MESH_SHADER `Lights`
    /// struct exactly. `spot_shadow_indices`/`spot_vps` are
    /// aligned: index i in the list is shadow-array layer i.
    /// `planar` is (planar_vp, max_mip) when the main pass
    /// should sample the reflection (lights.misc.w = 1);
    /// None disables the sample in-shader (planar pass itself,
    /// or planar off) with misc.w = 0.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn lights_uniform_data(
        &self,
        lights: &SceneLights,
        camera: Option<Camera3d>,
        shadows_on: bool,
        width: u32,
        height: u32,
        spot_shadow_indices: &[usize],
        spot_vps: &[Mat4],
        // Atlas UV rects aligned with spot_shadow_indices
        // (None = evicted/no rect, shadow off for that spot).
        spot_rects: &[Option<[f32; 4]>],
        planar: Option<(&Mat4, f32)>,
        // Some = clustered forward with this grid; None =
        // legacy 8+8 uniform lights (planar pass, fallback).
        cluster_grid: Option<&ClusterGrid>,
        probe: Option<&ProbeFrame>,
    ) -> Vec<u8> {
        let quality = lights.quality.clamped();
        let mut data: Vec<u8> = Vec::with_capacity(1408);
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
        push4!([
            lights.fog_height_falloff.max(0.0),
            lights.ground_y,
            lights.clearcoat.clamp(0.0, 2.0),
            lights.clearcoat_roughness.clamp(0.01, 1.0),
        ]);
        push4!([
            (lights.frame_index % 1_000_000) as f32,
            1.0 / quality.shadow_map_size as f32,
            // Atlas texel (increment 2): PCF step in atlas UV.
            1.0 / quality.shadow_atlas_size as f32,
            // misc.w: planar reflection strength (slice C).
            if planar.is_some() { 1.0 } else { 0.0 },
        ]);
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
            // Shadow atlas slot for this spot, -1 = no map.
            let layer = spot_shadow_indices
                .iter()
                .position(|&idx| idx == i)
                .filter(|&pos| spot_rects.get(pos).copied().flatten().is_some())
                .map(|layer| layer as f32)
                .unwrap_or(-1.0);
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
                    push4!([s.inner_cone_degrees.to_radians().cos(), layer, 0.0, 0.0]);
                }
                None => {
                    push4!([0.0; 4]);
                    push4!([0.0; 4]);
                    push4!([0.0, -1.0, 0.0, 0.0]);
                    push4!([1.0, -1.0, 0.0, 0.0]);
                }
            }
        }
        for layer in 0..MAX_SPOT_SHADOWS {
            match spot_vps.get(layer) {
                Some(vp) => {
                    for f in vp {
                        data.extend_from_slice(&f.to_le_bytes());
                    }
                }
                None => {
                    for _ in 0..16 {
                        data.extend_from_slice(&0.0f32.to_le_bytes());
                    }
                }
            }
        }
        // Planar tail: planar_vp + planar_params (slice C).
        match planar {
            Some((vp, max_mip)) => {
                for f in vp {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                push4!([max_mip, lights.ground_y, 0.0, 0.0]);
            }
            None => {
                for f in mat_identity() {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                push4!([0.0, lights.ground_y, 0.0, 0.0]);
            }
        }
        // Increment-2 tail: atlas rects, cluster params,
        // camera forward + probe strength, probe grid params.
        for slot in 0..MAX_SPOT_SHADOWS {
            let rect = spot_rects
                .get(slot)
                .copied()
                .flatten()
                .unwrap_or([0.0, 0.0, 1.0, 1.0]);
            push4!(rect);
        }
        match cluster_grid {
            Some(g) => {
                push4!([
                    1.0,
                    g.tiles_x as f32,
                    g.tiles_y as f32,
                    g.depth_slices as f32
                ]);
                push4!([g.near, g.far, 0.0, 0.0]);
            }
            None => {
                push4!([0.0, 16.0, 9.0, 24.0]);
                push4!([0.1, 400.0, 0.0, 0.0]);
            }
        }
        let forward = camera
            .map(|c| normalize(sub(c.target, c.eye)))
            .unwrap_or([0.0, 0.0, -1.0]);
        push4!([
            forward[0],
            forward[1],
            forward[2],
            probe.map(|p| p.strength).unwrap_or(0.0),
        ]);
        match probe {
            Some(p) => {
                push4!([p.origin.x, p.origin.y, p.origin.z, p.dims.0 as f32]);
                push4!([
                    p.inv_spacing.x,
                    p.inv_spacing.y,
                    p.inv_spacing.z,
                    p.dims.1 as f32
                ]);
                push4!([p.dims.2 as f32, 0.0, 0.0, 0.0]);
            }
            None => {
                push4!([0.0, 0.0, 0.0, 1.0]);
                push4!([1.0, 1.0, 1.0, 1.0]);
                push4!([1.0, 0.0, 0.0, 0.0]);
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
        // v0.21.0: serialize frames (shared uniform arenas).
        let _frame_guard = self.frame_lock.lock().unwrap();
        let frame_start = std::time::Instant::now();
        if width == 0 || height == 0 || width > 3840 || height > 2160 {
            return Err(format!("bad frame size {width}x{height}"));
        }
        let format = target
            .map(|(_, f)| f)
            .unwrap_or(wgpu::TextureFormat::Rgba8Unorm);
        let output_srgb = format.is_srgb();
        let pipelines = self.pipelines(format);
        // Adaptive quality: sender quality is the ceiling,
        // effective quality seeds from the adapter type and
        // walks vs the frame-time EMA (adaptive.rs). The
        // whole frame graph below sizes from the effective
        // quality; eff_lights carries it so spot-shadow
        // selection and the volumetric uniform agree.
        let mut quality = self.adaptive.lock().unwrap().configure_scene(
            lights.quality,
            lights.adaptive,
            &lights.scene_id,
        );
        // Device texture limits cap shadow allocations
        // (llvmpipe GL: 2048 — tier2 atlas 4096 would fail
        // texture creation; GF65-class GPUs allow more).
        let max_tex = self.device.limits().max_texture_dimension_2d;
        quality.shadow_atlas_size = quality.shadow_atlas_size.min(max_tex);
        quality.shadow_map_size = quality.shadow_map_size.min(max_tex);
        quality.spot_shadow_size = quality.spot_shadow_size.min(max_tex);
        self.sync_adaptive_stats();
        let eff_lights = SceneLights {
            quality,
            ..lights.clone()
        };
        let lights = &eff_lights;
        // Internal render resolution: scene + post targets
        // at output*render_scale, composite bilinear-
        // upscales to the output size, HUD quads native.
        // Quad-only frames ignore it (legacy direct path).
        let render_w = ((width as f32 * quality.render_scale).round() as u32).clamp(1, width);
        let render_h = ((height as f32 * quality.render_scale).round() as u32).clamp(1, height);
        let sky = parse_hex_color(SKY_HEX).unwrap();
        let exposure = lights.exposure.clamp(0.05, 8.0);
        // HDR frame graph runs when meshes draw; quad-only
        // frames keep the legacy direct path byte-identical.
        let hdr_on = !draws.is_empty();
        // Planar/volumetric pass decisions (slice C). Planar
        // needs wet surfaces to reflect into, a camera above
        // the plane, and the frame-time auto-off's permission.
        // Volumetrics need a fog medium to march. Quality is
        // the clamped copy (explicit 0 = off preserved).
        let planar_on = hdr_on
            && lights.planar_enabled
            && lights.wetness > 0.01
            && quality.planar_scale > 0.0
            && camera
                .map(|c| c.eye[1] > lights.ground_y + 0.05)
                .unwrap_or(false)
            && self.planar_auto.lock().unwrap().enabled;
        let vol_on = hdr_on
            && lights.volumetric_strength > 0.01
            && lights.fog_density > 0.0
            && quality.volumetric_steps > 0
            && quality.volumetric_scale > 0.0
            && camera.is_some();
        // Viewport uniforms: direct (mode 0, final target) and
        // HDR scene (mode 1, inverse-ACES) in separate buffers
        // — write_buffer cannot interleave with passes.
        for (buffer, mode) in [(&self.uniform, 0.0f32), (&self.uniform_hdr, 1.0f32)] {
            let mut bytes: Vec<u8> = Vec::with_capacity(32);
            for f in [
                width as f32,
                height as f32,
                mode,
                exposure,
                if output_srgb { 1.0 } else { 0.0 },
                0.0,
                0.0,
                0.0,
            ] {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            self.queue.write_buffer(buffer, 0, &bytes);
        }
        let (owned_texture, owned_view) = if target.is_none() {
            let (tex, view) = self.pooled_target(
                "sevyn-game-frame",
                width,
                height,
                format,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            );
            (Some(tex), Some(view))
        } else {
            (None, None)
        };
        let view: &wgpu::TextureView = match target {
            Some((view, _)) => view,
            None => owned_view.as_ref().unwrap(),
        };
        // --- HDR scene targets (frame graph step 3) ---
        // hdr/hdr2: linear HDR ping-pong pair (SSAO ->
        // volumetrics -> motion blur swap current). normal:
        // world normal + roughness. velocity: NDC delta.
        // linear_depth: Euclidean view distance, sky 30000
        // (shared B/C attachment). depth: sampled Depth32Float.
        // v0.20.0: pooled (was 6 create_texture/frame).
        // COPY_SRC: TAA history seeding copies HDR+depth out.
        let make_target = |label: &'static str, fmt: wgpu::TextureFormat| {
            self.pooled_target(
                label,
                render_w,
                render_h,
                fmt,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            )
        };
        let scene_targets = if hdr_on {
            Some((
                make_target("sevyn-game-hdr", HDR_FORMAT),
                make_target("sevyn-game-hdr-pingpong", HDR_FORMAT),
                make_target("sevyn-game-normal", NORMAL_FORMAT),
                make_target("sevyn-game-velocity", VELOCITY_FORMAT),
                make_target("sevyn-game-linear-depth", LINEAR_DEPTH_FORMAT),
                make_target("sevyn-game-depth", wgpu::TextureFormat::Depth32Float),
            ))
        } else {
            None
        };
        let (hdr_view, hdr2_view, normal_view, velocity_view, linear_depth_view, depth_view) =
            match &scene_targets {
                Some(((_, h), (_, h2), (_, n), (_, v), (_, l), (_, d))) => {
                    (Some(h), Some(h2), Some(n), Some(v), Some(l), Some(d))
                }
                None => (None, None, None, None, None, None),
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

        // --- Shadow maps (frame graph step 1) ---
        let casters_exist = draws.iter().any(|d| d.cast_shadow && !d.wireframe);
        let shadows_on = lights.shadows_enabled() && casters_exist;
        let eye0 = camera.map(|c| c.eye).unwrap_or([0.0, 0.0, 5.0]);
        let spot_shadow_indices: Vec<usize> = if casters_exist {
            // Importance-sorted selection (v0.24.0).
            lights.spot_shadow_indices_from(eye0)
        } else {
            Vec::new()
        };
        let spot_vps: Vec<Mat4> = spot_shadow_indices
            .iter()
            .map(|&i| spot_shadow_view_proj(&lights.spots[i]))
            .collect();
        // v0.20.0: pooled; 1x1 when no directional shadow
        // (was a full 2048^2 depth alloc every frame even
        // with shadows off — shader gates on dir_color.w).
        let shadow_edge = if shadows_on {
            quality.shadow_map_size
        } else {
            1
        };
        let (_shadow_texture, shadow_view) = self.pooled_target(
            "sevyn-game-shadow-map",
            shadow_edge,
            shadow_edge,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        // Spot shadow ATLAS (increment 2): one depth texture,
        // shelf-packed rects (clustered.rs ShadowAtlas) sized
        // spot_shadow_size, importance = intensity/distance^2
        // to the camera. Allocation order is importance order;
        // a spot that cannot pack (or is evicted) gets no rect
        // and shades unshadowed — counted in FrameStats.
        // Empty atlas = 1x1 (v0.20.0): no shadow-casting
        // spots must not allocate/clear a 2048^2 atlas.
        let atlas_edge = if spot_shadow_indices.is_empty() {
            1
        } else {
            quality.shadow_atlas_size
        };
        let (_spot_shadow_texture, spot_shadow_view) = self.pooled_target(
            "sevyn-game-spot-shadow-atlas",
            atlas_edge,
            atlas_edge,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let mut atlas = ShadowAtlas::new(quality.shadow_atlas_size);
        let mut alloc_order: Vec<usize> = (0..spot_shadow_indices.len()).collect();
        alloc_order.sort_by(|&a, &b| {
            let imp = |slot: usize| {
                let sl = &lights.spots[spot_shadow_indices[slot]];
                let d = sub(sl.position, eye0);
                sl.intensity / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1.0)
            };
            imp(b)
                .partial_cmp(&imp(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut spot_rects_px: Vec<Option<crate::clustered::AtlasRect>> =
            vec![None; spot_shadow_indices.len()];
        let mut atlas_evictions = 0u32;
        for slot in alloc_order {
            let sl = &lights.spots[spot_shadow_indices[slot]];
            let d = sub(sl.position, eye0);
            let importance = sl.intensity / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1.0);
            match atlas.allocate(
                slot as u32,
                quality.spot_shadow_size,
                quality.spot_shadow_size,
                importance,
            ) {
                Some((rect, evicted)) => {
                    spot_rects_px[slot] = Some(rect);
                    if let Some(victim) = evicted {
                        spot_rects_px[victim as usize] = None;
                        atlas_evictions += 1;
                    }
                }
                None => {
                    atlas_evictions += 1;
                }
            }
        }
        let atlas_size_f = quality.shadow_atlas_size as f32;
        let spot_rects: Vec<Option<[f32; 4]>> = spot_rects_px
            .iter()
            .map(|r| {
                r.map(|rect| {
                    [
                        rect.x as f32 / atlas_size_f,
                        rect.y as f32 / atlas_size_f,
                        rect.w as f32 / atlas_size_f,
                        rect.h as f32 / atlas_size_f,
                    ]
                })
            })
            .collect();
        let spot_slots: std::collections::HashMap<usize, usize> = spot_shadow_indices
            .iter()
            .enumerate()
            .filter(|(slot, _)| spot_rects_px[*slot].is_some())
            .map(|(slot, &idx)| (idx, slot))
            .collect();
        // Clustered forward + probe GI frame data (increment
        // 2). Clustered needs a camera; quad-only frames and
        // clustered_enabled=false take the legacy path.
        let cluster_frame =
            match camera {
                Some(cam) if hdr_on && quality.clustered_enabled => Some(
                    Self::build_cluster_frame(lights, cam, render_w, render_h, &spot_slots),
                ),
                _ => None,
            };
        let probe_frame = if hdr_on {
            Self::build_probe_frame(lights)
        } else {
            None
        };
        let storage_buffer = |label: &str, bytes: &[u8]| {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len().max(16) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !bytes.is_empty() {
                self.queue.write_buffer(&buf, 0, bytes);
            }
            buf
        };
        let cluster_lights_buf = storage_buffer(
            "cluster-lights",
            cluster_frame
                .as_ref()
                .map(|c| c.lights_bytes.as_slice())
                .unwrap_or(&[0u8; 64]),
        );
        let cluster_offsets_buf = storage_buffer(
            "cluster-offsets",
            cluster_frame
                .as_ref()
                .map(|c| c.offsets_bytes.as_slice())
                .unwrap_or(&[0u8; 8]),
        );
        let cluster_indices_buf = storage_buffer(
            "cluster-indices",
            cluster_frame
                .as_ref()
                .map(|c| c.indices_bytes.as_slice())
                .unwrap_or(&[0u8; 4]),
        );
        let probe_buf = storage_buffer(
            "probe-grid",
            probe_frame
                .as_ref()
                .map(|p| p.bytes.as_slice())
                .unwrap_or(&[0u8; 16]),
        );

        // Planar reflection target + matrix (slice C, step 2;
        // rendered after shadows, before the main scene).
        let aspect0 = render_w as f32 / render_h as f32;
        let planar_target = if planar_on {
            Some(
                self.rv
                    .create_planar(&self.device, render_w, render_h, quality.planar_scale),
            )
        } else {
            None
        };
        let planar_vp = if planar_on {
            Some(planar_view_proj(&camera.unwrap(), aspect0, lights.ground_y))
        } else {
            None
        };
        // Lights bind groups (group 1): main (samples the
        // planar target when on) and planar-pass (mirrored
        // camera position, planar sample disabled, no
        // recursion). Uniform buffers kept alive to submit.
        let mut lights_uniforms: Vec<wgpu::Buffer> = Vec::new();
        let make_lights_bind =
            |data: Vec<u8>, planar_view: &wgpu::TextureView, uniforms: &mut Vec<wgpu::Buffer>| {
                let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("lights-uniform"),
                    size: data.len() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue.write_buffer(&uniform, 0, &data);
                let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("lights-bind"),
                    layout: &self.lights_bind_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&shadow_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&spot_shadow_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(planar_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&self.rv.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: cluster_lights_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: cluster_offsets_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: cluster_indices_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: probe_buf.as_entire_binding(),
                        },
                    ],
                });
                uniforms.push(uniform);
                bind
            };
        let main_planar = match (&planar_vp, &planar_target) {
            (Some(vp), Some(t)) => Some((vp, (t.mips - 1) as f32)),
            _ => None,
        };
        let lights_data = self.lights_uniform_data(
            lights,
            camera,
            shadows_on,
            render_w,
            render_h,
            &spot_shadow_indices,
            &spot_vps,
            &spot_rects,
            main_planar,
            cluster_frame.as_ref().map(|c| &c.grid),
            probe_frame.as_ref(),
        );
        let lights_bind = make_lights_bind(
            lights_data,
            planar_target
                .as_ref()
                .map(|t| &t.view)
                .unwrap_or(&self.black_hdr_texture),
            &mut lights_uniforms,
        );
        let planar_lights_bind = match (&planar_target, camera) {
            (Some(t), Some(cam)) => {
                let mirrored = mirrored_camera(&cam, lights.ground_y);
                // Planar pass shades legacy 8+8 lights (cluster
                // assignment is for the main camera frustum);
                // probe GI is world-space and stays on.
                let data = self.lights_uniform_data(
                    lights,
                    Some(mirrored),
                    shadows_on,
                    t.width,
                    t.height,
                    &spot_shadow_indices,
                    &spot_vps,
                    &spot_rects,
                    None,
                    None,
                    probe_frame.as_ref(),
                );
                Some(make_lights_bind(
                    data,
                    &self.black_hdr_texture,
                    &mut lights_uniforms,
                ))
            }
            _ => None,
        };

        // Prepare mesh draws. Shadow binds are per shadow map:
        // index 0 = directional (when on), then one per spot
        // shadow layer, in spot_vps order.
        struct Prepared<'a> {
            draw: &'a MeshDraw<'a>,
            gpu: Arc<GpuModel>,
            bind_groups: Vec<wgpu::BindGroup>,
            /// Dynamic offsets into the mesh uniform arena.
            offsets: Vec<u32>,
            planar_offsets: Vec<Option<u32>>,
            shadow_binds: Vec<Vec<Option<wgpu::BindGroup>>>,
            shadow_offsets: Vec<Vec<Option<u32>>>,
            _uniforms: Vec<wgpu::Buffer>,
            blend: bool,
            visible: bool,
            planar_visible: bool,
        }
        let aspect = render_w as f32 / render_h as f32;
        // TAA plan (temporal.rs): jitter only once history
        // exists at this render size — the seed frame renders
        // unjittered (single-frame renders stay byte-stable),
        // accumulation starts frame two. A frame-index rewind
        // or large jump is a cut: history invalidates.
        let taa_on = hdr_on && quality.taa_enabled && camera.is_some();
        let (taa_history_valid, taa_frames_since_reset) = if taa_on {
            let hist = self.taa_history.lock().unwrap();
            match hist.as_ref() {
                Some(h) if h.valid && h.width == render_w && h.height == render_h => {
                    let continuous = match h.last_frame_index {
                        None => true,
                        Some(last) => {
                            lights.frame_index >= last && lights.frame_index - last <= 120
                        }
                    };
                    if continuous {
                        (true, h.frames_since_reset)
                    } else {
                        (false, 0)
                    }
                }
                _ => (false, 0),
            }
        } else {
            (false, 0)
        };
        let view_proj = camera.map(|c| {
            if taa_on && taa_history_valid {
                let jitter = crate::temporal::jitter_offset_pixels(
                    lights.frame_index,
                    crate::temporal::jitter_phase_count(quality.render_scale),
                );
                crate::temporal::jittered_view_proj(&c, aspect, jitter, render_w, render_h)
            } else {
                c.view_proj(aspect)
            }
        });
        let vel_view_proj = camera.map(|c| c.view_proj(aspect));
        // Previous-frame view-projection (velocity, slice B):
        // equals view_proj for a static camera.
        let prev_view_proj = camera.map(|c| c.prev_view_proj(aspect));
        let shadow_vp = lights.shadow_view_proj();
        let mut shadow_vps: Vec<Mat4> = Vec::new();
        if shadows_on {
            shadow_vps.push(shadow_vp);
        }
        shadow_vps.extend_from_slice(&spot_vps);
        // v0.21.0 draw preparation: frustum-culled, uniforms
        // packed into arenas at dynamic offsets, bind groups
        // cached for GPU-cached models, shadow binds only for
        // casters visible to that shadow map. Culled draws
        // stay in `prepared` as markers (visible=false) so
        // the painter quad interleave by sort_z is unchanged.
        let main_planes = view_proj.map(|vp| frustum_planes(&vp));
        let planar_planes = planar_vp.map(|vp| frustum_planes(&vp));
        let shadow_planes: Vec<[[f32; 4]; 6]> = shadow_vps.iter().map(frustum_planes).collect();
        let align = self
            .device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(16) as u64;
        let mesh_stride = MESH_UNIFORM_BYTES.div_ceil(align) * align;
        let shadow_stride = SHADOW_UNIFORM_BYTES.div_ceil(align) * align;
        // Upper-bound slot counts size the arenas once.
        let total_submeshes: usize = draws.iter().map(|d| d.model.meshes.len()).sum();
        let mesh_arena = self.arena_buffer(
            &self.mesh_arena,
            mesh_stride * (total_submeshes as u64 * 2).max(1),
            0,
            "mesh-uniform-arena",
        );
        let shadow_arena = self.arena_buffer(
            &self.shadow_arena,
            shadow_stride * (total_submeshes as u64 * shadow_vps.len() as u64).max(1),
            1,
            "shadow-uniform-arena",
        );
        let mut mesh_bytes: Vec<u8> = Vec::new();
        let mut shadow_bytes: Vec<u8> = Vec::new();
        let push_mesh_uniform = |bytes: &mut Vec<u8>, data: &[u8]| -> u32 {
            let offset = bytes.len() as u32;
            bytes.extend_from_slice(data);
            bytes.resize(offset as usize + mesh_stride as usize, 0);
            offset
        };
        let mut prepared: Vec<Prepared> = Vec::with_capacity(draws.len());
        let mut draws_culled = 0u32;
        for draw in draws {
            let visible = main_planes
                .map(|p| sphere_in_frustum(&p, draw.model, &draw.transform))
                .unwrap_or(true);
            let planar_visible = planar_planes
                .map(|p| !draw.wireframe && sphere_in_frustum(&p, draw.model, &draw.transform))
                .unwrap_or(false);
            let shadow_visible: Vec<bool> = if draw.cast_shadow && !draw.wireframe {
                shadow_planes
                    .iter()
                    .map(|p| sphere_in_frustum(p, draw.model, &draw.transform))
                    .collect()
            } else {
                vec![false; shadow_vps.len()]
            };
            if !visible {
                draws_culled += 1;
            }
            let gpu = self.gpu_model(draw);
            let blend = gpu
                .submeshes
                .iter()
                .any(|s| s.alpha_mode == AlphaMode::Blend);
            if !visible && !planar_visible && !shadow_visible.iter().any(|v| *v) {
                prepared.push(Prepared {
                    draw,
                    gpu,
                    bind_groups: Vec::new(),
                    offsets: Vec::new(),
                    planar_offsets: Vec::new(),
                    shadow_binds: Vec::new(),
                    shadow_offsets: Vec::new(),
                    _uniforms: Vec::new(),
                    blend,
                    visible: false,
                    planar_visible: false,
                });
                continue;
            }
            let mvp = mat_mul(&view_proj.unwrap(), &draw.transform);
            let vel_mvp = mat_mul(&vel_view_proj.unwrap(), &draw.transform);
            let prev_mvp = mat_mul(
                &prev_view_proj.unwrap(),
                &draw.prev_transform.unwrap_or(draw.transform),
            );
            let planar_mvp = planar_vp.map(|vp| mat_mul(&vp, &draw.transform));
            let mut bind_groups = Vec::with_capacity(gpu.submeshes.len());
            let mut offsets = Vec::with_capacity(gpu.submeshes.len());
            let mut planar_offsets = Vec::with_capacity(gpu.submeshes.len());
            let mut shadow_binds: Vec<Vec<Option<wgpu::BindGroup>>> =
                shadow_vps.iter().map(|_| Vec::new()).collect();
            let mut shadow_offsets: Vec<Vec<Option<u32>>> =
                shadow_vps.iter().map(|_| Vec::new()).collect();
            let mut uniforms = Vec::new();
            for (si, sub) in gpu.submeshes.iter().enumerate() {
                let palette_mats: Option<&Vec<Mat4>> = sub
                    .skin
                    .and_then(|skin| draw.skin_palettes.get(skin))
                    .filter(|mats| !mats.is_empty());
                let skin_enabled = palette_mats.is_some();
                let palette_buf: Option<wgpu::Buffer> = palette_mats.map(|mats| {
                    let mut palette_bytes: Vec<u8> = Vec::new();
                    for m in mats {
                        for f in m {
                            palette_bytes.extend_from_slice(&f.to_le_bytes());
                        }
                    }
                    let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("bone-palette"),
                        size: palette_bytes.len() as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    self.queue.write_buffer(&buf, 0, &palette_bytes);
                    buf
                });
                // Negative mip bias scaled by render_scale
                // (v0.24.0): TAA jitter accumulation super-
                // samples texture detail, so biasing toward
                // sharper mips recovers the detail DRS
                // downscale + bilinear upscale softens.
                // log2(scale) at DRS scales, -0.5 at native
                // with TAA on, 0 with TAA off / planar pass.
                let mip_bias = if quality.taa_enabled {
                    (quality.render_scale.max(0.05).log2() - 0.5).clamp(-1.5, 0.0)
                } else {
                    0.0
                };
                let make_data =
                    |bind_mvp: &Mat4, bind_prev_mvp: &Mat4, bind_vel_mvp: &Mat4, bias: f32| {
                        let mut data: Vec<u8> = Vec::with_capacity(MESH_UNIFORM_BYTES as usize);
                        for f in bind_mvp.iter().chain(draw.transform.iter()) {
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
                            if skin_enabled { 1.0f32 } else { 0.0 },
                            bias,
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
                        for f in bind_prev_mvp {
                            data.extend_from_slice(&f.to_le_bytes());
                        }
                        for f in bind_vel_mvp {
                            data.extend_from_slice(&f.to_le_bytes());
                        }
                        data
                    };
                bind_groups.push(self.mesh_bind_group(
                    &mesh_arena,
                    draw.cache_key,
                    si,
                    sub,
                    palette_buf.as_ref(),
                ));
                offsets.push(push_mesh_uniform(
                    &mut mesh_bytes,
                    &make_data(&mvp, &prev_mvp, &vel_mvp, mip_bias),
                ));
                planar_offsets.push(if planar_visible {
                    planar_mvp.map(|pmvp| {
                        push_mesh_uniform(&mut mesh_bytes, &make_data(&pmvp, &pmvp, &pmvp, 0.0))
                    })
                } else {
                    None
                });
                for (map_idx, vp) in shadow_vps.iter().enumerate() {
                    if shadow_visible[map_idx] && sub.alpha_mode != AlphaMode::Blend {
                        let light_mvp = mat_mul(vp, &draw.transform);
                        let mut sdata: Vec<u8> = Vec::with_capacity(SHADOW_UNIFORM_BYTES as usize);
                        for f in light_mvp {
                            sdata.extend_from_slice(&f.to_le_bytes());
                        }
                        for f in [if skin_enabled { 1.0f32 } else { 0.0 }, 0.0, 0.0, 0.0] {
                            sdata.extend_from_slice(&f.to_le_bytes());
                        }
                        let offset = shadow_bytes.len() as u32;
                        shadow_bytes.extend_from_slice(&sdata);
                        shadow_bytes.resize(offset as usize + shadow_stride as usize, 0);
                        shadow_offsets[map_idx].push(Some(offset));
                        shadow_binds[map_idx].push(Some(self.shadow_bind_group(
                            &shadow_arena,
                            draw.cache_key,
                            si,
                            palette_buf.as_ref(),
                        )));
                    } else {
                        shadow_offsets[map_idx].push(None);
                        shadow_binds[map_idx].push(None);
                    }
                }
                if let Some(buf) = palette_buf {
                    uniforms.push(buf);
                }
            }
            prepared.push(Prepared {
                draw,
                gpu,
                bind_groups,
                offsets,
                planar_offsets,
                shadow_binds,
                shadow_offsets,
                _uniforms: uniforms,
                blend,
                visible,
                planar_visible,
            });
        }
        if !mesh_bytes.is_empty() {
            self.queue.write_buffer(&mesh_arena, 0, &mesh_bytes);
        }
        if !shadow_bytes.is_empty() {
            self.queue.write_buffer(&shadow_arena, 0, &shadow_bytes);
        }
        {
            let mut stats = self.stats.lock().unwrap();
            stats.draws_culled = draws_culled;
            stats.draws_submitted = prepared.iter().filter(|p| p.visible).count() as u32;
            stats.submeshes_submitted = prepared
                .iter()
                .filter(|p| p.visible)
                .map(|p| p.gpu.submeshes.len() as u32)
                .sum();
        }
        // Increment-2 frame stats (declared counts).
        {
            let mut stats = self.stats.lock().unwrap();
            stats.cluster_lights = cluster_frame.as_ref().map(|c| c.count as u32).unwrap_or(0);
            stats.cluster_overflow = cluster_frame
                .as_ref()
                .map(|c| c.overflow as u32)
                .unwrap_or(0);
            stats.spot_shadows_active = spot_rects_px.iter().filter(|r| r.is_some()).count() as u32;
            stats.atlas_evictions = atlas_evictions;
            stats.probe_gi_active = probe_frame.is_some();
            stats.gpu_skinned_submeshes = draws
                .iter()
                .map(|d| {
                    d.model
                        .meshes
                        .iter()
                        .filter(|m| {
                            m.is_skinned()
                                && m.skin
                                    .and_then(|skin| d.skin_palettes.get(skin))
                                    .map(|p| !p.is_empty())
                                    .unwrap_or(false)
                        })
                        .count() as u32
                })
                .sum();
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
        // Uniform buffers / scratch textures from slice B/C
        // module passes, kept alive until submit.
        let mut slice_keepalive: Vec<wgpu::Buffer> = Vec::new();
        let mut slice_textures: Vec<wgpu::Texture> = Vec::new();

        // Shadow passes first: directional map, then ONE
        // atlas pass for all spot rects (viewport+scissor per
        // rect; a single clear — per-rect clears would erase
        // neighbouring rects, WebGPU clears are unscoped).
        let shadow_start = std::time::Instant::now();
        let draw_casters = |pass: &mut wgpu::RenderPass, map_idx: usize| {
            pass.set_pipeline(&self.shadow_pipeline);
            for prep in &prepared {
                if !prep.draw.cast_shadow || prep.draw.wireframe {
                    continue;
                }
                for (si, sub) in prep.gpu.submeshes.iter().enumerate() {
                    if sub.alpha_mode == AlphaMode::Blend {
                        continue;
                    }
                    // v0.21.0: None = caster culled from this
                    // shadow map (or draw fully culled).
                    let (Some(bind), Some(offset)) = (
                        prep.shadow_binds
                            .get(map_idx)
                            .and_then(|v| v.get(si))
                            .and_then(|b| b.as_ref()),
                        prep.shadow_offsets
                            .get(map_idx)
                            .and_then(|v| v.get(si))
                            .and_then(|o| *o),
                    ) else {
                        continue;
                    };
                    pass.set_bind_group(0, bind, &[offset]);
                    pass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                    pass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..sub.index_count, 0, 0..1);
                }
            }
        };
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
            draw_casters(&mut pass, 0);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-game-spot-shadow-atlas"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &spot_shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let base = if shadows_on { 1 } else { 0 };
            for (slot, rect) in spot_rects_px.iter().enumerate() {
                let Some(rect) = rect else { continue };
                pass.set_viewport(
                    rect.x as f32,
                    rect.y as f32,
                    rect.w as f32,
                    rect.h as f32,
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(rect.x, rect.y, rect.w, rect.h);
                draw_casters(&mut pass, base + slot);
            }
        }
        let shadow_ms = shadow_start.elapsed().as_secs_f32() * 1000.0;

        // --- Planar reflection (step 2, slice C) ---
        // Mirrored camera + oblique plane clip, scene geometry
        // only (no quads/HUD, no wireframe, no volumetrics),
        // linear HDR into Rgba16Float mip 0 + dummy MRT
        // attachments, then mip chain for roughness blur.
        let scene_start = std::time::Instant::now();
        if let (Some(target), Some(planar_bind)) = (&planar_target, &planar_lights_bind) {
            let clear = if lights.fog_density > 0.0 {
                wgpu::Color {
                    r: lights.fog_color[0] as f64,
                    g: lights.fog_color[1] as f64,
                    b: lights.fog_color[2] as f64,
                    a: 1.0,
                }
            } else {
                wgpu::Color {
                    r: (lights.ambient_sky[0] * lights.ambient_intensity * 0.5) as f64,
                    g: (lights.ambient_sky[1] * lights.ambient_intensity * 0.5) as f64,
                    b: (lights.ambient_sky[2] * lights.ambient_intensity * 0.5) as f64,
                    a: 1.0,
                }
            };
            // Dummy normal/velocity/linear-depth attachments at
            // planar res (fs_mesh MRT locations 1-3; unused).
            let mut dummy_views: Vec<wgpu::TextureView> = Vec::new();
            for (label, fmt) in [
                ("sevyn-planar-normal", NORMAL_FORMAT),
                ("sevyn-planar-velocity", VELOCITY_FORMAT),
                ("sevyn-planar-linear-depth", LINEAR_DEPTH_FORMAT),
            ] {
                let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: target.width,
                        height: target.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: fmt,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                dummy_views.push(tex.create_view(&Default::default()));
                slice_textures.push(tex);
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sevyn-planar-reflection"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &target.mip_views[0],
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(clear),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &dummy_views[0],
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &dummy_views[1],
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &dummy_views[2],
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: SKY_LINEAR_DEPTH,
                                    g: 0.0,
                                    b: 0.0,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &target.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_bind_group(1, planar_bind, &[]);
                for &mi in &mesh_order {
                    let prep = &prepared[mi];
                    if prep.draw.wireframe || !prep.planar_visible {
                        continue;
                    }
                    for (si, sub) in prep.gpu.submeshes.iter().enumerate() {
                        let Some(offset) = prep.planar_offsets[si] else {
                            continue;
                        };
                        let pipeline = if sub.double_sided {
                            &pipelines.mesh_double
                        } else {
                            &pipelines.mesh
                        };
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, &prep.bind_groups[si], &[offset]);
                        pass.set_vertex_buffer(0, sub.vertex_buf.slice(..));
                        pass.set_index_buffer(sub.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..sub.index_count, 0, 0..1);
                    }
                }
            }
            slice_keepalive.extend(self.rv.encode_planar_mips(
                &self.device,
                &self.queue,
                &mut encoder,
                target,
            ));
        }

        // --- Main scene (step 3) ---
        let sky_clear = wgpu::Color {
            r: sky[0] as f64,
            g: sky[1] as f64,
            b: sky[2] as f64,
            a: 1.0,
        };
        if hdr_on {
            let hdr_view = hdr_view.unwrap();
            let hdr2_view = hdr2_view.unwrap();
            let normal_view = normal_view.unwrap();
            let velocity_view = velocity_view.unwrap();
            let linear_depth_view = linear_depth_view.unwrap();
            let depth_view = depth_view.unwrap();
            // Clear pass: HDR to sky (inverse-ACES compensated
            // so composite returns the authored sky colour),
            // normal to (0,0,0,rough=1) sky marker, velocity 0,
            // linear depth sky sentinel, depth 1. All later
            // scene passes Load.
            let sky_hdr = [
                inverse_aces(srgb_to_linear(sky[0])) / exposure,
                inverse_aces(srgb_to_linear(sky[1])) / exposure,
                inverse_aces(srgb_to_linear(sky[2])) / exposure,
            ];
            {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sevyn-game-hdr-clear"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: hdr_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: sky_hdr[0] as f64,
                                    g: sky_hdr[1] as f64,
                                    b: sky_hdr[2] as f64,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: normal_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.0,
                                    g: 0.0,
                                    b: 0.0,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: velocity_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: linear_depth_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: SKY_LINEAR_DEPTH,
                                    g: 0.0,
                                    b: 0.0,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
            // Painter interleave: quad batches + mesh draws by
            // z, all into HDR. Quads after the last mesh draw
            // are the HUD suffix (post-composite, below).
            // v0.21.0: ONE mesh render pass for the whole
            // scene (was: begin_render_pass per draw — 235
            // passes/frame Underground). The pass only breaks
            // when a painter quad batch interleaves.
            let mut quad_at = 0usize;
            let mut mesh_pass: Option<wgpu::RenderPass<'static>> = None;
            for &mi in &mesh_order {
                let prep = &prepared[mi];
                let mut to = quad_at;
                while to < instances.len() && instances[to].z <= prep.draw.sort_z {
                    to += 1;
                }
                if to > quad_at {
                    drop(mesh_pass.take());
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("sevyn-game-quads-hdr"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: hdr_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: normal_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: velocity_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: linear_depth_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    pass.set_pipeline(&pipelines.quad_hdr);
                    pass.set_bind_group(0, &self.bind_group_hdr, &[]);
                    pass.set_vertex_buffer(0, instance_buf.slice(..));
                    pass.draw(0..6, quad_at as u32..to as u32);
                }
                quad_at = to;
                if !prep.visible {
                    continue;
                }
                if mesh_pass.is_none() {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("sevyn-game-mesh"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: hdr_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: normal_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: velocity_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: linear_depth_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    pass.set_bind_group(1, &lights_bind, &[]);
                    // forget_lifetime: pass must survive loop
                    // iterations; dropped before any other
                    // encoder use (quad batch / scene end).
                    mesh_pass = Some(pass.forget_lifetime());
                }
                let pass = mesh_pass.as_mut().unwrap();
                for (si, sub) in prep.gpu.submeshes.iter().enumerate() {
                    let pipeline = if prep.draw.wireframe {
                        &pipelines.wire
                    } else if sub.double_sided {
                        &pipelines.mesh_double
                    } else {
                        &pipelines.mesh
                    };
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &prep.bind_groups[si], &[prep.offsets[si]]);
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
            drop(mesh_pass);
            let scene_ms = scene_start.elapsed().as_secs_f32() * 1000.0;
            let post_start = std::time::Instant::now();
            // --- Post: SSAO (4) -> volumetrics (5) -> motion
            // blur (6), HDR ping-pong. Each pass that runs
            // swaps which HDR target is current; bloom and
            // composite sample the current one.
            let hdr_views: [&wgpu::TextureView; 2] = [hdr_view, hdr2_view];
            let mut hdr_current = 0usize;
            {
                let cam = camera.expect("mesh draws require a camera");
                let settings = crate::postfx::PostFxSettings {
                    shutter_scale: lights.motion_blur_shutter,
                    ssr_strength: lights.ssr_strength,
                    // SSR early-outs up-facing pixels the
                    // planar pass already reflects (v0.24.0).
                    planar_active: planar_on,
                    frame_index: lights.frame_index,
                    ..Default::default()
                };
                if self.postfx.apply_ssao(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    hdr_views[hdr_current],
                    hdr_views[1 - hdr_current],
                    linear_depth_view,
                    normal_view,
                    render_w,
                    render_h,
                    &cam,
                    &quality,
                    &settings,
                ) {
                    hdr_current = 1 - hdr_current;
                }
                if vol_on {
                    let (vtex, vview, vw, vh) = self.rv.create_volumetric(
                        &self.device,
                        render_w,
                        render_h,
                        quality.volumetric_scale,
                    );
                    // Raymarch uniform reads quality steps from
                    // lights; hand it the clamped quality.
                    let vol_lights = SceneLights {
                        quality,
                        ..lights.clone()
                    };
                    let frame = VolumetricFrame {
                        lights: &vol_lights,
                        camera: cam,
                        aspect,
                        width: render_w,
                        height: render_h,
                        vol_width: vw,
                        vol_height: vh,
                        shadows_on,
                        spot_shadow_indices: &spot_shadow_indices,
                        spot_vps: &spot_vps,
                        spot_rects: &spot_rects,
                    };
                    slice_keepalive.extend(self.rv.encode_volumetric(
                        &self.device,
                        &self.queue,
                        &mut encoder,
                        &frame,
                        linear_depth_view,
                        &shadow_view,
                        &self.shadow_sampler,
                        &spot_shadow_view,
                        &vview,
                    ));
                    slice_keepalive.extend(self.rv.encode_volumetric_composite(
                        &self.device,
                        &self.queue,
                        &mut encoder,
                        &frame,
                        hdr_views[hdr_current],
                        &vview,
                        linear_depth_view,
                        hdr_views[1 - hdr_current],
                        HDR_FORMAT,
                        false, // linear HDR composite, pre-motion-blur/pre-bloom
                    ));
                    slice_textures.push(vtex);
                    hdr_current = 1 - hdr_current;
                }
                // SSR (increment 2) after volumetrics, before
                // TAA so temporal accumulation smooths it.
                let ssr_ran = self.postfx.apply_ssr(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    hdr_views[hdr_current],
                    hdr_views[1 - hdr_current],
                    linear_depth_view,
                    normal_view,
                    render_w,
                    render_h,
                    &cam,
                    &quality,
                    &settings,
                );
                if ssr_ran {
                    hdr_current = 1 - hdr_current;
                }
                self.stats.lock().unwrap().ssr_active = ssr_ran;
                // TAA resolve (Step 2) after volumetrics,
                // before motion blur: history reprojects
                // through the same velocity attachment.
                if taa_on {
                    let mut hist_guard = self.taa_history.lock().unwrap();
                    let needs_alloc = match hist_guard.as_ref() {
                        Some(h) => h.width != render_w || h.height != render_h,
                        None => true,
                    };
                    if needs_alloc {
                        let make_hist = |label: &str, fmt: wgpu::TextureFormat| {
                            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                                label: Some(label),
                                size: wgpu::Extent3d {
                                    width: render_w,
                                    height: render_h,
                                    depth_or_array_layers: 1,
                                },
                                mip_level_count: 1,
                                sample_count: 1,
                                dimension: wgpu::TextureDimension::D2,
                                format: fmt,
                                usage: wgpu::TextureUsages::TEXTURE_BINDING
                                    | wgpu::TextureUsages::COPY_DST,
                                view_formats: &[],
                            });
                            let view = tex.create_view(&Default::default());
                            (tex, view)
                        };
                        let (color, color_view) = make_hist("sevyn-game-taa-history", HDR_FORMAT);
                        let (depth, depth_view) =
                            make_hist("sevyn-game-taa-history-depth", LINEAR_DEPTH_FORMAT);
                        *hist_guard = Some(TaaHistory {
                            color,
                            color_view,
                            depth,
                            depth_view,
                            width: render_w,
                            height: render_h,
                            valid: false,
                            frames_since_reset: 0,
                            last_frame_index: None,
                        });
                    }
                    let hist = hist_guard.as_mut().unwrap();
                    if self.postfx.apply_taa(
                        &self.device,
                        &self.queue,
                        &mut encoder,
                        hdr_views[hdr_current],
                        hdr_views[1 - hdr_current],
                        &hist.color_view,
                        &hist.depth_view,
                        velocity_view,
                        linear_depth_view,
                        render_w,
                        render_h,
                        &quality,
                        taa_frames_since_reset,
                        taa_history_valid,
                    ) {
                        hdr_current = 1 - hdr_current;
                        // Seed next frame's history from the
                        // resolved HDR + this frame's depth.
                        if let Some(targets) = &scene_targets {
                            let src_color = if hdr_current == 0 {
                                &targets.0 .0
                            } else {
                                &targets.1 .0
                            };
                            let extent = wgpu::Extent3d {
                                width: render_w,
                                height: render_h,
                                depth_or_array_layers: 1,
                            };
                            encoder.copy_texture_to_texture(
                                wgpu::TexelCopyTextureInfo {
                                    texture: src_color,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::TexelCopyTextureInfo {
                                    texture: &hist.color,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                extent,
                            );
                            encoder.copy_texture_to_texture(
                                wgpu::TexelCopyTextureInfo {
                                    texture: &targets.4 .0,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::TexelCopyTextureInfo {
                                    texture: &hist.depth,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                extent,
                            );
                        }
                        hist.valid = true;
                        hist.frames_since_reset = if taa_history_valid {
                            taa_frames_since_reset + 1
                        } else {
                            1
                        };
                        hist.last_frame_index = Some(lights.frame_index);
                        let mut stats = self.stats.lock().unwrap();
                        stats.taa_active = true;
                        stats.taa_history_valid = taa_history_valid;
                        stats.taa_frames_since_reset = hist.frames_since_reset;
                    }
                }
                if self.postfx.apply_motion_blur(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    hdr_views[hdr_current],
                    hdr_views[1 - hdr_current],
                    velocity_view,
                    linear_depth_view,
                    render_w,
                    render_h,
                    &cam,
                    &quality,
                    &settings,
                ) {
                    hdr_current = 1 - hdr_current;
                }
            }
            let hdr_current_view: &wgpu::TextureView = hdr_views[hdr_current];
            // --- Bloom (step 7) + composite (step 8) ---
            let mut post_uniforms: Vec<wgpu::Buffer> = Vec::new();
            let post_pass = |encoder: &mut wgpu::CommandEncoder,
                             pipeline: &wgpu::RenderPipeline,
                             src: &wgpu::TextureView,
                             bloom_src: &wgpu::TextureView,
                             dst: &wgpu::TextureView,
                             texel: [f32; 2],
                             amount: f32,
                             sharpen: f32,
                             extra: [f32; 4],
                             load: wgpu::LoadOp<wgpu::Color>,
                             uniforms: &mut Vec<wgpu::Buffer>| {
                let mut data: Vec<u8> = Vec::with_capacity(32);
                for f in [texel[0], texel[1], amount, sharpen]
                    .into_iter()
                    .chain(extra)
                {
                    data.extend_from_slice(&f.to_le_bytes());
                }
                let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("post-uniform"),
                    size: 32,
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
                    label: Some("sevyn-game-post"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: dst,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load,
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
            let bloom_on = lights.bloom > 0.01;
            // Bloom chain textures live until submit; keep the
            // Texture handles in this Vec.
            let mut bloom_textures: Vec<wgpu::Texture> = Vec::new();
            let mut bloom_top_view: Option<wgpu::TextureView> = None;
            if bloom_on {
                // Levels: 1/2, 1/4, 1/8, 1/16, 1/32 res.
                let mut sizes: Vec<(u32, u32)> = Vec::new();
                let (mut bw, mut bh) = ((render_w / 2).max(1), (render_h / 2).max(1));
                for _ in 0..BLOOM_LEVELS {
                    sizes.push((bw, bh));
                    bw = (bw / 2).max(1);
                    bh = (bh / 2).max(1);
                }
                let mut views: Vec<wgpu::TextureView> = Vec::new();
                const BLOOM_LABELS: [&str; 5] = [
                    "sevyn-game-bloom-0",
                    "sevyn-game-bloom-1",
                    "sevyn-game-bloom-2",
                    "sevyn-game-bloom-3",
                    "sevyn-game-bloom-4",
                ];
                for (level, (lw, lh)) in sizes.iter().enumerate() {
                    let (tex, view) = self.pooled_target(
                        BLOOM_LABELS[level.min(4)],
                        *lw,
                        *lh,
                        HDR_FORMAT,
                        wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                    );
                    views.push(view);
                    bloom_textures.push(tex);
                }
                // Bright pass HDR -> level 0.
                post_pass(
                    &mut encoder,
                    &pipelines.post_bright,
                    hdr_current_view,
                    &self.black_texture,
                    &views[0],
                    [1.0 / render_w as f32, 1.0 / render_h as f32],
                    BLOOM_THRESHOLD,
                    0.0,
                    [0.0; 4],
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    &mut post_uniforms,
                );
                // Down chain.
                for level in 1..BLOOM_LEVELS {
                    let (sw, sh) = sizes[level - 1];
                    post_pass(
                        &mut encoder,
                        &pipelines.post_down,
                        &views[level - 1],
                        &self.black_texture,
                        &views[level],
                        [1.0 / sw as f32, 1.0 / sh as f32],
                        0.0,
                        0.0,
                        [0.0; 4],
                        wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        &mut post_uniforms,
                    );
                }
                // Up chain: additive accumulate smaller into
                // larger (weight < 1 keeps energy sane).
                for level in (1..BLOOM_LEVELS).rev() {
                    let (sw, sh) = sizes[level];
                    post_pass(
                        &mut encoder,
                        &pipelines.post_up,
                        &views[level],
                        &self.black_texture,
                        &views[level - 1],
                        // Tent-filter source texel (v0.24.0).
                        [1.0 / sw as f32, 1.0 / sh as f32],
                        0.7,
                        0.0,
                        [0.0; 4],
                        wgpu::LoadOp::Load,
                        &mut post_uniforms,
                    );
                }
                bloom_top_view = views.into_iter().next();
            }
            // Composite LAST: exposure -> ACES -> vignette ->
            // sRGB (hardware when target is sRGB). Vignette
            // only on atmosphere rigs (fog/bloom), preserving
            // the Runner daytime frame.
            let vignette = if lights.fog_density > 0.0 || lights.bloom > 0.01 {
                0.22
            } else {
                0.0
            };
            // Composite samples the (possibly render-scaled)
            // HDR target by uv with a linear sampler: that
            // bilinear upscale to the output view IS the
            // render_scale presentation; HUD draws native
            // after it.
            post_pass(
                &mut encoder,
                &pipelines.post_composite,
                hdr_current_view,
                bloom_top_view.as_ref().unwrap_or(&self.black_texture),
                view,
                [1.0 / render_w as f32, 1.0 / render_h as f32],
                if bloom_on { lights.bloom * 0.62 } else { 0.0 },
                // CAS sharpening amount (v0.21.0): 0 at
                // native, ramps with DRS downscale.
                if quality.render_scale >= 0.99 {
                    0.0
                } else {
                    ((1.0 - quality.render_scale) * 1.0).clamp(0.1, 0.35)
                },
                [
                    exposure,
                    vignette,
                    if output_srgb { 1.0 } else { 0.0 },
                    if lights.fog_density > 0.0 { 1.0 } else { 0.0 }, // grade = fog/night rigs only, bloom toggle must not regrade,
                ],
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                &mut post_uniforms,
            );
            // HUD suffix: quads after the last mesh draw,
            // direct to the final target, crisp/unblurred.
            if quad_at < instances.len() {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sevyn-game-hud-quads"),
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
                pass.set_pipeline(&pipelines.quad);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, instance_buf.slice(..));
                pass.draw(0..6, quad_at as u32..instances.len() as u32);
            }
            let post_ms = post_start.elapsed().as_secs_f32() * 1000.0;
            self.record_stats(frame_start, shadow_ms, scene_ms, post_ms);
        } else {
            // Quad-only frame: TAA history no longer
            // describes the scene; invalidate it.
            if let Some(h) = self.taa_history.lock().unwrap().as_mut() {
                h.valid = false;
                h.frames_since_reset = 0;
            }
            // Quad-only legacy path: direct to final target,
            // painter order, sky clear (byte-identical to
            // pre-HDR for non-sRGB targets).
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-game-quads"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(sky_clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if !instances.is_empty() {
                pass.set_pipeline(&pipelines.quad);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, instance_buf.slice(..));
                pass.draw(0..6, 0..instances.len() as u32);
            }
            drop(pass);
            let scene_ms = scene_start.elapsed().as_secs_f32() * 1000.0;
            self.record_stats(frame_start, shadow_ms, scene_ms, 0.0);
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
        drop(slice_keepalive);
        drop(slice_textures);
        drop(lights_uniforms);

        let Some(readback) = readback else {
            // Present path: CPU submit time feeds the planar
            // auto-off EMA (GPU timestamp queries not wired).
            let frame_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
            self.planar_auto
                .lock()
                .unwrap()
                .update(frame_ms, lights.planar_budget_ms);
            self.sync_planar_stats();
            // v0.21.0: sample includes daemon overhead
            // (parse/expansion/publish) — adaptation was
            // blind to Hero's dominant cost.
            self.adaptive
                .lock()
                .unwrap()
                .update(frame_ms + *self.frame_overhead_ms.lock().unwrap());
            self.sync_adaptive_stats();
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
        // Readback path frame time (includes GPU wait) feeds
        // the planar auto-off EMA; verdict applies next frame.
        let frame_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
        self.planar_auto
            .lock()
            .unwrap()
            .update(frame_ms, lights.planar_budget_ms);
        self.sync_planar_stats();
        // v0.21.0: sample includes daemon overhead
        // (parse/expansion/publish) — adaptation was
        // blind to Hero's dominant cost.
        self.adaptive
            .lock()
            .unwrap()
            .update(frame_ms + *self.frame_overhead_ms.lock().unwrap());
        self.sync_adaptive_stats();
        for px in out.chunks_exact_mut(4) {
            px[3] = 255;
        }
        Ok(out)
    }

    fn record_stats(
        &self,
        frame_start: std::time::Instant,
        shadow_ms: f32,
        scene_ms: f32,
        post_ms: f32,
    ) {
        let submit_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
        let mut stats = self.stats.lock().unwrap();
        let first = stats.frames == 0;
        stats.frames += 1;
        FrameStats::ema(&mut stats.cpu_submit_ms_ema, submit_ms, first);
        FrameStats::ema(&mut stats.cpu_shadow_ms_ema, shadow_ms, first);
        FrameStats::ema(&mut stats.cpu_scene_ms_ema, scene_ms, first);
        FrameStats::ema(&mut stats.cpu_post_ms_ema, post_ms, first);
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
            skin_palettes: Vec::new(),
            prev_transform: None,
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
            prev_eye: None,
            prev_target: None,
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
            prev_eye: None,
            prev_target: None,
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
                    skin_palettes: Vec::new(),
                    prev_transform: None,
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
                    skin_palettes: Vec::new(),
                    prev_transform: None,
                },
            ]
        }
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
            prev_eye: None,
            prev_target: None,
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
                cast_shadow: false,
            }],
            spots: vec![SpotLight {
                position: [0.0, 3.0, 0.5],
                direction: [0.0, -1.0, -0.15],
                color: [1.0, 1.0, 1.0],
                intensity: 14.0,
                range: 0.0,
                inner_cone_degrees: 18.0,
                outer_cone_degrees: 32.0,
                cast_shadow: false,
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
            prev_eye: None,
            prev_target: None,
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
                skin_palettes: Vec::new(),
                prev_transform: None,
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
            prev_eye: None,
            prev_target: None,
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
                skin_palettes: Vec::new(),
                prev_transform: None,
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
                skin_palettes: Vec::new(),
                prev_transform: None,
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
                skin_palettes: Vec::new(),
                prev_transform: None,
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
                cast_shadow: false,
            }],
            spots: vec![SpotLight {
                position: [0.0, 0.8, -2.1],
                direction: [0.0, -0.12, -1.0],
                color: [1.0, 0.95, 0.85],
                intensity: 150.0,
                range: 75.0,
                inner_cone_degrees: 17.0,
                outer_cone_degrees: 32.0,
                cast_shadow: false,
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

    /// Flat quad model facing +Z, for HDR pipeline tests.
    fn quad_model(emissive: [f32; 3], paint_slot: u8, roughness: f32, size: f32) -> Model {
        let h = size / 2.0;
        let verts = vec![
            crate::mesh::MeshVertex {
                pos: [-h, -h, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            crate::mesh::MeshVertex {
                pos: [h, -h, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            crate::mesh::MeshVertex {
                pos: [h, h, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
            crate::mesh::MeshVertex {
                pos: [-h, h, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ];
        Model {
            name: "test-quad".into(),
            meshes: vec![crate::mesh::DrawMesh {
                name: "quad".into(),
                vertices: verts,
                indices: vec![0, 1, 2, 0, 2, 3],
                base_color: [1.0, 1.0, 1.0, 1.0],
                texture: None,
                double_sided: true,
                material_name: "test".into(),
                metallic: 0.0,
                roughness,
                metallic_roughness_texture: None,
                normal_texture: None,
                normal_scale: 1.0,
                emissive,
                emissive_texture: None,
                paint_slot,
                alpha_mode: AlphaMode::Opaque,
                alpha_cutoff: 0.5,
                joints: Vec::new(),
                joint_weights: Vec::new(),
                skin: None,
                morph_targets: Vec::new(),
                node: 0,
                dynamic: false,
            }],
            bounds: crate::mesh::Bounds::empty(),
            warnings: Vec::new(),
            camera: None,
            node_count: 1,
            material_count: 1,
            texture_count: 0,
            nodes: Vec::new(),
            skins: Vec::new(),
            animations: Vec::new(),
            lights: SceneLights::default(),
            has_lights: false,
        }
    }

    fn quad_draw<'a>(model: &'a Model, pos: [f32; 3]) -> MeshDraw<'a> {
        MeshDraw {
            model,
            cache_key: 0,
            transform: crate::mesh::mat_instance(pos, 0.0, 0.0, 1.0),
            wireframe: false,
            tint: [1.0; 4],
            sort_z: 0.0,
            cast_shadow: false,
            paint: [1.0, 1.0, 1.0],
            neon: [0.0, 0.0, 0.0],
            skin_palettes: Vec::new(),
            prev_transform: None,
        }
    }

    fn black_backdrop(w: f32, h: f32) -> Vec<Quad> {
        vec![Quad {
            x: 0.0,
            y: 0.0,
            w,
            h,
            color: "#000000",
            radius: 0.0,
            z: -1000.0,
            material: crate::render::Material::Flat,
            phase: 0.0,
        }]
    }

    fn dark_lights() -> SceneLights {
        SceneLights {
            directional: None,
            ambient_sky: [0.0, 0.0, 0.0],
            ambient_ground: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            exposure: 1.0,
            ..SceneLights::default()
        }
    }

    fn region_mean(img: &[u8], w: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> f64 {
        let mut sum = 0u64;
        let mut count = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let at = (y * w + x) * 4;
                sum += img[at] as u64 + img[at + 1] as u64 + img[at + 2] as u64;
                count += 1;
            }
        }
        sum as f64 / count.max(1) as f64
    }

    #[test]
    fn hdr_bloom_thresholds_emissive_and_aces_is_last() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let camera = Camera3d {
            eye: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 50.0,
            near: 0.1,
            far: 50.0,
            prev_eye: None,
            prev_target: None,
        };
        let backdrop = black_backdrop(320.0, 240.0);
        // Halo region above the quad (quad spans ~y 79..161).
        let halo = |img: &[u8]| region_mean(img, 320, 130, 190, 35, 70);
        let centre = |img: &[u8]| {
            let at = (120 * 320 + 160) * 4;
            img[at] as u32 + img[at + 1] as u32 + img[at + 2] as u32
        };
        // Emissive 3.0 (HDR > 1): bloom halo appears.
        let hot = quad_model([3.0, 3.0, 3.0], 0, 1.0, 1.6);
        let mut lights = dark_lights();
        let no_bloom = renderer
            .render_frame(
                &backdrop,
                &[quad_draw(&hot, [0.0; 3])],
                Some(camera),
                &lights,
                320,
                240,
            )
            .expect("hot no-bloom");
        lights.bloom = 0.8;
        let bloomed = renderer
            .render_frame(
                &backdrop,
                &[quad_draw(&hot, [0.0; 3])],
                Some(camera),
                &lights,
                320,
                240,
            )
            .expect("hot bloom");
        assert!(
            halo(&bloomed) > halo(&no_bloom) + 8.0, // v0.20.0 threshold 1.25/strength 0.62: halo smaller by design, still real
            "HDR bloom halo: {} vs {}",
            halo(&bloomed),
            halo(&no_bloom)
        );
        // ACES last: centre is already near-white pre-bloom;
        // bloom added pre-tonemap barely moves it (tonemap
        // compresses), while the halo gained a lot.
        assert!(
            centre(&bloomed) < centre(&no_bloom) + 40,
            "centre compressed by ACES: {} vs {}",
            centre(&bloomed),
            centre(&no_bloom)
        );
        assert!(
            centre(&no_bloom) > 650,
            "emissive 3 near white: {}",
            centre(&no_bloom)
        );
        // Emissive 0.5 (below threshold): bloom adds ~nothing.
        let dim = quad_model([0.5, 0.5, 0.5], 0, 1.0, 1.6);
        lights.bloom = 0.0;
        let dim_no = renderer
            .render_frame(
                &backdrop,
                &[quad_draw(&dim, [0.0; 3])],
                Some(camera),
                &lights,
                320,
                240,
            )
            .expect("dim no-bloom");
        lights.bloom = 0.8;
        let dim_bloom = renderer
            .render_frame(
                &backdrop,
                &[quad_draw(&dim, [0.0; 3])],
                Some(camera),
                &lights,
                320,
                240,
            )
            .expect("dim bloom");
        assert!(
            (halo(&dim_bloom) - halo(&dim_no)).abs() < 3.0,
            "sub-threshold emissive does not bloom: {} vs {}",
            halo(&dim_bloom),
            halo(&dim_no)
        );
        // Exposure is composite-side: doubling it brightens the
        // dim quad centre measurably.
        lights.bloom = 0.0;
        lights.exposure = 2.0;
        let exposed = renderer
            .render_frame(
                &backdrop,
                &[quad_draw(&dim, [0.0; 3])],
                Some(camera),
                &lights,
                320,
                240,
            )
            .expect("exposed");
        assert!(
            centre(&exposed) > centre(&dim_no) + 60,
            "exposure in composite: {} vs {}",
            centre(&exposed),
            centre(&dim_no)
        );
        // Frame stats recorded.
        let stats = renderer.frame_stats();
        assert!(stats.frames >= 5, "stats frames {}", stats.frames);
        assert!(stats.cpu_submit_ms_ema >= 0.0);
        renderer.set_planar_auto_off(true);
        assert!(renderer.frame_stats().planar_auto_off);
        renderer.set_planar_auto_off(false);
    }

    #[test]
    fn render_scale_upscales_and_adaptive_seeds_by_adapter() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let camera = Camera3d {
            eye: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 50.0,
            near: 0.1,
            far: 50.0,
            prev_eye: None,
            prev_target: None,
        };
        let backdrop = black_backdrop(320.0, 240.0);
        let hot = quad_model([3.0, 3.0, 3.0], 0, 1.0, 1.6);
        let draws = [quad_draw(&hot, [0.0; 3])];
        let mut lights = dark_lights();
        lights.bloom = 0.8;
        lights.adaptive.enabled = false;
        let native = renderer
            .render_frame(&backdrop, &draws, Some(camera), &lights, 320, 240)
            .expect("native render");
        assert_eq!(renderer.frame_stats().effective_quality.render_scale, 1.0);
        // Half-res internal render, composite upscales: same
        // output size, same lit centre, similar total energy
        // (bilinear upscale, not a crop or a black frame).
        lights.quality.render_scale = 0.5;
        let scaled = renderer
            .render_frame(&backdrop, &draws, Some(camera), &lights, 320, 240)
            .expect("render-scaled frame");
        assert_eq!(scaled.len(), native.len(), "output size unchanged");
        assert_eq!(renderer.frame_stats().effective_quality.render_scale, 0.5);
        let energy = |img: &[u8]| img.iter().map(|v| *v as u64).sum::<u64>();
        let (en, es) = (energy(&native), energy(&scaled));
        eprintln!("render_scale energy native={en} scaled={es}");
        assert!(es > en * 3 / 4 && es < en * 5 / 4, "upscale keeps energy");
        let centre = (120 * 320 + 160) * 4;
        assert!(scaled[centre] > 200, "centre lit at render_scale 0.5");
        // Adaptive seed: tier-2 ceiling, effective capped by
        // adapter class on the first adaptive frame.
        lights.quality = crate::light::RenderQuality::for_tier(2);
        lights.adaptive.enabled = true;
        renderer
            .render_frame(&backdrop, &draws, Some(camera), &lights, 320, 240)
            .expect("adaptive frame");
        let state = renderer.adaptive_state();
        let expected_ssao = match renderer.info.device_type.as_str() {
            "Cpu" => 0.25,
            "IntegratedGpu" => 0.5,
            _ => 1.0,
        };
        assert_eq!(state.effective.ssao_scale, expected_ssao, "seed cap");
        assert_eq!(state.ceiling.ssao_scale, 1.0, "ceiling untouched");
        assert!(state.ema_ms.is_some(), "frame EMA tracked");
        let stats = renderer.frame_stats();
        assert!(stats.adaptive_enabled);
        assert_eq!(stats.effective_quality, state.effective);
    }

    #[test]
    fn taa_accumulates_history_and_softens_edges() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        // Bright quad, camera angled so edges are diagonal
        // (aliasing-prone). Adaptive off: deterministic scale.
        let camera = Camera3d {
            eye: [1.7, 1.1, 5.0],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 50.0,
            near: 0.1,
            far: 50.0,
            prev_eye: None,
            prev_target: None,
        };
        let backdrop = black_backdrop(320.0, 240.0);
        let hot = quad_model([8.0, 8.0, 8.0], 0, 1.0, 2.4);
        let draws = [quad_draw(&hot, [0.0; 3])];
        let mut lights = dark_lights();
        lights.adaptive.enabled = false;
        lights.quality.motion_blur_samples = 0;
        lights.quality.ssao_scale = 0.0;
        // Accumulate 24 jittered frames.
        let mut accumulated = Vec::new();
        for frame in 0..24u64 {
            lights.frame_index = frame;
            accumulated = renderer
                .render_frame(&backdrop, &draws, Some(camera), &lights, 320, 240)
                .expect("taa frame");
        }
        let stats = renderer.frame_stats();
        assert!(stats.taa_active, "taa pass ran");
        assert!(stats.taa_history_valid, "history accumulated");
        assert!(
            stats.taa_frames_since_reset >= 20,
            "warmup complete: {}",
            stats.taa_frames_since_reset
        );
        // Single unjittered frame, TAA off.
        lights.quality.taa_enabled = false;
        lights.frame_index = 100;
        let sharp = renderer
            .render_frame(&backdrop, &draws, Some(camera), &lights, 320, 240)
            .expect("no-taa frame");
        // Edge gradation: at the sharp frame's strong-edge
        // pixels, the accumulated frame should sit at
        // intermediate coverage values far more often than
        // the aliased frame does (which is full-on/full-off
        // there by construction).
        let (mut edge_px, mut acc_mid, mut sharp_mid) = (0usize, 0usize, 0usize);
        for y in 0..240usize {
            for x in 0..319usize {
                let at = (y * 320 + x) * 4;
                let jump = (sharp[at] as i32 - sharp[at + 4] as i32).abs();
                if jump > 80 {
                    edge_px += 1;
                    // Coverage gradation can land on either
                    // side of the aliased edge position.
                    for dx in [0usize, 1] {
                        let v = accumulated[at + dx * 4];
                        if v > 130 && v < 245 {
                            acc_mid += 1;
                        }
                        let v = sharp[at + dx * 4];
                        if v > 130 && v < 245 {
                            sharp_mid += 1;
                        }
                    }
                }
            }
        }
        let diff_px = accumulated
            .chunks_exact(4)
            .zip(sharp.chunks_exact(4))
            .filter(|(a, b)| (a[0] as i32 - b[0] as i32).abs() > 10)
            .count();
        eprintln!(
            "taa edge_px={edge_px} acc_mid={acc_mid} sharp_mid={sharp_mid} diff_px={diff_px}"
        );
        assert!(edge_px > 100, "scene has real edges: {edge_px}");
        assert!(diff_px > 50, "accumulation changed edge pixels: {diff_px}");
        assert!(
            acc_mid > sharp_mid + edge_px / 4,
            "TAA coverage gradation at edges: {acc_mid} vs {sharp_mid} of {edge_px}"
        );
        // Energy preserved (accumulation, not dimming).
        let energy = |img: &[u8]| img.iter().map(|v| *v as u64).sum::<u64>();
        let (ea, es) = (energy(&accumulated), energy(&sharp));
        assert!(
            ea > es * 85 / 100 && ea < es * 115 / 100,
            "energy {ea} vs {es}"
        );
        // Cut: frame-index rewind invalidates history.
        lights.quality.taa_enabled = true;
        lights.frame_index = 3;
        renderer
            .render_frame(&backdrop, &draws, Some(camera), &lights, 320, 240)
            .expect("cut frame");
        assert!(
            !renderer.frame_stats().taa_history_valid,
            "cut resets history"
        );
    }

    #[test]
    fn height_fog_differs_by_altitude_on_gpu() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let model = quad_model([1.0, 1.0, 1.0], 0, 1.0, 6.0);
        let backdrop = black_backdrop(320.0, 240.0);
        let mut lights = dark_lights();
        lights.fog_color = [0.02, 0.03, 0.08];
        lights.fog_density = 0.04;
        lights.fog_height_falloff = 0.25;
        // Same 30 m distance, low vs high fragment.
        let render_at = |pos: [f32; 3], lights: &SceneLights| {
            // Eye translates with the quad: identical view
            // geometry/lighting at both altitudes, so only
            // fog altitude can differ. (Fixed eye made the
            // flat-fog control differ by lighting angle on
            // llvmpipe: 488 vs 511 — first real-adapter CI.)
            let camera = Camera3d {
                eye: [pos[0], pos[1] + 1.0, pos[2] + 30.0],
                target: pos,
                fov_degrees: 50.0,
                near: 0.1,
                far: 100.0,
                prev_eye: None,
                prev_target: None,
            };
            let img = renderer
                .render_frame(
                    &backdrop,
                    &[quad_draw(&model, pos)],
                    Some(camera),
                    lights,
                    320,
                    240,
                )
                .expect("fog render");
            region_mean(&img, 320, 150, 170, 110, 130)
        };
        let low = render_at([0.0, 1.0, -20.0], &lights);
        let high = render_at([0.0, 20.0, -14.0], &lights);
        assert!(
            high > low + 30.0,
            "height fog: high {high:.0} vs low {low:.0} (same distance)"
        );
        // Falloff 0 = flat fog: altitude stops mattering.
        lights.fog_height_falloff = 0.0;
        let low_flat = render_at([0.0, 1.0, -20.0], &lights);
        let high_flat = render_at([0.0, 20.0, -14.0], &lights);
        assert!(
            (high_flat - low_flat).abs() < 12.0,
            "flat fog equal at same distance: {high_flat:.0} vs {low_flat:.0}"
        );
        assert!(
            low_flat < low,
            "flat fog denser than height fog at 1m: {low_flat:.0} vs {low:.0}"
        );
    }

    #[test]
    fn clearcoat_changes_paint_highlight() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let model = quad_model([0.0, 0.0, 0.0], 1, 0.85, 1.6);
        let backdrop = black_backdrop(320.0, 240.0);
        let camera = Camera3d {
            eye: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 50.0,
            near: 0.1,
            far: 50.0,
            prev_eye: None,
            prev_target: None,
        };
        let mut draw = quad_draw(&model, [0.0; 3]);
        draw.paint = [0.6, 0.05, 0.08];
        let mut lights = dark_lights();
        lights.points = vec![PointLight {
            position: [0.0, 0.0, 5.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 0.0,
            cast_shadow: false,
        }];
        let peak = |img: &[u8]| -> u32 {
            let mut best = 0u32;
            for y in 105..135 {
                for x in 145..175 {
                    let at = (y * 320 + x) * 4;
                    best = best.max(img[at] as u32 + img[at + 1] as u32 + img[at + 2] as u32);
                }
            }
            best
        };
        lights.clearcoat = 0.0;
        lights.clearcoat_roughness = 0.15;
        let paint_draw = || MeshDraw {
            paint: draw.paint,
            ..quad_draw(&model, [0.0; 3])
        };
        let no_coat = renderer
            .render_frame(&backdrop, &[paint_draw()], Some(camera), &lights, 320, 240)
            .expect("no coat");
        lights.clearcoat = 1.0;
        let coated = renderer
            .render_frame(&backdrop, &[paint_draw()], Some(camera), &lights, 320, 240)
            .expect("coated");
        assert!(
            peak(&coated) > peak(&no_coat) + 80,
            "clearcoat highlight: {} vs {}",
            peak(&coated),
            peak(&no_coat)
        );
        // Rougher coat = broader, dimmer peak.
        lights.clearcoat_roughness = 0.5;
        let rough_coat = renderer
            .render_frame(&backdrop, &[paint_draw()], Some(camera), &lights, 320, 240)
            .expect("rough coat");
        assert!(
            peak(&coated) > peak(&rough_coat) + 60,
            "coat roughness widens highlight: sharp {} rough {}",
            peak(&coated),
            peak(&rough_coat)
        );
    }

    #[test]
    fn spot_shadow_darkens_ground_under_lamp() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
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
            prev_eye: None,
            prev_target: None,
        };
        let draws = vec![
            MeshDraw {
                model: &ground,
                cache_key: 7,
                transform: crate::mesh::mat_identity(),
                wireframe: false,
                tint: [1.0; 4],
                sort_z: -1.0,
                cast_shadow: false,
                paint: [1.0, 1.0, 1.0],
                neon: [0.0, 0.0, 0.0],
                skin_palettes: Vec::new(),
                prev_transform: None,
            },
            MeshDraw {
                model: &coin,
                cache_key: 42,
                transform: crate::mesh::mat_instance([0.0, 1.2, 0.0], 0.0, 0.0, 2.4),
                wireframe: false,
                tint: [1.0; 4],
                sort_z: 0.0,
                cast_shadow: true,
                paint: [1.0, 1.0, 1.0],
                neon: [0.0, 0.0, 0.0],
                skin_palettes: Vec::new(),
                prev_transform: None,
            },
        ];
        let lamp = |shadow: bool| SpotLight {
            position: [0.0, 6.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            color: [1.0, 0.9, 0.75],
            intensity: 90.0,
            range: 30.0,
            inner_cone_degrees: 25.0,
            outer_cone_degrees: 45.0,
            cast_shadow: shadow,
        };
        let mut lights = dark_lights();
        lights.ambient_intensity = 0.05;
        lights.ambient_sky = [0.4, 0.45, 0.6];
        lights.ambient_ground = [0.2, 0.2, 0.2];
        let lum = |img: &[u8]| -> u64 {
            img.chunks_exact(4)
                .map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64)
                .sum()
        };
        lights.spots = vec![lamp(false)];
        let lit = renderer
            .render_frame(&[], &draws, Some(camera), &lights, 320, 240)
            .expect("lamp no shadow");
        lights.spots = vec![lamp(true)];
        let shadowed = renderer
            .render_frame(&[], &draws, Some(camera), &lights, 320, 240)
            .expect("lamp shadow");
        assert!(
            lum(&shadowed) < lum(&lit),
            "spot shadow darkens under lamp: {} vs {}",
            lum(&shadowed),
            lum(&lit)
        );
        // Quality count 0 = no map allocated for the spot.
        lights.quality.spot_shadow_count = 0;
        let no_map = renderer
            .render_frame(&[], &draws, Some(camera), &lights, 320, 240)
            .expect("lamp count 0");
        assert!(
            lum(&no_map) > lum(&shadowed),
            "spot_shadow_count 0 disables the map: {} vs {}",
            lum(&no_map),
            lum(&shadowed)
        );
    }

    #[test]
    fn runner_daytime_sky_quad_survives_hdr_composite() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        // Sky quad alone (legacy direct path) vs sky quad +
        // coin through the HDR graph: authored sky colour must
        // come back (inverse-ACES quad write).
        let sky = vec![Quad {
            x: 0.0,
            y: 0.0,
            w: 320.0,
            h: 240.0,
            color: "#87ceeb",
            radius: 0.0,
            z: -1000.0,
            material: crate::render::Material::Sky,
            phase: 0.0,
        }];
        let direct = renderer.render(&sky, 320, 240).expect("sky direct");
        let coin =
            crate::gltf::load_model_embedded("coin.glb", &crate::showcase::coin_glb()).unwrap();
        let camera = Camera3d {
            eye: [0.0, 0.4, 2.2],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 50.0,
            near: 0.01,
            far: 50.0,
            prev_eye: None,
            prev_target: None,
        };
        let lights = SceneLights {
            shadow_center: [0.0, 0.0, 0.0],
            shadow_radius: 4.0,
            ..SceneLights::default()
        };
        let hdr = renderer
            .render_frame(
                &sky,
                &[coin_draw(&coin, false)],
                Some(camera),
                &lights,
                320,
                240,
            )
            .expect("sky hdr");
        for (x, y) in [(4usize, 4usize), (160, 10), (310, 30)] {
            let at = (y * 320 + x) * 4;
            for c in 0..3 {
                let diff = (direct[at + c] as i32 - hdr[at + c] as i32).abs();
                assert!(
                    diff <= 5,
                    "sky pixel ({x},{y}) channel {c}: direct {} hdr {}",
                    direct[at + c],
                    hdr[at + c]
                );
            }
        }
    }

    fn plane_model(name: &str, corners: [[f32; 3]; 4], normal: [f32; 3]) -> Model {
        let verts: Vec<crate::mesh::MeshVertex> = corners
            .iter()
            .enumerate()
            .map(|(i, pos)| crate::mesh::MeshVertex {
                pos: *pos,
                normal,
                uv: [(i % 2) as f32, (i / 2) as f32],
            })
            .collect();
        crate::gltf::load_model_embedded(
            name,
            &crate::gltf::write_glb(name, &verts, &[0, 1, 2, 0, 2, 3], [1.0; 4], None),
        )
        .unwrap()
    }

    fn mean_lum(img: &[u8]) -> f64 {
        img.chunks_exact(4)
            .map(|p| (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0)
            .sum::<f64>()
            / (img.len() / 4) as f64
    }

    /// SSAO (slice B): floor meeting a back wall under flat
    /// ambient — the corner/contact region must darken with
    /// SSAO on vs explicit ssaoScale 0, everything else equal.
    #[test]
    fn ssao_darkens_corner_contact() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        // Floor (normal +Y) and back wall at z=-2 (normal +Z),
        // wound so front faces point at the camera.
        let floor = plane_model(
            "floor.glb",
            [
                [-4.0, 0.0, 2.0],
                [4.0, 0.0, 2.0],
                [4.0, 0.0, -2.0],
                [-4.0, 0.0, -2.0],
            ],
            [0.0, 1.0, 0.0],
        );
        let wall = plane_model(
            "wall.glb",
            [
                [-4.0, 0.0, -2.0],
                [4.0, 0.0, -2.0],
                [4.0, 4.0, -2.0],
                [-4.0, 4.0, -2.0],
            ],
            [0.0, 0.0, 1.0],
        );
        let draws = vec![
            MeshDraw::new(&floor, crate::mesh::mat_identity()),
            MeshDraw::new(&wall, crate::mesh::mat_identity()),
        ];
        let camera = Camera3d::new([0.0, 2.2, 4.5], [0.0, 0.8, -2.0], 55.0);
        let mut lights = SceneLights {
            directional: None,
            ambient_sky: [1.0, 1.0, 1.0],
            ambient_ground: [0.9, 0.9, 0.9],
            ambient_intensity: 0.9,
            // Mid-tone exposure: at 1.0 the white corner
            // saturates through ACES and hides the SSAO delta
            // (slice B calibrated this scene pre-HDR).
            exposure: 0.5,
            ..SceneLights::default()
        };
        lights.quality.motion_blur_samples = 0;
        let on = renderer
            .render_frame(&[], &draws, Some(camera), &lights, 320, 240)
            .expect("ssao on render");
        lights.quality.ssao_scale = 0.0;
        let off = renderer
            .render_frame(&[], &draws, Some(camera), &lights, 320, 240)
            .expect("ssao off render");
        let darkened = on
            .chunks_exact(4)
            .zip(off.chunks_exact(4))
            .filter(|(a, b)| {
                (b[0] as i32 + b[1] as i32 + b[2] as i32)
                    - (a[0] as i32 + a[1] as i32 + a[2] as i32)
                    > 10
            })
            .count();
        eprintln!(
            "ssao mean on {:.2} off {:.2} darkened px {darkened}",
            mean_lum(&on),
            mean_lum(&off)
        );
        // v0.27.0: SSAO strength 0.9 -> 0.55 (black-crush fix)
        // roughly halves per-pixel delta, so the strongly-
        // darkened bar is >10 summed-channel delta, >300 px
        // (measured llvmpipe mean 184.01 vs 184.89).
        // Thresholds recalibrated for the integrated HDR
        // pipeline (slice B multiplied post-tonemap values):
        // measured on llvmpipe mean 197.28 vs 197.91 and
        // 1834 strongly-darkened px. The mean is diluted by
        // unoccluded pixels; the darkened count is the proof.
        assert!(
            mean_lum(&on) < mean_lum(&off) - 0.3,
            "SSAO darkens the corner scene: on {:.2} off {:.2}",
            mean_lum(&on),
            mean_lum(&off)
        );
        assert!(darkened > 300, "contact region darkened: {darkened} px");
    }

    /// Motion blur (slice B): a bright quad with a previous
    /// transform 1.2m to the left must smear horizontally with
    /// blur on vs samples 0; the same quad with prev == current
    /// (zero velocity) must stay sharp with blur on.
    #[test]
    fn motion_blur_smears_moving_bright_object() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let backdrop = plane_model(
            "backdrop.glb",
            [
                [-6.0, -3.0, -3.0],
                [6.0, -3.0, -3.0],
                [6.0, 3.0, -3.0],
                [-6.0, 3.0, -3.0],
            ],
            [0.0, 0.0, 1.0],
        );
        let quad = plane_model(
            "bright.glb",
            [
                [-0.35, -0.35, 0.0],
                [0.35, -0.35, 0.0],
                [0.35, 0.35, 0.0],
                [-0.35, 0.35, 0.0],
            ],
            [0.0, 0.0, 1.0],
        );
        let camera = Camera3d::new([0.0, 0.0, 6.0], [0.0, 0.0, 0.0], 50.0);
        let mut lights = SceneLights {
            directional: None,
            ambient_sky: [1.0, 1.0, 1.0],
            ambient_ground: [1.0, 1.0, 1.0],
            ambient_intensity: 1.6,
            exposure: 1.0,
            ..SceneLights::default()
        };
        lights.quality.ssao_scale = 0.0;
        let make_draws = |prev_x: f32| {
            let mut back = MeshDraw::new(&backdrop, crate::mesh::mat_identity());
            back.tint = [0.04, 0.04, 0.06, 1.0];
            back.cast_shadow = false;
            let mut bright = MeshDraw::new(
                &quad,
                crate::mesh::mat_instance([0.0, 0.0, 0.0], 0.0, 0.0, 1.0),
            );
            bright.prev_transform =
                Some(crate::mesh::mat_instance([prev_x, 0.0, 0.0], 0.0, 0.0, 1.0));
            bright.cast_shadow = false;
            vec![back, bright]
        };
        // Bright-pixel horizontal extent on the centre rows.
        let extent = |img: &[u8]| -> (usize, usize) {
            let mut count = 0usize;
            let (mut lo, mut hi) = (usize::MAX, 0usize);
            for y in 100..140 {
                for x in 0..320 {
                    let at = (y * 320 + x) * 4;
                    let lum = img[at] as u32 + img[at + 1] as u32 + img[at + 2] as u32;
                    if lum > 300 {
                        count += 1;
                        lo = lo.min(x);
                        hi = hi.max(x);
                    }
                }
            }
            (count, if count == 0 { 0 } else { hi - lo + 1 })
        };
        let moving = make_draws(-1.2);
        let blurred = renderer
            .render_frame(&[], &moving, Some(camera), &lights, 320, 240)
            .expect("motion blur render");
        lights.quality.motion_blur_samples = 0;
        let sharp = renderer
            .render_frame(&[], &moving, Some(camera), &lights, 320, 240)
            .expect("no-blur render");
        let (blur_count, blur_extent) = extent(&blurred);
        let (sharp_count, sharp_extent) = extent(&sharp);
        eprintln!(
            "motion blur bright px {blur_count} extent {blur_extent}; sharp {sharp_count} extent {sharp_extent}"
        );
        assert!(
            blur_extent > sharp_extent + 8,
            "moving object smears wider: blur extent {blur_extent} vs sharp {sharp_extent}"
        );
        assert!(
            blur_count > sharp_count,
            "smear spreads bright pixels: {blur_count} vs {sharp_count}"
        );
        // Zero velocity (prev == current) with blur ON: sharp.
        lights.quality.motion_blur_samples = 12;
        let still = make_draws(0.0);
        let still_img = renderer
            .render_frame(&[], &still, Some(camera), &lights, 320, 240)
            .expect("static blur render");
        let (still_count, still_extent) = extent(&still_img);
        eprintln!("static bright px {still_count} extent {still_extent}");
        assert!(
            still_extent <= sharp_extent + 2,
            "static object stays sharp under motion blur: extent {still_extent} vs {sharp_extent}"
        );
    }

    fn slice_c_mesh(
        vertices: Vec<crate::mesh::MeshVertex>,
        indices: Vec<u32>,
        base_color: [f32; 4],
        roughness: f32,
        emissive: [f32; 3],
    ) -> crate::mesh::DrawMesh {
        crate::mesh::DrawMesh {
            name: "slice-c".into(),
            vertices,
            indices,
            base_color,
            texture: None,
            double_sided: true,
            material_name: "slice-c".into(),
            metallic: 0.0,
            roughness,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            emissive,
            emissive_texture: None,
            paint_slot: 0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            joints: Vec::new(),
            joint_weights: Vec::new(),
            skin: None,
            morph_targets: Vec::new(),
            node: 0,
            dynamic: false,
        }
    }

    fn slice_c_model(meshes: Vec<crate::mesh::DrawMesh>) -> Model {
        Model {
            name: "slice-c".into(),
            meshes,
            bounds: crate::mesh::Bounds::empty(),
            warnings: Vec::new(),
            camera: None,
            node_count: 1,
            material_count: 1,
            texture_count: 0,
            nodes: Vec::new(),
            skins: Vec::new(),
            animations: Vec::new(),
            lights: SceneLights::default(),
            has_lights: false,
        }
    }

    fn slice_c_ground() -> Model {
        use crate::mesh::MeshVertex;
        let v = |x: f32, z: f32| MeshVertex {
            pos: [x, 0.0, z],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
        };
        slice_c_model(vec![slice_c_mesh(
            vec![
                v(-14.0, -30.0),
                v(14.0, -30.0),
                v(14.0, 10.0),
                v(-14.0, 10.0),
            ],
            vec![0, 2, 1, 0, 3, 2],
            [0.05, 0.05, 0.06, 1.0],
            0.08, // puddle-smooth: planar reflection mask
            [0.0; 3],
        )])
    }

    fn slice_c_draw<'a>(model: &'a Model, sort_z: f32, cast_shadow: bool) -> MeshDraw<'a> {
        MeshDraw {
            model,
            cache_key: 0,
            transform: crate::mesh::mat_identity(),
            wireframe: false,
            tint: [1.0; 4],
            sort_z,
            cast_shadow,
            paint: [1.0; 3],
            neon: [0.0; 3],
            skin_palettes: Vec::new(),
            prev_transform: None,
        }
    }

    #[test]
    fn planar_reflection_shows_emissive_sign_in_wet_ground() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        use crate::mesh::MeshVertex;
        let ground = slice_c_ground();
        // Bright magenta neon sign standing over the road.
        let sv = |x: f32, y: f32| MeshVertex {
            pos: [x, y, -14.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
        };
        let sign = slice_c_model(vec![slice_c_mesh(
            vec![sv(-3.0, 2.5), sv(3.0, 2.5), sv(3.0, 5.5), sv(-3.0, 5.5)],
            vec![0, 1, 2, 0, 2, 3],
            [0.02, 0.02, 0.02, 1.0],
            0.5,
            [3.0, 0.15, 2.4],
        )]);
        let draws = vec![
            slice_c_draw(&ground, -20.0, false),
            slice_c_draw(&sign, -14.0, false),
        ];
        let camera = Camera3d {
            eye: [0.0, 2.2, 7.0],
            target: [0.0, 0.8, -14.0],
            fov_degrees: 55.0,
            near: 0.1,
            far: 120.0,
            prev_eye: None,
            prev_target: None,
        };
        let mut lights = SceneLights {
            directional: None,
            ambient_sky: [0.08, 0.10, 0.20],
            ambient_ground: [0.03, 0.03, 0.05],
            ambient_intensity: 0.5,
            wetness: 0.95,
            fog_density: 0.0,
            bloom: 0.0,
            exposure: 1.1,
            planar_budget_ms: 10_000.0, // llvmpipe: no auto-off in test
            ..SceneLights::default()
        };
        let on = renderer
            .render_frame(&[], &draws, Some(camera), &lights, 320, 240)
            .expect("planar on render");
        lights.planar_enabled = false;
        let off = renderer
            .render_frame(&[], &draws, Some(camera), &lights, 320, 240)
            .expect("planar off render");
        // Magenta pixels in the ground region (bottom 45%):
        // the sign itself is in the top half, so magenta down
        // here is its reflection (env neon may add a little).
        let magenta_ground = |img: &[u8]| -> usize {
            let mut count = 0;
            for y in 132..240 {
                for x in 0..320 {
                    let at = (y * 320 + x) * 4;
                    let (r, g, b) = (img[at] as u32, img[at + 1] as u32, img[at + 2] as u32);
                    if r > 90 && b > 70 && g * 5 < r * 3 {
                        count += 1;
                    }
                }
            }
            count
        };
        let (on_count, off_count) = (magenta_ground(&on), magenta_ground(&off));
        eprintln!("planar magenta ground px: on={on_count} off={off_count}");
        assert!(
            on_count > off_count + 250,
            "planar reflection of the sign in wet ground: on {on_count} off {off_count}"
        );
        assert!(
            renderer.planar_state().enabled,
            "auto-off stayed enabled under test budget"
        );
    }

    #[test]
    fn volumetrics_brighten_near_streetlight_and_respect_depth() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        use crate::mesh::MeshVertex;
        let ground = slice_c_ground();
        // Occluding wall between camera and the streetlight.
        let wv = |x: f32, y: f32| MeshVertex {
            pos: [x, y, -6.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
        };
        let wall = slice_c_model(vec![slice_c_mesh(
            vec![wv(-9.0, 0.0), wv(9.0, 0.0), wv(9.0, 9.0), wv(-9.0, 9.0)],
            vec![0, 1, 2, 0, 2, 3],
            [0.10, 0.10, 0.12, 1.0],
            0.9,
            [0.0; 3],
        )]);
        let camera = Camera3d {
            eye: [0.0, 2.0, 6.0],
            target: [0.0, 2.2, -14.0],
            fov_degrees: 55.0,
            near: 0.1,
            far: 120.0,
            prev_eye: None,
            prev_target: None,
        };
        let mut lights = SceneLights {
            directional: Some(crate::light::DirectionalLight {
                direction: [0.3, 1.0, 0.2],
                color: [0.5, 0.6, 0.9],
                intensity: 0.4,
                cast_shadow: true,
            }),
            ambient_sky: [0.08, 0.10, 0.20],
            ambient_ground: [0.03, 0.03, 0.05],
            ambient_intensity: 0.5,
            points: vec![PointLight {
                position: [0.0, 4.5, -10.0],
                color: [1.0, 0.72, 0.42],
                intensity: 60.0,
                range: 45.0,
                cast_shadow: false,
            }],
            fog_color: [0.030, 0.045, 0.095],
            fog_density: 0.012,
            fog_height_falloff: 0.08,
            wetness: 0.0, // planar isolated off
            bloom: 0.0,
            exposure: 1.1,
            frame_index: 3,
            volumetric_strength: 1.0,
            shadow_center: [0.0, 0.0, -8.0],
            shadow_radius: 20.0,
            ..SceneLights::default()
        };
        // Dark backdrop behind the lamp so the sky clear
        // colour does not pollute the centre measurement.
        let bv = |x: f32, y: f32| MeshVertex {
            pos: [x, y, -25.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
        };
        let backdrop = slice_c_model(vec![slice_c_mesh(
            vec![
                bv(-20.0, 0.0),
                bv(20.0, 0.0),
                bv(20.0, 16.0),
                bv(-20.0, 16.0),
            ],
            vec![0, 1, 2, 0, 2, 3],
            [0.06, 0.06, 0.09, 1.0],
            0.9,
            [0.0; 3],
        )]);
        let open_draws = vec![
            slice_c_draw(&ground, -20.0, false),
            slice_c_draw(&backdrop, -25.0, false),
        ];
        let wall_draws = vec![
            slice_c_draw(&ground, -20.0, false),
            slice_c_draw(&backdrop, -25.0, false),
            slice_c_draw(&wall, -6.0, true),
        ];
        let centre_mean = |img: &[u8]| -> f64 {
            let mut sum = 0f64;
            let mut n = 0f64;
            for y in 60..140 {
                for x in 120..200 {
                    let at = (y * 320 + x) * 4;
                    sum += (img[at] as f64 + img[at + 1] as f64 + img[at + 2] as f64) / 3.0;
                    n += 1.0;
                }
            }
            sum / n
        };
        let on_open = centre_mean(
            &renderer
                .render_frame(&[], &open_draws, Some(camera), &lights, 320, 240)
                .expect("vol on open"),
        );
        let on_wall = centre_mean(
            &renderer
                .render_frame(&[], &wall_draws, Some(camera), &lights, 320, 240)
                .expect("vol on wall"),
        );
        lights.volumetric_strength = 0.0;
        let off_open = centre_mean(
            &renderer
                .render_frame(&[], &open_draws, Some(camera), &lights, 320, 240)
                .expect("vol off open"),
        );
        let off_wall = centre_mean(
            &renderer
                .render_frame(&[], &wall_draws, Some(camera), &lights, 320, 240)
                .expect("vol off wall"),
        );
        eprintln!(
            "vol centre mean: on_open={on_open:.1} off_open={off_open:.1} \
             on_wall={on_wall:.1} off_wall={off_wall:.1}"
        );
        assert!(
            on_open > off_open + 4.0,
            "volumetric in-scattering brightens near the streetlight: {on_open:.1} vs {off_open:.1}"
        );
        // Depth termination: the wall cuts the ray before the
        // strongest near-lamp samples, so the volumetric gain
        // behind/through the wall region is much smaller.
        let gain_open = on_open - off_open;
        let gain_wall = on_wall - off_wall;
        assert!(
            gain_wall < gain_open * 0.75,
            "occluding depth limits volumetrics: gain wall {gain_wall:.1} vs open {gain_open:.1}"
        );
    }

    fn inc2_lights() -> SceneLights {
        let mut lights = SceneLights {
            directional: None,
            ambient_intensity: 0.02,
            ..SceneLights::default()
        };
        lights.adaptive.enabled = false;
        lights.quality = crate::light::RenderQuality::for_tier(1);
        lights.quality.taa_enabled = false;
        lights
    }

    fn inc2_camera() -> Camera3d {
        Camera3d {
            eye: [0.0, 3.0, 9.0],
            target: [0.0, 0.5, -4.0],
            fov_degrees: 55.0,
            near: 0.1,
            far: 80.0,
            prev_eye: None,
            prev_target: None,
        }
    }

    fn inc2_mean(img: &[u8]) -> f32 {
        img.iter().step_by(4).map(|v| *v as f32).sum::<f32>() / (img.len() / 4) as f32
    }

    #[test]
    fn clustered_128_lights_illuminate_beyond_legacy_cap() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let ground = slice_c_ground();
        let draws = [slice_c_draw(&ground, -1.0, false)];
        // 128 point lights in a grid over the ground.
        // Probe GI off: its bake sums all lights in both
        // paths and would mask the direct-light difference.
        let mut lights = inc2_lights();
        lights.quality.probe_gi_enabled = false;
        lights.quality.ssr_scale = 0.0;
        for i in 0..128 {
            let x = -10.5 + (i % 16) as f32 * 1.4;
            let z = -16.0 + (i / 16) as f32 * 2.2;
            lights.points.push(PointLight {
                position: [x, 1.2, z],
                color: [1.0, 0.7, 0.4],
                intensity: 3.0,
                range: 4.0,
                cast_shadow: false,
            });
        }
        let clustered_img = renderer
            .render_frame(&[], &draws, Some(inc2_camera()), &lights, 320, 240)
            .expect("clustered render");
        let stats = renderer.frame_stats();
        assert_eq!(stats.cluster_lights, 128, "all lights in cluster buffer");
        // Legacy path shades only the first 12: much darker.
        lights.quality.clustered_enabled = false;
        let legacy_img = renderer
            .render_frame(&[], &draws, Some(inc2_camera()), &lights, 320, 240)
            .expect("legacy render");
        let ground_mean = |img: &[u8]| -> f32 {
            let mut sum = 0f32;
            let mut n = 0f32;
            for y in 120..240 {
                for x in 0..320 {
                    sum += img[(y * 320 + x) * 4] as f32;
                    n += 1.0;
                }
            }
            sum / n
        };
        let (c, l) = (ground_mean(&clustered_img), ground_mean(&legacy_img));
        eprintln!("clustered128 mean {c:.1} legacy8 mean {l:.1}");
        assert!(
            c > l * 1.8,
            "128 clustered lights beat 8 legacy: {c} vs {l}"
        );
    }

    #[test]
    fn shadow_atlas_spot_shadows_and_probe_gi() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        let ground = slice_c_ground();
        let coin =
            crate::gltf::load_model_embedded("coin.glb", &crate::showcase::coin_glb()).unwrap();
        let draws = vec![
            slice_c_draw(&ground, -1.0, false),
            MeshDraw {
                model: &coin,
                cache_key: 42,
                transform: crate::mesh::mat_instance([0.0, 1.2, 0.0], 0.0, 0.0, 2.4),
                wireframe: false,
                tint: [1.0; 4],
                sort_z: 0.0,
                cast_shadow: true,
                paint: [1.0; 3],
                neon: [0.0; 3],
                skin_palettes: Vec::new(),
                prev_transform: None,
            },
        ];
        let mut lights = inc2_lights();
        // Six shadow-casting spots (tier1 atlas = 4 slots).
        for i in 0..6 {
            lights.spots.push(SpotLight {
                position: [-5.0 + i as f32 * 2.0, 6.0, 2.0],
                direction: [0.0, -1.0, -0.2],
                color: [1.0, 0.9, 0.8],
                intensity: 60.0,
                range: 30.0,
                inner_cone_degrees: 20.0,
                outer_cone_degrees: 40.0,
                cast_shadow: true,
            });
        }
        let img = renderer
            .render_frame(&[], &draws, Some(inc2_camera()), &lights, 320, 240)
            .expect("atlas render");
        let stats = renderer.frame_stats();
        assert_eq!(stats.spot_shadows_active, 4, "tier1 atlas slots filled");
        assert!(stats.probe_gi_active, "probe GI baked + bound");
        assert!(inc2_mean(&img) > 5.0, "scene lit");
        // Probe GI off vs on: on must not darken (bake adds
        // direct irradiance over hemisphere fallback).
        lights.quality.probe_gi_enabled = false;
        let img_off = renderer
            .render_frame(&[], &draws, Some(inc2_camera()), &lights, 320, 240)
            .expect("probe off render");
        assert!(!renderer.frame_stats().probe_gi_active);
        eprintln!(
            "probe on mean {:.1} off mean {:.1}",
            inc2_mean(&img),
            inc2_mean(&img_off)
        );
        assert!(inc2_mean(&img) >= inc2_mean(&img_off) - 1.0);
    }

    #[test]
    fn ssr_reflects_emissive_sign_in_smooth_ground() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        use crate::mesh::MeshVertex;
        let ground = slice_c_ground(); // roughness 0.08
        let sv = |x: f32, y: f32| MeshVertex {
            pos: [x, y, -14.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
        };
        let sign = slice_c_model(vec![slice_c_mesh(
            vec![sv(-3.0, 1.0), sv(3.0, 1.0), sv(3.0, 5.0), sv(-3.0, 5.0)],
            vec![0, 1, 2, 0, 2, 3],
            [0.1, 0.0, 0.1, 1.0],
            0.5,
            [3.0, 0.2, 2.0],
        )]);
        let draws = vec![
            slice_c_draw(&ground, -1.0, false),
            slice_c_draw(&sign, 0.0, false),
        ];
        let mut lights = inc2_lights();
        lights.wetness = 0.0; // planar off: SSR is the only reflection
        lights.planar_enabled = false;
        let camera = Camera3d {
            eye: [0.0, 2.0, 6.0],
            target: [0.0, 0.8, -8.0],
            fov_degrees: 55.0,
            near: 0.1,
            far: 80.0,
            prev_eye: None,
            prev_target: None,
        };
        // Ground band mean (lower half, magenta channel sum).
        let ground_magenta = |img: &[u8]| -> f32 {
            let mut sum = 0f32;
            let mut n = 0f32;
            for y in 150..235 {
                for x in 60..260 {
                    let at = (y * 320 + x) * 4;
                    sum += img[at] as f32 + img[at + 2] as f32;
                    n += 1.0;
                }
            }
            sum / n
        };
        let ssr_img = renderer
            .render_frame(&[], &draws, Some(camera), &lights, 320, 240)
            .expect("ssr render");
        assert!(renderer.frame_stats().ssr_active, "SSR pass ran");
        lights.quality.ssr_scale = 0.0;
        let off_img = renderer
            .render_frame(&[], &draws, Some(camera), &lights, 320, 240)
            .expect("ssr off render");
        assert!(!renderer.frame_stats().ssr_active);
        let (on, off) = (ground_magenta(&ssr_img), ground_magenta(&off_img));
        eprintln!("ssr ground magenta on {on:.1} off {off:.1}");
        assert!(
            on > off + 3.0,
            "SSR reflects sign into ground: {on} vs {off}"
        );
    }

    #[test]
    fn gpu_skinning_matches_cpu_posed() {
        let Some(renderer) = renderer_or_skip() else {
            return;
        };
        use crate::mesh::MeshVertex;
        // Two-quad strip skinned to 2 joints; joint 1 lifts +Y.
        let mut mesh = slice_c_mesh(
            vec![
                MeshVertex {
                    pos: [-1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                MeshVertex {
                    pos: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.5, 0.0],
                },
                MeshVertex {
                    pos: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                MeshVertex {
                    pos: [-1.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
                MeshVertex {
                    pos: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.5, 1.0],
                },
                MeshVertex {
                    pos: [1.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                },
            ],
            vec![0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4],
            [0.9, 0.9, 0.9, 1.0],
            0.6,
            [0.0; 3],
        );
        mesh.joints = vec![
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
        ];
        mesh.joint_weights = vec![
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ];
        mesh.skin = Some(0);
        mesh.dynamic = true;
        let mut model = slice_c_model(vec![mesh]);
        model.skins = vec![crate::anim::Skin {
            name: "test".into(),
            joints: vec![0, 1],
            inverse_bind: vec![crate::mesh::mat_identity(), crate::mesh::mat_identity()],
            skeleton_root: None,
        }];
        // Palette: joint0 identity, joint1 translate +1.5 Y.
        let mut lift = crate::mesh::mat_identity();
        lift[13] = 1.5;
        let palette = vec![vec![crate::mesh::mat_identity(), lift]];
        let camera = Camera3d {
            eye: [0.0, 0.8, 5.0],
            target: [0.0, 0.8, 0.0],
            fov_degrees: 50.0,
            near: 0.1,
            far: 50.0,
            prev_eye: None,
            prev_target: None,
        };
        let mut lights = inc2_lights();
        lights.directional = Some(crate::light::DirectionalLight {
            direction: [0.0, 0.5, 1.0],
            color: [1.0; 3],
            intensity: 2.0,
            cast_shadow: false,
        });
        lights.ambient_intensity = 0.4;
        let gpu_draw = MeshDraw {
            model: &model,
            cache_key: 0,
            transform: crate::mesh::mat_identity(),
            wireframe: false,
            tint: [1.0; 4],
            sort_z: 0.0,
            cast_shadow: false,
            paint: [1.0; 3],
            neon: [0.0; 3],
            skin_palettes: palette.clone(),
            prev_transform: None,
        };
        let gpu_img = renderer
            .render_frame(&[], &[gpu_draw], Some(camera), &lights, 320, 240)
            .expect("gpu skin render");
        assert_eq!(renderer.frame_stats().gpu_skinned_submeshes, 1);
        // CPU reference: skin vertices with anim::skin_vertex.
        let mut cpu_model = model.clone();
        for m in cpu_model.meshes.iter_mut() {
            for (vi, v) in m.vertices.iter_mut().enumerate() {
                let (p, n) = crate::anim::skin_vertex(
                    v.pos,
                    v.normal,
                    m.joints[vi],
                    m.joint_weights[vi],
                    &palette[0],
                );
                v.pos = p;
                v.normal = n;
            }
            m.dynamic = false;
        }
        let cpu_draw = MeshDraw {
            model: &cpu_model,
            cache_key: 0,
            transform: crate::mesh::mat_identity(),
            wireframe: false,
            tint: [1.0; 4],
            sort_z: 0.0,
            cast_shadow: false,
            paint: [1.0; 3],
            neon: [0.0; 3],
            skin_palettes: Vec::new(),
            prev_transform: None,
        };
        let cpu_img = renderer
            .render_frame(&[], &[cpu_draw], Some(camera), &lights, 320, 240)
            .expect("cpu skin render");
        let mut diff = 0f32;
        for (a, b) in gpu_img.iter().zip(cpu_img.iter()) {
            diff += (*a as f32 - *b as f32).abs();
        }
        let mean_diff = diff / gpu_img.len() as f32;
        eprintln!("gpu vs cpu skin mean abs diff {mean_diff:.3}");
        assert!(mean_diff < 2.0, "GPU skinning matches CPU: {mean_diff}");
        // And it actually moved: bind pose differs.
        let bind_draw = MeshDraw {
            model: &model,
            cache_key: 0,
            transform: crate::mesh::mat_identity(),
            wireframe: false,
            tint: [1.0; 4],
            sort_z: 0.0,
            cast_shadow: false,
            paint: [1.0; 3],
            neon: [0.0; 3],
            skin_palettes: Vec::new(),
            prev_transform: None,
        };
        let bind_img = renderer
            .render_frame(&[], &[bind_draw], Some(camera), &lights, 320, 240)
            .expect("bind render");
        let mut bind_diff = 0f32;
        for (a, b) in gpu_img.iter().zip(bind_img.iter()) {
            bind_diff += (*a as f32 - *b as f32).abs();
        }
        assert!(
            bind_diff / gpu_img.len() as f32 > 1.0,
            "skinned pose differs from bind pose"
        );
    }
}
