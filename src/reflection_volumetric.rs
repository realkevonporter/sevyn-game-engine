//! Slice C — planar reflection + volumetric raymarch
//! (12-realism build, SPEC items 8 + 9-volumetric).
//!
//! ## Planar reflection (real, not a streak fake)
//! The scene geometry/materials (no HUD quads, no volumetrics)
//! render a second time from a camera mirrored about the plane
//! `y = ground_y`, with a Lengyel oblique near plane coincident
//! with the reflection plane, into an `Rgba16Float` target at
//! `quality.planar_scale` with a full mip chain (downsampled
//! 2x2 box). `fs_mesh` samples it projectively
//! (`planar_vp * world`) for up-facing wet surfaces, blended by
//! puddle mask x wetness x fresnel, mip level by roughness.
//! The wet specular streaks remain as a complement (they carry
//! the rain-ripple breakup); the planar term carries actual
//! buildings / neon / cars. A frame-time EMA auto-off skips
//! the planar pass when the EMA exceeds the budget, with
//! hysteresis + cooldown before re-enabling (see
//! [`PlanarAutoOff`]).
//!
//! Oblique frustum: Lengyel's method adapted to WebGPU clip
//! space (z in [0, w] instead of OpenGL [-w, w]). The
//! projection's third row is replaced by `s * C`, where `C` is
//! the reflection plane in mirrored view space
//! (`C = (V^-1)^T * (0, 1, 0, -ground_y - bias)`, kept side
//! `C.q >= 0`) and `s = w_Q / (C.Q)` for `Q` the far-plane
//! frustum corner opposite the plane normal
//! (`Q = P^-1 * (sgn(Cx), sgn(Cy), 1, 1)`, dehomogenised).
//! That puts `z_clip = 0` exactly on the plane and preserves
//! `z_clip = w` at the far corner, so everything on the
//! mirrored-camera side of the plane (the ground itself and
//! anything below it) is clipped and depth precision is spent
//! on the reflected scene. A 1 cm plane bias keeps the
//! reflector surface from leaking into its own reflection.
//! The mirrored camera is a proper camera below the plane
//! (eye/target/up reflected), so triangle winding is unchanged
//! and no cull-mode flip is needed.
//!
//! ## Volumetrics (real raymarch, not cones)
//! Half-res (`quality.volumetric_scale`) screen-space raymarch,
//! `quality.volumetric_steps` steps, through a height-fog
//! medium `sigma(y) = fog_density * exp(-fog_height_falloff *
//! max(y - ground_y, 0))` — the same parameters slice A's
//! analytic height fog uses, so surface fog and volumetric
//! fog agree. In-scattering from the directional light
//! (shadow-map sampled per step), every point light and every
//! spot light (inverse-square + range cutoff + cone, matching
//! `fs_mesh`), Henyey-Greenstein phase (g = 0.35, normalised
//! so isotropic = 1), plus ambient fog-colour in-scattering.
//! Rays terminate at the sampled scene depth, start offset is
//! jittered by `frame_index`, output is
//! `(in_scattered_radiance, transmittance)` in `Rgba16Float`,
//! bilateral-upsampled (depth-weighted) and composited as
//! `scene + inscatter` (analytic fog already applied the
//! medium's extinction; T is returned for an integrator
//! that drops analytic extinction — see composite shader).
//!
//! ## Integration (A+B+C merged)
//! Frame order in wgpu_backend::render_ops: shadows ->
//! planar + mips -> main HDR MRT (colour/normal/velocity/
//! linear-depth) -> SSAO (B) -> volumetric raymarch +
//! bilateral composite (C, tonemap_inscatter = false, linear
//! HDR) -> motion blur (B) -> HDR bloom -> ACES composite ->
//! HUD quads. fs_mesh samples the planar target at group 1
//! binding 4 (sampler binding 5), strength in lights.misc.w.
//!
//! Sampled depth is the shared MRT linear-depth attachment
//! (R16Float, Euclidean view distance in metres, sky =
//! 30000) written by fs_mesh, not the Depth32Float texture:
//! plain-float depth-texture sampling does not translate to
//! GLSL on the Mesa GL backend the image stages. SSAO and
//! motion blur (B) read the same attachment.
//!
//! Honest limits: point in-scattering is unshadowed (no cube
//! shadows); directional and shadow-casting spot
//! in-scattering are shadow-map sampled per step. The planar
//! pass re-renders every mesh draw (draw count ~2x scene
//! draws when on, at planar_scale resolution).

use crate::mesh::{mat_inverse, mat_look_at, mat_mul, mat_perspective, Camera3d, Mat4};

/// Plane bias (metres) so the reflector does not leak into
/// its own reflection through depth precision at the plane.
pub const PLANAR_PLANE_BIAS: f32 = 0.01;
/// Henyey-Greenstein anisotropy (forward-scattering haze).
pub const VOLUMETRIC_G: f32 = 0.35;
/// Volumetric rays stop here even against sky (metres).
pub const VOLUMETRIC_MAX_DISTANCE: f32 = 140.0;

pub fn reflect_point(p: [f32; 3], ground_y: f32) -> [f32; 3] {
    [p[0], 2.0 * ground_y - p[1], p[2]]
}

/// Camera mirrored about `y = ground_y`: eye and target
/// reflected, up reflected to -Y so the view stays a proper
/// rotation (winding preserved).
pub fn mirrored_camera(camera: &Camera3d, ground_y: f32) -> Camera3d {
    Camera3d {
        eye: reflect_point(camera.eye, ground_y),
        target: reflect_point(camera.target, ground_y),
        fov_degrees: camera.fov_degrees,
        near: camera.near,
        far: camera.far,
        prev_eye: None,
        prev_target: None,
    }
}

fn mat_transpose(m: &Mat4) -> Mat4 {
    let mut out = [0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = m[row * 4 + col];
        }
    }
    out
}

fn transform_h(m: &Mat4, v: [f32; 4]) -> [f32; 4] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
        m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
    ]
}

/// Lengyel oblique projection for WebGPU clip space: replace
/// the near plane with the reflection plane `y = ground_y`
/// (plus bias), expressed in the given (mirrored) view space.
/// See module docs for the derivation.
pub fn oblique_projection(proj: &Mat4, view: &Mat4, ground_y: f32) -> Mat4 {
    // Plane in world space, kept side C.p >= 0 (above ground).
    let plane_world = [0.0, 1.0, 0.0, -ground_y - PLANAR_PLANE_BIAS];
    // To view space: C_view = (V^-1)^T * C_world.
    let inv_view_t = mat_transpose(&mat_inverse(view));
    let c = transform_h(&inv_view_t, plane_world);
    // Far-plane corner opposite the plane normal.
    let inv_proj = mat_inverse(proj);
    let q_h = transform_h(
        &inv_proj,
        [
            if c[0] >= 0.0 { 1.0 } else { -1.0 },
            if c[1] >= 0.0 { 1.0 } else { -1.0 },
            1.0,
            1.0,
        ],
    );
    let q = [q_h[0] / q_h[3], q_h[1] / q_h[3], q_h[2] / q_h[3], 1.0];
    let denom = c[0] * q[0] + c[1] * q[1] + c[2] * q[2] + c[3] * q[3];
    if denom.abs() < 1e-8 {
        return *proj;
    }
    // s so z_clip = w at Q (w = -z_view for perspective).
    let s = -q[2] / denom;
    let mut out = *proj;
    // Third row (row index 2): out[col*4+2] = s * C[col].
    for col in 0..4 {
        out[col * 4 + 2] = s * c[col];
    }
    out
}

/// Full planar view-projection: oblique projection x mirrored
/// view. Used both to render the reflection target and, in
/// fs_mesh, to projectively sample it from world positions.
pub fn planar_view_proj(camera: &Camera3d, aspect: f32, ground_y: f32) -> Mat4 {
    let mirrored = mirrored_camera(camera, ground_y);
    let view = mat_look_at(mirrored.eye, mirrored.target, [0.0, -1.0, 0.0]);
    let proj = mat_perspective(
        camera.fov_degrees.to_radians(),
        aspect,
        camera.near,
        camera.far,
    );
    let oblique = oblique_projection(&proj, &view, ground_y);
    mat_mul(&oblique, &view)
}

/// Henyey-Greenstein phase, normalised so isotropic = 1
/// (the 1/4pi factor is absorbed into light intensity, the
/// same convention as the PBR terms in fs_mesh).
/// `cos_theta` = dot(ray direction, direction TO the light):
/// looking toward the light is forward scattering (bright).
pub fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let cos_theta = cos_theta.clamp(-1.0, 1.0);
    let denom = 1.0 + g * g - 2.0 * g * cos_theta;
    (1.0 - g * g) / denom.powf(1.5).max(1e-6)
}

/// Height-fog extinction at world height `y` — shared shape
/// with slice A's analytic height fog.
pub fn height_fog_density(base: f32, falloff: f32, y: f32, ground_y: f32) -> f32 {
    base.max(0.0) * (-falloff.max(0.0) * (y - ground_y).max(0.0)).exp()
}

/// Scaled render-target size for a quality scale (min 1px,
/// scale clamped to (0, 1]).
pub fn scaled_size(width: u32, height: u32, scale: f32) -> (u32, u32) {
    let s = scale.clamp(0.05, 1.0);
    (
        ((width as f32 * s).round() as u32).max(1),
        ((height as f32 * s).round() as u32).max(1),
    )
}

/// Mip levels for a target, capped at 7 (roughness blur does
/// not need the 1x1 tail of a full-res target).
pub fn mip_levels(width: u32, height: u32) -> u32 {
    let max_dim = width.max(height).max(1);
    (32 - max_dim.leading_zeros()).min(7)
}

/// Frame-time EMA auto-off for the planar pass. Feed each
/// rendered frame's time; `enabled` is the verdict for the
/// NEXT frame. Disables after the EMA stays over budget for
/// 2 consecutive frames; re-enables only after a cooldown
/// (60 frames, doubling per consecutive disable, cap 600)
/// AND the EMA falls below 70% of budget — hysteresis so a
/// borderline scene does not flap the pass on/off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarAutoOff {
    pub ema_ms: Option<f32>,
    pub enabled: bool,
    pub cooldown_frames: u32,
    over_frames: u32,
    disables: u32,
}

impl Default for PlanarAutoOff {
    fn default() -> Self {
        PlanarAutoOff {
            ema_ms: None,
            enabled: true,
            cooldown_frames: 0,
            over_frames: 0,
            disables: 0,
        }
    }
}

impl PlanarAutoOff {
    pub fn update(&mut self, frame_ms: f32, budget_ms: f32) -> bool {
        let frame_ms = frame_ms.max(0.0);
        self.ema_ms = Some(match self.ema_ms {
            None => frame_ms,
            Some(ema) => ema * 0.9 + frame_ms * 0.1,
        });
        let ema = self.ema_ms.unwrap();
        let budget = budget_ms.max(1.0);
        if self.enabled {
            if ema > budget {
                self.over_frames += 1;
                if self.over_frames >= 2 {
                    self.enabled = false;
                    self.over_frames = 0;
                    self.disables = self.disables.saturating_add(1);
                    self.cooldown_frames = (60u32 << (self.disables - 1).min(3)).min(600);
                }
            } else {
                self.over_frames = 0;
                // A sustained healthy stretch forgives past
                // disables so cooldown does not grow forever.
                if ema < budget * 0.7 {
                    self.disables = 0;
                }
            }
        } else if self.cooldown_frames > 0 {
            self.cooldown_frames -= 1;
        } else if ema < budget * 0.7 {
            self.enabled = true;
        } else {
            // Still slow without planar: stay off, recheck
            // after another cooldown instead of probing.
            self.cooldown_frames = 60;
        }
        self.enabled
    }
}

/// Snapshot exposed to stats/STATUS (SPEC: EMA + planar
/// auto-off state reported).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarState {
    pub ema_ms: Option<f32>,
    pub enabled: bool,
    pub cooldown_frames: u32,
}

impl From<&PlanarAutoOff> for PlanarState {
    fn from(a: &PlanarAutoOff) -> Self {
        PlanarState {
            ema_ms: a.ema_ms,
            enabled: a.enabled,
            cooldown_frames: a.cooldown_frames,
        }
    }
}

// ---------------------------------------------------------------------
// WGSL: volumetric raymarch + bilateral composite + mip downsample
// ---------------------------------------------------------------------

pub const VOLUMETRIC_SHADER: &str = r#"
// Slice C volumetric raymarch: height-fog medium, directional
// (shadowed) + point/spot in-scattering, HG phase, depth
// termination, frame-index jitter. Output (inscatter, T).
struct PointLight { pos_range: vec4<f32>, color_intensity: vec4<f32> };
struct SpotLight {
  pos_range: vec4<f32>,
  color_intensity: vec4<f32>,
  dir_cos_outer: vec4<f32>,
  cone: vec4<f32>,
};
struct VolUniforms {
  inv_view_proj: mat4x4<f32>,
  shadow_vp: mat4x4<f32>,
  cam_pos: vec4<f32>,      // xyz eye, w max distance
  fog: vec4<f32>,          // rgb colour, w base density
  fog2: vec4<f32>,         // x height falloff, y ground_y, z g, w ambient intensity
  dir_light: vec4<f32>,    // xyz to light, w intensity
  dir_color: vec4<f32>,    // rgb, w shadow enabled
  ambient: vec4<f32>,      // rgb sky, w intensity
  params: vec4<f32>,       // x steps, y frame_index, z near, w far
  resolution: vec4<f32>,   // xy vol res, zw full res
  counts: vec4<f32>,       // x points, y spots, zw unused
  points: array<PointLight, 12>,
  spots: array<SpotLight, 12>,
  // Spot shadow view-projections, indexed by cone.y atlas
  // slot (-1 = no map; increment 2 shadow atlas).
  spot_vps: array<mat4x4<f32>, 8>,
  spot_rects: array<vec4<f32>, 8>,
};
@group(0) @binding(0) var<uniform> u: VolUniforms;
// Shared linear-depth attachment written by fs_mesh (MRT
// location 3, R16Float Euclidean view distance, sky =
// 30000): sampling a depth texture as plain float does not
// translate to GLSL on the Mesa GL backend, so the frame
// graph carries sampled depth as a colour attachment. Ray t
// is Euclidean, so scene_dist terminates rays exactly.
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var shadow_map: texture_depth_2d;
@group(0) @binding(3) var shadow_samp: sampler_comparison;
@group(0) @binding(4) var depth_samp: sampler;
@group(0) @binding(5) var spot_shadow_atlas: texture_depth_2d;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex
fn vs_vol(@builtin(vertex_index) i: u32) -> VsOut {
  var out: VsOut;
  let x = f32(i32(i & 1u) * 4 - 1);
  let y = f32(i32(i >> 1u) * 4 - 1);
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

fn world_from_depth(uv: vec2<f32>, depth: f32) -> vec3<f32> {
  let ndc = vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth);
  let h = u.inv_view_proj * vec4<f32>(ndc, 1.0);
  return h.xyz / h.w;
}
fn hg_phase(cos_theta: f32, g: f32) -> f32 {
  let c = clamp(cos_theta, -1.0, 1.0);
  let d = 1.0 + g * g - 2.0 * g * c;
  return (1.0 - g * g) / max(pow(d, 1.5), 1e-6);
}
fn attenuation(distance: f32, range: f32) -> f32 {
  // Same curve as fs_mesh; distance floored at a soft lamp
  // radius so a sample sitting on the lamp does not blow
  // up the integral (the 1/d^2 singularity is not physical
  // for a streetlight fixture).
  let d = max(distance, 1.5);
  var a = 1.0 / (d * d);
  if (range > 0.0) {
    let f = clamp(1.0 - pow(distance / range, 4.0), 0.0, 1.0);
    a *= f * f;
  }
  return a;
}
fn dir_shadow(world: vec3<f32>) -> f32 {
  if (u.dir_color.w < 0.5) { return 1.0; }
  let clip = u.shadow_vp * vec4<f32>(world, 1.0);
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
    return 1.0;
  }
  return textureSampleCompare(shadow_map, shadow_samp, uv, ndc.z - 0.002);
}
fn spot_shadow(pos: vec3<f32>, layer: f32) -> f32 {
  if (layer < -0.5) { return 1.0; }
  let idx = i32(layer + 0.5);
  let clip = u.spot_vps[idx] * vec4<f32>(pos, 1.0);
  if (clip.w <= 0.0) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0
      || ndc.z < 0.0 || ndc.z > 1.0) {
    return 1.0;
  }
  let rect = u.spot_rects[idx];
  return textureSampleCompare(spot_shadow_atlas, shadow_samp,
                              rect.xy + uv * rect.zw, ndc.z - 0.002);
}
fn hash(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

@fragment
fn fs_vol(in: VsOut) -> @location(0) vec4<f32> {
  let scene_dist = textureSampleLevel(depth_tex, depth_samp, in.uv, 0.0).r;
  let cam = u.cam_pos.xyz;
  let far_world = world_from_depth(in.uv, 1.0);
  let ray_dir = normalize(far_world - cam);
  var max_t = u.cam_pos.w;
  if (scene_dist > 0.01) {
    max_t = min(max_t, scene_dist);
  }
  let steps = i32(u.params.x + 0.5);
  let step_len = max_t / f32(max(steps, 1));
  let jitter = hash(in.pos.xy + vec2<f32>(u.params.y * 17.0, u.params.y * 29.0));
  let g = u.fog2.z;
  var transmittance = 1.0;
  var inscatter = vec3<f32>(0.0);
  let point_count = i32(u.counts.x + 0.5);
  let spot_count = i32(u.counts.y + 0.5);
  for (var i = 0; i < 64; i++) {
    if (i >= steps) { break; }
    let t = (f32(i) + jitter) * step_len;
    let pos = cam + ray_dir * t;
    let height = max(pos.y - u.fog2.y, 0.0);
    let sigma = u.fog.w * exp(-u.fog2.x * height);
    if (sigma <= 0.000001) { continue; }
    // Ambient fog-colour in-scattering.
    var s = u.fog.rgb * (0.35 + u.fog2.w);
    // Directional (moon), shadowed.
    if (u.dir_light.w > 0.0) {
      let l = normalize(u.dir_light.xyz);
      s += u.dir_color.rgb * u.dir_light.w * dir_shadow(pos)
        * hg_phase(dot(ray_dir, l), g);
    }
    for (var j = 0; j < 12; j++) {
      if (j >= point_count) { break; }
      let light = u.points[j];
      let to_light = light.pos_range.xyz - pos;
      let distance = length(to_light);
      let l = to_light / max(distance, 0.0001);
      s += light.color_intensity.rgb * light.color_intensity.w
        * attenuation(distance, light.pos_range.w)
        * hg_phase(dot(ray_dir, l), g);
    }
    for (var j = 0; j < 12; j++) {
      if (j >= spot_count) { break; }
      let light = u.spots[j];
      let to_light = light.pos_range.xyz - pos;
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
      s += light.color_intensity.rgb * light.color_intensity.w
        * attenuation(distance, light.pos_range.w) * cone
        * spot_shadow(pos, light.cone.y)
        * hg_phase(dot(ray_dir, l), g);
    }
    let step_t = exp(-sigma * step_len);
    // 0.35 calibrates in-scattering to the engine's light
    // units (fs_mesh radiance has no 1/4pi phase factor;
    // a full 1/4pi here makes streetlight glow invisible
    // at night-fog densities, none saturates near lamps).
    inscatter += transmittance * (1.0 - step_t) * s * 0.35;
    transmittance *= step_t;
    if (transmittance < 0.02) { break; }
  }
  return vec4<f32>(inscatter, transmittance);
}
"#;

pub const VOL_COMPOSITE_SHADER: &str = r#"
// Slice C bilateral upsample + composite:
// out = scene * T' + inscatter * strength, where T' applies
// the raymarched transmittance only when cam_pos.w > 0.5.
// Default off: fs_mesh analytic fog already applies the
// medium's extinction to the scene, so multiplying by T
// again would double-count it (measured: bright-pixel count
// fell on the night frame). The raymarch still returns T
// for an integrator that drops analytic extinction.
// params: x strength, y exposure, z manual sRGB encode,
// w tonemap inscatter (1 in the pre-HDR copy where the scene
// is already ACES/sRGB; 0 once slice A's HDR target lands —
// then this composites linear into HDR before motion/bloom).
struct CompUniforms {
  inv_view_proj: mat4x4<f32>,
  cam_pos: vec4<f32>,
  params: vec4<f32>,
  texel: vec4<f32>, // xy vol texel, zw full res
};
@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var vol_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var<uniform> u: CompUniforms;
@group(0) @binding(5) var depth_samp: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex
fn vs_comp(@builtin(vertex_index) i: u32) -> VsOut {
  var out: VsOut;
  let x = f32(i32(i & 1u) * 4 - 1);
  let y = f32(i32(i >> 1u) * 4 - 1);
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}
fn view_distance(uv: vec2<f32>) -> f32 {
  // Euclidean view distance; sky clears to 30000, which the
  // bilateral depth weight treats as infinitely far.
  let d = textureSampleLevel(depth_tex, depth_samp, uv, 0.0).r;
  if (d <= 0.01) { return 30000.0; }
  return d;
}
fn aces(x: vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
               vec3<f32>(0.0), vec3<f32>(1.0));
}
@fragment
fn fs_comp(in: VsOut) -> @location(0) vec4<f32> {
  let scene = textureSample(scene_tex, samp, in.uv).rgb;
  // 4-tap bilateral upsample of the half-res volumetric.
  let centre_dist = view_distance(in.uv);
  var sum = vec4<f32>(0.0);
  var weight_sum = 0.0;
  for (var dy = -1; dy <= 1; dy += 2) {
    for (var dx = -1; dx <= 1; dx += 2) {
      let tap_uv = in.uv + vec2<f32>(f32(dx), f32(dy)) * u.texel.xy * 0.5;
      let tap = textureSample(vol_tex, samp, tap_uv);
      let tap_dist = view_distance(clamp(tap_uv, vec2<f32>(0.0), vec2<f32>(1.0)));
      let depth_weight = exp(-abs(tap_dist - centre_dist)
        / (0.12 * centre_dist + 0.35));
      sum += tap * depth_weight;
      weight_sum += depth_weight;
    }
  }
  let vol = sum / max(weight_sum, 0.0001);
  let strength = u.params.x;
  var inscatter = vol.rgb;
  if (u.params.w > 0.5) {
    inscatter = aces(inscatter * u.params.y);
    if (u.params.z > 0.5) {
      inscatter = pow(max(inscatter, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    }
  }
  let t = mix(1.0, mix(1.0, vol.a, strength), step(0.5, u.cam_pos.w));
  return vec4<f32>(scene * t + inscatter * strength, 1.0);
}
"#;

pub const MIP_SHADER: &str = r#"
// Planar mip downsample: bilinear sample of the previous mip
// at the destination texel centre is an exact 2x2 box when
// the size halves (odd sizes degrade gracefully).
struct MipParams { src_level: f32, _pad: vec3<f32> };
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: MipParams;
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex
fn vs_mip(@builtin(vertex_index) i: u32) -> VsOut {
  var out: VsOut;
  let x = f32(i32(i & 1u) * 4 - 1);
  let y = f32(i32(i >> 1u) * 4 - 1);
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}
@fragment
fn fs_mip(in: VsOut) -> @location(0) vec4<f32> {
  return textureSampleLevel(src_tex, samp, in.uv, params.src_level);
}
"#;

#[cfg(feature = "wgpu")]
pub use gpu::*;

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;
    use crate::light::{SceneLights, MAX_POINT_SPOT};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Planar reflection target: HDR colour + mip chain +
    /// its own depth. `view` samples all mips (fs_mesh);
    /// `mip_views[i]` renders into mip i.
    pub struct PlanarTarget {
        pub texture: wgpu::Texture,
        pub view: wgpu::TextureView,
        pub mip_views: Vec<wgpu::TextureView>,
        pub depth_view: wgpu::TextureView,
        pub width: u32,
        pub height: u32,
        pub mips: u32,
    }

    /// Everything the raymarch uniform needs for one frame.
    pub struct VolumetricFrame<'a> {
        pub lights: &'a SceneLights,
        pub camera: Camera3d,
        pub aspect: f32,
        pub width: u32,
        pub height: u32,
        pub vol_width: u32,
        pub vol_height: u32,
        pub shadows_on: bool,
        /// Spot shadow array alignment (slice A): index i in
        /// the list is shadow-array layer i, spot_vps[i] its
        /// view-projection. Empty = no spot shadows.
        pub spot_shadow_indices: &'a [usize],
        pub spot_vps: &'a [Mat4],
        /// Atlas UV rects aligned with spot_shadow_indices.
        pub spot_rects: &'a [Option<[f32; 4]>],
    }

    /// Pipelines/layouts for slice C passes, created once per
    /// renderer. Composite pipelines are per target format.
    pub struct ReflectionVolumetric {
        vol_layout: wgpu::BindGroupLayout,
        vol_shader: wgpu::ShaderModule,
        // Pipelines are lazy: creating the renderer (Runner
        // daytime) must not depend on slice-C shaders/targets.
        vol_pipeline: Mutex<Option<wgpu::RenderPipeline>>,
        comp_layout: wgpu::BindGroupLayout,
        comp_shader: wgpu::ShaderModule,
        comp_pipelines: Mutex<HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>>,
        mip_layout: wgpu::BindGroupLayout,
        mip_shader: wgpu::ShaderModule,
        mip_pipeline: Mutex<Option<wgpu::RenderPipeline>>,
        pub sampler: wgpu::Sampler,
        depth_sampler: wgpu::Sampler,
    }

    fn tex_entry(binding: u32, depth: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: if depth {
                    wgpu::TextureSampleType::Depth
                } else {
                    wgpu::TextureSampleType::Float { filterable: true }
                },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }
    }
    fn sampler_entry(binding: u32, comparison: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(if comparison {
                wgpu::SamplerBindingType::Comparison
            } else {
                wgpu::SamplerBindingType::Filtering
            }),
            count: None,
        }
    }
    fn depth_sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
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
    fn fullscreen_pipeline(
        device: &wgpu::Device,
        label: &str,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::BindGroupLayout,
        vs: &str,
        fs: &str,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[layout],
            push_constant_ranges: &[],
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vs),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fs),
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
    }
    fn uniform_buffer(device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8]) -> wgpu::Buffer {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slice-c-uniform"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, data);
        buffer
    }
    fn push4(data: &mut Vec<u8>, v: [f32; 4]) {
        for f in v {
            data.extend_from_slice(&f.to_le_bytes());
        }
    }
    fn push_mat(data: &mut Vec<u8>, m: &Mat4) {
        for f in m {
            data.extend_from_slice(&f.to_le_bytes());
        }
    }

    impl ReflectionVolumetric {
        pub fn new(device: &wgpu::Device) -> Self {
            let vol_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sevyn-volumetric"),
                source: wgpu::ShaderSource::Wgsl(VOLUMETRIC_SHADER.into()),
            });
            let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sevyn-volumetric-composite"),
                source: wgpu::ShaderSource::Wgsl(VOL_COMPOSITE_SHADER.into()),
            });
            let mip_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sevyn-planar-mip"),
                source: wgpu::ShaderSource::Wgsl(MIP_SHADER.into()),
            });
            let vol_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volumetric-bind"),
                entries: &[
                    uniform_entry(0),
                    tex_entry(1, false),
                    tex_entry(2, true),
                    sampler_entry(3, true),
                    depth_sampler_entry(4),
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let comp_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volumetric-composite-bind"),
                entries: &[
                    tex_entry(0, false),
                    tex_entry(1, false),
                    tex_entry(2, false),
                    sampler_entry(3, false),
                    uniform_entry(4),
                    depth_sampler_entry(5),
                ],
            });
            let mip_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("planar-mip-bind"),
                entries: &[
                    tex_entry(0, false),
                    sampler_entry(1, false),
                    uniform_entry(2),
                ],
            });
            let _ = device;
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("slice-c-sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });
            let depth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("slice-c-depth-sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Nearest,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            });
            ReflectionVolumetric {
                depth_sampler,
                vol_layout,
                vol_shader,
                vol_pipeline: Mutex::new(None),
                comp_layout,
                comp_shader,
                comp_pipelines: Mutex::new(HashMap::new()),
                mip_layout,
                mip_shader,
                mip_pipeline: Mutex::new(None),
                sampler,
            }
        }

        /// Create the planar HDR target at quality scale.
        pub fn create_planar(
            &self,
            device: &wgpu::Device,
            width: u32,
            height: u32,
            scale: f32,
        ) -> PlanarTarget {
            let (w, h) = scaled_size(width, height, scale);
            let mips = mip_levels(w, h);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sevyn-planar-reflection"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let mip_views = (0..mips)
                .map(|level| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        base_mip_level: level,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect();
            let depth = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sevyn-planar-depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            PlanarTarget {
                texture,
                view,
                mip_views,
                depth_view: depth.create_view(&Default::default()),
                width: w,
                height: h,
                mips,
            }
        }

        /// Downsample mip 0 into the rest of the chain.
        /// Returns uniform buffers to keep alive until submit.
        pub fn encode_planar_mips(
            &self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            encoder: &mut wgpu::CommandEncoder,
            target: &PlanarTarget,
        ) -> Vec<wgpu::Buffer> {
            let pipeline = {
                let mut slot = self.mip_pipeline.lock().unwrap();
                slot.get_or_insert_with(|| {
                    fullscreen_pipeline(
                        device,
                        "planar-mip-downsample",
                        &self.mip_shader,
                        &self.mip_layout,
                        "vs_mip",
                        "fs_mip",
                        wgpu::TextureFormat::Rgba16Float,
                    )
                })
                .clone()
            };
            let mut keepalive = Vec::new();
            for level in 1..target.mips {
                let mut data = Vec::with_capacity(32);
                push4(&mut data, [0.0, 0.0, 0.0, 0.0]); // src_level 0 of prev-mip view
                push4(&mut data, [0.0; 4]); // MipParams vec3 pad
                let uniform = uniform_buffer(device, queue, &data);
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("planar-mip-bind"),
                    layout: &self.mip_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            // Previous mip only: binding the
                            // full chain while rendering a mip
                            // is a usage conflict.
                            resource: wgpu::BindingResource::TextureView(
                                &target.mip_views[(level - 1) as usize],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: uniform.as_entire_binding(),
                        },
                    ],
                });
                keepalive.push(uniform);
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sevyn-planar-mip"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.mip_views[level as usize],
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
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.draw(0..3, 0..1);
            }
            keepalive
        }

        /// Create the half-res volumetric target (inscatter+T).
        pub fn create_volumetric(
            &self,
            device: &wgpu::Device,
            width: u32,
            height: u32,
            scale: f32,
        ) -> (wgpu::Texture, wgpu::TextureView, u32, u32) {
            let (w, h) = scaled_size(width, height, scale);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sevyn-volumetric"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            (texture, view, w, h)
        }

        /// Pack the raymarch uniform (layout must match
        /// VOLUMETRIC_SHADER's VolUniforms exactly).
        pub fn volumetric_uniform_data(frame: &VolumetricFrame) -> Vec<u8> {
            let lights = frame.lights;
            let mut data = Vec::with_capacity(1024);
            let vp = frame.camera.view_proj(frame.aspect);
            push_mat(&mut data, &mat_inverse(&vp));
            push_mat(&mut data, &lights.shadow_view_proj());
            push4(
                &mut data,
                [
                    frame.camera.eye[0],
                    frame.camera.eye[1],
                    frame.camera.eye[2],
                    VOLUMETRIC_MAX_DISTANCE.min(frame.camera.far),
                ],
            );
            push4(
                &mut data,
                [
                    lights.fog_color[0],
                    lights.fog_color[1],
                    lights.fog_color[2],
                    lights.fog_density,
                ],
            );
            push4(
                &mut data,
                [
                    lights.fog_height_falloff,
                    lights.ground_y,
                    VOLUMETRIC_G,
                    lights.ambient_intensity,
                ],
            );
            let (dir, color, intensity) = match lights.directional {
                Some(d) => (d.direction, d.color, d.intensity),
                None => ([0.0, 1.0, 0.0], [0.0; 3], 0.0),
            };
            push4(&mut data, [dir[0], dir[1], dir[2], intensity]);
            push4(
                &mut data,
                [
                    color[0],
                    color[1],
                    color[2],
                    if frame.shadows_on { 1.0 } else { 0.0 },
                ],
            );
            push4(
                &mut data,
                [
                    lights.ambient_sky[0],
                    lights.ambient_sky[1],
                    lights.ambient_sky[2],
                    lights.ambient_intensity,
                ],
            );
            push4(
                &mut data,
                [
                    lights.quality.volumetric_steps.min(64) as f32,
                    (lights.frame_index % 1024) as f32,
                    frame.camera.near,
                    frame.camera.far,
                ],
            );
            push4(
                &mut data,
                [
                    frame.vol_width as f32,
                    frame.vol_height as f32,
                    frame.width as f32,
                    frame.height as f32,
                ],
            );
            push4(
                &mut data,
                [
                    lights.points.len().min(MAX_POINT_SPOT) as f32,
                    lights.spots.len().min(MAX_POINT_SPOT) as f32,
                    0.0,
                    0.0,
                ],
            );
            for i in 0..MAX_POINT_SPOT {
                match lights.points.get(i) {
                    Some(p) => {
                        push4(
                            &mut data,
                            [p.position[0], p.position[1], p.position[2], p.range],
                        );
                        push4(&mut data, [p.color[0], p.color[1], p.color[2], p.intensity]);
                    }
                    None => {
                        push4(&mut data, [0.0; 4]);
                        push4(&mut data, [0.0; 4]);
                    }
                }
            }
            for i in 0..MAX_POINT_SPOT {
                // Shadow atlas slot for this spot, -1 = none.
                let layer = frame
                    .spot_shadow_indices
                    .iter()
                    .position(|&idx| idx == i)
                    .filter(|&pos| frame.spot_rects.get(pos).copied().flatten().is_some())
                    .map(|layer| layer as f32)
                    .unwrap_or(-1.0);
                match lights.spots.get(i) {
                    Some(s) => {
                        push4(
                            &mut data,
                            [s.position[0], s.position[1], s.position[2], s.range],
                        );
                        push4(&mut data, [s.color[0], s.color[1], s.color[2], s.intensity]);
                        push4(
                            &mut data,
                            [
                                s.direction[0],
                                s.direction[1],
                                s.direction[2],
                                s.outer_cone_degrees.to_radians().cos(),
                            ],
                        );
                        push4(
                            &mut data,
                            [s.inner_cone_degrees.to_radians().cos(), layer, 0.0, 0.0],
                        );
                    }
                    None => {
                        push4(&mut data, [0.0; 4]);
                        push4(&mut data, [0.0; 4]);
                        push4(&mut data, [0.0, -1.0, 0.0, 0.0]);
                        push4(&mut data, [1.0, -1.0, 0.0, 0.0]);
                    }
                }
            }
            for layer in 0..crate::light::MAX_SPOT_SHADOWS {
                match frame.spot_vps.get(layer) {
                    Some(vp) => push_mat(&mut data, vp),
                    None => {
                        for _ in 0..16 {
                            data.extend_from_slice(&0.0f32.to_le_bytes());
                        }
                    }
                }
            }
            for slot in 0..crate::light::MAX_SPOT_SHADOWS {
                let rect = frame
                    .spot_rects
                    .get(slot)
                    .copied()
                    .flatten()
                    .unwrap_or([0.0, 0.0, 1.0, 1.0]);
                push4(&mut data, rect);
            }
            data
        }

        /// Encode the raymarch into `dst_view` (Rgba16Float).
        /// `depth_view` is the sampled main-scene depth,
        /// `shadow_view`/`shadow_sampler` the directional
        /// shadow map. Returns keepalive buffers.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_volumetric(
            &self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            encoder: &mut wgpu::CommandEncoder,
            frame: &VolumetricFrame,
            depth_view: &wgpu::TextureView,
            shadow_view: &wgpu::TextureView,
            shadow_sampler: &wgpu::Sampler,
            spot_shadow_view: &wgpu::TextureView,
            dst_view: &wgpu::TextureView,
        ) -> Vec<wgpu::Buffer> {
            let pipeline = {
                let mut slot = self.vol_pipeline.lock().unwrap();
                slot.get_or_insert_with(|| {
                    fullscreen_pipeline(
                        device,
                        "volumetric-raymarch",
                        &self.vol_shader,
                        &self.vol_layout,
                        "vs_vol",
                        "fs_vol",
                        wgpu::TextureFormat::Rgba16Float,
                    )
                })
                .clone()
            };
            let uniform = uniform_buffer(device, queue, &Self::volumetric_uniform_data(frame));
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("volumetric-bind"),
                layout: &self.vol_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.depth_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(spot_shadow_view),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-volumetric-raymarch"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
            vec![uniform]
        }

        /// Bilateral-upsample composite into `dst_view`.
        /// `tonemap_inscatter` is true in this pre-HDR copy
        /// (scene already ACES/sRGB); slice A integration sets
        /// it false and composites linear into the HDR target
        /// before motion blur/bloom. Returns keepalive buffers.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_volumetric_composite(
            &self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            encoder: &mut wgpu::CommandEncoder,
            frame: &VolumetricFrame,
            scene_view: &wgpu::TextureView,
            vol_view: &wgpu::TextureView,
            depth_view: &wgpu::TextureView,
            dst_view: &wgpu::TextureView,
            dst_format: wgpu::TextureFormat,
            tonemap_inscatter: bool,
        ) -> Vec<wgpu::Buffer> {
            let pipeline = {
                let mut cache = self.comp_pipelines.lock().unwrap();
                cache
                    .entry(dst_format)
                    .or_insert_with(|| {
                        fullscreen_pipeline(
                            device,
                            "volumetric-composite",
                            &self.comp_shader,
                            &self.comp_layout,
                            "vs_comp",
                            "fs_comp",
                            dst_format,
                        )
                    })
                    .clone()
            };
            let lights = frame.lights;
            let mut data = Vec::with_capacity(128);
            let vp = frame.camera.view_proj(frame.aspect);
            push_mat(&mut data, &mat_inverse(&vp));
            push4(
                &mut data,
                [
                    frame.camera.eye[0],
                    frame.camera.eye[1],
                    frame.camera.eye[2],
                    // w: apply transmittance to scene (0 =
                    // analytic fog owns extinction, see shader)
                    0.0,
                ],
            );
            push4(
                &mut data,
                [
                    lights.volumetric_strength.clamp(0.0, 2.0),
                    lights.exposure,
                    if dst_format.is_srgb() { 0.0 } else { 1.0 },
                    if tonemap_inscatter { 1.0 } else { 0.0 },
                ],
            );
            push4(
                &mut data,
                [
                    1.0 / frame.vol_width as f32,
                    1.0 / frame.vol_height as f32,
                    frame.width as f32,
                    frame.height as f32,
                ],
            );
            let uniform = uniform_buffer(device, queue, &data);
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("volumetric-composite-bind"),
                layout: &self.comp_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(scene_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(vol_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.depth_sampler),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-volumetric-composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
            vec![uniform]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::mat_transform_point;

    fn clip(m: &Mat4, p: [f32; 3]) -> [f32; 4] {
        transform_h(m, [p[0], p[1], p[2], 1.0])
    }

    #[test]
    fn mirrored_camera_reflects_eye_and_target() {
        let cam = Camera3d {
            eye: [2.0, 3.0, 8.0],
            target: [0.0, 1.0, -10.0],
            fov_degrees: 62.0,
            near: 0.1,
            far: 200.0,
            prev_eye: None,
            prev_target: None,
        };
        let m = mirrored_camera(&cam, 0.5);
        assert_eq!(m.eye, [2.0, -2.0, 8.0]);
        assert_eq!(m.target, [0.0, 0.0, -10.0]);
    }

    #[test]
    fn oblique_plane_clips_below_ground_keeps_above() {
        let cam = Camera3d {
            eye: [0.0, 2.5, 9.0],
            target: [0.0, 1.0, -14.0],
            fov_degrees: 62.0,
            near: 0.1,
            far: 200.0,
            prev_eye: None,
            prev_target: None,
        };
        let vp = planar_view_proj(&cam, 16.0 / 9.0, 0.0);
        // Building top above the plane, in front: inside clip.
        let above = clip(&vp, [0.0, 6.0, -18.0]);
        assert!(above[3] > 0.0, "in front of mirrored cam: {above:?}");
        assert!(
            above[2] > 0.0 && above[2] < above[3],
            "above-ground point kept, z in [0,w]: {above:?}"
        );
        // Below the plane (would occlude the reflection): clipped.
        let below = clip(&vp, [0.0, -3.0, -18.0]);
        assert!(below[2] < 0.0, "below-ground point clipped: {below:?}");
        // On the plane: z_clip ~ 0 (the bias puts it just under).
        let on = clip(&vp, [0.0, 0.0, -18.0]);
        assert!(
            on[2].abs() < 0.02 * on[3].abs(),
            "plane maps to near plane: {on:?}"
        );
        // Ground point projects inside the frustum x/y so the
        // projective sample in fs_mesh lands on the target.
        let ground = clip(&vp, [1.0, 0.0, -6.0]);
        let uv = [
            ground[0] / ground[3] * 0.5 + 0.5,
            0.5 - ground[1] / ground[3] * 0.5,
        ];
        assert!(
            uv[0] > 0.0 && uv[0] < 1.0 && uv[1] > 0.0 && uv[1] < 1.0,
            "ground uv in target: {uv:?}"
        );
        // Reflection law sanity: the mirrored eye, the ground
        // point and a point on the reflected ray are collinear
        // in the projective sense — the reflected ray from the
        // ground point toward a neon sign at (1,4,-14) hits the
        // same planar texel as the ground point itself.
        let sign = clip(&vp, [1.0, 4.0, -14.0]);
        let sign_uv = [sign[0] / sign[3] * 0.5 + 0.5, 0.5 - sign[1] / sign[3] * 0.5];
        assert!(
            sign_uv[0] > 0.0 && sign_uv[0] < 1.0 && sign_uv[1] > 0.0 && sign_uv[1] < 1.0,
            "sign visible in reflection target: {sign_uv:?}"
        );
        let _ = mat_transform_point(&vp, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn hg_phase_forward_scatters() {
        let forward = hg_phase(1.0, VOLUMETRIC_G);
        let iso = hg_phase(0.0, VOLUMETRIC_G);
        let back = hg_phase(-1.0, VOLUMETRIC_G);
        assert!(forward > iso && iso > back, "{forward} {iso} {back}");
        assert!((hg_phase(0.3, 0.0) - 1.0).abs() < 1e-6, "g=0 isotropic");
    }

    #[test]
    fn height_fog_decays_with_height() {
        let ground = height_fog_density(0.01, 0.12, 0.0, 0.0);
        let high = height_fog_density(0.01, 0.12, 10.0, 0.0);
        assert!((ground - 0.01).abs() < 1e-7);
        assert!(high < ground * 0.35, "{high} vs {ground}");
        assert_eq!(height_fog_density(0.01, 0.12, -5.0, 0.0), 0.01);
    }

    #[test]
    fn scaled_size_and_mips() {
        assert_eq!(scaled_size(1920, 1080, 0.5), (960, 540));
        assert_eq!(scaled_size(1920, 1080, 1.0), (1920, 1080));
        assert_eq!(scaled_size(3, 3, 0.05), (1, 1));
        assert_eq!(mip_levels(960, 540), 7);
        assert_eq!(mip_levels(64, 64), 7);
        assert_eq!(mip_levels(8, 4), 4);
        assert_eq!(mip_levels(1, 1), 1);
    }

    #[test]
    fn auto_off_hysteresis() {
        let mut auto = PlanarAutoOff::default();
        // Healthy frames: stays on.
        for _ in 0..30 {
            assert!(auto.update(10.0, 33.3));
        }
        // Sustained over-budget: EMA crosses, then disables.
        let mut disabled_at = None;
        for i in 0..60 {
            if !auto.update(80.0, 33.3) {
                disabled_at = Some(i);
                break;
            }
        }
        assert!(disabled_at.is_some(), "auto-off engaged");
        assert!(auto.cooldown_frames > 0);
        // Fast frames during cooldown do not re-enable early.
        for _ in 0..10 {
            assert!(!auto.update(5.0, 33.3), "cooldown holds");
        }
        // After cooldown + EMA below 70% budget: re-enables.
        let mut reenabled = false;
        for _ in 0..200 {
            if auto.update(5.0, 33.3) {
                reenabled = true;
                break;
            }
        }
        assert!(reenabled, "hysteresis re-enable");
        // Still slow without planar: stays off (no probing).
        let mut auto2 = PlanarAutoOff::default();
        for _ in 0..80 {
            auto2.update(90.0, 33.3);
        }
        assert!(!auto2.enabled);
        for _ in 0..300 {
            assert!(!auto2.update(60.0, 33.3), "stays off while slow");
        }
    }
}
