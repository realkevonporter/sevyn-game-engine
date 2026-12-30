//! Scene lighting (engine completion, 2026-12-25): directional
//! sun with a shadow map, point/spot lights with physical-ish
//! attenuation, hemisphere ambient. The wgpu backend shades
//! glTF meshes with metallic-roughness PBR (GGX) under these
//! lights; the TS API mirrors the shapes (Light in
//! ts/engine.ts) and the wire protocol carries them per frame
//! (protocol.rs). glTF KHR_lights_punctual lights load into
//! the same types.
//!
//! Units: colour is linear RGB multiplier, intensity scales it.
//! Point/spot attenuation is inverse-square with a range
//! cutoff (KHR_lights_punctual semantics); directional has no
//! attenuation. Shadow maps: one directional cascade fitted to
//! a caller-provided centre+radius (Runner: around the player),
//! wide-PCF in the shader, plus a perspective shadow map per
//! shadow-casting spot (nearest streetlights / headlights,
//! count+size from RenderQuality), re-aimed every frame.
//!
//! HDR pipeline (v0.10.0, slice A): the mesh shader writes
//! linear HDR (no tonemap); bloom bright-passes linear HDR
//! above ~1.0; exposure + ACES + vignette + sRGB encode happen
//! once, last, in the composite pass (wgpu_backend.rs). Height
//! fog, clearcoat and wetness-roughness live here as scene
//! parameters so protocol/TS mirror one shape.

use crate::mesh::{cross, mat_look_at, mat_mul, mat_perspective, normalize, sub, Mat4};

/// Uniform-array light cap (v0.27.0: 8 -> 12): the legacy
/// non-clustered fallback, the planar-reflection pass (same
/// fs_mesh uniform) and the volumetric raymarch all shade the
/// first this-many points/spots, so senders order hero-first.
/// Clustered forward (default tiers) is unaffected; spot
/// shadow maps stay capped at MAX_SPOT_SHADOWS. Loop cost is
/// count-bounded, so tiers sending <= 8 pay nothing extra.
pub const MAX_POINT_SPOT: usize = 12;
/// Clustered-forward light cap (increment 2): point+spot
/// lights in the storage buffer; per-cluster lists cap at
/// quality.max_cluster_lights with counted overflow.
pub const MAX_CLUSTER_LIGHTS: usize = 256;
/// Hard cap on spot shadow maps in the shadow atlas
/// (increment 2; was 4 array layers). Quality tiers ask
/// for 2/4/8; protocol overrides clamp to this.
pub const MAX_SPOT_SHADOWS: usize = 8;

/// Render quality tier + the per-feature scales the frame
/// graph sizes its passes from. Slice A consumes shadow_map_size
/// / spot_shadow_count / spot_shadow_size; ssao_scale,
/// motion_blur_samples, planar_scale, volumetric_steps and
/// volumetric_scale are the shared contract slices B/C size
/// their passes from (same struct, one sender knob).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderQuality {
    /// 0 low, 1 default, 2 high, 3 ultra (v0.24.0).
    pub tier: u8,
    pub ssao_scale: f32,
    pub motion_blur_samples: u32,
    pub planar_scale: f32,
    pub volumetric_steps: u32,
    pub volumetric_scale: f32,
    /// Directional shadow map edge (px).
    pub shadow_map_size: u32,
    /// How many cast_shadow spots get a real shadow map.
    pub spot_shadow_count: u32,
    /// Spot shadow map edge (px).
    pub spot_shadow_size: u32,
    /// Internal render resolution scale 0.5..=1.0 (explicit
    /// sender floor; DRS adaptation floors at 0.67): scene +
    /// post targets render at output*render_scale and the
    /// composite bilinear-upscales to the output size (HUD
    /// quads stay native). Tier presets keep 1.0 — only the
    /// adaptive controller (adaptive.rs) or an explicit
    /// sender value lowers it.
    pub render_scale: f32,
    /// Temporal anti-aliasing (temporal.rs/postfx.rs):
    /// jittered projection + velocity-reprojected history
    /// accumulation. On at every tier (it is what makes
    /// render_scale < 1 presentable); false is the explicit
    /// sender off switch (deterministic single frames).
    pub taa_enabled: bool,
    /// Steady-state TAA history weight 0..0.98 (higher =
    /// smoother, more ghost risk on disocclusion).
    pub taa_history_weight: f32,
    /// Clustered forward lighting (clustered.rs): storage-
    /// buffer lights (up to MAX_CLUSTER_LIGHTS) assigned to
    /// frustum clusters on CPU each frame. false = legacy
    /// 8+8 uniform path (deterministic comparison / fallback).
    pub clustered_enabled: bool,
    /// Per-cluster light-list cap (overflow counted in
    /// FrameStats, never silent).
    pub max_cluster_lights: u32,
    /// Spot shadow atlas edge (px); spot_shadow_size rects
    /// shelf-pack into it, importance eviction declared.
    pub shadow_atlas_size: u32,
    /// Probe GI (probe_gi.rs): irradiance probe grid baked
    /// from scene lights, validity-weighted trilinear in
    /// the mesh shader. false = hemisphere ambient only.
    pub probe_gi_enabled: bool,
    /// Screen-space reflections (ssr.rs/postfx.rs): march
    /// over linear depth, confidence-blended over the
    /// planar/env fallback. ssr_scale 0 = off.
    pub ssr_scale: f32,
    pub ssr_steps: u32,
}

impl RenderQuality {
    /// Tier presets. Tier 1 is the default, chosen for
    /// GF65-class GPUs: 2048 directional shadow, 2 spot
    /// shadows at 1024, half-res SSAO/planar/volumetrics.
    /// Tier 0 keeps every feature real but smaller (SSAO is
    /// quarter-res, never silently off); tier 2 is full-res
    /// SSAO/planar with 4 spot shadows.
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => RenderQuality {
                tier: 0,
                ssao_scale: 0.25,
                motion_blur_samples: 8,
                planar_scale: 0.5,
                volumetric_steps: 16,
                volumetric_scale: 0.5,
                shadow_map_size: 1024,
                spot_shadow_count: 2,
                spot_shadow_size: 512,
                render_scale: 1.0,
                taa_enabled: true,
                taa_history_weight: 0.88,
                clustered_enabled: true,
                max_cluster_lights: 16,
                shadow_atlas_size: 1024,
                probe_gi_enabled: true,
                ssr_scale: 0.5,
                ssr_steps: 24,
            },
            // Tier 3 Ultra (v0.24.0): sender-ceiling only —
            // adaptive seeding still caps by adapter class
            // (Cpu tier0 / Integrated tier1) and the ladder
            // sheds from these rungs first; nothing seeds
            // INTO ultra from a benchmark tier assignment.
            3 => RenderQuality {
                tier: 3,
                ssao_scale: 1.0,
                motion_blur_samples: 24,
                planar_scale: 1.0,
                volumetric_steps: 40,
                volumetric_scale: 0.75,
                shadow_map_size: 4096,
                spot_shadow_count: 8,
                spot_shadow_size: 1024,
                render_scale: 1.0,
                taa_enabled: true,
                taa_history_weight: 0.96,
                clustered_enabled: true,
                max_cluster_lights: 128,
                shadow_atlas_size: 4096,
                probe_gi_enabled: true,
                ssr_scale: 1.0,
                ssr_steps: 96,
            },
            2 => RenderQuality {
                tier: 2,
                ssao_scale: 1.0,
                motion_blur_samples: 16,
                planar_scale: 1.0,
                volumetric_steps: 40,
                volumetric_scale: 0.5,
                shadow_map_size: 2048,
                spot_shadow_count: 8,
                spot_shadow_size: 1024,
                render_scale: 1.0,
                taa_enabled: true,
                taa_history_weight: 0.95,
                clustered_enabled: true,
                max_cluster_lights: 64,
                shadow_atlas_size: 4096,
                probe_gi_enabled: true,
                ssr_scale: 1.0,
                ssr_steps: 64,
            },
            // 1 and anything unknown = default tier.
            _ => RenderQuality {
                tier: 1,
                ssao_scale: 0.5,
                motion_blur_samples: 12,
                planar_scale: 0.5,
                volumetric_steps: 24,
                volumetric_scale: 0.5,
                shadow_map_size: 2048,
                spot_shadow_count: 4,
                spot_shadow_size: 1024,
                render_scale: 1.0,
                taa_enabled: true,
                taa_history_weight: 0.92,
                clustered_enabled: true,
                max_cluster_lights: 32,
                shadow_atlas_size: 2048,
                probe_gi_enabled: true,
                ssr_scale: 0.5,
                ssr_steps: 48,
            },
        }
    }

    /// Explicit-off switches (slices B/C): a 0 scale / 0
    /// samples disables that pass; every tier preset keeps
    /// every feature real (tier 0 SSAO is quarter-res).
    pub fn ssao_enabled(&self) -> bool {
        self.ssao_scale > 0.0
    }
    pub fn motion_blur_enabled(&self) -> bool {
        self.motion_blur_samples > 0
    }

    /// Clamp every field to ranges the backend can allocate,
    /// whatever the sender asked for. Explicit 0 (off) is
    /// preserved for ssao/planar/volumetric scales, motion
    /// samples and volumetric steps; nonzero values clamp to
    /// the allocatable range.
    pub fn clamped(mut self) -> Self {
        self.tier = self.tier.min(3);
        let scale = |v: f32| if v <= 0.0 { 0.0 } else { v.clamp(0.1, 1.0) };
        self.ssao_scale = scale(self.ssao_scale);
        if self.motion_blur_samples > 0 {
            self.motion_blur_samples = self.motion_blur_samples.clamp(1, 32);
        }
        self.planar_scale = scale(self.planar_scale);
        if self.volumetric_steps > 0 {
            self.volumetric_steps = self.volumetric_steps.clamp(1, 64);
        }
        self.volumetric_scale = scale(self.volumetric_scale);
        self.shadow_map_size = self.shadow_map_size.clamp(256, 4096);
        self.spot_shadow_count = self.spot_shadow_count.min(MAX_SPOT_SHADOWS as u32);
        self.spot_shadow_size = self.spot_shadow_size.clamp(128, 2048);
        self.render_scale = if self.render_scale.is_finite() {
            self.render_scale.clamp(0.5, 1.0)
        } else {
            1.0
        };
        self.taa_history_weight = if self.taa_history_weight.is_finite() {
            self.taa_history_weight.clamp(0.0, 0.98)
        } else {
            0.92
        };
        self.max_cluster_lights = self.max_cluster_lights.clamp(1, 128);
        self.shadow_atlas_size = self.shadow_atlas_size.clamp(512, 4096);
        self.ssr_scale = scale(self.ssr_scale);
        if self.ssr_steps > 0 {
            self.ssr_steps = self.ssr_steps.clamp(4, 128);
        }
        self
    }
}

impl Default for RenderQuality {
    fn default() -> Self {
        RenderQuality::for_tier(1)
    }
}

/// Adaptive quality config (adaptive.rs): sender quality
/// is the ceiling; the renderer seeds effective quality
/// from the adapter type and walks it down/up against the
/// frame-time EMA vs target_ms. Enabled by default
/// (33.3 ms = 30 fps target); senders that need
/// deterministic frames (screenshots, tests) disable it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveConfig {
    pub enabled: bool,
    pub target_ms: f32,
    /// Dynamic resolution scaling (temporal.rs): while on,
    /// a continuous controller owns render_scale against
    /// target_ms (TAA absorbs the changes). Off = render
    /// scale stays at the sender ceiling value.
    pub drs_enabled: bool,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        AdaptiveConfig {
            enabled: true,
            target_ms: 33.3,
            drs_enabled: true,
        }
    }
}

impl AdaptiveConfig {
    pub fn clamped(mut self) -> Self {
        self.target_ms = if self.target_ms.is_finite() {
            self.target_ms.clamp(4.0, 250.0)
        } else {
            33.3
        };
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    /// Direction TO the light (normalized by the shader).
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub cast_shadow: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    /// Cutoff distance; 0 = infinite (inverse-square only).
    pub range: f32,
    /// Request a shadow map. Honest limit (v0.10.0 slice A):
    /// point cube shadows are NOT implemented — the flag is
    /// parsed/carried so senders can mark intent, but only
    /// spots and the directional light cast real shadows.
    /// Mark streetlights/headlights as spots for shadows.
    pub cast_shadow: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotLight {
    pub position: [f32; 3],
    /// Direction the cone points (normalized by the shader).
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cone_degrees: f32,
    pub outer_cone_degrees: f32,
    /// Cast a real perspective shadow map (re-aimed per
    /// frame). The `quality.spot_shadow_count` most
    /// important cast_shadow spots (intensity/distance^2
    /// to the camera, v0.24.0) get maps.
    pub cast_shadow: bool,
}

/// Everything the mesh shader needs for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneLights {
    pub directional: Option<DirectionalLight>,
    pub points: Vec<PointLight>,
    pub spots: Vec<SpotLight>,
    /// Hemisphere ambient: sky colour from above, ground below.
    pub ambient_sky: [f32; 3],
    pub ambient_ground: [f32; 3],
    pub ambient_intensity: f32,
    /// Shadow camera fit: centre + radius in world units.
    pub shadow_center: [f32; 3],
    pub shadow_radius: f32,
    /// ACES tone-mapping exposure for the mesh path.
    pub exposure: f32,
    /// Exponential-squared distance fog (realism pass): colour
    /// the frame hazes toward + density per metre (0 = off, the
    /// Runner daytime default).
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    /// Wet-surface strength 0..1: specular streak reflections
    /// from point/spot lights on up-facing low-roughness areas
    /// (puddle masks live in the MR texture), env reflection
    /// boost, and a roughness lerp dry->wet (puddle-mask areas
    /// fall to ~0.05 roughness, plain wet asphalt to ~60% of
    /// its dry roughness). 0 = dry.
    pub wetness: f32,
    /// Bloom strength 0..1 (HDR bright-pass above ~1.0 linear
    /// + down/up chain + additive pre-tonemap). 0 = off.
    pub bloom: f32,
    /// Scene time seconds (puddle shimmer / neon flicker phase).
    pub time: f32,
    /// Frame-graph quality (pass sizes/counts). Default tier 1.
    pub quality: RenderQuality,
    /// World Y of the ground plane: height fog is measured
    /// from here, planar reflection mirrors about it (slice C).
    pub ground_y: f32,
    /// Height-fog falloff per metre above ground_y: fog
    /// density scales by exp(-falloff * height), integrated
    /// analytically along the view ray. 0 = the old flat exp2
    /// fog, exactly.
    pub fog_height_falloff: f32,
    /// Clearcoat amount 0..1 for paint-slot materials (proper
    /// dielectric GGX lobe over the base layer, all light
    /// terms incl. env). Default 1 with roughness 0.04
    /// (v0.27.0, was 0.07 — tighter neon/streetlight streak
    /// on paint), now controllable.
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    /// Monotonic frame counter (temporal jitter phase for
    /// volumetrics/SSAO in slices B/C; senders increment).
    pub frame_index: u64,
    /// Motion-blur shutter scale (slice B): fraction of the
    /// frame-to-frame velocity integrated by the gather
    /// (0.5 = 180-degree shutter). 0 disables the smear even
    /// with samples > 0.
    pub motion_blur_shutter: f32,
    /// Planar reflection master switch (slice C). Still
    /// gated by wetness > 0, quality.planar_scale > 0,
    /// camera above ground_y, and the frame-time auto-off.
    pub planar_enabled: bool,
    /// Frame-time EMA budget (ms) for planar auto-off.
    pub planar_budget_ms: f32,
    /// Volumetric strength 0..2 (0 = off, slice C). Still
    /// gated by fog_density > 0 and quality steps/scale > 0.
    pub volumetric_strength: f32,
    /// Adaptive quality (adaptive.rs). Default enabled,
    /// 33.3 ms target; quality above is the ceiling.
    pub adaptive: AdaptiveConfig,
    /// Stable scene/area id for per-scene DRS scale memory
    /// (temporal.rs). Senders set it per level/district;
    /// "default" is one implicit scene.
    pub scene_id: String,
    /// Probe GI strength 0..2 (0 = hemisphere only even when
    /// quality.probe_gi_enabled). Grid bounds derive from
    /// shadow_center/shadow_radius each frame; probes bake
    /// analytically from this frame's lights (probe_gi.rs
    /// bake_from_scene — direct-light irradiance + ground
    /// bounce approximation, labeled, not path-traced GI).
    pub probe_gi_strength: f32,
    /// SSR strength 0..1 (confidence blend ceiling).
    pub ssr_strength: f32,
}

impl Default for SceneLights {
    /// The Runner daytime rig: warm sun matching the procedural
    /// quad sky, soft hemisphere fill, shadows on.
    fn default() -> Self {
        SceneLights {
            directional: Some(DirectionalLight {
                direction: [0.45, 0.85, 0.55],
                color: [1.0, 0.95, 0.85],
                intensity: 2.6,
                cast_shadow: true,
            }),
            points: Vec::new(),
            spots: Vec::new(),
            ambient_sky: [0.55, 0.70, 0.95],
            ambient_ground: [0.35, 0.42, 0.30],
            ambient_intensity: 0.55,
            shadow_center: [0.0, 0.0, -8.0],
            shadow_radius: 26.0,
            exposure: 1.0,
            fog_color: [0.04, 0.06, 0.12],
            fog_density: 0.0,
            wetness: 0.0,
            bloom: 0.0,
            time: 0.0,
            quality: RenderQuality::default(),
            ground_y: 0.0,
            fog_height_falloff: 0.0,
            clearcoat: 1.0,
            clearcoat_roughness: 0.04,
            frame_index: 0,
            motion_blur_shutter: 0.5,
            planar_enabled: true,
            planar_budget_ms: 33.3,
            volumetric_strength: 1.0,
            adaptive: AdaptiveConfig::default(),
            scene_id: "default".to_string(),
            probe_gi_strength: 1.0,
            ssr_strength: 0.85,
        }
    }
}

impl SceneLights {
    /// Fog factor 0 (clear) .. 1 (full fog colour) at a camera
    /// distance — same exp2 curve the shader applies when
    /// fog_height_falloff is 0.
    pub fn fog_factor(&self, distance: f32) -> f32 {
        if self.fog_density <= 0.0 {
            return 0.0;
        }
        let d = self.fog_density * distance.max(0.0);
        (1.0 - (-d * d).exp()).clamp(0.0, 1.0)
    }

    /// Height-fog factor along the ray camera->fragment:
    /// density falls as exp(-falloff * height above ground_y)
    /// and is integrated analytically along the ray. The
    /// integrated density replaces `density * distance` in the
    /// exp2 curve, so falloff 0 reproduces fog_factor exactly
    /// and fog_density keeps its old meaning at ground level.
    /// Same formula in fs_mesh (wgpu_backend.rs).
    pub fn fog_factor_height(&self, cam_y: f32, frag_y: f32, distance: f32) -> f32 {
        if self.fog_density <= 0.0 || distance <= 0.0 {
            return 0.0;
        }
        let k = self.fog_height_falloff.max(0.0);
        if k <= 0.0 {
            return self.fog_factor(distance);
        }
        // Heights above the ground plane, clamped at the plane
        // (below-ground fragments fog at ground density).
        let hc = (cam_y - self.ground_y).max(0.0);
        let hf = (frag_y - self.ground_y).max(0.0);
        let x = k * (hf - hc);
        let integrated = if x.abs() < 0.01 {
            // Midpoint form, series-corrected (stable at x~0).
            self.fog_density * distance * (-k * (hc + hf) * 0.5).exp() * (1.0 + x * x / 24.0)
        } else {
            // ∫ density*exp(-k*(hc + s*t)) dt, s=(hf-hc)/distance.
            self.fog_density * distance * ((-k * hc).exp() - (-k * hf).exp()) / x
        };
        (1.0 - (-integrated * integrated).exp()).clamp(0.0, 1.0)
    }

    pub fn shadows_enabled(&self) -> bool {
        self.directional.map(|d| d.cast_shadow).unwrap_or(false)
    }

    /// Light view-projection for the shadow map: orthographic
    /// box of shadow_radius around shadow_center, looking from
    /// the sun direction. WebGPU clip z in [0,1].
    pub fn shadow_view_proj(&self) -> Mat4 {
        let dir = self
            .directional
            .map(|d| normalize(d.direction))
            .unwrap_or([0.0, 1.0, 0.0]);
        let center = self.shadow_center;
        let radius = self.shadow_radius.clamp(1.0, 200.0);
        let eye = [
            center[0] + dir[0] * radius * 1.5,
            center[1] + dir[1] * radius * 1.5,
            center[2] + dir[2] * radius * 1.5,
        ];
        // Up vector not parallel to the light direction.
        let up = if dir[1].abs() > 0.95 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        // Texel snap (v0.24.0): quantize the light-space
        // view translation (x/y) to whole shadow texels, so
        // a moving shadow_center (player-following cascade)
        // does not make shadow edges crawl/swim between
        // frames. Depth (z) is left continuous — it does
        // not move the texel grid. Offset <= half a texel.
        let mut view = mat_look_at(eye, center, up);
        let texel_world = (2.0 * radius) / self.quality.clamped().shadow_map_size.max(1) as f32;
        view[12] = (view[12] / texel_world).round() * texel_world;
        view[13] = (view[13] / texel_world).round() * texel_world;
        let proj = mat_ortho(-radius, radius, -radius, radius, 0.1, radius * 3.0 + 10.0);
        mat_mul(&proj, &view)
    }

    /// Indices of the spots that get shadow maps this frame,
    /// list order (legacy sender-ordered path; the renderer
    /// uses `spot_shadow_indices_from`).
    pub fn spot_shadow_indices(&self) -> Vec<usize> {
        self.spot_shadow_indices_from(self.shadow_center)
    }

    /// Spot shadow selection by importance (v0.24.0): the
    /// `quality.spot_shadow_count` cast_shadow spots with the
    /// highest intensity/distance^2 to `eye` get maps, so a
    /// bright near headlight/streetlight is never evicted by
    /// a dim far one just because the sender listed it later.
    /// Ties keep list order (stable, deterministic).
    pub fn spot_shadow_indices_from(&self, eye: [f32; 3]) -> Vec<usize> {
        let want = self
            .quality
            .clamped()
            .spot_shadow_count
            .min(MAX_SPOT_SHADOWS as u32) as usize;
        let mut casters: Vec<usize> = self
            .spots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.cast_shadow)
            .map(|(i, _)| i)
            .collect();
        let importance = |i: usize| {
            let s = &self.spots[i];
            let d = [
                s.position[0] - eye[0],
                s.position[1] - eye[1],
                s.position[2] - eye[2],
            ];
            s.intensity / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1.0)
        };
        casters.sort_by(|&a, &b| {
            importance(b)
                .partial_cmp(&importance(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        casters.truncate(want);
        casters
    }
}

/// Perspective view-projection for one spot shadow map:
/// eye at the lamp, looking down the cone, FOV = outer cone
/// (plus a small margin so PCF taps at the cone edge still
/// land in the map), far = range (or 80 m when unbounded).
/// Recomputed per frame — the map re-aims with the lamp
/// (headlights sweep with the car). WebGPU clip z in [0,1].
pub fn spot_shadow_view_proj(spot: &SpotLight) -> Mat4 {
    let dir = normalize(spot.direction);
    let target = [
        spot.position[0] + dir[0],
        spot.position[1] + dir[1],
        spot.position[2] + dir[2],
    ];
    let up = if dir[1].abs() > 0.95 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let view = mat_look_at(spot.position, target, up);
    let fov_degrees = (spot.outer_cone_degrees * 2.0 + 4.0).clamp(10.0, 170.0);
    let far = if spot.range > 0.0 {
        spot.range.max(1.0)
    } else {
        80.0
    };
    let proj = mat_perspective(fov_degrees.to_radians(), 1.0, 0.25, far);
    mat_mul(&proj, &view)
}

/// Orthographic projection, WebGPU clip space (z in [0,1]).
pub fn mat_ortho(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let mut m = [0f32; 16];
    m[0] = 2.0 / (right - left);
    m[5] = 2.0 / (top - bottom);
    m[10] = 1.0 / (near - far);
    m[12] = -(right + left) / (right - left);
    m[13] = -(top + bottom) / (top - bottom);
    m[14] = near / (near - far);
    m[15] = 1.0;
    m
}

/// Inverse-square attenuation with smooth range cutoff — the
/// same formula the shader uses (kept here for tests/TS parity).
pub fn attenuation(distance: f32, range: f32) -> f32 {
    // v0.20.0 near-field cap (mirror of fs_mesh): floor at
    // 0.8 m so a headlight against asphalt saturates at
    // ~1.56x rated intensity instead of exploding.
    let d2 = (distance * distance).max(0.64);
    let mut a = 1.0 / d2;
    if range > 0.0 {
        let f = (1.0 - (distance / range).powi(4)).clamp(0.0, 1.0);
        a *= f * f;
    }
    a
}

/// Spot cone factor (smooth between inner and outer cone).
pub fn spot_factor(
    light_dir_to_fragment: [f32; 3],
    spot_direction: [f32; 3],
    inner_degrees: f32,
    outer_degrees: f32,
) -> f32 {
    let l = normalize(light_dir_to_fragment);
    let s = normalize(spot_direction);
    let cos_angle = l[0] * s[0] + l[1] * s[1] + l[2] * s[2];
    let cos_inner = inner_degrees.to_radians().cos();
    let cos_outer = outer_degrees.to_radians().cos();
    if cos_inner <= cos_outer {
        return if cos_angle >= cos_outer { 1.0 } else { 0.0 };
    }
    let t = ((cos_angle - cos_outer) / (cos_inner - cos_outer)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t) // smoothstep cone edge (v0.20.0, shader mirror)
}

/// Piecewise sRGB decode (display -> linear). The composite
/// pass encodes with the matching piecewise curve (not gamma
/// 2.2) unless the target is an sRGB format, where hardware
/// encodes and the shader outputs linear.
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// ACES fitted tone curve (Narkowicz) — applied once, last,
/// in the composite pass over linear HDR.
pub fn aces(x: f32) -> f32 {
    let x = x.max(0.0);
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

/// Inverse of aces() for y in [0,1). Display-referred quad
/// colours (sky/track/HUD-in-scene) are written into the HDR
/// target through this so the composite returns them
/// unchanged — painter-order quads keep their authored
/// colours while meshes tonemap around them.
pub fn inverse_aces(y: f32) -> f32 {
    let y = y.clamp(0.0, 0.995);
    let a = 2.43 * y - 2.51;
    let b = 0.59 * y - 0.03;
    let c = 0.14 * y;
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    (-b - disc) / (2.0 * a)
}

/// Tangent frame from screen-space derivatives is computed in
/// the shader; this CPU helper exists for tests + the editor's
/// normal-map preview math. Returns (tangent, bitangent).
pub fn tangent_frame(normal: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let n = normalize(normal);
    let helper = if n[1].abs() > 0.95 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let tangent = normalize(cross(helper, n));
    let bitangent = cross(n, tangent);
    (tangent, bitangent)
}

pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    sub(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::mat_transform_point;

    #[test]
    fn shadow_camera_frames_centre() {
        let lights = SceneLights::default();
        let vp = lights.shadow_view_proj();
        // Centre projects to NDC origin-ish, z inside [0,1].
        let c = mat_transform_point(&vp, lights.shadow_center);
        assert!(c[0].abs() < 0.01 && c[1].abs() < 0.01, "{c:?}");
        // A point above the centre (toward the sun) is nearer
        // the light: smaller shadow-map z.
        let above = mat_transform_point(
            &vp,
            [
                lights.shadow_center[0],
                lights.shadow_center[1] + 5.0,
                lights.shadow_center[2],
            ],
        );
        let ground = mat_transform_point(&vp, lights.shadow_center);
        assert!(above[2] < ground[2], "above {above:?} ground {ground:?}");
        assert!(ground[2] > 0.0 && ground[2] < 1.0);
    }

    #[test]
    fn attenuation_and_spot_math() {
        assert!((attenuation(1.0, 0.0) - 1.0).abs() < 1e-6);
        assert!(attenuation(0.1, 0.0) < 1.6, "near-field cap (v0.20.0)");
        assert!((attenuation(2.0, 0.0) - 0.25).abs() < 1e-6);
        assert_eq!(attenuation(10.0, 5.0), 0.0, "beyond range");
        assert!(attenuation(2.5, 5.0) < attenuation(2.5, 0.0));
        // Dead centre of the cone = 1, outside outer = 0.
        assert_eq!(
            spot_factor([0.0, -1.0, 0.0], [0.0, -1.0, 0.0], 20.0, 40.0),
            1.0
        );
        assert_eq!(
            spot_factor([1.0, 0.0, 0.0], [0.0, -1.0, 0.0], 20.0, 40.0),
            0.0
        );
        let edge = spot_factor(
            [30f32.to_radians().sin(), -30f32.to_radians().cos(), 0.0],
            [0.0, -1.0, 0.0],
            20.0,
            40.0,
        );
        assert!(edge > 0.2 && edge < 0.8, "cone falloff {edge}");
    }

    #[test]
    fn ortho_maps_box_to_ndc() {
        let m = mat_ortho(-10.0, 10.0, -5.0, 5.0, 0.1, 100.0);
        let p = mat_transform_point(&m, [10.0, 5.0, -0.1]);
        assert!((p[0] - 1.0).abs() < 1e-5 && (p[1] - 1.0).abs() < 1e-5);
        assert!(p[2].abs() < 1e-4, "near plane z=0: {p:?}");
        let p = mat_transform_point(&m, [-10.0, -5.0, -100.0]);
        assert!((p[0] + 1.0).abs() < 1e-5 && (p[2] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn quality_tiers_match_spec() {
        let low = RenderQuality::for_tier(0);
        assert_eq!(low.shadow_map_size, 1024);
        assert_eq!(low.spot_shadow_count, 2);
        assert_eq!(low.volumetric_steps, 16);
        assert_eq!(low.motion_blur_samples, 8);
        assert!(low.ssao_scale > 0.0, "tier0 SSAO is quarter-res, not off");
        let mid = RenderQuality::for_tier(1);
        assert_eq!(mid.shadow_map_size, 2048);
        assert_eq!(mid.spot_shadow_count, 4);
        assert_eq!(mid.spot_shadow_size, 1024);
        assert_eq!(mid.volumetric_steps, 24);
        assert_eq!(mid.motion_blur_samples, 12);
        let high = RenderQuality::for_tier(2);
        assert_eq!(high.spot_shadow_count, 8);
        assert_eq!(high.volumetric_steps, 40);
        assert_eq!(high.ssao_scale, 1.0);
        assert_eq!(high.planar_scale, 1.0);
        // Tier 3 Ultra (v0.24.0) exact preset.
        let ultra = RenderQuality::for_tier(3);
        assert_eq!(ultra.tier, 3);
        assert_eq!(ultra.ssao_scale, 1.0);
        assert_eq!(ultra.motion_blur_samples, 24);
        assert_eq!(ultra.planar_scale, 1.0);
        assert_eq!(ultra.volumetric_steps, 40);
        assert_eq!(ultra.volumetric_scale, 0.75);
        assert_eq!(ultra.shadow_map_size, 4096);
        assert_eq!(ultra.spot_shadow_count, 8);
        assert_eq!(ultra.spot_shadow_size, 1024);
        assert_eq!(ultra.shadow_atlas_size, 4096);
        assert_eq!(ultra.max_cluster_lights, 128);
        assert_eq!(ultra.ssr_scale, 1.0);
        assert_eq!(ultra.ssr_steps, 96);
        assert_eq!(ultra.taa_history_weight, 0.96);
        assert_eq!(ultra.clamped(), ultra, "ultra survives clamping");
        // Unknown tiers fall back to the default, never panic.
        assert_eq!(RenderQuality::for_tier(9).tier, 1);
        assert_eq!(RenderQuality::default().tier, 1);
        // Clamps keep allocations sane whatever was sent.
        let wild = RenderQuality {
            spot_shadow_count: 99,
            shadow_map_size: 65536,
            ssao_scale: 4.0,
            ..RenderQuality::for_tier(2)
        }
        .clamped();
        assert_eq!(wild.spot_shadow_count, MAX_SPOT_SHADOWS as u32);
        assert_eq!(wild.shadow_map_size, 4096);
        assert_eq!(wild.ssao_scale, 1.0);
        // Runner daytime defaults: no fog/wet/bloom change,
        // clearcoat is the lobe paint always had.
        let day = SceneLights::default();
        assert_eq!(day.fog_density, 0.0);
        assert_eq!(day.fog_height_falloff, 0.0);
        assert_eq!(day.wetness, 0.0);
        assert_eq!(day.bloom, 0.0);
        assert_eq!(day.clearcoat, 1.0);
        assert_eq!(day.clearcoat_roughness, 0.04);
        assert_eq!(day.ground_y, 0.0);
        // Slice B/C defaults: shutter 180-degree, planar on
        // (gated by wetness, so Runner daytime is unaffected),
        // volumetrics on (gated by fog density).
        assert_eq!(day.motion_blur_shutter, 0.5);
        assert!(day.planar_enabled);
        assert_eq!(day.planar_budget_ms, 33.3);
        assert_eq!(day.volumetric_strength, 1.0);
        // Adaptive on by default; tier presets keep native res.
        assert!(day.adaptive.enabled);
        assert_eq!(day.adaptive.target_ms, 33.3);
        assert_eq!(low.render_scale, 1.0);
        assert_eq!(mid.render_scale, 1.0);
        assert_eq!(high.render_scale, 1.0);
        let scaled = RenderQuality {
            render_scale: 0.1,
            ..RenderQuality::for_tier(1)
        }
        .clamped();
        assert_eq!(scaled.render_scale, 0.5, "render scale floor");
        let scaled = RenderQuality {
            render_scale: 2.0,
            ..RenderQuality::for_tier(1)
        }
        .clamped();
        assert_eq!(scaled.render_scale, 1.0);
        // Explicit 0 = off survives clamping; nonzero clamps.
        let off = RenderQuality {
            ssao_scale: 0.0,
            motion_blur_samples: 0,
            planar_scale: 0.0,
            volumetric_steps: 0,
            volumetric_scale: 0.0,
            ..RenderQuality::for_tier(1)
        }
        .clamped();
        assert!(!off.ssao_enabled() && !off.motion_blur_enabled());
        assert_eq!(off.planar_scale, 0.0);
        assert_eq!(off.volumetric_steps, 0);
        assert_eq!(off.volumetric_scale, 0.0);
    }

    #[test]
    fn height_fog_thins_with_altitude() {
        let mut lights = SceneLights {
            fog_density: 0.04,
            fog_height_falloff: 0.25,
            ..SceneLights::default()
        };
        // Same 30 m ray: low fragment fogs far more than high.
        let low = lights.fog_factor_height(2.0, 1.0, 30.0);
        let high = lights.fog_factor_height(2.0, 20.0, 30.0);
        assert!(low > 0.35, "ground fog dense: {low}");
        assert!(high < 0.08, "high fragment nearly clear: {high}");
        assert!(low > high * 4.0);
        // Level ray at altitude: density scaled by exp(-k*h).
        let level_high = lights.fog_factor_height(12.0, 12.0, 30.0);
        let level_low = lights.fog_factor_height(0.0, 0.0, 30.0);
        assert!(level_high < level_low * 0.2, "{level_high} vs {level_low}");
        // Falloff 0 = the old flat exp2, exactly.
        lights.fog_height_falloff = 0.0;
        assert_eq!(
            lights.fog_factor_height(2.0, 20.0, 30.0),
            lights.fog_factor(30.0)
        );
        // ground_y shifts the dense layer.
        lights.fog_height_falloff = 0.25;
        lights.ground_y = 10.0;
        let shifted = lights.fog_factor_height(12.0, 11.0, 30.0);
        assert!((shifted - low).abs() < 1e-6, "{shifted} vs {low}");
    }

    #[test]
    fn aces_and_srgb_roundtrip() {
        for x in [0.0f32, 0.05, 0.18, 0.5, 1.0, 2.5, 8.0] {
            let y = aces(x);
            assert!((0.0..=1.0).contains(&y));
            if x <= 2.5 {
                let back = inverse_aces(y);
                assert!((back - x).abs() < 0.01, "aces inverse {x} -> {y} -> {back}");
            }
        }
        // HDR emissive survives to near-white, mid grey stays mid.
        assert!(aces(4.0) > 0.9);
        assert!(aces(0.18) > 0.15 && aces(0.18) < 0.35);
        for c in [0.0f32, 0.02, 0.2, 0.5, 0.85, 1.0] {
            let back = linear_to_srgb(srgb_to_linear(c));
            assert!((back - c).abs() < 1e-5, "srgb roundtrip {c} -> {back}");
        }
        // Piecewise, not gamma 2.2: dark values differ clearly.
        assert!((srgb_to_linear(0.1) - 0.1f32.powf(2.2)).abs() > 0.001);
    }

    #[test]
    fn spot_shadow_selection_and_camera() {
        let spot = |shadow: bool| SpotLight {
            position: [0.0, 6.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            color: [1.0; 3],
            intensity: 50.0,
            range: 30.0,
            inner_cone_degrees: 20.0,
            outer_cone_degrees: 40.0,
            cast_shadow: shadow,
        };
        let mut lights = SceneLights {
            spots: vec![spot(false), spot(true), spot(true), spot(true)],
            ..SceneLights::default()
        };
        // Tier 1 = 4 atlas slots (increment 2), first
        // casters in list order.
        assert_eq!(lights.spot_shadow_indices(), vec![1, 2, 3]);
        lights.quality = RenderQuality::for_tier(2);
        assert_eq!(lights.spot_shadow_indices(), vec![1, 2, 3]);
        lights.quality = RenderQuality::for_tier(0);
        assert_eq!(lights.spot_shadow_indices(), vec![1, 2]);
        // Shadow camera: ground under the lamp is centre-frame,
        // nearer the lamp = smaller z.
        let vp = spot_shadow_view_proj(&spot(true));
        // mat_transform_point does not divide by w; do it here
        // (perspective shadow camera).
        let project = |p: [f32; 3]| {
            let c = mat_transform_point(&vp, p);
            let w = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
            [c[0] / w, c[1] / w, c[2] / w]
        };
        let ground = project([0.0, 0.0, 0.0]);
        assert!(
            ground[0].abs() < 0.01 && ground[1].abs() < 0.01,
            "{ground:?}"
        );
        assert!(ground[2] > 0.0 && ground[2] < 1.0);
        let car_roof = project([0.0, 1.5, 0.0]);
        assert!(car_roof[2] < ground[2], "roof nearer lamp: {car_roof:?}");
    }

    #[test]
    fn shadow_cascade_texel_snap_is_stable() {
        // Sub-texel centre movement mostly does not move the
        // cascade: sweeping the centre 1 mm at a time across
        // 20 mm (texel world = 2*26/2048 ~= 25 mm) yields far
        // fewer distinct cascades than positions — the snap
        // quantizes to whole texels. Without snapping every
        // position would give a distinct matrix.
        let mut lights = SceneLights::default();
        // Compare the cascade x/y translation (the texel
        // grid position); depth translation stays continuous
        // by design and does not move shadow edges.
        let mut distinct: Vec<(u32, u32)> = Vec::new();
        for i in 0..20 {
            lights.shadow_center = [i as f32 * 0.001, 0.0, -8.0];
            let vp = lights.shadow_view_proj();
            let key = (vp[12].to_bits(), vp[13].to_bits());
            if !distinct.contains(&key) {
                distinct.push(key);
            }
        }
        assert!(distinct.len() <= 4, "{} distinct cascades", distinct.len());
        // A full metre move does move it.
        lights.shadow_center = [1.0, 0.0, -8.0];
        let vp = lights.shadow_view_proj();
        assert!(!distinct.contains(&(vp[12].to_bits(), vp[13].to_bits())));
    }

    #[test]
    fn spot_shadow_selection_by_importance() {
        let spot = |pos: [f32; 3], intensity: f32| SpotLight {
            position: pos,
            direction: [0.0, -1.0, 0.0],
            color: [1.0; 3],
            intensity,
            range: 30.0,
            inner_cone_degrees: 20.0,
            outer_cone_degrees: 40.0,
            cast_shadow: true,
        };
        let mut lights = SceneLights {
            // Dim far lamp listed first, bright near lamp last:
            // importance selection must pick the near/bright
            // ones, not list order.
            spots: vec![
                spot([100.0, 6.0, 0.0], 10.0),
                spot([50.0, 6.0, 0.0], 10.0),
                spot([2.0, 6.0, 0.0], 10.0),
                spot([3.0, 6.0, 0.0], 500.0),
            ],
            ..SceneLights::default()
        };
        lights.quality = RenderQuality::for_tier(0); // 2 slots
        assert_eq!(lights.spot_shadow_indices_from([0.0, 0.0, 0.0]), vec![3, 2]);
    }
}
