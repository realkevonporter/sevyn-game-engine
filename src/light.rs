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
//! attenuation. Shadow map: one directional cascade fitted to
//! a caller-provided centre+radius (Runner: around the player),
//! PCF 3x3 in the shader.

use crate::mesh::{cross, mat_look_at, mat_mul, normalize, sub, Mat4};

pub const MAX_POINT_SPOT: usize = 8;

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
    /// boost. 0 = dry.
    pub wetness: f32,
    /// Bloom strength 0..1 (bright-pass + blur + additive
    /// composite in the wgpu backend). 0 = off.
    pub bloom: f32,
    /// Scene time seconds (puddle shimmer / neon flicker phase).
    pub time: f32,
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
        }
    }
}

impl SceneLights {
    /// Fog factor 0 (clear) .. 1 (full fog colour) at a camera
    /// distance — same exp2 curve the shader applies.
    pub fn fog_factor(&self, distance: f32) -> f32 {
        if self.fog_density <= 0.0 {
            return 0.0;
        }
        let d = self.fog_density * distance.max(0.0);
        (1.0 - (-d * d).exp()).clamp(0.0, 1.0)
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
        let view = mat_look_at(eye, center, up);
        let proj = mat_ortho(-radius, radius, -radius, radius, 0.1, radius * 3.0 + 10.0);
        mat_mul(&proj, &view)
    }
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
    let d2 = (distance * distance).max(0.0001);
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
    ((cos_angle - cos_outer) / (cos_inner - cos_outer)).clamp(0.0, 1.0)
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
}
