//! Probe-based global illumination (Roadmap Step 5).
//!
//! Irradiance probes on a regular grid (baked in cook, blended at
//! runtime) plus reflection probes for glossy fallback where SSR has no
//! data. Deliberately probe-class GI, not a Lumen clone — the roadmap's
//! stated proper technique at this scale. Hemisphere ambient remains
//! only as the declared fallback when no valid probe covers a point;
//! it is never renamed "GI".

use crate::math3::{clamp01, smoothstep, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct IrradianceProbe {
    /// Baked irradiance (RGB).
    pub irradiance: Vec3,
    /// 0 = inside geometry / invalid, 1 = fully valid. Baked from
    /// occlusion tests at cook time; runtime blending weights by it so
    /// a probe buried in a wall does not leak light through it.
    pub validity: f32,
}

pub struct ProbeGrid {
    pub origin: Vec3,
    pub spacing: Vec3,
    pub dims: (usize, usize, usize),
    pub probes: Vec<IrradianceProbe>,
}
impl ProbeGrid {
    pub fn new(origin: Vec3, spacing: Vec3, dims: (usize, usize, usize)) -> Self {
        // Guard zero dims (draft would underflow in sample()).
        let dims = (dims.0.max(1), dims.1.max(1), dims.2.max(1));
        let count = dims.0 * dims.1 * dims.2;
        Self {
            origin,
            spacing,
            dims,
            probes: vec![
                IrradianceProbe {
                    irradiance: Vec3::ZERO,
                    validity: 0.0
                };
                count
            ],
        }
    }
    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.dims.1 + y) * self.dims.0 + x
    }
    pub fn set(&mut self, x: usize, y: usize, z: usize, probe: IrradianceProbe) {
        let i = self.index(x, y, z);
        self.probes[i] = probe;
    }
    pub fn probe_position(&self, x: usize, y: usize, z: usize) -> Vec3 {
        self.origin
            + Vec3::new(
                x as f32 * self.spacing.x,
                y as f32 * self.spacing.y,
                z as f32 * self.spacing.z,
            )
    }

    /// Trilinear sample with validity weighting. Each corner's
    /// trilinear weight is multiplied by its validity and the result
    /// renormalized; if total weight is negligible (outside the grid or
    /// all corners invalid) the declared `fallback` is returned with
    /// coverage 0 so callers know GI did not contribute.
    /// Returns (irradiance, coverage 0..1).
    pub fn sample(&self, pos: Vec3, fallback: Vec3) -> (Vec3, f32) {
        let local = Vec3::new(
            (pos.x - self.origin.x) / self.spacing.x.max(1e-6),
            (pos.y - self.origin.y) / self.spacing.y.max(1e-6),
            (pos.z - self.origin.z) / self.spacing.z.max(1e-6),
        );
        let max_idx = Vec3::new(
            (self.dims.0 - 1) as f32,
            (self.dims.1 - 1) as f32,
            (self.dims.2 - 1) as f32,
        );
        // Coverage fades outside the grid instead of clamping hard
        // (hard clamp smears edge probes across the whole exterior).
        let outside =
            (local.component_min(Vec3::ZERO) * -1.0) + (local - max_idx).component_max(Vec3::ZERO);
        let outside_dist = outside.length();
        let coverage_fade = 1.0 - smoothstep(0.0, 1.0, outside_dist);
        if coverage_fade <= 0.0 {
            return (fallback, 0.0);
        }
        let clamped = local.clamp(Vec3::ZERO, max_idx);
        let base = (
            (clamped.x.floor() as usize).min(self.dims.0.saturating_sub(2)),
            (clamped.y.floor() as usize).min(self.dims.1.saturating_sub(2)),
            (clamped.z.floor() as usize).min(self.dims.2.saturating_sub(2)),
        );
        // Single-probe axes: fraction is 0, both corners are the same.
        let frac = Vec3::new(
            if self.dims.0 > 1 {
                clamped.x - base.0 as f32
            } else {
                0.0
            },
            if self.dims.1 > 1 {
                clamped.y - base.1 as f32
            } else {
                0.0
            },
            if self.dims.2 > 1 {
                clamped.z - base.2 as f32
            } else {
                0.0
            },
        );
        let mut weighted = Vec3::ZERO;
        let mut total_weight = 0.0f32;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let w = (if dx == 0 { 1.0 - frac.x } else { frac.x })
                        * (if dy == 0 { 1.0 - frac.y } else { frac.y })
                        * (if dz == 0 { 1.0 - frac.z } else { frac.z });
                    let xi = (base.0 + dx).min(self.dims.0 - 1);
                    let yi = (base.1 + dy).min(self.dims.1 - 1);
                    let zi = (base.2 + dz).min(self.dims.2 - 1);
                    let probe = self.probes[self.index(xi, yi, zi)];
                    let weight = w * clamp01(probe.validity);
                    weighted = weighted + probe.irradiance * weight;
                    total_weight += weight;
                }
            }
        }
        if total_weight < 1e-4 {
            return (fallback, 0.0);
        }
        let irradiance = weighted * (1.0 / total_weight);
        // Coverage reflects how much valid probe weight backed the
        // sample (1 = fully valid neighborhood), faded at grid edge.
        let coverage = clamp01(total_weight) * coverage_fade;
        (fallback.lerp(irradiance, coverage), coverage)
    }
}

// ---- Reflection probes -------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct ReflectionProbe {
    pub position: Vec3,
    /// Influence radius; weight fades to zero at the edge.
    pub radius: f32,
    /// Index into the renderer's cubemap array.
    pub cubemap_index: u32,
    /// Authoring priority: interior probes outrank exterior ones where
    /// they overlap (a room's reflections should win inside the room).
    pub priority: i32,
}

/// Select up to two reflection probes to blend at `pos`, weights
/// normalized to sum to 1. Highest priority tier wins first; within a
/// tier, nearest by normalized distance. Empty = no probe covers the
/// point (caller falls back to sky/planar, declared).
pub fn select_reflection_probes(probes: &[ReflectionProbe], pos: Vec3) -> Vec<(u32, f32)> {
    let mut candidates: Vec<(&ReflectionProbe, f32)> = probes
        .iter()
        .filter_map(|p| {
            let d = pos.distance(p.position);
            if d >= p.radius {
                return None;
            }
            // Smooth falloff: full weight in the inner half, fading out.
            let w = 1.0 - smoothstep(0.5, 1.0, d / p.radius.max(1e-6));
            Some((p, w))
        })
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }
    let top_priority = candidates.iter().map(|(p, _)| p.priority).max().unwrap();
    candidates.retain(|(p, _)| p.priority == top_priority);
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    candidates.truncate(2);
    let total: f32 = candidates.iter().map(|(_, w)| w).sum();
    if total < 1e-6 {
        // All at their very edge: nearest probe at full weight beats
        // blending toward nothing.
        return vec![(candidates[0].0.cubemap_index, 1.0)];
    }
    candidates
        .iter()
        .map(|(p, w)| (p.cubemap_index, w / total))
        .collect()
}

/// GPU probe sampling. Integration: light.rs uploads the grid as a 3D
/// texture (rgb = irradiance, a = validity); the forward shader samples
/// it per fragment. Validity-weighted renormalization needs manual
/// trilinear (hardware filtering would blend invalid probes in).
pub const PROBE_GI_WGSL: &str = r#"
// Sevyn probe GI: validity-weighted trilinear irradiance sampling.
struct ProbeParams {
    origin: vec3<f32>,
    _pad0: f32,
    inv_spacing: vec3<f32>,
    _pad1: f32,
    dims: vec3<f32>,
    _pad2: f32,
};
@group(2) @binding(0) var probe_grid: texture_3d<f32>;
@group(2) @binding(1) var<uniform> probe_params: ProbeParams;

fn sample_irradiance_probes(world_pos: vec3<f32>,
                            fallback: vec3<f32>) -> vec3<f32> {
    let local = (world_pos - probe_params.origin) * probe_params.inv_spacing;
    let max_idx = probe_params.dims - vec3<f32>(1.0);
    let clamped = clamp(local, vec3<f32>(0.0), max_idx);
    let base = vec3<i32>(floor(clamped));
    let frac = clamped - vec3<f32>(base);
    var weighted = vec3<f32>(0.0);
    var total = 0.0;
    for (var dz = 0; dz < 2; dz++) {
        for (var dy = 0; dy < 2; dy++) {
            for (var dx = 0; dx < 2; dx++) {
                let offset = vec3<i32>(dx, dy, dz);
                let w = mix(1.0 - frac.x, frac.x, f32(dx))
                      * mix(1.0 - frac.y, frac.y, f32(dy))
                      * mix(1.0 - frac.z, frac.z, f32(dz));
                let coord = min(base + offset, vec3<i32>(max_idx));
                let probe = textureLoad(probe_grid, coord, 0);
                let weight = w * clamp(probe.a, 0.0, 1.0);
                weighted += probe.rgb * weight;
                total += weight;
            }
        }
    }
    if (total < 1e-4) { return fallback; }
    return mix(fallback, weighted / total, clamp(total, 0.0, 1.0));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_2() -> ProbeGrid {
        let mut g = ProbeGrid::new(Vec3::ZERO, Vec3::splat(10.0), (2, 2, 2));
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    g.set(
                        x,
                        y,
                        z,
                        IrradianceProbe {
                            irradiance: Vec3::splat(x as f32), // 0 at x=0, 1 at x=10
                            validity: 1.0,
                        },
                    );
                }
            }
        }
        g
    }

    #[test]
    fn trilinear_midpoint_blends() {
        let g = grid_2();
        let (irr, cov) = g.sample(Vec3::new(5.0, 5.0, 5.0), Vec3::ZERO);
        assert!((irr.x - 0.5).abs() < 1e-5, "midpoint {irr:?}");
        assert!((cov - 1.0).abs() < 1e-5);
        let (at_probe, _) = g.sample(Vec3::new(10.0, 0.0, 0.0), Vec3::ZERO);
        assert!((at_probe.x - 1.0).abs() < 1e-5);
    }

    #[test]
    fn invalid_probes_do_not_leak() {
        let mut g = grid_2();
        // All x=1 probes buried in a wall: bright but invalid.
        for z in 0..2 {
            for y in 0..2 {
                g.set(
                    1,
                    y,
                    z,
                    IrradianceProbe {
                        irradiance: Vec3::splat(100.0),
                        validity: 0.0,
                    },
                );
            }
        }
        let (irr, cov) = g.sample(Vec3::new(5.0, 5.0, 5.0), Vec3::ZERO);
        // Only the x=0 (dark) probes contribute; renormalized to dark,
        // coverage halved because half the weight was invalid.
        assert!(irr.x < 0.01, "leaked {irr:?}");
        assert!((cov - 0.5).abs() < 1e-5);
    }

    #[test]
    fn outside_grid_falls_back() {
        let g = grid_2();
        let fallback = Vec3::new(0.2, 0.3, 0.4);
        let (irr, cov) = g.sample(Vec3::new(500.0, 0.0, 0.0), fallback);
        assert_eq!(irr, fallback);
        assert_eq!(cov, 0.0);
    }

    #[test]
    fn reflection_probe_selection_and_priority() {
        let probes = [
            ReflectionProbe {
                position: Vec3::ZERO,
                radius: 50.0,
                cubemap_index: 0,
                priority: 0,
            },
            ReflectionProbe {
                position: Vec3::new(10.0, 0.0, 0.0),
                radius: 20.0,
                cubemap_index: 1,
                priority: 1, // interior probe wins inside
            },
        ];
        let sel = select_reflection_probes(&probes, Vec3::new(10.0, 0.0, 0.0));
        assert_eq!(sel.len(), 1);
        assert_eq!(sel[0].0, 1);
        // Far away: nothing covers.
        assert!(select_reflection_probes(&probes, Vec3::new(500.0, 0.0, 0.0)).is_empty());
    }

    #[test]
    fn reflection_blend_weights_normalized() {
        let probes = [
            ReflectionProbe {
                position: Vec3::ZERO,
                radius: 30.0,
                cubemap_index: 0,
                priority: 0,
            },
            ReflectionProbe {
                position: Vec3::new(20.0, 0.0, 0.0),
                radius: 30.0,
                cubemap_index: 1,
                priority: 0,
            },
        ];
        let sel = select_reflection_probes(&probes, Vec3::new(10.0, 0.0, 0.0));
        assert_eq!(sel.len(), 2);
        let sum: f32 = sel.iter().map(|(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn wgsl_has_entry_point() {
        assert!(PROBE_GI_WGSL.contains("fn sample_irradiance_probes"));
    }
}

/// Staged bounce coefficient (v0.24.0): probes now carry
/// BOUNCE-ONLY irradiance (see bake_from_scene), which is
/// much darker than the old direct+hemisphere bake that
/// double-counted every direct light the mesh shader also
/// shades per fragment. The coefficient is staged above the
/// physical ground-albedo product so the correction does
/// not crater night scenes in one step; screenshot A/B on
/// llvmpipe (render_underground, mean luminance 60.5
/// before, 27.0 after the full v0.24 pass) measured 23.4
/// at coefficient 1.6 with raw
/// ambient-ground albedo — severe — so the coefficient is
/// staged at 3.0 with an albedo-clamped ground colour.
/// Lower toward 1.0 as real occlusion-baked probes land
/// and scenes re-author ambient around bounce-only GI.
pub const PROBE_BOUNCE_COEFFICIENT: f32 = 3.0;

/// Bake a probe grid analytically from one frame's scene
/// lights (increment 2 integration; bounce-only v0.24.0).
///
/// Irradiance at each probe = hemisphere ambient (the
/// declared indirect base the shader's fallback also uses)
/// + ONE ground bounce of the direct lights: directional,
/// point and spot direct irradiance (same attenuation/cone
/// curves as the shader, 1/pi-ish diffuse factor) reflected
/// off the ground ambient colour, fading with height,
/// scaled by PROBE_BOUNCE_COEFFICIENT.
///
/// The direct term itself is deliberately NOT baked in:
/// fs_mesh shades every direct light per fragment, so a
/// probe containing direct irradiance double-counted it
/// (probe ambient + direct = washed, over-bright diffuse
/// near lamps). Honest label: hemisphere + one-bounce
/// approximation, not path-traced GI; validity is 1
/// everywhere (no occlusion bake yet — cook-side probe
/// occlusion is the declared next step, and the validity
/// weighting already handles it when it lands).
pub fn bake_from_scene(
    lights: &crate::light::SceneLights,
    center: Vec3,
    radius: f32,
    dims: (usize, usize, usize),
) -> ProbeGrid {
    let radius = radius.max(1.0);
    let origin = Vec3::new(center.x - radius, lights.ground_y, center.z - radius);
    let spacing = Vec3::new(
        (2.0 * radius) / (dims.0.max(2) - 1) as f32,
        (radius * 0.5) / (dims.1.max(2) - 1) as f32,
        (2.0 * radius) / (dims.2.max(2) - 1) as f32,
    );
    let mut grid = ProbeGrid::new(origin, spacing, dims);
    let hemi = Vec3::new(
        (lights.ambient_sky[0] + lights.ambient_ground[0]) * 0.5,
        (lights.ambient_sky[1] + lights.ambient_ground[1]) * 0.5,
        (lights.ambient_sky[2] + lights.ambient_ground[2]) * 0.5,
    ) * lights.ambient_intensity;
    for z in 0..grid.dims.2 {
        for y in 0..grid.dims.1 {
            for x in 0..grid.dims.0 {
                let p = grid.probe_position(x, y, z);
                // Direct irradiance at the probe: bounce
                // SOURCE only, never added to the probe.
                let mut direct = Vec3::ZERO;
                if let Some(d) = lights.directional {
                    let up_cos = d.direction[1].clamp(0.0, 1.0);
                    direct = direct
                        + Vec3::new(d.color[0], d.color[1], d.color[2])
                            * (d.intensity * up_cos * 0.35);
                }
                for pl in &lights.points {
                    let dist = p.distance(Vec3::from_array(pl.position));
                    let a = crate::light::attenuation(dist, pl.range);
                    direct = direct
                        + Vec3::new(pl.color[0], pl.color[1], pl.color[2])
                            * (pl.intensity * a * 0.32);
                }
                for sl in &lights.spots {
                    let to = p - Vec3::from_array(sl.position);
                    let dist = to.length();
                    if dist < 1e-4 {
                        continue;
                    }
                    let dir = Vec3::from_array(sl.direction).normalized();
                    let cos_angle = (to * (1.0 / dist)).dot(dir);
                    let cos_outer = sl.outer_cone_degrees.to_radians().cos();
                    let cos_inner = sl.inner_cone_degrees.to_radians().cos();
                    let cone = if cos_inner > cos_outer {
                        clamp01((cos_angle - cos_outer) / (cos_inner - cos_outer))
                    } else if cos_angle >= cos_outer {
                        1.0
                    } else {
                        0.0
                    };
                    let a = crate::light::attenuation(dist, sl.range);
                    direct = direct
                        + Vec3::new(sl.color[0], sl.color[1], sl.color[2])
                            * (sl.intensity * a * cone * 0.32);
                }
                // One ground bounce: direct light reflected by
                // the ground ambient colour, fading with height.
                let height_fade = 1.0 / (1.0 + (p.y - lights.ground_y).max(0.0) * 0.15);
                // Ground albedo estimate from the ambient
                // ground colour: ambient_ground is a (often
                // dark night) irradiance colour, not an
                // albedo — using it raw made the bounce
                // vanish at night (screenshot A/B: mean
                // luminance 60 -> 23). Scale + clamp to a
                // plausible ground albedo range instead.
                let albedo = |c: f32| (c * 2.5).clamp(0.22, 0.5);
                let bounce = Vec3::new(
                    direct.x * albedo(lights.ambient_ground[0]),
                    direct.y * albedo(lights.ambient_ground[1]),
                    direct.z * albedo(lights.ambient_ground[2]),
                ) * (0.5 * height_fade * PROBE_BOUNCE_COEFFICIENT);
                grid.set(
                    x,
                    y,
                    z,
                    IrradianceProbe {
                        irradiance: hemi + bounce,
                        validity: 1.0,
                    },
                );
            }
        }
    }
    grid
}

#[cfg(test)]
mod bake_tests {
    use super::*;
    use crate::light::{PointLight, SceneLights};

    #[test]
    fn bake_brightens_near_point_light() {
        let mut lights = SceneLights::default();
        lights.directional = None;
        lights.ambient_intensity = 0.1;
        lights.points.push(PointLight {
            position: [0.0, 2.0, 0.0],
            color: [1.0, 0.5, 0.25],
            intensity: 50.0,
            range: 20.0,
            cast_shadow: false,
        });
        let grid = bake_from_scene(&lights, Vec3::ZERO, 10.0, (5, 3, 5));
        let (near, cov) = grid.sample(Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO);
        let (far, _) = grid.sample(Vec3::new(9.0, 1.0, 9.0), Vec3::ZERO);
        assert!(cov > 0.9);
        assert!(near.x > far.x * 2.0, "near {near:?} far {far:?}");
        assert!(
            near.x > near.y && near.y > near.z,
            "colour preserved {near:?}"
        );
    }

    #[test]
    fn bake_is_bounce_only_no_direct_double_count() {
        // No ambient at all: the probe near a strong point
        // light must carry only the ground bounce of its
        // direct irradiance — a small fraction of the direct
        // term fs_mesh shades per fragment — never the
        // direct term itself (the pre-v0.24 double-count).
        let mut lights = SceneLights::default();
        lights.directional = None;
        lights.ambient_intensity = 0.0;
        lights.points.push(PointLight {
            position: [0.0, 2.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 50.0,
            range: 20.0,
            cast_shadow: false,
        });
        let grid = bake_from_scene(&lights, Vec3::ZERO, 10.0, (5, 3, 5));
        let (near, _) = grid.sample(Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO);
        // Direct irradiance at the sample point (1 m from
        // the lamp) is intensity * attenuation * 0.32 = 16;
        // the bounce-only probe must be a small fraction of
        // that, never the direct term itself.
        assert!(near.x > 0.05, "bounce present {near:?}");
        // Staged coefficient (3.0) keeps this under half the
        // direct term even beside the lamp; it falls as the
        // coefficient stages down toward physical.
        assert!(near.x < 16.0 * 0.5, "direct leaked into probe {near:?}");
    }
}
