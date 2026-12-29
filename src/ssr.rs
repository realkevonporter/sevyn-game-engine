//! Screen-space reflections (Roadmap Step 5).
//!
//! Ray-marches the depth buffer in screen space. SSR only knows what is
//! on screen, so every hit carries a confidence and every miss falls
//! back to reflection probes / planar reflections — black where data is
//! missing is the refused shortcut. CPU reference march + WGSL version;
//! the renderer runs it at half resolution, quality-gated by tier.

use crate::math3::{clamp01, smoothstep, Vec2};

#[derive(Clone, Copy, Debug)]
pub struct SsrSettings {
    pub max_steps: u32,
    /// Initial step in UV units; grows geometrically (coarse far field).
    pub initial_step_uv: f32,
    pub step_growth: f32,
    /// Depth thickness: how far behind a surface the ray may pass and
    /// still count as hitting it. Too thin = missed hits (holes);
    /// too thick = false hits on background behind thin objects.
    pub thickness: f32,
    /// Binary refinement iterations after a coarse hit.
    pub refine_steps: u32,
}
impl Default for SsrSettings {
    fn default() -> Self {
        Self {
            max_steps: 64,
            initial_step_uv: 0.002,
            step_growth: 1.08,
            thickness: 0.5,
            refine_steps: 6,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SsrHit {
    pub uv: Vec2,
    /// 0..1 — how much to trust SSR over the probe/planar fallback.
    pub confidence: f32,
    pub steps_taken: u32,
}

/// Confidence policy: fade near screen edges (reflected content leaves
/// the frame), fade with roughness (SSR is a sharp reflection; rough
/// surfaces belong to probes), fade when the ray travels far (more
/// chances to have missed thin geometry between steps).
pub fn hit_confidence(uv: Vec2, roughness: f32, travel_uv: f32) -> f32 {
    let edge_dist = uv.x.min(1.0 - uv.x).min(uv.y).min(1.0 - uv.y);
    let edge_fade = smoothstep(0.0, 0.08, edge_dist);
    let rough_fade = 1.0 - smoothstep(0.35, 0.7, roughness);
    let travel_fade = 1.0 - 0.4 * smoothstep(0.2, 0.8, travel_uv);
    clamp01(edge_fade * rough_fade * travel_fade)
}

/// Fresnel weight for SSR confidence (v0.24.0, mirror of
/// postfx fs_ssr): normalized Schlick — 0.25 at normal
/// incidence, 1.0 at grazing. `cos_theta` = dot(view, normal).
pub fn fresnel_weight(cos_theta: f32) -> f32 {
    0.25 + 0.75 * (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5)
}

/// Planar early-out (v0.24.0): when the planar reflection
/// pass is active, up-facing pixels (world normal y above
/// the planar blend's full-weight region) skip SSR — planar
/// already reflects them and double-reflection was the bug.
pub fn planar_early_out(planar_active: bool, world_normal_y: f32) -> bool {
    planar_active && world_normal_y > 0.8
}

/// Weight given to the fallback (probe/planar) reflection: the exact
/// complement of SSR confidence, 1.0 on a miss. Blending is
/// `color = ssr * (1 - w) + fallback * w` — never a hard switch, which
/// would pop as rays start/stop hitting.
pub fn fallback_weight(hit: Option<&SsrHit>) -> f32 {
    match hit {
        None => 1.0,
        Some(h) => 1.0 - clamp01(h.confidence),
    }
}

/// March a ray through a linear-depth buffer (row-major, `width*height`,
/// positive view depth, 0 or +inf = sky/no geometry).
///
/// `origin_uv`/`origin_depth`: the reflecting pixel.
/// `direction_uv`: screen-space ray direction (normalized-ish; step
/// sizes are in UV units along it).
/// `depth_slope`: change in ray depth per unit UV traveled — the caller
/// projects the 3D reflection vector to derive both. Keeping projection
/// with the caller keeps this march testable without a camera model.
pub fn march(
    settings: &SsrSettings,
    depth_buffer: &[f32],
    width: usize,
    height: usize,
    origin_uv: Vec2,
    origin_depth: f32,
    direction_uv: Vec2,
    depth_slope: f32,
    roughness: f32,
) -> Option<SsrHit> {
    if width == 0 || height == 0 || depth_buffer.len() < width * height {
        return None;
    }
    let dir_len = direction_uv.length();
    if dir_len < 1e-6 {
        return None;
    }
    let dir = direction_uv * (1.0 / dir_len);
    let sample_depth = |uv: Vec2| -> Option<f32> {
        if !(0.0..1.0).contains(&uv.x) || !(0.0..1.0).contains(&uv.y) {
            return None;
        }
        let x = (uv.x * width as f32) as usize;
        let y = (uv.y * height as f32) as usize;
        let d = depth_buffer[y.min(height - 1) * width + x.min(width - 1)];
        if d > 0.0 && d.is_finite() {
            Some(d)
        } else {
            None
        }
    };

    let mut step = settings.initial_step_uv;
    let mut traveled = 0.0f32;
    for i in 0..settings.max_steps {
        let prev_traveled = traveled;
        traveled += step;
        step *= settings.step_growth;
        let uv = origin_uv + dir * traveled;
        let Some(scene_depth) = sample_depth(uv) else {
            if !(0.0..1.0).contains(&uv.x) || !(0.0..1.0).contains(&uv.y) {
                return None; // left the screen: fallback's job
            }
            continue; // sky gap: keep marching
        };
        let ray_depth = origin_depth + depth_slope * traveled;
        let behind = ray_depth - scene_depth;
        if behind > 0.0 {
            // Crossing between prev and current step. Binary-refine to
            // the crossing point, then verify with the thickness test
            // AT the refined point: a coarse step can jump clean over
            // the thickness window of a real surface (accept — refined
            // depths agree), while a ray passing behind a thin object
            // refines to the object's edge where ray depth is still far
            // behind its surface (reject, keep marching).
            let (mut lo, mut hi) = (prev_traveled, traveled);
            for _ in 0..settings.refine_steps {
                let mid = (lo + hi) * 0.5;
                let mid_uv = origin_uv + dir * mid;
                match sample_depth(mid_uv) {
                    Some(d) if origin_depth + depth_slope * mid > d => hi = mid,
                    _ => lo = mid,
                }
            }
            // Verify at `hi`, the side known to be behind a surface:
            // the midpoint can land on the sky side of a depth edge.
            let _ = lo;
            let hit_travel = hi;
            let hit_uv = origin_uv + dir * hit_travel;
            let hit_ray_depth = origin_depth + depth_slope * hit_travel;
            match sample_depth(hit_uv) {
                Some(d) if (hit_ray_depth - d).abs() <= settings.thickness => {
                    return Some(SsrHit {
                        uv: hit_uv,
                        confidence: hit_confidence(hit_uv, roughness, hit_travel),
                        steps_taken: i + 1,
                    });
                }
                _ => continue, // behind a thin object / background: march on
            }
        }
    }
    None
}

/// GPU SSR pass (half-res). Integration: postfx.rs; inputs are the HDR
/// color + linear depth + normal/roughness; output rgb = reflected
/// color, a = confidence for the composite's fallback blend.
pub const SSR_WGSL: &str = r#"
// Sevyn SSR: screen-space ray march with thickness test + confidence.
struct SsrParams {
    max_steps: u32,
    refine_steps: u32,
    initial_step_uv: f32,
    step_growth: f32,
    thickness: f32,
    _pad: vec3<f32>,
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    _pad2: f32,
};
@group(0) @binding(0) var scene_color: texture_2d<f32>;
@group(0) @binding(1) var scene_depth: texture_2d<f32>;
@group(0) @binding(2) var normal_roughness: texture_2d<f32>;
@group(0) @binding(3) var ssr_output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> params: SsrParams;
@group(0) @binding(5) var linear_sampler: sampler;

fn world_from_depth(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv * 2.0 - 1.0, depth, 1.0);
    let w = params.inv_view_proj * ndc;
    return w.xyz / w.w;
}

fn project_to_uv(world: vec3<f32>) -> vec3<f32> {
    let clip = params.view_proj * vec4<f32>(world, 1.0);
    let ndc = clip.xyz / clip.w;
    return vec3<f32>(ndc.xy * 0.5 + 0.5, ndc.z);
}

@compute @workgroup_size(8, 8)
fn ssr_march(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(ssr_output));
    let px = vec2<i32>(gid.xy);
    if (px.x >= dims.x || px.y >= dims.y) { return; }
    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(dims);
    let nr = textureLoad(normal_roughness, px, 0);
    let normal = normalize(nr.xyz * 2.0 - 1.0);
    let roughness = nr.w;
    let depth = textureLoad(scene_depth, px, 0).r;
    var result = vec4<f32>(0.0); // a=0: full fallback weight
    if (roughness < 0.7 && depth > 0.0) {
        let origin = world_from_depth(uv, depth);
        let view_dir = normalize(origin - params.camera_pos);
        let reflect_dir = reflect(view_dir, normal);
        // Screen-space march: step in world space, project each step.
        var step_len = 0.05;
        var traveled = 0.0;
        var prev_pos = origin;
        for (var i = 0u; i < params.max_steps; i++) {
            traveled += step_len;
            step_len *= params.step_growth;
            let pos = origin + reflect_dir * traveled;
            let projected = project_to_uv(pos);
            let suv = projected.xy;
            if (any(suv < vec2<f32>(0.0)) || any(suv > vec2<f32>(1.0))) { break; }
            let scene_d = textureSampleLevel(scene_depth, linear_sampler, suv, 0.0).r;
            let ray_d = projected.z;
            let behind = ray_d - scene_d;
            if (behind > 0.0 && behind < params.thickness) {
                // Binary refinement between prev_pos and pos.
                var lo = prev_pos;
                var hi = pos;
                for (var r = 0u; r < params.refine_steps; r++) {
                    let mid = (lo + hi) * 0.5;
                    let mp = project_to_uv(mid);
                    let md = textureSampleLevel(scene_depth, linear_sampler, mp.xy, 0.0).r;
                    if (mp.z > md) { hi = mid; } else { lo = mid; }
                }
                let hit_uv = project_to_uv((lo + hi) * 0.5).xy;
                let edge = min(min(hit_uv.x, 1.0 - hit_uv.x),
                               min(hit_uv.y, 1.0 - hit_uv.y));
                // Fresnel weight (v0.24.0, ssr.rs mirror).
                let cos_theta = clamp(dot(-view_dir, normal), 0.0, 1.0);
                let fresnel_w = 0.25 + 0.75 * pow(1.0 - cos_theta, 5.0);
                let confidence = smoothstep(0.0, 0.08, edge)
                    * (1.0 - smoothstep(0.35, 0.7, roughness)) * fresnel_w;
                let color = textureSampleLevel(scene_color, linear_sampler, hit_uv, 0.0).rgb;
                result = vec4<f32>(color, confidence);
                break;
            }
            prev_pos = pos;
        }
    }
    textureStore(ssr_output, px, result);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// 100x100 depth buffer: background wall at depth 20 on the right
    /// half, open (sky) on the left.
    fn wall_buffer() -> Vec<f32> {
        let mut buf = vec![0.0f32; 100 * 100];
        for y in 0..100 {
            for x in 50..100 {
                buf[y * 100 + x] = 20.0;
            }
        }
        buf
    }

    #[test]
    fn march_hits_wall() {
        let buf = wall_buffer();
        // Origin left of wall at depth 10, ray heading right and away:
        // ray depth crosses 20 after (20-10)/slope UV of travel.
        let hit = march(
            &SsrSettings::default(),
            &buf,
            100,
            100,
            Vec2::new(0.25, 0.5),
            10.0,
            Vec2::new(1.0, 0.0),
            40.0, // depth per UV: crosses 20 at travel 0.25 -> uv.x 0.5
            0.1,
        )
        .expect("should hit the wall");
        assert!((hit.uv.x - 0.5).abs() < 0.05, "hit at {:?}", hit.uv);
        assert!(hit.confidence > 0.5);
        assert!(fallback_weight(Some(&hit)) < 0.5);
    }

    #[test]
    fn march_misses_into_sky_and_falls_back() {
        let buf = wall_buffer();
        // Ray heading left, away from the wall, exits the screen.
        let hit = march(
            &SsrSettings::default(),
            &buf,
            100,
            100,
            Vec2::new(0.25, 0.5),
            10.0,
            Vec2::new(-1.0, 0.0),
            40.0,
            0.1,
        );
        assert!(hit.is_none());
        assert_eq!(fallback_weight(hit.as_ref()), 1.0);
    }

    #[test]
    fn thickness_rejects_thin_object_pass_behind() {
        // Background wall at 50, thin foreground stripe at 15 (x 60..65).
        // The ray passes *behind* the stripe (ray depth ~24 there):
        // thickness test must reject the stripe as a hit.
        let mut buf = vec![50.0f32; 100 * 100];
        for y in 0..100 {
            for x in 60..65 {
                buf[y * 100 + x] = 15.0;
            }
        }
        // Slope 40: crosses background depth 50 at travel 1.0 (off
        // screen), so rejecting the stripe means no hit at all.
        let hit = march(
            &SsrSettings::default(),
            &buf,
            100,
            100,
            Vec2::new(0.25, 0.5),
            10.0,
            Vec2::new(1.0, 0.0),
            40.0,
            0.1,
        );
        assert!(hit.is_none(), "stripe must not count as hit: {hit:?}");
        // Slope 60: same stripe rejected, then the ray legitimately
        // hits the background wall on screen.
        let hit2 = march(
            &SsrSettings::default(),
            &buf,
            100,
            100,
            Vec2::new(0.25, 0.5),
            10.0,
            Vec2::new(1.0, 0.0),
            60.0,
            0.1,
        )
        .expect("should hit background wall past the stripe");
        assert!(hit2.uv.x > 0.65, "hit past stripe at {:?}", hit2.uv);
    }

    #[test]
    fn confidence_fades() {
        let center = hit_confidence(Vec2::new(0.5, 0.5), 0.05, 0.1);
        let edge = hit_confidence(Vec2::new(0.01, 0.5), 0.05, 0.1);
        let rough = hit_confidence(Vec2::new(0.5, 0.5), 0.65, 0.1);
        assert!(center > 0.9);
        assert!(edge < center * 0.5);
        assert!(rough < center * 0.5);
    }

    #[test]
    fn degenerate_inputs_are_safe() {
        assert!(march(
            &SsrSettings::default(),
            &[],
            0,
            0,
            Vec2::ZERO,
            1.0,
            Vec2::new(1.0, 0.0),
            1.0,
            0.1
        )
        .is_none());
        let buf = wall_buffer();
        assert!(march(
            &SsrSettings::default(),
            &buf,
            100,
            100,
            Vec2::new(0.5, 0.5),
            10.0,
            Vec2::ZERO,
            1.0,
            0.1
        )
        .is_none());
    }

    #[test]
    fn wgsl_has_entry_point() {
        assert!(SSR_WGSL.contains("fn ssr_march"));
        assert!(SSR_WGSL.contains("thickness"));
    }

    #[test]
    fn fresnel_weight_and_planar_early_out() {
        assert!((fresnel_weight(1.0) - 0.25).abs() < 1e-6);
        assert!((fresnel_weight(0.0) - 1.0).abs() < 1e-6);
        assert!(fresnel_weight(0.5) > fresnel_weight(0.9));
        assert!(planar_early_out(true, 0.95));
        assert!(!planar_early_out(true, 0.5), "walls keep SSR");
        assert!(!planar_early_out(false, 0.95), "no planar, no early-out");
    }
}
