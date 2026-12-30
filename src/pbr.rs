//! CPU mirror of the mesh-shader PBR core (leap A).
//!
//! The WGSL in `wgpu_backend::MESH_SHADER` is the shipping
//! implementation; these functions mirror its formulas
//! exactly so the BRDF's energy behaviour is unit-testable
//! without a GPU (directional-albedo integration below).
//! Keep the two in sync: distribution / visibility /
//! fresnel / diffuse / energy compensation / env DFG.
//!
//! What changed vs the v0.24.0 core and why:
//! - Height-correlated Smith visibility replaces the
//!   separable Schlick-GGX product: correct masking/
//!   shadowing correlation, brighter rough grazing
//!   specular without the separable term's energy leak.
//! - Energy-calibrated Burley diffuse replaces Lambert:
//!   rough surfaces retro-reflect at grazing (asphalt
//!   toward headlights, cloth, tires) instead of the
//!   flat Lambert falloff. The FD90 coefficient is 1.2
//!   rather than Disney's 2.0 because 2.0 integrates to
//!   a directional albedo of ~1.38 at roughness 1 /
//!   grazing view (measured by the test below); 1.2
//!   keeps every tested configuration <= ~1.09 while
//!   retaining most of the retro lobe.
//! - Multiscatter energy compensation: single-scatter
//!   GGX loses most energy at high roughness (a rough
//!   metal integrates to ~0.31 at roughness 1, normal
//!   view), which read as dead/black rough metal and
//!   paint. A calibrated multiplier restores part of
//!   the multiscattered energy, scaled by F0 (metals
//!   gain, dielectrics barely move) and faded at
//!   grazing view where single scatter already returns
//!   most energy. It is deliberately conservative:
//!   compensated directional albedo stays <= ~1.07 in
//!   the integration test rather than chasing 1.0 with
//!   an analytic Ess fit that overshoots (the Karis
//!   DFG fit's scale+bias underestimates Ess at high
//!   roughness, so 1 + F0*(1/Ess - 1) overbrightens
//!   rough metal by 20-50%).
//! - Karis/Lazarov analytic env-BRDF (split-sum DFG)
//!   replaces the ad-hoc `fresnel * (1-roughness)^2`
//!   environment weight, and Lagarde's roughness-aware
//!   fresnel caps grazing reflectance by roughness
//!   (rough surfaces no longer mirror at grazing).

/// GGX/Trowbridge-Reitz normal distribution. Mirror of
/// WGSL `distribution_ggx`.
pub fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    a2 / (std::f32::consts::PI * d * d).max(1e-7)
}

/// Height-correlated Smith visibility V (already includes
/// the 1/(4*NdotL*NdotV) factor, so specular = D*V*F).
/// Mirror of WGSL `visibility_smith`.
pub fn visibility_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ggx_v = n_dot_l * (n_dot_v * n_dot_v * (1.0 - a2) + a2).sqrt();
    let ggx_l = n_dot_v * (n_dot_l * n_dot_l * (1.0 - a2) + a2).sqrt();
    0.5 / (ggx_v + ggx_l).max(1e-5)
}

/// Schlick fresnel, scalar F0. Mirror of WGSL
/// `fresnel_schlick` (vec3 there).
pub fn fresnel_schlick(cos_theta: f32, f0: f32) -> f32 {
    f0 + (1.0 - f0) * (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5)
}

/// Lagarde roughness-aware fresnel for image-based terms:
/// grazing reflectance is capped at (1 - roughness)
/// instead of 1, so rough surfaces stop mirroring at
/// grazing angles. Mirror of WGSL `fresnel_roughness`.
pub fn fresnel_roughness(cos_theta: f32, f0: f32, roughness: f32) -> f32 {
    let f90 = (1.0 - roughness).max(f0);
    f0 + (f90 - f0) * (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5)
}

/// Energy-calibrated Burley diffuse factor (multiplies
/// albedo/pi). Mirror of WGSL `burley_diffuse`.
pub fn burley_diffuse(n_dot_v: f32, n_dot_l: f32, v_dot_h: f32, roughness: f32) -> f32 {
    let fd90 = 0.5 + 1.2 * roughness * v_dot_h * v_dot_h;
    let light = 1.0 + (fd90 - 1.0) * (1.0 - n_dot_l.clamp(0.0, 1.0)).powi(5);
    let view = 1.0 + (fd90 - 1.0) * (1.0 - n_dot_v.clamp(0.0, 1.0)).powi(5);
    light * view
}

/// Multiscatter energy-compensation multiplier for the
/// single-scatter specular lobe, per F0 channel. Mirror
/// of WGSL `energy_compensation`.
pub fn energy_compensation(f0: f32, roughness: f32, n_dot_v: f32) -> f32 {
    let t = ((roughness - 0.35) / 0.65).max(0.0);
    let k = 0.9 * t * t * (0.35 + 0.65 * n_dot_v.clamp(0.0, 1.0));
    1.0 + f0 * k
}

/// Karis/Lazarov analytic split-sum DFG approximation:
/// env specular weight = F0 * scale + bias. Mirror of
/// WGSL `env_brdf_approx`.
pub fn env_brdf_approx(roughness: f32, n_dot_v: f32) -> (f32, f32) {
    let r = [
        -roughness + 1.0,
        -0.0275 * roughness + 0.0425,
        -0.572 * roughness + 1.04,
        0.022 * roughness - 0.04,
    ];
    let a004 = (r[0] * r[0]).min((-9.28 * n_dot_v).exp2()) * r[0] + r[1];
    (-1.04 * a004 + r[2], 1.04 * a004 + r[3])
}

/// One light's BRDF (without radiance / NdotL, without
/// clearcoat), scalar-albedo form for integration tests.
/// Mirror of the base lobe of WGSL `pbr_light`.
pub fn brdf(
    n_dot_v: f32,
    n_dot_l: f32,
    n_dot_h: f32,
    v_dot_h: f32,
    albedo: f32,
    metallic: f32,
    roughness: f32,
) -> f32 {
    let f0 = 0.04 + (albedo - 0.04) * metallic;
    let d = distribution_ggx(n_dot_h, roughness);
    let v = visibility_smith(n_dot_v, n_dot_l, roughness);
    let f = fresnel_schlick(v_dot_h, f0);
    let spec = energy_compensation(f0, roughness, n_dot_v) * d * v * f;
    let kd = (1.0 - f) * (1.0 - metallic);
    kd * albedo / std::f32::consts::PI
        * burley_diffuse(n_dot_v, n_dot_l, v_dot_h, roughness)
        + spec
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Directional albedo: integrate BRDF * NdotL over the
    /// light hemisphere for a fixed view angle. Energy
    /// conservation means <= 1 (small tolerance for the
    /// calibrated approximations). Grid is coarse, so only
    /// roughness >= 0.3 is asserted (narrower lobes alias
    /// under the grid and under-report).
    fn directional_albedo(roughness: f32, metallic: f32, view_deg: f32) -> f32 {
        let ndv = view_deg.to_radians().cos();
        let v = [view_deg.to_radians().sin(), 0.0, ndv];
        let (nt, np) = (120usize, 240usize);
        let mut total = 0.0f64;
        for i in 0..nt {
            let theta = (i as f64 + 0.5) / nt as f64 * std::f64::consts::FRAC_PI_2;
            let (ndl, st) = (theta.cos(), theta.sin());
            for j in 0..np {
                let phi = (j as f64 + 0.5) / np as f64 * std::f64::consts::TAU;
                let l = [st * phi.cos(), st * phi.sin(), ndl];
                let h = [l[0] + v[0] as f64, l[1], l[2] + v[2] as f64];
                let hl = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
                let ndh = (h[2] / hl).max(0.0);
                let vdh = ((v[0] as f64 * h[0] + v[2] as f64 * h[2]) / hl).max(0.0);
                total += brdf(
                    ndv,
                    ndl as f32,
                    ndh as f32,
                    vdh as f32,
                    1.0,
                    metallic,
                    roughness,
                ) as f64
                    * ndl
                    * st;
            }
        }
        (total
            * (std::f64::consts::FRAC_PI_2 / nt as f64)
            * (std::f64::consts::TAU / np as f64)) as f32
    }

    #[test]
    fn brdf_conserves_energy() {
        for roughness in [0.3, 0.6, 1.0] {
            for metallic in [0.0, 1.0] {
                for view_deg in [0.0, 60.0, 85.0] {
                    let out = directional_albedo(roughness, metallic, view_deg);
                    assert!(
                        out <= 1.10,
                        "roughness {roughness} metallic {metallic} view {view_deg}: \
                         directional albedo {out} exceeds energy budget"
                    );
                    assert!(
                        out > 0.45,
                        "roughness {roughness} metallic {metallic} view {view_deg}: \
                         directional albedo {out} is implausibly dark"
                    );
                }
            }
        }
    }

    #[test]
    fn rough_metal_recovers_multiscatter_energy() {
        // Single-scatter GGX at roughness 1 / normal view
        // integrates to ~0.31 for a white metal; the
        // compensation must lift it materially without
        // breaking the energy bound above.
        let compensated = directional_albedo(1.0, 1.0, 0.0);
        assert!(
            compensated > 0.5,
            "rough metal still dead: {compensated}"
        );
        // Dielectrics barely move (F0 0.04).
        assert!(energy_compensation(0.04, 1.0, 1.0) < 1.05);
        // Smooth surfaces are untouched.
        assert_eq!(energy_compensation(1.0, 0.2, 1.0), 1.0);
        // Grazing view compensates less than normal view.
        assert!(
            energy_compensation(1.0, 1.0, 0.05)
                < energy_compensation(1.0, 1.0, 1.0)
        );
    }

    #[test]
    fn burley_retro_reflects_at_grazing() {
        // Rough surface, grazing light+view: Burley factor
        // must exceed Lambert (1.0); head-on it must stay
        // near Lambert so mid-tone exposure does not shift.
        assert!(burley_diffuse(0.1, 0.1, 0.95, 1.0) > 1.3);
        let head_on = burley_diffuse(1.0, 1.0, 1.0, 0.8);
        assert!((head_on - 1.0).abs() < 0.01, "head-on {head_on}");
        // Smooth surfaces keep Lambert behaviour.
        assert!(burley_diffuse(0.1, 0.1, 0.95, 0.0) < 1.0);
    }

    #[test]
    fn env_brdf_endpoints() {
        // Smooth, normal view: scale+bias ~= 1 (full env
        // reflection for F0 = 1), bias ~ 0.
        let (scale, bias) = env_brdf_approx(0.0, 1.0);
        assert!((scale + bias - 1.0).abs() < 0.02, "{scale} {bias}");
        assert!(bias.abs() < 0.02, "{bias}");
        // Rough surfaces reflect less env energy overall.
        let (rs, rb) = env_brdf_approx(1.0, 1.0);
        assert!(rs + rb < 0.55, "{} {}", rs, rb);
        // Grazing view reflects more than normal view.
        let (gs, gb) = env_brdf_approx(0.4, 0.05);
        let (ns, nb) = env_brdf_approx(0.4, 1.0);
        assert!(0.04 * gs + gb > 0.04 * ns + nb);
    }

    #[test]
    fn roughness_fresnel_caps_grazing() {
        // Rough dielectric at grazing: capped well below
        // the mirror-like 1.0 of plain Schlick.
        assert!(fresnel_roughness(0.0, 0.04, 0.9) < 0.15);
        assert!(fresnel_schlick(0.0, 0.04) > 0.99);
        // Smooth surface keeps the full grazing rise.
        assert!(fresnel_roughness(0.0, 0.04, 0.0) > 0.99);
        // Normal incidence is F0 regardless of roughness.
        assert!((fresnel_roughness(1.0, 0.04, 0.9) - 0.04).abs() < 1e-6);
    }
}
