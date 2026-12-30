//! Water + sky (track A): Gerstner wave displacement with
//! analytic normals, sum-of-sines normal detail, Fresnel
//! reflection/refraction, Beer-Lambert absorption, physical
//! sun position by time of day, day/night grading curves, and
//! analytic height-fog integration. Adapted from the
//! audio-world draft crate (tested logic), ported to
//! `crate::math3`, extended with real Gerstner waves (the
//! draft was sine-height only), tier-scaled quality knobs,
//! and frame-cost counters.
//!
//! Honest label: the sky model is a simplified solar-position
//! calculation (declination + hour angle) driving colour /
//! intensity curves — not a full Preetham/Hosek-Wilkie
//! spectral scattering integral. Correct sun *placement* and
//! plausible grading; spectral scattering is a later
//! shader-side upgrade behind the same inputs.

use crate::math3::{clamp, clamp01, lerp, smoothstep, Vec3};

// ------------------------------------------------------- quality + counters

/// Adaptive quality knobs for water/sky, tier-scaled to match
/// `RenderQuality::for_tier` (0 low, 1 default, 2 high).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterSkyQuality {
    pub tier: u8,
    /// Max Gerstner waves evaluated per vertex.
    pub max_gerstner_waves: usize,
    /// Max sine detail waves evaluated per fragment/vertex.
    pub max_detail_waves: usize,
    /// Gerstner displacement on (off = sine height only,
    /// flat-shaded normal detail still applies).
    pub gerstner_enabled: bool,
    /// Planar reflection resolution scale (renderer knob,
    /// carried here so one tier drives the whole surface).
    pub reflection_scale: f32,
    /// Height-fog inscatter (sun glow) enabled.
    pub fog_inscatter_enabled: bool,
}

impl WaterSkyQuality {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => Self {
                tier: 0,
                max_gerstner_waves: 2,
                max_detail_waves: 2,
                gerstner_enabled: false,
                reflection_scale: 0.25,
                fog_inscatter_enabled: false,
            },
            1 => Self {
                tier: 1,
                max_gerstner_waves: 4,
                max_detail_waves: 4,
                gerstner_enabled: true,
                reflection_scale: 0.5,
                fog_inscatter_enabled: true,
            },
            _ => Self {
                tier: 2,
                max_gerstner_waves: 8,
                max_detail_waves: 8,
                gerstner_enabled: true,
                reflection_scale: 1.0,
                fog_inscatter_enabled: true,
            },
        }
    }
}

impl Default for WaterSkyQuality {
    fn default() -> Self {
        Self::for_tier(1)
    }
}

/// Frame-cost instrumentation for water/sky evaluation.
/// Cumulative until `reset_frame`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaterSkyCounters {
    pub surface_evals: u64,
    pub gerstner_waves_evaluated: u64,
    pub detail_waves_evaluated: u64,
    pub fresnel_evals: u64,
    pub fog_evals: u64,
    pub sky_evals: u64,
}

impl WaterSkyCounters {
    pub fn reset_frame(&mut self) {
        *self = Self::default();
    }
    /// Relative CPU-cost proxy (not milliseconds).
    pub fn estimated_cost_units(&self) -> u64 {
        self.surface_evals * 4
            + self.gerstner_waves_evaluated * 6
            + self.detail_waves_evaluated * 3
            + self.fresnel_evals
            + self.fog_evals * 2
            + self.sky_evals * 8
    }
}

// --------------------------------------------------------------------- water

/// F0 reflectance at normal incidence from index of refraction.
pub fn f0_from_ior(ior: f32) -> f32 {
    let r = (1.0 - ior) / (1.0 + ior);
    r * r
}

/// Schlick Fresnel approximation. `cos_theta` =
/// dot(view, normal) in [0,1]. Water: ~2% reflective looking
/// straight down, ~100% at grazing angles — why a lake
/// mirrors the sky at sunset but shows the bottom from a dock.
pub fn fresnel_schlick(cos_theta: f32, f0: f32) -> f32 {
    let c = clamp01(cos_theta);
    f0 + (1.0 - f0) * (1.0 - c).powi(5)
}

pub fn reflect(incident: Vec3, normal: Vec3) -> Vec3 {
    incident - normal * (2.0 * incident.dot(normal))
}

/// Snell refraction. `eta` = ior_incident / ior_transmitted.
/// Returns None on total internal reflection.
pub fn refract(incident: Vec3, normal: Vec3, eta: f32) -> Option<Vec3> {
    let cos_i = -incident.dot(normal);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if k < 0.0 {
        None
    } else {
        Some(incident * eta + normal * (eta * cos_i - k.sqrt()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterOptics {
    pub ior: f32,
    /// Absorption per metre (Beer-Lambert): red dies first.
    pub absorption_per_m: Vec3,
    pub deep_colour: Vec3,
    pub shallow_colour: Vec3,
}

impl Default for WaterOptics {
    fn default() -> Self {
        Self {
            ior: 1.33,
            absorption_per_m: Vec3::new(0.45, 0.08, 0.03),
            deep_colour: Vec3::new(0.01, 0.05, 0.09),
            shallow_colour: Vec3::new(0.05, 0.25, 0.28),
        }
    }
}

impl WaterOptics {
    /// Blend factor between refracted (underwater) and
    /// reflected (sky) colour for a view direction hitting a
    /// surface with `normal`.
    pub fn reflection_weight(&self, view_dir: Vec3, normal: Vec3) -> f32 {
        let cos_theta = clamp01((view_dir * -1.0).dot(normal));
        fresnel_schlick(cos_theta, f0_from_ior(self.ior))
    }
    /// Beer-Lambert transmittance through `depth_m`, per channel.
    pub fn transmittance(&self, depth_m: f32) -> Vec3 {
        let d = depth_m.max(0.0);
        Vec3::new(
            (-self.absorption_per_m.x * d).exp(),
            (-self.absorption_per_m.y * d).exp(),
            (-self.absorption_per_m.z * d).exp(),
        )
    }
    /// Water body colour at a given depth (shallow -> deep).
    pub fn body_colour(&self, depth_m: f32) -> Vec3 {
        let t = self.transmittance(depth_m);
        let avg = (t.x + t.y + t.z) / 3.0;
        self.deep_colour.lerp(self.shallow_colour, clamp01(avg))
    }
    /// Full surface shading blend: reflected sky vs refracted
    /// body colour by Fresnel. The CPU reference the shader
    /// mirrors; also used for low-tier vertex-colour water.
    pub fn shade(
        &self,
        view_dir: Vec3,
        normal: Vec3,
        sky_colour: Vec3,
        depth_m: f32,
        counters: &mut WaterSkyCounters,
    ) -> Vec3 {
        counters.fresnel_evals += 1;
        let weight = self.reflection_weight(view_dir, normal);
        self.body_colour(depth_m).lerp(sky_colour, weight)
    }
}

// --------------------------------------------------------------------- waves

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wave {
    /// Horizontal direction (normalized in evaluation).
    pub direction: Vec3,
    pub wavelength_m: f32,
    pub amplitude_m: f32,
    /// Phase speed multiplier; 1 = deep-water dispersion.
    pub speed_factor: f32,
}

impl Wave {
    /// Angular frequency from deep-water dispersion:
    /// omega = sqrt(g*k).
    pub fn angular_frequency(&self) -> f32 {
        let k = std::f32::consts::TAU / self.wavelength_m.max(0.01);
        (9.81 * k).sqrt() * self.speed_factor
    }
    pub fn wave_number(&self) -> f32 {
        std::f32::consts::TAU / self.wavelength_m.max(0.01)
    }
    /// Phase velocity (m/s): longer waves travel faster.
    pub fn phase_speed(&self) -> f32 {
        self.angular_frequency() / self.wave_number()
    }
}

/// Sum-of-sines height + analytic normal perturbation.
/// Returns (height_m, normal). Small amplitudes relative to
/// wavelength keep this a normal-detail model; Gerstner
/// below does real displacement.
pub fn wave_height_and_normal(waves: &[Wave], pos_xz: Vec3, time_s: f32) -> (f32, Vec3) {
    let mut height = 0.0f32;
    let mut grad_x = 0.0f32;
    let mut grad_z = 0.0f32;
    for w in waves {
        let dir = Vec3::new(w.direction.x, 0.0, w.direction.z).normalized();
        if dir == Vec3::ZERO {
            continue;
        }
        let k = w.wave_number();
        let phase = k * (dir.x * pos_xz.x + dir.z * pos_xz.z) - w.angular_frequency() * time_s;
        height += w.amplitude_m * phase.sin();
        let d = w.amplitude_m * k * phase.cos();
        grad_x += d * dir.x;
        grad_z += d * dir.z;
    }
    let normal = Vec3::new(-grad_x, 1.0, -grad_z).normalized();
    (height, normal)
}

/// Default lake/river detail wave set: swell + two chop.
pub fn default_waves() -> Vec<Wave> {
    vec![
        Wave {
            direction: Vec3::new(1.0, 0.0, 0.2),
            wavelength_m: 18.0,
            amplitude_m: 0.12,
            speed_factor: 1.0,
        },
        Wave {
            direction: Vec3::new(0.6, 0.0, -0.8),
            wavelength_m: 7.0,
            amplitude_m: 0.05,
            speed_factor: 1.0,
        },
        Wave {
            direction: Vec3::new(-0.3, 0.0, 1.0),
            wavelength_m: 2.5,
            amplitude_m: 0.015,
            speed_factor: 1.2,
        },
    ]
}

// ------------------------------------------------------------------ Gerstner

/// One Gerstner wave: vertices orbit, sharpening crests and
/// flattening troughs — the shape real water has and sine
/// heightfields don't. `steepness` Q in [0,1]: 0 = pure sine,
/// 1 = sharpest crest before looping (guarded in evaluation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GerstnerWave {
    pub direction: Vec3,
    pub wavelength_m: f32,
    pub amplitude_m: f32,
    pub steepness: f32,
    pub speed_factor: f32,
}

impl GerstnerWave {
    pub fn wave_number(&self) -> f32 {
        std::f32::consts::TAU / self.wavelength_m.max(0.01)
    }
    pub fn angular_frequency(&self) -> f32 {
        (9.81 * self.wave_number()).sqrt() * self.speed_factor
    }
    /// Q*k*A contribution to the loop-avoidance sum. The sum
    /// over all waves must stay <= 1 or crests self-intersect.
    pub fn steepness_term(&self) -> f32 {
        clamp01(self.steepness) * self.wave_number() * self.amplitude_m.abs()
    }
    pub fn from_wave(wave: &Wave, steepness: f32) -> Self {
        Self {
            direction: wave.direction,
            wavelength_m: wave.wavelength_m,
            amplitude_m: wave.amplitude_m,
            steepness,
            speed_factor: wave.speed_factor,
        }
    }
}

/// Scale factor that keeps Σ Q·k·A <= 1 (1.0 when already
/// safe). Evaluation applies it to every wave's steepness so
/// authored sets can be aggressive without looping geometry.
pub fn steepness_guard(waves: &[GerstnerWave]) -> f32 {
    let sum: f32 = waves.iter().map(|w| w.steepness_term()).sum();
    if sum > 1.0 {
        1.0 / sum
    } else {
        1.0
    }
}

/// Gerstner displacement + analytic normal at a point.
/// Returns (displacement, normal): add displacement to the
/// flat water-plane vertex. Normal comes from the exact
/// tangent/binormal of the displaced surface, not finite
/// differences.
pub fn gerstner_displacement(waves: &[GerstnerWave], pos_xz: Vec3, time_s: f32) -> (Vec3, Vec3) {
    let guard = steepness_guard(waves);
    let mut displacement = Vec3::ZERO;
    // Tangent (dP/dx) and binormal (dP/dz) accumulators.
    let (mut tx, mut ty, mut tz) = (1.0f32, 0.0f32, 0.0f32);
    let (mut bx, mut by, mut bz) = (0.0f32, 0.0f32, 1.0f32);
    for w in waves {
        let dir = Vec3::new(w.direction.x, 0.0, w.direction.z).normalized();
        if dir == Vec3::ZERO {
            continue;
        }
        let k = w.wave_number();
        let phase = k * (dir.x * pos_xz.x + dir.z * pos_xz.z) - w.angular_frequency() * time_s;
        let (sin, cos) = phase.sin_cos();
        let q = clamp01(w.steepness) * guard;
        let qa = q * w.amplitude_m;
        displacement.x += qa * dir.x * cos;
        displacement.z += qa * dir.z * cos;
        displacement.y += w.amplitude_m * sin;
        let wa = k * w.amplitude_m;
        tx -= q * dir.x * dir.x * wa * sin;
        ty += dir.x * wa * cos;
        tz -= q * dir.x * dir.z * wa * sin;
        bx -= q * dir.x * dir.z * wa * sin;
        by += dir.z * wa * cos;
        bz -= q * dir.z * dir.z * wa * sin;
    }
    let tangent = Vec3::new(tx, ty, tz);
    let binormal = Vec3::new(bx, by, bz);
    // cross(binormal, tangent) points +Y on flat water.
    let normal = binormal.cross(tangent).normalized();
    let normal = if normal == Vec3::ZERO {
        Vec3::UP
    } else {
        normal
    };
    (displacement, normal)
}

/// Default Gerstner set: one swell, two chop, one ripple —
/// steepness budgeted so the guard stays at 1.0.
pub fn default_gerstner_waves() -> Vec<GerstnerWave> {
    vec![
        GerstnerWave {
            direction: Vec3::new(1.0, 0.0, 0.2),
            wavelength_m: 32.0,
            amplitude_m: 0.35,
            steepness: 0.6,
            speed_factor: 1.0,
        },
        GerstnerWave {
            direction: Vec3::new(0.7, 0.0, -0.7),
            wavelength_m: 14.0,
            amplitude_m: 0.16,
            steepness: 0.5,
            speed_factor: 1.0,
        },
        GerstnerWave {
            direction: Vec3::new(-0.2, 0.0, 1.0),
            wavelength_m: 6.0,
            amplitude_m: 0.06,
            steepness: 0.4,
            speed_factor: 1.1,
        },
        GerstnerWave {
            direction: Vec3::new(0.9, 0.0, 0.45),
            wavelength_m: 2.8,
            amplitude_m: 0.02,
            steepness: 0.3,
            speed_factor: 1.2,
        },
    ]
}

/// One evaluated water surface point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterSurfaceSample {
    /// Add to the flat plane vertex.
    pub displacement: Vec3,
    /// displacement.y, for buoyancy/height queries.
    pub height_m: f32,
    pub normal: Vec3,
}

/// Evaluate the water surface under a quality tier: Gerstner
/// displacement (capped wave count) when enabled, sine
/// detail normal blended on top; sine-only on low tiers.
/// Detail normals perturb the Gerstner normal by rotating
/// toward the detail normal — cheap and stable.
pub fn evaluate_water_surface(
    gerstner: &[GerstnerWave],
    detail: &[Wave],
    pos_xz: Vec3,
    time_s: f32,
    quality: &WaterSkyQuality,
    counters: &mut WaterSkyCounters,
) -> WaterSurfaceSample {
    counters.surface_evals += 1;
    let detail_used = &detail[..detail.len().min(quality.max_detail_waves)];
    counters.detail_waves_evaluated += detail_used.len() as u64;
    if quality.gerstner_enabled && !gerstner.is_empty() {
        let used = &gerstner[..gerstner.len().min(quality.max_gerstner_waves)];
        counters.gerstner_waves_evaluated += used.len() as u64;
        let (displacement, base_normal) = gerstner_displacement(used, pos_xz, time_s);
        // Detail chop sampled at the displaced position so
        // ripples ride the swell.
        let sample_pos = pos_xz + displacement;
        let (_, detail_normal) = wave_height_and_normal(detail_used, sample_pos, time_s);
        let normal = base_normal.lerp(detail_normal, 0.5).normalized();
        let normal = if normal == Vec3::ZERO {
            base_normal
        } else {
            normal
        };
        WaterSurfaceSample {
            displacement,
            height_m: displacement.y,
            normal,
        }
    } else {
        let (height, normal) = wave_height_and_normal(detail_used, pos_xz, time_s);
        WaterSurfaceSample {
            displacement: Vec3::new(0.0, height, 0.0),
            height_m: height,
            normal,
        }
    }
}

// ------------------------------------------------------------------ sun/sky

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunPosition {
    /// Direction *toward* the sun (y up, x east, z south so
    /// morning sun has +x, north is -z).
    pub direction: Vec3,
    /// Radians above horizon (negative = below).
    pub elevation_rad: f32,
    /// Radians from north, clockwise (east = pi/2).
    pub azimuth_rad: f32,
}

/// Solar position from local solar time, latitude, day of
/// year. Declination via Cooper's formula; hour angle from
/// solar noon. (Longitude/timezone/equation-of-time are
/// caller inputs via `time_hours` being local solar time.)
pub fn sun_position(time_hours: f32, latitude_deg: f32, day_of_year: u32) -> SunPosition {
    let lat = latitude_deg.to_radians();
    let decl = (-23.44f32).to_radians()
        * ((360.0 / 365.0) * (day_of_year as f32 + 10.0))
            .to_radians()
            .cos();
    let hour_angle = ((time_hours - 12.0) * 15.0).to_radians();
    let sin_elev = lat.sin() * decl.sin() + lat.cos() * decl.cos() * hour_angle.cos();
    let elevation = clamp(sin_elev, -1.0, 1.0).asin();
    let cos_az =
        (decl.sin() - elevation.sin() * lat.sin()) / (elevation.cos() * lat.cos()).max(1e-6);
    let mut azimuth = clamp(cos_az, -1.0, 1.0).acos();
    if hour_angle > 0.0 {
        azimuth = std::f32::consts::TAU - azimuth;
    }
    let dir = Vec3::new(
        elevation.cos() * azimuth.sin(),
        elevation.sin(),
        -elevation.cos() * azimuth.cos(),
    )
    .normalized();
    SunPosition {
        direction: dir,
        elevation_rad: elevation,
        azimuth_rad: azimuth,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyState {
    pub sun: SunPosition,
    /// Direct sun intensity (0 at night, ~3 at noon — the
    /// renderer maps to its exposure).
    pub sun_intensity: f32,
    pub sun_colour: Vec3,
    pub ambient_intensity: f32,
    pub ambient_colour: Vec3,
    pub fog_colour: Vec3,
    /// 0 = full day, 1 = full night (stars, lamps, exposure).
    pub night_factor: f32,
    /// Golden-hour warmth 0..1, peaks near the horizon.
    pub golden_factor: f32,
}

fn colour_lerp(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a.lerp(b, clamp01(t))
}

/// Day/night grading curves driven by sun elevation. All
/// transitions are smoothstep bands around the horizon so
/// dawn/dusk never pop.
pub fn sky_state(time_hours: f32, latitude_deg: f32, day_of_year: u32) -> SkyState {
    let mut counters = WaterSkyCounters::default();
    sky_state_counted(time_hours, latitude_deg, day_of_year, &mut counters)
}

/// `sky_state` with frame-cost instrumentation.
pub fn sky_state_counted(
    time_hours: f32,
    latitude_deg: f32,
    day_of_year: u32,
    counters: &mut WaterSkyCounters,
) -> SkyState {
    counters.sky_evals += 1;
    let sun = sun_position(time_hours, latitude_deg, day_of_year);
    let elev_deg = sun.elevation_rad.to_degrees();

    let day = smoothstep(-2.0, 12.0, elev_deg);
    let night = 1.0 - smoothstep(-12.0, -2.0, elev_deg);
    let golden = (1.0 - smoothstep(0.0, 18.0, elev_deg.abs())) * smoothstep(-6.0, 0.0, elev_deg);

    let sun_intensity = if elev_deg <= 0.0 {
        0.0
    } else {
        clamp01((elev_deg / 35.0).powf(0.65)) * 3.0
    };
    let sun_colour = colour_lerp(
        Vec3::new(1.0, 0.45, 0.18),
        Vec3::new(1.0, 0.96, 0.90),
        smoothstep(0.0, 25.0, elev_deg),
    );
    let ambient_colour = colour_lerp(
        Vec3::new(0.03, 0.05, 0.10),
        colour_lerp(
            Vec3::new(0.38, 0.30, 0.36),
            Vec3::new(0.42, 0.55, 0.75),
            day,
        ),
        1.0 - night,
    );
    let fog_colour = colour_lerp(
        Vec3::new(0.02, 0.03, 0.06),
        colour_lerp(
            Vec3::new(0.78, 0.48, 0.32),
            Vec3::new(0.55, 0.65, 0.80),
            smoothstep(2.0, 20.0, elev_deg),
        ),
        1.0 - night,
    );
    SkyState {
        sun,
        sun_intensity,
        sun_colour,
        ambient_intensity: lerp(0.04, 0.55, day),
        ambient_colour,
        fog_colour,
        night_factor: night,
        golden_factor: clamp01(golden),
    }
}

/// Sky gradient colour for a view direction: horizon colour
/// (fog colour, so terrain fog blends seamlessly into sky)
/// rising to zenith (ambient), plus a sun disc/glow term.
/// Below-horizon directions clamp to horizon colour.
pub fn sky_gradient(state: &SkyState, view_dir: Vec3) -> Vec3 {
    let dir = view_dir.normalized();
    let t = smoothstep(0.0, 0.55, dir.y.max(0.0)).powf(0.8);
    let zenith = state.ambient_colour * 1.15;
    let mut colour = state.fog_colour.lerp(zenith, t);
    // Sun glow: tight disc + wide halo, scaled by intensity.
    let cosang = clamp01(dir.dot(state.sun.direction));
    let disc = smoothstep(0.9993, 0.9997, cosang);
    let halo = cosang.powi(24) * 0.25;
    let glow = (disc + halo) * (state.sun_intensity / 3.0);
    colour = colour + state.sun_colour * glow;
    colour
}

/// Star visibility 0..1: full night, fading through twilight.
pub fn star_visibility(state: &SkyState) -> f32 {
    smoothstep(0.55, 1.0, state.night_factor)
}

// ---------------------------------------------------------------- height fog

/// Analytic exponential height fog: density falls off
/// exponentially with height (`falloff` per metre),
/// integrated exactly along the view ray between camera and
/// target heights. Returns fog factor 0..1. Uniform fog is
/// the falloff -> 0 limit.
pub fn height_fog_factor(
    distance_m: f32,
    camera_height: f32,
    target_height: f32,
    base_density: f32,
    falloff_per_m: f32,
    fog_base_height: f32,
) -> f32 {
    if distance_m <= 0.0 || base_density <= 0.0 {
        return 0.0;
    }
    let h_cam = camera_height - fog_base_height;
    let h_tgt = target_height - fog_base_height;
    let optical_depth = if falloff_per_m.abs() < 1e-7 {
        base_density * distance_m
    } else {
        let dh = h_tgt - h_cam;
        let density_at_cam = base_density * (-falloff_per_m * h_cam).exp();
        if dh.abs() < 1e-6 {
            density_at_cam * distance_m
        } else {
            density_at_cam * distance_m * (1.0 - (-falloff_per_m * dh).exp()) / (falloff_per_m * dh)
        }
    };
    clamp01(1.0 - (-optical_depth.max(0.0)).exp())
}

/// Fog transmittance (1 - factor): the fraction of scene
/// light surviving the ray. Multiplicative form for
/// compositing layered fog/volumetrics.
pub fn height_fog_transmittance(
    distance_m: f32,
    camera_height: f32,
    target_height: f32,
    base_density: f32,
    falloff_per_m: f32,
    fog_base_height: f32,
) -> f32 {
    1.0 - height_fog_factor(
        distance_m,
        camera_height,
        target_height,
        base_density,
        falloff_per_m,
        fog_base_height,
    )
}

/// Blend scene colour toward fog colour, with optional sun
/// inscatter tint looking toward the sun (forward scattering
/// makes fog glow around the sun disc).
pub fn apply_fog(
    scene_colour: Vec3,
    fog_colour: Vec3,
    sun_colour: Vec3,
    fog_factor: f32,
    view_dir: Vec3,
    sun_dir: Vec3,
    inscatter_strength: f32,
) -> Vec3 {
    let forward = clamp01(view_dir.normalized().dot(sun_dir.normalized()));
    let glow = forward.powi(8) * clamp01(inscatter_strength);
    let effective_fog = fog_colour.lerp(sun_colour, glow);
    scene_colour.lerp(effective_fog, clamp01(fog_factor))
}

/// `apply_fog` honouring the tier inscatter knob, counted.
#[allow(clippy::too_many_arguments)]
pub fn apply_fog_for_quality(
    scene_colour: Vec3,
    state: &SkyState,
    fog_factor: f32,
    view_dir: Vec3,
    quality: &WaterSkyQuality,
    counters: &mut WaterSkyCounters,
) -> Vec3 {
    counters.fog_evals += 1;
    let strength = if quality.fog_inscatter_enabled {
        0.8
    } else {
        0.0
    };
    apply_fog(
        scene_colour,
        state.fog_colour,
        state.sun_colour,
        fog_factor,
        view_dir,
        state.sun.direction,
        strength,
    )
}

// ------------------------------------------------- night sky (leap C)
//
// CPU reference for the procedural night-sky quad material
// (wgpu_backend mat 14 mirrors this math in WGSL). Design:
// a three-stop gradient (zenith indigo -> mid blue -> horizon
// slate) plus a warm city-glow band hugging the horizon that
// is stronger toward the city centre azimuth, two star layers
// with a magnitude distribution (many faint, few bright, warm/
// cool temperature spread, atmospheric extinction near the
// horizon), a faint diagonal Milky-Way dust band, a moon with
// limb darkening + maria mottling + two-lobe halo, and slow
// value-noise clouds lit warm from below by the city glow that
// occlude stars/moon. Output is authored display colour in
// [0,1] (the quad path inverse-ACES-compensates it, so values
// must stay <= 1 and the moon deliberately does not bloom).
//
// Perf budget: sky-quad pixels only. ~14 hash evaluations +
// 3 value-noise octaves per pixel, no textures, no extra
// passes; on a full-screen 1080p sky that is the same order
// as the old single-hash star field plus the cloud octaves
// the existing grain() helper already pays for other mats.

/// Tunables for the night sky. Defaults are the Underground
/// night-city look; `city_glow` 0 = rural dark sky.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NightSkyParams {
    /// City-glow horizon band strength 0..1.
    pub city_glow: f32,
    /// Screen x (0..1) of the brightest glow azimuth.
    pub glow_center_x: f32,
    /// Star layer brightness 0..1.
    pub star_brightness: f32,
    /// Cloud coverage 0..1 (0 = clear).
    pub cloud_coverage: f32,
    /// Moon centre in aspect-corrected screen space
    /// (x scaled by aspect, y 0 top .. 1 bottom).
    pub moon_pos: (f32, f32),
    /// Moon disc radius in the same space.
    pub moon_radius: f32,
    /// Cloud drift / twinkle phase (seconds or frame phase;
    /// 0 = still frame, deterministic for screenshots).
    pub phase: f32,
}

impl Default for NightSkyParams {
    fn default() -> Self {
        Self {
            city_glow: 0.85,
            glow_center_x: 0.5,
            star_brightness: 1.0,
            cloud_coverage: 0.45,
            moon_pos: (1.22, 0.14),
            moon_radius: 0.045,
            phase: 0.0,
        }
    }
}

fn sky_hash(x: f32, y: f32) -> f32 {
    let s = (x * 127.1 + y * 311.7).sin() * 43758.5453;
    s - s.floor()
}

fn sky_value_noise(x: f32, y: f32) -> f32 {
    let (ix, iy) = (x.floor(), y.floor());
    let (fx, fy) = (x - ix, y - iy);
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let a = sky_hash(ix, iy);
    let b = sky_hash(ix + 1.0, iy);
    let c = sky_hash(ix, iy + 1.0);
    let d = sky_hash(ix + 1.0, iy + 1.0);
    lerp(lerp(a, b, ux), lerp(c, d, ux), uy)
}

/// One star layer: jittered point in each cell, magnitude
/// from a power distribution so bright stars are rare.
/// Returns (brightness, warmth 0 cool .. 1 warm).
fn star_layer(uv: (f32, f32), cells: (f32, f32), density: f32, phase: f32) -> (f32, f32) {
    let p = (uv.0 * cells.0, uv.1 * cells.1);
    let cell = (p.0.floor(), p.1.floor());
    let h = sky_hash(cell.0, cell.1);
    if h < 1.0 - density {
        return (0.0, 0.5);
    }
    let jx = sky_hash(cell.0 + 17.0, cell.1 + 3.0);
    let jy = sky_hash(cell.0 + 5.0, cell.1 + 23.0);
    let d = ((p.0 - cell.0 - jx).powi(2) + (p.1 - cell.1 - jy).powi(2)).sqrt();
    // Magnitude: remap hash tail through a power curve.
    let mag = ((h - (1.0 - density)) / density.max(1e-4)).powf(2.2);
    let core = smoothstep(0.18, 0.0, d);
    let twinkle = 0.85 + 0.15 * (phase * 2.0 + h * 40.0).sin();
    (core * (0.25 + 0.75 * mag) * twinkle, jx)
}

/// Night-sky authored colour at screen `uv` (x 0..1 left to
/// right, y 0 top .. 1 bottom), `aspect` = width/height.
pub fn night_sky_colour(uv: (f32, f32), aspect: f32, params: &NightSkyParams) -> Vec3 {
    let y = clamp01(uv.1);
    // Three-stop gradient; horizon stop is slate, the warm
    // city band is added separately so rural skies stay blue.
    let zenith = Vec3::new(0.012, 0.020, 0.060);
    let mid = Vec3::new(0.035, 0.055, 0.130);
    let horizon = Vec3::new(0.085, 0.110, 0.220);
    let mut rgb = if y < 0.45 {
        zenith.lerp(mid, smoothstep(0.0, 0.45, y))
    } else {
        mid.lerp(horizon, smoothstep(0.45, 0.72, y))
    };
    // City glow: exponential band above the horizon line
    // (y ~0.62 in the sky quad), azimuth-weighted toward the
    // city centre, warm sodium/LED mix. This is the single
    // biggest "night city" cue the old flat gradient lacked.
    let glow_band = (-((y - 0.62).abs()) * 7.0).exp() * smoothstep(0.78, 0.62, y);
    let azimuth = 1.0 - 0.45 * clamp01((uv.0 - params.glow_center_x).abs() * 2.0);
    let glow = glow_band * azimuth * clamp01(params.city_glow);
    rgb = rgb + Vec3::new(0.50, 0.30, 0.14) * (glow * 0.65);
    // Faint cool counter-glow higher up (scattered city light).
    rgb =
        rgb + Vec3::new(0.05, 0.07, 0.11) * (glow_band * azimuth * clamp01(params.city_glow) * 0.5);

    // Clouds first (coverage mask occludes stars/moon):
    // two value-noise octaves, stretched horizontally,
    // drifting slowly with phase.
    let drift = params.phase * 0.004;
    let cloud_n = sky_value_noise(uv.0 * 3.0 + drift, y * 7.0) * 0.65
        + sky_value_noise(uv.0 * 7.0 + 13.0 + drift * 1.7, y * 15.0) * 0.35;
    let coverage = clamp01(params.cloud_coverage);
    let cloud = smoothstep(1.05 - coverage, 1.35 - coverage, cloud_n) * smoothstep(0.85, 0.55, y);
    let clear = 1.0 - cloud;

    // Milky-Way dust: faint diagonal band, noise-modulated,
    // killed near the horizon glow.
    let band_d = (uv.0 * 0.7 + y - 0.55).abs();
    let dust = (-band_d * band_d * 14.0).exp()
        * sky_value_noise(uv.0 * 9.0 + 31.0, y * 9.0)
        * smoothstep(0.62, 0.25, y);
    rgb = rgb + Vec3::new(0.10, 0.11, 0.14) * (dust * 0.35 * clear);

    // Stars: two layers, extinction toward horizon + glow.
    let extinction = smoothstep(0.68, 0.30, y) * (1.0 - glow * 0.8);
    for (cells, density, gain) in [((420.0, 260.0), 0.012, 1.0), ((180.0, 110.0), 0.006, 1.6)] {
        let (b, warmth) = star_layer(uv, cells, density, params.phase);
        let tint = Vec3::new(0.75, 0.85, 1.0).lerp(Vec3::new(1.0, 0.88, 0.72), warmth);
        rgb = rgb + tint * (b * gain * extinction * clear * clamp01(params.star_brightness));
    }

    // Moon: disc with limb darkening + maria mottling,
    // tight corona + wide halo, occluded by cloud.
    let mp = (uv.0 * aspect, y);
    let moon_d = ((mp.0 - params.moon_pos.0).powi(2) + (mp.1 - params.moon_pos.1).powi(2)).sqrt();
    let r = params.moon_radius.max(0.005);
    let halo = (clamp01(1.0 - moon_d).powi(6) * 0.35 + clamp01(1.0 - moon_d * 0.55).powi(3) * 0.10)
        * clear;
    rgb = rgb + Vec3::new(0.80, 0.86, 1.0) * halo;
    if moon_d < r {
        let limb = (1.0 - (moon_d / r).powi(2)).max(0.0).sqrt();
        let maria = sky_value_noise(mp.0 * 90.0, mp.1 * 90.0);
        let disc = (0.72 + 0.28 * limb) * (0.88 + 0.12 * maria);
        let moon_rgb = Vec3::new(0.93, 0.95, 1.0) * disc;
        rgb = rgb.lerp(moon_rgb, clear);
    }

    // Cloud shading: dark blue-grey bodies, warm-lit bellies
    // near the horizon glow, faint moonlit tops.
    if cloud > 0.001 {
        let belly = glow_band * azimuth * clamp01(params.city_glow);
        let cloud_rgb = Vec3::new(0.016, 0.022, 0.045)
            .lerp(Vec3::new(0.30, 0.19, 0.11), clamp01(belly * 1.4))
            + Vec3::new(0.05, 0.06, 0.08) * (cloud_n - 0.5).max(0.0);
        rgb = rgb.lerp(cloud_rgb, cloud * 0.85);
    }

    Vec3::new(clamp01(rgb.x), clamp01(rgb.y), clamp01(rgb.z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_tiers_scale_water_sky() {
        let low = WaterSkyQuality::for_tier(0);
        let high = WaterSkyQuality::for_tier(2);
        assert!(!low.gerstner_enabled && high.gerstner_enabled);
        assert!(low.max_gerstner_waves < high.max_gerstner_waves);
        assert!(low.reflection_scale < high.reflection_scale);
        assert_eq!(WaterSkyQuality::default().tier, 1);
    }

    #[test]
    fn fresnel_water_values() {
        let f0 = f0_from_ior(1.33);
        assert!((f0 - 0.02).abs() < 0.001, "f0 {f0}");
        assert!((fresnel_schlick(1.0, f0) - f0).abs() < 1e-6);
        assert!(fresnel_schlick(0.0, f0) > 0.99);
        assert!(fresnel_schlick(0.5, f0) > f0 && fresnel_schlick(0.5, f0) < 0.1);
    }

    #[test]
    fn reflect_and_refract() {
        let incident = Vec3::new(0.7071, -0.7071, 0.0);
        let r = reflect(incident, Vec3::UP);
        assert!((r.x - 0.7071).abs() < 1e-3 && (r.y - 0.7071).abs() < 1e-3);
        let t = refract(incident, Vec3::UP, 1.0 / 1.33).unwrap();
        assert!(t.y < 0.0);
        assert!(t.x.abs() < incident.x.abs());
        assert!((t.length() - 1.0).abs() < 1e-5);
        let steep = Vec3::new(0.95, 0.3122, 0.0).normalized();
        assert!(refract(steep, Vec3::new(0.0, -1.0, 0.0), 1.33).is_none());
    }

    #[test]
    fn water_absorption_red_first_and_shade() {
        let water = WaterOptics::default();
        let t = water.transmittance(5.0);
        assert!(t.x < t.y && t.y < t.z, "red absorbed fastest: {t:?}");
        assert_eq!(water.transmittance(0.0), Vec3::new(1.0, 1.0, 1.0));
        let shallow = water.body_colour(0.2);
        let deep = water.body_colour(30.0);
        assert!(shallow.y > deep.y);
        let down = water.reflection_weight(Vec3::new(0.0, -1.0, 0.0), Vec3::UP);
        let grazing = water.reflection_weight(Vec3::new(0.99, -0.14, 0.0).normalized(), Vec3::UP);
        assert!(down < 0.03 && grazing > 0.4);
        // Shade: grazing view is mostly sky colour.
        let mut counters = WaterSkyCounters::default();
        let sky = Vec3::new(0.7, 0.8, 0.9);
        let shaded = water.shade(
            Vec3::new(0.99, -0.14, 0.0).normalized(),
            Vec3::UP,
            sky,
            5.0,
            &mut counters,
        );
        assert!(shaded.z > 0.4, "sky-dominated {shaded:?}");
        assert_eq!(counters.fresnel_evals, 1);
    }

    #[test]
    fn wave_height_and_normal_bounds() {
        let waves = default_waves();
        let max_amp: f32 = waves.iter().map(|w| w.amplitude_m).sum();
        for t in [0.0, 1.7, 10.0] {
            let (h, n) = wave_height_and_normal(&waves, Vec3::new(13.0, 0.0, -7.0), t);
            assert!(h.abs() <= max_amp + 1e-6);
            assert!((n.length() - 1.0).abs() < 1e-5);
            assert!(n.y > 0.8, "normal stays mostly up: {n:?}");
        }
        let (h, n) = wave_height_and_normal(&[], Vec3::ZERO, 0.0);
        assert_eq!(h, 0.0);
        assert_eq!(n, Vec3::UP);
        let long = Wave {
            direction: Vec3::new(1.0, 0.0, 0.0),
            wavelength_m: 50.0,
            amplitude_m: 1.0,
            speed_factor: 1.0,
        };
        let short = Wave {
            wavelength_m: 2.0,
            ..long
        };
        assert!(long.phase_speed() > short.phase_speed());
    }

    #[test]
    fn gerstner_displacement_and_normal() {
        let waves = default_gerstner_waves();
        assert_eq!(steepness_guard(&waves), 1.0, "default set is within budget");
        let max_amp: f32 = waves.iter().map(|w| w.amplitude_m).sum();
        for t in [0.0, 2.3, 9.1] {
            let (disp, normal) = gerstner_displacement(&waves, Vec3::new(17.0, 0.0, -4.0), t);
            assert!(disp.y.abs() <= max_amp + 1e-6);
            assert!((normal.length() - 1.0).abs() < 1e-5);
            assert!(normal.y > 0.5, "normal mostly up: {normal:?}");
            // Horizontal orbit displacement is real (not sine).
            assert!(disp.x.abs() + disp.z.abs() > 0.001);
        }
        // Flat: no waves, no displacement, up normal.
        let (disp, normal) = gerstner_displacement(&[], Vec3::ZERO, 0.0);
        assert_eq!(disp, Vec3::ZERO);
        assert_eq!(normal, Vec3::UP);
        // Steepness 0 reduces to sine height, no horizontal move.
        let sine = [GerstnerWave {
            direction: Vec3::new(1.0, 0.0, 0.0),
            wavelength_m: 20.0,
            amplitude_m: 0.5,
            steepness: 0.0,
            speed_factor: 1.0,
        }];
        let (disp, _) = gerstner_displacement(&sine, Vec3::new(3.0, 0.0, 0.0), 1.0);
        assert_eq!(disp.x, 0.0);
        assert_eq!(disp.z, 0.0);
        let (h, _) = wave_height_and_normal(
            &[Wave {
                direction: Vec3::new(1.0, 0.0, 0.0),
                wavelength_m: 20.0,
                amplitude_m: 0.5,
                speed_factor: 1.0,
            }],
            Vec3::new(3.0, 0.0, 0.0),
            1.0,
        );
        assert!((disp.y - h).abs() < 1e-6);
        // Crest sharpening: at a crest (phase = pi/2) the
        // vertex has orbited toward +direction relative to
        // trough... displacement x peaks at phase 0 crossing.
        let steep = [GerstnerWave {
            steepness: 1.0,
            ..sine[0]
        }];
        let (disp, _) = gerstner_displacement(&steep, Vec3::ZERO, 0.0);
        assert!((disp.x - 0.5).abs() < 1e-6, "orbit at phase 0: {disp:?}");
        assert!(disp.y.abs() < 1e-6);
    }

    #[test]
    fn gerstner_steepness_guard_prevents_loops() {
        // Absurd authored set: guard scales steepness down.
        let wild: Vec<GerstnerWave> = (0..6)
            .map(|i| GerstnerWave {
                direction: Vec3::new(1.0, 0.0, i as f32 * 0.3),
                wavelength_m: 4.0,
                amplitude_m: 1.0,
                steepness: 1.0,
                speed_factor: 1.0,
            })
            .collect();
        let guard = steepness_guard(&wild);
        assert!(guard < 0.2, "guard {guard}");
        let (disp, normal) = gerstner_displacement(&wild, Vec3::new(2.0, 0.0, 2.0), 0.7);
        assert!(disp.x.is_finite() && disp.y.is_finite());
        assert!((normal.length() - 1.0).abs() < 1e-5);
        assert!(normal.y > 0.0, "no looped surface: {normal:?}");
    }

    #[test]
    fn evaluate_surface_by_tier() {
        let gerstner = default_gerstner_waves();
        let detail = default_waves();
        let mut counters = WaterSkyCounters::default();
        let high = evaluate_water_surface(
            &gerstner,
            &detail,
            Vec3::new(10.0, 0.0, 10.0),
            1.0,
            &WaterSkyQuality::for_tier(2),
            &mut counters,
        );
        assert!((high.normal.length() - 1.0).abs() < 1e-5);
        assert_eq!(high.height_m, high.displacement.y);
        assert_eq!(counters.gerstner_waves_evaluated, 4);
        // Low tier: sine only, no horizontal displacement.
        let low = evaluate_water_surface(
            &gerstner,
            &detail,
            Vec3::new(10.0, 0.0, 10.0),
            1.0,
            &WaterSkyQuality::for_tier(0),
            &mut counters,
        );
        assert_eq!(low.displacement.x, 0.0);
        assert_eq!(low.displacement.z, 0.0);
        assert_eq!(counters.surface_evals, 2);
        assert!(counters.estimated_cost_units() > 0);
        counters.reset_frame();
        assert_eq!(counters, WaterSkyCounters::default());
    }

    #[test]
    fn sun_position_noon_midnight_seasons() {
        let noon = sun_position(12.0, 41.8, 172);
        assert!(noon.elevation_rad.to_degrees() > 65.0);
        assert!(noon.direction.y > 0.9);
        assert!(sun_position(0.0, 41.8, 172).elevation_rad < 0.0);
        let winter_noon = sun_position(12.0, 41.8, 355);
        assert!(winter_noon.elevation_rad.to_degrees() < 30.0);
        assert!(winter_noon.elevation_rad < noon.elevation_rad);
        assert!(sun_position(8.0, 41.8, 172).direction.x > 0.3);
        assert!(sun_position(18.0, 41.8, 172).direction.x < -0.3);
        assert!(sun_position(12.0, 0.0, 80).elevation_rad.to_degrees() > 85.0);
    }

    #[test]
    fn sky_state_day_night_golden_and_gradient() {
        let noon = sky_state(12.0, 41.8, 172);
        assert!(noon.sun_intensity > 2.0);
        assert_eq!(noon.night_factor, 0.0);
        assert!(noon.golden_factor < 0.2);
        assert_eq!(star_visibility(&noon), 0.0);

        let night = sky_state(0.0, 41.8, 172);
        assert_eq!(night.sun_intensity, 0.0);
        assert_eq!(night.night_factor, 1.0);
        assert!(night.ambient_intensity < noon.ambient_intensity);
        assert_eq!(star_visibility(&night), 1.0);

        let dawn = sky_state(6.0, 41.8, 172);
        assert!(dawn.sun_colour.x > dawn.sun_colour.z + 0.2);
        assert!(dawn.golden_factor > noon.golden_factor);

        // Gradient: horizon == fog colour (seamless), zenith
        // differs, looking at the sun is brighter than away.
        let horizon = sky_gradient(&noon, Vec3::new(1.0, 0.0, 0.0));
        assert!(horizon.distance(noon.fog_colour) < 0.1, "{horizon:?}");
        let zenith = sky_gradient(&noon, Vec3::UP);
        assert!(zenith.distance(horizon) > 0.05);
        let toward_sun = sky_gradient(&noon, noon.sun.direction);
        let away = sky_gradient(&noon, noon.sun.direction * -1.0);
        assert!(toward_sun.x > away.x + 0.2);
    }

    #[test]
    fn height_fog_behaviour() {
        assert_eq!(height_fog_factor(0.0, 10.0, 10.0, 0.01, 0.05, 0.0), 0.0);
        assert_eq!(height_fog_factor(100.0, 10.0, 10.0, 0.0, 0.05, 0.0), 0.0);
        let near = height_fog_factor(50.0, 2.0, 2.0, 0.01, 0.05, 0.0);
        let far = height_fog_factor(500.0, 2.0, 2.0, 0.01, 0.05, 0.0);
        assert!(far > near && far <= 1.0);
        let valley = height_fog_factor(300.0, 2.0, 2.0, 0.02, 0.08, 0.0);
        let hill = height_fog_factor(300.0, 80.0, 2.0, 0.02, 0.08, 0.0);
        assert!(hill < valley, "hill {hill} valley {valley}");
        let uniform = height_fog_factor(100.0, 5.0, 50.0, 0.01, 0.0, 0.0);
        assert!((uniform - (1.0 - (-1.0f32).exp())).abs() < 1e-6);
        // Transmittance is the complement.
        let t = height_fog_transmittance(500.0, 2.0, 2.0, 0.01, 0.05, 0.0);
        assert!((t + far - 1.0).abs() < 1e-6);
    }

    #[test]
    fn fog_inscatter_glow_toward_sun() {
        let scene = Vec3::new(0.1, 0.1, 0.1);
        let fog = Vec3::new(0.5, 0.5, 0.55);
        let sun = Vec3::new(1.0, 0.6, 0.3);
        let toward = apply_fog(
            scene,
            fog,
            sun,
            1.0,
            Vec3::new(0.0, 0.2, -1.0),
            Vec3::new(0.0, 0.2, -1.0),
            0.8,
        );
        let away = apply_fog(
            scene,
            fog,
            sun,
            1.0,
            Vec3::new(0.0, 0.2, 1.0),
            Vec3::new(0.0, 0.2, -1.0),
            0.8,
        );
        assert!(toward.x > away.x + 0.2);
        assert_eq!(
            apply_fog(scene, fog, sun, 0.0, Vec3::ZERO, Vec3::UP, 1.0),
            scene
        );
        // Quality form: low tier disables inscatter.
        let state = sky_state(12.0, 41.8, 172);
        let mut counters = WaterSkyCounters::default();
        let low = apply_fog_for_quality(
            scene,
            &state,
            1.0,
            state.sun.direction,
            &WaterSkyQuality::for_tier(0),
            &mut counters,
        );
        assert!(low.distance(state.fog_colour) < 1e-6);
        assert_eq!(counters.fog_evals, 1);
    }
    #[test]
    fn night_sky_gradient_glow_and_bounds() {
        let p = NightSkyParams::default();
        let zenith = night_sky_colour((0.5, 0.02), 16.0 / 9.0, &p);
        let horizon = night_sky_colour((0.5, 0.62), 16.0 / 9.0, &p);
        assert!(
            horizon.x > zenith.x + 0.05,
            "city glow warms horizon {horizon:?} vs {zenith:?}"
        );
        assert!(
            horizon.x > horizon.z * 0.7,
            "glow is warm, not blue: {horizon:?}"
        );
        // Rural sky: no warm band.
        let rural = NightSkyParams {
            city_glow: 0.0,
            ..p
        };
        let rh = night_sky_colour((0.5, 0.62), 16.0 / 9.0, &rural);
        assert!(rh.z > rh.x, "rural horizon stays blue {rh:?}");
        // Glow stronger toward city centre azimuth.
        let centre = night_sky_colour((0.5, 0.60), 16.0 / 9.0, &p);
        let edge = night_sky_colour((0.02, 0.60), 16.0 / 9.0, &p);
        assert!(centre.x > edge.x, "azimuth falloff {centre:?} {edge:?}");
        // Everywhere in [0,1] (quad inverse-ACES contract).
        for yi in 0..20 {
            for xi in 0..20 {
                let c = night_sky_colour((xi as f32 / 19.0, yi as f32 / 19.0), 1.78, &p);
                assert!(
                    c.x >= 0.0
                        && c.x <= 1.0
                        && c.y >= 0.0
                        && c.y <= 1.0
                        && c.z >= 0.0
                        && c.z <= 1.0
                );
            }
        }
    }

    #[test]
    fn night_sky_moon_stars_clouds() {
        let clear = NightSkyParams {
            cloud_coverage: 0.0,
            ..Default::default()
        };
        // Moon centre (aspect space x=1.22 -> uv x=1.22/1.78).
        let moon = night_sky_colour((1.22 / 1.78, 0.14), 1.78, &clear);
        assert!(moon.x > 0.6, "moon disc bright {moon:?}");
        let away = night_sky_colour((0.1, 0.14), 1.78, &clear);
        assert!(away.x < 0.2, "away from moon dark {away:?}");
        // Stars exist somewhere in the upper sky, are sparse,
        // and are extinguished near the horizon glow. Counted
        // as the delta vs star_brightness=0 so the city-glow
        // band itself is not mistaken for stars.
        let no_stars = NightSkyParams {
            star_brightness: 0.0,
            ..clear
        };
        let mut bright_top = 0;
        let mut bright_horizon = 0;
        for yi in 0..120 {
            for xi in 0..480 {
                let uv = (xi as f32 / 480.0, yi as f32 / 120.0 * 0.7);
                let delta = night_sky_colour(uv, 1.78, &clear).x
                    - night_sky_colour(uv, 1.78, &no_stars).x;
                if uv.1 < 0.35 && delta > 0.06 {
                    bright_top += 1;
                }
                if uv.1 > 0.55 && delta > 0.06 {
                    bright_horizon += 1;
                }
            }
        }
        assert!(bright_top > 5, "stars visible: {bright_top}");
        assert!(bright_top < 2000, "stars sparse, not noise: {bright_top}");
        assert!(
            bright_horizon < bright_top,
            "extinction {bright_horizon} vs {bright_top}"
        );
        // Full cloud cover dims the moon and stars.
        let overcast = NightSkyParams {
            cloud_coverage: 1.0,
            ..Default::default()
        };
        let moon_cloudy = night_sky_colour((1.22 / 1.78, 0.14), 1.78, &overcast);
        assert!(
            moon_cloudy.x < moon.x,
            "cloud occludes moon {moon_cloudy:?} vs {moon:?}"
        );
        // Deterministic at phase 0 (screenshot-stable).
        assert_eq!(
            night_sky_colour((0.3, 0.3), 1.78, &clear),
            night_sky_colour((0.3, 0.3), 1.78, &clear)
        );
    }
}
