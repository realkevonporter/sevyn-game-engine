//! Spatial audio (Roadmap Step 7): 3D panning, distance attenuation, doppler,
//! occlusion low-pass, reverb zones, mixer buses + effects, voice management,
//! streamed-music crossfade and dynamic intensity layers.
//!
//! HONEST LABEL: the binaural model here is an *approximation* — equal-power
//! panning plus a Woodworth ITD (interaural time difference) and a simple
//! frequency-independent ILD (interaural level difference) head-shadow curve.
//! It is NOT a measured HRTF (no pinna spectral cues, no elevation filtering,
//! no convolution). The roadmap's end state is Steam Audio (Apache-2.0) +
//! SADIE II HRTF behind this same parameter surface; this module is the
//! dependency-free logic layer that feeds either renderer.

use crate::math3::{clamp, clamp01, lerp, smoothstep, Vec3};

pub const SPEED_OF_SOUND: f32 = 343.0; // m/s, ~20 C dry air
pub const HEAD_RADIUS_M: f32 = 0.0875; // average adult head radius

// ---------------------------------------------------------------- listener

#[derive(Clone, Copy, Debug)]
pub struct Listener {
    pub position: Vec3,
    /// Orthonormal basis. `forward` is where the listener faces.
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub velocity: Vec3,
}

impl Listener {
    pub fn new(position: Vec3, forward: Vec3, up_hint: Vec3) -> Self {
        let forward = forward.normalized();
        let right = forward.cross(up_hint).normalized();
        let up = right.cross(forward).normalized();
        Self {
            position,
            forward,
            right,
            up,
            velocity: Vec3::ZERO,
        }
    }
    pub fn with_velocity(mut self, v: Vec3) -> Self {
        self.velocity = v;
        self
    }
}

// ---------------------------------------------------------------- panning

/// Equal-power stereo pan. `pan` in [-1, 1] (-1 = hard left, +1 = hard right).
/// Total power (L^2 + R^2) is constant across the arc, unlike linear panning
/// which dips ~3 dB in the centre.
pub fn equal_power_pan(pan: f32) -> (f32, f32) {
    let pan = clamp(pan, -1.0, 1.0);
    let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4; // 0..=pi/2
    (angle.cos(), angle.sin())
}

/// Woodworth ITD approximation (seconds). Positive = sound reaches the left
/// ear later (source on the right). Valid for |azimuth| <= ~pi/2; behind the
/// head the formula saturates, which we clamp rather than pretend precision.
pub fn itd_seconds(azimuth_rad: f32) -> f32 {
    let theta = clamp(
        azimuth_rad,
        -std::f32::consts::FRAC_PI_2,
        std::f32::consts::FRAC_PI_2,
    );
    (HEAD_RADIUS_M / SPEED_OF_SOUND) * (theta + theta.sin())
}

/// Simple ILD approximation in dB (positive = right ear louder). Real ILD is
/// strongly frequency-dependent (near 0 dB below 500 Hz, up to ~20 dB at high
/// frequencies); this single broadband curve is a labelled stand-in.
pub fn ild_db(azimuth_rad: f32) -> f32 {
    14.0 * clamp(
        azimuth_rad,
        -std::f32::consts::FRAC_PI_2,
        std::f32::consts::FRAC_PI_2,
    )
    .sin()
}

#[derive(Clone, Copy, Debug)]
pub struct SpatialParams {
    pub distance_m: f32,
    /// Radians, 0 = ahead, positive = to the right, +/-pi = behind.
    pub azimuth_rad: f32,
    /// Radians, positive = above.
    pub elevation_rad: f32,
    pub left_gain: f32,
    pub right_gain: f32,
    pub itd_seconds: f32,
    pub ild_db: f32,
    /// Rear sources are dulled slightly (no pinna model — a broadband shelf).
    pub rear_damping: f32,
}

/// Full per-source spatialization parameters for one frame. Gains here are
/// panning/head-shadow only; multiply by distance attenuation separately so
/// games can swap attenuation models without touching panning.
pub fn spatialize(listener: &Listener, source_pos: Vec3) -> SpatialParams {
    let to_source = source_pos - listener.position;
    let distance = to_source.length();
    let dir = if distance < 1e-6 {
        listener.forward
    } else {
        to_source * (1.0 / distance)
    };
    let f = dir.dot(listener.forward);
    let r = dir.dot(listener.right);
    let u = dir.dot(listener.up);
    let azimuth = r.atan2(f);
    let elevation = clamp(u, -1.0, 1.0).asin();

    // Pan from the lateral component; sources behind fold toward centre
    // (sin(azimuth) already does this) and get rear damping.
    let (mut left, mut right) = equal_power_pan(azimuth.sin());
    // Apply half the ILD as extra head-shadow attenuation on the far ear
    // (the other half is already implicit in the equal-power pan law).
    let shadow = 10f32.powf(-ild_db(azimuth).abs() * 0.5 / 20.0);
    if azimuth > 0.0 {
        left *= shadow;
    } else {
        right *= shadow;
    }
    let rear = clamp01(-f); // 0 ahead, 1 directly behind
    let rear_damping = 1.0 - 0.35 * rear;

    SpatialParams {
        distance_m: distance,
        azimuth_rad: azimuth,
        elevation_rad: elevation,
        left_gain: left * rear_damping,
        right_gain: right * rear_damping,
        itd_seconds: itd_seconds(azimuth),
        ild_db: ild_db(azimuth),
        rear_damping,
    }
}

// ------------------------------------------------------- distance attenuation

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AttenuationModel {
    /// 1 at/inside `ref_distance`, linear to 0 at `max_distance`.
    Linear {
        ref_distance: f32,
        max_distance: f32,
    },
    /// OpenAL inverse-distance-clamped: ref / (ref + rolloff*(d-ref)).
    Inverse {
        ref_distance: f32,
        rolloff: f32,
        max_distance: f32,
    },
    /// Physical inverse-square energy falloff (amplitude ~ ref/d), clamped.
    InverseSquare {
        ref_distance: f32,
        max_distance: f32,
    },
    /// Exponential: (d/ref)^-rolloff — designer-friendly steepness control.
    Exponential {
        ref_distance: f32,
        rolloff: f32,
        max_distance: f32,
    },
    /// Custom piecewise-linear curve of (distance, gain) points, sorted.
    /// Points are stored inline (max 8) to keep the enum Copy-friendly.
    Curve { points: [(f32, f32); 8], len: usize },
}

impl AttenuationModel {
    pub fn gain(&self, distance_m: f32) -> f32 {
        let d = distance_m.max(0.0);
        match *self {
            AttenuationModel::Linear {
                ref_distance,
                max_distance,
            } => {
                if d <= ref_distance {
                    1.0
                } else if d >= max_distance || max_distance <= ref_distance {
                    0.0
                } else {
                    1.0 - (d - ref_distance) / (max_distance - ref_distance)
                }
            }
            AttenuationModel::Inverse {
                ref_distance,
                rolloff,
                max_distance,
            } => {
                let dc = clamp(d, ref_distance, max_distance.max(ref_distance));
                ref_distance / (ref_distance + rolloff * (dc - ref_distance))
            }
            AttenuationModel::InverseSquare {
                ref_distance,
                max_distance,
            } => {
                if d >= max_distance {
                    // Hard cut only if caller asked for one via max; below it
                    // the physical curve continues.
                    if max_distance.is_finite() {
                        return 0.0;
                    }
                }
                let dc = d.max(ref_distance);
                (ref_distance / dc) * (ref_distance / dc)
            }
            AttenuationModel::Exponential {
                ref_distance,
                rolloff,
                max_distance,
            } => {
                if d >= max_distance && max_distance.is_finite() {
                    return 0.0;
                }
                let dc = d.max(ref_distance);
                (dc / ref_distance).powf(-rolloff)
            }
            AttenuationModel::Curve { points, len } => {
                let n = len.min(8);
                if n == 0 {
                    return 0.0;
                }
                if d <= points[0].0 {
                    return points[0].1;
                }
                for i in 1..n {
                    if d <= points[i].0 {
                        let (d0, g0) = points[i - 1];
                        let (d1, g1) = points[i];
                        if (d1 - d0).abs() < 1e-9 {
                            return g1;
                        }
                        return lerp(g0, g1, (d - d0) / (d1 - d0));
                    }
                }
                points[n - 1].1
            }
        }
    }

    /// Air absorption: high frequencies die faster with distance. Returns a
    /// one-pole low-pass coefficient for `sample_rate`. Simplified ISO 9613
    /// shape: cutoff falls from 20 kHz toward ~2 kHz over 200 m.
    pub fn air_absorption_lowpass_coeff(distance_m: f32, sample_rate: f32) -> f32 {
        let cutoff = lerp(20_000.0, 2_000.0, clamp01(distance_m / 200.0));
        one_pole_coeff(cutoff, sample_rate)
    }
}

/// One-pole low-pass smoothing coefficient alpha for a cutoff frequency.
pub fn one_pole_coeff(cutoff_hz: f32, sample_rate: f32) -> f32 {
    if sample_rate <= 0.0 {
        return 1.0;
    }
    let fc = clamp(cutoff_hz, 10.0, sample_rate * 0.5);
    1.0 - (-2.0 * std::f32::consts::PI * fc / sample_rate).exp()
}

// ---------------------------------------------------------------- doppler

/// Doppler pitch factor: >1 approaching, <1 receding.
/// f' = f * (c + v_listener_toward_source) / (c - v_source_toward_listener),
/// clamped to [0.5, 2.0] and to subsonic radial speeds so a teleporting or
/// supersonic source cannot produce infinity/negative pitch.
pub fn doppler_factor(
    listener_pos: Vec3,
    listener_vel: Vec3,
    source_pos: Vec3,
    source_vel: Vec3,
    speed_of_sound: f32,
) -> f32 {
    let to_source = source_pos - listener_pos;
    let dist = to_source.length();
    if dist < 1e-6 || speed_of_sound <= 0.0 {
        return 1.0;
    }
    let dir = to_source * (1.0 / dist);
    let c = speed_of_sound;
    let v_listener = clamp(listener_vel.dot(dir), -0.9 * c, 0.9 * c);
    let v_source = clamp(source_vel.dot(dir * -1.0), -0.9 * c, 0.9 * c);
    clamp((c + v_listener) / (c - v_source), 0.5, 2.0)
}

// ---------------------------------------------------------------- occlusion

/// One occluder found by the caller's raycast between source and listener.
/// This module does not raycast (Step 1 owns that); it turns blocker data
/// into audio parameters.
#[derive(Clone, Copy, Debug)]
pub struct Blocker {
    pub thickness_m: f32,
    /// 0 = acoustically transparent (glass-ish curtain), 1 = dense concrete.
    pub absorption: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct OcclusionResult {
    /// 0 = clear line of sight, 1 = fully occluded.
    pub occlusion: f32,
    /// Broadband gain multiplier after transmission loss.
    pub transmission_gain: f32,
    pub cutoff_hz: f32,
    /// One-pole low-pass alpha at the requested sample rate.
    pub lowpass_coeff: f32,
}

/// Occlusion from raycast blockers: transmission decays exponentially with
/// total absorbing thickness; the low-pass cutoff sweeps 20 kHz -> 350 Hz as
/// occlusion goes 0 -> 1 (muffled-through-a-wall), which is the perceptually
/// dominant cue.
pub fn occlusion_from_blockers(blockers: &[Blocker], sample_rate: f32) -> OcclusionResult {
    let mut optical_depth = 0.0f32;
    for b in blockers {
        optical_depth += b.thickness_m.max(0.0) * clamp01(b.absorption) * 2.2;
    }
    let transmission = (-optical_depth).exp();
    let occlusion = 1.0 - transmission;
    // Log-frequency sweep feels linear perceptually.
    let cutoff = 20_000.0 * (350.0f32 / 20_000.0).powf(occlusion);
    OcclusionResult {
        occlusion,
        // Even fully occluded sound leaks some low-frequency energy.
        transmission_gain: 0.08 + 0.92 * transmission,
        cutoff_hz: cutoff,
        lowpass_coeff: one_pole_coeff(cutoff, sample_rate),
    }
}

/// Temporal smoothing so occlusion does not zipper as raycasts flicker at
/// geometry edges. `rate_per_sec` ~ 8-15 feels responsive but stable.
pub fn smooth_occlusion(previous: f32, target: f32, dt_s: f32, rate_per_sec: f32) -> f32 {
    let t = 1.0 - (-rate_per_sec.max(0.0) * dt_s.max(0.0)).exp();
    lerp(previous, target, clamp01(t))
}

// ---------------------------------------------------------------- reverb zones

#[derive(Clone, Copy, Debug)]
pub struct ReverbParams {
    /// RT60 decay time, seconds.
    pub decay_time_s: f32,
    pub wet_gain: f32,
    /// 0..1 high-frequency damping inside the reverb tail.
    pub damping: f32,
    pub pre_delay_ms: f32,
    pub diffusion: f32,
    /// Early-reflection level relative to late reverb.
    pub early_gain: f32,
}

impl ReverbParams {
    pub const DRY: ReverbParams = ReverbParams {
        decay_time_s: 0.1,
        wet_gain: 0.0,
        damping: 0.5,
        pre_delay_ms: 0.0,
        diffusion: 0.5,
        early_gain: 0.0,
    };
    pub fn underpass() -> Self {
        Self {
            decay_time_s: 1.8,
            wet_gain: 0.45,
            damping: 0.35,
            pre_delay_ms: 18.0,
            diffusion: 0.6,
            early_gain: 0.5,
        }
    }
    pub fn hall() -> Self {
        Self {
            decay_time_s: 2.8,
            wet_gain: 0.5,
            damping: 0.45,
            pre_delay_ms: 30.0,
            diffusion: 0.85,
            early_gain: 0.35,
        }
    }
    pub fn small_room() -> Self {
        Self {
            decay_time_s: 0.6,
            wet_gain: 0.28,
            damping: 0.6,
            pre_delay_ms: 6.0,
            diffusion: 0.7,
            early_gain: 0.6,
        }
    }
    pub fn lerp(self, o: ReverbParams, t: f32) -> ReverbParams {
        ReverbParams {
            decay_time_s: lerp(self.decay_time_s, o.decay_time_s, t),
            wet_gain: lerp(self.wet_gain, o.wet_gain, t),
            damping: lerp(self.damping, o.damping, t),
            pre_delay_ms: lerp(self.pre_delay_ms, o.pre_delay_ms, t),
            diffusion: lerp(self.diffusion, o.diffusion, t),
            early_gain: lerp(self.early_gain, o.early_gain, t),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ReverbZone {
    pub center: Vec3,
    /// Fully inside at/below this radius.
    pub inner_radius: f32,
    /// No influence at/above this radius; blend band between the two.
    pub outer_radius: f32,
    pub params: ReverbParams,
    /// Higher priority zones win more of the blend when overlapping.
    pub priority: f32,
}

impl ReverbZone {
    pub fn weight_at(&self, pos: Vec3) -> f32 {
        let d = pos.distance(self.center);
        if d <= self.inner_radius {
            1.0
        } else if d >= self.outer_radius {
            0.0
        } else {
            1.0 - smoothstep(self.inner_radius, self.outer_radius, d)
        }
    }
}

/// Blend all zones by listener position. Weights are priority-scaled and
/// normalised against a dry remainder, so standing between two zones cross-
/// fades reverb character instead of summing wet gains past 1.
pub fn blend_reverb_zones(zones: &[ReverbZone], listener_pos: Vec3) -> (ReverbParams, f32) {
    let mut weighted: Vec<(f32, ReverbParams)> = Vec::new();
    let mut total = 0.0f32;
    for z in zones {
        let w = z.weight_at(listener_pos) * z.priority.max(0.0);
        if w > 1e-6 {
            weighted.push((w, z.params));
            total += w;
        }
    }
    if weighted.is_empty() || total <= 1e-6 {
        return (ReverbParams::DRY, 0.0);
    }
    // Coverage: how much of the dry default is displaced (caps at 1).
    let coverage = clamp01(total);
    let mut acc = ReverbParams {
        decay_time_s: 0.0,
        wet_gain: 0.0,
        damping: 0.0,
        pre_delay_ms: 0.0,
        diffusion: 0.0,
        early_gain: 0.0,
    };
    for (w, p) in &weighted {
        let nw = w / total;
        acc.decay_time_s += p.decay_time_s * nw;
        acc.wet_gain += p.wet_gain * nw;
        acc.damping += p.damping * nw;
        acc.pre_delay_ms += p.pre_delay_ms * nw;
        acc.diffusion += p.diffusion * nw;
        acc.early_gain += p.early_gain * nw;
    }
    (ReverbParams::DRY.lerp(acc, coverage), coverage)
}

// ---------------------------------------------------------------- mixer buses

#[derive(Clone, Copy, Debug)]
pub enum EffectKind {
    Gain(f32),
    LowPass {
        cutoff_hz: f32,
    },
    HighPass {
        cutoff_hz: f32,
    },
    /// Feed-forward compressor, levels in linear amplitude.
    Compressor {
        threshold: f32,
        ratio: f32,
        attack_s: f32,
        release_s: f32,
    },
    SoftClip {
        drive: f32,
    },
}

/// Stateful effect instance (filter memory / compressor envelope).
#[derive(Clone, Debug)]
pub struct Effect {
    pub kind: EffectKind,
    state: f32,
    envelope: f32,
}

impl Effect {
    pub fn new(kind: EffectKind) -> Self {
        Self {
            kind,
            state: 0.0,
            envelope: 0.0,
        }
    }
    pub fn process(&mut self, input: f32, sample_rate: f32) -> f32 {
        match self.kind {
            EffectKind::Gain(g) => input * g,
            EffectKind::LowPass { cutoff_hz } => {
                let a = one_pole_coeff(cutoff_hz, sample_rate);
                self.state += a * (input - self.state);
                self.state
            }
            EffectKind::HighPass { cutoff_hz } => {
                let a = one_pole_coeff(cutoff_hz, sample_rate);
                self.state += a * (input - self.state);
                input - self.state
            }
            EffectKind::Compressor {
                threshold,
                ratio,
                attack_s,
                release_s,
            } => {
                let level = input.abs();
                let coeff = if level > self.envelope {
                    one_pole_coeff(1.0 / attack_s.max(1e-4), sample_rate)
                } else {
                    one_pole_coeff(1.0 / release_s.max(1e-4), sample_rate)
                };
                self.envelope += coeff * (level - self.envelope);
                if self.envelope <= threshold || threshold <= 0.0 {
                    input
                } else {
                    let over_db = 20.0 * (self.envelope / threshold).log10();
                    let reduced_db = over_db / ratio.max(1.0);
                    let gain = 10f32.powf((reduced_db - over_db) / 20.0);
                    input * gain
                }
            }
            EffectKind::SoftClip { drive } => {
                let d = drive.max(0.01);
                (input * d).tanh() / d.tanh().max(1e-6) * 0.999
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct MixerBus {
    pub name: String,
    pub gain: f32,
    pub muted: bool,
    /// Parent bus index in the Mixer, None = master output.
    pub parent: Option<usize>,
    pub effects: Vec<Effect>,
    /// Sidechain ducking: when the duck source level exceeds threshold,
    /// this bus is pulled down by up to `duck_amount` (0..1).
    pub duck_threshold: f32,
    pub duck_amount: f32,
    duck_gain: f32,
}

impl MixerBus {
    pub fn new(name: &str, gain: f32) -> Self {
        Self {
            name: name.to_string(),
            gain,
            muted: false,
            parent: None,
            effects: Vec::new(),
            duck_threshold: f32::INFINITY,
            duck_amount: 0.0,
            duck_gain: 1.0,
        }
    }
    pub fn with_effect(mut self, kind: EffectKind) -> Self {
        self.effects.push(Effect::new(kind));
        self
    }
    /// Update ducking from a sidechain level (e.g. dialogue bus RMS).
    pub fn update_ducking(&mut self, sidechain_level: f32, dt_s: f32) {
        let target = if sidechain_level > self.duck_threshold {
            1.0 - clamp01(self.duck_amount)
        } else {
            1.0
        };
        // Fast attack, slower release — standard ducking feel.
        let rate = if target < self.duck_gain { 30.0 } else { 4.0 };
        let t = 1.0 - (-rate * dt_s.max(0.0)).exp();
        self.duck_gain = lerp(self.duck_gain, target, clamp01(t));
    }
    pub fn effective_gain(&self) -> f32 {
        if self.muted {
            0.0
        } else {
            self.gain * self.duck_gain
        }
    }
    /// Process a mono block in place through gain + effect chain.
    pub fn process_block(&mut self, block: &mut [f32], sample_rate: f32) {
        let g = self.effective_gain();
        for s in block.iter_mut() {
            let mut v = *s * g;
            for fx in self.effects.iter_mut() {
                v = fx.process(v, sample_rate);
            }
            *s = v;
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Mixer {
    pub buses: Vec<MixerBus>,
    pub master_gain: f32,
}

impl Mixer {
    pub fn new() -> Self {
        Self {
            buses: Vec::new(),
            master_gain: 1.0,
        }
    }
    pub fn add_bus(&mut self, bus: MixerBus) -> usize {
        self.buses.push(bus);
        self.buses.len() - 1
    }
    /// Total gain from a bus to master, following the parent chain.
    /// Cycle-safe: a malformed parent loop stops at depth 16.
    pub fn gain_to_master(&self, mut bus: usize) -> f32 {
        let mut gain = self.master_gain;
        for _ in 0..16 {
            match self.buses.get(bus) {
                Some(b) => {
                    gain *= b.effective_gain();
                    match b.parent {
                        Some(p) => bus = p,
                        None => break,
                    }
                }
                None => break,
            }
        }
        gain
    }
}

// ---------------------------------------------------------------- voices

#[derive(Clone, Copy, Debug)]
pub struct VoiceRequest {
    /// Higher wins. Convention: 100 dialogue, 80 player weapons,
    /// 50 world SFX, 30 ambience, 10 distant detail.
    pub priority: i32,
    /// Current audibility 0..1 (post-attenuation gain estimate).
    pub audibility: f32,
    pub looping: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Voice {
    pub id: u64,
    pub priority: i32,
    pub audibility: f32,
    pub looping: bool,
    pub age_s: f32,
    /// Virtual voices keep playing logically (position tracked) but consume
    /// no DSP — the standard trick for inaudible looping emitters.
    pub virtualized: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AllocResult {
    Allocated {
        voice_id: u64,
        stolen_voice_id: Option<u64>,
    },
    /// Pool full of higher-priority voices; caller should drop or virtualize.
    Rejected,
}

/// Fixed-capacity voice pool with priority stealing. Steal victim selection:
/// lowest priority, then lowest audibility, then oldest. A request never
/// steals from a strictly higher priority voice.
#[derive(Clone, Debug)]
pub struct VoiceManager {
    capacity: usize,
    voices: Vec<Option<Voice>>,
    next_id: u64,
    /// Below this audibility a looping voice is virtualized instead of
    /// holding a real DSP slot.
    pub virtualize_threshold: f32,
}

impl VoiceManager {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            voices: vec![None; capacity],
            next_id: 1,
            virtualize_threshold: 0.001,
        }
    }
    pub fn active_count(&self) -> usize {
        self.voices.iter().filter(|v| v.is_some()).count()
    }
    pub fn real_count(&self) -> usize {
        self.voices
            .iter()
            .flatten()
            .filter(|v| !v.virtualized)
            .count()
    }

    pub fn allocate(&mut self, req: VoiceRequest) -> AllocResult {
        let id = self.next_id;
        // Free slot first.
        if let Some(slot) = self.voices.iter_mut().find(|v| v.is_none()) {
            *slot = Some(Voice {
                id,
                priority: req.priority,
                audibility: req.audibility,
                looping: req.looping,
                age_s: 0.0,
                virtualized: req.looping && req.audibility < self.virtualize_threshold,
            });
            self.next_id += 1;
            return AllocResult::Allocated {
                voice_id: id,
                stolen_voice_id: None,
            };
        }
        // Find steal victim: lowest (priority, audibility), oldest tiebreak.
        let mut victim: Option<usize> = None;
        for (i, v) in self.voices.iter().enumerate() {
            if let Some(v) = v {
                if v.priority > req.priority {
                    continue; // never steal upward
                }
                let better = match victim {
                    None => true,
                    Some(j) => {
                        let cur = self.voices[j].unwrap();
                        v.priority < cur.priority
                            || (v.priority == cur.priority && v.audibility < cur.audibility)
                            || (v.priority == cur.priority
                                && (v.audibility - cur.audibility).abs() < 1e-9
                                && v.age_s > cur.age_s)
                    }
                };
                if better {
                    victim = Some(i);
                }
            }
        }
        match victim {
            Some(i) => {
                let stolen = self.voices[i].map(|v| v.id);
                self.voices[i] = Some(Voice {
                    id,
                    priority: req.priority,
                    audibility: req.audibility,
                    looping: req.looping,
                    age_s: 0.0,
                    virtualized: req.looping && req.audibility < self.virtualize_threshold,
                });
                self.next_id += 1;
                AllocResult::Allocated {
                    voice_id: id,
                    stolen_voice_id: stolen,
                }
            }
            None => AllocResult::Rejected,
        }
    }

    pub fn release(&mut self, voice_id: u64) -> bool {
        for slot in self.voices.iter_mut() {
            if matches!(slot, Some(v) if v.id == voice_id) {
                *slot = None;
                return true;
            }
        }
        false
    }

    /// Age voices, refresh audibility, virtualize/devirtualize loopers.
    /// Returns ids that became virtual / real this tick (for DSP start/stop).
    pub fn update(&mut self, dt_s: f32, audibility: &[(u64, f32)]) -> (Vec<u64>, Vec<u64>) {
        let mut became_virtual = Vec::new();
        let mut became_real = Vec::new();
        for slot in self.voices.iter_mut().flatten() {
            slot.age_s += dt_s.max(0.0);
            if let Some((_, a)) = audibility.iter().find(|(id, _)| *id == slot.id) {
                slot.audibility = *a;
            }
            if slot.looping {
                let should_virtual = slot.audibility < self.virtualize_threshold;
                if should_virtual && !slot.virtualized {
                    slot.virtualized = true;
                    became_virtual.push(slot.id);
                } else if !should_virtual && slot.virtualized {
                    slot.virtualized = false;
                    became_real.push(slot.id);
                }
            }
        }
        (became_virtual, became_real)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

// ---------------------------------------------------------------- music

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrossfadeCurve {
    Linear,
    EqualPower,
    /// Slow start, slow end (smoothstep) — good for radio station changes.
    Smooth,
}

#[derive(Clone, Copy, Debug)]
pub struct Crossfade {
    pub duration_s: f32,
    pub elapsed_s: f32,
    pub curve: CrossfadeCurve,
}

impl Crossfade {
    pub fn new(duration_s: f32, curve: CrossfadeCurve) -> Self {
        Self {
            duration_s: duration_s.max(0.001),
            elapsed_s: 0.0,
            curve,
        }
    }
    pub fn progress(&self) -> f32 {
        clamp01(self.elapsed_s / self.duration_s)
    }
    pub fn is_done(&self) -> bool {
        self.elapsed_s >= self.duration_s
    }
    pub fn advance(&mut self, dt_s: f32) {
        self.elapsed_s += dt_s.max(0.0);
    }
    /// (outgoing_gain, incoming_gain) at current progress.
    pub fn gains(&self) -> (f32, f32) {
        let t = self.progress();
        match self.curve {
            CrossfadeCurve::Linear => (1.0 - t, t),
            CrossfadeCurve::EqualPower => {
                let a = t * std::f32::consts::FRAC_PI_2;
                (a.cos(), a.sin())
            }
            CrossfadeCurve::Smooth => {
                let s = smoothstep(0.0, 1.0, t);
                (1.0 - s, s)
            }
        }
    }
}

/// One stem/layer of a dynamic score. Layers fade in as intensity crosses
/// their band: gain ramps 0->1 across [fade_in_start, fade_in_full] and
/// optionally back out above `fade_out_start` (e.g. calm layer leaves).
#[derive(Clone, Debug)]
pub struct MusicLayer {
    pub name: String,
    pub fade_in_start: f32,
    pub fade_in_full: f32,
    pub fade_out_start: Option<f32>,
    pub fade_out_end: Option<f32>,
    pub max_gain: f32,
}

impl MusicLayer {
    pub fn target_gain(&self, intensity: f32) -> f32 {
        let i = clamp01(intensity);
        let mut g = smoothstep(
            self.fade_in_start,
            self.fade_in_full.max(self.fade_in_start + 1e-4),
            i,
        );
        if let (Some(s), Some(e)) = (self.fade_out_start, self.fade_out_end) {
            g *= 1.0 - smoothstep(s, e.max(s + 1e-4), i);
        }
        g * self.max_gain
    }
}

/// Dynamic music: intensity (0 calm .. 1 full combat) drives layer gains,
/// smoothed over time so gameplay spikes don't zipper the score. Transitions
/// can be quantized to the next bar boundary for musicality.
#[derive(Clone, Debug)]
pub struct DynamicMusic {
    pub layers: Vec<MusicLayer>,
    pub intensity: f32,
    pub target_intensity: f32,
    /// Seconds for intensity to mostly reach target (exponential approach).
    pub response_time_s: f32,
    pub bpm: f32,
    pub beats_per_bar: f32,
    /// Song position in seconds (streamed layers are sample-locked loops).
    pub position_s: f32,
    pending_intensity: Option<f32>,
}

impl DynamicMusic {
    pub fn new(layers: Vec<MusicLayer>, bpm: f32) -> Self {
        Self {
            layers,
            intensity: 0.0,
            target_intensity: 0.0,
            response_time_s: 2.0,
            bpm,
            beats_per_bar: 4.0,
            position_s: 0.0,
            pending_intensity: None,
        }
    }
    pub fn bar_duration_s(&self) -> f32 {
        if self.bpm <= 0.0 {
            return 2.0;
        }
        60.0 / self.bpm * self.beats_per_bar
    }
    /// Time until the next bar boundary from current position.
    pub fn time_to_next_bar(&self) -> f32 {
        let bar = self.bar_duration_s();
        let into = self.position_s.rem_euclid(bar);
        if into < 1e-6 {
            0.0
        } else {
            bar - into
        }
    }
    /// Queue an intensity change to land on the next bar (musical transition)
    /// instead of immediately.
    pub fn set_intensity_on_next_bar(&mut self, intensity: f32) {
        self.pending_intensity = Some(clamp01(intensity));
    }
    pub fn update(&mut self, dt_s: f32) {
        let dt = dt_s.max(0.0);
        let prev_bar = (self.position_s / self.bar_duration_s()).floor();
        self.position_s += dt;
        let new_bar = (self.position_s / self.bar_duration_s()).floor();
        if new_bar > prev_bar {
            if let Some(p) = self.pending_intensity.take() {
                self.target_intensity = p;
            }
        }
        let rate = 1.0 / self.response_time_s.max(0.01);
        let t = 1.0 - (-rate * dt).exp();
        self.intensity = lerp(self.intensity, self.target_intensity, clamp01(t));
    }
    pub fn layer_gains(&self) -> Vec<f32> {
        self.layers
            .iter()
            .map(|l| l.target_gain(self.intensity))
            .collect()
    }
}

/// Streamed track bookkeeping: how much must be buffered ahead of the play
/// head so disk latency never starves playback, and when to start prefetching
/// the next track for a gapless/crossfaded transition.
#[derive(Clone, Copy, Debug)]
pub struct StreamBufferPlan {
    pub bytes_per_second: f32,
    pub buffer_seconds: f32,
    pub crossfade_seconds: f32,
}

impl StreamBufferPlan {
    pub fn buffer_bytes(&self) -> usize {
        (self.bytes_per_second * self.buffer_seconds).ceil() as usize
    }
    /// Seconds from track start at which the next track must begin loading:
    /// it needs `buffer_seconds` of audio ready by (duration - crossfade).
    pub fn prefetch_start_s(&self, track_duration_s: f32) -> f32 {
        (track_duration_s - self.crossfade_seconds - self.buffer_seconds).max(0.0)
    }
    pub fn is_starving(&self, buffered_seconds_ahead: f32) -> bool {
        buffered_seconds_ahead < 0.25
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listener() -> Listener {
        // Facing -Z (engine convention), right = +X... forward x up:
        // (-Z) x (+Y) = ? computed in Listener::new; tests use basis vectors.
        Listener::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), Vec3::UP)
    }

    #[test]
    fn equal_power_pan_constant_power() {
        for pan in [-1.0, -0.5, 0.0, 0.5, 1.0] {
            let (l, r) = equal_power_pan(pan);
            assert!((l * l + r * r - 1.0).abs() < 1e-6, "pan {pan}");
        }
        let (l, r) = equal_power_pan(0.0);
        assert!((l - r).abs() < 1e-6);
        assert!(equal_power_pan(-1.0).1.abs() < 1e-6);
        assert!(equal_power_pan(1.0).0.abs() < 1e-6);
    }

    #[test]
    fn spatialize_ahead_right_behind() {
        let lis = listener();
        let ahead = spatialize(&lis, lis.forward * 10.0);
        assert!(ahead.azimuth_rad.abs() < 1e-5);
        assert!((ahead.left_gain - ahead.right_gain).abs() < 1e-5);
        assert!((ahead.distance_m - 10.0).abs() < 1e-5);

        let right = spatialize(&lis, lis.right * 10.0);
        assert!(right.azimuth_rad > 1.4);
        assert!(right.right_gain > right.left_gain);
        assert!(right.itd_seconds > 0.0005); // ~0.66 ms max
        assert!(right.ild_db > 10.0);

        let behind = spatialize(&lis, lis.forward * -10.0);
        assert!(behind.rear_damping < 0.7);
        assert!(behind.left_gain < ahead.left_gain);
    }

    #[test]
    fn itd_ild_sign_and_bounds() {
        assert_eq!(itd_seconds(0.0), 0.0);
        assert!(itd_seconds(1.0) > 0.0 && itd_seconds(-1.0) < 0.0);
        assert!(itd_seconds(10.0) <= itd_seconds(std::f32::consts::FRAC_PI_2) + 1e-9);
        assert!(ild_db(1.57) > 13.0 && ild_db(-1.57) < -13.0);
    }

    #[test]
    fn attenuation_models() {
        let lin = AttenuationModel::Linear {
            ref_distance: 1.0,
            max_distance: 101.0,
        };
        assert_eq!(lin.gain(0.5), 1.0);
        assert!((lin.gain(51.0) - 0.5).abs() < 1e-6);
        assert_eq!(lin.gain(200.0), 0.0);

        let inv = AttenuationModel::Inverse {
            ref_distance: 1.0,
            rolloff: 1.0,
            max_distance: 1000.0,
        };
        assert!((inv.gain(1.0) - 1.0).abs() < 1e-6);
        assert!((inv.gain(9.0) - 1.0 / 9.0).abs() < 1e-5);

        let sq = AttenuationModel::InverseSquare {
            ref_distance: 2.0,
            max_distance: f32::INFINITY,
        };
        assert!((sq.gain(4.0) - 0.25).abs() < 1e-6);
        assert_eq!(sq.gain(1.0), 1.0);

        let exp = AttenuationModel::Exponential {
            ref_distance: 1.0,
            rolloff: 2.0,
            max_distance: 50.0,
        };
        assert!((exp.gain(10.0) - 0.01).abs() < 1e-6);
        assert_eq!(exp.gain(60.0), 0.0);

        let mut pts = [(0.0, 0.0); 8];
        pts[0] = (0.0, 1.0);
        pts[1] = (10.0, 0.5);
        pts[2] = (20.0, 0.0);
        let curve = AttenuationModel::Curve {
            points: pts,
            len: 3,
        };
        assert!((curve.gain(5.0) - 0.75).abs() < 1e-6);
        assert_eq!(curve.gain(99.0), 0.0);
    }

    #[test]
    fn air_absorption_darkens_with_distance() {
        let near = AttenuationModel::air_absorption_lowpass_coeff(1.0, 48_000.0);
        let far = AttenuationModel::air_absorption_lowpass_coeff(200.0, 48_000.0);
        assert!(near > far);
        assert!(far > 0.0 && near <= 1.0);
    }

    #[test]
    fn doppler_approach_and_recede() {
        let lis = Vec3::ZERO;
        // Source 100 m ahead moving toward listener at 34.3 m/s (0.1 c).
        let approaching = doppler_factor(
            lis,
            Vec3::ZERO,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(-34.3, 0.0, 0.0),
            SPEED_OF_SOUND,
        );
        assert!(approaching > 1.1 && approaching < 1.12);
        let receding = doppler_factor(
            lis,
            Vec3::ZERO,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(34.3, 0.0, 0.0),
            SPEED_OF_SOUND,
        );
        assert!(receding < 0.92 && receding > 0.9);
        // Listener driving toward a stationary source also raises pitch.
        let driving = doppler_factor(
            lis,
            Vec3::new(34.3, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::ZERO,
            SPEED_OF_SOUND,
        );
        assert!((driving - 1.1).abs() < 1e-5);
        // Supersonic source cannot blow up.
        let crazy = doppler_factor(
            lis,
            Vec3::ZERO,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(-5000.0, 0.0, 0.0),
            SPEED_OF_SOUND,
        );
        assert!(crazy <= 2.0 && crazy.is_finite());
        // Perpendicular motion: no shift.
        let side = doppler_factor(
            lis,
            Vec3::ZERO,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(0.0, 50.0, 0.0),
            SPEED_OF_SOUND,
        );
        assert!((side - 1.0).abs() < 1e-6);
    }

    #[test]
    fn occlusion_clear_wall_and_smoothing() {
        let clear = occlusion_from_blockers(&[], 48_000.0);
        assert_eq!(clear.occlusion, 0.0);
        assert!((clear.cutoff_hz - 20_000.0).abs() < 1.0);
        assert!((clear.transmission_gain - 1.0).abs() < 1e-6);

        let wall = occlusion_from_blockers(
            &[Blocker {
                thickness_m: 0.3,
                absorption: 1.0,
            }],
            48_000.0,
        );
        assert!(wall.occlusion > 0.4 && wall.occlusion < 0.6);
        assert!(wall.cutoff_hz < 5_000.0);
        assert!(wall.lowpass_coeff < clear.lowpass_coeff);

        let bunker = occlusion_from_blockers(
            &[
                Blocker {
                    thickness_m: 2.0,
                    absorption: 1.0,
                },
                Blocker {
                    thickness_m: 1.0,
                    absorption: 0.9,
                },
            ],
            48_000.0,
        );
        assert!(bunker.occlusion > 0.99);
        assert!(bunker.cutoff_hz < 500.0);
        assert!(bunker.transmission_gain >= 0.08); // LF leak floor

        // Smoothing moves toward target without overshoot.
        let s = smooth_occlusion(0.0, 1.0, 0.1, 10.0);
        assert!(s > 0.5 && s < 1.0);
        assert_eq!(smooth_occlusion(0.5, 1.0, 0.0, 10.0), 0.5);
    }

    #[test]
    fn reverb_zone_blend_by_position() {
        let zones = vec![
            ReverbZone {
                center: Vec3::ZERO,
                inner_radius: 10.0,
                outer_radius: 30.0,
                params: ReverbParams::underpass(),
                priority: 1.0,
            },
            ReverbZone {
                center: Vec3::new(100.0, 0.0, 0.0),
                inner_radius: 10.0,
                outer_radius: 30.0,
                params: ReverbParams::hall(),
                priority: 1.0,
            },
        ];
        let (inside, cov) = blend_reverb_zones(&zones, Vec3::ZERO);
        assert!((cov - 1.0).abs() < 1e-6);
        assert!((inside.decay_time_s - 1.8).abs() < 1e-5);

        let (outside, cov) = blend_reverb_zones(&zones, Vec3::new(50.0, 0.0, 0.0));
        assert_eq!(cov, 0.0);
        assert_eq!(outside.wet_gain, 0.0);

        let (edge, cov) = blend_reverb_zones(&zones, Vec3::new(20.0, 0.0, 0.0));
        assert!(cov > 0.3 && cov < 0.7);
        assert!(edge.wet_gain > 0.0 && edge.wet_gain < ReverbParams::underpass().wet_gain);

        // Overlapping zones: priority wins the character, wet never sums > max.
        let overlap = vec![
            ReverbZone {
                center: Vec3::ZERO,
                inner_radius: 10.0,
                outer_radius: 20.0,
                params: ReverbParams::small_room(),
                priority: 1.0,
            },
            ReverbZone {
                center: Vec3::ZERO,
                inner_radius: 10.0,
                outer_radius: 20.0,
                params: ReverbParams::hall(),
                priority: 3.0,
            },
        ];
        let (blended, _) = blend_reverb_zones(&overlap, Vec3::ZERO);
        assert!(blended.decay_time_s > 2.0); // closer to hall (2.8) than room (0.6)
        assert!(blended.wet_gain <= ReverbParams::hall().wet_gain + 1e-6);
    }

    #[test]
    fn mixer_bus_effects_and_ducking() {
        let mut bus = MixerBus::new("sfx", 0.5).with_effect(EffectKind::Gain(2.0));
        let mut block = vec![0.25f32; 4];
        bus.process_block(&mut block, 48_000.0);
        assert!(block.iter().all(|s| (*s - 0.25).abs() < 1e-6));

        // Low-pass converges to a DC input.
        let mut lp =
            MixerBus::new("lp", 1.0).with_effect(EffectKind::LowPass { cutoff_hz: 1_000.0 });
        let mut dc = vec![1.0f32; 4800];
        lp.process_block(&mut dc, 48_000.0);
        assert!(dc[4799] > 0.99);
        assert!(dc[0] < 0.2);

        // Compressor pulls a hot signal down but leaves quiet signal alone.
        let mut comp = Effect::new(EffectKind::Compressor {
            threshold: 0.25,
            ratio: 4.0,
            attack_s: 0.001,
            release_s: 0.1,
        });
        let mut last = 0.0;
        for _ in 0..4800 {
            last = comp.process(1.0, 48_000.0);
        }
        assert!(last < 0.6 && last > 0.25);
        let mut comp2 = Effect::new(EffectKind::Compressor {
            threshold: 0.25,
            ratio: 4.0,
            attack_s: 0.001,
            release_s: 0.1,
        });
        assert!((comp2.process(0.1, 48_000.0) - 0.1).abs() < 1e-6);

        // Ducking: dialogue level above threshold pulls music bus down.
        let mut music = MixerBus::new("music", 1.0);
        music.duck_threshold = 0.2;
        music.duck_amount = 0.7;
        for _ in 0..60 {
            music.update_ducking(0.8, 1.0 / 60.0);
        }
        assert!(music.effective_gain() < 0.4);
        for _ in 0..600 {
            music.update_ducking(0.0, 1.0 / 60.0);
        }
        assert!(music.effective_gain() > 0.95);
    }

    #[test]
    fn mixer_parent_chain_gain() {
        let mut mixer = Mixer::new();
        mixer.master_gain = 0.9;
        let world = mixer.add_bus(MixerBus::new("world", 0.8));
        let mut traffic = MixerBus::new("traffic", 0.5);
        traffic.parent = Some(world);
        let traffic = mixer.add_bus(traffic);
        assert!((mixer.gain_to_master(traffic) - 0.9 * 0.8 * 0.5).abs() < 1e-6);
        mixer.buses[world].muted = true;
        assert_eq!(mixer.gain_to_master(traffic), 0.0);
    }

    #[test]
    fn voice_stealing_priority_rules() {
        let mut vm = VoiceManager::new(2);
        let a = vm.allocate(VoiceRequest {
            priority: 50,
            audibility: 0.9,
            looping: false,
        });
        let b = vm.allocate(VoiceRequest {
            priority: 30,
            audibility: 0.9,
            looping: false,
        });
        assert!(matches!(
            a,
            AllocResult::Allocated {
                stolen_voice_id: None,
                ..
            }
        ));
        // Dialogue (100) steals the lowest-priority voice (30).
        let c = vm.allocate(VoiceRequest {
            priority: 100,
            audibility: 1.0,
            looping: false,
        });
        match (b, c) {
            (
                AllocResult::Allocated { voice_id: b_id, .. },
                AllocResult::Allocated {
                    stolen_voice_id: Some(s),
                    ..
                },
            ) => {
                assert_eq!(s, b_id);
            }
            _ => panic!("expected steal"),
        }
        // A low-priority request cannot steal upward from 50/100.
        assert_eq!(
            vm.allocate(VoiceRequest {
                priority: 10,
                audibility: 1.0,
                looping: false
            }),
            AllocResult::Rejected
        );
        assert_eq!(vm.active_count(), 2);
    }

    #[test]
    fn voice_virtualization_roundtrip() {
        let mut vm = VoiceManager::new(4);
        vm.virtualize_threshold = 0.01;
        let v = match vm.allocate(VoiceRequest {
            priority: 30,
            audibility: 0.001,
            looping: true,
        }) {
            AllocResult::Allocated { voice_id, .. } => voice_id,
            _ => panic!(),
        };
        assert_eq!(vm.real_count(), 0); // inaudible looper costs no DSP
        let (_, became_real) = vm.update(0.016, &[(v, 0.5)]);
        assert_eq!(became_real, vec![v]);
        assert_eq!(vm.real_count(), 1);
        let (became_virtual, _) = vm.update(0.016, &[(v, 0.0)]);
        assert_eq!(became_virtual, vec![v]);
        assert!(vm.release(v));
        assert_eq!(vm.active_count(), 0);
        assert!(!vm.release(9999));
    }

    #[test]
    fn crossfade_curves() {
        let mut xf = Crossfade::new(2.0, CrossfadeCurve::EqualPower);
        assert_eq!(xf.gains(), (1.0, 0.0));
        xf.advance(1.0);
        let (out, inn) = xf.gains();
        assert!((out * out + inn * inn - 1.0).abs() < 1e-6);
        xf.advance(5.0);
        assert!(xf.is_done());
        assert!((xf.gains().1 - 1.0).abs() < 1e-6);

        let mut lin = Crossfade::new(1.0, CrossfadeCurve::Linear);
        lin.advance(0.25);
        assert_eq!(lin.gains(), (0.75, 0.25));
    }

    #[test]
    fn dynamic_music_intensity_layers() {
        let layers = vec![
            MusicLayer {
                name: "calm".into(),
                fade_in_start: 0.0,
                fade_in_full: 0.05,
                fade_out_start: Some(0.5),
                fade_out_end: Some(0.8),
                max_gain: 1.0,
            },
            MusicLayer {
                name: "pulse".into(),
                fade_in_start: 0.3,
                fade_in_full: 0.6,
                fade_out_start: None,
                fade_out_end: None,
                max_gain: 0.9,
            },
            MusicLayer {
                name: "combat".into(),
                fade_in_start: 0.65,
                fade_in_full: 0.95,
                fade_out_start: None,
                fade_out_end: None,
                max_gain: 1.0,
            },
        ];
        let mut music = DynamicMusic::new(layers, 120.0); // 2 s bars
        assert!((music.bar_duration_s() - 2.0).abs() < 1e-6);
        music.intensity = 0.1;
        let g = music.layer_gains();
        assert!(g[0] > 0.9 && g[1] < 0.05 && g[2] < 0.05);
        music.intensity = 1.0;
        let g = music.layer_gains();
        assert!(g[0] < 0.05 && g[1] > 0.85 && g[2] > 0.95);

        // Bar-quantized change does not apply mid-bar.
        music.intensity = 0.0;
        music.target_intensity = 0.0;
        music.position_s = 0.5;
        music.set_intensity_on_next_bar(1.0);
        music.update(0.5); // t=1.0, still bar 0
        assert_eq!(music.target_intensity, 0.0);
        music.update(1.5); // crosses bar boundary at t=2.0
        assert_eq!(music.target_intensity, 1.0);
        assert!(music.intensity > 0.0 && music.intensity < 1.0); // smoothing
    }

    #[test]
    fn stream_buffer_plan_math() {
        let plan = StreamBufferPlan {
            bytes_per_second: 16_000.0,
            buffer_seconds: 4.0,
            crossfade_seconds: 3.0,
        };
        assert_eq!(plan.buffer_bytes(), 64_000);
        assert_eq!(plan.prefetch_start_s(180.0), 173.0);
        assert_eq!(plan.prefetch_start_s(5.0), 0.0); // short track: load now
        assert!(plan.is_starving(0.1));
        assert!(!plan.is_starving(2.0));
    }
}
