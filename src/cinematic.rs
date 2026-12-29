//! Cinematic sequencer + facial animation: timeline tracks
//! (camera / animation / audio / events / subtitles) evaluated
//! at time t with seamless gameplay<->cinematic blend weights,
//! and viseme lip-sync (phoneme timing + amplitude fallback)
//! with expression blending/layering over gameplay facial state.
//!
//! Ported/adapted from the anim-ai drafts `sequencer.rs` and
//! `facial.rs` into engine conventions (`crate::math3`,
//! deterministic BTreeMap expressions, fixed-size viseme weight
//! arrays instead of hash maps). Playback of clips/audio and
//! morph-target application stay with the host/animation system;
//! this module owns timing, weights and poses.
//!
//! Adaptive knobs (`CinematicConfig`) scale facial update rate /
//! LOD by distance and morph budget under pressure;
//! `CinematicCostCounters` counts keys/morphs/events evaluated.

use crate::math3::{clamp, clamp01, lerp, smoothstep01, Vec3};
use std::collections::BTreeMap;

// ------------------------------------------------------------ adaptive knobs

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CinematicConfig {
    /// Seconds of mouth anticipation/relaxation around phonemes.
    pub coarticulation: f32,
    /// Facial evaluation rate cap (Hz); 0 = every frame.
    pub facial_update_hz: f32,
    /// Beyond this camera distance, facial drops to jaw-only.
    pub jaw_only_distance: f32,
    /// Beyond this, facial evaluation is skipped entirely.
    pub facial_off_distance: f32,
    /// Cap on morphs blended per evaluation (largest weights win).
    pub max_morphs: usize,
    /// Multiplier on sequence blend-in/out durations.
    pub blend_scale: f32,
    pub subtitles_enabled: bool,
    /// Amplitude lip-sync noise gate (RMS below = silence).
    pub amplitude_gate: f32,
}

impl Default for CinematicConfig {
    fn default() -> Self {
        Self::for_tier(2)
    }
}

impl CinematicConfig {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => Self {
                coarticulation: 0.04,
                facial_update_hz: 15.0,
                jaw_only_distance: 8.0,
                facial_off_distance: 25.0,
                max_morphs: 16,
                blend_scale: 1.0,
                subtitles_enabled: true,
                amplitude_gate: 0.02,
            },
            1 => Self {
                coarticulation: 0.05,
                facial_update_hz: 30.0,
                jaw_only_distance: 15.0,
                facial_off_distance: 45.0,
                max_morphs: 32,
                blend_scale: 1.0,
                subtitles_enabled: true,
                amplitude_gate: 0.015,
            },
            _ => Self {
                coarticulation: 0.06,
                facial_update_hz: 0.0,
                jaw_only_distance: 25.0,
                facial_off_distance: 80.0,
                max_morphs: 64,
                blend_scale: 1.0,
                subtitles_enabled: true,
                amplitude_gate: 0.01,
            },
        }
    }
    /// Shrink facial work under frame pressure (0..1).
    pub fn apply_pressure(&mut self, pressure: f32) {
        let p = clamp01(pressure);
        if p <= 0.05 {
            return;
        }
        self.facial_update_hz = if self.facial_update_hz <= 0.0 {
            30.0 * (1.0 - 0.5 * p)
        } else {
            (self.facial_update_hz * (1.0 - 0.5 * p)).max(10.0)
        };
        self.jaw_only_distance = (self.jaw_only_distance * (1.0 - 0.4 * p)).max(4.0);
        self.facial_off_distance = (self.facial_off_distance * (1.0 - 0.4 * p)).max(12.0);
        self.max_morphs = ((self.max_morphs as f32) * (1.0 - 0.5 * p))
            .round()
            .max(8.0) as usize;
    }
    pub fn facial_lod(&self, camera_distance: f32) -> FacialLod {
        if camera_distance > self.facial_off_distance {
            FacialLod::Off
        } else if camera_distance > self.jaw_only_distance {
            FacialLod::JawOnly
        } else {
            FacialLod::Full
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacialLod {
    Full,    // full viseme set + expression layers
    JawOnly, // single jaw-open weight from the viseme sum
    Off,     // skip; host holds/rest pose
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CinematicCostCounters {
    pub frames_evaluated: u64,
    pub camera_keys_evaluated: u64,
    pub anim_spans_evaluated: u64,
    pub events_fired: u64,
    pub audio_cues_fired: u64,
    pub phoneme_keys_evaluated: u64,
    pub facial_evaluations: u64,
    pub facial_skipped_lod: u64,
    pub facial_skipped_rate: u64,
    pub morphs_blended: u64,
}

impl CinematicCostCounters {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
    pub fn work_units(&self) -> u64 {
        self.frames_evaluated * 4
            + self.camera_keys_evaluated * 2
            + self.anim_spans_evaluated * 2
            + self.phoneme_keys_evaluated
            + self.morphs_blended
            + self.events_fired * 2
            + self.audio_cues_fired * 2
    }
}

// ------------------------------------------------------------------ sequencer

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Easing {
    Linear,
    Smooth,
    EaseIn,
    EaseOut,
    EaseInOut,
}
impl Easing {
    pub fn apply(self, t: f32) -> f32 {
        let t = clamp01(t);
        match self {
            Easing::Linear => t,
            Easing::Smooth => smoothstep01(t),
            Easing::EaseIn => t * t,
            Easing::EaseOut => 1.0 - (1.0 - t) * (1.0 - t),
            Easing::EaseInOut => {
                if t < 0.5 {
                    2.0 * t * t
                } else {
                    1.0 - 2.0 * (1.0 - t) * (1.0 - t)
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CameraKey {
    pub time: f32,
    pub position: Vec3,
    pub look_at: Vec3,
    pub fov_deg: f32,
    pub roll_deg: f32,
    pub easing: Easing, // easing into the NEXT key
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPose {
    pub position: Vec3,
    pub look_at: Vec3,
    pub fov_deg: f32,
    pub roll_deg: f32,
}
impl CameraPose {
    pub fn new(position: Vec3, look_at: Vec3, fov_deg: f32) -> Self {
        Self {
            position,
            look_at,
            fov_deg,
            roll_deg: 0.0,
        }
    }
    /// Forward direction (look_at - position, normalized).
    pub fn forward(&self) -> Vec3 {
        (self.look_at - self.position).normalized()
    }
}

#[derive(Clone, Debug)]
pub struct AnimEvent {
    pub time: f32,
    pub name: String,
    pub actor: String,
}
#[derive(Clone, Debug)]
pub struct AudioCue {
    pub time: f32,
    pub clip: String,
    pub volume: f32,
    /// Actor the cue is attached to (spatial audio anchor); empty
    /// = non-spatial/UI.
    pub actor: String,
}
#[derive(Clone, Debug)]
pub struct Subtitle {
    pub start: f32,
    pub end: f32,
    pub speaker: String,
    pub text: String,
}
/// Character animation clip placement on the timeline.
#[derive(Clone, Debug)]
pub struct AnimClipSpan {
    pub actor: String,
    pub clip: usize,
    pub start: f32,
    pub duration: f32,
    pub blend_in: f32,
    pub blend_out: f32,
    /// Playback rate multiplier for the clip inside the span.
    pub rate: f32,
}
impl AnimClipSpan {
    pub fn new(actor: &str, clip: usize, start: f32, duration: f32, blend: f32) -> Self {
        Self {
            actor: actor.to_string(),
            clip,
            start,
            duration,
            blend_in: blend,
            blend_out: blend,
            rate: 1.0,
        }
    }
    /// (local clip time, weight) at sequence time t, if active.
    /// Weight ramps in/out so overlapping spans crossfade.
    pub fn sample(&self, t: f32) -> Option<(f32, f32)> {
        let local = t - self.start;
        if local < 0.0 || local > self.duration {
            return None;
        }
        let w_in = if self.blend_in > 1e-6 {
            smoothstep01(local / self.blend_in)
        } else {
            1.0
        };
        let w_out = if self.blend_out > 1e-6 {
            smoothstep01((self.duration - local) / self.blend_out)
        } else {
            1.0
        };
        Some((local * self.rate, clamp01(w_in.min(w_out))))
    }
}

#[derive(Clone, Debug, Default)]
pub struct Sequence {
    pub duration: f32,
    pub camera: Vec<CameraKey>, // sorted by time (see sort_tracks)
    pub events: Vec<AnimEvent>,
    pub audio: Vec<AudioCue>,
    pub subtitles: Vec<Subtitle>,
    pub anim_spans: Vec<AnimClipSpan>,
    /// Blend durations for seamless entry/exit (seconds).
    pub blend_in: f32,
    pub blend_out: f32,
}

#[derive(Clone, Debug, Default)]
pub struct SequenceFrame {
    pub camera: Option<CameraPose>,
    /// 0 = pure gameplay, 1 = pure cinematic.
    pub cinematic_weight: f32,
    pub subtitle: Option<Subtitle>,
    /// (actor, clip, local_time, weight) active animation spans.
    pub anim: Vec<(String, usize, f32, f32)>,
}

impl Sequence {
    /// Sort every track by time (authoring tools don't guarantee).
    pub fn sort_tracks(&mut self) {
        self.camera.sort_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.events.sort_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.audio.sort_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.subtitles.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.anim_spans.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    /// Authoring problems worth surfacing, not silently playing.
    pub fn validate(&self) -> Vec<String> {
        let mut issues = Vec::new();
        if self.duration <= 0.0 {
            issues.push("duration must be positive".to_string());
        }
        if self.blend_in + self.blend_out > self.duration && self.duration > 0.0 {
            issues.push("blend_in + blend_out exceeds duration (weight never reaches 1)".into());
        }
        for key in &self.camera {
            if key.time < 0.0 || key.time > self.duration {
                issues.push(format!("camera key at {}s outside duration", key.time));
            }
            if !(10.0..=170.0).contains(&key.fov_deg) {
                issues.push(format!("camera fov {}deg implausible", key.fov_deg));
            }
        }
        for sub in &self.subtitles {
            if sub.end <= sub.start {
                issues.push(format!("subtitle '{}' ends before it starts", sub.text));
            }
        }
        for span in &self.anim_spans {
            if span.duration <= 0.0 {
                issues.push(format!("anim span for {} has no duration", span.actor));
            }
            if span.start + span.duration > self.duration {
                issues.push(format!("anim span for {} overruns duration", span.actor));
            }
        }
        issues
    }

    pub fn camera_at(&self, t: f32) -> Option<CameraPose> {
        self.camera_at_counted(t, &mut CinematicCostCounters::default())
    }
    pub fn camera_at_counted(
        &self,
        t: f32,
        counters: &mut CinematicCostCounters,
    ) -> Option<CameraPose> {
        if self.camera.is_empty() {
            return None;
        }
        let pose = |k: &CameraKey| CameraPose {
            position: k.position,
            look_at: k.look_at,
            fov_deg: k.fov_deg,
            roll_deg: k.roll_deg,
        };
        if t <= self.camera[0].time {
            counters.camera_keys_evaluated += 1;
            return Some(pose(&self.camera[0]));
        }
        let last = self.camera[self.camera.len() - 1];
        if t >= last.time {
            counters.camera_keys_evaluated += 1;
            return Some(pose(&last));
        }
        // Binary search for the segment containing t.
        let idx = self.camera.partition_point(|k| k.time <= t);
        let (a, b) = (&self.camera[idx - 1], &self.camera[idx]);
        counters.camera_keys_evaluated += 2;
        let f = a.easing.apply((t - a.time) / (b.time - a.time).max(1e-8));
        Some(CameraPose {
            position: a.position.lerp(b.position, f),
            look_at: a.look_at.lerp(b.look_at, f),
            fov_deg: lerp(a.fov_deg, b.fov_deg, f),
            roll_deg: lerp(a.roll_deg, b.roll_deg, f),
        })
    }

    /// Seamless blend weight: ramps 0->1 over blend_in, holds,
    /// ramps back over blend_out. Gameplay camera/control blend
    /// by this — the no-cut handoff.
    pub fn cinematic_weight(&self, t: f32) -> f32 {
        self.cinematic_weight_scaled(t, 1.0)
    }
    pub fn cinematic_weight_scaled(&self, t: f32, blend_scale: f32) -> f32 {
        if t < 0.0 || t > self.duration {
            return 0.0;
        }
        let blend_in = self.blend_in * blend_scale.max(0.0);
        let blend_out = self.blend_out * blend_scale.max(0.0);
        let in_w = if blend_in > 1e-6 {
            smoothstep01(t / blend_in)
        } else {
            1.0
        };
        let remaining = self.duration - t;
        let out_w = if blend_out > 1e-6 {
            smoothstep01(remaining / blend_out)
        } else {
            1.0
        };
        in_w.min(out_w)
    }

    pub fn subtitle_at(&self, t: f32) -> Option<Subtitle> {
        self.subtitles
            .iter()
            .find(|s| t >= s.start && t < s.end)
            .cloned()
    }

    /// Events/cues in (t_prev, t_now] — fire exactly once when
    /// the playhead crosses them (forward playback).
    pub fn events_between(&self, t_prev: f32, t_now: f32) -> Vec<&AnimEvent> {
        self.events
            .iter()
            .filter(|e| e.time > t_prev && e.time <= t_now)
            .collect()
    }
    pub fn audio_between(&self, t_prev: f32, t_now: f32) -> Vec<&AudioCue> {
        self.audio
            .iter()
            .filter(|a| a.time > t_prev && a.time <= t_now)
            .collect()
    }

    pub fn evaluate(&self, t: f32) -> SequenceFrame {
        self.evaluate_counted(
            t,
            &CinematicConfig::default(),
            &mut CinematicCostCounters::default(),
        )
    }
    pub fn evaluate_counted(
        &self,
        t: f32,
        cfg: &CinematicConfig,
        counters: &mut CinematicCostCounters,
    ) -> SequenceFrame {
        counters.frames_evaluated += 1;
        let mut anim = Vec::new();
        for span in &self.anim_spans {
            counters.anim_spans_evaluated += 1;
            if let Some((local, weight)) = span.sample(t) {
                anim.push((span.actor.clone(), span.clip, local, weight));
            }
        }
        SequenceFrame {
            camera: self.camera_at_counted(t, counters),
            cinematic_weight: self.cinematic_weight_scaled(t, cfg.blend_scale),
            subtitle: if cfg.subtitles_enabled {
                self.subtitle_at(t)
            } else {
                None
            },
            anim,
        }
    }
}

/// Blend gameplay and cinematic cameras by cinematic weight.
/// At 0/1 returns the pure pose — no pop at handoff.
pub fn blend_cameras(gameplay: CameraPose, cinematic: CameraPose, weight: f32) -> CameraPose {
    let w = clamp01(weight);
    CameraPose {
        position: gameplay.position.lerp(cinematic.position, w),
        look_at: gameplay.look_at.lerp(cinematic.look_at, w),
        fov_deg: lerp(gameplay.fov_deg, cinematic.fov_deg, w),
        roll_deg: lerp(gameplay.roll_deg, cinematic.roll_deg, w),
    }
}

/// Stateful player: playhead, speed, looping, pause/seek/skip.
/// Forward crossings fire events/cues once; seeking does not
/// fire skipped events (scrubbing is not playing).
pub struct SequencePlayer {
    pub sequence: Sequence,
    pub time: f32,
    pub playing: bool,
    pub speed: f32,
    pub looping: bool,
    pub counters: CinematicCostCounters,
}

impl SequencePlayer {
    pub fn new(sequence: Sequence) -> Self {
        Self {
            sequence,
            time: 0.0,
            playing: true,
            speed: 1.0,
            looping: false,
            counters: CinematicCostCounters::default(),
        }
    }
    pub fn update(&mut self, dt: f32) -> (SequenceFrame, Vec<AnimEvent>, Vec<AudioCue>) {
        self.update_with_config(dt, &CinematicConfig::default())
    }
    pub fn update_with_config(
        &mut self,
        dt: f32,
        cfg: &CinematicConfig,
    ) -> (SequenceFrame, Vec<AnimEvent>, Vec<AudioCue>) {
        let prev = self.time;
        let mut events = Vec::new();
        let mut audio = Vec::new();
        if self.playing && dt > 0.0 {
            let mut next = self.time + dt * self.speed.max(0.0);
            if next >= self.sequence.duration {
                if self.looping && self.sequence.duration > 0.0 {
                    // Fire up to the end, wrap, fire from the start.
                    events.extend(
                        self.sequence
                            .events_between(prev, self.sequence.duration)
                            .into_iter()
                            .cloned(),
                    );
                    audio.extend(
                        self.sequence
                            .audio_between(prev, self.sequence.duration)
                            .into_iter()
                            .cloned(),
                    );
                    next %= self.sequence.duration;
                    events.extend(
                        self.sequence
                            .events_between(-1e-6, next)
                            .into_iter()
                            .cloned(),
                    );
                    audio.extend(
                        self.sequence
                            .audio_between(-1e-6, next)
                            .into_iter()
                            .cloned(),
                    );
                } else {
                    next = self.sequence.duration;
                    events.extend(
                        self.sequence
                            .events_between(prev, next)
                            .into_iter()
                            .cloned(),
                    );
                    audio.extend(self.sequence.audio_between(prev, next).into_iter().cloned());
                }
            } else {
                events.extend(
                    self.sequence
                        .events_between(prev, next)
                        .into_iter()
                        .cloned(),
                );
                audio.extend(self.sequence.audio_between(prev, next).into_iter().cloned());
            }
            self.time = next;
        }
        self.counters.events_fired += events.len() as u64;
        self.counters.audio_cues_fired += audio.len() as u64;
        let frame = self
            .sequence
            .evaluate_counted(self.time, cfg, &mut self.counters);
        (frame, events, audio)
    }
    pub fn finished(&self) -> bool {
        !self.looping && self.time >= self.sequence.duration
    }
    /// Jump without firing crossed events.
    pub fn seek(&mut self, t: f32) {
        self.time = clamp(t, 0.0, self.sequence.duration);
    }
    /// Player skip: jump to end (weight is 0 there by construction).
    pub fn skip(&mut self) {
        self.time = self.sequence.duration;
    }
    pub fn restart(&mut self) {
        self.time = 0.0;
        self.playing = true;
    }
}

// --------------------------------------------------------------------- facial

/// Standard viseme set (mouth shapes). Phonemes map onto these.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Viseme {
    Rest,
    A,
    E,
    I,
    O,
    U,
    Mbp,
    Fv,
    Th,
    L,
    R,
    S,
    ChSh,
    Wq,
}

impl Viseme {
    pub const ALL: [Viseme; 14] = [
        Viseme::Rest,
        Viseme::A,
        Viseme::E,
        Viseme::I,
        Viseme::O,
        Viseme::U,
        Viseme::Mbp,
        Viseme::Fv,
        Viseme::Th,
        Viseme::L,
        Viseme::R,
        Viseme::S,
        Viseme::ChSh,
        Viseme::Wq,
    ];
    pub fn index(self) -> usize {
        self as usize
    }
    /// Approximate jaw opening this viseme implies (jaw-only LOD).
    pub fn jaw_open(self) -> f32 {
        match self {
            Viseme::Rest | Viseme::Mbp => 0.0,
            Viseme::A => 1.0,
            Viseme::O | Viseme::U | Viseme::Wq => 0.55,
            Viseme::E | Viseme::R | Viseme::ChSh => 0.45,
            Viseme::I | Viseme::Fv | Viseme::Th | Viseme::L | Viseme::S => 0.25,
        }
    }
}

pub fn phoneme_to_viseme(ph: &str) -> Viseme {
    // Strip stress digits (ARPAbet "AA1" etc.) before matching.
    let cleaned: String = ph
        .chars()
        .filter(|c| !c.is_ascii_digit())
        .collect::<String>()
        .to_ascii_uppercase();
    match cleaned.as_str() {
        "AA" | "AE" | "AH" | "AO" | "AW" | "AY" => Viseme::A,
        "EH" | "EY" | "ER" => Viseme::E,
        "IH" | "IY" | "Y" => Viseme::I,
        "OW" | "OY" => Viseme::O,
        "UH" | "UW" => Viseme::U,
        "M" | "B" | "P" => Viseme::Mbp,
        "F" | "V" => Viseme::Fv,
        "TH" | "DH" => Viseme::Th,
        "L" | "N" | "NG" | "D" | "T" => Viseme::L,
        "R" => Viseme::R,
        "S" | "Z" => Viseme::S,
        "CH" | "SH" | "JH" | "ZH" => Viseme::ChSh,
        "W" | "K" | "G" | "HH" => Viseme::Wq,
        _ => Viseme::Rest, // silence / unknown
    }
}

/// Fixed-size viseme weights; sum is kept at 1 (Rest fills the
/// remainder) by the producers below.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisemeWeights(pub [f32; 14]);

impl Default for VisemeWeights {
    fn default() -> Self {
        Self::rest()
    }
}

impl VisemeWeights {
    pub fn rest() -> Self {
        let mut w = [0.0; 14];
        w[Viseme::Rest.index()] = 1.0;
        Self(w)
    }
    pub fn get(&self, v: Viseme) -> f32 {
        self.0[v.index()]
    }
    pub fn set(&mut self, v: Viseme, weight: f32) {
        self.0[v.index()] = weight;
    }
    pub fn sum(&self) -> f32 {
        self.0.iter().sum()
    }
    /// Scale so the sum is 1; Rest absorbs any shortfall.
    pub fn normalized(mut self) -> Self {
        let sum = self.sum();
        if sum > 1.0 {
            for w in &mut self.0 {
                *w /= sum;
            }
        } else if sum < 1.0 {
            self.0[Viseme::Rest.index()] += 1.0 - sum;
        }
        self
    }
    pub fn dominant(&self) -> Viseme {
        Viseme::ALL
            .into_iter()
            .max_by(|a, b| {
                self.get(*a)
                    .partial_cmp(&self.get(*b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(Viseme::Rest)
    }
    /// Single jaw-open weight (jaw-only facial LOD).
    pub fn jaw_open(&self) -> f32 {
        Viseme::ALL
            .into_iter()
            .map(|v| self.get(v) * v.jaw_open())
            .sum::<f32>()
            .clamp(0.0, 1.0)
    }
    pub fn lerp(&self, other: &VisemeWeights, t: f32) -> VisemeWeights {
        let mut out = [0.0; 14];
        for i in 0..14 {
            out[i] = lerp(self.0[i], other.0[i], clamp01(t));
        }
        VisemeWeights(out)
    }
}

/// A timed phoneme from a lip-sync track (authored, TTS, or
/// forced alignment). Tracks are expected sorted by time.
#[derive(Clone, Debug)]
pub struct PhonemeKey {
    pub time: f32,
    pub duration: f32,
    pub phoneme: String,
}
impl PhonemeKey {
    pub fn new(time: f32, duration: f32, phoneme: &str) -> Self {
        Self {
            time,
            duration,
            phoneme: phoneme.to_string(),
        }
    }
    pub fn end(&self) -> f32 {
        self.time + self.duration
    }
}

/// Viseme weights at time t: each phoneme contributes a smooth
/// envelope over its span widened by `coarticulation` on both
/// sides (mouth anticipates and relaxes), summed and normalized
/// so total activation never exceeds 1 (Rest fills remainder).
/// Only keys near t are evaluated (binary search window).
pub fn viseme_weights(
    track: &[PhonemeKey],
    t: f32,
    coarticulation: f32,
    counters: &mut CinematicCostCounters,
) -> VisemeWeights {
    let mut out = VisemeWeights([0.0; 14]);
    // First key that could still reach t, and stop past t.
    let start_idx = track.partition_point(|k| k.end() + coarticulation < t);
    for key in &track[start_idx..] {
        if key.time - coarticulation > t {
            break;
        }
        counters.phoneme_keys_evaluated += 1;
        let start = key.time - coarticulation;
        let end = key.end() + coarticulation;
        let attack = if coarticulation > 1e-6 {
            clamp01((t - start) / coarticulation)
        } else {
            1.0
        };
        let release = if coarticulation > 1e-6 {
            clamp01((end - t) / coarticulation)
        } else {
            1.0
        };
        let env = smoothstep01(attack.min(release));
        let viseme = phoneme_to_viseme(&key.phoneme);
        out.set(viseme, out.get(viseme) + env);
    }
    out.normalized()
}

/// RMS amplitude of a sample buffer (host audio -> lip-sync).
pub fn rms_amplitude(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mean_sq = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
    mean_sq.sqrt()
}

/// Zero-crossing rate 0..1: high for sibilants (S/ChSh), low for
/// vowels — lets amplitude mode pick a mouth shape, not just jaw.
pub fn zero_crossing_rate(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let crossings = samples
        .windows(2)
        .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
        .count();
    crossings as f32 / (samples.len() - 1) as f32
}

/// Amplitude-driven fallback when no phoneme track exists
/// (procedural voice, radio chatter). Honest label: this is
/// jaw/shape flap, not lip-sync — the phoneme track is the real
/// path; amplitude fills gaps only.
#[derive(Clone, Copy, Debug, Default)]
pub struct AmplitudeLipSync {
    pub smoothed: f32,
    pub smoothed_zcr: f32,
}
impl AmplitudeLipSync {
    pub fn update(&mut self, rms: f32, dt: f32, cfg: &CinematicConfig) -> VisemeWeights {
        self.update_with_features(rms, 0.0, dt, cfg)
    }
    pub fn update_with_features(
        &mut self,
        rms: f32,
        zcr: f32,
        dt: f32,
        cfg: &CinematicConfig,
    ) -> VisemeWeights {
        let gated = if rms < cfg.amplitude_gate { 0.0 } else { rms };
        let target = clamp01(gated * 2.5); // speech RMS ~0.1-0.4
        let rate = if target > self.smoothed { 25.0 } else { 12.0 };
        self.smoothed += (target - self.smoothed) * clamp01(rate * dt.max(0.0));
        self.smoothed_zcr += (clamp01(zcr) - self.smoothed_zcr) * clamp01(15.0 * dt.max(0.0));
        // Sibilant energy routes part of the weight to S.
        let sibilant = clamp01((self.smoothed_zcr - 0.25) * 2.0) * self.smoothed;
        let mut out = VisemeWeights([0.0; 14]);
        out.set(Viseme::A, (self.smoothed - sibilant).max(0.0));
        out.set(Viseme::S, sibilant);
        out.normalized()
    }
}

/// Expression = named morph weights (smile, brow_raise, blink…).
/// BTreeMap: deterministic iteration for blending/serialization.
pub type Expression = BTreeMap<String, f32>;

pub fn blend_expressions(a: &Expression, b: &Expression, t: f32) -> Expression {
    let t = clamp01(t);
    let mut out = Expression::new();
    for (k, v) in a {
        out.insert(k.clone(), lerp(*v, b.get(k).copied().unwrap_or(0.0), t));
    }
    for (k, v) in b {
        out.entry(k.clone()).or_insert(lerp(0.0, *v, t));
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerMode {
    /// Lerp toward the layer's morph values by weight.
    Override,
    /// Add layer values * weight on top of the base.
    Additive,
}

#[derive(Clone, Debug)]
pub struct ExpressionLayer {
    pub expression: Expression,
    pub weight: f32,
    pub mode: LayerMode,
}

/// Layer an expression over gameplay facial weights: gameplay
/// (effort grimace) is the base; cinematic/dialogue expression
/// overrides per-morph by weight, so a smile wins over the
/// grimace without zeroing unrelated morphs (blink keeps working).
pub fn layer_expression(base: &Expression, over: &Expression, weight: f32) -> Expression {
    apply_layer(
        base,
        &ExpressionLayer {
            expression: over.clone(),
            weight,
            mode: LayerMode::Override,
        },
    )
}

pub fn apply_layer(base: &Expression, layer: &ExpressionLayer) -> Expression {
    let w = clamp01(layer.weight);
    let mut out = base.clone();
    for (k, v) in &layer.expression {
        let cur = out.get(k).copied().unwrap_or(0.0);
        let next = match layer.mode {
            LayerMode::Override => lerp(cur, *v, w),
            LayerMode::Additive => cur + v * w,
        };
        out.insert(k.clone(), clamp(next, -1.0, 1.0));
    }
    out
}

/// Apply a stack of layers in order (gameplay base first in
/// `base`, then dialogue, then blink/gaze additive layers…),
/// capping morph count to the config budget (largest |weight|
/// morphs survive; counted).
pub fn blend_expression_stack(
    base: &Expression,
    layers: &[ExpressionLayer],
    cfg: &CinematicConfig,
    counters: &mut CinematicCostCounters,
) -> Expression {
    let mut out = base.clone();
    for layer in layers {
        out = apply_layer(&out, layer);
    }
    counters.morphs_blended += out.len() as u64;
    if out.len() > cfg.max_morphs {
        let mut ranked: Vec<(String, f32)> = out.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.abs()
                .partial_cmp(&a.1.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        ranked.truncate(cfg.max_morphs);
        out = ranked.into_iter().collect();
    }
    out
}

/// Combine viseme weights into morph weights via a viseme->morphs
/// map (each viseme drives e.g. jaw_open + lip_round).
pub fn visemes_to_morphs(
    visemes: &VisemeWeights,
    map: &BTreeMap<Viseme, Vec<(String, f32)>>,
    counters: &mut CinematicCostCounters,
) -> Expression {
    let mut out = Expression::new();
    for viseme in Viseme::ALL {
        let w = visemes.get(viseme);
        if w <= 1e-4 {
            continue;
        }
        if let Some(morphs) = map.get(&viseme) {
            for (name, strength) in morphs {
                *out.entry(name.clone()).or_insert(0.0) += w * strength;
                counters.morphs_blended += 1;
            }
        }
    }
    for v in out.values_mut() {
        *v = clamp(*v, -1.0, 1.0);
    }
    out
}

/// Default viseme->morph map for a standard morph set; games
/// with custom rigs supply their own.
pub fn default_viseme_morph_map() -> BTreeMap<Viseme, Vec<(String, f32)>> {
    let mut map = BTreeMap::new();
    let mut add = |v: Viseme, morphs: &[(&str, f32)]| {
        map.insert(
            v,
            morphs
                .iter()
                .map(|(n, s)| (n.to_string(), *s))
                .collect::<Vec<_>>(),
        );
    };
    add(Viseme::A, &[("jaw_open", 0.9)]);
    add(Viseme::E, &[("jaw_open", 0.4), ("lip_wide", 0.6)]);
    add(Viseme::I, &[("jaw_open", 0.25), ("lip_wide", 0.8)]);
    add(Viseme::O, &[("jaw_open", 0.55), ("lip_round", 1.0)]);
    add(Viseme::U, &[("jaw_open", 0.35), ("lip_round", 0.9)]);
    add(Viseme::Mbp, &[("lip_press", 1.0)]);
    add(Viseme::Fv, &[("lip_bite", 0.8), ("jaw_open", 0.15)]);
    add(Viseme::Th, &[("tongue_out", 0.7), ("jaw_open", 0.25)]);
    add(Viseme::L, &[("jaw_open", 0.3), ("tongue_up", 0.6)]);
    add(Viseme::R, &[("jaw_open", 0.4), ("lip_round", 0.4)]);
    add(Viseme::S, &[("jaw_open", 0.15), ("lip_wide", 0.4)]);
    add(Viseme::ChSh, &[("jaw_open", 0.35), ("lip_round", 0.5)]);
    add(Viseme::Wq, &[("lip_round", 0.8), ("jaw_open", 0.2)]);
    map
}

/// Procedural blink: weight 0..1, ~0.15 s blink, fast close /
/// slower open. Deterministic given phase.
pub fn blink_weight(time: f32, period: f32, phase: f32) -> f32 {
    if period <= 0.0 {
        return 0.0;
    }
    let t = (time + phase).rem_euclid(period);
    if t > 0.15 {
        return 0.0;
    }
    if t < 0.05 {
        t / 0.05
    } else {
        1.0 - (t - 0.05) / 0.10
    }
}

/// Rate-limited, LOD-aware facial evaluator for one actor: call
/// every frame with camera distance; it evaluates phoneme
/// lip-sync (or amplitude fallback) at the configured rate and
/// holds the last weights between evaluations.
#[derive(Clone, Debug)]
pub struct FacialRig {
    pub weights: VisemeWeights,
    pub expression: Expression,
    amplitude: AmplitudeLipSync,
    since_eval: f32,
}

impl Default for FacialRig {
    fn default() -> Self {
        Self::new()
    }
}

impl FacialRig {
    pub fn new() -> Self {
        Self {
            weights: VisemeWeights::rest(),
            expression: Expression::new(),
            amplitude: AmplitudeLipSync::default(),
            since_eval: f32::INFINITY,
        }
    }
    /// Evaluate at sequence time `t`. `track` empty + `rms`
    /// present = amplitude fallback. Returns the LOD used.
    pub fn update(
        &mut self,
        dt: f32,
        t: f32,
        track: &[PhonemeKey],
        rms: Option<f32>,
        camera_distance: f32,
        cfg: &CinematicConfig,
        counters: &mut CinematicCostCounters,
    ) -> FacialLod {
        let lod = cfg.facial_lod(camera_distance);
        if lod == FacialLod::Off {
            counters.facial_skipped_lod += 1;
            self.weights = VisemeWeights::rest();
            return lod;
        }
        self.since_eval += dt.max(0.0);
        if cfg.facial_update_hz > 0.0 && self.since_eval < 1.0 / cfg.facial_update_hz {
            counters.facial_skipped_rate += 1;
            return lod;
        }
        self.since_eval = 0.0;
        counters.facial_evaluations += 1;
        self.weights = if !track.is_empty() {
            viseme_weights(track, t, cfg.coarticulation, counters)
        } else if let Some(rms) = rms {
            self.amplitude.update(rms, dt.max(1.0 / 60.0), cfg)
        } else {
            VisemeWeights::rest()
        };
        if lod == FacialLod::JawOnly {
            let jaw = self.weights.jaw_open();
            let mut collapsed = VisemeWeights([0.0; 14]);
            collapsed.set(Viseme::A, jaw);
            self.weights = collapsed.normalized();
        }
        lod
    }
    /// Final morphs: viseme morphs layered under expression.
    pub fn morphs(
        &self,
        map: &BTreeMap<Viseme, Vec<(String, f32)>>,
        cfg: &CinematicConfig,
        counters: &mut CinematicCostCounters,
    ) -> Expression {
        let base = visemes_to_morphs(&self.weights, map, counters);
        blend_expression_stack(
            &base,
            &[ExpressionLayer {
                expression: self.expression.clone(),
                weight: 1.0,
                mode: LayerMode::Override,
            }],
            cfg,
            counters,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo() -> Sequence {
        Sequence {
            duration: 10.0,
            blend_in: 2.0,
            blend_out: 2.0,
            camera: vec![
                CameraKey {
                    time: 0.0,
                    position: Vec3::new(0.0, 2.0, -5.0),
                    look_at: Vec3::ZERO,
                    fov_deg: 60.0,
                    roll_deg: 0.0,
                    easing: Easing::Smooth,
                },
                CameraKey {
                    time: 5.0,
                    position: Vec3::new(3.0, 2.0, -5.0),
                    look_at: Vec3::new(0.0, 1.0, 0.0),
                    fov_deg: 45.0,
                    roll_deg: 4.0,
                    easing: Easing::Linear,
                },
                CameraKey {
                    time: 10.0,
                    position: Vec3::new(3.0, 2.0, 5.0),
                    look_at: Vec3::ZERO,
                    fov_deg: 60.0,
                    roll_deg: 0.0,
                    easing: Easing::Linear,
                },
            ],
            events: vec![AnimEvent {
                time: 3.0,
                name: "door_open".into(),
                actor: "door".into(),
            }],
            audio: vec![AudioCue {
                time: 3.0,
                clip: "sting".into(),
                volume: 0.8,
                actor: String::new(),
            }],
            subtitles: vec![Subtitle {
                start: 1.0,
                end: 3.5,
                speaker: "Hero".into(),
                text: "We go now.".into(),
            }],
            anim_spans: vec![AnimClipSpan::new("hero", 7, 1.0, 4.0, 0.5)],
        }
    }

    #[test]
    fn camera_interpolation_easing_roll() {
        let s = demo();
        let mid = s.camera_at(2.5).unwrap(); // smoothstep(0.5)=0.5
        assert!((mid.position.x - 1.5).abs() < 1e-5);
        assert!((mid.fov_deg - 52.5).abs() < 1e-5);
        assert!((mid.roll_deg - 2.0).abs() < 1e-5);
        assert_eq!(s.camera_at(-1.0).unwrap().position.x, 0.0);
        assert_eq!(s.camera_at(99.0).unwrap().position.z, 5.0);
        assert!(mid.forward().length() > 0.99);
        assert!((Easing::EaseIn.apply(0.5) - 0.25).abs() < 1e-6);
        assert!((Easing::EaseOut.apply(0.5) - 0.75).abs() < 1e-6);
        assert!((Easing::EaseInOut.apply(0.5) - 0.5).abs() < 1e-6);
        assert!(Sequence::default().camera_at(0.0).is_none());
    }

    #[test]
    fn seamless_weight_ramps() {
        let s = demo();
        assert_eq!(s.cinematic_weight(0.0), 0.0);
        assert!((s.cinematic_weight(1.0) - 0.5).abs() < 1e-6);
        assert_eq!(s.cinematic_weight(5.0), 1.0);
        assert!((s.cinematic_weight(9.0) - 0.5).abs() < 1e-6);
        assert_eq!(s.cinematic_weight(10.0), 0.0);
        assert_eq!(s.cinematic_weight(11.0), 0.0);
        // Shorter blends reach full weight sooner.
        assert!(s.cinematic_weight_scaled(1.0, 0.5) > 0.99);
    }

    #[test]
    fn evaluate_frame_subtitle_anim_weights() {
        let s = demo();
        let f = s.evaluate(2.0);
        assert_eq!(f.subtitle.unwrap().text, "We go now.");
        assert_eq!(f.anim.len(), 1);
        assert_eq!(f.anim[0].1, 7);
        assert!((f.anim[0].2 - 1.0).abs() < 1e-6);
        assert!(
            (f.anim[0].3 - 1.0).abs() < 1e-6,
            "past blend-in, full weight"
        );
        // Blend-in ramp at span start.
        let early = s.evaluate(1.25);
        assert!(early.anim[0].3 > 0.0 && early.anim[0].3 < 1.0);
        assert!(s.evaluate(6.0).subtitle.is_none());
        assert!(s.evaluate(6.0).anim.is_empty());
        // Subtitles can be disabled by config.
        let cfg = CinematicConfig {
            subtitles_enabled: false,
            ..CinematicConfig::default()
        };
        let mut counters = CinematicCostCounters::default();
        assert!(s
            .evaluate_counted(2.0, &cfg, &mut counters)
            .subtitle
            .is_none());
        assert!(counters.frames_evaluated == 1 && counters.work_units() > 0);
    }

    #[test]
    fn player_fires_events_once_and_finishes() {
        let mut p = SequencePlayer::new(demo());
        let mut fired = 0;
        for _ in 0..100 {
            let (_, ev, au) = p.update(0.1);
            fired += ev.len();
            if !ev.is_empty() {
                assert_eq!(au.len(), 1);
            }
        }
        assert_eq!(fired, 1);
        assert!(p.finished());
        assert_eq!(p.counters.events_fired, 1);
        assert_eq!(p.counters.audio_cues_fired, 1);
    }

    #[test]
    fn player_seek_skip_pause_loop_speed() {
        let mut p = SequencePlayer::new(demo());
        p.seek(5.0); // scrub past the 3s event: must not fire
        let (_, ev, _) = p.update(0.1);
        assert!(ev.is_empty());
        p.playing = false;
        let t = p.time;
        p.update(1.0);
        assert_eq!(p.time, t, "paused playhead holds");
        p.playing = true;
        p.speed = 2.0;
        p.update(0.5);
        assert!((p.time - (t + 1.0)).abs() < 1e-5);
        p.skip();
        assert!(p.finished());
        // Looping wraps and refires.
        let mut p = SequencePlayer::new(demo());
        p.looping = true;
        p.seek(9.9);
        let (_, ev, _) = p.update(3.2); // wraps to 3.1, crosses event
        assert_eq!(ev.len(), 1);
        assert!(!p.finished());
        assert!(p.time < 10.0);
    }

    #[test]
    fn blend_cameras_endpoints() {
        let g = CameraPose::new(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), 70.0);
        let c = CameraPose::new(Vec3::new(2.0, 0.0, 0.0), Vec3::ZERO, 40.0);
        assert_eq!(blend_cameras(g, c, 0.0), g);
        assert_eq!(blend_cameras(g, c, 1.0), c);
        assert!((blend_cameras(g, c, 0.5).position.x - 1.0).abs() < 1e-6);
        assert_eq!(blend_cameras(g, c, 5.0), c, "weight clamped");
    }

    #[test]
    fn sequence_sort_and_validate() {
        let mut s = demo();
        s.camera.reverse();
        s.sort_tracks();
        assert_eq!(s.camera[0].time, 0.0);
        assert!(s.validate().is_empty(), "{:?}", s.validate());
        let mut bad = demo();
        bad.blend_in = 8.0;
        bad.blend_out = 8.0;
        bad.subtitles[0].end = 0.5;
        assert!(bad.validate().len() >= 2);
    }

    #[test]
    fn phoneme_mapping_with_stress_digits() {
        assert_eq!(phoneme_to_viseme("M"), Viseme::Mbp);
        assert_eq!(phoneme_to_viseme("aa1"), Viseme::A);
        assert_eq!(phoneme_to_viseme("OW0"), Viseme::O);
        assert_eq!(phoneme_to_viseme("SIL"), Viseme::Rest);
        assert_eq!(phoneme_to_viseme(""), Viseme::Rest);
    }

    #[test]
    fn viseme_track_envelope_rest_and_window() {
        let mut counters = CinematicCostCounters::default();
        let track = vec![
            PhonemeKey::new(0.0, 0.2, "M"),
            PhonemeKey::new(0.2, 0.2, "AA"),
            PhonemeKey::new(10.0, 0.2, "OW"),
        ];
        let w = viseme_weights(&track, 0.1, 0.05, &mut counters);
        assert!(w.get(Viseme::Mbp) > 0.9, "{w:?}");
        assert_eq!(w.dominant(), Viseme::Mbp);
        let w = viseme_weights(&track, 0.2, 0.05, &mut counters);
        assert!(
            w.get(Viseme::Mbp) > 0.0 && w.get(Viseme::A) > 0.0,
            "coarticulation overlap"
        );
        assert!((w.sum() - 1.0).abs() < 1e-4);
        let w = viseme_weights(&track, 5.0, 0.05, &mut counters);
        assert!((w.get(Viseme::Rest) - 1.0).abs() < 1e-6);
        // Windowed evaluation: far keys are not scanned.
        assert!(counters.phoneme_keys_evaluated <= 4);
        assert!(w.jaw_open() < 0.01);
    }

    #[test]
    fn amplitude_lipsync_gate_smoothing_sibilant() {
        let cfg = CinematicConfig::default();
        let mut ls = AmplitudeLipSync::default();
        let w = ls.update(0.0, 0.016, &cfg);
        assert!(w.get(Viseme::A) < 0.01);
        // Below the noise gate stays silent.
        let w = ls.update(0.005, 0.016, &cfg);
        assert!(w.get(Viseme::A) < 0.01);
        for _ in 0..30 {
            ls.update(0.4, 0.016, &cfg);
        }
        assert!(ls.smoothed > 0.9);
        for _ in 0..60 {
            ls.update(0.0, 0.016, &cfg);
        }
        assert!(ls.smoothed < 0.05);
        // High zero-crossing routes weight to S.
        let mut ls = AmplitudeLipSync::default();
        let mut w = VisemeWeights::rest();
        for _ in 0..30 {
            w = ls.update_with_features(0.4, 0.6, 0.016, &cfg);
        }
        assert!(w.get(Viseme::S) > 0.2, "{w:?}");
        assert!((rms_amplitude(&[1.0, -1.0, 1.0, -1.0]) - 1.0).abs() < 1e-6);
        assert_eq!(rms_amplitude(&[]), 0.0);
        assert!(zero_crossing_rate(&[1.0, -1.0, 1.0, -1.0]) > 0.99);
        assert_eq!(zero_crossing_rate(&[0.5, 0.5, 0.5]), 0.0);
    }

    #[test]
    fn expression_blend_layer_and_stack() {
        let mut smile = Expression::new();
        smile.insert("smile".into(), 1.0);
        let mut grimace = Expression::new();
        grimace.insert("smile".into(), 0.0);
        grimace.insert("blink".into(), 0.8);
        let half = blend_expressions(&smile, &grimace, 0.5);
        assert!((half["smile"] - 0.5).abs() < 1e-6);
        assert!((half["blink"] - 0.4).abs() < 1e-6);
        let layered = layer_expression(&grimace, &smile, 1.0);
        assert!((layered["smile"] - 1.0).abs() < 1e-6);
        assert!(
            (layered["blink"] - 0.8).abs() < 1e-6,
            "unrelated morphs survive"
        );

        // Additive layer + morph budget cap.
        let cfg = CinematicConfig {
            max_morphs: 2,
            ..CinematicConfig::default()
        };
        let mut counters = CinematicCostCounters::default();
        let mut extra = Expression::new();
        extra.insert("brow".into(), 0.3);
        extra.insert("jaw".into(), 0.9);
        let out = blend_expression_stack(
            &grimace,
            &[ExpressionLayer {
                expression: extra,
                weight: 1.0,
                mode: LayerMode::Additive,
            }],
            &cfg,
            &mut counters,
        );
        assert_eq!(out.len(), 2, "budget keeps largest morphs");
        assert!(out.contains_key("jaw"));
        assert!(counters.morphs_blended > 0);
    }

    #[test]
    fn visemes_to_morphs_default_map_and_blink() {
        let mut counters = CinematicCostCounters::default();
        let map = default_viseme_morph_map();
        let mut vis = VisemeWeights([0.0; 14]);
        vis.set(Viseme::A, 0.5);
        vis.set(Viseme::O, 0.5);
        let m = visemes_to_morphs(&vis, &map, &mut counters);
        assert!((m["jaw_open"] - (0.5 * 0.9 + 0.5 * 0.55)).abs() < 1e-6);
        assert!((m["lip_round"] - 0.5).abs() < 1e-6);
        assert_eq!(blink_weight(1.0, 4.0, 0.0), 0.0);
        assert!((blink_weight(0.05, 4.0, 0.0) - 1.0).abs() < 1e-6);
        assert_eq!(blink_weight(0.0, 0.0, 0.0), 0.0);
    }

    #[test]
    fn facial_rig_lod_rate_and_jaw_only() {
        let cfg = CinematicConfig::for_tier(0); // 15 Hz, jaw>8m, off>25m
        let mut counters = CinematicCostCounters::default();
        let track = vec![PhonemeKey::new(0.0, 1.0, "AA")];
        let mut rig = FacialRig::new();
        assert_eq!(
            rig.update(0.016, 0.5, &track, None, 3.0, &cfg, &mut counters),
            FacialLod::Full
        );
        assert!(rig.weights.get(Viseme::A) > 0.9);
        // Rate cap: immediate next frame is skipped, weights held.
        rig.update(0.001, 0.5, &track, None, 3.0, &cfg, &mut counters);
        assert_eq!(counters.facial_skipped_rate, 1);
        // Jaw-only distance collapses to A/rest.
        rig.update(0.1, 0.5, &track, None, 12.0, &cfg, &mut counters);
        assert!(rig.weights.get(Viseme::A) > 0.9);
        assert!((rig.weights.sum() - 1.0).abs() < 1e-4);
        // Off distance: rest, counted.
        assert_eq!(
            rig.update(0.1, 0.5, &track, None, 100.0, &cfg, &mut counters),
            FacialLod::Off
        );
        assert_eq!(rig.weights.dominant(), Viseme::Rest);
        assert_eq!(counters.facial_skipped_lod, 1);
        // Morphs combine visemes + expression.
        rig.expression.insert("smile".into(), 0.7);
        let morphs = rig.morphs(&default_viseme_morph_map(), &cfg, &mut counters);
        assert!((morphs["smile"] - 0.7).abs() < 1e-6);
    }

    #[test]
    fn config_tiers_and_pressure() {
        let low = CinematicConfig::for_tier(0);
        let high = CinematicConfig::for_tier(2);
        assert!(low.max_morphs < high.max_morphs);
        assert!(low.facial_off_distance < high.facial_off_distance);
        assert_eq!(high.facial_lod(1.0), FacialLod::Full);
        assert_eq!(high.facial_lod(50.0), FacialLod::JawOnly);
        assert_eq!(high.facial_lod(500.0), FacialLod::Off);
        let mut pressured = high;
        pressured.apply_pressure(1.0);
        assert!(pressured.facial_update_hz > 0.0, "unlimited becomes capped");
        assert!(pressured.max_morphs < high.max_morphs);
        assert!(pressured.jaw_only_distance < high.jaw_only_distance);
    }

    #[test]
    fn viseme_weights_normalize_and_lerp() {
        let mut w = VisemeWeights([0.0; 14]);
        w.set(Viseme::A, 2.0);
        w.set(Viseme::O, 2.0);
        let w = w.normalized();
        assert!((w.sum() - 1.0).abs() < 1e-6);
        assert!((w.get(Viseme::A) - 0.5).abs() < 1e-6);
        let mid = VisemeWeights::rest().lerp(&w, 0.5);
        assert!((mid.get(Viseme::Rest) - 0.5).abs() < 1e-6);
        assert!(w.jaw_open() > 0.5);
    }
}

// ------------------------------------------------- facial mocap (Wave A)
// Landmark/BVH performance capture feeding the Expression stack
// above: semantic_weights (geometric extractor, neutral-calibrated)
// and the bounded blendshape solver produce named morph weights
// that layer over gameplay facial state via layer_expression.
// Landmarks are caller-supplied (camera tracker / BVH face joints);
// no ML detection is claimed. BVH body mocap parses via
// facial_mocap::parse_bvh beside the FBX/USDA importers.

/// Convert mocap semantic weights into a cinematic Expression.
pub fn expression_from_landmarks(
    landmarks: &crate::facial_mocap::Landmarks,
    neutral: &crate::facial_mocap::Landmarks,
    cost: &mut crate::tier_cost::FrameCost,
) -> Expression {
    crate::facial_mocap::semantic_weights(landmarks, neutral, cost)
        .into_iter()
        .collect()
}

/// Solve blendshape weights for a target vertex/landmark delta and
/// name them into an Expression (weights clamped 0..=1 by solver).
pub fn expression_from_solve(
    shape_names: &[String],
    basis: &[Vec<f32>],
    target: &[f32],
    engine_tier: u8,
    cost: &mut crate::tier_cost::FrameCost,
) -> Result<(Expression, f32), String> {
    let config = crate::facial_mocap::MocapConfig::for_tier(
        crate::tier_cost::Tier::from_engine_tier(engine_tier),
    );
    let (weights, residual) =
        crate::facial_mocap::solve_blendshapes(basis, target, &config, cost)?;
    let mut expression = Expression::new();
    for (name, weight) in shape_names.iter().zip(weights.iter()) {
        if *weight > 0.001 {
            expression.insert(name.clone(), *weight);
        }
    }
    Ok((expression, residual))
}

#[cfg(test)]
mod wave_a_facial_tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn mocap_expression_layers_over_gameplay() {
        // Neutral vs mouth-open landmarks: jaw weight must rise and
        // layer over a gameplay grimace without zeroing blink.
        let mut neutral: crate::facial_mocap::Landmarks = HashMap::new();
        for (name, xy) in [
            ("eye_l", [40.0, 50.0]), ("eye_r", [60.0, 50.0]),
            ("eye_l_top", [40.0, 47.0]), ("eye_l_bottom", [40.0, 53.0]),
            ("eye_r_top", [60.0, 47.0]), ("eye_r_bottom", [60.0, 53.0]),
            ("brow_l", [40.0, 40.0]), ("brow_r", [60.0, 40.0]),
            ("mouth_l", [42.0, 75.0]), ("mouth_r", [58.0, 75.0]),
            ("mouth_top", [50.0, 74.0]), ("mouth_bottom", [50.0, 76.0]),
        ] {
            neutral.insert(name.into(), xy);
        }
        let mut open = neutral.clone();
        open.insert("mouth_bottom".into(), [50.0, 84.0]);
        let mut cost = crate::tier_cost::FrameCost::new();
        let mocap = expression_from_landmarks(&open, &neutral, &mut cost);
        let mut gameplay = Expression::new();
        gameplay.insert("blink".into(), 0.8);
        let layered = layer_expression(&gameplay, &mocap, 1.0);
        assert_eq!(layered.get("blink"), Some(&0.8));
        assert!(
            layered.values().any(|v| *v > 0.05),
            "mouth-open mocap must produce a nonzero morph: {layered:?}"
        );
    }
}
