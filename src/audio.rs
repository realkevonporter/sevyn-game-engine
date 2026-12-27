//! Procedural audio (slice 3, 2026-12-25): the engine synth.
//!
//! Every sound is synthesized from oscillators + filtered noise
//! at render time — no audio assets in the engine, no samples
//! borrowed from anywhere. The same recipes are mirrored in
//! ts/engine.ts (identical constants), and the SevynOS Runner
//! bundle carries WAVs generated from this module
//! (examples/gen_sounds.rs) because audiod — the existing SevynOS
//! audio path — plays files, and apps have no file-write API to
//! synthesize into at runtime. Synthesis is deterministic: the
//! same sound renders byte-identical PCM every time, which the
//! tests pin down.
//!
//! Honest states: `GameAudio` carries volume, mute, and an
//! availability error. When the platform reports no audio path,
//! `plan` returns that error instead of pretending to play.

/// Mono sample rate for every synthesized sound. 22.05 kHz is
/// plenty for chiptune SFX and halves the bundle size vs 44.1.
pub const SAMPLE_RATE: u32 = 22050;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sound {
    Coin,
    Jump,
    Slide,
    Land,
    Crash,
    Ui,
    Start,
    /// 8-second chiptune loop, seamless by construction (every
    /// note envelope ends inside the loop grid).
    Loop,
    // --- Sevyn Underground (2026-12-26): vehicle + race audio.
    // Engine bands are seamless loops (integer fundamental cycles
    // per file) the game crossfades by RPM band because audiod
    // plays files and cannot pitch-shift; labeled as bands, not
    // a continuous pitch model.
    EngineIdle,
    EngineLow,
    EngineMid,
    EngineHigh,
    Nitro,
    Skid,
    Checkpoint,
    Countdown,
    CountdownGo,
    Finish,
    Horn,
    Cash,
    /// 16-second original night-drive music loop (synth bass,
    /// pad, arp, kick/hat) — composed here, no borrowed melody.
    NightLoop,
}

impl Sound {
    pub fn name(&self) -> &'static str {
        match self {
            Sound::Coin => "coin",
            Sound::Jump => "jump",
            Sound::Slide => "slide",
            Sound::Land => "land",
            Sound::Crash => "crash",
            Sound::Ui => "ui",
            Sound::Start => "start",
            Sound::Loop => "loop",
            Sound::EngineIdle => "engine-idle",
            Sound::EngineLow => "engine-low",
            Sound::EngineMid => "engine-mid",
            Sound::EngineHigh => "engine-high",
            Sound::Nitro => "nitro",
            Sound::Skid => "skid",
            Sound::Checkpoint => "checkpoint",
            Sound::Countdown => "countdown",
            Sound::CountdownGo => "countdown-go",
            Sound::Finish => "finish",
            Sound::Horn => "horn",
            Sound::Cash => "cash",
            Sound::NightLoop => "night-loop",
        }
    }

    pub fn file_name(&self) -> &'static str {
        match self {
            Sound::Coin => "coin.wav",
            Sound::Jump => "jump.wav",
            Sound::Slide => "slide.wav",
            Sound::Land => "land.wav",
            Sound::Crash => "crash.wav",
            Sound::Ui => "ui.wav",
            Sound::Start => "start.wav",
            Sound::Loop => "loop.wav",
            Sound::EngineIdle => "engine-idle.wav",
            Sound::EngineLow => "engine-low.wav",
            Sound::EngineMid => "engine-mid.wav",
            Sound::EngineHigh => "engine-high.wav",
            Sound::Nitro => "nitro.wav",
            Sound::Skid => "skid.wav",
            Sound::Checkpoint => "checkpoint.wav",
            Sound::Countdown => "countdown.wav",
            Sound::CountdownGo => "countdown-go.wav",
            Sound::Finish => "finish.wav",
            Sound::Horn => "horn.wav",
            Sound::Cash => "cash.wav",
            Sound::NightLoop => "night-loop.wav",
        }
    }

    pub fn duration_seconds(&self) -> f32 {
        match self {
            Sound::Coin => 0.28,
            Sound::Jump => 0.22,
            Sound::Slide => 0.30,
            Sound::Land => 0.18,
            Sound::Crash => 0.55,
            Sound::Ui => 0.09,
            Sound::Start => 0.45,
            Sound::Loop => 8.0,
            Sound::EngineIdle => 1.2,
            Sound::EngineLow => 1.0,
            Sound::EngineMid => 1.0,
            Sound::EngineHigh => 1.0,
            Sound::Nitro => 0.9,
            Sound::Skid => 0.7,
            Sound::Checkpoint => 0.35,
            Sound::Countdown => 0.18,
            Sound::CountdownGo => 0.5,
            Sound::Finish => 1.2,
            Sound::Horn => 0.5,
            Sound::Cash => 0.4,
            Sound::NightLoop => 16.0,
        }
    }

    pub fn all() -> [Sound; 21] {
        [
            Sound::Coin,
            Sound::Jump,
            Sound::Slide,
            Sound::Land,
            Sound::Crash,
            Sound::Ui,
            Sound::Start,
            Sound::Loop,
            Sound::EngineIdle,
            Sound::EngineLow,
            Sound::EngineMid,
            Sound::EngineHigh,
            Sound::Nitro,
            Sound::Skid,
            Sound::Checkpoint,
            Sound::Countdown,
            Sound::CountdownGo,
            Sound::Finish,
            Sound::Horn,
            Sound::Cash,
            Sound::NightLoop,
        ]
    }

    /// Seamless-loop sounds (wrap click-free with the 5 ms fade).
    pub fn is_loop(&self) -> bool {
        matches!(
            self,
            Sound::Loop
                | Sound::EngineIdle
                | Sound::EngineLow
                | Sound::EngineMid
                | Sound::EngineHigh
                | Sound::NightLoop
        )
    }
}

/// Deterministic noise source (same LCG family as the sim RNG).
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 = (self.0.wrapping_mul(1103515245).wrapping_add(12345)) & 0x7fff_ffff;
        self.0 as f32 / 0x3fff_ffff as f32 - 1.0
    }
}

fn sine(phase: f32) -> f32 {
    (phase * std::f32::consts::TAU).sin()
}

fn square(phase: f32) -> f32 {
    if phase.fract() < 0.5 {
        1.0
    } else {
        -1.0
    }
}

fn triangle(phase: f32) -> f32 {
    2.0 * (2.0 * (phase - (phase + 0.5).floor())).abs() - 1.0
}

/// Exponential decay envelope: 1 at t=0, ~0 at t=duration.
fn decay(t: f32, duration: f32) -> f32 {
    (-4.0 * t / duration).exp()
}

/// Render one sound to mono PCM in [-1, 1] at `volume` (0..1,
/// clamped). Pure and deterministic.
pub fn render_pcm(sound: Sound, volume: f32) -> Vec<f32> {
    let volume = volume.clamp(0.0, 1.0);
    let duration = sound.duration_seconds();
    let count = (duration * SAMPLE_RATE as f32).round() as usize;
    let mut out = vec![0.0f32; count];
    let mut noise = Noise(0x5eed);
    // One-pole lowpass state for the noise-based sounds.
    let mut lp = 0.0f32;
    for (i, sample) in out.iter_mut().enumerate() {
        let t = i as f32 / SAMPLE_RATE as f32;
        let v = match sound {
            Sound::Coin => {
                // Two-note chime (B5 -> E6), the classic pickup.
                if t < 0.09 {
                    sine(987.77 * t) * decay(t, 0.09) * 0.55
                } else {
                    let t2 = t - 0.09;
                    sine(1318.51 * t2) * decay(t2, duration - 0.09) * 0.55
                }
            }
            Sound::Jump => {
                // Rising sweep 300 -> 720 Hz.
                let f = 300.0 + 420.0 * (t / duration);
                sine(f * t) * decay(t, duration) * 0.5
            }
            Sound::Slide => {
                // Filtered noise whoosh, cutoff falls with time.
                let n = noise.next();
                let alpha = 0.35 * (1.0 - t / duration) + 0.04;
                lp += alpha * (n - lp);
                lp * (t / duration * std::f32::consts::PI).sin() * 0.9
            }
            Sound::Land => {
                // Soft thump: 85 Hz body + a breath of noise.
                let n = noise.next();
                lp += 0.18 * (n - lp);
                (sine(85.0 * t) * 0.8 + lp * 0.35) * decay(t, duration)
            }
            Sound::Crash => {
                // Noise burst over a descending saw growl.
                let n = noise.next();
                lp += 0.5 * (n - lp);
                let f = 220.0 - 160.0 * (t / duration);
                (lp * 0.85 + square(f * t) * 0.22) * decay(t, duration)
            }
            Sound::Ui => sine(659.25 * t) * decay(t, duration) * 0.45,
            Sound::Start => {
                // Quick arpeggio up (C5 E5 G5 C6).
                let notes = [523.25f32, 659.25, 783.99, 1046.5];
                let step = duration / 4.0;
                let idx = ((t / step) as usize).min(3);
                let t2 = t - idx as f32 * step;
                triangle(notes[idx] * t2) * decay(t2, step * 1.6) * 0.55
            }
            Sound::Loop => loop_sample(t, &mut noise, &mut lp),
            Sound::EngineIdle => engine_sample(t, 55.0, 0.35),
            Sound::EngineLow => engine_sample(t, 90.0, 0.5),
            Sound::EngineMid => engine_sample(t, 140.0, 0.68),
            Sound::EngineHigh => engine_sample(t, 210.0, 0.85),
            Sound::Nitro => {
                // Rising filtered-noise whoosh + sub thump.
                let n = noise.next();
                let alpha = 0.08 + 0.5 * (t / duration);
                lp += alpha * (n - lp);
                let env = (t / duration * std::f32::consts::PI).sin();
                (lp * 0.95 + sine(48.0 * t) * decay(t, duration) * 0.5) * env
            }
            Sound::Skid => {
                // Band-ish tire squeal: highpassed noise + a
                // wavering 900 Hz partial.
                let n = noise.next();
                lp += 0.22 * (n - lp);
                let hp = n - lp;
                let wobble = 880.0 + 140.0 * sine(6.0 * t);
                (hp * 0.55 + sine(wobble * t) * 0.16) * (t / duration * std::f32::consts::PI).sin()
            }
            Sound::Checkpoint => {
                // Bright two-tone confirm (E6 -> A6).
                if t < 0.12 {
                    sine(1318.51 * t) * decay(t, 0.12) * 0.5
                } else {
                    let t2 = t - 0.12;
                    sine(1760.0 * t2) * decay(t2, duration - 0.12) * 0.5
                }
            }
            Sound::Countdown => square(440.0 * t) * decay(t, duration) * 0.32,
            Sound::CountdownGo => {
                (square(880.0 * t) * 0.3 + sine(880.0 * t) * 0.35) * decay(t, duration)
            }
            Sound::Finish => {
                // Original four-note fanfare (D5 F#5 A5 D6).
                let notes = [587.33f32, 739.99, 880.0, 1174.66];
                let step = duration / 4.0;
                let idx = ((t / step) as usize).min(3);
                let t2 = t - idx as f32 * step;
                (triangle(notes[idx] * t2) * 0.5 + sine(notes[idx] * 2.0 * t2) * 0.18)
                    * decay(t2, step * 1.8)
            }
            Sound::Horn => {
                // Dual-tone horn (370 + 466 Hz), steady then decay.
                let env = if t < duration * 0.7 {
                    (t / 0.02).min(1.0)
                } else {
                    decay(t - duration * 0.7, duration * 0.3)
                };
                (square(370.0 * t) * 0.2 + square(466.16 * t) * 0.2) * env
            }
            Sound::Cash => {
                // Coin-stack arpeggio (G6 B6 D7 G7), very short.
                let notes = [1567.98f32, 1975.53, 2349.32, 3135.96];
                let step = duration / 4.0;
                let idx = ((t / step) as usize).min(3);
                let t2 = t - idx as f32 * step;
                sine(notes[idx] * t2) * decay(t2, step * 1.7) * 0.48
            }
            Sound::NightLoop => night_loop_sample(t, &mut noise, &mut lp),
        };
        // The loop fades 5 ms at both ends so the wrap is
        // click-free even where a note envelope is mid-decay.
        let v = if sound.is_loop() {
            let fade = (t / 0.005).min((duration - t) / 0.005).clamp(0.0, 1.0);
            v * fade
        } else {
            v
        };
        *sample = (v * volume).clamp(-1.0, 1.0);
    }
    out
}

/// Engine band loop: harmonic stack over a firing-pulse
/// amplitude modulation. Fundamental cycles per file are whole
/// numbers (55x1.2, 90/140/210x1.0) so the wrap is seamless.
/// `load` 0..1 brightens harmonics (throttle feel per band).
fn engine_sample(t: f32, fundamental: f32, load: f32) -> f32 {
    let phase = fundamental * t;
    let pulse = 0.72 + 0.28 * square(phase * 2.0);
    let body = sine(phase) * 0.52
        + sine(phase * 2.0) * (0.2 + 0.18 * load)
        + sine(phase * 3.0) * 0.12 * load
        + sine(phase * 4.0) * 0.07 * load
        + square(phase) * 0.06 * load;
    body * pulse * 0.82
}

/// The night-drive loop (Sevyn Underground menu/garage music):
/// Dm - Bb - F - C, four seconds per chord at a driving eighth
/// pulse. Saw-ish bass, soft pad chord, sparse arp, kick on
/// quarters, hats on offbeats. Original progression/melody
/// written for this engine; envelopes end inside the grid.
fn night_loop_sample(t: f32, noise: &mut Noise, lp: &mut f32) -> f32 {
    // (bass root, pad triad, arp top) per chord.
    const CHORDS: [(f32, [f32; 3], f32); 4] = [
        (73.42, [293.66, 349.23, 440.0], 587.33),  // Dm
        (58.27, [233.08, 293.66, 349.23], 466.16), // Bb
        (87.31, [349.23, 440.0, 523.25], 698.46),  // F
        (65.41, [261.63, 329.63, 392.0], 523.25),  // C
    ];
    let chord = ((t / 4.0) as usize).min(3);
    let (root, pad, top) = CHORDS[chord];
    let ct = t - chord as f32 * 4.0;
    // Driving eighth-note bass (0.25 s), octave pops.
    let eighth = (ct / 0.25) as usize;
    let bt = ct - eighth as f32 * 0.25;
    let bass_f = if eighth % 8 == 6 {
        root * 1.5
    } else if eighth % 4 == 3 {
        root * 2.0
    } else {
        root
    };
    let bass = (triangle(bass_f * bt) * 0.5 + square(bass_f * bt) * 0.12) * decay(bt, 0.23);
    // Pad: slow attack triad, whole chord.
    let pad_env = (ct / 0.6).min(1.0) * ((4.0 - ct) / 0.6).min(1.0).max(0.0);
    let pad_v: f32 = pad.iter().map(|f| sine(f * t)).sum::<f32>() * 0.055 * pad_env;
    // Arp: sixteenths, chord tones + top, quiet.
    let sixteenth = (ct / 0.125) as usize;
    let at = ct - sixteenth as f32 * 0.125;
    let arp_notes = [pad[0] * 2.0, pad[1] * 2.0, pad[2] * 2.0, top * 2.0];
    let arp = square(arp_notes[sixteenth % 4] * at) * decay(at, 0.1) * 0.05;
    // Kick on quarters, hat on offbeat eighths.
    let quarter_t = ct % 0.5;
    let kick = sine((120.0 - 70.0 * (quarter_t / 0.12).min(1.0)) * quarter_t)
        * decay(quarter_t, 0.13)
        * 0.5;
    let n = noise.next();
    *lp += 0.7 * (n - *lp);
    let hat = if eighth % 2 == 1 && bt < 0.04 {
        (n - *lp) * decay(bt, 0.04) * 0.13
    } else {
        0.0
    };
    bass + pad_v + arp + kick + hat
}

/// The music loop: Am - F - C - G, two seconds per chord.
/// Triangle bass on eighth notes, square arpeggio on sixteenths,
/// noise hat ticks. Every envelope decays inside its step, so
/// the 8 s boundary is seamless.
fn loop_sample(t: f32, noise: &mut Noise, lp: &mut f32) -> f32 {
    // (bass root, arp notes) per chord.
    const CHORDS: [(f32, [f32; 4]); 4] = [
        (110.0, [440.0, 523.25, 659.25, 880.0]),    // Am
        (87.31, [349.23, 440.0, 523.25, 698.46]),   // F
        (130.81, [523.25, 659.25, 783.99, 1046.5]), // C
        (98.0, [392.0, 493.88, 587.33, 783.99]),    // G
    ];
    let chord = ((t / 2.0) as usize).min(3);
    let (root, arp) = CHORDS[chord];
    let ct = t - chord as f32 * 2.0;
    // Bass: eighth notes (0.25 s), root/root/octave pattern.
    let eighth = (ct / 0.25) as usize;
    let bt = ct - eighth as f32 * 0.25;
    let bass_f = if eighth % 4 == 3 { root * 2.0 } else { root };
    let bass = triangle(bass_f * bt) * decay(bt, 0.24) * 0.42;
    // Arp: sixteenth notes (0.125 s) cycling the chord tones.
    let sixteenth = (ct / 0.125) as usize;
    let at = ct - sixteenth as f32 * 0.125;
    let arp_v = square(arp[sixteenth % 4] * at) * decay(at, 0.11) * 0.13;
    // Hat: short noise tick on offbeat eighths.
    let n = noise.next();
    *lp += 0.65 * (n - *lp);
    let hat = if eighth % 2 == 1 && bt < 0.045 {
        (n - *lp) * decay(bt, 0.045) * 0.16
    } else {
        0.0
    };
    bass + arp_v + hat
}

/// Encode PCM as a 16-bit mono WAV (what audiod plays).
pub fn wav_bytes(sound: Sound, volume: f32) -> Vec<u8> {
    let pcm = render_pcm(sound, volume);
    let data_len = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in pcm {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// One positioned sound source for spatial rendering
/// (increment 2, spatial_audio.rs parameter surface).
#[derive(Clone, Debug)]
pub struct SpatialSource {
    pub sound: Sound,
    pub position: crate::math3::Vec3,
    pub velocity: crate::math3::Vec3,
    pub volume: f32,
    /// Raycast blockers between source and listener
    /// (caller raycasts; empty = clear line of sight).
    pub blockers: Vec<crate::spatial_audio::Blocker>,
}

/// Render a positioned sound to interleaved stereo PCM:
/// equal-power pan + ITD delay + ILD head shadow
/// (spatialize), inverse-distance attenuation, doppler
/// resampling, occlusion + air-absorption one-pole
/// low-pass. Approximation labeled in spatial_audio.rs —
/// not a measured HRTF.
pub fn render_spatial_stereo(
    source: &SpatialSource,
    listener: &crate::spatial_audio::Listener,
) -> Vec<f32> {
    use crate::spatial_audio::{
        doppler_factor, occlusion_from_blockers, spatialize, AttenuationModel, SPEED_OF_SOUND,
    };
    let mono = render_pcm(source.sound, source.volume.clamp(0.0, 1.0));
    let params = spatialize(listener, source.position);
    let attenuation = AttenuationModel::Inverse {
        ref_distance: 1.0,
        rolloff: 1.0,
        max_distance: 200.0,
    }
    .gain(params.distance_m);
    let occlusion = occlusion_from_blockers(&source.blockers, SAMPLE_RATE as f32);
    let air = AttenuationModel::air_absorption_lowpass_coeff(
        params.distance_m,
        SAMPLE_RATE as f32,
    );
    let lowpass = occlusion.lowpass_coeff.min(air);
    let gain = attenuation * occlusion.transmission_gain;
    let doppler = doppler_factor(
        listener.position,
        listener.velocity,
        source.position,
        source.velocity,
        SPEED_OF_SOUND,
    );
    // ITD: positive = left ear later (source right).
    let itd_samples = (params.itd_seconds.abs() * SAMPLE_RATE as f32).round() as usize;
    let (left_delay, right_delay) = if params.itd_seconds > 0.0 {
        (itd_samples, 0)
    } else {
        (0, itd_samples)
    };
    let frames = ((mono.len() as f32 / doppler).ceil() as usize) + itd_samples + 1;
    let mut out = vec![0.0f32; frames * 2];
    let mut lp_state = 0.0f32;
    for frame in 0..frames {
        let src_pos = frame as f32 * doppler;
        let idx = src_pos.floor() as usize;
        let frac = src_pos - idx as f32;
        let a = mono.get(idx).copied().unwrap_or(0.0);
        let b = mono.get(idx + 1).copied().unwrap_or(0.0);
        let sample = a + (b - a) * frac;
        lp_state += lowpass * (sample - lp_state);
        let filtered = lp_state * gain;
        let lf = frame + left_delay;
        let rf = frame + right_delay;
        if lf < frames {
            out[lf * 2] += filtered * params.left_gain;
        }
        if rf < frames {
            out[rf * 2 + 1] += filtered * params.right_gain;
        }
    }
    out
}

/// Mix positioned sources into one interleaved stereo
/// buffer (soft-clipped sum; longest source wins length).
pub fn mix_spatial_stereo(
    sources: &[SpatialSource],
    listener: &crate::spatial_audio::Listener,
) -> Vec<f32> {
    let mut mix: Vec<f32> = Vec::new();
    for source in sources {
        let stereo = render_spatial_stereo(source, listener);
        if stereo.len() > mix.len() {
            mix.resize(stereo.len(), 0.0);
        }
        for (dst, src) in mix.iter_mut().zip(stereo.iter()) {
            *dst += src;
        }
    }
    for sample in mix.iter_mut() {
        *sample = sample.tanh();
    }
    mix
}

/// Playback state for a game: volume, mute, and honest
/// availability. The platform layer sets `unavailable` when its
/// audio path reports an error; `plan` then refuses with that
/// reason instead of faking playback.
#[derive(Clone, Debug)]
pub struct GameAudio {
    pub volume: f32, // 0..1
    pub muted: bool,
    pub unavailable: Option<String>,
}

impl Default for GameAudio {
    fn default() -> Self {
        GameAudio {
            volume: 0.8,
            muted: false,
            unavailable: None,
        }
    }
}

impl GameAudio {
    /// Decide whether `sound` may play now. Ok carries the gain
    /// to render/apply; Err carries the honest reason (muted is
    /// a user choice, reported as such, not an error state the
    /// UI should alarm about — callers check `muted` first).
    pub fn plan(&self, sound: Sound) -> Result<(Sound, f32), String> {
        if let Some(reason) = &self.unavailable {
            return Err(format!("audio unavailable: {reason}"));
        }
        if self.muted {
            return Err("muted".to_string());
        }
        Ok((sound, self.volume.clamp(0.0, 1.0)))
    }

    pub fn label(&self) -> String {
        if let Some(reason) = &self.unavailable {
            format!("Sound unavailable ({reason})")
        } else if self.muted {
            "Sound off".to_string()
        } else {
            format!("Sound on · vol {}", (self.volume * 100.0).round() as i32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak(pcm: &[f32]) -> f32 {
        pcm.iter().fold(0.0f32, |m, s| m.max(s.abs()))
    }

    fn rms(pcm: &[f32]) -> f32 {
        (pcm.iter().map(|s| s * s).sum::<f32>() / pcm.len() as f32).sqrt()
    }

    #[test]
    fn spatial_stereo_pans_attenuates_and_occludes() {
        use crate::math3::Vec3;
        use crate::spatial_audio::{Blocker, Listener};
        let listener = Listener::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), Vec3::UP);
        let mk = |pos: Vec3, blockers: Vec<Blocker>| SpatialSource {
            sound: Sound::Coin,
            position: pos,
            velocity: Vec3::ZERO,
            volume: 1.0,
            blockers,
        };
        let energy = |pcm: &[f32], ch: usize| -> f32 {
            pcm.iter().skip(ch).step_by(2).map(|s| s * s).sum()
        };
        // Hard right: right channel dominates.
        let right = render_spatial_stereo(&mk(Vec3::new(5.0, 0.0, 0.0), vec![]), &listener);
        assert!(energy(&right, 1) > energy(&right, 0) * 4.0);
        // Near ahead louder than far ahead.
        let near = render_spatial_stereo(&mk(Vec3::new(0.0, 0.0, -2.0), vec![]), &listener);
        let far = render_spatial_stereo(&mk(Vec3::new(0.0, 0.0, -40.0), vec![]), &listener);
        assert!(energy(&near, 0) > energy(&far, 0) * 10.0);
        // Occluded quieter than clear at same position.
        let occluded = render_spatial_stereo(
            &mk(
                Vec3::new(0.0, 0.0, -3.0),
                vec![Blocker { thickness_m: 0.5, absorption: 1.0 }],
            ),
            &listener,
        );
        let clear = render_spatial_stereo(&mk(Vec3::new(0.0, 0.0, -3.0), vec![]), &listener);
        assert!(energy(&occluded, 0) < energy(&clear, 0) * 0.5);
        // Mix is bounded.
        let mix = mix_spatial_stereo(
            &[mk(Vec3::new(1.0, 0.0, -1.0), vec![]), mk(Vec3::new(-1.0, 0.0, -1.0), vec![])],
            &listener,
        );
        assert!(mix.iter().all(|s| s.abs() <= 1.0));
        assert!(!mix.is_empty());
    }

    #[test]
    fn every_sound_renders_audible_bounded_pcm() {
        for sound in Sound::all() {
            let pcm = render_pcm(sound, 1.0);
            let expected = (sound.duration_seconds() * SAMPLE_RATE as f32).round() as usize;
            assert_eq!(pcm.len(), expected, "{} length", sound.name());
            assert!(peak(&pcm) <= 1.0, "{} clips", sound.name());
            assert!(
                peak(&pcm) > 0.25,
                "{} too quiet: {}",
                sound.name(),
                peak(&pcm)
            );
            assert!(rms(&pcm) > 0.03, "{} near-silent", sound.name());
            // Volume scales, zero volume is silence.
            assert!(peak(&render_pcm(sound, 0.5)) <= peak(&pcm) * 0.51 + 1e-6);
            assert_eq!(peak(&render_pcm(sound, 0.0)), 0.0);
        }
    }

    #[test]
    fn synthesis_is_deterministic() {
        for sound in Sound::all() {
            assert_eq!(
                wav_bytes(sound, 0.8),
                wav_bytes(sound, 0.8),
                "{}",
                sound.name()
            );
        }
    }

    #[test]
    fn wav_header_is_audiod_shaped() {
        let wav = wav_bytes(Sound::Coin, 1.0);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        let rate = u32::from_le_bytes(wav[24..28].try_into().unwrap());
        assert_eq!(rate, SAMPLE_RATE);
        let data_len = u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize;
        assert_eq!(wav.len(), 44 + data_len);
        assert_eq!(data_len % 2, 0, "16-bit samples");
    }

    #[test]
    fn loop_is_seamless_and_musical() {
        let pcm = render_pcm(Sound::Loop, 1.0);
        // Boundary: last samples decay toward the first, no click
        // discontinuity bigger than a normal sample step.
        let head = pcm[0].abs();
        let tail = pcm[pcm.len() - 1].abs();
        assert!(tail < 0.08, "loop tail must decay: {tail}");
        assert!(head < 0.08, "loop head starts soft: {head}");
        // Energy in every chord bar (not a one-note drone).
        let bar = pcm.len() / 4;
        for i in 0..4 {
            assert!(rms(&pcm[i * bar..(i + 1) * bar]) > 0.05, "bar {i} silent");
        }
    }

    #[test]
    fn game_audio_states_are_honest() {
        let mut audio = GameAudio::default();
        assert_eq!(audio.plan(Sound::Coin), Ok((Sound::Coin, 0.8)));
        audio.muted = true;
        assert_eq!(audio.plan(Sound::Coin), Err("muted".to_string()));
        assert_eq!(audio.label(), "Sound off");
        audio.muted = false;
        audio.unavailable = Some("no audiod".to_string());
        assert!(audio.plan(Sound::Loop).unwrap_err().contains("no audiod"));
        assert!(audio.label().contains("unavailable"));
    }
}
