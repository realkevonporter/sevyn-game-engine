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
//!
//! Wave 5 audio overhaul (2026-12-30): Kevon reported the
//! Underground sound was annoying and the engine inaudible.
//! Root causes, measured on the shipped WAVs: the four engine
//! bands were sine-dominant at 55-210 Hz (idle: 98% of energy
//! below 250 Hz, centroid 84 Hz) — under laptop-speaker cutoff,
//! so the engine effectively was not there; the 16 s menu
//! night-loop was the loudest file in the bundle (peak 0.81)
//! with a square-wave arp + kick; skid was a 5.3 kHz-centroid
//! hiss + 880 Hz tone at peak 0.69; crash had no low thud body
//! (centroid 2.1 kHz). The engine voice is now a synthesized
//! 4-cylinder firing-pulse stack (exhaust harmonics shaped by
//! formants + load-scaled intake noise + crank-rate burble) in
//! 8 RPM bands x {load, coast/lift}, with strong 250 Hz-1.5 kHz
//! harmonic energy laptop speakers can reproduce, sane RMS
//! targets per band, a quiet city-ambience bed replacing menu
//! music, a doppler pass-by for near misses, and softened
//! skid/crash/horn/chimes. audiod is still single-channel file
//! playback, so bands (not continuous pitch) remain the honest
//! model; the game scheduler adds hysteresis + dwell so band
//! switches do not chatter.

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
    // Engine bands are seamless loops the game switches by RPM
    // because audiod plays files and cannot pitch-shift; labeled
    // as bands, not a continuous pitch model.
    /// Legacy band names, kept for API compatibility; they render
    /// the wave-5 engine voice at 900/2200/3900/5800 rpm under
    /// load. New code should use the explicit RPM bands below.
    EngineIdle,
    EngineLow,
    EngineMid,
    EngineHigh,
    // Wave 5 (2026-12-30): 8 RPM bands x {load, coast}. The
    // coast variant is throttle lift / engine braking: quieter,
    // darker, intake gone, burble up. Centers in ENGINE_BAND_RPMS.
    Engine900,
    Engine900Coast,
    Engine1500,
    Engine1500Coast,
    Engine2200,
    Engine2200Coast,
    Engine3000,
    Engine3000Coast,
    Engine3900,
    Engine3900Coast,
    Engine4800,
    Engine4800Coast,
    Engine5800,
    Engine5800Coast,
    Engine6900,
    Engine6900Coast,
    Nitro,
    Skid,
    Checkpoint,
    Countdown,
    CountdownGo,
    Finish,
    Horn,
    Cash,
    /// 16-second original night-drive loop, wave-5 softened:
    /// pad + soft bass only (the square arp/kick/hat that made
    /// menus annoying are gone), RMS-normalized quiet.
    NightLoop,
    /// 16-second quiet city ambience bed (filtered noise wash +
    /// distant traffic swells, no tones) — the Underground menu
    /// bed, balanced well under the engine.
    CityAmbience,
    /// 1.1-second AI/traffic doppler pass-by (pitch falls as it
    /// passes) for near misses, replacing the piercing chime.
    Passby,
    /// 0.22-second upshift cue: exhaust blip pitch drop + soft
    /// clutch thunk.
    Shift,
}

/// Engine band centers (rpm) for the wave-5 voice, ascending.
pub const ENGINE_BAND_RPMS: [u32; 8] = [900, 1500, 2200, 3000, 3900, 4800, 5800, 6900];

/// Load value rendered into the load bands; coast bands use
/// ENGINE_COAST_LOAD. Load brightens exhaust harmonics and
/// brings in the intake layer.
pub const ENGINE_LOAD: f32 = 1.0;
pub const ENGINE_COAST_LOAD: f32 = 0.25;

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
            Sound::Engine900 => "engine-900",
            Sound::Engine900Coast => "engine-900-coast",
            Sound::Engine1500 => "engine-1500",
            Sound::Engine1500Coast => "engine-1500-coast",
            Sound::Engine2200 => "engine-2200",
            Sound::Engine2200Coast => "engine-2200-coast",
            Sound::Engine3000 => "engine-3000",
            Sound::Engine3000Coast => "engine-3000-coast",
            Sound::Engine3900 => "engine-3900",
            Sound::Engine3900Coast => "engine-3900-coast",
            Sound::Engine4800 => "engine-4800",
            Sound::Engine4800Coast => "engine-4800-coast",
            Sound::Engine5800 => "engine-5800",
            Sound::Engine5800Coast => "engine-5800-coast",
            Sound::Engine6900 => "engine-6900",
            Sound::Engine6900Coast => "engine-6900-coast",
            Sound::Nitro => "nitro",
            Sound::Skid => "skid",
            Sound::Checkpoint => "checkpoint",
            Sound::Countdown => "countdown",
            Sound::CountdownGo => "countdown-go",
            Sound::Finish => "finish",
            Sound::Horn => "horn",
            Sound::Cash => "cash",
            Sound::NightLoop => "night-loop",
            Sound::CityAmbience => "city-ambience",
            Sound::Passby => "passby",
            Sound::Shift => "shift",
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
            Sound::Engine900 => "engine-900.wav",
            Sound::Engine900Coast => "engine-900-coast.wav",
            Sound::Engine1500 => "engine-1500.wav",
            Sound::Engine1500Coast => "engine-1500-coast.wav",
            Sound::Engine2200 => "engine-2200.wav",
            Sound::Engine2200Coast => "engine-2200-coast.wav",
            Sound::Engine3000 => "engine-3000.wav",
            Sound::Engine3000Coast => "engine-3000-coast.wav",
            Sound::Engine3900 => "engine-3900.wav",
            Sound::Engine3900Coast => "engine-3900-coast.wav",
            Sound::Engine4800 => "engine-4800.wav",
            Sound::Engine4800Coast => "engine-4800-coast.wav",
            Sound::Engine5800 => "engine-5800.wav",
            Sound::Engine5800Coast => "engine-5800-coast.wav",
            Sound::Engine6900 => "engine-6900.wav",
            Sound::Engine6900Coast => "engine-6900-coast.wav",
            Sound::Nitro => "nitro.wav",
            Sound::Skid => "skid.wav",
            Sound::Checkpoint => "checkpoint.wav",
            Sound::Countdown => "countdown.wav",
            Sound::CountdownGo => "countdown-go.wav",
            Sound::Finish => "finish.wav",
            Sound::Horn => "horn.wav",
            Sound::Cash => "cash.wav",
            Sound::NightLoop => "night-loop.wav",
            Sound::CityAmbience => "city-ambience.wav",
            Sound::Passby => "passby.wav",
            Sound::Shift => "shift.wav",
        }
    }

    /// (rpm center, load) for engine-voice sounds, else None.
    /// Legacy band names map onto the nearest explicit band.
    pub fn engine_voice(&self) -> Option<(u32, f32)> {
        use Sound::*;
        Some(match self {
            EngineIdle | Engine900 => (900, ENGINE_LOAD),
            Engine900Coast => (900, ENGINE_COAST_LOAD),
            Engine1500 => (1500, ENGINE_LOAD),
            Engine1500Coast => (1500, ENGINE_COAST_LOAD),
            EngineLow | Engine2200 => (2200, ENGINE_LOAD),
            Engine2200Coast => (2200, ENGINE_COAST_LOAD),
            Engine3000 => (3000, ENGINE_LOAD),
            Engine3000Coast => (3000, ENGINE_COAST_LOAD),
            EngineMid | Engine3900 => (3900, ENGINE_LOAD),
            Engine3900Coast => (3900, ENGINE_COAST_LOAD),
            Engine4800 => (4800, ENGINE_LOAD),
            Engine4800Coast => (4800, ENGINE_COAST_LOAD),
            EngineHigh | Engine5800 => (5800, ENGINE_LOAD),
            Engine5800Coast => (5800, ENGINE_COAST_LOAD),
            Engine6900 => (6900, ENGINE_LOAD),
            Engine6900Coast => (6900, ENGINE_COAST_LOAD),
            _ => return None,
        })
    }

    /// Explicit band sound for a center rpm + coast flag.
    pub fn engine_band(rpm: u32, coast: bool) -> Option<Sound> {
        use Sound::*;
        Some(match (rpm, coast) {
            (900, false) => Engine900,
            (900, true) => Engine900Coast,
            (1500, false) => Engine1500,
            (1500, true) => Engine1500Coast,
            (2200, false) => Engine2200,
            (2200, true) => Engine2200Coast,
            (3000, false) => Engine3000,
            (3000, true) => Engine3000Coast,
            (3900, false) => Engine3900,
            (3900, true) => Engine3900Coast,
            (4800, false) => Engine4800,
            (4800, true) => Engine4800Coast,
            (5800, false) => Engine5800,
            (5800, true) => Engine5800Coast,
            (6900, false) => Engine6900,
            (6900, true) => Engine6900Coast,
            _ => return None,
        })
    }

    pub fn duration_seconds(&self) -> f32 {
        match self {
            Sound::Coin => 0.28,
            Sound::Jump => 0.22,
            Sound::Slide => 0.30,
            Sound::Land => 0.18,
            Sound::Crash => 0.6,
            Sound::Ui => 0.09,
            Sound::Start => 0.45,
            Sound::Loop => 8.0,
            // Engine loops: ~4 s, an integer number of firing
            // cycles (rpm/30 Hz for a 4-cyl 4-stroke) so the
            // periodic voice wraps seamlessly; the scheduler
            // retriggers on this exact duration.
            Sound::EngineIdle
            | Sound::EngineLow
            | Sound::EngineMid
            | Sound::EngineHigh
            | Sound::Engine900
            | Sound::Engine900Coast
            | Sound::Engine1500
            | Sound::Engine1500Coast
            | Sound::Engine2200
            | Sound::Engine2200Coast
            | Sound::Engine3000
            | Sound::Engine3000Coast
            | Sound::Engine3900
            | Sound::Engine3900Coast
            | Sound::Engine4800
            | Sound::Engine4800Coast
            | Sound::Engine5800
            | Sound::Engine5800Coast
            | Sound::Engine6900
            | Sound::Engine6900Coast => {
                let (rpm, _) = self.engine_voice().unwrap();
                engine_loop_seconds(rpm)
            }
            Sound::Nitro => 0.9,
            Sound::Skid => 0.8,
            Sound::Checkpoint => 0.35,
            Sound::Countdown => 0.18,
            Sound::CountdownGo => 0.5,
            Sound::Finish => 1.2,
            Sound::Horn => 0.5,
            Sound::Cash => 0.4,
            Sound::NightLoop => 16.0,
            Sound::CityAmbience => 16.0,
            Sound::Passby => 1.1,
            Sound::Shift => 0.22,
        }
    }

    pub fn all() -> [Sound; 40] {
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
            Sound::Engine900,
            Sound::Engine900Coast,
            Sound::Engine1500,
            Sound::Engine1500Coast,
            Sound::Engine2200,
            Sound::Engine2200Coast,
            Sound::Engine3000,
            Sound::Engine3000Coast,
            Sound::Engine3900,
            Sound::Engine3900Coast,
            Sound::Engine4800,
            Sound::Engine4800Coast,
            Sound::Engine5800,
            Sound::Engine5800Coast,
            Sound::Engine6900,
            Sound::Engine6900Coast,
            Sound::Nitro,
            Sound::Skid,
            Sound::Checkpoint,
            Sound::Countdown,
            Sound::CountdownGo,
            Sound::Finish,
            Sound::Horn,
            Sound::Cash,
            Sound::NightLoop,
            Sound::CityAmbience,
            Sound::Passby,
            Sound::Shift,
        ]
    }

    /// Seamless-loop sounds (periodic by construction, with a
    /// short baked end fade so a hard retrigger cannot click).
    pub fn is_loop(&self) -> bool {
        self.engine_voice().is_some()
            || matches!(self, Sound::Loop | Sound::NightLoop | Sound::CityAmbience)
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
    // Buffer-rendered voices (wave 5): filters, loop crossfades
    // and RMS normalization need the whole buffer, not a
    // per-sample recipe.
    let buffered = if let Some((rpm, load)) = sound.engine_voice() {
        Some(render_engine(rpm, load))
    } else {
        match sound {
            Sound::CityAmbience => Some(render_city_ambience()),
            Sound::Passby => Some(render_passby()),
            Sound::Shift => Some(render_shift()),
            Sound::Skid => Some(render_skid()),
            Sound::Crash => Some(render_crash()),
            Sound::NightLoop => Some(render_night_loop()),
            _ => None,
        }
    };
    if let Some(mut pcm) = buffered {
        for sample in pcm.iter_mut() {
            *sample = (*sample * volume).clamp(-1.0, 1.0);
        }
        return pcm;
    }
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
            Sound::Crash => unreachable!("buffer-rendered above"),
            Sound::Ui => sine(659.25 * t) * decay(t, duration) * 0.30,
            Sound::Start => {
                // Quick arpeggio up (C5 E5 G5 C6).
                let notes = [523.25f32, 659.25, 783.99, 1046.5];
                let step = duration / 4.0;
                let idx = ((t / step) as usize).min(3);
                let t2 = t - idx as f32 * step;
                triangle(notes[idx] * t2) * decay(t2, step * 1.6) * 0.55
            }
            Sound::Loop => loop_sample(t, &mut noise, &mut lp),
            Sound::EngineIdle
            | Sound::EngineLow
            | Sound::EngineMid
            | Sound::EngineHigh
            | Sound::Engine900
            | Sound::Engine900Coast
            | Sound::Engine1500
            | Sound::Engine1500Coast
            | Sound::Engine2200
            | Sound::Engine2200Coast
            | Sound::Engine3000
            | Sound::Engine3000Coast
            | Sound::Engine3900
            | Sound::Engine3900Coast
            | Sound::Engine4800
            | Sound::Engine4800Coast
            | Sound::Engine5800
            | Sound::Engine5800Coast
            | Sound::Engine6900
            | Sound::Engine6900Coast => unreachable!("buffer-rendered above"),
            Sound::Nitro => {
                // Rising filtered-noise whoosh + sub thump.
                let n = noise.next();
                let alpha = 0.08 + 0.5 * (t / duration);
                lp += alpha * (n - lp);
                let env = (t / duration * std::f32::consts::PI).sin();
                (lp * 0.72 + sine(48.0 * t) * decay(t, duration) * 0.38) * env
            }
            Sound::Skid => unreachable!("buffer-rendered above"),
            Sound::Checkpoint => {
                // Soft two-tone confirm (A5 -> D6). Wave 5: was
                // E6->A6 at 0.5 gain, piercing over the engine.
                if t < 0.12 {
                    sine(880.0 * t) * decay(t, 0.12) * 0.28
                } else {
                    let t2 = t - 0.12;
                    sine(1174.66 * t2) * decay(t2, duration - 0.12) * 0.28
                }
            }
            Sound::Countdown => {
                (sine(440.0 * t) * 0.26 + square(440.0 * t) * 0.05) * decay(t, duration)
            }
            Sound::CountdownGo => {
                (square(880.0 * t) * 0.07 + sine(880.0 * t) * 0.30) * decay(t, duration)
            }
            Sound::Finish => {
                // Original four-note fanfare (D5 F#5 A5 D6).
                let notes = [587.33f32, 739.99, 880.0, 1174.66];
                let step = duration / 4.0;
                let idx = ((t / step) as usize).min(3);
                let t2 = t - idx as f32 * step;
                (triangle(notes[idx] * t2) * 0.38 + sine(notes[idx] * 2.0 * t2) * 0.12)
                    * decay(t2, step * 1.8)
            }
            Sound::Horn => {
                // Dual-tone horn (370 + 466 Hz), sine-led with a
                // little harmonic body. Wave 5: was raw squares
                // (harsh); peak now ~0.35.
                let env = if t < duration * 0.7 {
                    (t / 0.02).min(1.0)
                } else {
                    decay(t - duration * 0.7, duration * 0.3)
                };
                (sine(370.0 * t) * 0.15
                    + sine(466.16 * t) * 0.15
                    + sine(740.0 * t) * 0.04
                    + sine(932.32 * t) * 0.04)
                    * env
            }
            Sound::Cash => {
                // Coin-stack arpeggio (G6 B6 D7 G7), very short.
                let notes = [1567.98f32, 1975.53, 2349.32, 3135.96];
                let step = duration / 4.0;
                let idx = ((t / step) as usize).min(3);
                let t2 = t - idx as f32 * step;
                sine(notes[idx] * t2) * decay(t2, step * 1.7) * 0.32
            }
            Sound::NightLoop | Sound::CityAmbience | Sound::Passby | Sound::Shift => {
                unreachable!("buffer-rendered above")
            }
        };
        // The loop fades 3 ms at both ends so the wrap is
        // click-free even where a note envelope is mid-decay.
        // (Wave 5: was 5 ms; on the old 1 s engine files that
        // was a 1 Hz amplitude gate — part of the annoyance.
        // Engine loops are now ~4 s and bake their own fade.)
        let v = if sound.is_loop() {
            let fade = (t / 0.003).min((duration - t) / 0.003).clamp(0.0, 1.0);
            v * fade
        } else {
            v
        };
        *sample = (v * volume).clamp(-1.0, 1.0);
    }
    out
}

/// Exact engine-loop length: an integer number of firing
/// cycles nearest 4 s, so the periodic voice wraps seamlessly
/// and the scheduler retrigger lands on the same phase.
pub fn engine_loop_seconds(rpm: u32) -> f32 {
    let firing_hz = rpm as f32 / 30.0;
    let cycles = (4.0 * firing_hz).round().max(1.0);
    cycles / firing_hz
}

fn rms_of(pcm: &[f32]) -> f32 {
    (pcm.iter().map(|s| s * s).sum::<f32>() / pcm.len().max(1) as f32).sqrt()
}

fn peak_of(pcm: &[f32]) -> f32 {
    pcm.iter().fold(0.0f32, |m, s| m.max(s.abs()))
}

/// Scale to an RMS target (dBFS), then cap the peak. Sane
/// defaults live here: no sound in the catalog peaks above
/// 0.78 at volume 1, and beds sit far below SFX.
fn normalize(pcm: &mut [f32], target_rms_db: f32, peak_cap: f32) {
    let rms = rms_of(pcm);
    if rms > 0.0 {
        let gain = 10f32.powf(target_rms_db / 20.0) / rms;
        for s in pcm.iter_mut() {
            *s *= gain;
        }
    }
    let peak = peak_of(pcm);
    if peak > peak_cap {
        let gain = peak_cap / peak;
        for s in pcm.iter_mut() {
            *s *= gain;
        }
    }
}

/// Short raised fades at both ends so a hard retrigger/cut by
/// the single-channel player cannot click.
fn end_fades(pcm: &mut [f32], fade_seconds: f32) {
    let fade = ((fade_seconds * SAMPLE_RATE as f32) as usize).min(pcm.len() / 2);
    for i in 0..fade {
        let g = i as f32 / fade as f32;
        pcm[i] *= g;
        let last = pcm.len() - 1 - i;
        pcm[last] *= g;
    }
}

/// One-pole low-passed deterministic noise, loop-crossfaded:
/// the head blends with the samples that would follow the tail,
/// so the noise layer wraps without a step.
fn looped_filtered_noise(count: usize, alpha: f32, seed: u32) -> Vec<f32> {
    let xf = (0.12 * SAMPLE_RATE as f32) as usize;
    let mut noise = Noise(seed);
    let mut lp = 0.0f32;
    let mut raw = vec![0.0f32; count + xf];
    for s in raw.iter_mut() {
        lp += alpha * (noise.next() - lp);
        *s = lp;
    }
    let mut out = raw[..count].to_vec();
    for i in 0..xf.min(count) {
        let w = i as f32 / xf as f32;
        out[i] = raw[i] * w + raw[i + count] * (1.0 - w);
    }
    out
}

/// The wave-5 engine voice: a synthesized 4-cylinder 4-stroke.
///
/// - Exhaust: firing-pulse harmonic stack (firing rate =
///   rpm/30 Hz), amplitudes shaped by formant bumps near
///   130/460/1150 Hz over a load-dependent rolloff, so the
///   250 Hz-1.5 kHz harmonics laptop speakers reproduce carry
///   the sound instead of an inaudible 55 Hz sine.
/// - Burble: crank-rate (rpm/60) amplitude modulation, deeper
///   at idle and on coast (throttle lift).
/// - Intake: band-passed noise whose gain follows load^1.6 —
///   present under throttle, gone on lift.
/// - Level: RMS-normalized from -19 dBFS (idle load) rising to
///   -12 dBFS (6900 rpm load); coast sits 5 dB under load.
///
/// The harmonic stack is exactly periodic in two firing cycles
/// (the burble AM period), so it is baked into a wavetable and
/// tiled by phase — seamless by construction and cheap.
fn render_engine(rpm: u32, load: f32) -> Vec<f32> {
    let firing_hz = rpm as f32 / 30.0;
    let duration = engine_loop_seconds(rpm);
    let count = (duration * SAMPLE_RATE as f32).round() as usize;
    // Wavetable over two firing cycles.
    const TABLE: usize = 4096;
    let mut table = vec![0.0f32; TABLE];
    let mut k = 1u32;
    loop {
        let fk = firing_hz * k as f32;
        if fk > 6500.0 {
            break;
        }
        let formant = 0.55
            + 0.9 * (-((fk / 130.0).log2().powi(2)) / 0.8).exp()
            + 0.75 * (-((fk / 460.0).log2().powi(2)) / 0.55).exp()
            + 0.35 * (-((fk / 1150.0).log2().powi(2)) / 0.7).exp();
        let bright = if k == 1 { 1.0 } else { 0.70 + 0.50 * load };
        let amp = formant / (k as f32).powf(1.02 - 0.28 * load) * bright;
        let phase_off = 0.35 * (k as f32 * 1.7).sin();
        for (i, s) in table.iter_mut().enumerate() {
            let phase = i as f32 / TABLE as f32 * 2.0; // firing cycles
            *s += amp * (phase * k as f32 * std::f32::consts::TAU + phase_off).sin();
        }
        k += 1;
    }
    let am_depth = (0.32 - 0.18 * load) * (1.15 - (rpm as f32 / 3500.0).min(1.0) * 0.55);
    let mut out = vec![0.0f32; count];
    for (i, s) in out.iter_mut().enumerate() {
        let t = i as f32 / SAMPLE_RATE as f32;
        let phase = (firing_hz * t) % 2.0 / 2.0; // 0..1 over table
        let pos = phase * TABLE as f32;
        let idx = pos.floor() as usize % TABLE;
        let frac = pos - pos.floor();
        let a = table[idx];
        let b = table[(idx + 1) % TABLE];
        let burble = 1.0 - am_depth * 0.5
            + am_depth * 0.5 * ((rpm as f32 / 60.0) * t * std::f32::consts::TAU + 1.1).sin();
        *s = (a + (b - a) * frac) * burble;
    }
    // Intake layer: band-pass = fast LP minus slow LP of the
    // same noise stream, loop-crossfaded.
    let intake_gain = (0.015 + 0.30 * load.powf(1.6)) * (rpm as f32 / 4200.0 + 0.25).min(1.0);
    if intake_gain > 0.001 {
        let fast = looped_filtered_noise(count, 0.38, 0x5eed);
        let slow = looped_filtered_noise(count, 0.10, 0x5eed);
        let scale = intake_gain * peak_of(&out) * 0.9;
        for i in 0..count {
            out[i] += (fast[i] - slow[i]) * scale;
        }
    }
    let rpm_frac = ((rpm as f32 - 900.0) / 6000.0).clamp(0.0, 1.0);
    let target_db = -19.0 + 7.0 * rpm_frac - if load < 0.5 { 5.0 } else { 0.0 };
    normalize(&mut out, target_db, 0.78);
    end_fades(&mut out, 0.003);
    out
}

/// Quiet city ambience: dark noise wash with slow traffic
/// swells and a few distant pass-by swells. No tones, no beat —
/// a bed that sits ~12 dB under the idle engine. LFO periods
/// divide the 16 s loop; noise layers are loop-crossfaded.
fn render_city_ambience() -> Vec<f32> {
    let count = (16.0 * SAMPLE_RATE as f32) as usize;
    let wash = looped_filtered_noise(count, 0.06, 0x0c17);
    let band_fast = looped_filtered_noise(count, 0.30, 0x0c17);
    let band_slow = looped_filtered_noise(count, 0.07, 0x0c17);
    let mut out = vec![0.0f32; count];
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let swell = 0.78
            + 0.22 * (t / 8.0 * std::f32::consts::TAU).sin()
            + 0.14 * (t / 3.2 * std::f32::consts::TAU + 1.3).sin();
        // Distant traffic passes: gaussian swells of the band
        // layer, kept away from the loop boundary.
        let mut pass = 0.0f32;
        for center in [3.1f32, 9.4, 13.8] {
            let d = (t - center) / 1.2;
            pass += (-d * d).exp();
        }
        out[i] = wash[i] * 2.2 * swell + (band_fast[i] - band_slow[i]) * (0.05 + 0.22 * pass);
    }
    normalize(&mut out, -33.0, 0.22);
    end_fades(&mut out, 0.005);
    out
}

/// AI/traffic doppler pass-by: another car's exhaust stack
/// sweeping down in pitch (190 -> 135 Hz firing rate) with a
/// noise whoosh, amplitude swelling as it passes. Replaces the
/// near-miss chime.
fn render_passby() -> Vec<f32> {
    let duration = 1.1f32;
    let count = (duration * SAMPLE_RATE as f32) as usize;
    let mut noise = Noise(0x9a55);
    let (mut lp_fast, mut lp_slow) = (0.0f32, 0.0f32);
    let mut phase = 0.0f32; // firing cycles, integrated
    let mut out = vec![0.0f32; count];
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let frac = t / duration;
        let firing_hz = 190.0 + (135.0 - 190.0) * frac;
        phase += firing_hz / SAMPLE_RATE as f32;
        let mut stack = 0.0f32;
        for k in 1..=14u32 {
            let fk = firing_hz * k as f32;
            if fk > 5000.0 {
                break;
            }
            let formant = 0.55
                + 0.9 * (-((fk / 130.0).log2().powi(2)) / 0.8).exp()
                + 0.75 * (-((fk / 460.0).log2().powi(2)) / 0.55).exp();
            stack += formant / (k as f32).powf(0.95)
                * (phase * k as f32 * std::f32::consts::TAU + 0.35 * (k as f32 * 1.7).sin()).sin();
        }
        let n = noise.next();
        lp_fast += 0.5 * (n - lp_fast);
        lp_slow += 0.09 * (n - lp_slow);
        let swell = (frac * std::f32::consts::PI).sin().powf(1.5);
        out[i] = (stack * 0.55 + (lp_fast - lp_slow) * 0.8) * swell;
    }
    normalize(&mut out, -17.0, 0.5);
    end_fades(&mut out, 0.004);
    out
}

/// Upshift cue: exhaust pitch drops as the next gear engages,
/// over a soft clutch thunk. Short enough to read as a shift,
/// not an interruption.
fn render_shift() -> Vec<f32> {
    let duration = 0.22f32;
    let count = (duration * SAMPLE_RATE as f32) as usize;
    let mut phase = 0.0f32;
    let mut out = vec![0.0f32; count];
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let frac = t / duration;
        let firing_hz = 155.0 + (98.0 - 155.0) * frac.min(1.0);
        phase += firing_hz / SAMPLE_RATE as f32;
        let mut stack = 0.0f32;
        for k in 1..=10u32 {
            stack += (1.0 / (k as f32).powf(0.9))
                * (phase * k as f32 * std::f32::consts::TAU + 0.35 * (k as f32 * 1.7).sin()).sin();
        }
        let thunk = sine(68.0 * t) * decay(t, 0.09) * 0.5;
        let env = (frac * std::f32::consts::PI).sin().min(1.0);
        out[i] = (stack * 0.5 + thunk) * env;
    }
    normalize(&mut out, -16.0, 0.45);
    end_fades(&mut out, 0.003);
    out
}

/// Tire skid: band-passed noise only. Wave 5 removed the
/// 880 Hz sine squeal and the high-pass hiss that made this
/// the most piercing sound in the game (5.3 kHz centroid).
fn render_skid() -> Vec<f32> {
    let duration = 0.8f32;
    let count = (duration * SAMPLE_RATE as f32) as usize;
    let mut noise = Noise(0x5eed);
    let (mut lp_fast, mut lp_slow) = (0.0f32, 0.0f32);
    let mut out = vec![0.0f32; count];
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let n = noise.next();
        lp_fast += 0.30 * (n - lp_fast);
        lp_slow += 0.07 * (n - lp_slow);
        // Slow amplitude wobble so it reads as rubber, not static.
        let wobble = 0.85 + 0.15 * sine(7.0 * t);
        out[i] = (lp_fast - lp_slow) * wobble * (t / duration * std::f32::consts::PI).sin();
    }
    normalize(&mut out, -19.0, 0.38);
    end_fades(&mut out, 0.004);
    out
}

/// Collision thud: low pitch-drop body (95 -> 38 Hz) plus a
/// dark noise crunch. Wave 5: was bright noise + square growl
/// with no low body (2.1 kHz centroid) — all crack, no thud.
fn render_crash() -> Vec<f32> {
    let duration = 0.6f32;
    let count = (duration * SAMPLE_RATE as f32) as usize;
    let mut noise = Noise(0x5eed);
    let mut lp = 0.0f32;
    let mut phase = 0.0f32;
    let mut out = vec![0.0f32; count];
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let frac = t / duration;
        phase += (95.0 - 57.0 * frac) / SAMPLE_RATE as f32;
        let body = (phase * std::f32::consts::TAU).sin() * decay(t, 0.45);
        let n = noise.next();
        lp += 0.34 * (n - lp);
        let crunch = lp * decay(t, 0.22) * 1.35;
        let tick = if t < 0.03 {
            (n - lp) * decay(t, 0.03) * 0.25
        } else {
            0.0
        };
        out[i] = body + crunch + tick;
    }
    normalize(&mut out, -15.0, 0.62);
    end_fades(&mut out, 0.003);
    out
}

/// The night-drive loop, wave-5 softened: Dm - Bb - F - C pad
/// triads over a soft triangle bass pulse. The square arp,
/// kick and hats are gone; RMS-normalized to sit under speech.
/// Underground menus now default to CityAmbience; this remains
/// for games that want quiet music.
fn render_night_loop() -> Vec<f32> {
    const CHORDS: [(f32, [f32; 3]); 4] = [
        (73.42, [293.66, 349.23, 440.0]),  // Dm
        (58.27, [233.08, 293.66, 349.23]), // Bb
        (87.31, [349.23, 440.0, 523.25]),  // F
        (65.41, [261.63, 329.63, 392.0]),  // C
    ];
    let count = (16.0 * SAMPLE_RATE as f32) as usize;
    let mut out = vec![0.0f32; count];
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let chord = ((t / 4.0) as usize).min(3);
        let (root, pad) = CHORDS[chord];
        let ct = t - chord as f32 * 4.0;
        let eighth = (ct / 0.25) as usize;
        let bt = ct - eighth as f32 * 0.25;
        let bass_f = if eighth % 8 == 6 {
            root * 1.5
        } else if eighth % 4 == 3 {
            root * 2.0
        } else {
            root
        };
        let bass = triangle(bass_f * bt) * decay(bt, 0.23) * 0.5;
        let pad_env = (ct / 0.6).min(1.0) * ((4.0 - ct) / 0.6).min(1.0).max(0.0);
        let pad_v: f32 = pad.iter().map(|f| sine(f * t)).sum::<f32>() * 0.16 * pad_env;
        out[i] = bass + pad_v;
    }
    normalize(&mut out, -27.0, 0.34);
    end_fades(&mut out, 0.005);
    out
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
    let air = AttenuationModel::air_absorption_lowpass_coeff(params.distance_m, SAMPLE_RATE as f32);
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
            volume: 0.7,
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
        let energy =
            |pcm: &[f32], ch: usize| -> f32 { pcm.iter().skip(ch).step_by(2).map(|s| s * s).sum() };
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
                vec![Blocker {
                    thickness_m: 0.5,
                    absorption: 1.0,
                }],
            ),
            &listener,
        );
        let clear = render_spatial_stereo(&mk(Vec3::new(0.0, 0.0, -3.0), vec![]), &listener);
        assert!(energy(&occluded, 0) < energy(&clear, 0) * 0.5);
        // Mix is bounded.
        let mix = mix_spatial_stereo(
            &[
                mk(Vec3::new(1.0, 0.0, -1.0), vec![]),
                mk(Vec3::new(-1.0, 0.0, -1.0), vec![]),
            ],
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
            // Wave 5 sane defaults: nothing peaks near full
            // scale, and quiet beds/coast bands are allowed to
            // be quiet (the old >0.25 peak floor forced the
            // menu loop to be the loudest file in the game).
            assert!(
                peak(&pcm) <= 0.82,
                "{} too hot: {}",
                sound.name(),
                peak(&pcm)
            );
            assert!(
                peak(&pcm) > 0.10,
                "{} too quiet: {}",
                sound.name(),
                peak(&pcm)
            );
            assert!(rms(&pcm) > 0.008, "{} near-silent", sound.name());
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

    /// Energy share above ~250 Hz via a one-pole high-pass
    /// (alpha for 250 Hz at 22.05 kHz). Laptop speakers roll
    /// off below this; the old engine bands lived under it.
    fn hf_energy_share(pcm: &[f32]) -> f32 {
        let mut lp = 0.0f32;
        let (mut hf, mut total) = (0.0f32, 0.0f32);
        for s in pcm {
            lp += 0.069 * (s - lp);
            hf += (s - lp) * (s - lp);
            total += s * s;
        }
        hf / total.max(1e-12)
    }

    fn zero_crossing_rate(pcm: &[f32]) -> f32 {
        let crossings = pcm
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
        crossings as f32 / 2.0 / (pcm.len() as f32 / SAMPLE_RATE as f32)
    }

    #[test]
    fn engine_voice_is_audible_on_small_speakers() {
        // Wave 5 regression: old idle band had 1.6% of energy
        // above 250 Hz (centroid 84 Hz) — inaudible on the GF65.
        for rpm in ENGINE_BAND_RPMS {
            let load = render_pcm(Sound::engine_band(rpm, false).unwrap(), 1.0);
            let coast = render_pcm(Sound::engine_band(rpm, true).unwrap(), 1.0);
            assert!(
                hf_energy_share(&load) > 0.16,
                "engine-{rpm} load buried under 250 Hz: {}",
                hf_energy_share(&load)
            );
            // Throttle lift: coast is audibly quieter (>3 dB).
            assert!(
                rms(&coast) < rms(&load) * 0.71,
                "engine-{rpm} coast not quieter than load"
            );
            // Seamless wrap: head/tail near zero, no step.
            assert!(load[0].abs() < 0.02 && load[load.len() - 1].abs() < 0.02);
            assert!((load[0] - load[load.len() - 1]).abs() < 0.02);
            // ~4 s loop, integer firing cycles.
            let secs = load.len() as f32 / SAMPLE_RATE as f32;
            assert!((3.8..4.2).contains(&secs), "engine-{rpm} loop {secs}s");
        }
        // Louder with rpm under load.
        let idle = rms(&render_pcm(Sound::Engine900, 1.0));
        let top = rms(&render_pcm(Sound::Engine6900, 1.0));
        assert!(top > idle * 1.8, "engine does not build with rpm");
        // Legacy names render the new voice.
        assert_eq!(
            render_pcm(Sound::EngineIdle, 1.0),
            render_pcm(Sound::Engine900, 1.0)
        );
    }

    #[test]
    fn beds_and_sfx_are_balanced_not_annoying() {
        // City ambience: a bed, ~14 dB under idle engine RMS.
        let ambience = render_pcm(Sound::CityAmbience, 1.0);
        assert!(
            rms(&ambience) < 0.035,
            "ambience too loud: {}",
            rms(&ambience)
        );
        assert!(peak(&ambience) < 0.25);
        assert!(
            rms(&ambience) < rms(&render_pcm(Sound::Engine900Coast, 1.0)),
            "ambience must sit under even the coast idle"
        );
        // Night loop softened: no longer the loudest file.
        let night = render_pcm(Sound::NightLoop, 1.0);
        assert!(peak(&night) < 0.36, "night-loop peak {}", peak(&night));
        assert!(rms(&night) < 0.06, "night-loop rms {}", rms(&night));
        // Skid: no piercing tone/hiss (old zero-crossing rate
        // was ~5.5 kHz at peak 0.69).
        let skid = render_pcm(Sound::Skid, 1.0);
        assert!(peak(&skid) <= 0.40);
        assert!(
            zero_crossing_rate(&skid) < 4000.0,
            "skid still piercing: {} Hz",
            zero_crossing_rate(&skid)
        );
        // Crash: low thud body dominates (old centroid 2.1 kHz).
        let crash = render_pcm(Sound::Crash, 1.0);
        assert!(peak(&crash) > 0.4, "crash lost its impact");
        assert!(
            hf_energy_share(&crash) < 0.25,
            "crash has no thud body: hf share {}",
            hf_energy_share(&crash)
        );
        // Pass-by doppler: pitch falls across the pass.
        let passby = render_pcm(Sound::Passby, 1.0);
        let third = passby.len() / 3;
        assert!(
            zero_crossing_rate(&passby[..third]) > zero_crossing_rate(&passby[2 * third..]),
            "passby pitch does not fall"
        );
        // Catalog: 40 sounds, unique names, band round-trip.
        let mut names: Vec<&str> = Sound::all().iter().map(|s| s.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 40);
        for rpm in ENGINE_BAND_RPMS {
            for coast in [false, true] {
                let sound = Sound::engine_band(rpm, coast).unwrap();
                assert_eq!(sound.engine_voice().unwrap().0, rpm);
            }
        }
    }

    #[test]
    fn game_audio_states_are_honest() {
        let mut audio = GameAudio::default();
        assert_eq!(audio.plan(Sound::Coin), Ok((Sound::Coin, 0.7)));
        audio.muted = true;
        assert_eq!(audio.plan(Sound::Coin), Err("muted".to_string()));
        assert_eq!(audio.label(), "Sound off");
        audio.muted = false;
        audio.unavailable = Some("no audiod".to_string());
        assert!(audio.plan(Sound::Loop).unwrap_err().contains("no audiod"));
        assert!(audio.label().contains("unavailable"));
    }
}
