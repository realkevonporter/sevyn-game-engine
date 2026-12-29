//! Temporal reconstruction + adaptive resolution (Roadmap
//! Step 2 / Step 16 baseline / Step 22, v0.11.0).
//!
//! What is real here, and what is not:
//! - TAA policy/math: Halton(2,3) sub-pixel jitter, history
//!   reprojection through the SAME velocity attachment motion
//!   blur consumes (NDC delta current-prev, wgpu_backend.rs),
//!   Karis-style neighbourhood-AABB clipping of history,
//!   depth/velocity disocclusion trust, warmup ramp after a
//!   cut. The per-pixel resolve runs in postfx.rs
//!   (`apply_taa`); this module is the CPU reference the
//!   shader mirrors and the tests pin.
//! - DRS: a continuous frame-time controller (deadband,
//!   asymmetric steps, per-scene scale memory) that owns
//!   `RenderQuality::render_scale` while adaptive quality is
//!   enabled. TAA accumulation at the render resolution is
//!   what absorbs scale changes; the composite bilinear-
//!   upscales to the output size.
//! - Benchmark profile identity: the full tuple (device
//!   fingerprint, game version, engine version, driver
//!   version, resolution, refresh) decides reuse — exact
//!   tuple reuses with zero benchmark time, partial matches
//!   seed-then-verify, anything else re-benchmarks (§10.1).
//! - Upscaler trait: the open interface Step 16 builds on.
//!   The shipped implementation is `TemporalUpscaler`
//!   (TAA accumulation at render res + bilinear present).
//!   It is NOT FSR, NOT a neural upscaler, and is never
//!   labeled as either; those replace this implementation
//!   behind the same trait when they land.
//!
//! Zero dependencies, like the rest of the core: the wgpu
//! backend and adaptive.rs consume this; nothing here knows
//! about GPU types.

use crate::mesh::{mat_mul, Camera3d, Mat4};
use std::collections::HashMap;

// ------------------------------------------------------------------
// TAA jitter + resolve policy
// ------------------------------------------------------------------

/// Radical inverse (van der Corput) in `base`. Index 0 maps
/// to 0; the jitter sequence starts at 1.
pub fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    while index > 0 {
        f /= base as f32;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// Jitter phases per cycle. 8 at native resolution covers
/// the pixel grid well; upscaling wants more phases to
/// cover the output grid, hence the scale-aware count.
pub fn jitter_phase_count(render_scale: f32) -> u32 {
    if render_scale >= 0.99 {
        8
    } else if render_scale >= 0.7 {
        16
    } else {
        32
    }
}

/// Halton(2,3) jitter for a frame, in pixels, centred to
/// [-0.5, 0.5). Deterministic in `frame_index` so replays
/// and benchmarks reproduce exactly.
pub fn jitter_offset_pixels(frame_index: u64, phase_count: u32) -> [f32; 2] {
    let phases = phase_count.max(1) as u64;
    let i = (frame_index % phases) as u32 + 1;
    [halton(i, 2) - 0.5, halton(i, 3) - 0.5]
}

/// View-projection with the projection jittered by a
/// sub-pixel offset. Clip x/y gain `jitter_ndc * w`: in the
/// column-major Mat4 the projection's m[8]/m[9] multiply
/// view z (= -w for this projection), so they take the
/// negated NDC offset. Velocity must be computed from the
/// UNjittered matrices (wgpu_backend carries a separate
/// velocity MVP) or reprojection inherits the jitter.
pub fn jittered_view_proj(
    camera: &Camera3d,
    aspect: f32,
    jitter_px: [f32; 2],
    width: u32,
    height: u32,
) -> Mat4 {
    let mut proj = camera.proj_matrix(aspect);
    // NDC spans 2 units across the viewport; y flips because
    // NDC y is up and pixel y is down.
    proj[8] -= 2.0 * jitter_px[0] / width.max(1) as f32;
    proj[9] += 2.0 * jitter_px[1] / height.max(1) as f32;
    mat_mul(&proj, &camera.view_matrix())
}

/// Where was this pixel last frame? Velocity is the engine
/// convention: NDC delta current-prev (mesh::velocity_ndc).
/// uv.x = ndc.x/2 + 0.5, uv.y = 0.5 - ndc.y/2, hence
/// prev_uv = cur_uv + (-vel.x, +vel.y) / 2. The y sign is
/// the whole game here; the tests pin it.
pub fn reproject_uv(current_uv: [f32; 2], velocity_ndc: [f32; 2]) -> [f32; 2] {
    [
        current_uv[0] - velocity_ndc[0] * 0.5,
        current_uv[1] + velocity_ndc[1] * 0.5,
    ]
}

pub fn uv_inside(uv: [f32; 2]) -> bool {
    (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1])
}

/// Resolve tunables. `base_history_weight` is the quality
/// knob (RenderQuality::taa_history_weight); the rest are
/// artistic constants shared by CPU reference and shader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaaSettings {
    pub base_history_weight: f32,
    /// Frames to ramp 0 -> base weight after a reset/cut.
    pub warmup_frames: u32,
    /// Relative depth difference that fully rejects history.
    pub depth_rel_threshold: f32,
    /// UV-space speed where velocity trust bottoms out.
    pub max_velocity_uv: f32,
}

impl Default for TaaSettings {
    fn default() -> Self {
        TaaSettings {
            base_history_weight: 0.92,
            warmup_frames: 8,
            depth_rel_threshold: 0.05,
            max_velocity_uv: 0.25,
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Disocclusion trust in [0,1]: 1 = history trustworthy,
/// 0 = history belongs to a different surface. Relative
/// depth difference is scale-free. Sky/invalid depth on
/// either side rejects (sky history is a clear colour, not
/// a surface). Fast motion only softens (floor 0.15):
/// depth mismatch is the hard reject.
pub fn history_trust(
    current_depth: f32,
    history_depth: f32,
    velocity_uv: [f32; 2],
    settings: &TaaSettings,
) -> f32 {
    if current_depth <= 0.0
        || current_depth > 10000.0
        || history_depth <= 0.0
        || history_depth > 10000.0
    {
        return 0.0;
    }
    let rel = (current_depth - history_depth).abs() / current_depth.max(history_depth);
    let depth_trust = 1.0
        - smoothstep(
            settings.depth_rel_threshold * 0.5,
            settings.depth_rel_threshold,
            rel,
        );
    let speed = (velocity_uv[0] * velocity_uv[0] + velocity_uv[1] * velocity_uv[1]).sqrt();
    let vel_trust = 1.0
        - smoothstep(
            settings.max_velocity_uv * 0.7,
            settings.max_velocity_uv,
            speed,
        );
    depth_trust.min(vel_trust.max(0.15)).clamp(0.0, 1.0)
}

/// Blend weight: warmup ramp x trust x luminance-agreement.
/// A large luminance disagreement (flash, lighting change)
/// trusts history less so the image reacts, not lags.
pub fn history_weight(
    settings: &TaaSettings,
    frames_since_reset: u32,
    trust: f32,
    current: [f32; 3],
    history_clamped: [f32; 3],
) -> f32 {
    let warmup = if settings.warmup_frames == 0 {
        1.0
    } else {
        (frames_since_reset as f32 / settings.warmup_frames as f32).clamp(0.0, 1.0)
    };
    let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let lum_diff = (lum(current) - lum(history_clamped)).abs();
    let lum_factor = 1.0 - 0.5 * smoothstep(0.25, 1.5, lum_diff);
    (settings.base_history_weight.clamp(0.0, 0.98) * warmup * trust.clamp(0.0, 1.0) * lum_factor)
        .clamp(0.0, 0.98)
}

/// Clip `c` toward the neighbourhood AABB centre along the
/// ray centre->c (Karis neighbourhood clipping): preserves
/// hue better than a per-channel clamp at box corners.
pub fn clip_to_neighborhood(c: [f32; 3], neighborhood: &[[f32; 3]]) -> [f32; 3] {
    if neighborhood.is_empty() {
        return c;
    }
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for s in neighborhood {
        for i in 0..3 {
            min[i] = min[i].min(s[i]);
            max[i] = max[i].max(s[i]);
        }
    }
    let center = [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ];
    let half = [
        (max[0] - min[0]) * 0.5 + 1e-4,
        (max[1] - min[1]) * 0.5 + 1e-4,
        (max[2] - min[2]) * 0.5 + 1e-4,
    ];
    let d = [c[0] - center[0], c[1] - center[1], c[2] - center[2]];
    let mut t = 1.0f32;
    for i in 0..3 {
        if d[i].abs() > 1e-6 {
            t = t.min(half[i] / d[i].abs());
        }
    }
    if t >= 1.0 {
        c
    } else {
        [
            center[0] + d[0] * t,
            center[1] + d[1] * t,
            center[2] + d[2] * t,
        ]
    }
}

/// Full CPU reference resolve for one pixel; the WGSL in
/// postfx.rs implements the same math. Caller checks
/// `uv_inside(reproject_uv(..))` and passes trust 0 when
/// the reprojected position leaves the frame.
pub fn resolve_pixel(
    settings: &TaaSettings,
    current: [f32; 3],
    history: [f32; 3],
    neighborhood: &[[f32; 3]],
    current_depth: f32,
    history_depth: f32,
    velocity_ndc: [f32; 2],
    frames_since_reset: u32,
) -> [f32; 3] {
    let history_clamped = clip_to_neighborhood(history, neighborhood);
    let velocity_uv = [velocity_ndc[0] * 0.5, -velocity_ndc[1] * 0.5];
    let trust = history_trust(current_depth, history_depth, velocity_uv, settings);
    let w = history_weight(
        settings,
        frames_since_reset,
        trust,
        current,
        history_clamped,
    );
    [
        current[0] + (history_clamped[0] - current[0]) * w,
        current[1] + (history_clamped[1] - current[1]) * w,
        current[2] + (history_clamped[2] - current[2]) * w,
    ]
}

// ------------------------------------------------------------------
// Dynamic resolution scaling
// ------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrsConfig {
    pub target_frame_ms: f32,
    pub min_scale: f32,
    pub max_scale: f32,
    /// Fraction of target treated as on-target (no move).
    pub deadband_frac: f32,
    /// Max scale decrease per adjustment (fast down:
    /// stutter is visible now).
    pub max_step_down: f32,
    /// Max scale increase per adjustment (slow recovery: a
    /// too-eager climb re-enters stutter).
    pub max_step_up: f32,
    /// Frames between adjustments (lets a change be measured).
    pub adjust_interval_frames: u32,
    pub ema_alpha: f32,
}

impl Default for DrsConfig {
    fn default() -> Self {
        DrsConfig {
            target_frame_ms: 33.3,
            // v0.21.0: 0.67 floor (was 0.5 — half-res
            // bilinear was the Hero blur; feature cost
            // sheds first now, CAS sharpening in composite).
            min_scale: 0.67,
            max_scale: 1.0,
            deadband_frac: 0.06,
            // v0.21.1: dwell + small steps. Adjusting every
            // 4 frames changed render size constantly, which
            // invalidated TAA history (size-keyed) and left
            // no AA at all while adapting (GF65 UHD 630).
            max_step_down: 0.04,
            max_step_up: 0.02,
            adjust_interval_frames: 15,
            ema_alpha: 0.15,
        }
    }
}

/// Refresh-locked target: highest clean divisor of the
/// refresh rate the device plausibly holds; VRR takes the
/// refresh rate itself (continuous frame pacing).
pub fn choose_target_fps(refresh_hz: f32, vrr: bool, measured_fps: f32) -> f32 {
    if vrr {
        return refresh_hz;
    }
    for divisor in [1.0f32, 2.0, 3.0, 4.0] {
        let candidate = refresh_hz / divisor;
        if measured_fps >= candidate * 0.92 {
            return candidate;
        }
    }
    refresh_hz / 4.0
}

/// Render resolution for a scale, even-aligned, never zero
/// and never above the display size.
pub fn scaled_resolution(display_w: u32, display_h: u32, scale: f32) -> (u32, u32) {
    let align = |v: u32, s: f32| -> u32 {
        let n = ((v as f32 * s).round() as u32).clamp(2, v.max(2));
        if n % 2 == 1 && n > 2 {
            n - 1
        } else {
            n
        }
    };
    (align(display_w, scale), align(display_h, scale))
}

/// Continuous render-scale controller. Per-scene memory:
/// returning to a heavy district starts near the scale
/// that worked there instead of re-discovering it through
/// stutter.
pub struct DrsController {
    pub config: DrsConfig,
    scale: f32,
    ema_frame_ms: Option<f32>,
    frames_since_adjust: u32,
    current_scene: Option<String>,
    scene_history: HashMap<String, f32>,
    pub adjustments: u64,
}

impl DrsController {
    pub fn new(config: DrsConfig, initial_scale: f32) -> Self {
        DrsController {
            scale: initial_scale.clamp(config.min_scale, config.max_scale),
            config,
            ema_frame_ms: None,
            frames_since_adjust: 0,
            current_scene: None,
            scene_history: HashMap::new(),
            adjustments: 0,
        }
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }
    pub fn ema_frame_ms(&self) -> Option<f32> {
        self.ema_frame_ms
    }
    pub fn remembered_scale(&self, scene: &str) -> Option<f32> {
        self.scene_history.get(scene).copied()
    }
    /// Hard reset (adaptive disabled / ceiling change):
    /// scale returns to the given value, memory kept.
    pub fn reset_to(&mut self, scale: f32) {
        self.scale = scale.clamp(self.config.min_scale, self.config.max_scale);
        self.ema_frame_ms = None;
        self.frames_since_adjust = 0;
    }

    /// Feed one measured frame; returns the scale to render
    /// the next frame at.
    pub fn update(&mut self, frame_ms: f32, scene_id: &str) -> f32 {
        if self.current_scene.as_deref() != Some(scene_id) {
            if let Some(prev) = self.current_scene.take() {
                self.scene_history.insert(prev, self.scale);
            }
            if let Some(remembered) = self.scene_history.get(scene_id).copied() {
                // Blend toward memory, don't snap: the scene
                // may have changed since it was remembered.
                self.scale = (self.scale * 0.35 + remembered * 0.65)
                    .clamp(self.config.min_scale, self.config.max_scale);
            }
            self.current_scene = Some(scene_id.to_string());
            self.ema_frame_ms = None;
            self.frames_since_adjust = 0;
        }
        if frame_ms.is_finite() && frame_ms > 0.0 {
            let a = self.config.ema_alpha;
            self.ema_frame_ms = Some(match self.ema_frame_ms {
                None => frame_ms,
                Some(ema) => ema + (frame_ms - ema) * a,
            });
        }
        self.frames_since_adjust += 1;
        if self.frames_since_adjust < self.config.adjust_interval_frames.max(1) {
            return self.scale;
        }
        self.frames_since_adjust = 0;
        let Some(ema) = self.ema_frame_ms else {
            return self.scale;
        };
        let ratio = ema / self.config.target_frame_ms.max(1.0);
        if (ratio - 1.0).abs() <= self.config.deadband_frac {
            return self.scale;
        }
        // Pixel cost scales ~scale^2: ideal correction is
        // sqrt(1/ratio), clamped asymmetrically.
        let ideal = self.scale * (1.0 / ratio).sqrt();
        let delta = ideal - self.scale;
        let clamped = if delta < 0.0 {
            // v0.20.0: severe over-budget (>2x target) steps
            // twice as fast — 1.0->0.5 in ~14 frames not 28.
            let cap = if ratio > 2.0 {
                self.config.max_step_down * 2.0
            } else {
                self.config.max_step_down
            };
            delta.max(-cap)
        } else {
            delta.min(self.config.max_step_up)
        };
        // Quantize to a 0.025 grid so render size (and TAA
        // history) stays stable between adjustments.
        let new_scale = ((self.scale + clamped) / 0.025).round() * 0.025;
        let new_scale = new_scale.clamp(self.config.min_scale, self.config.max_scale);
        if (new_scale - self.scale).abs() > 1e-5 {
            self.adjustments += 1;
        }
        self.scale = new_scale;
        self.scene_history.insert(scene_id.to_string(), self.scale);
        self.scale
    }

    /// Pinned at min scale and still over budget: the signal
    /// for the adaptive layer to degrade quality knobs,
    /// not resolution.
    pub fn saturated_low(&self) -> bool {
        self.scale <= self.config.min_scale + 1e-4
            && self
                .ema_frame_ms
                .map(|ema| ema > self.config.target_frame_ms * (1.0 + self.config.deadband_frac))
                .unwrap_or(false)
    }
}

// ------------------------------------------------------------------
// Benchmark profile identity (Step 22 / §10.1)
// ------------------------------------------------------------------

/// Full profile identity. Any component change re-benchmarks
/// (or seed-then-verifies); device-only keying is the
/// refused shortcut.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProfileKey {
    pub device_fingerprint: String,
    pub game_version: String,
    pub engine_version: String,
    pub driver_version: String,
    pub resolution: (u32, u32),
    pub refresh_hz: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchKind {
    Exact,
    /// Same device+resolution+refresh, version/driver moved.
    Seedable,
    None,
}

impl ProfileKey {
    pub fn match_kind(&self, other: &ProfileKey) -> MatchKind {
        if self == other {
            MatchKind::Exact
        } else if self.device_fingerprint == other.device_fingerprint
            && self.resolution == other.resolution
            && self.refresh_hz == other.refresh_hz
        {
            MatchKind::Seedable
        } else {
            MatchKind::None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReuseDecision {
    /// Exact tuple: zero benchmark time.
    Reuse,
    /// Partial match: seed from it, verify with a short run.
    SeedThenVerify,
    /// No usable profile: full first-run benchmark.
    Benchmark,
}

pub fn reuse_decision(kind: MatchKind) -> ReuseDecision {
    match kind {
        MatchKind::Exact => ReuseDecision::Reuse,
        MatchKind::Seedable => ReuseDecision::SeedThenVerify,
        MatchKind::None => ReuseDecision::Benchmark,
    }
}

/// Measured per-system frame costs from a benchmark run
/// (ms). Tier assignment reads these, never spec lookup.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameCosts {
    pub scene_ms: f32,
    pub post_ms: f32,
    pub shadow_ms: f32,
    pub cpu_ms: f32,
}

impl FrameCosts {
    pub fn frame_ms(&self) -> f32 {
        self.scene_ms.max(self.cpu_ms) + self.post_ms + self.shadow_ms
    }
    pub fn cpu_bound(&self) -> bool {
        self.cpu_ms > self.scene_ms + self.post_ms + self.shadow_ms
    }
}

/// Tier (0/1/2, light::RenderQuality) from measured cost
/// vs target: comfortable headroom earns tier 2, near
/// target tier 1, over target tier 0 (DRS + adaptive walk
/// from there; the tier is a seed, not a verdict).
pub fn assign_tier(costs: &FrameCosts, target_ms: f32) -> u8 {
    let frame = costs.frame_ms();
    if frame <= target_ms * 0.55 {
        2
    } else if frame <= target_ms * 1.05 {
        1
    } else {
        0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceProfile {
    pub key: ProfileKey,
    pub tier: u8,
    pub initial_render_scale: f32,
    pub costs: FrameCosts,
}

/// In-memory profile store. Persistence (portable open
/// format on disk) is the daemon's job; identity/reuse
/// logic lives here so every host decides identically.
#[derive(Default)]
pub struct ProfileStore {
    profiles: Vec<DeviceProfile>,
}

impl ProfileStore {
    pub fn new() -> Self {
        ProfileStore {
            profiles: Vec::new(),
        }
    }
    pub fn insert(&mut self, profile: DeviceProfile) {
        if let Some(slot) = self.profiles.iter_mut().find(|p| p.key == profile.key) {
            *slot = profile;
        } else {
            self.profiles.push(profile);
        }
    }
    pub fn len(&self) -> usize {
        self.profiles.len()
    }
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }
    /// Best decision for `key`: exact beats seedable beats
    /// benchmark, regardless of insertion order.
    pub fn lookup(&self, key: &ProfileKey) -> (ReuseDecision, Option<&DeviceProfile>) {
        let mut seedable: Option<&DeviceProfile> = None;
        for p in &self.profiles {
            match p.key.match_kind(key) {
                MatchKind::Exact => return (ReuseDecision::Reuse, Some(p)),
                MatchKind::Seedable => seedable = Some(p),
                MatchKind::None => {}
            }
        }
        match seedable {
            Some(p) => (ReuseDecision::SeedThenVerify, Some(p)),
            None => (ReuseDecision::Benchmark, None),
        }
    }
}

// ------------------------------------------------------------------
// Open upscaler interface (Step 16 baseline)
// ------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpscaleQuality {
    Native,
    Quality,
    Balanced,
    Performance,
}

impl UpscaleQuality {
    pub fn render_scale(&self) -> f32 {
        match self {
            UpscaleQuality::Native => 1.0,
            UpscaleQuality::Quality => 0.67,
            UpscaleQuality::Balanced => 0.58,
            UpscaleQuality::Performance => 0.5,
        }
    }
}

/// Inputs every temporal upscaler consumes. Reactive masks
/// (particles/transparency/HUD) are declared now so the
/// FSR/neural implementations slot in without an API break;
/// the baseline ignores them (honest: it has no per-pixel
/// reactivity beyond TAA trust).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UpscalerInputs {
    pub display_w: u32,
    pub display_h: u32,
    pub quality: UpscaleQuality,
    pub jitter_px: [f32; 2],
    pub exposure: f32,
    pub has_velocity: bool,
    pub has_depth: bool,
    pub has_reactive_mask: bool,
}

impl UpscalerInputs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.display_w == 0 || self.display_h == 0 {
            return Err("display size is zero");
        }
        if !self.has_velocity {
            return Err("temporal upscaling requires a velocity buffer");
        }
        if !self.has_depth {
            return Err("temporal upscaling requires depth");
        }
        Ok(())
    }
    pub fn render_resolution(&self) -> (u32, u32) {
        scaled_resolution(self.display_w, self.display_h, self.quality.render_scale())
    }
}

/// The open upscaler contract. Implementations: today
/// `TemporalUpscaler`; Step 16 adds the FSR 3.1 WGSL port
/// and later the Sevyn neural model behind this trait.
pub trait Upscaler {
    fn name(&self) -> &'static str;
    /// True only for a learned model. Never claim neural
    /// for an analytical accumulator.
    fn is_neural(&self) -> bool;
    fn render_scale(&self, quality: UpscaleQuality) -> f32 {
        quality.render_scale()
    }
}

/// Shipped baseline: TAA temporal accumulation at render
/// resolution + bilinear composite upscale. Real temporal
/// reconstruction; not FSR, not neural.
pub struct TemporalUpscaler;

impl Upscaler for TemporalUpscaler {
    fn name(&self) -> &'static str {
        "sevyn-temporal (TAA accumulation + bilinear present)"
    }
    fn is_neural(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_and_jitter_are_subpixel_and_deterministic() {
        assert!((halton(1, 2) - 0.5).abs() < 1e-6);
        assert!((halton(2, 2) - 0.25).abs() < 1e-6);
        assert!((halton(1, 3) - 1.0 / 3.0).abs() < 1e-6);
        for frame in 0..64u64 {
            let j = jitter_offset_pixels(frame, 8);
            assert!(
                j[0] >= -0.5 && j[0] < 0.5 && j[1] >= -0.5 && j[1] < 0.5,
                "{j:?}"
            );
            assert_eq!(j, jitter_offset_pixels(frame, 8), "deterministic");
        }
        assert_eq!(jitter_phase_count(1.0), 8);
        assert_eq!(jitter_phase_count(0.67), 32);
        assert_eq!(jitter_phase_count(0.85), 16);
    }

    #[test]
    fn jittered_projection_shifts_clip_by_jitter_times_w() {
        let cam = Camera3d::new([0.0, 0.0, 5.0], [0.0, 0.0, 0.0], 60.0);
        let plain = cam.view_proj(1.0);
        let jittered = jittered_view_proj(&cam, 1.0, [0.25, -0.5], 100, 100);
        // Origin clip gains jitter_ndc * w on x and
        // -jitter_ndc * w on y (pixel y is down).
        let pc = crate::mesh::mat_clip_point(&plain, [0.0, 0.0, 0.0]);
        let jc = crate::mesh::mat_clip_point(&jittered, [0.0, 0.0, 0.0]);
        assert!(
            (jc[0] - pc[0] - (2.0 * 0.25 / 100.0) * pc[3]).abs() < 1e-5,
            "{jc:?} vs {pc:?}"
        );
        assert!(
            (jc[1] - pc[1] + (2.0 * -0.5 / 100.0) * pc[3]).abs() < 1e-5,
            "{jc:?} vs {pc:?}"
        );
        assert_eq!(jc[2], pc[2]);
        assert_eq!(jittered[2], plain[2]);
        assert_eq!(jittered[10], plain[10]);
        assert!(jittered[8] != plain[8] || jittered[9] != plain[9]);
    }

    #[test]
    fn reprojection_sign_convention() {
        // Object moved right + up on screen: NDC delta
        // (+0.2, +0.1). Previous uv is left and DOWN in uv
        // (uv y grows downward): (0.5-0.1, 0.5+0.05).
        let prev = reproject_uv([0.5, 0.5], [0.2, 0.1]);
        assert!((prev[0] - 0.4).abs() < 1e-6, "{prev:?}");
        assert!((prev[1] - 0.55).abs() < 1e-6, "{prev:?}");
        assert!(uv_inside(prev));
        assert!(!uv_inside(reproject_uv([0.01, 0.5], [0.2, 0.0])));
    }

    #[test]
    fn trust_rejects_disocclusion_and_sky() {
        let s = TaaSettings::default();
        assert_eq!(history_trust(10.0, 10.0, [0.0, 0.0], &s), 1.0);
        assert_eq!(
            history_trust(10.0, 20.0, [0.0, 0.0], &s),
            0.0,
            "depth jump rejects"
        );
        assert_eq!(
            history_trust(30000.0, 30000.0, [0.0, 0.0], &s),
            0.0,
            "sky rejects"
        );
        let fast = history_trust(10.0, 10.0, [0.5, 0.0], &s);
        assert!(
            fast >= 0.15 && fast < 0.5,
            "fast motion softens only: {fast}"
        );
    }

    #[test]
    fn resolve_clips_history_and_warms_up() {
        let s = TaaSettings::default();
        let neighborhood = [[0.2, 0.2, 0.2], [0.4, 0.4, 0.4]];
        // Wild history (stale bright object) clips into the box.
        let out = resolve_pixel(
            &s,
            [0.3; 3],
            [10.0; 3],
            &neighborhood,
            10.0,
            10.0,
            [0.0, 0.0],
            100,
        );
        assert!(out[0] <= 0.41, "clipped: {out:?}");
        // Frame 0 after reset: no history at all.
        let out0 = resolve_pixel(
            &s,
            [0.3; 3],
            [0.4; 3],
            &neighborhood,
            10.0,
            10.0,
            [0.0, 0.0],
            0,
        );
        assert_eq!(out0, [0.3; 3]);
        // Steady state accumulates toward history.
        let steady = resolve_pixel(
            &s,
            [0.3; 3],
            [0.4; 3],
            &neighborhood,
            10.0,
            10.0,
            [0.0, 0.0],
            100,
        );
        assert!(steady[0] > 0.38, "accumulates: {steady:?}");
    }

    fn run_drs(c: &mut DrsController, ms: f32, scene: &str, frames: u32) -> f32 {
        let mut s = c.scale();
        for _ in 0..frames {
            s = c.update(ms, scene);
        }
        s
    }

    #[test]
    fn drs_drops_recovers_deadband_and_scene_memory() {
        let cfg = DrsConfig {
            target_frame_ms: 16.67,
            ..Default::default()
        };
        let mut c = DrsController::new(cfg, 1.0);
        let heavy = run_drs(&mut c, 30.0, "neon", 200);
        assert!(heavy < 0.8 && heavy >= 0.67, "drops to 0.67 floor: {heavy}");
        let light = run_drs(&mut c, 8.0, "outskirts", 400);
        assert!(light > heavy + 0.1, "recovers: {light}");
        let back = c.update(16.7, "neon");
        assert!(
            back < 0.85 && back < light - 0.1,
            "scene memory recalled (blend toward {heavy}): {back}"
        );
        // Deadband: on-target frames move nothing.
        let mut d = DrsController::new(cfg, 0.9);
        assert_eq!(run_drs(&mut d, 16.67 * 1.03, "city", 200), 0.9);
        assert_eq!(d.adjustments, 0);
        // Garbage frame times ignored.
        for bad in [f32::NAN, -1.0, 0.0, f32::INFINITY] {
            d.update(bad, "city");
        }
        assert_eq!(d.scale(), 0.9);
    }

    #[test]
    fn drs_saturation_and_target_selection() {
        let cfg = DrsConfig {
            target_frame_ms: 16.67,
            ..Default::default()
        };
        let mut c = DrsController::new(cfg, 0.55);
        run_drs(&mut c, 40.0, "city", 300);
        assert_eq!(c.scale(), 0.67, "0.67 floor");
        assert!(c.saturated_low());
        assert_eq!(choose_target_fps(120.0, true, 40.0), 120.0);
        assert_eq!(choose_target_fps(120.0, false, 70.0), 60.0);
        assert_eq!(choose_target_fps(60.0, false, 10.0), 15.0);
        assert_eq!(scaled_resolution(1920, 1080, 0.5), (960, 540));
        assert_eq!(scaled_resolution(1920, 1080, 1.0), (1920, 1080));
    }

    fn key(driver: &str, res: (u32, u32)) -> ProfileKey {
        ProfileKey {
            device_fingerprint: "gf65-1660ti".into(),
            game_version: "underground-1.1.0".into(),
            engine_version: "0.11.0".into(),
            driver_version: driver.into(),
            resolution: res,
            refresh_hz: 60,
        }
    }

    #[test]
    fn profile_tuple_identity_decides_reuse() {
        let mut store = ProfileStore::new();
        assert_eq!(
            store.lookup(&key("535", (1920, 1080))).0,
            ReuseDecision::Benchmark
        );
        store.insert(DeviceProfile {
            key: key("535", (1920, 1080)),
            tier: 1,
            initial_render_scale: 0.85,
            costs: FrameCosts::default(),
        });
        // Exact tuple: reuse, zero benchmark.
        assert_eq!(
            store.lookup(&key("535", (1920, 1080))).0,
            ReuseDecision::Reuse
        );
        // Driver moved: seed-then-verify, never blind reuse.
        assert_eq!(
            store.lookup(&key("550", (1920, 1080))).0,
            ReuseDecision::SeedThenVerify
        );
        // Resolution moved: full benchmark.
        assert_eq!(
            store.lookup(&key("535", (1280, 720))).0,
            ReuseDecision::Benchmark
        );
        // Re-insert same key replaces, not duplicates.
        store.insert(DeviceProfile {
            key: key("535", (1920, 1080)),
            tier: 2,
            initial_render_scale: 1.0,
            costs: FrameCosts::default(),
        });
        assert_eq!(store.len(), 1);
        assert_eq!(store.lookup(&key("535", (1920, 1080))).1.unwrap().tier, 2);
    }

    #[test]
    fn tier_from_measured_costs_not_specs() {
        let cheap = FrameCosts {
            scene_ms: 4.0,
            post_ms: 1.0,
            shadow_ms: 1.0,
            cpu_ms: 2.0,
        };
        assert_eq!(assign_tier(&cheap, 16.67), 2);
        let mid = FrameCosts {
            scene_ms: 10.0,
            post_ms: 2.0,
            shadow_ms: 2.0,
            cpu_ms: 3.0,
        };
        assert_eq!(assign_tier(&mid, 16.67), 1);
        let heavy = FrameCosts {
            scene_ms: 25.0,
            post_ms: 4.0,
            shadow_ms: 3.0,
            cpu_ms: 5.0,
        };
        assert_eq!(assign_tier(&heavy, 16.67), 0);
        assert!(!heavy.cpu_bound());
        let cpu = FrameCosts {
            scene_ms: 2.0,
            post_ms: 1.0,
            shadow_ms: 0.0,
            cpu_ms: 30.0,
        };
        assert!(cpu.cpu_bound());
    }

    #[test]
    fn upscaler_contract_is_honest() {
        let up = TemporalUpscaler;
        assert!(!up.is_neural());
        assert!(up.name().contains("TAA"));
        let inputs = UpscalerInputs {
            display_w: 1920,
            display_h: 1080,
            quality: UpscaleQuality::Quality,
            jitter_px: [0.1, -0.2],
            exposure: 1.0,
            has_velocity: true,
            has_depth: true,
            has_reactive_mask: false,
        };
        assert!(inputs.validate().is_ok());
        let (w, h) = inputs.render_resolution();
        assert!(w < 1920 && h < 1080 && w % 2 == 0);
        let no_vel = UpscalerInputs {
            has_velocity: false,
            ..inputs
        };
        assert!(
            no_vel.validate().is_err(),
            "no velocity = no temporal upscale"
        );
    }
}
