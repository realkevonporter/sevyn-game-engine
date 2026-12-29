//! Adaptive quality controller (Kevon vision 2026-12-26:
//! the engine automatically chooses resolution/quality from
//! device capabilities — open, any machine).
//!
//! Model: the sender's RenderQuality is the CEILING. The
//! renderer owns an effective quality at or below it and
//! walks it down/up from the frame-time EMA:
//!
//! - Seed: the first effective quality is capped by adapter
//!   type (Cpu -> tier0 scales, Integrated -> tier1,
//!   Discrete/other -> the sender ceiling untouched), so a
//!   weak machine starts playable instead of stuttering its
//!   way down, and a strong one starts at full quality.
//! - Step down: EMA sustained above target*1.15 steps
//!   features down. v0.21.0 severity scaling: the worse the
//!   miss, the faster it sheds (ratio >3: verdict in 2
//!   frames, 3 rungs, 10-frame cooldown; ratio ~1.2: the
//!   old 45-frame verdict, 1 rung, 90-frame cooldown) —
//!   before this, DRS cratered resolution to 0.5 in ~14
//!   frames while the feature ladder needed ~855 frames to
//!   reach the floors, so Hero went blurry and Underground
//!   stayed slow (its cost is fixed draw/post work that
//!   resolution does not shed). DRS is gated to >=0.8 while
//!   ladder rungs remain and floored at 0.67 overall
//!   (composite CAS sharpening covers the rest): cost sheds
//!   BEFORE resolution does.
//!   in this order: planar scale -> volumetric steps/scale
//!   -> SSAO scale -> motion-blur samples -> spot shadow
//!   count/size (+ directional shadow size). Render scale
//!   is NOT a ladder rung: the DRS controller (temporal.rs)
//!   owns it continuously against the same target while
//!   adaptive+drs+TAA are on. Features step
//!   through the tier values toward the tier0 floor; nothing
//!   is ever disabled by adaptation (explicit sender 0 = off
//!   stays off; the pre-existing planar auto-off is the only
//!   adaptive off switch, and it is separate).
//! - Step up: EMA sustained below target*0.75 (hysteresis
//!   band vs the 1.15 down threshold, so no oscillation at
//!   the boundary) for UP_FRAMES frames steps features
//!   back up toward the ceiling, reverse order (planar
//!   last; render scale recovers through DRS). v0.24.0
//!   severity mirroring: large headroom (ratio < 0.35)
//!   recovers in fewer frames / more rungs / shorter
//!   cooldown, mirroring the step-down severity tiers;
//!   and the ladder never steps up while DRS scale is
//!   still below the ceiling render_scale — resolution
//!   recovers first, features second (stepping features up
//!   into a still-reduced scale re-enters the miss).
//! - Cooldown after every step (DOWN_COOLDOWN /
//!   UP_COOLDOWN frames) lets the EMA settle at the new
//!   cost before the next verdict.
//!
//! Pure logic, no GPU types: the wgpu backend feeds it the
//! same frame-ms sample the planar auto-off EMA uses
//! (readback path includes GPU wait; present path is CPU
//! submit only — GPU timestamp queries are not wired, an
//! honest limit documented in the README). Unit tests below
//! drive step down/up/hysteresis without an adapter.

use crate::light::{AdaptiveConfig, RenderQuality};
use crate::temporal::{
    assign_tier, DeviceProfile, DrsConfig, DrsController, FrameCosts, ProfileKey, ProfileStore,
    ReuseDecision,
};

/// Sustained over-target frames before a step down
/// (~1.5 s at 30 fps).
pub const DOWN_FRAMES: u32 = 45;
/// Sustained headroom frames before a step up (v0.24.0:
/// 90, was 240 — at 240 + UP_FACTOR 0.6 + 180-frame
/// cooldown, recovery from a transient hitch took ~15 s+
/// and quality visibly stayed cratered; severity tiers in
/// update() recover faster still under large headroom).
pub const UP_FRAMES: u32 = 90;
/// Frames to let the EMA settle after a step down.
pub const DOWN_COOLDOWN: u32 = 90;
/// Frames to let the EMA settle after a step up
/// (v0.24.0: 60, was 180).
pub const UP_COOLDOWN: u32 = 60;
/// Step down when EMA > target * DOWN_FACTOR.
pub const DOWN_FACTOR: f32 = 1.15;
/// Step up when EMA < target * UP_FACTOR (hysteresis vs
/// DOWN_FACTOR 1.15; v0.24.0: 0.75, was 0.6 — a machine
/// running at 0.7x target has real headroom and should
/// earn quality back, the 0.75..1.15 band still prevents
/// oscillation at the boundary).
pub const UP_FACTOR: f32 = 0.75;

/// Adapter class the seed is derived from. The wgpu backend
/// maps wgpu::DeviceType onto this; anything unknown is
/// treated as discrete-class (sender ceiling, adaptation
/// still protects it if it turns out slow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterClass {
    Cpu,
    Integrated,
    Discrete,
}

impl AdapterClass {
    /// Seed tier cap: Cpu -> tier0 scales, Integrated ->
    /// tier1, Discrete -> no cap (None = sender ceiling).
    pub fn seed_tier(&self) -> Option<u8> {
        match self {
            AdapterClass::Cpu => Some(0),
            AdapterClass::Integrated => Some(1),
            AdapterClass::Discrete => None,
        }
    }

    pub fn from_device_type_name(name: &str) -> Self {
        match name {
            "Cpu" => AdapterClass::Cpu,
            "IntegratedGpu" => AdapterClass::Integrated,
            _ => AdapterClass::Discrete,
        }
    }
}

/// Componentwise minimum of two qualities (the seed cap and
/// ceiling clamps). Explicit 0 (off) wins, as it should:
/// adaptation never re-enables a feature the sender turned
/// off, and never raises anything above the ceiling.
fn quality_min(a: RenderQuality, b: RenderQuality) -> RenderQuality {
    RenderQuality {
        // Tier stays the ceiling's label; the fields carry
        // the adaptation, not the tier number.
        tier: a.tier,
        ssao_scale: a.ssao_scale.min(b.ssao_scale),
        motion_blur_samples: a.motion_blur_samples.min(b.motion_blur_samples),
        planar_scale: a.planar_scale.min(b.planar_scale),
        volumetric_steps: a.volumetric_steps.min(b.volumetric_steps),
        volumetric_scale: a.volumetric_scale.min(b.volumetric_scale),
        shadow_map_size: a.shadow_map_size.min(b.shadow_map_size),
        spot_shadow_count: a.spot_shadow_count.min(b.spot_shadow_count),
        spot_shadow_size: a.spot_shadow_size.min(b.spot_shadow_size),
        render_scale: a.render_scale.min(b.render_scale),
        taa_enabled: a.taa_enabled && b.taa_enabled,
        taa_history_weight: a.taa_history_weight.min(b.taa_history_weight),
        clustered_enabled: a.clustered_enabled && b.clustered_enabled,
        max_cluster_lights: a.max_cluster_lights.min(b.max_cluster_lights),
        shadow_atlas_size: a.shadow_atlas_size.min(b.shadow_atlas_size),
        probe_gi_enabled: a.probe_gi_enabled && b.probe_gi_enabled,
        ssr_scale: a.ssr_scale.min(b.ssr_scale),
        ssr_steps: a.ssr_steps.min(b.ssr_steps),
    }
}

/// Next rung below `current` in a descending ladder, never
/// below `floor`. None when already at/below the floor
/// (including explicit-off 0 and ceilings under the floor).
fn next_lower_f32(current: f32, ladder: &[f32], floor: f32) -> Option<f32> {
    if current <= floor + 1e-6 {
        return None;
    }
    let next = ladder
        .iter()
        .copied()
        .filter(|v| *v < current - 1e-6)
        .fold(floor, f32::max);
    Some(next.max(floor))
}

fn next_lower_u32(current: u32, ladder: &[u32], floor: u32) -> Option<u32> {
    if current <= floor {
        return None;
    }
    let next = ladder
        .iter()
        .copied()
        .filter(|v| *v < current)
        .max()
        .unwrap_or(floor);
    Some(next.max(floor))
}

/// Next rung above `current` toward `ceiling`. None when
/// already at the ceiling (explicit-off 0 has ceiling 0).
fn next_higher_f32(current: f32, ladder: &[f32], ceiling: f32) -> Option<f32> {
    if current >= ceiling - 1e-6 {
        return None;
    }
    let next = ladder
        .iter()
        .copied()
        .filter(|v| *v > current + 1e-6)
        .fold(ceiling, f32::min);
    Some(next.min(ceiling))
}

fn next_higher_u32(current: u32, ladder: &[u32], ceiling: u32) -> Option<u32> {
    if current >= ceiling {
        return None;
    }
    let next = ladder
        .iter()
        .copied()
        .filter(|v| *v > current)
        .min()
        .unwrap_or(ceiling);
    Some(next.min(ceiling))
}

/// Tier0 floors: adaptation never goes below these (render
/// scale floor 0.67 is its own, v0.21.0 — 0.5 bilinear was
/// the Hero blur; tier presets keep it 1.0, only adaptation
/// or an explicit sender value lowers it).
fn floors() -> RenderQuality {
    RenderQuality::for_tier(0)
}

/// One step down in the documented order. Returns the
/// feature name stepped, or None at the floor everywhere.
fn step_down(q: &mut RenderQuality, allow_emergency: bool) -> Option<&'static str> {
    let f = floors();
    // SSR sheds first: most expensive per visible difference,
    // planar/env fallback already underneath it.
    let ssr_steps = next_lower_u32(q.ssr_steps, &[96, 64, 48, 24], f.ssr_steps);
    let ssr_scale = next_lower_f32(q.ssr_scale, &[1.0, 0.5], f.ssr_scale);
    if ssr_steps.is_some() || ssr_scale.is_some() {
        if let Some(v) = ssr_steps {
            q.ssr_steps = v;
        }
        if let Some(v) = ssr_scale {
            q.ssr_scale = v;
        }
        return Some("ssr");
    }
    if let Some(v) = next_lower_f32(q.planar_scale, &[1.0, 0.5], f.planar_scale) {
        q.planar_scale = v;
        return Some("planar");
    }
    let steps = next_lower_u32(q.volumetric_steps, &[40, 24, 16], f.volumetric_steps);
    let scale = next_lower_f32(q.volumetric_scale, &[1.0, 0.75, 0.5], f.volumetric_scale);
    if steps.is_some() || scale.is_some() {
        if let Some(v) = steps {
            q.volumetric_steps = v;
        }
        if let Some(v) = scale {
            q.volumetric_scale = v;
        }
        return Some("volumetric");
    }
    if let Some(v) = next_lower_f32(q.ssao_scale, &[1.0, 0.5, 0.25], f.ssao_scale) {
        q.ssao_scale = v;
        return Some("ssao");
    }
    if let Some(v) = next_lower_u32(
        q.motion_blur_samples,
        &[24, 16, 12, 8],
        f.motion_blur_samples,
    ) {
        q.motion_blur_samples = v;
        return Some("motion");
    }
    if let Some(v) = next_lower_u32(
        q.max_cluster_lights,
        &[128, 64, 32, 16],
        f.max_cluster_lights,
    ) {
        q.max_cluster_lights = v;
        return Some("cluster-lights");
    }
    let count = next_lower_u32(q.spot_shadow_count, &[8, 4, 2], f.spot_shadow_count);
    let atlas = next_lower_u32(
        q.shadow_atlas_size,
        &[4096, 2048, 1024],
        f.shadow_atlas_size,
    );
    let spot_size = next_lower_u32(q.spot_shadow_size, &[1024, 512], f.spot_shadow_size);
    let shadow_size = next_lower_u32(q.shadow_map_size, &[4096, 2048, 1024], f.shadow_map_size);
    if count.is_some() || spot_size.is_some() || shadow_size.is_some() || atlas.is_some() {
        if let Some(v) = count {
            q.spot_shadow_count = v;
        }
        if let Some(v) = atlas {
            q.shadow_atlas_size = v;
        }
        // Sizes follow the count to the tier pairings
        // (2+ maps keep 1024/2048; 1 map drops to the tier0
        // 512/1024). A custom ceiling already at count 1
        // still steps its oversized maps down.
        if q.spot_shadow_count <= 1 {
            q.spot_shadow_size = q.spot_shadow_size.min(f.spot_shadow_size.max(512));
            q.shadow_map_size = q.shadow_map_size.min(f.shadow_map_size.max(1024));
        } else if count.is_none() {
            if let Some(v) = spot_size {
                q.spot_shadow_size = v;
            }
            if let Some(v) = shadow_size {
                q.shadow_map_size = v;
            }
        }
        return Some("spot-shadows");
    }
    // v0.21.0 emergency rungs: only under a severe miss
    // (ratio > 2.5, caller-gated) and only after every
    // feature reached its tier0 floor, the expensive post
    // effects switch OFF in cost order instead of letting
    // resolution crater below 0.67. Explicit sender-off
    // (already 0) is untouched, and step_up restores each
    // effect toward the ceiling when headroom returns —
    // this is a load valve, not a quality verdict. Mild
    // misses never reach here: floors are their bottom.
    if allow_emergency {
        if q.ssr_scale > 0.0 || q.ssr_steps > 0 {
            q.ssr_scale = 0.0;
            q.ssr_steps = 0;
            return Some("ssr-off");
        }
        if q.planar_scale > 0.0 {
            q.planar_scale = 0.0;
            return Some("planar-off");
        }
        if q.volumetric_steps > 0 || q.volumetric_scale > 0.0 {
            q.volumetric_steps = 0;
            q.volumetric_scale = 0.0;
            return Some("volumetric-off");
        }
        if q.motion_blur_samples > 0 {
            q.motion_blur_samples = 0;
            return Some("motion-off");
        }
        if q.ssao_scale > 0.0 {
            q.ssao_scale = 0.0;
            return Some("ssao-off");
        }
    }
    // Render scale is NOT a ladder rung: DRS owns it
    // (gated 0.8 while rungs remain, floored 0.67).
    None
}

/// One step up toward the ceiling, reverse order.
fn step_up(q: &mut RenderQuality, ceiling: &RenderQuality) -> Option<&'static str> {
    // Render scale recovers through DRS, not this ladder.
    let count = next_higher_u32(q.spot_shadow_count, &[2, 4, 8], ceiling.spot_shadow_count);
    let atlas = next_higher_u32(
        q.shadow_atlas_size,
        &[1024, 2048, 4096],
        ceiling.shadow_atlas_size,
    );
    let spot_size = next_higher_u32(q.spot_shadow_size, &[512, 1024], ceiling.spot_shadow_size);
    let shadow_size = next_higher_u32(
        q.shadow_map_size,
        &[1024, 2048, 4096],
        ceiling.shadow_map_size,
    );
    if count.is_some() || spot_size.is_some() || shadow_size.is_some() || atlas.is_some() {
        if let Some(v) = count {
            q.spot_shadow_count = v;
        }
        if let Some(v) = atlas {
            q.shadow_atlas_size = v;
        }
        if let Some(v) = spot_size {
            q.spot_shadow_size = v;
        }
        if let Some(v) = shadow_size {
            q.shadow_map_size = v;
        }
        return Some("spot-shadows");
    }
    if let Some(v) = next_higher_u32(
        q.motion_blur_samples,
        &[8, 12, 16, 24],
        ceiling.motion_blur_samples,
    ) {
        q.motion_blur_samples = v;
        return Some("motion");
    }
    if let Some(v) = next_higher_f32(q.ssao_scale, &[0.25, 0.5, 1.0], ceiling.ssao_scale) {
        q.ssao_scale = v;
        return Some("ssao");
    }
    let steps = next_higher_u32(q.volumetric_steps, &[16, 24, 40], ceiling.volumetric_steps);
    let scale = next_higher_f32(
        q.volumetric_scale,
        &[0.5, 0.75, 1.0],
        ceiling.volumetric_scale,
    );
    if steps.is_some() || scale.is_some() {
        if let Some(v) = steps {
            q.volumetric_steps = v;
        }
        if let Some(v) = scale {
            q.volumetric_scale = v;
        }
        return Some("volumetric");
    }
    if let Some(v) = next_higher_f32(q.planar_scale, &[0.5, 1.0], ceiling.planar_scale) {
        q.planar_scale = v;
        return Some("planar");
    }
    if let Some(v) = next_higher_u32(
        q.max_cluster_lights,
        &[16, 32, 64, 128],
        ceiling.max_cluster_lights,
    ) {
        q.max_cluster_lights = v;
        return Some("cluster-lights");
    }
    let ssr_steps = next_higher_u32(q.ssr_steps, &[24, 48, 64, 96], ceiling.ssr_steps);
    let ssr_scale = next_higher_f32(q.ssr_scale, &[0.5, 1.0], ceiling.ssr_scale);
    if ssr_steps.is_some() || ssr_scale.is_some() {
        if let Some(v) = ssr_steps {
            q.ssr_steps = v;
        }
        if let Some(v) = ssr_scale {
            q.ssr_scale = v;
        }
        return Some("ssr");
    }
    None
}

/// Snapshot for stats/STATUS.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveState {
    pub enabled: bool,
    pub target_ms: f32,
    pub ema_ms: Option<f32>,
    pub seed_tier: Option<u8>,
    pub ceiling: RenderQuality,
    pub effective: RenderQuality,
    pub steps_down: u64,
    pub steps_up: u64,
    pub cooldown_frames: u32,
    /// Last feature stepped ("planar", "ssao", ...).
    pub last_step: Option<&'static str>,
    /// DRS continuous render scale (temporal.rs); equals
    /// effective.render_scale while DRS is active.
    pub drs_scale: f32,
    pub drs_saturated_low: bool,
    pub drs_adjustments: u64,
}

pub struct AdaptiveQuality {
    seed_tier: Option<u8>,
    config: AdaptiveConfig,
    ceiling: Option<RenderQuality>,
    effective: Option<RenderQuality>,
    ema_ms: Option<f32>,
    over_frames: u32,
    under_frames: u32,
    cooldown_frames: u32,
    steps_down: u64,
    steps_up: u64,
    last_step: Option<&'static str>,
    drs: DrsController,
    scene_id: String,
    profiles: ProfileStore,
}

impl AdaptiveQuality {
    pub fn new(class: AdapterClass) -> Self {
        AdaptiveQuality {
            seed_tier: class.seed_tier(),
            config: AdaptiveConfig::default(),
            ceiling: None,
            effective: None,
            ema_ms: None,
            over_frames: 0,
            under_frames: 0,
            cooldown_frames: 0,
            steps_down: 0,
            steps_up: 0,
            last_step: None,
            drs: DrsController::new(DrsConfig::default(), 1.0),
            scene_id: "default".to_string(),
            profiles: ProfileStore::new(),
        }
    }

    /// Per-frame sender ceiling + config. Returns the
    /// effective quality to render this frame with.
    ///
    /// First frame (or re-enable after being disabled):
    /// effective = ceiling capped by the adapter seed.
    /// Ceiling lowered below effective: clamp immediately.
    /// Ceiling raised: effective stays and earns its way up
    /// through headroom steps. Disabled: effective = ceiling
    /// exactly (deterministic frames, screenshots, tests).
    pub fn configure(&mut self, ceiling: RenderQuality, config: AdaptiveConfig) -> RenderQuality {
        let ceiling = ceiling.clamped();
        let config = config.clamped();
        let was_enabled = self.config.enabled && self.effective.is_some();
        self.config = config;
        self.ceiling = Some(ceiling);
        let effective = match (config.enabled, self.effective) {
            (false, _) => ceiling,
            (true, None) => self.seeded(ceiling),
            (true, Some(_)) if !was_enabled => self.seeded(ceiling),
            (true, Some(eff)) => quality_min(eff, ceiling),
        };
        let mut effective = effective;
        effective.tier = ceiling.tier;
        // TAA switch/weight are sender intent, not cost:
        // adaptation never toggles them.
        effective.taa_enabled = ceiling.taa_enabled;
        effective.taa_history_weight = ceiling.taa_history_weight;
        // DRS owns render_scale while adaptive+drs+taa are
        // on (TAA accumulation absorbs scale changes; without
        // TAA a moving scale shimmers, so DRS stands down).
        // The ceiling still caps it: DRS never renders above
        // what the sender asked for.
        if config.enabled && config.drs_enabled && ceiling.taa_enabled {
            self.drs.config.target_frame_ms = config.target_ms;
            self.drs.config.max_scale = ceiling.render_scale;
            // v0.21.0: resolution sheds LAST. While feature
            // rungs remain above the tier0 floors, DRS may
            // only dip to 0.8; once the ladder is exhausted
            // it may reach the 0.67 floor. An explicit sender
            // ceiling below either bound wins.
            let mut probe = effective;
            let severe = self
                .ema_ms
                .map(|ema| ema > config.target_ms * 2.5)
                .unwrap_or(false);
            let ladder_remains = step_down(&mut probe, severe).is_some();
            let gate: f32 = if ladder_remains { 0.8 } else { 0.67 };
            self.drs.config.min_scale = gate.min(ceiling.render_scale);
            effective.render_scale = self.drs.scale().min(ceiling.render_scale);
        } else {
            effective.render_scale = ceiling.render_scale;
            self.drs.reset_to(ceiling.render_scale);
        }
        self.effective = Some(effective);
        effective
    }

    /// Scene-aware configure: per-scene DRS memory keys on
    /// this id (SceneLights::scene_id).
    pub fn configure_scene(
        &mut self,
        ceiling: RenderQuality,
        config: AdaptiveConfig,
        scene_id: &str,
    ) -> RenderQuality {
        self.scene_id = scene_id.to_string();
        self.configure(ceiling, config)
    }

    /// Benchmark profile identity (§10.1): what should the
    /// host do for this exact tuple?
    pub fn profile_decision(&self, key: &ProfileKey) -> (ReuseDecision, Option<u8>) {
        let (decision, profile) = self.profiles.lookup(key);
        (decision, profile.map(|p| p.tier))
    }

    /// Record a measured benchmark: tier is assigned from
    /// measured costs (never spec lookup), stored under the
    /// full tuple, and seeds this controller's tier cap +
    /// DRS starting scale. Returns the assigned tier.
    pub fn apply_benchmark(&mut self, key: ProfileKey, costs: FrameCosts, target_ms: f32) -> u8 {
        let tier = assign_tier(&costs, target_ms);
        let initial_scale = match tier {
            2 => 1.0,
            1 => 0.85,
            _ => 0.67,
        };
        self.profiles.insert(DeviceProfile {
            key,
            tier,
            initial_render_scale: initial_scale,
            costs,
        });
        self.seed_tier = Some(tier);
        self.drs.reset_to(initial_scale);
        // Force re-seed on next configure.
        self.effective = None;
        tier
    }

    fn seeded(&self, ceiling: RenderQuality) -> RenderQuality {
        match self.seed_tier {
            Some(tier) => quality_min(ceiling, RenderQuality::for_tier(tier)),
            None => ceiling,
        }
    }

    /// Feed one frame-time sample (ms). Steps take effect
    /// from the next configure() call. Returns the feature
    /// stepped this frame, if any.
    pub fn update(&mut self, frame_ms: f32) -> Option<&'static str> {
        let frame_ms = frame_ms.max(0.0);
        self.ema_ms = Some(match self.ema_ms {
            None => frame_ms,
            Some(ema) => ema * 0.9 + frame_ms * 0.1,
        });
        if !self.config.enabled {
            self.over_frames = 0;
            self.under_frames = 0;
            return None;
        }
        // DRS reacts continuously (own deadband/interval);
        // the feature ladder below stays slow/cooldowned.
        if self.config.drs_enabled && self.ceiling.map(|c| c.taa_enabled).unwrap_or(false) {
            let scene = self.scene_id.clone();
            self.drs.update(frame_ms, &scene);
        }
        let (Some(ceiling), Some(mut effective)) = (self.ceiling, self.effective) else {
            return None;
        };
        if self.cooldown_frames > 0 {
            self.cooldown_frames -= 1;
            self.over_frames = 0;
            self.under_frames = 0;
            return None;
        }
        let ema = self.ema_ms.unwrap();
        let target = self.config.target_ms;
        if ema > target * DOWN_FACTOR {
            self.over_frames += 1;
            self.under_frames = 0;
            // v0.21.0 severity scaling: a 3x miss is not a
            // 1.2x miss — verdict speed, rungs per verdict
            // and cooldown all scale with the ratio, so
            // feature cost sheds in tens of frames, before
            // DRS (gated at 0.8 while rungs remain) craters
            // resolution. Mild misses keep the old slow,
            // oscillation-proof cadence.
            let ratio = ema / target.max(1.0);
            let (need, rungs, cooldown) = if ratio > 3.0 {
                (2, 3, 10)
            } else if ratio > 2.0 {
                (6, 2, 20)
            } else if ratio > 1.5 {
                (15, 1, 40)
            } else {
                (DOWN_FRAMES, 1, DOWN_COOLDOWN)
            };
            if self.over_frames >= need {
                self.over_frames = 0;
                let mut stepped = None;
                for _ in 0..rungs {
                    // v0.21.2: at a tier-0 ceiling the emergency
                    // off-rungs open at ratio > 1.5 (was 2.5):
                    // the 40-80 ms band is exactly "choppy but
                    // playable" on integrated graphics and
                    // nothing shed there.
                    match step_down(
                        &mut effective,
                        ratio > 2.5 || (ceiling.tier == 0 && ratio > 1.5),
                    ) {
                        Some(feature) => {
                            stepped = Some(feature);
                            self.steps_down += 1;
                        }
                        None => break,
                    }
                }
                if let Some(feature) = stepped {
                    self.effective = Some(effective);
                    self.last_step = Some(feature);
                    self.cooldown_frames = cooldown;
                    return Some(feature);
                }
            }
        } else if ema < target * UP_FACTOR {
            self.over_frames = 0;
            // v0.24.0: resolution recovers first. While DRS
            // scale is still below the ceiling render_scale,
            // headroom belongs to DRS — stepping features up
            // now would spend it twice and re-enter the miss.
            let drs_recovering = self.config.drs_enabled
                && ceiling.taa_enabled
                && self.drs.scale() < ceiling.render_scale - 1e-4;
            if drs_recovering {
                self.under_frames = 0;
                return None;
            }
            self.under_frames += 1;
            // Severity mirroring (v0.24.0): the step-down
            // tiers scale verdict/rungs/cooldown with the
            // miss ratio; step-up mirrors them with the
            // headroom ratio. ratio < 0.35 (~3x headroom)
            // recovers multi-rung fast, mirroring ratio > 3
            // shedding; mild headroom keeps the slow cadence.
            let ratio = ema / target.max(1.0);
            let (need, rungs, cooldown) = if ratio < 0.2 {
                (10, 3, 15)
            } else if ratio < 0.35 {
                (30, 2, 30)
            } else if ratio < 0.5 {
                (60, 1, 45)
            } else {
                (UP_FRAMES, 1, UP_COOLDOWN)
            };
            if self.under_frames >= need {
                self.under_frames = 0;
                let mut stepped = None;
                for _ in 0..rungs {
                    match step_up(&mut effective, &ceiling) {
                        Some(feature) => {
                            stepped = Some(feature);
                            self.steps_up += 1;
                        }
                        None => break,
                    }
                }
                if let Some(feature) = stepped {
                    self.effective = Some(effective);
                    self.last_step = Some(feature);
                    self.cooldown_frames = cooldown;
                    return Some(feature);
                }
            }
        } else {
            // Hysteresis band: neither shed nor recover.
            self.over_frames = 0;
            self.under_frames = 0;
        }
        None
    }

    pub fn state(&self) -> AdaptiveState {
        let ceiling = self.ceiling.unwrap_or_default();
        AdaptiveState {
            enabled: self.config.enabled,
            target_ms: self.config.target_ms,
            ema_ms: self.ema_ms,
            seed_tier: self.seed_tier,
            ceiling,
            effective: self.effective.unwrap_or(ceiling),
            steps_down: self.steps_down,
            steps_up: self.steps_up,
            cooldown_frames: self.cooldown_frames,
            last_step: self.last_step,
            drs_scale: self.drs.scale(),
            drs_saturated_low: self.drs.saturated_low(),
            drs_adjustments: self.drs.adjustments,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on() -> AdaptiveConfig {
        AdaptiveConfig {
            enabled: true,
            target_ms: 33.3,
            drs_enabled: true,
        }
    }

    /// Feed `frames` samples of `ms`, re-configuring each
    /// frame like the renderer does; collect stepped features.
    fn drive(
        c: &mut AdaptiveQuality,
        ceiling: RenderQuality,
        ms: f32,
        frames: u32,
    ) -> Vec<&'static str> {
        let mut stepped = Vec::new();
        for _ in 0..frames {
            c.configure(ceiling, on());
            if let Some(f) = c.update(ms) {
                stepped.push(f);
            }
        }
        stepped
    }

    #[test]
    fn seed_caps_by_adapter_class() {
        let ceiling = RenderQuality::for_tier(2);
        let mut cpu = AdaptiveQuality::new(AdapterClass::Cpu);
        let eff = cpu.configure(ceiling, on());
        assert_eq!(eff.ssao_scale, 0.25, "Cpu seeds tier0 scales");
        assert_eq!(eff.spot_shadow_count, 2);
        assert_eq!(eff.render_scale, 1.0, "seed keeps native res");
        let mut igpu = AdaptiveQuality::new(AdapterClass::Integrated);
        let eff = igpu.configure(ceiling, on());
        assert_eq!(eff.ssao_scale, 0.5, "Integrated seeds tier1");
        assert_eq!(eff.volumetric_steps, 24);
        assert_eq!(eff.spot_shadow_count, 4);
        let mut dgpu = AdaptiveQuality::new(AdapterClass::Discrete);
        assert_eq!(dgpu.configure(ceiling, on()), ceiling, "Discrete = ceiling");
        // Seed never raises a low ceiling.
        let mut cpu_low = AdaptiveQuality::new(AdapterClass::Cpu);
        assert_eq!(
            cpu_low.configure(RenderQuality::for_tier(0), on()),
            RenderQuality::for_tier(0)
        );
        // Disabled = ceiling exactly, even on Cpu.
        let mut off = AdaptiveQuality::new(AdapterClass::Cpu);
        assert_eq!(
            off.configure(
                ceiling,
                AdaptiveConfig {
                    enabled: false,
                    target_ms: 33.3,
                    drs_enabled: true,
                }
            ),
            ceiling
        );
    }

    #[test]
    fn steps_down_in_order_to_floors_then_render_scale() {
        let ceiling = RenderQuality::for_tier(2);
        let mut c = AdaptiveQuality::new(AdapterClass::Discrete);
        // Sustained 100 ms frames: walk the whole ladder.
        // Mild miss (1.35x): single-rung cadence, order visible.
        let stepped = drive(&mut c, ceiling, 45.0, 4000);
        assert_eq!(
            stepped,
            vec![
                "ssr",
                "ssr",
                "planar",
                "volumetric",
                "volumetric",
                "ssao",
                "ssao",
                "motion",
                "motion",
                "cluster-lights",
                "cluster-lights",
                "spot-shadows",
                "spot-shadows",
                "spot-shadows",
            ],
            "documented order, tier rungs; render scale is DRS-owned, not a rung"
        );
        let eff = c.state().effective;
        let f = RenderQuality::for_tier(0);
        assert_eq!(eff.planar_scale, f.planar_scale);
        assert_eq!(eff.volumetric_steps, f.volumetric_steps);
        assert_eq!(eff.ssao_scale, f.ssao_scale);
        assert_eq!(eff.motion_blur_samples, f.motion_blur_samples);
        assert_eq!(eff.spot_shadow_count, f.spot_shadow_count);
        assert_eq!(eff.shadow_map_size, f.shadow_map_size);
        assert_eq!(eff.render_scale, 0.67, "DRS saturated at its 0.67 floor");
        assert!(
            eff.ssao_scale > 0.0 && eff.planar_scale > 0.0,
            "never disables"
        );
        // At the floor, mild misses step nothing; a severe
        // miss (>2.5x) opens the emergency off-rungs.
        assert!(drive(&mut c, ceiling, 45.0, 500).is_empty());
        let emergency = drive(&mut c, ceiling, 200.0, 200);
        assert!(emergency.contains(&"ssao-off"), "{emergency:?}");
        assert_eq!(c.state().effective.ssr_scale, 0.0);
        assert_eq!(c.state().effective.ssao_scale, 0.0, "all emergency off");
        // Headroom restores effects toward the ceiling.
        drive(&mut c, ceiling, 5.0, 8000);
        assert_eq!(c.state().effective, ceiling, "emergency fully recovers");
    }

    #[test]
    fn explicit_off_and_low_ceiling_survive() {
        let ceiling = RenderQuality {
            ssao_scale: 0.0,
            planar_scale: 0.0,
            volumetric_steps: 0,
            render_scale: 0.6,
            ..RenderQuality::for_tier(1)
        };
        let mut c = AdaptiveQuality::new(AdapterClass::Discrete);
        drive(&mut c, ceiling, 100.0, 3000);
        let eff = c.state().effective;
        assert_eq!(eff.ssao_scale, 0.0, "sender off stays off");
        assert_eq!(eff.planar_scale, 0.0);
        assert_eq!(eff.volumetric_steps, 0);
        assert_eq!(
            eff.render_scale, 0.6,
            "explicit 0.6 ceiling is its own floor, never raised"
        );
    }

    #[test]
    fn hysteresis_band_and_cooldown_prevent_oscillation() {
        let ceiling = RenderQuality::for_tier(2);
        let mut c = AdaptiveQuality::new(AdapterClass::Discrete);
        // Inside the band (0.75..1.15 x target): no steps ever.
        assert!(drive(&mut c, ceiling, 30.0, 2000).is_empty());
        assert_eq!(c.state().effective, ceiling);
        // Mild miss (1.35x): brief spikes do not step; a
        // sustained miss steps once, then cooldown blocks
        // the next even though frames stay slow.
        assert!(drive(&mut c, ceiling, 45.0, DOWN_FRAMES - 5).is_empty());
        let first = drive(&mut c, ceiling, 45.0, 30);
        assert_eq!(first.len(), 1, "one step after sustained over: {first:?}");
        assert!(drive(&mut c, ceiling, 45.0, DOWN_COOLDOWN - 10).is_empty());
    }

    #[test]
    fn steps_back_up_to_ceiling_with_headroom() {
        let ceiling = RenderQuality::for_tier(2);
        let mut c = AdaptiveQuality::new(AdapterClass::Cpu);
        // Seeded at tier0 scales; fast frames earn quality back.
        let stepped = drive(&mut c, ceiling, 5.0, 6000);
        assert_eq!(
            c.state().effective,
            ceiling,
            "recovers to ceiling: {stepped:?}"
        );
        // Multi-rung severity verdicts (v0.24.0) return the
        // last feature of the batch; spot-shadows (first in
        // reverse order) is stepped within the first batch.
        assert!(
            !matches!(stepped.first(), Some(&"ssr") | Some(&"planar")),
            "reverse order up (SSR/planar recover last): {stepped:?}"
        );
        assert_eq!(
            stepped.last(),
            Some(&"ssr"),
            "SSR sheds first, recovers last"
        );
        assert!(c.state().steps_up > 0 && c.state().steps_down == 0);
        // At ceiling, headroom steps nothing.
        assert!(drive(&mut c, ceiling, 5.0, 1000).is_empty());
    }

    #[test]
    fn ceiling_change_clamps_down_and_earns_up() {
        let mut c = AdaptiveQuality::new(AdapterClass::Discrete);
        c.configure(RenderQuality::for_tier(2), on());
        // Sender lowers ceiling: effective clamps at once.
        let eff = c.configure(RenderQuality::for_tier(0), on());
        assert_eq!(eff.ssao_scale, 0.25);
        // Sender raises it again: effective stays low until
        // headroom steps earn it back (no instant jump).
        let eff = c.configure(RenderQuality::for_tier(2), on());
        assert_eq!(eff.ssao_scale, 0.25);
        // Disabling snaps to the ceiling (deterministic mode).
        let eff = c.configure(
            RenderQuality::for_tier(2),
            AdaptiveConfig {
                enabled: false,
                target_ms: 33.3,
                drs_enabled: true,
            },
        );
        assert_eq!(eff, RenderQuality::for_tier(2));
        // Re-enabling reseeds from the adapter class.
        let mut cpu = AdaptiveQuality::new(AdapterClass::Cpu);
        cpu.configure(
            RenderQuality::for_tier(2),
            AdaptiveConfig {
                enabled: false,
                target_ms: 33.3,
                drs_enabled: true,
            },
        );
        let eff = cpu.configure(RenderQuality::for_tier(2), on());
        assert_eq!(eff.ssao_scale, 0.25, "re-enable reseeds Cpu to tier0");
    }
    #[test]
    fn drs_owns_render_scale_continuously() {
        let ceiling = RenderQuality::for_tier(2);
        let mut c = AdaptiveQuality::new(AdapterClass::Discrete);
        // Slow frames: scale falls smoothly (not ladder
        // rungs), gated at 0.8 while rungs remain (v0.21),
        // then toward the 0.67 floor as the ladder empties.
        let mut scales = Vec::new();
        for _ in 0..600 {
            scales.push(c.configure(ceiling, on()).render_scale);
            c.update(60.0);
        }
        assert!(scales[0] == 1.0);
        assert!(*scales.last().unwrap() <= 0.8, "gated at 0.8: {scales:?}");
        assert!(c.state().drs_adjustments >= 3, "continuous adjustments");
        // Ladder eventually empties; gate lifts to 0.67.
        for _ in 0..2000 {
            c.configure(ceiling, on());
            c.update(60.0);
        }
        assert_eq!(c.state().drs_scale, 0.67, "floor after ladder");
        // DRS off: scale pinned at ceiling however slow.
        let mut off = AdaptiveQuality::new(AdapterClass::Discrete);
        let cfg = AdaptiveConfig {
            drs_enabled: false,
            ..on()
        };
        for _ in 0..200 {
            assert_eq!(off.configure(ceiling, cfg).render_scale, 1.0);
            off.update(60.0);
        }
        // TAA off: DRS stands down (moving scale would shimmer).
        let mut no_taa = AdaptiveQuality::new(AdapterClass::Discrete);
        let ceiling_no_taa = RenderQuality {
            taa_enabled: false,
            ..ceiling
        };
        for _ in 0..200 {
            assert_eq!(no_taa.configure(ceiling_no_taa, on()).render_scale, 1.0);
            no_taa.update(60.0);
        }
    }

    #[test]
    fn severe_miss_sheds_cost_before_resolution() {
        // v0.21.0: at 6x target the ladder reaches the
        // floors in tens of frames (was ~855) and DRS never
        // dips below 0.8 while rungs remain, nor below the
        // 0.67 floor ever.
        let ceiling = RenderQuality::for_tier(1);
        let mut c = AdaptiveQuality::new(AdapterClass::Discrete);
        let mut min_scale = 1.0f32;
        for _ in 0..60 {
            let eff = c.configure(ceiling, on());
            min_scale = min_scale.min(eff.render_scale);
            c.update(200.0);
        }
        let eff = c.state().effective;
        let f = RenderQuality::for_tier(0);
        assert!(
            eff.ssao_scale <= f.ssao_scale,
            "ladder at/past floor in 60f (emergency off allowed)"
        );
        assert_eq!(eff.ssr_steps, 0, "emergency SSR off at 6x miss");
        assert!(c.state().steps_down >= 6, "multi-rung verdicts");
        assert!(min_scale >= 0.67, "DRS floor held: {min_scale}");
    }

    #[test]
    fn benchmark_profile_seeds_tier_and_reuse() {
        let mut c = AdaptiveQuality::new(AdapterClass::Discrete);
        let key = ProfileKey {
            device_fingerprint: "test-gpu".into(),
            game_version: "g1".into(),
            engine_version: "0.11.0".into(),
            driver_version: "1".into(),
            resolution: (1920, 1080),
            refresh_hz: 60,
        };
        assert_eq!(c.profile_decision(&key).0, ReuseDecision::Benchmark);
        let heavy = FrameCosts {
            scene_ms: 25.0,
            post_ms: 4.0,
            shadow_ms: 3.0,
            cpu_ms: 5.0,
        };
        assert_eq!(c.apply_benchmark(key.clone(), heavy, 16.67), 0);
        assert_eq!(c.profile_decision(&key), (ReuseDecision::Reuse, Some(0)));
        // Seeded: tier2 ceiling renders at tier0 scales +
        // benchmark initial scale.
        let eff = c.configure(RenderQuality::for_tier(2), on());
        assert_eq!(eff.ssao_scale, 0.25);
        assert!((eff.render_scale - 0.67).abs() < 1e-6);
        // Driver change: seed-then-verify, not reuse.
        let mut moved = key.clone();
        moved.driver_version = "2".into();
        assert_eq!(c.profile_decision(&moved).0, ReuseDecision::SeedThenVerify);
    }

    #[test]
    fn step_up_severity_and_drs_gate() {
        // Constants are the v0.24.0 recovery cadence.
        assert_eq!(UP_FACTOR, 0.75);
        assert_eq!(UP_FRAMES, 90);
        assert_eq!(UP_COOLDOWN, 60);
        // Large headroom (5 ms vs 33.3 target, ratio ~0.15)
        // recovers multi-rung fast from the Cpu seed: first
        // step within ~15 frames, not UP_FRAMES.
        let ceiling = RenderQuality::for_tier(2);
        let mut c = AdaptiveQuality::new(AdapterClass::Cpu);
        let stepped = drive(&mut c, ceiling, 5.0, 40);
        assert!(!stepped.is_empty(), "fast recovery: {stepped:?}");
        // DRS gate: while DRS scale is below the ceiling
        // render_scale, no feature steps up even with huge
        // headroom — resolution recovers first.
        let mut c = AdaptiveQuality::new(AdapterClass::Discrete);
        drive(&mut c, ceiling, 200.0, 300); // crater DRS + ladder
        assert!(c.state().drs_scale < ceiling.render_scale);
        let eff_before = c.state().effective;
        // A few fast frames: DRS still below ceiling, ladder
        // must not move (EMA also needs to fall, so drive
        // until EMA is under UP_FACTOR but DRS unrecovered).
        let stepped = drive(&mut c, ceiling, 5.0, 60);
        if c.state().drs_scale < ceiling.render_scale - 1e-4 {
            assert!(
                stepped.is_empty(),
                "stepped up during DRS recovery: {stepped:?}"
            );
            assert_eq!(c.state().effective.ssao_scale, eff_before.ssao_scale);
        }
        // Eventually everything recovers to the ceiling.
        drive(&mut c, ceiling, 5.0, 8000);
        assert_eq!(c.state().effective, ceiling);
    }

    #[test]
    fn ultra_ceiling_seeds_capped_and_sheds_first_rungs() {
        // Tier 3 Ultra ceiling on Integrated seeds at tier1
        // scales (never seeds INTO ultra); on Discrete it is
        // the ceiling and the ladder sheds ultra rungs first.
        let ultra = RenderQuality::for_tier(3);
        let mut igpu = AdaptiveQuality::new(AdapterClass::Integrated);
        let eff = igpu.configure(ultra, on());
        assert_eq!(eff.ssao_scale, 0.5);
        assert_eq!(eff.shadow_map_size, 2048);
        assert_eq!(eff.tier, 3, "tier label stays the ceiling's");
        let mut dgpu = AdaptiveQuality::new(AdapterClass::Discrete);
        assert_eq!(dgpu.configure(ultra, on()), ultra);
        let stepped = drive(&mut dgpu, ultra, 45.0, 200);
        assert_eq!(stepped.first(), Some(&"ssr"));
        assert!(dgpu.state().effective.ssr_steps < 96, "ultra SSR rung shed");
    }
}
