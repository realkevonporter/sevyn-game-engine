//! Perception (Step 6): sight cone + hearing radius + stimulus memory decay.
//! Line-of-sight occlusion is the caller's raycast (physics step); this
//! module owns the cone/range math and the memory model, not faked distance
//! checks: sight requires range AND cone AND caller-confirmed LOS.

use crate::math3::{clamp, Vec2, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct SightConfig {
    pub range: f32,
    pub half_angle_rad: f32, // cone half-angle from facing
    pub peripheral_range: f32, // close range where cone doesn't matter (proximity sense)
}
impl Default for SightConfig {
    fn default() -> Self { Self { range: 30.0, half_angle_rad: 1.0, peripheral_range: 2.0 } }
}

/// Can `observer` (at pos, facing yaw where forward=(sin yaw,0,cos yaw)) see
/// `target`, given caller LOS result? Returns visibility strength 0..1
/// (falls with distance and cone edge) — feeds stimulus strength.
pub fn sight_strength(observer: Vec3, facing_yaw: f32, target: Vec3, cfg: &SightConfig, has_los: bool) -> f32 {
    if !has_los { return 0.0; }
    let to = target - observer;
    let dist = to.length();
    if dist > cfg.range { return 0.0; }
    if dist < cfg.peripheral_range { return 1.0 - 0.3 * (dist / cfg.peripheral_range); }
    let forward = Vec3::new(facing_yaw.sin(), 0.0, facing_yaw.cos());
    let cos_ang = forward.dot(to.normalized());
    let cos_half = cfg.half_angle_rad.cos();
    if cos_ang < cos_half { return 0.0; }
    let cone_factor = (cos_ang - cos_half) / (1.0 - cos_half).max(1e-6); // 0 edge, 1 center
    let dist_factor = 1.0 - dist / cfg.range;
    clamp(0.25 + 0.75 * cone_factor, 0.0, 1.0) * clamp(dist_factor * 1.5, 0.0, 1.0)
}

/// Hearing: strength from a noise event of given loudness (radius at which
/// it's clearly audible) at distance. Walls are caller's attenuation factor.
pub fn hearing_strength(distance: f32, loudness_radius: f32, attenuation: f32) -> f32 {
    if loudness_radius <= 0.0 { return 0.0; }
    clamp(1.0 - distance / loudness_radius, 0.0, 1.0) * clamp(attenuation, 0.0, 1.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StimulusKind { Sight, Sound, Damage }

#[derive(Clone, Copy, Debug)]
pub struct Stimulus {
    pub kind: StimulusKind,
    pub position: Vec3,     // last known position
    pub strength: f32,      // current 0..1 (decays)
    pub age: f32,           // seconds since last refresh
}

/// Stimulus memory: strongest stimulus wins attention; strength decays
/// exponentially with per-kind half-life; below threshold it's forgotten.
/// This is what makes an enemy investigate last-known-position then give up.
#[derive(Clone, Debug, Default)]
pub struct PerceptionMemory {
    pub stimuli: Vec<Stimulus>,
    pub forget_threshold: f32,
}
impl PerceptionMemory {
    pub fn new() -> Self { Self { stimuli: Vec::new(), forget_threshold: 0.05 } }
    fn half_life(kind: StimulusKind) -> f32 {
        match kind { StimulusKind::Sight => 4.0, StimulusKind::Sound => 2.0, StimulusKind::Damage => 8.0 }
    }
    /// Record/refresh a stimulus of a kind (one slot per kind — newest wins,
    /// strength takes the max so a faint refresh doesn't erase a strong memory).
    pub fn perceive(&mut self, kind: StimulusKind, position: Vec3, strength: f32) {
        if strength <= 0.0 { return; }
        if let Some(s) = self.stimuli.iter_mut().find(|s| s.kind == kind) {
            s.position = position;
            s.strength = s.strength.max(clamp(strength, 0.0, 1.0));
            s.age = 0.0;
        } else {
            self.stimuli.push(Stimulus { kind, position, strength: clamp(strength, 0.0, 1.0), age: 0.0 });
        }
    }
    pub fn update(&mut self, dt: f32) {
        for s in &mut self.stimuli {
            s.age += dt;
            s.strength *= 0.5f32.powf(dt / Self::half_life(s.kind));
        }
        let threshold = self.forget_threshold;
        self.stimuli.retain(|s| s.strength >= threshold);
    }
    /// Strongest current stimulus, if any.
    pub fn strongest(&self) -> Option<&Stimulus> {
        self.stimuli.iter().max_by(|a, b| a.strength.partial_cmp(&b.strength).unwrap())
    }
    /// Alert level 0..1 = strongest stimulus strength (drives BT blackboard).
    pub fn alert_level(&self) -> f32 { self.strongest().map(|s| s.strength).unwrap_or(0.0) }
    pub fn last_known_position(&self) -> Option<Vec3> { self.strongest().map(|s| s.position) }
}

/// 2D helper for top-down agents: is point in cone (pos, facing dir)?
pub fn in_cone_2d(observer: Vec2, facing: Vec2, target: Vec2, range: f32, half_angle_rad: f32) -> bool {
    let to = target - observer;
    let dist = to.length();
    if dist > range { return false; }
    if dist < 1e-6 { return true; }
    facing.normalized().dot(to.normalized()) >= half_angle_rad.cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn sight_cone_range_and_los() {
        let cfg = SightConfig::default();
        let obs = Vec3::ZERO;
        // Straight ahead (+Z, yaw 0): strong.
        assert!(sight_strength(obs, 0.0, Vec3::new(0., 0., 10.), &cfg, true) > 0.5);
        // Behind: invisible beyond peripheral range.
        assert_eq!(sight_strength(obs, 0.0, Vec3::new(0., 0., -10.), &cfg, true), 0.0);
        // No LOS: invisible.
        assert_eq!(sight_strength(obs, 0.0, Vec3::new(0., 0., 10.), &cfg, false), 0.0);
        // Out of range.
        assert_eq!(sight_strength(obs, 0.0, Vec3::new(0., 0., 100.), &cfg, true), 0.0);
        // Peripheral: close behind still sensed.
        assert!(sight_strength(obs, 0.0, Vec3::new(0., 0., -1.), &cfg, true) > 0.5);
        // Cone edge weaker than center.
        let center = sight_strength(obs, 0.0, Vec3::new(0., 0., 10.), &cfg, true);
        let edge = sight_strength(obs, 0.0, Vec3::new(8., 0., 6.), &cfg, true);
        assert!(edge < center);
    }
    #[test] fn hearing_falloff() {
        assert!((hearing_strength(0.0, 20.0, 1.0) - 1.0).abs() < 1e-6);
        assert!((hearing_strength(10.0, 20.0, 1.0) - 0.5).abs() < 1e-6);
        assert_eq!(hearing_strength(25.0, 20.0, 1.0), 0.0);
        assert!((hearing_strength(10.0, 20.0, 0.5) - 0.25).abs() < 1e-6); // through wall
    }
    #[test] fn memory_decay_and_forget() {
        let mut mem = PerceptionMemory::new();
        mem.perceive(StimulusKind::Sight, Vec3::new(5., 0., 0.), 1.0);
        assert!((mem.alert_level() - 1.0).abs() < 1e-6);
        mem.update(4.0); // one sight half-life
        assert!((mem.alert_level() - 0.5).abs() < 0.01);
        assert_eq!(mem.last_known_position(), Some(Vec3::new(5., 0., 0.)));
        mem.update(30.0);
        assert_eq!(mem.alert_level(), 0.0);
        assert!(mem.last_known_position().is_none());
    }
    #[test] fn memory_strongest_wins_and_refresh() {
        let mut mem = PerceptionMemory::new();
        mem.perceive(StimulusKind::Sound, Vec3::new(1., 0., 0.), 0.4);
        mem.perceive(StimulusKind::Damage, Vec3::new(2., 0., 0.), 0.9);
        assert_eq!(mem.strongest().unwrap().kind, StimulusKind::Damage);
        mem.update(2.0);
        // Refresh sight at new position replaces position, resets age.
        mem.perceive(StimulusKind::Sound, Vec3::new(9., 0., 0.), 0.95);
        assert_eq!(mem.last_known_position(), Some(Vec3::new(9., 0., 0.)));
        assert!(in_cone_2d(Vec2::ZERO, Vec2::new(1., 0.), Vec2::new(5., 1.), 10.0, 0.5));
        assert!(!in_cone_2d(Vec2::ZERO, Vec2::new(1., 0.), Vec2::new(-5., 0.), 10.0, 0.5));
    }
}
