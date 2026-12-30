//! SevynOS native game engine core (first slice, 2026-12-25).
//!
//! Hand-rolled ECS + fixed-timestep simulation + a projection
//! draw-list, zero dependencies. Bevy was the candidate foundation
//! (brief: ~/workspace/proactivity/sevyn-game-engine) but it is
//! pre-1.0, breaks its API roughly every release, and pulls a large
//! wgpu/naga dependency tree into CI and the image — while there is
//! not yet a Fabric native-surface path to present a wgpu swapchain
//! into. So this slice builds the real core (ECS world, sim,
//! camera projection to a painter-ordered draw-list) and the wgpu
//! backend lands behind the same draw-list when the surface
//! plumbing exists. Nothing here is a shim: every system below runs
//! the actual Runner game, and the TypeScript mirror in
//! ts/engine.ts implements the identical sim so the
//! RN Native screen plays the same game today.

pub mod adaptive;
pub mod anim;
pub mod anim_graph;
pub mod anticheat;
pub mod audio;
pub mod audio_authoring;
pub mod avoidance;
pub mod benchmark;
pub mod behavior;
pub mod block_compression;
pub mod character;
pub mod cinematic;
pub mod city;
pub mod cloth;
pub mod clustered;
pub mod console_profile;
pub mod cook;
pub mod crowd_traffic;
#[cfg(feature = "wgpu")]
pub mod depth_pyramid_gpu;
pub mod destruction;
pub mod gltf;
#[cfg(feature = "wgpu")]
pub mod gpu_virtual;
pub mod ik;
pub mod import_fidelity;
pub mod instance;
pub mod json;
pub mod light;
pub mod math3;
pub mod media_codecs;
pub mod mesh;
pub mod nav;
pub mod navmesh;
pub mod net;
pub mod net_prediction;
pub mod perception;
pub mod physics;
pub mod pbr;
pub mod png;
#[cfg(feature = "wgpu")]
pub mod postfx;
#[cfg(feature = "wgpu")]
pub mod present;
pub mod probe_gi;
pub mod protocol;
pub mod ragdoll;
pub mod ragdoll_twist;
pub mod raytrace;
#[cfg(feature = "wgpu")]
pub mod raytrace_gpu;
pub mod reflection_volumetric;
pub mod render;
pub mod rigid;
pub mod runner;
pub mod sha256;
pub mod shader_graph;
pub mod showcase;
pub mod skinning;
pub mod spatial_audio;
pub mod ssr;
pub mod streaming;
pub mod streaming_maturity;
pub mod temporal;
pub mod terrain;
pub mod texture;
pub mod underground_models;
pub mod upscaler;
pub mod vegetation;
pub mod vegetation_gen;
pub mod vehicle;
pub mod virtual_geometry;
pub mod virtual_texture;
pub mod water_sky;
pub mod async_streaming;
pub mod facial_mocap;
pub mod motion_matching;
pub mod net_relay;
pub mod temporal_upscaler;
pub mod texture_cook;
pub mod tier_cost;
pub mod usdc;
#[cfg(feature = "wgpu")]
pub mod wgpu_backend;
pub mod world;

/// Entity handle: index into the component stores.
pub type Entity = u32;

/// Minimal ECS world: entities are ids, components live in dense
/// stores keyed by entity index. Systems are plain functions over
/// the world (see runner.rs) — no scheduler magic, deterministic
/// order, fixed timestep.
pub struct World {
    next: Entity,
    alive: Vec<bool>,
    pub positions: Vec<Option<Position>>,
    pub kinds: Vec<Option<Kind>>,
    pub particles: Vec<Option<Particle>>,
}

/// Particle component (slice 3): ECS particles are ordinary
/// entities with a Kind::Particle and this component — coin
/// bursts, crash debris, landing/slide dust. Velocity is world
/// units/sec; the sim integrates, applies gravity * gravity_scale
/// and drag, and despawns at life <= 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    pub vx: f32,
    pub vy: f32,
    pub vz: f32,
    pub life: f32,
    pub max_life: f32,
    /// World-space quad size at full life.
    pub size: f32,
    pub color: &'static str,
    pub gravity_scale: f32,
    pub drag: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Position {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Player,
    /// Jump it: crashes only when player height <= CLEAR_HEIGHT.
    ObstacleLow,
    /// Slide under it: crashes unless sliding.
    ObstacleHigh,
    /// Dodge it: always crashes on contact.
    ObstacleFull,
    Coin,
    Tree,
    Particle,
}

impl World {
    pub fn new() -> Self {
        World {
            next: 0,
            alive: Vec::new(),
            positions: Vec::new(),
            kinds: Vec::new(),
            particles: Vec::new(),
        }
    }

    pub fn spawn(&mut self, kind: Kind, pos: Position) -> Entity {
        // Reuse a dead slot so long runs don't grow the stores.
        if let Some(i) = self.alive.iter().position(|a| !a) {
            self.alive[i] = true;
            self.positions[i] = Some(pos);
            self.kinds[i] = Some(kind);
            self.particles[i] = None;
            return i as Entity;
        }
        let id = self.next;
        self.next += 1;
        self.alive.push(true);
        self.positions.push(Some(pos));
        self.kinds.push(Some(kind));
        self.particles.push(None);
        id
    }

    pub fn spawn_particle(&mut self, pos: Position, particle: Particle) -> Entity {
        let e = self.spawn(Kind::Particle, pos);
        self.particles[e as usize] = Some(particle);
        e
    }

    pub fn despawn(&mut self, e: Entity) {
        let i = e as usize;
        if i < self.alive.len() {
            self.alive[i] = false;
            self.positions[i] = None;
            self.kinds[i] = None;
            self.particles[i] = None;
        }
    }

    pub fn is_alive(&self, e: Entity) -> bool {
        self.alive.get(e as usize).copied().unwrap_or(false)
    }

    /// Iterate live (entity, kind, position) in id order —
    /// deterministic, which the sim tests rely on.
    pub fn iter(&self) -> impl Iterator<Item = (Entity, Kind, Position)> + '_ {
        self.alive.iter().enumerate().filter_map(move |(i, alive)| {
            if !alive {
                return None;
            }
            match (self.kinds[i], self.positions[i]) {
                (Some(k), Some(p)) => Some((i as Entity, k, p)),
                _ => None,
            }
        })
    }

    /// Live particles with their components, id order.
    pub fn iter_particles(&self) -> impl Iterator<Item = (Entity, Position, Particle)> + '_ {
        self.iter().filter_map(move |(e, kind, pos)| {
            if kind != Kind::Particle {
                return None;
            }
            self.particles[e as usize].map(|p| (e, pos, p))
        })
    }

    pub fn count_kind(&self, kind: Kind) -> usize {
        self.iter().filter(|(_, k, _)| *k == kind).count()
    }
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

/// Deterministic LCG (same constants as the TS mirror) so a seed
/// replays the identical track in Rust, TypeScript and tests.
pub struct Rng(pub u32);

impl Rng {
    pub fn next_f32(&mut self) -> f32 {
        self.0 = (self.0.wrapping_mul(1103515245).wrapping_add(12345)) & 0x7fff_ffff;
        self.0 as f32 / 0x7fff_ffff as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spawn_despawn_reuses_slots() {
        let mut w = World::new();
        let a = w.spawn(
            Kind::Coin,
            Position {
                x: 0.0,
                y: 0.0,
                z: -5.0,
            },
        );
        let b = w.spawn(
            Kind::Tree,
            Position {
                x: 4.0,
                y: 0.0,
                z: -9.0,
            },
        );
        assert_eq!(w.iter().count(), 2);
        w.despawn(a);
        assert!(!w.is_alive(a));
        let c = w.spawn(
            Kind::ObstacleLow,
            Position {
                x: 0.0,
                y: 0.0,
                z: -20.0,
            },
        );
        assert_eq!(c, a, "dead slot reused");
        assert!(w.is_alive(b));
        assert_eq!(w.count_kind(Kind::ObstacleLow), 1);
    }

    #[test]
    fn particles_are_ecs_entities() {
        let mut w = World::new();
        let e = w.spawn_particle(
            Position {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            Particle {
                vx: 0.0,
                vy: 2.0,
                vz: 0.0,
                life: 0.5,
                max_life: 0.5,
                size: 0.12,
                color: "#fbbf24",
                gravity_scale: 1.0,
                drag: 0.0,
            },
        );
        assert_eq!(w.count_kind(Kind::Particle), 1);
        assert_eq!(w.iter_particles().count(), 1);
        w.despawn(e);
        assert_eq!(w.iter_particles().count(), 0);
        // Slot reuse clears the particle component.
        let c = w.spawn(
            Kind::Coin,
            Position {
                x: 0.0,
                y: 0.9,
                z: -3.0,
            },
        );
        assert_eq!(c, e);
        assert!(w.particles[c as usize].is_none());
    }

    #[test]
    fn rng_is_deterministic() {
        let mut a = Rng(7);
        let mut b = Rng(7);
        for _ in 0..100 {
            assert_eq!(a.next_f32(), b.next_f32());
        }
    }
}
