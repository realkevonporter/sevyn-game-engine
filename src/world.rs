//! Daemon-rendered world systems (v0.15.0, track 3): the
//! `"world"` object in a sevyn-gamed RENDER payload.
//!
//! Until now the v0.13/v0.14 systems (terrain, water/sky,
//! vegetation, character/ragdoll/cloth, crowd/traffic,
//! streaming/virtualized) were Rust-core only; Underground/Hero
//! consumed them as TS knob mirrors and the daemon rendered
//! none of it. This module is the bridge: `parse_world` turns
//! the wire object into a clamped `WorldRequest`, and
//! `build_world` expands it into procedural `Model`s from the
//! real modules, drawn through the existing wgpu PBR path
//! (depth, shadows, fog, TAA all apply).
//!
//! Honest labels (also returned in stats): vegetation/crowd are
//! CPU-merged meshes, not GPU instancing; water is a
//! CPU-displaced Gerstner grid, not a water shader; sky is a
//! gradient dome; ragdoll/cloth/vehicle are stateless re-sims per frame
//! (same inputs = same pose, no daemon actor state);
//! virtual-geometry/VT residency for procedural meshes is
//! planned-only — knobs are parsed, budgets checked, caps
//! applied, and the stats say so.

use crate::character::CapsuleConfig;
use crate::cloth::{Cloth, ClothEnv};
use crate::crowd_traffic::CrowdTrafficConfig;
use crate::json::Json;
use crate::light::{DirectionalLight, SceneLights};
use crate::math3::{clamp, clamp01, Vec3};
use crate::mesh::{AlphaMode, Bounds, DrawMesh, MeshVertex, Model, TextureImage};
use crate::ragdoll::{Pose, Ragdoll};
use crate::cinematic::{AnimClipSpan, AnimEvent, AudioCue, CameraKey, CameraPose, Easing, Sequence, Subtitle};
use crate::streaming_maturity::{ResidencyManager, StreamingQuality};
use std::collections::HashMap;
use crate::terrain::{
    build_chunk_mesh, default_splat_rules, splat_weights, Heightmap, TerrainCounters,
    TerrainQuality,
};
use crate::vegetation::{
    scatter_for_quality, wind_sway, DensityMask, ScatterParams, VegetationCounters,
    VegetationQuality, WindParams,
};
use crate::vehicle::{
    step_vehicle, Vehicle, VehicleInput, VehicleSpec, REST_HEIGHT, VEHICLE_FIXED_DT, WHEEL_RADIUS,
};
use crate::virtual_geometry::VirtualGeometryConfig;
use crate::virtual_texture::VirtualTextureConfig;
use crate::water_sky::{
    default_gerstner_waves, default_waves, evaluate_water_surface, sky_gradient, sky_state,
    WaterSkyCounters, WaterSkyQuality,
};

pub const WORLD_PROTOCOL_VERSION: u32 = 1;
/// v0.16 additions ride the same v1 envelope: actor state
/// sync, streaming residency, cinematic tracks.
pub const MAX_STREAM_CELLS: usize = 256;
pub const MAX_TRACKED_ACTORS: usize = 128;
pub const MAX_ACTORS: usize = 32;
pub const MAX_VEGETATION_MERGED: usize = 4000;
pub const MAX_TERRAIN_CHUNKS_PER_SIDE: usize = 4;

// ------------------------------------------------------------- request

#[derive(Clone, Debug, PartialEq)]
pub struct TerrainReq {
    pub seed: u64,
    pub size_m: f32,
    pub amplitude_m: f32,
    pub center: [f32; 2],
    pub chunks_per_side: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WaterReq {
    pub level_m: f32,
    pub size_m: f32,
    pub center: [f32; 2],
    pub waves: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SkyReq {
    pub time_hours: f32,
    pub latitude_deg: f32,
    pub day_of_year: u32,
    pub drive_lights: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VegetationReq {
    pub density_per_m2: f32,
    pub seed: u64,
    pub max_instances: usize,
    pub wind_speed: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CrowdReq {
    pub pedestrians: usize,
    pub vehicles: usize,
    pub seed: u64,
    pub area_m: f32,
    pub center: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActorKind {
    Character,
    Ragdoll,
    Cloth,
    /// v0.18.0: a real `vehicle::Vehicle` actor — the
    /// Underground player/traffic sync kind. Stateless
    /// re-sim like ragdoll/cloth: `pos`/`heading`/`vel`
    /// seed the car, `steer`/`throttle`/`brake`/
    /// `handbrake`/`nitro` drive `step_vehicle` for
    /// `simSeconds` (0 = render exactly at the synced
    /// pose, the per-frame Underground sync path).
    Vehicle,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ActorReq {
    /// Stable sync id; absent = stateless v0.15 actor.
    pub id: Option<String>,
    /// Monotonic per-actor sequence; stale updates rejected.
    pub seq: u64,
    /// Velocity m/s for dead-reckoning between syncs.
    pub vel: [f32; 3],
    pub kind: ActorKind,
    pub pos: [f32; 3],
    pub rot_y: f32,
    pub color: [f32; 3],
    /// Ragdoll blend target 0..1 (weight cap scale).
    pub blend: f32,
    pub impulse: [f32; 3],
    pub sim_seconds: f32,
    /// Cloth size + wind.
    pub width_m: f32,
    pub height_m: f32,
    pub wind: [f32; 3],
    /// Vehicle (v0.18.0): heading radians, forward =
    /// (sin, cos) in xz (vehicle.rs / Underground
    /// convention). Falls back to `rot_y` when absent.
    pub heading: f32,
    /// Driver input for the stateless re-sim.
    pub steer: f32,
    pub throttle: f32,
    pub brake: f32,
    pub handbrake: bool,
    pub nitro: bool,
    /// Body attitude from the sender's suspension sim
    /// (pitch nose-up +, roll right-down +, radians);
    /// the re-sim adds its own on top when simSeconds > 0.
    pub pitch: f32,
    pub roll: f32,
    /// Front-wheel steer angle + wheel spin for rendering
    /// when simSeconds == 0 (sender already simulated).
    pub steer_angle: f32,
    pub wheel_spin: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamCellReq {
    pub id: u64,
    pub center: [f32; 2],
    pub bytes: usize,
    pub tris: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamingReq {
    pub cell_size_m: f32,
    pub hlod: bool,
    pub virtual_geometry: bool,
    pub virtual_texture: bool,
    pub gpu_virtual: bool,
    pub texture_budget_mb: Option<f32>,
    /// Residency planning (v0.16): focus point, load radius,
    /// byte budget, declared cells. Empty cells = v0.15 knobs.
    pub focus: [f32; 2],
    pub radius_m: f32,
    pub budget_mb: Option<f32>,
    pub cells: Vec<StreamCellReq>,
}

#[derive(Clone, Debug)]
pub struct CinematicReq {
    pub t: f32,
    pub prev_t: f32,
    pub sequence: Sequence,
}

#[derive(Clone, Debug)]
pub struct WorldRequest {
    pub tier: u8,
    pub time_s: f32,
    pub terrain: Option<TerrainReq>,
    pub water: Option<WaterReq>,
    pub sky: Option<SkyReq>,
    pub vegetation: Option<VegetationReq>,
    pub crowd: Option<CrowdReq>,
    pub actors: Vec<ActorReq>,
    pub streaming: Option<StreamingReq>,
    pub cinematic: Option<CinematicReq>,
}

fn f32_of(v: Option<&Json>, default: f32) -> f32 {
    v.and_then(|j| j.as_f64())
        .map(|n| n as f32)
        .unwrap_or(default)
}
fn usize_of(v: Option<&Json>, default: usize) -> usize {
    v.and_then(|j| j.as_f64())
        .map(|n| n.max(0.0) as usize)
        .unwrap_or(default)
}
fn bool_of(v: Option<&Json>, default: bool) -> bool {
    v.and_then(|j| j.as_bool()).unwrap_or(default)
}
fn center_of(v: Option<&Json>) -> [f32; 2] {
    v.and_then(|j| j.as_f32s::<2>()).unwrap_or([0.0, 0.0])
}

/// Parse the `"world"` object. Every field optional, wild
/// values clamp (protocol.rs house style); structurally bad
/// shapes (unknown actor kind, missing actor pos, too many
/// actors) are errors, never panics.
pub fn parse_world(root: &Json) -> Result<Option<WorldRequest>, String> {
    let Some(w) = root.get("world") else {
        return Ok(None);
    };
    let version = usize_of(w.get("v"), WORLD_PROTOCOL_VERSION as usize);
    if version != WORLD_PROTOCOL_VERSION as usize {
        return Err(format!("world.v {version} unsupported"));
    }
    let tier = (usize_of(w.get("tier"), 1)).min(2) as u8;
    let mut req = WorldRequest {
        tier,
        time_s: f32_of(w.get("time"), 0.0).clamp(0.0, 86_400.0),
        terrain: None,
        water: None,
        sky: None,
        vegetation: None,
        crowd: None,
        actors: Vec::new(),
        streaming: None,
        cinematic: None,
    };
    if let Some(t) = w.get("terrain") {
        req.terrain = Some(TerrainReq {
            seed: usize_of(t.get("seed"), 7) as u64,
            size_m: f32_of(t.get("size"), 600.0).clamp(20.0, 4000.0),
            amplitude_m: f32_of(t.get("amplitude"), 42.0).clamp(0.0, 400.0),
            center: center_of(t.get("center")),
            chunks_per_side: usize_of(t.get("chunks"), 2).clamp(1, MAX_TERRAIN_CHUNKS_PER_SIDE),
        });
    }
    if let Some(t) = w.get("water") {
        req.water = Some(WaterReq {
            level_m: f32_of(t.get("level"), 0.0).clamp(-100.0, 500.0),
            size_m: f32_of(t.get("size"), 600.0).clamp(20.0, 4000.0),
            center: center_of(t.get("center")),
            waves: usize_of(t.get("waves"), 4).clamp(1, 8),
        });
    }
    if let Some(s) = w.get("sky") {
        req.sky = Some(SkyReq {
            time_hours: f32_of(s.get("timeHours"), 12.0).clamp(0.0, 24.0),
            latitude_deg: f32_of(s.get("latitude"), 41.76).clamp(-89.0, 89.0),
            day_of_year: (usize_of(s.get("dayOfYear"), 200)).clamp(1, 366) as u32,
            drive_lights: bool_of(s.get("driveLights"), true),
        });
    }
    if let Some(v) = w.get("vegetation") {
        req.vegetation = Some(VegetationReq {
            density_per_m2: f32_of(v.get("density"), 0.02).clamp(0.0, 2.0),
            seed: usize_of(v.get("seed"), 3) as u64,
            max_instances: usize_of(v.get("maxInstances"), 800).min(MAX_VEGETATION_MERGED),
            wind_speed: f32_of(v.get("windSpeed"), 3.0).clamp(0.0, 30.0),
        });
    }
    if let Some(c) = w.get("crowd") {
        req.crowd = Some(CrowdReq {
            pedestrians: usize_of(c.get("pedestrians"), 0),
            vehicles: usize_of(c.get("vehicles"), 0),
            seed: usize_of(c.get("seed"), 5) as u64,
            area_m: f32_of(c.get("area"), 140.0).clamp(10.0, 1000.0),
            center: center_of(c.get("center")),
        });
    }
    if let Some(actors) = w.get("actors") {
        let arr = actors.as_arr().ok_or("world.actors must be an array")?;
        if arr.len() > MAX_ACTORS {
            return Err(format!("too many world actors ({})", arr.len()));
        }
        for (i, a) in arr.iter().enumerate() {
            let kind = match a.get("kind").and_then(|k| k.as_str()) {
                Some("character") => ActorKind::Character,
                Some("ragdoll") => ActorKind::Ragdoll,
                Some("cloth") => ActorKind::Cloth,
                Some("vehicle") => ActorKind::Vehicle,
                other => return Err(format!("world.actors[{i}] unknown kind {other:?}")),
            };
            let pos = a
                .get("pos")
                .and_then(|p| p.as_f32s::<3>())
                .ok_or_else(|| format!("world.actors[{i}].pos must be [x,y,z]"))?;
            req.actors.push(ActorReq {
                id: a.get("id").and_then(|v| v.as_str()).map(|v| v.chars().take(64).collect()),
                seq: usize_of(a.get("seq"), 0) as u64,
                vel: a.get("vel").and_then(|c| c.as_f32s::<3>()).unwrap_or([0.0; 3]),
                kind,
                pos,
                rot_y: f32_of(a.get("rotY"), 0.0),
                color: a
                    .get("color")
                    .and_then(|c| c.as_f32s::<3>())
                    .unwrap_or([0.75, 0.25, 0.3]),
                blend: clamp01(f32_of(a.get("blend"), 1.0)),
                impulse: a
                    .get("impulse")
                    .and_then(|c| c.as_f32s::<3>())
                    .unwrap_or([60.0, 40.0, 0.0]),
                sim_seconds: f32_of(a.get("simSeconds"), 0.6).clamp(0.0, 3.0),
                width_m: f32_of(a.get("width"), 1.2).clamp(0.1, 10.0),
                height_m: f32_of(a.get("height"), 1.6).clamp(0.1, 10.0),
                wind: a
                    .get("wind")
                    .and_then(|c| c.as_f32s::<3>())
                    .unwrap_or([3.0, 0.0, 1.0]),
                heading: f32_of(
                    a.get("heading"),
                    f32_of(a.get("rotY"), 0.0),
                ),
                steer: f32_of(a.get("steer"), 0.0).clamp(-1.0, 1.0),
                throttle: clamp01(f32_of(a.get("throttle"), 0.0)),
                brake: clamp01(f32_of(a.get("brake"), 0.0)),
                handbrake: bool_of(a.get("handbrake"), false),
                nitro: bool_of(a.get("nitro"), false),
                pitch: f32_of(a.get("pitch"), 0.0).clamp(-1.2, 1.2),
                roll: f32_of(a.get("roll"), 0.0).clamp(-1.2, 1.2),
                steer_angle: f32_of(a.get("steerAngle"), 0.0).clamp(-1.0, 1.0),
                wheel_spin: f32_of(a.get("wheelSpin"), 0.0),
            });
        }
    }
    if let Some(s) = w.get("streaming") {
        req.streaming = Some(StreamingReq {
            cell_size_m: f32_of(s.get("cellSize"), 100.0).clamp(10.0, 1000.0),
            hlod: bool_of(s.get("hlod"), true),
            virtual_geometry: bool_of(s.get("virtualGeometry"), true),
            virtual_texture: bool_of(s.get("virtualTexture"), true),
            gpu_virtual: bool_of(s.get("gpuVirtual"), true),
            texture_budget_mb: s
                .get("textureBudgetMb")
                .and_then(|v| v.as_f64())
                .map(|n| (n as f32).clamp(16.0, 8192.0)),
            focus: center_of(s.get("focus")),
            radius_m: f32_of(s.get("radius"), 400.0).clamp(10.0, 8000.0),
            budget_mb: s.get("budgetMb").and_then(|v| v.as_f64())
                .map(|n| (n as f32).clamp(1.0, 8192.0)),
            cells: parse_stream_cells(s)?,
        });
    }
    if let Some(c) = w.get("cinematic") {
        req.cinematic = Some(parse_cinematic(c)?);
    }
    Ok(Some(req))
}

fn parse_stream_cells(s: &Json) -> Result<Vec<StreamCellReq>, String> {
    let Some(cells) = s.get("cells") else { return Ok(Vec::new()) };
    let arr = cells.as_arr().ok_or("world.streaming.cells must be an array")?;
    if arr.len() > MAX_STREAM_CELLS {
        return Err(format!("too many stream cells ({})", arr.len()));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, c) in arr.iter().enumerate() {
        let id = c.get("id").and_then(|v| v.as_f64())
            .ok_or_else(|| format!("world.streaming.cells[{i}].id required"))?;
        out.push(StreamCellReq {
            id: id.max(0.0) as u64,
            center: center_of(c.get("center")),
            bytes: usize_of(c.get("bytes"), 1_048_576).clamp(1, 512 * 1024 * 1024),
            tris: usize_of(c.get("tris"), 0),
        });
    }
    Ok(out)
}

fn str_of(v: Option<&Json>, default: &str) -> String {
    v.and_then(|j| j.as_str()).unwrap_or(default).chars().take(256).collect()
}

/// Cinematic tracks over the protocol (v0.16): camera keys,
/// subtitles, events, audio cues, anim spans -> real Sequence.
fn parse_cinematic(c: &Json) -> Result<CinematicReq, String> {
    let duration = f32_of(c.get("duration"), 10.0).clamp(0.1, 3600.0);
    let mut seq = Sequence {
        duration,
        blend_in: f32_of(c.get("blendIn"), 0.5).clamp(0.0, 10.0),
        blend_out: f32_of(c.get("blendOut"), 0.5).clamp(0.0, 10.0),
        ..Default::default()
    };
    if let Some(keys) = c.get("camera") {
        let arr = keys.as_arr().ok_or("world.cinematic.camera must be an array")?;
        if arr.len() > 128 { return Err("too many camera keys".into()); }
        for (i, k) in arr.iter().enumerate() {
            let pos = k.get("pos").and_then(|v| v.as_f32s::<3>())
                .ok_or_else(|| format!("cinematic.camera[{i}].pos required"))?;
            let look = k.get("lookAt").and_then(|v| v.as_f32s::<3>()).unwrap_or([0.0; 3]);
            seq.camera.push(CameraKey {
                time: f32_of(k.get("t"), 0.0).clamp(0.0, duration),
                position: Vec3::new(pos[0], pos[1], pos[2]),
                look_at: Vec3::new(look[0], look[1], look[2]),
                fov_deg: f32_of(k.get("fov"), 55.0).clamp(10.0, 140.0),
                roll_deg: f32_of(k.get("roll"), 0.0).clamp(-90.0, 90.0),
                easing: match k.get("easing").and_then(|v| v.as_str()) {
                    Some("linear") => Easing::Linear,
                    Some("easeIn") => Easing::EaseIn,
                    Some("easeOut") => Easing::EaseOut,
                    Some("easeInOut") => Easing::EaseInOut,
                    _ => Easing::Smooth,
                },
            });
        }
    }
    if let Some(subs) = c.get("subtitles") {
        let arr = subs.as_arr().ok_or("world.cinematic.subtitles must be an array")?;
        if arr.len() > 256 { return Err("too many subtitles".into()); }
        for sub in arr {
            seq.subtitles.push(Subtitle {
                start: f32_of(sub.get("start"), 0.0).clamp(0.0, duration),
                end: f32_of(sub.get("end"), duration).clamp(0.0, duration),
                speaker: str_of(sub.get("speaker"), ""),
                text: str_of(sub.get("text"), ""),
            });
        }
    }
    if let Some(events) = c.get("events") {
        let arr = events.as_arr().ok_or("world.cinematic.events must be an array")?;
        if arr.len() > 256 { return Err("too many cinematic events".into()); }
        for e in arr {
            seq.events.push(AnimEvent {
                time: f32_of(e.get("t"), 0.0).clamp(0.0, duration),
                name: str_of(e.get("name"), ""),
                actor: str_of(e.get("actor"), ""),
            });
        }
    }
    if let Some(cues) = c.get("audio") {
        let arr = cues.as_arr().ok_or("world.cinematic.audio must be an array")?;
        if arr.len() > 256 { return Err("too many audio cues".into()); }
        for a in arr {
            seq.audio.push(AudioCue {
                time: f32_of(a.get("t"), 0.0).clamp(0.0, duration),
                clip: str_of(a.get("clip"), ""),
                volume: clamp01(f32_of(a.get("volume"), 1.0)),
                actor: str_of(a.get("actor"), ""),
            });
        }
    }
    if let Some(spans) = c.get("anim") {
        let arr = spans.as_arr().ok_or("world.cinematic.anim must be an array")?;
        if arr.len() > 128 { return Err("too many anim spans".into()); }
        for a in arr {
            let mut span = AnimClipSpan::new(
                &str_of(a.get("actor"), ""),
                usize_of(a.get("clip"), 0),
                f32_of(a.get("start"), 0.0).clamp(0.0, duration),
                f32_of(a.get("duration"), 1.0).clamp(0.01, duration),
                f32_of(a.get("blend"), 0.25).clamp(0.0, 5.0),
            );
            span.rate = f32_of(a.get("rate"), 1.0).clamp(0.05, 8.0);
            seq.anim_spans.push(span);
        }
    }
    seq.sort_tracks();
    Ok(CinematicReq {
        t: f32_of(c.get("t"), 0.0).clamp(0.0, duration),
        prev_t: f32_of(c.get("prevT"), -1.0).clamp(-1.0, duration),
        sequence: seq,
    })
}

// ------------------------------------------------------------- session

#[derive(Clone, Debug)]
struct TrackedActor { seq: u64, pos: [f32; 3], vel: [f32; 3], time_s: f32 }

/// Daemon session state (v0.16): actor state sync with
/// sequence rejection + dead-reckoning, and streaming
/// residency planned through the real ResidencyManager.
/// One per daemon; survives across RENDER frames, dies with
/// the daemon (clients re-sync, seq restarts are accepted
/// only for unknown ids — honest, documented).
#[derive(Default)]
pub struct WorldSession {
    actors: HashMap<String, TrackedActor>,
    residency: Option<ResidencyManager>,
    residency_budget: usize,
    known_cells: std::collections::HashSet<u64>,
    pub frames: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionStats {
    pub actor_sync_accepted: usize,
    pub actor_sync_stale: usize,
    pub actors_tracked: usize,
    pub resident_cells: usize,
    pub resident_bytes: usize,
    pub residency_evicted: usize,
    pub residency_rejected: usize,
    pub residency_degraded: bool,
}

impl WorldSession {
    pub fn new() -> Self { Self::default() }

    /// Apply actor sync + residency for one frame. Returns
    /// stats and dead-reckoned positions keyed by actor index
    /// (only for tracked actors whose update was stale or
    /// whose pos should extrapolate to `time_s`).
    pub fn apply(&mut self, req: &WorldRequest) -> (SessionStats, HashMap<usize, [f32; 3]>) {
        self.frames += 1;
        let mut stats = SessionStats::default();
        let mut corrected = HashMap::new();
        for (i, actor) in req.actors.iter().enumerate() {
            let Some(id) = &actor.id else { continue };
            match self.actors.get(id) {
                Some(prev) if actor.seq <= prev.seq && prev.seq != 0 => {
                    stats.actor_sync_stale += 1;
                    let dt = (req.time_s - prev.time_s).clamp(0.0, 2.0);
                    corrected.insert(i, [
                        prev.pos[0] + prev.vel[0] * dt,
                        prev.pos[1] + prev.vel[1] * dt,
                        prev.pos[2] + prev.vel[2] * dt,
                    ]);
                }
                _ => {
                    if self.actors.len() >= MAX_TRACKED_ACTORS && !self.actors.contains_key(id) {
                        stats.actor_sync_stale += 1;
                        continue;
                    }
                    stats.actor_sync_accepted += 1;
                    self.actors.insert(id.clone(), TrackedActor {
                        seq: actor.seq, pos: actor.pos, vel: actor.vel, time_s: req.time_s,
                    });
                }
            }
        }
        stats.actors_tracked = self.actors.len();

        if let Some(s) = &req.streaming {
            if !s.cells.is_empty() {
                let budget = s.budget_mb
                    .map(|mb| (mb * 1024.0 * 1024.0) as usize)
                    .unwrap_or_else(|| StreamingQuality::for_tier(req.tier).texture_budget_bytes);
                if self.residency.is_none() || self.residency_budget != budget {
                    self.residency = Some(ResidencyManager::new(budget));
                    self.residency_budget = budget;
                }
                let mgr = self.residency.as_mut().unwrap();
                let evictions_before = mgr.evictions;
                let rejections_before = mgr.rejections;
                // Nearest-first within radius; coverage from
                // distance falloff so eviction keeps near cells.
                let mut wanted: Vec<(&StreamCellReq, f32)> = s.cells.iter()
                    .map(|c| {
                        let dx = c.center[0] - s.focus[0];
                        let dz = c.center[1] - s.focus[1];
                        (c, (dx * dx + dz * dz).sqrt())
                    })
                    .filter(|(_, d)| *d <= s.radius_m)
                    .collect();
                wanted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                let wanted_ids: std::collections::HashSet<u64> =
                    wanted.iter().map(|(c, _)| c.id).collect();
                // Release resident cells that left the radius.
                for c in &s.cells { self.known_cells.insert(c.id); }
                let resident: Vec<u64> = self.known_cells.iter().copied()
                    .filter(|id| mgr.is_resident(*id) && !wanted_ids.contains(id)).collect();
                for id in resident { mgr.release(id); }
                for (cell, dist) in &wanted {
                    let coverage = clamp01(1.0 - dist / s.radius_m.max(1.0));
                    if mgr.request_with_coverage(cell.id, cell.bytes, *dist < s.radius_m * 0.25, coverage).is_err() {
                        stats.residency_degraded = true;
                    }
                }
                stats.resident_cells = mgr.page_count();
                stats.resident_bytes = mgr.resident_bytes();
                stats.residency_evicted = (mgr.evictions - evictions_before) as usize;
                stats.residency_rejected = (mgr.rejections - rejections_before) as usize;
                if stats.residency_rejected > 0 { stats.residency_degraded = true; }
            }
        }
        (stats, corrected)
    }
}

// ------------------------------------------------------------- stats

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorldStats {
    pub tier: u8,
    pub terrain_chunks: usize,
    pub terrain_tris: usize,
    pub terrain_lod_levels: Vec<usize>,
    pub water_verts: usize,
    pub water_waves: usize,
    pub sky_drives_lights: bool,
    pub vegetation_instances: usize,
    pub crowd_pedestrians: usize,
    pub crowd_vehicles: usize,
    pub crowd_ped_cap: usize,
    pub crowd_vehicle_cap: usize,
    pub actors_character: usize,
    pub actors_ragdoll: usize,
    pub actors_cloth: usize,
    pub actors_vehicle: usize,
    pub actor_sim_steps: usize,
    pub streaming_cells: usize,
    pub streaming_degraded: bool,
    pub actor_sync_accepted: usize,
    pub actor_sync_stale: usize,
    pub actors_tracked: usize,
    pub resident_cells: usize,
    pub resident_bytes: usize,
    pub residency_evicted: usize,
    pub residency_rejected: usize,
    pub cinematic_weight: f32,
    pub cinematic_events: Vec<String>,
    pub cinematic_audio: Vec<String>,
    pub cinematic_subtitle: Option<String>,
    pub cinematic_anim: usize,
    pub labels: Vec<&'static str>,
}

impl WorldStats {
    /// Reply fragment: `"world":{...}` (no leading comma).
    pub fn to_json(&self) -> String {
        let labels: Vec<String> = self.labels.iter().map(|l| format!("\"{l}\"")).collect();
        let lods: Vec<String> = self
            .terrain_lod_levels
            .iter()
            .map(|l| l.to_string())
            .collect();
        let esc = |v: &str| v.replace('\\', "\\\\").replace('"', "\\\"");
        let events: Vec<String> = self.cinematic_events.iter().map(|e| format!("\"{}\"", esc(e))).collect();
        let audio: Vec<String> = self.cinematic_audio.iter().map(|e| format!("\"{}\"", esc(e))).collect();
        let subtitle = self.cinematic_subtitle.as_ref()
            .map(|t| format!("\"{}\"", esc(t))).unwrap_or_else(|| "null".into());
        format!(
            "\"world\":{{\"v\":{},\"tier\":{},\"terrainChunks\":{},\"terrainTris\":{},\
             \"terrainLodLevels\":[{}],\"waterVerts\":{},\"waterWaves\":{},\
             \"skyDrivesLights\":{},\"vegetationInstances\":{},\
             \"crowdPedestrians\":{},\"crowdVehicles\":{},\"crowdPedCap\":{},\
             \"crowdVehicleCap\":{},\"actorsCharacter\":{},\"actorsRagdoll\":{},\
             \"actorsCloth\":{},\"actorsVehicle\":{},\"actorSimSteps\":{},\"streamingCells\":{},\
             \"streamingDegraded\":{},\"actorSyncAccepted\":{},\"actorSyncStale\":{},\
             \"actorsTracked\":{},\"residentCells\":{},\"residentBytes\":{},\
             \"residencyEvicted\":{},\"residencyRejected\":{},\
             \"cinematicWeight\":{:.3},\"cinematicEvents\":[{}],\
             \"cinematicAudio\":[{}],\"cinematicSubtitle\":{},\
             \"cinematicAnim\":{},\"labels\":[{}]}}",
            WORLD_PROTOCOL_VERSION,
            self.tier,
            self.terrain_chunks,
            self.terrain_tris,
            lods.join(","),
            self.water_verts,
            self.water_waves,
            self.sky_drives_lights,
            self.vegetation_instances,
            self.crowd_pedestrians,
            self.crowd_vehicles,
            self.crowd_ped_cap,
            self.crowd_vehicle_cap,
            self.actors_character,
            self.actors_ragdoll,
            self.actors_cloth,
            self.actors_vehicle,
            self.actor_sim_steps,
            self.streaming_cells,
            self.streaming_degraded,
            self.actor_sync_accepted,
            self.actor_sync_stale,
            self.actors_tracked,
            self.resident_cells,
            self.resident_bytes,
            self.residency_evicted,
            self.residency_rejected,
            self.cinematic_weight,
            events.join(","),
            audio.join(","),
            subtitle,
            self.cinematic_anim,
            labels.join(","),
        )
    }
}

/// One daemon-generated draw: model + painter/shadow metadata.
/// The daemon turns these into `MeshDraw`s with identity
/// transform (vertices are already world-space).
pub struct WorldDraw {
    pub model: Model,
    pub sort_z: f32,
    pub cast_shadow: bool,
}

pub struct WorldBuild {
    pub draws: Vec<WorldDraw>,
    pub stats: WorldStats,
    /// Sky-driven lights, applied by the daemon only when the
    /// sender sent no explicit `lights` object.
    pub sky_lights: Option<SceneLights>,
    /// Cinematic camera pose + weight; daemon blends with
    /// gameplay camera via cinematic::blend_cameras.
    pub cinematic_camera: Option<(CameraPose, f32)>,
}

// ------------------------------------------------------------- mesh helpers

fn draw_mesh(
    name: &str,
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    base_color: [f32; 4],
    roughness: f32,
) -> DrawMesh {
    DrawMesh {
        name: name.to_string(),
        vertices,
        indices,
        base_color,
        texture: None,
        double_sided: false,
        material_name: name.to_string(),
        metallic: 0.0,
        roughness,
        metallic_roughness_texture: None,
        normal_texture: None,
        normal_scale: 1.0,
        emissive: [0.0, 0.0, 0.0],
        emissive_texture: None,
        paint_slot: 0,
        alpha_mode: AlphaMode::Opaque,
        alpha_cutoff: 0.5,
        joints: Vec::new(),
        joint_weights: Vec::new(),
        skin: None,
        morph_targets: Vec::new(),
        node: 0,
        dynamic: false,
    }
}

fn model(name: &str, meshes: Vec<DrawMesh>) -> Model {
    let mut bounds = Bounds::empty();
    for m in &meshes {
        for v in &m.vertices {
            bounds.grow(v.pos);
        }
    }
    Model {
        name: name.to_string(),
        meshes,
        bounds,
        warnings: Vec::new(),
        camera: None,
        node_count: 1,
        material_count: 1,
        texture_count: 0,
        nodes: Vec::new(),
        skins: Vec::new(),
        animations: Vec::new(),
        lights: SceneLights::default(),
        has_lights: false,
    }
}

struct MeshBuilder {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }
    fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3) {
        let n = (b - a).cross(c - a).normalized();
        let base = self.vertices.len() as u32;
        for p in [a, b, c] {
            self.vertices.push(MeshVertex {
                pos: [p.x, p.y, p.z],
                normal: [n.x, n.y, n.z],
                uv: [0.0, 0.0],
            });
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    /// Axis-aligned box centred at `c`, half extents `h`.
    fn box_at(&mut self, c: Vec3, h: Vec3) {
        let (x0, x1) = (c.x - h.x, c.x + h.x);
        let (y0, y1) = (c.y - h.y, c.y + h.y);
        let (z0, z1) = (c.z - h.z, c.z + h.z);
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        // top / bottom
        self.tri(v(x0, y1, z0), v(x0, y1, z1), v(x1, y1, z1));
        self.tri(v(x0, y1, z0), v(x1, y1, z1), v(x1, y1, z0));
        self.tri(v(x0, y0, z0), v(x1, y0, z1), v(x0, y0, z1));
        self.tri(v(x0, y0, z0), v(x1, y0, z0), v(x1, y0, z1));
        // sides
        self.tri(v(x0, y0, z1), v(x1, y0, z1), v(x1, y1, z1));
        self.tri(v(x0, y0, z1), v(x1, y1, z1), v(x0, y1, z1));
        self.tri(v(x1, y0, z0), v(x0, y0, z0), v(x0, y1, z0));
        self.tri(v(x1, y0, z0), v(x0, y1, z0), v(x1, y1, z0));
        self.tri(v(x1, y0, z1), v(x1, y0, z0), v(x1, y1, z0));
        self.tri(v(x1, y0, z1), v(x1, y1, z0), v(x1, y1, z1));
        self.tri(v(x0, y0, z0), v(x0, y0, z1), v(x0, y1, z1));
        self.tri(v(x0, y0, z0), v(x0, y1, z1), v(x0, y1, z0));
    }
    /// Box segment from `a` to `b` with square cross-section
    /// half-width `r` (ragdoll bones, limbs).
    fn segment(&mut self, a: Vec3, b: Vec3, r: f32) {
        let axis = (b - a).normalized();
        if axis == Vec3::ZERO {
            return;
        }
        let helper = if axis.y.abs() > 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let u = axis.cross(helper).normalized() * r;
        let w = axis.cross(u.normalized()).normalized() * r;
        let corners = |p: Vec3| [p + u + w, p + u - w, p - u - w, p - u + w];
        let (ca, cb) = (corners(a), corners(b));
        for i in 0..4 {
            let j = (i + 1) % 4;
            self.tri(ca[i], cb[i], cb[j]);
            self.tri(ca[i], cb[j], ca[j]);
        }
        self.tri(ca[0], ca[2], ca[1]);
        self.tri(ca[0], ca[3], ca[2]);
        self.tri(cb[0], cb[1], cb[2]);
        self.tri(cb[0], cb[2], cb[3]);
    }
    /// Oriented box: centre `c`, half extents `h` along the
    /// orthonormal basis axes (vehicle body/cabin/wheels).
    fn box_oriented(&mut self, c: Vec3, h: Vec3, axes: [Vec3; 3]) {
        let corner = |sx: f32, sy: f32, sz: f32| {
            c + axes[0] * (sx * h.x) + axes[1] * (sy * h.y) + axes[2] * (sz * h.z)
        };
        let v = [
            corner(-1.0, -1.0, -1.0),
            corner(1.0, -1.0, -1.0),
            corner(1.0, 1.0, -1.0),
            corner(-1.0, 1.0, -1.0),
            corner(-1.0, -1.0, 1.0),
            corner(1.0, -1.0, 1.0),
            corner(1.0, 1.0, 1.0),
            corner(-1.0, 1.0, 1.0),
        ];
        for (a, b, cc, d) in [
            (0, 1, 2, 3),
            (5, 4, 7, 6),
            (4, 0, 3, 7),
            (1, 5, 6, 2),
            (3, 2, 6, 7),
            (4, 5, 1, 0),
        ] {
            self.tri(v[a], v[b], v[cc]);
            self.tri(v[a], v[cc], v[d]);
        }
    }
    fn finish(self, name: &str, color: [f32; 4], roughness: f32) -> DrawMesh {
        draw_mesh(name, self.vertices, self.indices, color, roughness)
    }
}

fn hash01(seed: u64, i: u64) -> f32 {
    let mut h = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((h ^ (h >> 31)) % 10_000) as f32 / 10_000.0
}

// ------------------------------------------------------------- terrain

/// Seeded analytic heightfield: island falloff + ridged sines,
/// phase-shifted by seed. Same seed = same terrain everywhere.
fn terrain_heightmap(req: &TerrainReq) -> Heightmap {
    let phase = (req.seed % 628) as f32 / 100.0;
    let amp = req.amplitude_m;
    let mut hm = Heightmap::from_fn(257, 257, req.size_m, |u, v| {
        let (x, z) = ((u - 0.5) * 2.0, (v - 0.5) * 2.0);
        let r = (x * x + z * z).sqrt();
        let hills = (x * 5.1 + phase).sin() * (z * 4.3 + phase * 0.7).cos() * 0.34
            + (x * 11.0 + z * 7.0 + phase).sin() * 0.12
            + (x * 43.0 + phase).sin() * (z * 39.0).cos() * 0.035
            + (1.0 - r).max(0.0).powf(1.6) * 1.3;
        (hills - r * r * 0.9 - 0.14) * amp
    });
    hm.origin_x = req.center[0] - req.size_m / 2.0;
    hm.origin_z = req.center[1] - req.size_m / 2.0;
    hm
}

const SPLAT_PALETTE: [[f32; 3]; 5] = [
    [0.76, 0.70, 0.50], // sand
    [0.25, 0.45, 0.20], // grass
    [0.16, 0.30, 0.16], // forest floor
    [0.42, 0.40, 0.38], // rock
    [0.92, 0.94, 0.97], // snow
];

/// Bake splat weights into an albedo texture over the whole
/// heightmap; chunk UVs (0..1 per chunk) are remapped into it.
fn splat_texture(hm: &Heightmap, edge: u32) -> TextureImage {
    let rules = default_splat_rules();
    let mut rgba = Vec::with_capacity((edge * edge * 4) as usize);
    for j in 0..edge {
        for i in 0..edge {
            let x = hm.origin_x + hm.world_size_x * i as f32 / (edge - 1) as f32;
            let z = hm.origin_z + hm.world_size_z * j as f32 / (edge - 1) as f32;
            let weights = splat_weights(&rules, hm.sample_world(x, z), hm.slope_world(x, z));
            let mut col = [0.0f32; 3];
            for (k, w) in weights.iter().enumerate() {
                let p = SPLAT_PALETTE[k.min(SPLAT_PALETTE.len() - 1)];
                for c in 0..3 {
                    col[c] += p[c] * w;
                }
            }
            rgba.extend_from_slice(&[
                (clamp01(col[0]) * 255.0) as u8,
                (clamp01(col[1]) * 255.0) as u8,
                (clamp01(col[2]) * 255.0) as u8,
                255,
            ]);
        }
    }
    TextureImage {
        width: edge,
        height: edge,
        rgba,
        name: "world-terrain-splat".to_string(),
    }
}

// ------------------------------------------------------------- build

pub fn build_world(req: &WorldRequest, camera_eye: [f32; 3]) -> WorldBuild {
    build_world_session(req, camera_eye, None)
}

pub fn build_world_session(
    req: &WorldRequest,
    camera_eye: [f32; 3],
    session: Option<&mut WorldSession>,
) -> WorldBuild {
    let tier = req.tier.min(2);
    let mut stats = WorldStats {
        tier,
        ..Default::default()
    };
    let mut draws: Vec<WorldDraw> = Vec::new();
    let mut sky_lights = None;
    let mut cinematic_camera = None;
    // v0.16 session: actor sync + streaming residency.
    let mut corrected_pos: HashMap<usize, [f32; 3]> = HashMap::new();
    if let Some(session) = session {
        let (ss, corrected) = session.apply(req);
        corrected_pos = corrected;
        stats.actor_sync_accepted = ss.actor_sync_accepted;
        stats.actor_sync_stale = ss.actor_sync_stale;
        stats.actors_tracked = ss.actors_tracked;
        stats.resident_cells = ss.resident_cells;
        stats.resident_bytes = ss.resident_bytes;
        stats.residency_evicted = ss.residency_evicted;
        stats.residency_rejected = ss.residency_rejected;
        if ss.residency_degraded { stats.streaming_degraded = true; }
        if ss.actors_tracked > 0 { stats.labels.push("actors:state-sync"); }
        if ss.resident_cells > 0 { stats.labels.push("streaming:residency-planned"); }
    }
    // v0.16 cinematic tracks: evaluate real Sequence.
    if let Some(c) = &req.cinematic {
        let frame = c.sequence.evaluate(c.t);
        stats.cinematic_weight = frame.cinematic_weight;
        stats.cinematic_subtitle = frame.subtitle.map(|sub| {
            if sub.speaker.is_empty() { sub.text } else { format!("{}: {}", sub.speaker, sub.text) }
        });
        stats.cinematic_anim = frame.anim.len();
        if c.prev_t >= 0.0 {
            stats.cinematic_events = c.sequence.events_between(c.prev_t, c.t)
                .iter().map(|e| e.name.clone()).collect();
            stats.cinematic_audio = c.sequence.audio_between(c.prev_t, c.t)
                .iter().map(|a| a.clip.clone()).collect();
        }
        if let Some(pose) = frame.camera {
            cinematic_camera = Some((pose, frame.cinematic_weight));
        }
        stats.labels.push("cinematic:sequence-evaluated");
    }
    let eye = Vec3::new(camera_eye[0], camera_eye[1], camera_eye[2]);

    // Streaming/virtualized knobs: parsed + budget-checked;
    // caps below are where they bite today.
    let streaming_q = StreamingQuality::for_tier(tier);
    let vg = VirtualGeometryConfig::for_tier(tier);
    let vt = VirtualTextureConfig::for_tier(tier);
    if let Some(s) = &req.streaming {
        let extent = req.terrain.as_ref().map(|t| t.size_m).unwrap_or(600.0);
        let per_side = (extent / s.cell_size_m).ceil().max(1.0) as usize;
        stats.streaming_cells = per_side * per_side;
        let budget = s
            .texture_budget_mb
            .map(|mb| (mb * 1024.0 * 1024.0) as usize)
            .unwrap_or(streaming_q.texture_budget_bytes);
        // Estimated resident set: splat atlas + VT atlas +
        // cluster residency; over budget = degraded (tier caps
        // already applied), never silently over.
        let estimated = (streaming_q.hlod_atlas_cap_px as usize).pow(2) * 4
            + vt.atlas_bytes(4) as usize
            + vg.residency_budget_bytes as usize;
        stats.streaming_degraded |= estimated > budget + vg.residency_budget_bytes as usize;
        if s.gpu_virtual {
            stats.labels.push("gpu-virtual:knobs-parsed");
        }
        stats.labels.push("streaming:caps-applied");
        if s.virtual_geometry {
            stats.labels.push("virtual-geometry:planned-only");
        }
        if s.virtual_texture {
            stats.labels.push("virtual-texture:planned-only");
        }
        if s.hlod {
            stats.labels.push("hlod:cell-plan");
        }
    }

    // Terrain (+ heightmap kept for vegetation/crowd seating).
    let mut heightmap: Option<Heightmap> = None;
    if let Some(t) = &req.terrain {
        let hm = terrain_heightmap(t);
        let quality = TerrainQuality::for_tier(tier);
        let lod_config = quality.lod_config();
        let rules = default_splat_rules();
        let tex_edge = match tier {
            0 => 128,
            1 => 256,
            _ => 512,
        };
        let texture = splat_texture(&hm, tex_edge);
        let mut counters = TerrainCounters::default();
        let chunk_m = t.size_m / t.chunks_per_side as f32;
        let mut meshes = Vec::new();
        for cz in 0..t.chunks_per_side {
            for cx in 0..t.chunks_per_side {
                let x0 = hm.origin_x + cx as f32 * chunk_m;
                let z0 = hm.origin_z + cz as f32 * chunk_m;
                let centre = Vec3::new(x0 + chunk_m / 2.0, 0.0, z0 + chunk_m / 2.0);
                let lod = lod_config.select(eye.distance(centre));
                let chunk = build_chunk_mesh(
                    &hm,
                    x0,
                    z0,
                    x0 + chunk_m,
                    z0 + chunk_m,
                    lod,
                    &lod_config,
                    &quality,
                    &rules,
                    &mut counters,
                );
                stats.terrain_chunks += 1;
                stats.terrain_tris += chunk.indices.len() / 3;
                if !stats.terrain_lod_levels.contains(&chunk.lod_level) {
                    stats.terrain_lod_levels.push(chunk.lod_level);
                }
                let vertices: Vec<MeshVertex> = chunk
                    .positions
                    .iter()
                    .zip(&chunk.normals)
                    .zip(&chunk.uvs)
                    .map(|((p, n), uv)| MeshVertex {
                        pos: [p.x, p.y, p.z],
                        normal: [n.x, n.y, n.z],
                        // Chunk UV -> whole-heightmap UV.
                        uv: [
                            (cx as f32 + uv.x) / t.chunks_per_side as f32,
                            (cz as f32 + uv.y) / t.chunks_per_side as f32,
                        ],
                    })
                    .collect();
                let mut mesh = draw_mesh(
                    "world-terrain",
                    vertices,
                    chunk.indices,
                    [1.0, 1.0, 1.0, 1.0],
                    0.95,
                );
                mesh.texture = Some(texture.clone());
                meshes.push(mesh);
            }
        }
        stats.labels.push("terrain:daemon-mesh");
        draws.push(WorldDraw {
            model: model("world-terrain", meshes),
            sort_z: t.center[1],
            cast_shadow: true,
        });
        heightmap = Some(hm);
    }

    // Water: Gerstner-displaced grid.
    if let Some(w) = &req.water {
        let quality = WaterSkyQuality::for_tier(tier);
        let mut gerstner = default_gerstner_waves();
        gerstner.truncate(w.waves.max(1));
        while gerstner.len() < w.waves {
            let mut extra = gerstner[gerstner.len() - 1];
            extra.wavelength_m *= 0.6;
            extra.amplitude_m *= 0.6;
            gerstner.push(extra);
        }
        let detail = default_waves();
        let res = match tier {
            0 => 33usize,
            1 => 65,
            _ => 97,
        };
        let mut counters = WaterSkyCounters::default();
        let mut vertices = Vec::with_capacity(res * res);
        for j in 0..res {
            for i in 0..res {
                let x = w.center[0] - w.size_m / 2.0 + w.size_m * i as f32 / (res - 1) as f32;
                let z = w.center[1] - w.size_m / 2.0 + w.size_m * j as f32 / (res - 1) as f32;
                let sample = evaluate_water_surface(
                    &gerstner,
                    &detail,
                    Vec3::new(x, w.level_m, z),
                    req.time_s,
                    &quality,
                    &mut counters,
                );
                let p = Vec3::new(x, w.level_m, z) + sample.displacement;
                vertices.push(MeshVertex {
                    pos: [p.x, p.y, p.z],
                    normal: [sample.normal.x, sample.normal.y, sample.normal.z],
                    uv: [i as f32 / (res - 1) as f32, j as f32 / (res - 1) as f32],
                });
            }
        }
        let mut indices = Vec::new();
        for j in 0..res - 1 {
            for i in 0..res - 1 {
                let a = (j * res + i) as u32;
                let b = a + 1;
                let c = a + res as u32;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        stats.water_verts = vertices.len();
        stats.water_waves = gerstner.len().min(quality.max_gerstner_waves);
        let mut mesh = draw_mesh(
            "world-water",
            vertices,
            indices,
            [0.05, 0.22, 0.38, 0.82],
            0.08,
        );
        mesh.alpha_mode = AlphaMode::Blend;
        mesh.double_sided = true;
        stats.labels.push("water:gerstner-cpu-displaced");
        draws.push(WorldDraw {
            model: model("world-water", vec![mesh]),
            sort_z: w.center[1],
            cast_shadow: false,
        });
    }

    // Sky dome + optional light driving.
    if let Some(s) = &req.sky {
        let state = sky_state(s.time_hours, s.latitude_deg, s.day_of_year);
        // Vertical gradient texture sampled by dome UV.y.
        let rows = 64u32;
        let mut rgba = Vec::with_capacity((rows * 4) as usize);
        for j in 0..rows {
            let y = j as f32 / (rows - 1) as f32; // 0 horizon, 1 zenith
            let dir = Vec3::new(0.0, y, -((1.0 - y * y).max(0.0)).sqrt());
            let col = sky_gradient(&state, dir);
            rgba.extend_from_slice(&[
                (clamp01(col.x) * 255.0) as u8,
                (clamp01(col.y) * 255.0) as u8,
                (clamp01(col.z) * 255.0) as u8,
                255,
            ]);
        }
        let gradient = TextureImage {
            width: 1,
            height: rows,
            rgba,
            name: "world-sky-gradient".to_string(),
        };
        // Inverted sphere around the camera, inside far plane.
        let radius = 350.0f32;
        let (rings, segs) = (12usize, 24usize);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for ring in 0..=rings {
            let phi = std::f32::consts::PI * ring as f32 / rings as f32;
            for seg in 0..=segs {
                let theta = std::f32::consts::TAU * seg as f32 / segs as f32;
                let dir = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
                let p = eye + dir * radius;
                vertices.push(MeshVertex {
                    pos: [p.x, p.y, p.z],
                    normal: [-dir.x, -dir.y, -dir.z],
                    uv: [0.0, clamp01(dir.y)],
                });
            }
        }
        for ring in 0..rings {
            for seg in 0..segs {
                let a = (ring * (segs + 1) + seg) as u32;
                let b = a + 1;
                let c = a + (segs + 1) as u32;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
        let mut mesh = draw_mesh("world-sky", vertices, indices, [0.0, 0.0, 0.0, 1.0], 1.0);
        mesh.emissive = [1.0, 1.0, 1.0];
        mesh.emissive_texture = Some(gradient);
        mesh.double_sided = true;
        stats.labels.push("sky:gradient-dome");
        draws.push(WorldDraw {
            model: model("world-sky", vec![mesh]),
            sort_z: f32::MIN / 2.0,
            cast_shadow: false,
        });
        if s.drive_lights {
            stats.sky_drives_lights = true;
            let mut lights = SceneLights::default();
            lights.directional = Some(DirectionalLight {
                direction: [
                    state.sun.direction.x,
                    state.sun.direction.y.max(0.05),
                    state.sun.direction.z,
                ],
                color: [state.sun_colour.x, state.sun_colour.y, state.sun_colour.z],
                intensity: state.sun_intensity,
                cast_shadow: state.sun_intensity > 0.05,
            });
            lights.ambient_sky = [
                state.ambient_colour.x,
                state.ambient_colour.y,
                state.ambient_colour.z,
            ];
            lights.ambient_intensity = state.ambient_intensity;
            lights.fog_color = [state.fog_colour.x, state.fog_colour.y, state.fog_colour.z];
            lights.fog_density = 0.0016;
            lights.fog_height_falloff = 0.08;
            lights.time = req.time_s;
            sky_lights = Some(lights);
        }
    }

    // Vegetation: scatter on the terrain heightmap, merged.
    if let (Some(v), Some(hm)) = (&req.vegetation, &heightmap) {
        let quality = VegetationQuality::for_tier(tier);
        let params = ScatterParams {
            density_per_m2: v.density_per_m2,
            seed: v.seed,
            max_instances: v.max_instances.min(MAX_VEGETATION_MERGED),
            min_height: 0.5,
            ..ScatterParams::default()
        };
        let mut counters = VegetationCounters::default();
        let instances = scatter_for_quality(
            hm,
            &DensityMask::uniform(1.0),
            hm.origin_x,
            hm.origin_z,
            hm.origin_x + hm.world_size_x,
            hm.origin_z + hm.world_size_z,
            &params,
            &quality,
            &mut counters,
        );
        let wind = WindParams {
            speed: v.wind_speed,
            ..WindParams::for_quality(&quality)
        };
        let mut trunks = MeshBuilder::new();
        let mut canopies = MeshBuilder::new();
        for inst in &instances {
            let s = inst.scale;
            let sway = wind_sway(inst.position, inst.phase, 1.0, req.time_s, &wind);
            let base = inst.position;
            trunks.box_at(
                base + Vec3::new(0.0, 0.9 * s, 0.0),
                Vec3::new(0.12 * s, 0.9 * s, 0.12 * s),
            );
            // Two stacked cones (4-sided pyramids) as canopy.
            for (h0, h1, r) in [(1.4, 3.4, 1.15), (2.6, 4.6, 0.8)] {
                let apex = base + Vec3::new(sway.x, h1 * s, sway.z);
                let ring = [
                    base + Vec3::new(r * s, h0 * s, 0.0),
                    base + Vec3::new(0.0, h0 * s, r * s),
                    base + Vec3::new(-r * s, h0 * s, 0.0),
                    base + Vec3::new(0.0, h0 * s, -r * s),
                ];
                for i in 0..4 {
                    canopies.tri(ring[i], ring[(i + 1) % 4], apex);
                }
            }
        }
        stats.vegetation_instances = instances.len();
        if !instances.is_empty() {
            stats.labels.push("vegetation:cpu-merged");
            draws.push(WorldDraw {
                model: model(
                    "world-vegetation",
                    vec![
                        trunks.finish("world-trunks", [0.32, 0.22, 0.14, 1.0], 0.95),
                        canopies.finish("world-canopy", [0.16, 0.34, 0.16, 1.0], 0.9),
                    ],
                ),
                sort_z: 0.0,
                cast_shadow: true,
            });
        }
    } else if req.vegetation.is_some() {
        stats.labels.push("vegetation:needs-terrain");
    }

    // Crowd/traffic: deterministic seeded agents, tier caps.
    if let Some(c) = &req.crowd {
        let config = CrowdTrafficConfig::for_tier(tier);
        stats.crowd_ped_cap = config.effective_max_pedestrians();
        stats.crowd_vehicle_cap = config.effective_max_vehicles();
        let peds = c.pedestrians.min(stats.crowd_ped_cap);
        let vehicles = c.vehicles.min(stats.crowd_vehicle_cap);
        stats.crowd_pedestrians = peds;
        stats.crowd_vehicles = vehicles;
        let ground = |x: f32, z: f32| -> f32 {
            heightmap
                .as_ref()
                .map(|hm| hm.sample_world(x, z).max(0.0))
                .unwrap_or(0.0)
        };
        let palette: [[f32; 4]; 4] = [
            [0.75, 0.3, 0.3, 1.0],
            [0.3, 0.45, 0.8, 1.0],
            [0.85, 0.7, 0.25, 1.0],
            [0.4, 0.75, 0.45, 1.0],
        ];
        let mut builders: Vec<MeshBuilder> = (0..4).map(|_| MeshBuilder::new()).collect();
        let mut heads = MeshBuilder::new();
        for i in 0..peds {
            let lane = (hash01(c.seed, i as u64) - 0.5) * c.area_m;
            let speed = 1.1 + hash01(c.seed, 1000 + i as u64) * 0.7;
            let dir = if i % 2 == 0 { 1.0 } else { -1.0 };
            let along = ((hash01(c.seed, 2000 + i as u64) * c.area_m + dir * req.time_s * speed)
                .rem_euclid(c.area_m))
                - c.area_m / 2.0;
            let (x, z) = (c.center[0] + lane * 0.35, c.center[1] + along);
            let y = ground(x, z);
            let bob = (req.time_s * 7.0 + i as f32).sin().abs() * 0.05;
            builders[i % 4].box_at(Vec3::new(x, y + 0.85 + bob, z), Vec3::new(0.21, 0.55, 0.14));
            heads.box_at(Vec3::new(x, y + 1.62 + bob, z), Vec3::new(0.13, 0.15, 0.13));
        }
        let mut car_bodies: Vec<MeshBuilder> = (0..4).map(|_| MeshBuilder::new()).collect();
        let mut cabins = MeshBuilder::new();
        for i in 0..vehicles {
            let lane_x = c.center[0] + ((i % 4) as f32 - 1.5) * 4.2;
            let speed = 7.0 + hash01(c.seed, 3000 + i as u64) * 6.0;
            let dir = if i % 2 == 0 { 1.0 } else { -1.0 };
            let along = ((hash01(c.seed, 4000 + i as u64) * c.area_m + dir * req.time_s * speed)
                .rem_euclid(c.area_m))
                - c.area_m / 2.0;
            let z = c.center[1] + along;
            let y = ground(lane_x, z);
            car_bodies[i % 4].box_at(Vec3::new(lane_x, y + 0.55, z), Vec3::new(0.92, 0.38, 2.2));
            cabins.box_at(
                Vec3::new(lane_x, y + 1.05, z - dir * 0.15),
                Vec3::new(0.8, 0.3, 1.05),
            );
        }
        if peds + vehicles > 0 {
            stats.labels.push("crowd:daemon-procedural-agents");
            let mut meshes: Vec<DrawMesh> = builders
                .into_iter()
                .enumerate()
                .filter(|(_, b)| !b.indices.is_empty())
                .map(|(i, b)| b.finish("world-pedestrians", palette[i], 0.85))
                .collect();
            if !heads.indices.is_empty() {
                meshes.push(heads.finish("world-heads", [0.85, 0.65, 0.5, 1.0], 0.8));
            }
            meshes.extend(
                car_bodies
                    .into_iter()
                    .enumerate()
                    .filter(|(_, b)| !b.indices.is_empty())
                    .map(|(i, b)| b.finish("world-vehicles", palette[(i + 1) % 4], 0.35)),
            );
            if !cabins.indices.is_empty() {
                meshes.push(cabins.finish("world-cabins", [0.1, 0.12, 0.16, 1.0], 0.15));
            }
            draws.push(WorldDraw {
                model: model("world-crowd", meshes),
                sort_z: c.center[1],
                cast_shadow: true,
            });
        }
    }

    // Actors: character / ragdoll / cloth (stateless re-sim).
    for (actor_idx, actor) in req.actors.iter().enumerate() {
        let base = corrected_pos.get(&actor_idx).copied().unwrap_or(actor.pos);
        let pos = Vec3::new(base[0], base[1], base[2]);
        let color = [actor.color[0], actor.color[1], actor.color[2], 1.0];
        match actor.kind {
            ActorKind::Character => {
                stats.actors_character += 1;
                let cfg = CapsuleConfig::default();
                let mut body = MeshBuilder::new();
                body.segment(
                    pos + Vec3::new(0.0, cfg.radius, 0.0),
                    pos + Vec3::new(0.0, cfg.height - cfg.radius, 0.0),
                    cfg.radius * 0.82,
                );
                let mut head = MeshBuilder::new();
                head.box_at(
                    pos + Vec3::new(0.0, cfg.height + 0.12, 0.0),
                    Vec3::new(0.14, 0.16, 0.14),
                );
                draws.push(WorldDraw {
                    model: model(
                        "world-character",
                        vec![
                            body.finish("world-character-body", color, 0.7),
                            head.finish("world-character-head", [0.85, 0.65, 0.5, 1.0], 0.8),
                        ],
                    ),
                    sort_z: base[2],
                    cast_shadow: true,
                });
            }
            ActorKind::Ragdoll => {
                stats.actors_ragdoll += 1;
                let pelvis = pos + Vec3::new(0.0, 0.95, 0.0);
                let mut ragdoll = Ragdoll::humanoid(pelvis);
                ragdoll.set_tier(tier);
                ragdoll.colliders = vec![crate::ragdoll::RagdollCollider::ground(base[1])];
                for cap in &mut ragdoll.weight_caps {
                    *cap = actor.blend;
                }
                let rest = Pose::rest(&ragdoll.bones, pelvis);
                ragdoll.activate(
                    &rest,
                    Vec3::ZERO,
                    1, // chest
                    Vec3::new(actor.impulse[0], actor.impulse[1], actor.impulse[2]),
                );
                let steps = ((actor.sim_seconds * 60.0).round() as usize).min(match tier {
                    0 => 30,
                    1 => 60,
                    _ => 120,
                });
                let mut pose = rest.clone();
                for _ in 0..steps {
                    pose = ragdoll.update(1.0 / 60.0, &rest);
                }
                stats.actor_sim_steps += steps;
                let mut body = MeshBuilder::new();
                for (i, bone) in ragdoll.bones.iter().enumerate() {
                    if let Some(parent) = bone.parent {
                        body.segment(pose.positions[parent], pose.positions[i], bone.radius);
                    }
                }
                stats.labels.push("ragdoll:stateless-resim");
                draws.push(WorldDraw {
                    model: model(
                        "world-ragdoll",
                        vec![body.finish("world-ragdoll-body", color, 0.75)],
                    ),
                    sort_z: base[2],
                    cast_shadow: true,
                });
            }
            ActorKind::Cloth => {
                stats.actors_cloth += 1;
                let (cols, rows) = match tier {
                    0 => (9usize, 11usize),
                    1 => (13, 17),
                    _ => (17, 23),
                };
                let spacing_x = actor.width_m / (cols - 1) as f32;
                let origin = pos + Vec3::new(-actor.width_m / 2.0, actor.height_m, 0.0);
                let mut cloth = Cloth::grid(cols, rows, spacing_x, origin, true);
                cloth.set_tier(tier);
                let env = ClothEnv {
                    wind: Vec3::new(actor.wind[0], actor.wind[1], actor.wind[2]),
                    ..ClothEnv::default()
                };
                let steps = ((actor.sim_seconds * 60.0).round() as usize).min(match tier {
                    0 => 30,
                    1 => 60,
                    _ => 120,
                });
                for _ in 0..steps {
                    cloth.step(1.0 / 60.0, &env);
                }
                stats.actor_sim_steps += steps;
                let positions = cloth.positions();
                let mut vertices = Vec::with_capacity(positions.len());
                for (idx, p) in positions.iter().enumerate() {
                    let col = idx % cols;
                    let row = idx / cols;
                    let right = positions
                        .get(idx + 1)
                        .filter(|_| col + 1 < cols)
                        .copied()
                        .unwrap_or(*p)
                        - *p;
                    let down = positions
                        .get(idx + cols)
                        .filter(|_| row + 1 < rows)
                        .copied()
                        .unwrap_or(*p)
                        - *p;
                    let n = right.cross(down).normalized();
                    let n = if n == Vec3::ZERO {
                        Vec3::new(0.0, 0.0, 1.0)
                    } else {
                        n
                    };
                    vertices.push(MeshVertex {
                        pos: [p.x, p.y, p.z],
                        normal: [n.x, n.y, n.z],
                        uv: [
                            col as f32 / (cols - 1) as f32,
                            row as f32 / (rows - 1) as f32,
                        ],
                    });
                }
                let indices: Vec<u32> = cloth
                    .triangles
                    .iter()
                    .flat_map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
                    .collect();
                let mut mesh = draw_mesh("world-cloth", vertices, indices, color, 0.9);
                mesh.double_sided = true;
                stats.labels.push("cloth:stateless-resim");
                draws.push(WorldDraw {
                    model: model("world-cloth", vec![mesh]),
                    sort_z: base[2],
                    cast_shadow: true,
                });
            }
            ActorKind::Vehicle => {
                stats.actors_vehicle += 1;
                // Real vehicle sim (v0.18.0): seed from the
                // synced pose/velocity, drive with the
                // actor's input for simSeconds on flat
                // ground at the actor's datum. simSeconds 0
                // renders exactly at the synced pose (the
                // Underground per-frame sync path: sender
                // simulated, daemon renders + dead-reckons
                // stale seqs via the session above).
                let spec = VehicleSpec::stock();
                let mut car = Vehicle::new(base[0], base[2], actor.heading, &spec);
                car.y = base[1] + REST_HEIGHT;
                car.vx = actor.vel[0];
                car.vy = actor.vel[1];
                car.vz = actor.vel[2];
                car.steer_angle = actor.steer_angle;
                car.wheel_spin = actor.wheel_spin;
                let steps = ((actor.sim_seconds / VEHICLE_FIXED_DT).round() as usize).min(
                    match tier {
                        0 => 60,
                        1 => 120,
                        _ => 180,
                    },
                );
                if steps > 0 {
                    let input = VehicleInput {
                        steer: actor.steer,
                        throttle: actor.throttle,
                        brake: actor.brake,
                        handbrake: actor.handbrake,
                        nitro: actor.nitro,
                        shift_up: false,
                        shift_down: false,
                    };
                    let ground = base[1];
                    for _ in 0..steps {
                        step_vehicle(&mut car, &spec, &input, &|_, _| ground, VEHICLE_FIXED_DT);
                    }
                    stats.actor_sim_steps += steps;
                    stats.labels.push("vehicle:stateless-resim");
                } else {
                    stats.labels.push("vehicle:synced-pose");
                }
                // Body basis: forward (sin,cos) heading,
                // pitch/roll attitude (sender + re-sim).
                let (fx, fz) = car.forward();
                let (rx, rz) = car.right();
                let pitch = actor.pitch + car.pitch;
                let roll = actor.roll + car.roll;
                let forward = Vec3::new(fx * pitch.cos(), pitch.sin(), fz * pitch.cos()).normalized();
                let right0 = Vec3::new(rx, 0.0, rz);
                let up0 = forward.cross(right0).normalized();
                let right = (right0 * roll.cos() + up0 * roll.sin()).normalized();
                // forward x right = up in this frame
                // (right x forward points down — llvmpipe
                // screenshot showed wheels/cabin inverted).
                let up = forward.cross(right).normalized();
                let centre = Vec3::new(car.x, car.y, car.z);
                let axes = [right, up, forward];
                let mut body = MeshBuilder::new();
                // Lower body + nose taper block + rear deck.
                body.box_oriented(centre + up * 0.18, Vec3::new(0.92, 0.30, 2.20), axes);
                body.box_oriented(
                    centre + forward * 1.95 + up * 0.05,
                    Vec3::new(0.86, 0.20, 0.45),
                    axes,
                );
                body.box_oriented(
                    centre - forward * 1.95 + up * 0.34,
                    Vec3::new(0.90, 0.10, 0.40),
                    axes,
                );
                let mut cabin = MeshBuilder::new();
                cabin.box_oriented(
                    centre - forward * 0.15 + up * 0.62,
                    Vec3::new(0.80, 0.28, 1.05),
                    axes,
                );
                // Wheels: front pair steered, all spun.
                let mut wheels = MeshBuilder::new();
                for (side, front_axle) in [(-1.0f32, true), (1.0, true), (-1.0, false), (1.0, false)] {
                    let steer = if front_axle { car.steer_angle } else { 0.0 };
                    let wf = (forward * steer.cos() + right * steer.sin()).normalized();
                    let wr = (right * steer.cos() - forward * steer.sin()).normalized();
                    let hub = centre
                        + right * (side * 0.88)
                        + forward * (if front_axle { 1.42 } else { -1.42 })
                        - up * (REST_HEIGHT - WHEEL_RADIUS + 0.02);
                    // Spin shows as a spoke box rotating in
                    // the wheel plane.
                    let spoke_dir = (wf * car.wheel_spin.cos() + up * car.wheel_spin.sin()).normalized();
                    let spoke_side = wr.cross(spoke_dir).normalized();
                    wheels.box_oriented(
                        hub,
                        Vec3::new(0.14, WHEEL_RADIUS, WHEEL_RADIUS),
                        [wr, up, wf],
                    );
                    wheels.box_oriented(
                        hub + wr * (side * 0.15),
                        Vec3::new(0.03, 0.07, WHEEL_RADIUS * 0.92),
                        [wr, spoke_side, spoke_dir],
                    );
                }
                // Headlight / taillight emissive-look blocks
                // (bright albedo; real emissive is the model
                // path's job).
                let mut lights = MeshBuilder::new();
                for side in [-1.0f32, 1.0] {
                    lights.box_oriented(
                        centre + right * (side * 0.62) + forward * 2.38 + up * 0.12,
                        Vec3::new(0.22, 0.09, 0.05),
                        axes,
                    );
                }
                let mut tail = MeshBuilder::new();
                tail.box_oriented(
                    centre - forward * 2.38 + up * 0.22,
                    Vec3::new(0.78, 0.08, 0.05),
                    axes,
                );
                draws.push(WorldDraw {
                    model: model(
                        "world-vehicle",
                        vec![
                            body.finish("world-vehicle-body", color, 0.35),
                            cabin.finish("world-vehicle-cabin", [0.08, 0.10, 0.14, 1.0], 0.15),
                            wheels.finish("world-vehicle-wheels", [0.05, 0.05, 0.06, 1.0], 0.9),
                            lights.finish("world-vehicle-headlights", [1.0, 0.95, 0.80, 1.0], 0.4),
                            tail.finish("world-vehicle-taillights", [0.85, 0.08, 0.10, 1.0], 0.4),
                        ],
                    ),
                    sort_z: car.z,
                    cast_shadow: true,
                });
            }
        }
    }
    stats.labels.sort_unstable();
    stats.labels.dedup();
    let _ = clamp; // (kept for parity with sibling modules)
    WorldBuild {
        draws,
        stats,
        sky_lights,
        cinematic_camera,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> WorldRequest {
        let root = crate::json::parse(json).unwrap();
        parse_world(&root).unwrap().expect("world parsed")
    }

    const FULL: &str = r#"{"w":800,"h":600,"quads":[],
        "camera3d":{"eye":[0,18,42],"target":[0,4,-40],"fov":62},
        "world":{"v":1,"tier":1,"time":12.3,
          "terrain":{"seed":7,"size":600,"amplitude":42,"center":[0,-80],"chunks":2},
          "water":{"level":0,"size":600,"center":[0,-80],"waves":4},
          "sky":{"timeHours":17.4,"latitude":41.76,"dayOfYear":200},
          "vegetation":{"density":0.02,"seed":3,"maxInstances":800},
          "crowd":{"pedestrians":40,"vehicles":12,"seed":5,"area":140,"center":[0,-40]},
          "actors":[{"kind":"character","pos":[0,2,-20]},
                    {"kind":"ragdoll","pos":[3,2,-22],"blend":0.8,"impulse":[60,40,0],"simSeconds":0.6},
                    {"kind":"cloth","pos":[-3,4,-24],"wind":[3,0,1],"simSeconds":0.8}],
          "streaming":{"cellSize":100}}}"#;

    #[test]
    fn parses_and_builds_full_world() {
        let req = parse(FULL);
        let build = build_world(&req, [0.0, 18.0, 42.0]);
        let s = &build.stats;
        assert_eq!(s.terrain_chunks, 4);
        assert!(s.terrain_tris > 1000);
        assert!(s.water_verts > 1000);
        assert!(s.sky_drives_lights);
        assert!(build.sky_lights.is_some());
        assert!(s.vegetation_instances > 0);
        assert_eq!(s.crowd_pedestrians, 40);
        assert_eq!(s.crowd_vehicles, 12);
        assert_eq!(s.actors_character, 1);
        assert_eq!(s.actors_ragdoll, 1);
        assert_eq!(s.actors_cloth, 1);
        assert!(s.actor_sim_steps > 0);
        assert_eq!(s.streaming_cells, 36);
        assert!(s.labels.contains(&"terrain:daemon-mesh"));
        assert!(s.labels.contains(&"virtual-geometry:planned-only"));
        assert!(!build.draws.is_empty());
        for draw in &build.draws {
            assert!(draw.model.triangle_count() > 0, "{}", draw.model.name);
        }
        let json = s.to_json();
        assert!(json.starts_with("\"world\":{"));
        assert!(json.contains("\"tier\":1"));
    }

    #[test]
    fn legacy_payload_has_no_world() {
        let root = crate::json::parse(r#"{"w":10,"h":10,"quads":[]}"#).unwrap();
        assert!(parse_world(&root).unwrap().is_none());
    }

    #[test]
    fn bad_world_shapes_error_never_panic() {
        for bad in [
            r#"{"world":{"v":99}}"#,
            r#"{"world":{"actors":[{"kind":"dragon","pos":[0,0,0]}]}}"#,
            r#"{"world":{"actors":[{"kind":"cloth"}]}}"#,
            r#"{"world":{"actors":"nope"}}"#,
        ] {
            let root = crate::json::parse(bad).unwrap();
            assert!(parse_world(&root).is_err(), "accepted: {bad}");
        }
        // Wild numbers clamp instead of erroring.
        let req = parse(
            r#"{"world":{"tier":99,"terrain":{"size":99999,"chunks":99},
                        "crowd":{"pedestrians":99999,"vehicles":99999}}}"#,
        );
        assert_eq!(req.tier, 2);
        assert_eq!(req.terrain.as_ref().unwrap().chunks_per_side, 4);
        let build = build_world(&req, [0.0, 10.0, 30.0]);
        assert!(build.stats.crowd_pedestrians <= build.stats.crowd_ped_cap);
        assert!(build.stats.crowd_vehicles <= build.stats.crowd_vehicle_cap);
    }

    #[test]
    fn tier_scaling_is_monotonic() {
        let mut counts = Vec::new();
        for tier in [0u8, 1, 2] {
            let req = parse(&FULL.replace("\"tier\":1", &format!("\"tier\":{tier}")));
            let build = build_world(&req, [0.0, 18.0, 42.0]);
            counts.push((
                build.stats.terrain_tris,
                build.stats.water_verts,
                build.stats.crowd_ped_cap,
            ));
        }
        assert!(counts[0].0 <= counts[1].0 && counts[1].0 <= counts[2].0);
        assert!(counts[0].1 < counts[1].1 && counts[1].1 < counts[2].1);
        assert!(counts[0].2 < counts[1].2 && counts[1].2 < counts[2].2);
    }

    #[test]
    fn deterministic_same_seed_same_stats() {
        let req = parse(FULL);
        let a = build_world(&req, [0.0, 18.0, 42.0]).stats;
        let b = build_world(&req, [0.0, 18.0, 42.0]).stats;
        assert_eq!(a, b);
    }

    #[test]
    fn ragdoll_and_cloth_actually_move() {
        // Zero impulse / zero wind vs pushed: vertex clouds differ.
        let still = parse(
            r#"{"world":{"tier":1,"actors":[
                {"kind":"ragdoll","pos":[0,0,0],"impulse":[0,0,0],"simSeconds":0.6},
                {"kind":"cloth","pos":[5,0,0],"wind":[0,0,0],"simSeconds":0.8}]}}"#,
        );
        let pushed = parse(
            r#"{"world":{"tier":1,"actors":[
                {"kind":"ragdoll","pos":[0,0,0],"impulse":[120,60,0],"simSeconds":0.6},
                {"kind":"cloth","pos":[5,0,0],"wind":[8,0,4],"simSeconds":0.8}]}}"#,
        );
        let centroid_x = |req: &WorldRequest| -> f32 {
            let build = build_world(req, [0.0, 5.0, 20.0]);
            let (mut sum, mut n) = (0.0f32, 0usize);
            for draw in &build.draws {
                for mesh in &draw.model.meshes {
                    for v in &mesh.vertices {
                        sum += v.pos[0] + v.pos[2];
                        n += 1;
                    }
                }
            }
            sum / n.max(1) as f32
        };
        assert!(
            (centroid_x(&pushed) - centroid_x(&still)).abs() > 0.05,
            "impulse/wind must move the simulated meshes"
        );
    }
    #[test]
    fn actor_state_sync_rejects_stale_and_dead_reckons() {
        let mut session = WorldSession::new();
        let f1 = parse(r#"{"world":{"tier":1,"time":10,"actors":[
            {"id":"hero","seq":5,"kind":"character","pos":[0,0,0],"vel":[2,0,0]}]}}"#);
        let b1 = build_world_session(&f1, [0.0,5.0,20.0], Some(&mut session));
        assert_eq!(b1.stats.actor_sync_accepted, 1);
        assert_eq!(b1.stats.actors_tracked, 1);
        // Stale seq at t=11: rejected, pos dead-reckoned +2m.
        let f2 = parse(r#"{"world":{"tier":1,"time":11,"actors":[
            {"id":"hero","seq":3,"kind":"character","pos":[99,0,0],"vel":[0,0,0]}]}}"#);
        let b2 = build_world_session(&f2, [0.0,5.0,20.0], Some(&mut session));
        assert_eq!(b2.stats.actor_sync_stale, 1);
        assert_eq!(b2.stats.actor_sync_accepted, 0);
        let xs: Vec<f32> = b2.draws.iter().flat_map(|d| d.model.meshes.iter()
            .flat_map(|m| m.vertices.iter().map(|v| v.pos[0]))).collect();
        assert!(xs.iter().all(|x| *x < 10.0), "stale pos must not teleport: {xs:?}");
        assert!(xs.iter().any(|x| *x > 1.0), "dead reckoning must advance");
        // Fresh seq accepted again.
        let f3 = parse(r#"{"world":{"tier":1,"time":12,"actors":[
            {"id":"hero","seq":6,"kind":"character","pos":[4,0,0],"vel":[2,0,0]}]}}"#);
        let b3 = build_world_session(&f3, [0.0,5.0,20.0], Some(&mut session));
        assert_eq!(b3.stats.actor_sync_accepted, 1);
        assert!(b3.stats.to_json().contains("\"actorSyncAccepted\":1"));
    }

    #[test]
    fn streaming_residency_plans_evicts_and_degrades() {
        let mut session = WorldSession::new();
        // Budget 3MB, four 1MB cells in radius: nearest 3 resident.
        let req = parse(r#"{"world":{"tier":1,"streaming":{"focus":[0,0],"radius":500,"budgetMb":3,
            "cells":[{"id":1,"center":[0,0],"bytes":1048576,"tris":100},
                     {"id":2,"center":[100,0],"bytes":1048576,"tris":100},
                     {"id":3,"center":[200,0],"bytes":1048576,"tris":100},
                     {"id":4,"center":[300,0],"bytes":1048576,"tris":100},
                     {"id":5,"center":[5000,0],"bytes":1048576,"tris":100}]}}}"#);
        let b = build_world_session(&req, [0.0,5.0,20.0], Some(&mut session));
        assert_eq!(b.stats.resident_cells, 3);
        assert!(b.stats.resident_bytes <= 3 * 1024 * 1024);
        assert!(b.stats.labels.contains(&"streaming:residency-planned"));
        // Move focus far away: old cells released, cell 5 loads.
        let req2 = parse(r#"{"world":{"tier":1,"streaming":{"focus":[5000,0],"radius":500,"budgetMb":3,
            "cells":[{"id":1,"center":[0,0],"bytes":1048576},
                     {"id":5,"center":[5000,0],"bytes":1048576}]}}}"#);
        let b2 = build_world_session(&req2, [0.0,5.0,20.0], Some(&mut session));
        assert_eq!(b2.stats.resident_cells, 1);
        // Oversize cell rejected + degraded, never panic.
        let req3 = parse(r#"{"world":{"tier":1,"streaming":{"focus":[0,0],"radius":500,"budgetMb":1,
            "cells":[{"id":9,"center":[0,0],"bytes":104857600}]}}}"#);
        let b3 = build_world_session(&req3, [0.0,5.0,20.0], Some(&mut session));
        assert!(b3.stats.residency_rejected >= 1);
        assert!(b3.stats.streaming_degraded);
    }

    #[test]
    fn cinematic_tracks_evaluate_over_protocol() {
        let req = parse(r#"{"world":{"tier":1,"cinematic":{"t":5,"prevT":4,"duration":10,
            "blendIn":1,"blendOut":1,
            "camera":[{"t":0,"pos":[0,2,10],"lookAt":[0,1,0],"fov":50},
                      {"t":10,"pos":[10,4,10],"lookAt":[0,1,0],"fov":70}],
            "subtitles":[{"start":4,"end":6,"speaker":"Hero","text":"We go."}],
            "events":[{"t":4.5,"name":"door-open","actor":"hero"}],
            "audio":[{"t":4.8,"clip":"sting","volume":0.8}],
            "anim":[{"actor":"hero","clip":2,"start":4,"duration":3,"blend":0.25}]}}}"#);
        let b = build_world(&req, [0.0,5.0,20.0]);
        assert!(b.stats.cinematic_weight > 0.9);
        assert_eq!(b.stats.cinematic_subtitle.as_deref(), Some("Hero: We go."));
        assert_eq!(b.stats.cinematic_events, vec!["door-open".to_string()]);
        assert_eq!(b.stats.cinematic_audio, vec!["sting".to_string()]);
        assert_eq!(b.stats.cinematic_anim, 1);
        let (pose, w) = b.cinematic_camera.expect("cinematic camera");
        assert!(w > 0.9 && pose.position.x > 3.0 && pose.position.x < 7.0);
        assert!(b.stats.to_json().contains("door-open"));
        // Bad cinematic shape errors, never panics.
        let root = crate::json::parse(r#"{"world":{"cinematic":{"camera":[{"t":0}]}}}"#).unwrap();
        assert!(parse_world(&root).is_err());
    }

    #[test]
    fn vehicle_actor_resims_and_syncs() {
        // v0.18.0 vehicle kind: throttle re-sim moves the
        // car along its heading; simSeconds 0 renders the
        // synced pose; stats/labels/json carry it.
        let parked = parse(
            r#"{"world":{"tier":1,"actors":[
                {"id":"player","seq":1,"kind":"vehicle","pos":[0,0,0],"heading":0,
                 "color":[0.2,0.4,0.9],"simSeconds":0}]}}"#,
        );
        let driven = parse(
            r#"{"world":{"tier":1,"actors":[
                {"id":"player","seq":2,"kind":"vehicle","pos":[0,0,0],"heading":0,
                 "throttle":1,"simSeconds":2}]}}"#,
        );
        assert_eq!(parked.actors[0].kind, ActorKind::Vehicle);
        let centroid_z = |req: &WorldRequest| -> f32 {
            let build = build_world(req, [0.0, 5.0, -20.0]);
            assert_eq!(build.stats.actors_vehicle, 1);
            assert!(build.stats.to_json().contains("\"actorsVehicle\":1"));
            let (mut sum, mut n) = (0.0f32, 0usize);
            for draw in &build.draws {
                assert_eq!(draw.model.name, "world-vehicle");
                assert!(draw.model.triangle_count() > 50);
                for mesh in &draw.model.meshes {
                    for v in &mesh.vertices {
                        sum += v.pos[2];
                        n += 1;
                    }
                }
            }
            sum / n.max(1) as f32
        };
        let z0 = centroid_z(&parked);
        let z1 = centroid_z(&driven);
        // Heading 0 forward is +Z; 2s full throttle travels
        // metres, not centimetres.
        assert!(z1 - z0 > 3.0, "vehicle re-sim moved {z0} -> {z1}");
        let b = build_world(&driven, [0.0, 5.0, -20.0]);
        assert!(b.stats.labels.contains(&"vehicle:stateless-resim"));
        assert!(b.stats.actor_sim_steps >= 100);
        let b0 = build_world(&parked, [0.0, 5.0, -20.0]);
        assert!(b0.stats.labels.contains(&"vehicle:synced-pose"));
        // Steering input turns the re-sim off the +Z line.
        let steered = parse(
            r#"{"world":{"tier":1,"actors":[
                {"kind":"vehicle","pos":[0,0,0],"heading":0,"vel":[0,0,20],
                 "steer":1,"throttle":0.5,"simSeconds":1}]}}"#,
        );
        let bs = build_world(&steered, [0.0, 5.0, -20.0]);
        let xs: Vec<f32> = bs.draws.iter().flat_map(|d| d.model.meshes.iter()
            .flat_map(|m| m.vertices.iter().map(|v| v.pos[0]))).collect();
        let mean_x = xs.iter().sum::<f32>() / xs.len() as f32;
        assert!(mean_x.abs() > 0.5, "steered vehicle left the line: mean_x {mean_x}");
        // Session sync: stale vehicle seq dead-reckons by vel.
        let mut session = WorldSession::new();
        let f1 = parse(r#"{"world":{"tier":1,"time":10,"actors":[
            {"id":"traffic-1","seq":5,"kind":"vehicle","pos":[0,0,0],"heading":0,"vel":[0,0,10],"simSeconds":0}]}}"#);
        let s1 = build_world_session(&f1, [0.0, 5.0, -20.0], Some(&mut session));
        assert_eq!(s1.stats.actor_sync_accepted, 1);
        assert_eq!(s1.stats.actors_vehicle, 1);
        let f2 = parse(r#"{"world":{"tier":1,"time":11,"actors":[
            {"id":"traffic-1","seq":3,"kind":"vehicle","pos":[99,0,99],"heading":0,"vel":[0,0,0],"simSeconds":0}]}}"#);
        let s2 = build_world_session(&f2, [0.0, 5.0, -20.0], Some(&mut session));
        assert_eq!(s2.stats.actor_sync_stale, 1);
        let zs: Vec<f32> = s2.draws.iter().flat_map(|d| d.model.meshes.iter()
            .flat_map(|m| m.vertices.iter().map(|v| v.pos[2]))).collect();
        assert!(zs.iter().all(|z| *z < 30.0), "stale vehicle must not teleport");
        assert!(zs.iter().any(|z| *z > 5.0), "vehicle dead-reckoned forward");
        // Body basis is upright: cabin above body, wheels
        // at the ground, nothing below the datum.
        let ys: Vec<f32> = b0.draws.iter().flat_map(|d| d.model.meshes.iter()
            .flat_map(|m| m.vertices.iter().map(|v| v.pos[1]))).collect();
        let (ymin, ymax) = (ys.iter().cloned().fold(f32::MAX, f32::min),
                            ys.iter().cloned().fold(f32::MIN, f32::max));
        assert!(ymax > 1.0, "cabin top above body: ymax {ymax}");
        assert!(ymin > -0.05, "nothing below ground datum: ymin {ymin}");
    }
}
