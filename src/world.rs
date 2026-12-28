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
use crate::cinematic::{
    AnimClipSpan, AnimEvent, AudioCue, CameraKey, CameraPose, Easing, Sequence, Subtitle,
};
use crate::cloth::{Cloth, ClothEnv};
use crate::crowd_traffic::CrowdTrafficConfig;
use crate::json::Json;
use crate::light::{srgb_to_linear, DirectionalLight, SceneLights};
use crate::math3::{clamp, clamp01, Vec3};
use crate::mesh::{AlphaMode, Bounds, DrawMesh, MeshVertex, Model, TextureImage};
use crate::ragdoll::{Pose, Ragdoll};
use crate::streaming_maturity::{ResidencyManager, StreamingQuality};
use crate::terrain::{
    build_chunk_mesh, default_splat_rules, splat_weights, Heightmap, TerrainCounters,
    TerrainQuality,
};
use crate::vegetation::{
    scatter_for_quality, DensityMask, ScatterParams, VegetationCounters, VegetationQuality,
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
use std::collections::HashMap;
use std::sync::Arc;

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
    /// v0.20.0 flat-city seating: when set, instances seat
    /// at this world Y (minus a trunk sink) instead of the
    /// analytic terrain height — Underground's city ground
    /// is flat, so terrain-seated trees floated over roads
    /// (GF65 2026-12-27). Also enables vegetation without a
    /// terrain object (scatter over center/size_m).
    pub ground_y: Option<f32>,
    pub center: [f32; 2],
    pub size_m: f32,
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
            ground_y: v
                .get("groundY")
                .and_then(|j| j.as_f64())
                .map(|y| (y as f32).clamp(-100.0, 500.0)),
            center: center_of(v.get("center")),
            size_m: f32_of(v.get("size"), 400.0).clamp(20.0, 4000.0),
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
                id: a
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|v| v.chars().take(64).collect()),
                seq: usize_of(a.get("seq"), 0) as u64,
                vel: a
                    .get("vel")
                    .and_then(|c| c.as_f32s::<3>())
                    .unwrap_or([0.0; 3]),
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
                heading: f32_of(a.get("heading"), f32_of(a.get("rotY"), 0.0)),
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
            budget_mb: s
                .get("budgetMb")
                .and_then(|v| v.as_f64())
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
    let Some(cells) = s.get("cells") else {
        return Ok(Vec::new());
    };
    let arr = cells
        .as_arr()
        .ok_or("world.streaming.cells must be an array")?;
    if arr.len() > MAX_STREAM_CELLS {
        return Err(format!("too many stream cells ({})", arr.len()));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, c) in arr.iter().enumerate() {
        let id = c
            .get("id")
            .and_then(|v| v.as_f64())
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
    v.and_then(|j| j.as_str())
        .unwrap_or(default)
        .chars()
        .take(256)
        .collect()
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
        let arr = keys
            .as_arr()
            .ok_or("world.cinematic.camera must be an array")?;
        if arr.len() > 128 {
            return Err("too many camera keys".into());
        }
        for (i, k) in arr.iter().enumerate() {
            let pos = k
                .get("pos")
                .and_then(|v| v.as_f32s::<3>())
                .ok_or_else(|| format!("cinematic.camera[{i}].pos required"))?;
            let look = k
                .get("lookAt")
                .and_then(|v| v.as_f32s::<3>())
                .unwrap_or([0.0; 3]);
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
        let arr = subs
            .as_arr()
            .ok_or("world.cinematic.subtitles must be an array")?;
        if arr.len() > 256 {
            return Err("too many subtitles".into());
        }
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
        let arr = events
            .as_arr()
            .ok_or("world.cinematic.events must be an array")?;
        if arr.len() > 256 {
            return Err("too many cinematic events".into());
        }
        for e in arr {
            seq.events.push(AnimEvent {
                time: f32_of(e.get("t"), 0.0).clamp(0.0, duration),
                name: str_of(e.get("name"), ""),
                actor: str_of(e.get("actor"), ""),
            });
        }
    }
    if let Some(cues) = c.get("audio") {
        let arr = cues
            .as_arr()
            .ok_or("world.cinematic.audio must be an array")?;
        if arr.len() > 256 {
            return Err("too many audio cues".into());
        }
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
        let arr = spans
            .as_arr()
            .ok_or("world.cinematic.anim must be an array")?;
        if arr.len() > 128 {
            return Err("too many anim spans".into());
        }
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
struct TrackedActor {
    seq: u64,
    pos: [f32; 3],
    vel: [f32; 3],
    time_s: f32,
}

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
    // v0.20.0 expansion cache: static world parts (terrain
    // mesh+splat, heightmap, sky dome, vegetation merge)
    // were rebuilt from scratch EVERY frame and re-uploaded
    // to the GPU (cache_key 0) — the Underground fps sink.
    // Keyed by exact request params (+ quantized eye cell
    // where LOD/dome centre depends on it); a hit reuses the
    // same Arc<Model> and the same GPU cache_key.
    heightmap_cache: Option<(u64, Arc<Heightmap>)>,
    terrain_cache: Option<(u64, Arc<Model>, usize, Vec<usize>, usize)>,
    sky_cache: Option<(u64, Arc<Model>)>,
    vegetation_cache: Option<(u64, Arc<Model>, usize)>,
    // v0.21.0 stateful actor sims: cloth/ragdoll were
    // re-simulated from scratch EVERY frame (simSeconds at
    // 60 Hz: Hero cloth alone measured 149 ms/frame on
    // llvmpipe, expansion median 224 ms). With a session
    // (the daemon path) the sim persists and steps only the
    // frame dt; simSeconds is the one-time warmup. Without
    // a session the stateless re-sim stays (deterministic
    // single-frame renders/tests).
    actor_sims: HashMap<String, ActorSim>,
}

/// Persistent cloth/ragdoll simulation for one actor
/// (v0.21.0). Keyed by actor id, or kind+index when the
/// sender sends no id. A param-key change or a >5 m
/// teleport rebuilds + re-warms the sim.
enum ActorSim {
    Cloth {
        cloth: Cloth,
        key: u64,
        last_pos: [f32; 3],
        last_time: f32,
    },
    Ragdoll {
        ragdoll: Ragdoll,
        pose: Pose,
        key: u64,
        last_pos: [f32; 3],
        last_time: f32,
    },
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
    pub fn new() -> Self {
        Self::default()
    }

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
                    corrected.insert(
                        i,
                        [
                            prev.pos[0] + prev.vel[0] * dt,
                            prev.pos[1] + prev.vel[1] * dt,
                            prev.pos[2] + prev.vel[2] * dt,
                        ],
                    );
                }
                _ => {
                    if self.actors.len() >= MAX_TRACKED_ACTORS && !self.actors.contains_key(id) {
                        stats.actor_sync_stale += 1;
                        continue;
                    }
                    stats.actor_sync_accepted += 1;
                    self.actors.insert(
                        id.clone(),
                        TrackedActor {
                            seq: actor.seq,
                            pos: actor.pos,
                            vel: actor.vel,
                            time_s: req.time_s,
                        },
                    );
                }
            }
        }
        stats.actors_tracked = self.actors.len();

        if let Some(s) = &req.streaming {
            if !s.cells.is_empty() {
                let budget = s
                    .budget_mb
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
                let mut wanted: Vec<(&StreamCellReq, f32)> = s
                    .cells
                    .iter()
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
                for c in &s.cells {
                    self.known_cells.insert(c.id);
                }
                let resident: Vec<u64> = self
                    .known_cells
                    .iter()
                    .copied()
                    .filter(|id| mgr.is_resident(*id) && !wanted_ids.contains(id))
                    .collect();
                for id in resident {
                    mgr.release(id);
                }
                for (cell, dist) in &wanted {
                    let coverage = clamp01(1.0 - dist / s.radius_m.max(1.0));
                    if mgr
                        .request_with_coverage(
                            cell.id,
                            cell.bytes,
                            *dist < s.radius_m * 0.25,
                            coverage,
                        )
                        .is_err()
                    {
                        stats.residency_degraded = true;
                    }
                }
                stats.resident_cells = mgr.page_count();
                stats.resident_bytes = mgr.resident_bytes();
                stats.residency_evicted = (mgr.evictions - evictions_before) as usize;
                stats.residency_rejected = (mgr.rejections - rejections_before) as usize;
                if stats.residency_rejected > 0 {
                    stats.residency_degraded = true;
                }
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
    pub expansion_cache_hits: usize,
    pub expansion_cache_misses: usize,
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
        let events: Vec<String> = self
            .cinematic_events
            .iter()
            .map(|e| format!("\"{}\"", esc(e)))
            .collect();
        let audio: Vec<String> = self
            .cinematic_audio
            .iter()
            .map(|e| format!("\"{}\"", esc(e)))
            .collect();
        let subtitle = self
            .cinematic_subtitle
            .as_ref()
            .map(|t| format!("\"{}\"", esc(t)))
            .unwrap_or_else(|| "null".into());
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
             \"cinematicAnim\":{},\"expansionCacheHits\":{},\"expansionCacheMisses\":{},\"labels\":[{}]}}",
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
            self.expansion_cache_hits,
            self.expansion_cache_misses,
            labels.join(","),
        )
    }
}

/// One daemon-generated draw: model + painter/shadow metadata.
/// The daemon turns these into `MeshDraw`s with identity
/// transform (vertices are already world-space).
pub struct WorldDraw {
    pub model: Arc<Model>,
    pub sort_z: f32,
    pub cast_shadow: bool,
    /// GPU upload cache identity (v0.20.0): nonzero for
    /// static world parts (terrain/sky/vegetation) so the
    /// backend uploads once and reuses; 0 = dynamic
    /// (water/crowd/actors, rebuilt per frame on purpose).
    pub cache_key: u64,
    /// Instance paint colour for paint-slot materials
    /// (vehicle actor body); white = no repaint.
    pub paint: [f32; 3],
}

impl WorldDraw {
    fn dynamic(model: Model, sort_z: f32, cast_shadow: bool) -> Self {
        WorldDraw {
            model: Arc::new(model),
            sort_z,
            cast_shadow,
            cache_key: 0,
            paint: [1.0; 3],
        }
    }
    fn cached(model: Arc<Model>, sort_z: f32, cast_shadow: bool, cache_key: u64) -> Self {
        // Cache keys must never collide with file-model keys
        // (path hash) or 0: tag the top bits.
        let cache_key = (cache_key & 0x0fff_ffff_ffff_ffff) | 0x7000_0000_0000_0000;
        WorldDraw {
            model,
            sort_z,
            cast_shadow,
            cache_key,
            paint: [1.0; 3],
        }
    }
}

/// FNV-1a over request-param bits: expansion/GPU cache keys.
fn key_hash(parts: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for part in parts {
        for b in part.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}
fn fkey(v: f32) -> u64 {
    v.to_bits() as u64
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
    /// Material finish (v0.20.0): metallic / paint slot /
    /// emissive — the vehicle actor was dielectric boxes
    /// (metallic 0, no clearcoat, albedo-only lamps), which
    /// read as a washed pink blob under blue ambient.
    fn finish_mat(
        self,
        name: &str,
        color: [f32; 4],
        roughness: f32,
        metallic: f32,
        paint_slot: u8,
        emissive: [f32; 3],
    ) -> DrawMesh {
        let mut mesh = draw_mesh(name, self.vertices, self.indices, color, roughness);
        mesh.metallic = metallic;
        mesh.paint_slot = paint_slot;
        mesh.emissive = emissive;
        mesh
    }
    /// Oriented disc/prism (wheel tyre + hub): `sides`-gon
    /// around `axis`, half-width along the axis. Replaces
    /// box wheels.
    fn disc(
        &mut self,
        centre: Vec3,
        axis: Vec3,
        up: Vec3,
        radius: f32,
        half_width: f32,
        sides: usize,
    ) {
        let fwd = axis.cross(up).normalized();
        let ring = |off: f32| -> Vec<Vec3> {
            (0..sides)
                .map(|i| {
                    let a = std::f32::consts::TAU * i as f32 / sides as f32;
                    centre + axis * off + up * (a.cos() * radius) + fwd * (a.sin() * radius)
                })
                .collect()
        };
        let (a, b) = (ring(-half_width), ring(half_width));
        for i in 0..sides {
            let j = (i + 1) % sides;
            self.tri(a[i], b[i], b[j]);
            self.tri(a[i], b[j], a[j]);
            self.tri(centre - axis * half_width, a[j], a[i]);
            self.tri(centre + axis * half_width, b[i], b[j]);
        }
    }
    /// Cone with an n-gon base (tree canopy; was 4-sided
    /// pyramids that read as floating diamonds).
    fn cone(&mut self, base_centre: Vec3, apex: Vec3, radius: f32, sides: usize) {
        for i in 0..sides {
            let (a0, a1) = (
                std::f32::consts::TAU * i as f32 / sides as f32,
                std::f32::consts::TAU * (i + 1) as f32 / sides as f32,
            );
            let p0 = base_centre + Vec3::new(a0.cos() * radius, 0.0, a0.sin() * radius);
            let p1 = base_centre + Vec3::new(a1.cos() * radius, 0.0, a1.sin() * radius);
            self.tri(p0, p1, apex);
            self.tri(base_centre, p1, p0);
        }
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
    mut session: Option<&mut WorldSession>,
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
    if let Some(session) = session.as_deref_mut() {
        let (ss, corrected) = session.apply(req);
        corrected_pos = corrected;
        stats.actor_sync_accepted = ss.actor_sync_accepted;
        stats.actor_sync_stale = ss.actor_sync_stale;
        stats.actors_tracked = ss.actors_tracked;
        stats.resident_cells = ss.resident_cells;
        stats.resident_bytes = ss.resident_bytes;
        stats.residency_evicted = ss.residency_evicted;
        stats.residency_rejected = ss.residency_rejected;
        if ss.residency_degraded {
            stats.streaming_degraded = true;
        }
        if ss.actors_tracked > 0 {
            stats.labels.push("actors:state-sync");
        }
        if ss.resident_cells > 0 {
            stats.labels.push("streaming:residency-planned");
        }
    }
    // v0.16 cinematic tracks: evaluate real Sequence.
    if let Some(c) = &req.cinematic {
        let frame = c.sequence.evaluate(c.t);
        stats.cinematic_weight = frame.cinematic_weight;
        stats.cinematic_subtitle = frame.subtitle.map(|sub| {
            if sub.speaker.is_empty() {
                sub.text
            } else {
                format!("{}: {}", sub.speaker, sub.text)
            }
        });
        stats.cinematic_anim = frame.anim.len();
        if c.prev_t >= 0.0 {
            stats.cinematic_events = c
                .sequence
                .events_between(c.prev_t, c.t)
                .iter()
                .map(|e| e.name.clone())
                .collect();
            stats.cinematic_audio = c
                .sequence
                .audio_between(c.prev_t, c.t)
                .iter()
                .map(|a| a.clip.clone())
                .collect();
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
    // v0.20.0: expansion-cached in the session (heightmap +
    // chunk meshes + splat texture) and GPU-cached via
    // cache_key; LOD eye quantized to 25 m cells so driving
    // does not re-expand/re-upload every frame.
    let mut heightmap: Option<Arc<Heightmap>> = None;
    if let Some(t) = &req.terrain {
        let hm_key = key_hash(&[
            1,
            t.seed,
            fkey(t.size_m),
            fkey(t.amplitude_m),
            fkey(t.center[0]),
            fkey(t.center[1]),
        ]);
        let hm = match session.as_deref_mut() {
            Some(sess) => match &sess.heightmap_cache {
                Some((k, hm)) if *k == hm_key => {
                    stats.expansion_cache_hits += 1;
                    hm.clone()
                }
                _ => {
                    stats.expansion_cache_misses += 1;
                    let hm = Arc::new(terrain_heightmap(t));
                    sess.heightmap_cache = Some((hm_key, hm.clone()));
                    hm
                }
            },
            None => Arc::new(terrain_heightmap(t)),
        };
        let eye_cell = [(eye.x / 25.0).floor(), (eye.z / 25.0).floor()];
        let terrain_key = key_hash(&[
            2,
            hm_key,
            tier as u64,
            t.chunks_per_side as u64,
            fkey(eye_cell[0]),
            fkey(eye_cell[1]),
        ]);
        let cached = match session.as_deref_mut() {
            Some(sess) => match &sess.terrain_cache {
                Some((k, m, tris, lods, chunks)) if *k == terrain_key => {
                    stats.expansion_cache_hits += 1;
                    Some((m.clone(), *tris, lods.clone(), *chunks))
                }
                _ => {
                    stats.expansion_cache_misses += 1;
                    None
                }
            },
            None => None,
        };
        let (terrain_model, tris, lods, chunks) = match cached {
            Some(hit) => hit,
            None => {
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
                let (mut tris, mut lods) = (0usize, Vec::new());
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
                        tris += chunk.indices.len() / 3;
                        if !lods.contains(&chunk.lod_level) {
                            lods.push(chunk.lod_level);
                        }
                        let vertices: Vec<MeshVertex> = chunk
                            .positions
                            .iter()
                            .zip(&chunk.normals)
                            .zip(&chunk.uvs)
                            .map(|((p, n), uv)| MeshVertex {
                                pos: [p.x, p.y, p.z],
                                normal: [n.x, n.y, n.z],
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
                let built = (
                    Arc::new(model("world-terrain", meshes)),
                    tris,
                    lods,
                    t.chunks_per_side * t.chunks_per_side,
                );
                if let Some(sess) = session.as_deref_mut() {
                    sess.terrain_cache = Some((
                        terrain_key,
                        built.0.clone(),
                        built.1,
                        built.2.clone(),
                        built.3,
                    ));
                }
                built
            }
        };
        stats.terrain_chunks = chunks;
        stats.terrain_tris = tris;
        stats.terrain_lod_levels = lods;
        stats.labels.push("terrain:daemon-mesh");
        draws.push(WorldDraw::cached(
            terrain_model,
            t.center[1],
            true,
            terrain_key,
        ));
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
        draws.push(WorldDraw::dynamic(
            model("world-water", vec![mesh]),
            w.center[1],
            false,
        ));
    }

    // Sky dome + optional light driving. v0.20.0: dome
    // expansion/GPU-cached (eye quantized 50 m, time 0.05 h);
    // sky-driven lights are LINEARIZED (fog/ambient colours
    // were display-authored values fed raw into the linear
    // HDR shader — the washed-out blue GF65 frame) with a
    // night exposure dip and gentler fog.
    if let Some(s) = &req.sky {
        let state = sky_state(s.time_hours, s.latitude_deg, s.day_of_year);
        let eye_cell = [
            (eye.x / 50.0).floor(),
            (eye.y / 50.0).floor(),
            (eye.z / 50.0).floor(),
        ];
        let sky_key = key_hash(&[
            3,
            fkey((s.time_hours * 20.0).round()),
            fkey(s.latitude_deg),
            s.day_of_year as u64,
            fkey(eye_cell[0]),
            fkey(eye_cell[1]),
            fkey(eye_cell[2]),
        ]);
        let cached = match session.as_deref_mut() {
            Some(sess) => match &sess.sky_cache {
                Some((k, m)) if *k == sky_key => {
                    stats.expansion_cache_hits += 1;
                    Some(m.clone())
                }
                _ => {
                    stats.expansion_cache_misses += 1;
                    None
                }
            },
            None => None,
        };
        let sky_model = match cached {
            Some(m) => m,
            None => {
                let rows = 64u32;
                let mut rgba = Vec::with_capacity((rows * 4) as usize);
                for j in 0..rows {
                    let y = j as f32 / (rows - 1) as f32;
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
                let radius = 350.0f32;
                let (rings, segs) = (12usize, 24usize);
                let dome_centre = Vec3::new(
                    (eye_cell[0] + 0.5) * 50.0,
                    (eye_cell[1] + 0.5) * 50.0,
                    (eye_cell[2] + 0.5) * 50.0,
                );
                let mut vertices = Vec::new();
                let mut indices = Vec::new();
                for ring in 0..=rings {
                    let phi = std::f32::consts::PI * ring as f32 / rings as f32;
                    for seg in 0..=segs {
                        let theta = std::f32::consts::TAU * seg as f32 / segs as f32;
                        let dir =
                            Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
                        let p = dome_centre + dir * radius;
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
                let built = Arc::new(model("world-sky", vec![mesh]));
                if let Some(sess) = session.as_deref_mut() {
                    sess.sky_cache = Some((sky_key, built.clone()));
                }
                built
            }
        };
        stats.labels.push("sky:gradient-dome");
        draws.push(WorldDraw::cached(sky_model, f32::MIN / 2.0, false, sky_key));
        if s.drive_lights {
            stats.sky_drives_lights = true;
            let lin = |c: Vec3| {
                [
                    srgb_to_linear(c.x),
                    srgb_to_linear(c.y),
                    srgb_to_linear(c.z),
                ]
            };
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
            lights.ambient_sky = lin(state.ambient_colour);
            lights.ambient_ground = lin(state.ambient_colour * 0.45);
            lights.ambient_intensity = state.ambient_intensity;
            lights.fog_color = lin(state.fog_colour);
            lights.fog_density = 0.0011;
            lights.fog_height_falloff = 0.08;
            // Night grade: ACES exposure dips after dark so
            // lamps/neon carry the frame instead of a blue wash.
            lights.exposure = 1.02 - 0.20 * state.night_factor;
            lights.bloom = 0.35;
            lights.time = req.time_s;
            sky_lights = Some(lights);
        }
    }

    // Vegetation: scatter seated on terrain, or flat-seated
    // at groundY for city worlds (v0.20.0 — terrain-seated
    // trees floated over Underground's flat streets).
    // Expansion/GPU-cached: wind sway is baked at phase 0 in
    // the cached merge (honest label; sway was sub-10cm).
    if let Some(v) = &req.vegetation {
        let flat = v.ground_y;
        if heightmap.is_some() || flat.is_some() {
            let veg_key = key_hash(&[
                4,
                tier as u64,
                v.seed,
                fkey(v.density_per_m2),
                v.max_instances as u64,
                fkey(flat.unwrap_or(f32::NAN)),
                fkey(v.center[0]),
                fkey(v.center[1]),
                fkey(v.size_m),
                req.terrain
                    .as_ref()
                    .map(|t| {
                        key_hash(&[
                            t.seed,
                            fkey(t.size_m),
                            fkey(t.amplitude_m),
                            fkey(t.center[0]),
                            fkey(t.center[1]),
                        ])
                    })
                    .unwrap_or(0),
            ]);
            let cached = match session.as_deref_mut() {
                Some(sess) => match &sess.vegetation_cache {
                    Some((k, m, n)) if *k == veg_key => {
                        stats.expansion_cache_hits += 1;
                        Some((m.clone(), *n))
                    }
                    _ => {
                        stats.expansion_cache_misses += 1;
                        None
                    }
                },
                None => None,
            };
            let (veg_model, count) = match cached {
                Some(hit) => (Some(hit.0), hit.1),
                None => {
                    // Scatter source: real heightmap, or a flat
                    // dummy at groundY over center/size.
                    let dummy;
                    let hm: &Heightmap = match (&heightmap, flat) {
                        (Some(hm), _) => hm,
                        (None, Some(gy)) => {
                            let mut d = Heightmap::from_fn(2, 2, v.size_m, |_, _| gy);
                            d.origin_x = v.center[0] - v.size_m / 2.0;
                            d.origin_z = v.center[1] - v.size_m / 2.0;
                            dummy = d;
                            &dummy
                        }
                        (None, None) => unreachable!(),
                    };
                    let quality = VegetationQuality::for_tier(tier);
                    let params = ScatterParams {
                        density_per_m2: v.density_per_m2,
                        seed: v.seed,
                        max_instances: v.max_instances.min(MAX_VEGETATION_MERGED),
                        min_height: if flat.is_some() { -100.0 } else { 0.5 },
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
                    let mut trunks = MeshBuilder::new();
                    let mut canopies = MeshBuilder::new();
                    for inst in &instances {
                        let sc = inst.scale;
                        // Seat: flat groundY wins over terrain
                        // height; trunk sinks 0.18*scale below
                        // the seat so slopes never show a gap.
                        let seat_y = flat.unwrap_or(inst.position.y);
                        let base = Vec3::new(inst.position.x, seat_y - 0.18 * sc, inst.position.z);
                        trunks.box_at(
                            base + Vec3::new(0.0, 1.0 * sc, 0.0),
                            Vec3::new(0.14 * sc, 1.0 * sc, 0.14 * sc),
                        );
                        for (h0, h1, r) in [(1.2, 3.3, 1.05), (2.4, 4.5, 0.72)] {
                            canopies.cone(
                                base + Vec3::new(0.0, h0 * sc, 0.0),
                                base + Vec3::new(0.0, h1 * sc, 0.0),
                                r * sc,
                                8,
                            );
                        }
                    }
                    let count = instances.len();
                    let built = if count == 0 {
                        None
                    } else {
                        Some(Arc::new(model(
                            "world-vegetation",
                            vec![
                                trunks.finish("world-trunks", [0.30, 0.20, 0.13, 1.0], 0.95),
                                canopies.finish("world-canopy", [0.10, 0.26, 0.12, 1.0], 0.92),
                            ],
                        )))
                    };
                    if let (Some(sess), Some(m)) = (session.as_deref_mut(), &built) {
                        sess.vegetation_cache = Some((veg_key, m.clone(), count));
                    }
                    (built, count)
                }
            };
            stats.vegetation_instances = count;
            if let Some(m) = veg_model {
                stats.labels.push("vegetation:cpu-merged");
                if flat.is_some() {
                    stats.labels.push("vegetation:flat-seated");
                }
                draws.push(WorldDraw::cached(m, 0.0, true, veg_key));
            }
        } else {
            stats.labels.push("vegetation:needs-terrain");
        }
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
            car_bodies[i % 4].box_at(Vec3::new(lane_x, y + 0.48, z), Vec3::new(0.90, 0.30, 2.15));
            cabins.box_at(
                Vec3::new(lane_x, y + 0.94, z - dir * 0.15),
                Vec3::new(0.76, 0.24, 0.98),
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
                    .map(|(i, b)| {
                        b.finish_mat(
                            "world-vehicles",
                            palette[(i + 1) % 4],
                            0.32,
                            0.30,
                            0,
                            [0.0; 3],
                        )
                    }),
            );
            if !cabins.indices.is_empty() {
                meshes.push(cabins.finish_mat(
                    "world-cabins",
                    [0.05, 0.07, 0.10, 1.0],
                    0.08,
                    0.10,
                    0,
                    [0.0; 3],
                ));
            }
            draws.push(WorldDraw::dynamic(
                model("world-crowd", meshes),
                c.center[1],
                true,
            ));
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
                draws.push(WorldDraw::dynamic(
                    model(
                        "world-character",
                        vec![
                            body.finish("world-character-body", color, 0.7),
                            head.finish("world-character-head", [0.85, 0.65, 0.5, 1.0], 0.8),
                        ],
                    ),
                    base[2],
                    true,
                ));
            }
            ActorKind::Ragdoll => {
                stats.actors_ragdoll += 1;
                let pelvis = pos + Vec3::new(0.0, 0.95, 0.0);
                let warmup_steps = ((actor.sim_seconds * 60.0).round() as usize).min(match tier {
                    0 => 30,
                    1 => 60,
                    _ => 120,
                });
                // v0.21.0: session = persistent sim stepping
                // frame dt; no session = stateless re-sim.
                let sim_key = key_hash(&[
                    11,
                    tier as u64,
                    fkey(actor.impulse[0]),
                    fkey(actor.impulse[1]),
                    fkey(actor.impulse[2]),
                ]);
                let sim_id = actor
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("ragdoll:{actor_idx}"));
                let (bones, pose) = match session.as_deref_mut() {
                    Some(sess) => {
                        let fresh = match sess.actor_sims.get(&sim_id) {
                            Some(ActorSim::Ragdoll { key, last_pos, .. }) => {
                                *key != sim_key
                                    || (base[0] - last_pos[0]).abs() > 5.0
                                    || (base[1] - last_pos[1]).abs() > 5.0
                                    || (base[2] - last_pos[2]).abs() > 5.0
                            }
                            _ => true,
                        };
                        if fresh {
                            let mut ragdoll = Ragdoll::humanoid(pelvis);
                            ragdoll.set_tier(tier);
                            ragdoll.colliders =
                                vec![crate::ragdoll::RagdollCollider::ground(base[1])];
                            for cap in &mut ragdoll.weight_caps {
                                *cap = actor.blend;
                            }
                            let rest = Pose::rest(&ragdoll.bones, pelvis);
                            ragdoll.activate(
                                &rest,
                                Vec3::ZERO,
                                1,
                                Vec3::new(actor.impulse[0], actor.impulse[1], actor.impulse[2]),
                            );
                            let mut pose = rest.clone();
                            for _ in 0..warmup_steps {
                                pose = ragdoll.update(1.0 / 60.0, &rest);
                            }
                            stats.actor_sim_steps += warmup_steps;
                            sess.actor_sims.insert(
                                sim_id.clone(),
                                ActorSim::Ragdoll {
                                    ragdoll,
                                    pose,
                                    key: sim_key,
                                    last_pos: base,
                                    last_time: req.time_s,
                                },
                            );
                        }
                        match sess.actor_sims.get_mut(&sim_id) {
                            Some(ActorSim::Ragdoll {
                                ragdoll,
                                pose,
                                last_pos,
                                last_time,
                                ..
                            }) => {
                                if !fresh {
                                    let delta = Vec3::new(
                                        base[0] - last_pos[0],
                                        base[1] - last_pos[1],
                                        base[2] - last_pos[2],
                                    );
                                    if delta.length_sq() > 0.0 {
                                        for p in &mut pose.positions {
                                            *p = *p + delta;
                                        }
                                    }
                                    for cap in &mut ragdoll.weight_caps {
                                        *cap = actor.blend;
                                    }
                                    ragdoll.colliders =
                                        vec![crate::ragdoll::RagdollCollider::ground(base[1])];
                                    let dt = (req.time_s - *last_time).clamp(0.0, 0.05);
                                    if dt > 0.0 {
                                        let rest = Pose::rest(&ragdoll.bones, pelvis);
                                        *pose = ragdoll.update(dt, &rest);
                                        stats.actor_sim_steps += 1;
                                    }
                                    *last_pos = base;
                                    *last_time = req.time_s;
                                }
                                (
                                    ragdoll
                                        .bones
                                        .iter()
                                        .map(|b| (b.parent, b.radius))
                                        .collect::<Vec<_>>(),
                                    pose.clone(),
                                )
                            }
                            _ => unreachable!(),
                        }
                    }
                    None => {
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
                            1,
                            Vec3::new(actor.impulse[0], actor.impulse[1], actor.impulse[2]),
                        );
                        let mut pose = rest.clone();
                        for _ in 0..warmup_steps {
                            pose = ragdoll.update(1.0 / 60.0, &rest);
                        }
                        stats.actor_sim_steps += warmup_steps;
                        (
                            ragdoll
                                .bones
                                .iter()
                                .map(|b| (b.parent, b.radius))
                                .collect::<Vec<_>>(),
                            pose,
                        )
                    }
                };
                let mut body = MeshBuilder::new();
                for (i, (parent, radius)) in bones.iter().enumerate() {
                    if let Some(parent) = parent {
                        body.segment(pose.positions[*parent], pose.positions[i], *radius);
                    }
                }
                stats.labels.push(if session.is_some() {
                    "ragdoll:stateful-session"
                } else {
                    "ragdoll:stateless-resim"
                });
                draws.push(WorldDraw::dynamic(
                    model(
                        "world-ragdoll",
                        vec![body.finish("world-ragdoll-body", color, 0.75)],
                    ),
                    base[2],
                    true,
                ));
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
                let env = ClothEnv {
                    wind: Vec3::new(actor.wind[0], actor.wind[1], actor.wind[2]),
                    ..ClothEnv::default()
                };
                let warmup_steps = ((actor.sim_seconds * 60.0).round() as usize).min(match tier {
                    0 => 30,
                    1 => 60,
                    _ => 120,
                });
                // v0.21.0: session = persistent cloth stepping
                // frame dt (was: full simSeconds re-sim every
                // frame, 149 ms on llvmpipe for Hero's cape).
                let sim_key = key_hash(&[
                    12,
                    tier as u64,
                    cols as u64,
                    rows as u64,
                    fkey(actor.width_m),
                    fkey(actor.height_m),
                ]);
                let sim_id = actor
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("cloth:{actor_idx}"));
                let (positions, triangles) = match session.as_deref_mut() {
                    Some(sess) => {
                        let fresh = match sess.actor_sims.get(&sim_id) {
                            Some(ActorSim::Cloth { key, last_pos, .. }) => {
                                *key != sim_key
                                    || (base[0] - last_pos[0]).abs() > 5.0
                                    || (base[1] - last_pos[1]).abs() > 5.0
                                    || (base[2] - last_pos[2]).abs() > 5.0
                            }
                            _ => true,
                        };
                        if fresh {
                            let mut cloth = Cloth::grid(cols, rows, spacing_x, origin, true);
                            cloth.set_tier(tier);
                            for _ in 0..warmup_steps {
                                cloth.step(1.0 / 60.0, &env);
                            }
                            stats.actor_sim_steps += warmup_steps;
                            sess.actor_sims.insert(
                                sim_id.clone(),
                                ActorSim::Cloth {
                                    cloth,
                                    key: sim_key,
                                    last_pos: base,
                                    last_time: req.time_s,
                                },
                            );
                        }
                        match sess.actor_sims.get_mut(&sim_id) {
                            Some(ActorSim::Cloth {
                                cloth,
                                last_pos,
                                last_time,
                                ..
                            }) => {
                                if !fresh {
                                    // Anchor follows the actor:
                                    // translate the whole cloth by
                                    // the pos delta, then step dt.
                                    let delta = Vec3::new(
                                        base[0] - last_pos[0],
                                        base[1] - last_pos[1],
                                        base[2] - last_pos[2],
                                    );
                                    if delta.length_sq() > 0.0 {
                                        for p in &mut cloth.particles {
                                            p.position = p.position + delta;
                                            p.previous = p.previous + delta;
                                        }
                                    }
                                    let dt = (req.time_s - *last_time).clamp(0.0, 0.05);
                                    if dt > 0.0 {
                                        cloth.step(dt, &env);
                                        stats.actor_sim_steps += 1;
                                    }
                                    *last_pos = base;
                                    *last_time = req.time_s;
                                }
                                (cloth.positions(), cloth.triangles.clone())
                            }
                            _ => unreachable!(),
                        }
                    }
                    None => {
                        let mut cloth = Cloth::grid(cols, rows, spacing_x, origin, true);
                        cloth.set_tier(tier);
                        for _ in 0..warmup_steps {
                            cloth.step(1.0 / 60.0, &env);
                        }
                        stats.actor_sim_steps += warmup_steps;
                        (cloth.positions(), cloth.triangles.clone())
                    }
                };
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
                let indices: Vec<u32> = triangles
                    .iter()
                    .flat_map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
                    .collect();
                let mut mesh = draw_mesh("world-cloth", vertices, indices, color, 0.9);
                mesh.double_sided = true;
                stats.labels.push(if session.is_some() {
                    "cloth:stateful-session"
                } else {
                    "cloth:stateless-resim"
                });
                draws.push(WorldDraw::dynamic(
                    model("world-cloth", vec![mesh]),
                    base[2],
                    true,
                ));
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
                let steps =
                    ((actor.sim_seconds / VEHICLE_FIXED_DT).round() as usize).min(match tier {
                        0 => 60,
                        1 => 120,
                        _ => 180,
                    });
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
                let forward =
                    Vec3::new(fx * pitch.cos(), pitch.sin(), fz * pitch.cos()).normalized();
                let right0 = Vec3::new(rx, 0.0, rz);
                let up0 = forward.cross(right0).normalized();
                let right = (right0 * roll.cos() + up0 * roll.sin()).normalized();
                // forward x right = up in this frame
                // (right x forward points down — llvmpipe
                // screenshot showed wheels/cabin inverted).
                let up = forward.cross(right).normalized();
                let centre = Vec3::new(car.x, car.y, car.z);
                let axes = [right, up, forward];
                // v0.20.0 vehicle actor polish: real paint
                // material (metallic + paint slot = clearcoat
                // lobe, instance paint = actor colour), dark
                // trim/glass separation, disc wheels with hubs
                // (were boxes), emissive lamps capped below
                // bloom blowout. Proportions: lower, wider
                // body; cabin inset with paint roof.
                let mut body = MeshBuilder::new();
                body.box_oriented(centre + up * 0.14, Vec3::new(0.92, 0.26, 2.18), axes);
                body.box_oriented(
                    centre + forward * 1.98 + up * 0.02,
                    Vec3::new(0.84, 0.17, 0.42),
                    axes,
                ); // nose
                body.box_oriented(
                    centre - forward * 1.92 + up * 0.30,
                    Vec3::new(0.88, 0.09, 0.42),
                    axes,
                ); // rear deck
                body.box_oriented(
                    centre - forward * 0.12 + up * 0.86,
                    Vec3::new(0.66, 0.05, 0.78),
                    axes,
                ); // roof
                let mut trim = MeshBuilder::new();
                trim.box_oriented(
                    centre + forward * 2.30 - up * 0.10,
                    Vec3::new(0.88, 0.13, 0.14),
                    axes,
                ); // front bumper
                trim.box_oriented(
                    centre - forward * 2.30 - up * 0.08,
                    Vec3::new(0.88, 0.14, 0.14),
                    axes,
                ); // rear bumper
                for side in [-1.0f32, 1.0] {
                    trim.box_oriented(
                        centre + right * (side * 0.93) - up * 0.10,
                        Vec3::new(0.04, 0.10, 1.55),
                        axes,
                    ); // side skirt
                }
                let mut cabin = MeshBuilder::new();
                cabin.box_oriented(
                    centre - forward * 0.12 + up * 0.60,
                    Vec3::new(0.74, 0.24, 0.98),
                    axes,
                );
                // Wheels: steered front pair, disc tyre + hub,
                // spoke shows spin.
                let mut wheels = MeshBuilder::new();
                let mut hubs = MeshBuilder::new();
                for (side, front_axle) in
                    [(-1.0f32, true), (1.0, true), (-1.0, false), (1.0, false)]
                {
                    let steer = if front_axle { car.steer_angle } else { 0.0 };
                    let wf = (forward * steer.cos() + right * steer.sin()).normalized();
                    let wr = (right * steer.cos() - forward * steer.sin()).normalized();
                    let hub = centre
                        + right * (side * 0.86)
                        + forward * (if front_axle { 1.42 } else { -1.42 })
                        - up * (REST_HEIGHT - WHEEL_RADIUS);
                    wheels.disc(hub, wr, up, WHEEL_RADIUS, 0.13, 14);
                    hubs.disc(
                        hub + wr * (side * 0.10),
                        wr,
                        up,
                        WHEEL_RADIUS * 0.55,
                        0.045,
                        10,
                    );
                    let spoke_dir =
                        (wf * car.wheel_spin.cos() + up * car.wheel_spin.sin()).normalized();
                    let spoke_side = wr.cross(spoke_dir).normalized();
                    hubs.box_oriented(
                        hub + wr * (side * 0.15),
                        Vec3::new(0.03, 0.06, WHEEL_RADIUS * 0.5),
                        [wr, spoke_side, spoke_dir],
                    );
                }
                // Lamps: real emissive, capped (1.5) so bloom
                // glows instead of blowing out the frame.
                let mut lights = MeshBuilder::new();
                for side in [-1.0f32, 1.0] {
                    lights.box_oriented(
                        centre + right * (side * 0.60) + forward * 2.36 + up * 0.10,
                        Vec3::new(0.20, 0.07, 0.04),
                        axes,
                    );
                }
                let mut tail = MeshBuilder::new();
                tail.box_oriented(
                    centre - forward * 2.36 + up * 0.20,
                    Vec3::new(0.72, 0.06, 0.04),
                    axes,
                );
                let mut draw = WorldDraw::dynamic(
                    model(
                        "world-vehicle",
                        vec![
                            body.finish_mat("world-vehicle-body", color, 0.30, 0.35, 1, [0.0; 3]),
                            trim.finish_mat(
                                "world-vehicle-trim",
                                [0.04, 0.04, 0.05, 1.0],
                                0.55,
                                0.10,
                                0,
                                [0.0; 3],
                            ),
                            cabin.finish_mat(
                                "world-vehicle-cabin",
                                [0.04, 0.06, 0.09, 1.0],
                                0.08,
                                0.15,
                                0,
                                [0.0; 3],
                            ),
                            wheels.finish_mat(
                                "world-vehicle-wheels",
                                [0.03, 0.03, 0.035, 1.0],
                                0.92,
                                0.0,
                                0,
                                [0.0; 3],
                            ),
                            hubs.finish_mat(
                                "world-vehicle-hubs",
                                [0.55, 0.57, 0.60, 1.0],
                                0.35,
                                0.85,
                                0,
                                [0.0; 3],
                            ),
                            lights.finish_mat(
                                "world-vehicle-headlights",
                                [1.0, 0.96, 0.86, 1.0],
                                0.25,
                                0.0,
                                0,
                                [1.5, 1.42, 1.15],
                            ),
                            tail.finish_mat(
                                "world-vehicle-taillights",
                                [0.70, 0.05, 0.07, 1.0],
                                0.30,
                                0.0,
                                0,
                                [1.1, 0.08, 0.10],
                            ),
                        ],
                    ),
                    car.z,
                    true,
                );
                draw.paint = actor.color;
                draws.push(draw);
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
        let f1 = parse(
            r#"{"world":{"tier":1,"time":10,"actors":[
            {"id":"hero","seq":5,"kind":"character","pos":[0,0,0],"vel":[2,0,0]}]}}"#,
        );
        let b1 = build_world_session(&f1, [0.0, 5.0, 20.0], Some(&mut session));
        assert_eq!(b1.stats.actor_sync_accepted, 1);
        assert_eq!(b1.stats.actors_tracked, 1);
        // Stale seq at t=11: rejected, pos dead-reckoned +2m.
        let f2 = parse(
            r#"{"world":{"tier":1,"time":11,"actors":[
            {"id":"hero","seq":3,"kind":"character","pos":[99,0,0],"vel":[0,0,0]}]}}"#,
        );
        let b2 = build_world_session(&f2, [0.0, 5.0, 20.0], Some(&mut session));
        assert_eq!(b2.stats.actor_sync_stale, 1);
        assert_eq!(b2.stats.actor_sync_accepted, 0);
        let xs: Vec<f32> = b2
            .draws
            .iter()
            .flat_map(|d| {
                d.model
                    .meshes
                    .iter()
                    .flat_map(|m| m.vertices.iter().map(|v| v.pos[0]))
            })
            .collect();
        assert!(
            xs.iter().all(|x| *x < 10.0),
            "stale pos must not teleport: {xs:?}"
        );
        assert!(xs.iter().any(|x| *x > 1.0), "dead reckoning must advance");
        // Fresh seq accepted again.
        let f3 = parse(
            r#"{"world":{"tier":1,"time":12,"actors":[
            {"id":"hero","seq":6,"kind":"character","pos":[4,0,0],"vel":[2,0,0]}]}}"#,
        );
        let b3 = build_world_session(&f3, [0.0, 5.0, 20.0], Some(&mut session));
        assert_eq!(b3.stats.actor_sync_accepted, 1);
        assert!(b3.stats.to_json().contains("\"actorSyncAccepted\":1"));
    }

    #[test]
    fn streaming_residency_plans_evicts_and_degrades() {
        let mut session = WorldSession::new();
        // Budget 3MB, four 1MB cells in radius: nearest 3 resident.
        let req = parse(
            r#"{"world":{"tier":1,"streaming":{"focus":[0,0],"radius":500,"budgetMb":3,
            "cells":[{"id":1,"center":[0,0],"bytes":1048576,"tris":100},
                     {"id":2,"center":[100,0],"bytes":1048576,"tris":100},
                     {"id":3,"center":[200,0],"bytes":1048576,"tris":100},
                     {"id":4,"center":[300,0],"bytes":1048576,"tris":100},
                     {"id":5,"center":[5000,0],"bytes":1048576,"tris":100}]}}}"#,
        );
        let b = build_world_session(&req, [0.0, 5.0, 20.0], Some(&mut session));
        assert_eq!(b.stats.resident_cells, 3);
        assert!(b.stats.resident_bytes <= 3 * 1024 * 1024);
        assert!(b.stats.labels.contains(&"streaming:residency-planned"));
        // Move focus far away: old cells released, cell 5 loads.
        let req2 = parse(
            r#"{"world":{"tier":1,"streaming":{"focus":[5000,0],"radius":500,"budgetMb":3,
            "cells":[{"id":1,"center":[0,0],"bytes":1048576},
                     {"id":5,"center":[5000,0],"bytes":1048576}]}}}"#,
        );
        let b2 = build_world_session(&req2, [0.0, 5.0, 20.0], Some(&mut session));
        assert_eq!(b2.stats.resident_cells, 1);
        // Oversize cell rejected + degraded, never panic.
        let req3 = parse(
            r#"{"world":{"tier":1,"streaming":{"focus":[0,0],"radius":500,"budgetMb":1,
            "cells":[{"id":9,"center":[0,0],"bytes":104857600}]}}}"#,
        );
        let b3 = build_world_session(&req3, [0.0, 5.0, 20.0], Some(&mut session));
        assert!(b3.stats.residency_rejected >= 1);
        assert!(b3.stats.streaming_degraded);
    }

    #[test]
    fn cinematic_tracks_evaluate_over_protocol() {
        let req = parse(
            r#"{"world":{"tier":1,"cinematic":{"t":5,"prevT":4,"duration":10,
            "blendIn":1,"blendOut":1,
            "camera":[{"t":0,"pos":[0,2,10],"lookAt":[0,1,0],"fov":50},
                      {"t":10,"pos":[10,4,10],"lookAt":[0,1,0],"fov":70}],
            "subtitles":[{"start":4,"end":6,"speaker":"Hero","text":"We go."}],
            "events":[{"t":4.5,"name":"door-open","actor":"hero"}],
            "audio":[{"t":4.8,"clip":"sting","volume":0.8}],
            "anim":[{"actor":"hero","clip":2,"start":4,"duration":3,"blend":0.25}]}}}"#,
        );
        let b = build_world(&req, [0.0, 5.0, 20.0]);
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
    fn flat_seated_vegetation_and_expansion_cache() {
        // v0.20.0: groundY seats trees on flat city ground
        // (no terrain needed), trunk sinks below the seat,
        // and a second identical frame hits the expansion
        // cache + carries nonzero GPU cache_keys.
        let req = parse(
            r#"{"world":{"tier":1,"time":1,
            "sky":{"timeHours":21.5,"latitude":41.76,"dayOfYear":200},
            "vegetation":{"density":0.02,"seed":3,"maxInstances":200,
                          "groundY":0,"center":[0,-40],"size":200}}}"#,
        );
        let mut session = WorldSession::new();
        let b1 = build_world_session(&req, [0.0, 6.0, 20.0], Some(&mut session));
        assert!(b1.stats.vegetation_instances > 0);
        assert!(b1.stats.labels.contains(&"vegetation:flat-seated"));
        assert!(
            b1.stats.expansion_cache_misses >= 2,
            "sky+veg miss first frame"
        );
        let veg = b1
            .draws
            .iter()
            .find(|d| d.model.name == "world-vegetation")
            .unwrap();
        assert!(veg.cache_key != 0, "static veg GPU-cached");
        let ys: Vec<f32> = veg
            .model
            .meshes
            .iter()
            .flat_map(|m| m.vertices.iter().map(|v| v.pos[1]))
            .collect();
        let ymin = ys.iter().cloned().fold(f32::MAX, f32::min);
        assert!(
            ymin < 0.0 && ymin > -0.5,
            "trunk sunk below seat, not floating: {ymin}"
        );
        let b2 = build_world_session(&req, [0.0, 6.0, 20.0], Some(&mut session));
        assert!(
            b2.stats.expansion_cache_hits >= 2,
            "second frame hits: {:?}",
            b2.stats
        );
        assert_eq!(b2.stats.vegetation_instances, b1.stats.vegetation_instances);
        // Night sky lights are linearized + exposure-dipped.
        let lights = b1.sky_lights.expect("sky lights");
        assert!(
            lights.exposure < 1.0,
            "night exposure dip {}",
            lights.exposure
        );
        assert!(
            lights.fog_color[2] < 0.2,
            "fog linearized, not washed blue: {:?}",
            lights.fog_color
        );
    }

    #[test]
    fn vehicle_actor_paint_materials_and_lamps() {
        let req = parse(
            r#"{"world":{"tier":1,"actors":[
            {"kind":"vehicle","pos":[0,0,0],"heading":0,"color":[0.85,0.15,0.35],"simSeconds":0}]}}"#,
        );
        let b = build_world(&req, [0.0, 5.0, -20.0]);
        let draw = &b.draws[0];
        assert_eq!(
            draw.paint,
            [0.85, 0.15, 0.35],
            "instance paint = actor colour"
        );
        let body = draw
            .model
            .meshes
            .iter()
            .find(|m| m.name == "world-vehicle-body")
            .unwrap();
        assert_eq!(body.paint_slot, 1, "clearcoat paint slot");
        assert!(body.metallic > 0.2 && body.roughness < 0.4);
        let cabin = draw
            .model
            .meshes
            .iter()
            .find(|m| m.name == "world-vehicle-cabin")
            .unwrap();
        assert!(cabin.roughness < 0.15, "glass");
        let head = draw
            .model
            .meshes
            .iter()
            .find(|m| m.name == "world-vehicle-headlights")
            .unwrap();
        assert!(
            head.emissive[0] > 1.0 && head.emissive[0] < 2.0,
            "emissive capped: {:?}",
            head.emissive
        );
        let wheels = draw
            .model
            .meshes
            .iter()
            .find(|m| m.name == "world-vehicle-wheels")
            .unwrap();
        assert!(
            wheels.triangle_count() >= 100,
            "disc wheels, not boxes: {}",
            wheels.triangle_count()
        );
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
        let xs: Vec<f32> = bs
            .draws
            .iter()
            .flat_map(|d| {
                d.model
                    .meshes
                    .iter()
                    .flat_map(|m| m.vertices.iter().map(|v| v.pos[0]))
            })
            .collect();
        let mean_x = xs.iter().sum::<f32>() / xs.len() as f32;
        assert!(
            mean_x.abs() > 0.5,
            "steered vehicle left the line: mean_x {mean_x}"
        );
        // Session sync: stale vehicle seq dead-reckons by vel.
        let mut session = WorldSession::new();
        let f1 = parse(
            r#"{"world":{"tier":1,"time":10,"actors":[
            {"id":"traffic-1","seq":5,"kind":"vehicle","pos":[0,0,0],"heading":0,"vel":[0,0,10],"simSeconds":0}]}}"#,
        );
        let s1 = build_world_session(&f1, [0.0, 5.0, -20.0], Some(&mut session));
        assert_eq!(s1.stats.actor_sync_accepted, 1);
        assert_eq!(s1.stats.actors_vehicle, 1);
        let f2 = parse(
            r#"{"world":{"tier":1,"time":11,"actors":[
            {"id":"traffic-1","seq":3,"kind":"vehicle","pos":[99,0,99],"heading":0,"vel":[0,0,0],"simSeconds":0}]}}"#,
        );
        let s2 = build_world_session(&f2, [0.0, 5.0, -20.0], Some(&mut session));
        assert_eq!(s2.stats.actor_sync_stale, 1);
        let zs: Vec<f32> = s2
            .draws
            .iter()
            .flat_map(|d| {
                d.model
                    .meshes
                    .iter()
                    .flat_map(|m| m.vertices.iter().map(|v| v.pos[2]))
            })
            .collect();
        assert!(
            zs.iter().all(|z| *z < 30.0),
            "stale vehicle must not teleport"
        );
        assert!(zs.iter().any(|z| *z > 5.0), "vehicle dead-reckoned forward");
        // Body basis is upright: cabin above body, wheels
        // at the ground, nothing below the datum.
        let ys: Vec<f32> = b0
            .draws
            .iter()
            .flat_map(|d| {
                d.model
                    .meshes
                    .iter()
                    .flat_map(|m| m.vertices.iter().map(|v| v.pos[1]))
            })
            .collect();
        let (ymin, ymax) = (
            ys.iter().cloned().fold(f32::MAX, f32::min),
            ys.iter().cloned().fold(f32::MIN, f32::max),
        );
        assert!(ymax > 1.0, "cabin top above body: ymax {ymax}");
        assert!(ymin > -0.05, "nothing below ground datum: ymin {ymin}");
    }

    #[test]
    fn session_actors_step_dt_not_resim() {
        // v0.21.0: first session frame warms up simSeconds;
        // later frames step only frame dt (1 step each), and
        // the labels say stateful. Stateless stays re-sim.
        let frame = |t: f32| {
            parse(&format!(
                r#"{{"world":{{"tier":1,"time":{t},"actors":[
                    {{"kind":"ragdoll","pos":[3,2,-22],"blend":0.8,"impulse":[60,40,0],"simSeconds":0.6}},
                    {{"kind":"cloth","pos":[-3,4,-24],"wind":[3,0,1],"simSeconds":0.8}}]}}}}"#
            ))
        };
        let mut session = WorldSession::new();
        let b1 = build_world_session(&frame(10.0), [0.0, 5.0, 20.0], Some(&mut session));
        assert!(
            b1.stats.actor_sim_steps >= 80,
            "warmup: {}",
            b1.stats.actor_sim_steps
        );
        assert!(b1.stats.labels.contains(&"cloth:stateful-session"));
        assert!(b1.stats.labels.contains(&"ragdoll:stateful-session"));
        let b2 = build_world_session(&frame(10.016), [0.0, 5.0, 20.0], Some(&mut session));
        assert_eq!(b2.stats.actor_sim_steps, 2, "dt steps only");
        // Frozen time: no stepping, identical pose.
        let b3 = build_world_session(&frame(10.016), [0.0, 5.0, 20.0], Some(&mut session));
        assert_eq!(b3.stats.actor_sim_steps, 0);
        let stateless = build_world(&frame(10.0), [0.0, 5.0, 20.0]);
        assert!(stateless.stats.labels.contains(&"cloth:stateless-resim"));
        assert!(stateless.stats.actor_sim_steps >= 80);
    }
}
