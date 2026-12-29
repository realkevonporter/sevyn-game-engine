//! sevyn-gamed — the SevynOS game surface host (slice 2).
//!
//! Owns the wgpu device so apps never touch GPU APIs directly:
//! an app with the "game" permission sends its draw-list through
//! the RN host (Sevyn.gameRender) to this daemon, which renders
//! it with the wgpu backend (instanced quads, Vulkan or GL) and
//! publishes the frame into /sevyn-game-<id> SHM
//! (sevynos v2/game/game-frame.h), where the Fabric SevynGameView
//! composites it — the MapFrame/WebFrame pattern. No WebView,
//! no canvas: the pixels are wgpu's.
//!
//! Protocol (Unix socket /run/sevyn-game.sock, one verb per
//! line, one JSON reply line per request):
//!   PING   -> {"ok":true,"type":"pong"}
//!   STATUS -> {"ok":true,"backend":"Vulkan"|"Gl","device":name,
//!              "deviceType":...,"software":bool,"frames":N}
//!              or {"ok":false,"error":...} when no adapter —
//!              the app then falls back to RN Views, labeled.
//!   RENDER <id 1..4> <json>
//!          json = {"w":W,"h":H,"quads":[[x,y,w,h,"#rrggbb",
//!                  radius,z,material,phase],...]} (painter
//!                  order; slice-2 7-field quads still accepted,
//!                  rendered flat — see protocol.rs)
//!          -> {"ok":true,"frame":N,"backend":...,...}
//! Slice 4: payload may add "camera3d":{eye,target,fov} and
//! "meshes":[{model,pos,rotY,rotX,scale,wireframe,tint}] —
//! glTF models loaded from allowlisted paths (installed app
//! assets / editor projects), cached by mtime+size, drawn
//! textured with depth interleaved by painter z. The reply
//! carries per-model stats for the editor inspector.
//! Env: SEVYN_GAME_SOCK overrides the socket path (tests).
//! The socket is bound and STATUS/PING are served BEFORE any GPU
//! probe: renderer creation runs on a background thread, and the
//! adapter probe itself runs in a child process
//! (`--adapter-probe`) so a panic/abort/segfault inside the
//! Vulkan/EGL driver stack (release builds are panic=abort, so
//! catch_unwind alone cannot save the daemon) kills only the
//! probe child, never the daemon. If the hardware probe fails or
//! crashes, the daemon retries once with software GL
//! (LIBGL_ALWAYS_SOFTWARE=1 + GALLIUM_DRIVER=llvmpipe, set before
//! any EGL init in this process) and labels the adapter software.
//! While probing, STATUS replies immediately with
//! {"ok":false,"code":"probing",...} (the host client times out
//! at 1s); apps re-probe until it resolves to ok or a final
//! {"ok":false,"code":"no-adapter","error":<both reasons>}.
//! v0.15.0 world protocol: RENDER payload may add "world"
//! (terrain/water/sky/vegetation/crowd/actors + streaming
//! knobs, world.rs) — expanded into daemon procedural meshes;
//! reply gains "world" stats, STATUS gains worldProtocol:1.
//! v0.18.0: "vehicle" actor kind (Underground player/traffic
//! sync: synced pose or stateless step_vehicle re-sim,
//! session seq/dead-reckoning applies).
//! v0.19.0: socket ownership probe (a duplicate spawn that
//! finds a live daemon on the socket logs already-running and
//! exits 0 WITHOUT unlinking — unlinking stole the socket from
//! the supervisor's daemon, and if the duplicate then died in
//! renderer creation the original was unreachable and never
//! respawned) + renderer crash marker (written before the
//! in-process WgpuRenderer::new, cleared on success/clean
//! failure; a marker left by a segfault/abort forces the
//! labeled software-GL path on the next start instead of
//! crashing on hardware again).
//! v0.19.1: marker covers RENDER, not just creation — kept
//! until the first successful frame in this process (GF65:
//! frame flashed then daemon died rendering, marker already
//! cleared, respawn retried hardware forever). Software
//! fallback is a real GL-only llvmpipe/Cpu adapter selection
//! (env vars never engaged on Vulkan). Probe child renders
//! a real mesh frame. Uncaptured wgpu errors/device-lost
//! are recorded, returned as frame Err, and the daemon
//! re-probes software-only in-process instead of aborting.
//! BENCH verb (G0 benchmark mode, benchmark.rs):
//!   BENCH START tier=1 adaptive=0 frames=600 warmup=100
//!         game=sevyn-underground gameVersion=1.11.4
//!         refresh=60 driver=<no-spaces> os=<no-spaces>
//!   ... game drives its fixed benchmark path via RENDER;
//!       daemon captures real frame times (warmup discarded)
//!   BENCH STOP -> {ok,summary,profile:<schema-v1 JSON>}
//!   BENCH STATUS -> capture progress. Software adapters
//!   are labeled and never G0-eligible (benchmark.rs).
//! STATUS engineVersion 0.23.0.
//! Absent stats = old daemon, knob-mirror fallback (labeled).
//! `sevyn-gamed --selftest` renders the Runner draw-list once
//! and prints adapter + frame stats (exit 0 iff a frame painted).

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use std::sync::Arc;

use sevyn_game_engine::anim::{AnimationMixer, LoopMode};
use sevyn_game_engine::benchmark::{
    device_tier_name, hardware_fingerprint, BenchCapture, BenchResult, BenchRun, BenchTuple,
};
use sevyn_game_engine::light::SceneLights;
use sevyn_game_engine::mesh::{mat_instance, mat_instance_scale3, Model};
use sevyn_game_engine::net::{NetEntity, NetEvent, NetSession};
use sevyn_game_engine::present::WaylandPresent;
use sevyn_game_engine::protocol::parse_frame;
use sevyn_game_engine::wgpu_backend::{MeshDraw, WgpuRenderer};

// sevynos v2/game/game-frame.h constants (mirrored; keep in lockstep).
const GAME_FRAME_MAGIC: u64 = 0x5345_5659_4e47_414d; // "SEVYNGAM"
const HEADER_SIZE: usize = 64;
const MAX_W: u32 = 1920;
const MAX_H: u32 = 1080;
const SHM_SIZE: usize = HEADER_SIZE + (MAX_W * MAX_H * 4) as usize;

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// One published SHM segment (cam_frame_header layout).
struct Segment {
    ptr: *mut u8,
    seq: u32,
    frame_no: u64,
}

// The daemon is single-threaded per connection handling below
// (one client at a time); segments are only touched there.
unsafe impl Send for Segment {}

impl Segment {
    fn open(id: u32) -> Result<Self, String> {
        let name = format!("/sevyn-game-{id}");
        let cname = std::ffi::CString::new(name.clone()).unwrap();
        unsafe {
            let fd = libc::shm_open(cname.as_ptr(), libc::O_CREAT | libc::O_RDWR, 0o644);
            if fd < 0 {
                return Err(format!("shm_open {name} failed"));
            }
            if libc::ftruncate(fd, SHM_SIZE as libc::off_t) != 0 {
                libc::close(fd);
                return Err(format!("ftruncate {name} failed"));
            }
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                SHM_SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            if ptr == libc::MAP_FAILED {
                return Err(format!("mmap {name} failed"));
            }
            Ok(Segment {
                ptr: ptr as *mut u8,
                seq: 0,
                frame_no: 0,
            })
        }
    }

    fn publish(&mut self, rgba: &[u8], width: u32, height: u32) {
        self.seq = self.seq.wrapping_add(2);
        self.frame_no += 1;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        unsafe {
            let h = self.ptr;
            // Seqlock: odd while writing, even when complete.
            std::ptr::write_volatile(h.add(8) as *mut u32, self.seq | 1);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            std::ptr::write_unaligned(h as *mut u64, GAME_FRAME_MAGIC);
            std::ptr::write_unaligned(h.add(12) as *mut u32, width);
            std::ptr::write_unaligned(h.add(16) as *mut u32, height);
            std::ptr::write_unaligned(h.add(20) as *mut u32, 0);
            std::ptr::write_unaligned(h.add(24) as *mut u64, now_ms);
            std::ptr::write_unaligned(h.add(32) as *mut u64, self.frame_no);
            std::ptr::copy_nonoverlapping(rgba.as_ptr(), h.add(HEADER_SIZE), rgba.len());
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            std::ptr::write_volatile(h.add(8) as *mut u32, self.seq & !1);
        }
    }
}

struct Daemon {
    /// Socket path this daemon owns; the renderer crash marker
    /// lives next to it (see renderer_marker_path).
    sock: String,
    /// None = adapter probe still running on the background
    /// thread (STATUS answers "probing" immediately); Some(Err)
    /// = final failure with both probe reasons, retried after a
    /// cooldown so a late-appearing GPU/driver can still heal.
    renderer: Option<Result<WgpuRenderer, String>>,
    renderer_rx: Option<Receiver<Result<(WgpuRenderer, RendererMode), String>>>,
    /// Mode of the live renderer + whether it has rendered
    /// a successful frame yet (v0.19.1 marker lifetime).
    renderer_mode: Option<RendererMode>,
    first_frame_done: bool,
    renderer_retry_at: Option<Instant>,
    segments: HashMap<u32, Segment>,
    intern: HashMap<String, &'static str>,
    frames: u64,
    /// Loaded glTF models by path, invalidated by mtime+size so
    /// the editor's play-in-editor picks up re-cooked assets.
    models: HashMap<String, (u64, u64, u64, Arc<Model>, Instant)>, // (mtime, size, cache_key, model, last mtime check)
    /// Insertion order for LRU eviction (v0.21.2). The old
    /// clear-all past 32 models thrashed every frame in
    /// Hartford (29 resident cell GLBs + car/wheels/props):
    /// MBs of GLB re-read + re-parse per frame.
    model_order: VecDeque<String>,
    model_loads: u64,
    model_cache_hits: u64,
    /// Multiplayer session (engine completion): host or joined
    /// client, pumped on every NET verb + RENDER.
    net: Option<NetSession>,
    net_events: Vec<String>,
    /// Direct swapchain present (engine completion): when
    /// active, RENDER presents to Genesis instead of SHM.
    present: Option<PresentState>,
    present_error: Option<String>,
    /// Cached static scenes by id (Underground slice): a city
    /// uploaded once, referenced per frame, replaced on stream.
    static_scenes: HashMap<String, Vec<sevyn_game_engine::protocol::MeshInstanceReq>>,
    /// v0.16 world session: actor sync + streaming residency.
    world_session: sevyn_game_engine::world::WorldSession,
    /// v0.21.0: previous frame's daemon overhead (parse +
    /// expansion + publish ms), fed to the renderer's
    /// adaptive sample so it sees the whole frame cost.
    last_overhead_ms: f32,
    /// G0 benchmark capture (BENCH verb): Some while a run
    /// is capturing RENDER frame times.
    bench: Option<BenchCapture>,
    bench_meta: Option<BenchMeta>,
}

/// Identity the host declares at BENCH START; the daemon
/// adds adapter identity itself (never host-claimed).
struct BenchMeta {
    game_id: String,
    game_version: String,
    driver_version: String,
    os_build: String,
    refresh_hz: f32,
    resolution: Option<(u32, u32)>,
    draw_calls: u32,
}

/// Live direct-present state: Wayland toplevel + wgpu surface
/// configured for it. Created by the PRESENT verb; any failure
/// leaves the daemon on SHM with the reason labeled.
struct PresentState {
    wayland: WaylandPresent,
    surface: wgpu::Surface<'static>,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    presented: u64,
}

/// Model paths a client may ask the daemon to load (slice 4).
/// Installed app assets, editor projects, and system assets —
/// never arbitrary filesystem reads. The RN host already gates
/// on the "game" permission; this is defence in depth.
fn model_path_allowed(path: &str) -> bool {
    if path.contains("..") || !path.starts_with('/') {
        return false;
    }
    let lower = path.to_ascii_lowercase();
    if !(lower.ends_with(".glb") || lower.ends_with(".gltf")) {
        return false;
    }
    path.starts_with("/var/lib/sevyn/apps/")
        || path.starts_with("/data/Projects/")
        || path.starts_with("/usr/share/sevyn/")
        || std::env::var("SEVYN_GAME_MODEL_ROOT")
            .map(|root| !root.is_empty() && path.starts_with(&root))
            .unwrap_or(false)
}

impl Daemon {
    fn load_model(&mut self, path: &str) -> Result<(u64, Arc<Model>), String> {
        if !model_path_allowed(path) {
            return Err(format!("model path not allowed: {path}"));
        }
        // Cache-first (v0.21.2): stat-per-instance per frame
        // was ~90 syscalls on the render thread. Revalidate
        // mtime+size at most once a second per path so the
        // editor still picks up re-cooked assets.
        if let Some((m, sz, key, model, checked)) = self.models.get(path) {
            if checked.elapsed() < std::time::Duration::from_secs(1) {
                self.model_cache_hits += 1;
                return Ok((*key, model.clone()));
            }
            let (m, sz, key, model) = (*m, *sz, *key, model.clone());
            if let Ok(meta) = std::fs::metadata(path) {
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                if mtime == m && meta.len() == sz {
                    if let Some(entry) = self.models.get_mut(path) {
                        entry.4 = Instant::now();
                    }
                    self.model_cache_hits += 1;
                    return Ok((key, model));
                }
            }
        }
        let meta = std::fs::metadata(path).map_err(|e| format!("model {path}: {e}"))?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let size = meta.len();
        let bytes = std::fs::read(path).map_err(|e| format!("model {path}: {e}"))?;
        let base = std::path::Path::new(path)
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_default();
        let model = sevyn_game_engine::gltf::load_model(path, &bytes, &|uri| {
            if uri.contains("..") || uri.starts_with('/') {
                return Err(format!("refusing external path {uri:?}"));
            }
            std::fs::read(base.join(uri)).map_err(|e| e.to_string())
        })?;
        let key = {
            let digest =
                sevyn_game_engine::sha256::sha256(format!("{path}:{mtime}:{size}").as_bytes());
            u64::from_le_bytes(digest[0..8].try_into().unwrap()) | 1
        };
        let model = Arc::new(model);
        self.model_loads += 1;
        // LRU evict-oldest-quarter past 256 (mirrors the GPU
        // cache fix); never clear-all.
        if !self.models.contains_key(path) {
            self.model_order.push_back(path.to_string());
            while self.models.len() >= 256 {
                let evict = (self.models.len() / 4).max(1);
                for _ in 0..evict {
                    match self.model_order.pop_front() {
                        Some(old) => {
                            self.models.remove(&old);
                        }
                        None => break,
                    }
                }
            }
        }
        self.models.insert(
            path.to_string(),
            (mtime, size, key, model.clone(), Instant::now()),
        );
        Ok((key, model))
    }
}

impl Daemon {
    fn present_label(&self) -> String {
        match &self.present {
            Some(p) => format!(
                "\"present\":\"swapchain\",\"presented\":{},\"presentSize\":[{},{}]",
                p.presented, p.width, p.height
            ),
            None => match &self.present_error {
                Some(e) => format!(
                    "\"present\":\"shm\",\"presentError\":\"{}\"",
                    json_escape(e)
                ),
                None => "\"present\":\"shm\"".to_string(),
            },
        }
    }

    fn bench_label(&self) -> String {
        match &self.bench {
            None => "null".to_string(),
            Some(c) => format!(
                "{{\"captured\":{},\"target\":{},\"done\":{},\"run\":\"{}\"}}",
                c.frame_ms.len(),
                c.run.capture_frames,
                c.done(),
                c.run.label()
            ),
        }
    }

    /// BENCH START/STOP/STATUS (G0 in-game capture). The
    /// game drives its fixed path with ordinary RENDER
    /// frames; the daemon times them (parse+render+publish
    /// wall, the SHM-path cost the player pays) and STOP
    /// returns the publishable schema-v1 profile.
    fn handle_bench(&mut self, rest: &str) -> String {
        let mut parts = rest.split_whitespace();
        match parts.next() {
            Some("STATUS") => {
                format!("{{\"ok\":true,\"bench\":{}}}", self.bench_label())
            }
            Some("START") => {
                let kv: HashMap<&str, &str> = parts.filter_map(|p| p.split_once('=')).collect();
                let get = |k: &str, d: &str| kv.get(k).copied().unwrap_or(d).to_string();
                let run = BenchRun {
                    tier: get("tier", "1").parse().unwrap_or(1),
                    adaptive: get("adaptive", "0") == "1",
                    warmup_frames: get("warmup", "100").parse().unwrap_or(100),
                    capture_frames: get("frames", "600").parse().unwrap_or(600),
                };
                if run.capture_frames == 0 || run.capture_frames > 100_000 {
                    return "{\"ok\":false,\"error\":\"frames must be 1..100000\"}".into();
                }
                self.bench = Some(BenchCapture::new(run));
                self.bench_meta = Some(BenchMeta {
                    game_id: get("game", "unknown"),
                    game_version: get("gameVersion", "unknown"),
                    driver_version: get("driver", "unknown"),
                    os_build: get("os", "unknown"),
                    refresh_hz: get("refresh", "60").parse().unwrap_or(60.0),
                    resolution: None,
                    draw_calls: 0,
                });
                format!(
                    "{{\"ok\":true,\"bench\":{},\"note\":\"drive the fixed path with RENDER, then BENCH STOP\"}}",
                    self.bench_label()
                )
            }
            Some("STOP") => {
                let (Some(capture), Some(meta)) = (self.bench.take(), self.bench_meta.take())
                else {
                    return "{\"ok\":false,\"error\":\"no benchmark capture running\"}".into();
                };
                let Some(stats) = capture.stats() else {
                    return "{\"ok\":false,\"error\":\"benchmark captured no frames\"}".into();
                };
                let Ok(renderer) = self.renderer_or_err() else {
                    return "{\"ok\":false,\"error\":\"no adapter for benchmark identity\"}".into();
                };
                let info = renderer.info.clone();
                let fs = renderer.frame_stats();
                let result = BenchResult {
                    tuple: BenchTuple {
                        hardware_fingerprint: hardware_fingerprint(
                            &info.name,
                            &info.device_type,
                            &info.backend,
                        ),
                        game_id: meta.game_id,
                        game_version: meta.game_version,
                        engine_version: env!("CARGO_PKG_VERSION").into(),
                        driver_version: meta.driver_version,
                        os_build: meta.os_build,
                        gpu_api_backend: info.backend.to_lowercase(),
                        ram_class: "unknown".into(),
                        storage_class: "unknown".into(),
                        resolution: meta.resolution.unwrap_or((0, 0)),
                        refresh_hz: meta.refresh_hz,
                    },
                    run: capture.run,
                    stats,
                    per_system_ms: vec![
                        ("cpu_submit".into(), fs.cpu_submit_ms_ema),
                        ("shadow".into(), fs.cpu_shadow_ms_ema),
                        ("scene".into(), fs.cpu_scene_ms_ema),
                        ("post".into(), fs.cpu_post_ms_ema),
                    ],
                    target_fps: meta.refresh_hz,
                    device_tier: device_tier_name(&info.device_type, info.software, stats.avg_fps)
                        .into(),
                    display_class: "internal".into(),
                    software: info.software,
                    adapter_name: info.name,
                    device_type: info.device_type,
                    frame_time_source: "sevyn-gamed RENDER wall incl publish".into(),
                    measured_at: rfc3339_now(),
                    draw_calls: meta.draw_calls,
                    triangles: 0,
                };
                format!(
                    "{{\"ok\":true,\"summary\":\"{}\",\"g0Eligible\":{},\"profile\":{}}}",
                    json_escape(&result.summary_line()),
                    result.g0_eligible(),
                    result.profile_json()
                )
            }
            _ => "{\"ok\":false,\"error\":\"usage: BENCH START|STOP|STATUS\"}".into(),
        }
    }

    /// Feed one rendered frame to an active capture.
    fn bench_push(&mut self, frame_ms: f32, w: u32, h: u32, draws: u32) {
        let scale = self
            .renderer_or_err()
            .map(|r| r.frame_stats().drs_scale)
            .unwrap_or(1.0);
        if let Some(meta) = &mut self.bench_meta {
            if meta.resolution.is_none() {
                meta.resolution = Some((w, h));
            }
            meta.draw_calls = draws;
        }
        if let Some(c) = &mut self.bench {
            let scale = if c.run.adaptive { scale } else { 1.0 };
            c.push(frame_ms, scale);
        }
    }

    fn status_json(&self) -> String {
        match &self.renderer {
            None => format!(
                "{{\"ok\":false,\"code\":\"probing\",\"error\":\"game service probing GPU adapter\",\"worldProtocol\":1,\"engineVersion\":\"0.23.0\",\"pid\":{},{}}}",
                std::process::id(),
                self.present_label()
            ),
            Some(Ok(r)) => {
                let stats = r.frame_stats();
                let q = stats.effective_quality;
                let adaptive = format!(
                    "{{\"enabled\":{},\"targetMs\":{:.1},\"emaMs\":{},\"seedTier\":{},\"stepsDown\":{},\"stepsUp\":{},\"cooldownFrames\":{},\"lastStep\":{},\"drsScale\":{:.3},\"drsSaturatedLow\":{}}}",
                    stats.adaptive_enabled,
                    stats.adaptive_target_ms,
                    stats
                        .adaptive_ema_ms
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "null".to_string()),
                    stats
                        .adaptive_seed_tier
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "null".to_string()),
                    stats.adaptive_steps_down,
                    stats.adaptive_steps_up,
                    stats.adaptive_cooldown_frames,
                    stats
                        .adaptive_last_step
                        .map(|v| format!("\"{v}\""))
                        .unwrap_or_else(|| "null".to_string()),
                    stats.drs_scale,
                    stats.drs_saturated_low,
                );
                let effective = format!(
                    "{{\"tier\":{},\"ssaoScale\":{},\"motionBlurSamples\":{},\"planarScale\":{},\"volumetricSteps\":{},\"volumetricScale\":{},\"shadowMapSize\":{},\"spotShadowCount\":{},\"spotShadowSize\":{},\"renderScale\":{},\"taa\":{},\"taaHistoryWeight\":{},\"clustered\":{},\"maxClusterLights\":{},\"shadowAtlasSize\":{},\"probeGi\":{},\"ssrScale\":{},\"ssrSteps\":{}}}",
                    q.tier,
                    q.ssao_scale,
                    q.motion_blur_samples,
                    q.planar_scale,
                    q.volumetric_steps,
                    q.volumetric_scale,
                    q.shadow_map_size,
                    q.spot_shadow_count,
                    q.spot_shadow_size,
                    q.render_scale,
                    q.taa_enabled,
                    q.taa_history_weight,
                    q.clustered_enabled,
                    q.max_cluster_lights,
                    q.shadow_atlas_size,
                    q.probe_gi_enabled,
                    q.ssr_scale,
                    q.ssr_steps,
                );
                let temporal = format!(
                    "{{\"taaActive\":{},\"taaHistoryValid\":{},\"taaFramesSinceReset\":{}}}",
                    stats.taa_active, stats.taa_history_valid, stats.taa_frames_since_reset,
                );
                let increment2 = format!(
                    "{{\"clusterLights\":{},\"clusterOverflow\":{},\"spotShadowsActive\":{},\"atlasEvictions\":{},\"probeGiActive\":{},\"ssrActive\":{},\"gpuSkinnedSubmeshes\":{}}}",
                    stats.cluster_lights,
                    stats.cluster_overflow,
                    stats.spot_shadows_active,
                    stats.atlas_evictions,
                    stats.probe_gi_active,
                    stats.ssr_active,
                    stats.gpu_skinned_submeshes,
                );
                format!(
                    "{{\"ok\":true,\"backend\":\"{}\",\"device\":\"{}\",\"deviceType\":\"{}\",\"software\":{},\"frames\":{},\"frameMsEma\":{:.2},\"shadowMsEma\":{:.2},\"sceneMsEma\":{:.2},\"postMsEma\":{:.2},\"planarAutoOff\":{},\"planarEmaMs\":{},\"planarCooldownFrames\":{},\"adaptive\":{},\"effectiveQuality\":{},\"temporal\":{},\"increment2\":{},\"worldProtocol\":1,\"bench\":{},\"engineVersion\":\"0.23.0\",\"pid\":{}, {}}}",
                    json_escape(&r.info.backend),
                    json_escape(&r.info.name),
                    json_escape(&r.info.device_type),
                    r.info.software,
                    self.frames,
                    stats.cpu_submit_ms_ema,
                    stats.cpu_shadow_ms_ema,
                    stats.cpu_scene_ms_ema,
                    stats.cpu_post_ms_ema,
                    stats.planar_auto_off,
                    stats
                        .planar_ema_ms
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "null".to_string()),
                    stats.planar_cooldown_frames,
                    adaptive,
                    effective,
                    temporal,
                    increment2,
                    self.bench_label(),
                    std::process::id(),
                    self.present_label()
                )
            }
            Some(Err(e)) => format!(
                "{{\"ok\":false,\"code\":\"no-adapter\",\"error\":\"{}\",\"worldProtocol\":1,\"engineVersion\":\"0.23.0\",\"pid\":{},{}}}",
                json_escape(e),
                std::process::id(),
                self.present_label()
            ),
        }
    }

    /// Collect the background renderer when it lands; respawn
    /// the probe after a failure cooldown. Never blocks: STATUS
    /// must answer inside the host client's 1s timeout even
    /// while a driver probe hangs (the child probe is killed at
    /// its own deadline on the background thread).
    fn poll_renderer(&mut self) {
        if let Some(rx) = &self.renderer_rx {
            match rx.try_recv() {
                Ok(result) => {
                    match result {
                        Ok((r, mode)) => {
                            eprintln!(
                                "GAMED renderer ready: backend={} device={} type={} software={} mode={}",
                                r.info.backend, r.info.name, r.info.device_type, r.info.software,
                                mode.label()
                            );
                            self.renderer_mode = Some(mode);
                            self.first_frame_done = false;
                            self.renderer = Some(Ok(r));
                        }
                        Err(e) => {
                            eprintln!("GAMED no adapter: {e}; STATUS reports it, retry in 30s");
                            self.renderer_retry_at = Some(Instant::now() + Duration::from_secs(30));
                            self.renderer = Some(Err(e));
                        }
                    }
                    self.renderer_rx = None;
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.renderer =
                        Some(Err("adapter probe thread died before reporting".to_string()));
                    self.renderer_rx = None;
                    self.renderer_retry_at = Some(Instant::now() + Duration::from_secs(30));
                }
            }
        }
        let due = matches!(self.renderer, Some(Err(_)))
            && self.renderer_rx.is_none()
            && self
                .renderer_retry_at
                .map(|t| Instant::now() >= t)
                .unwrap_or(false);
        if due {
            eprintln!("GAMED retrying adapter probe");
            self.renderer = None;
            self.renderer_retry_at = None;
            self.renderer_rx = Some(spawn_renderer_probe(self.sock.clone()));
        }
    }

    /// The renderer or the honest reason there is none yet:
    /// "probing" while the background probe runs.
    fn renderer_or_err(&self) -> Result<&WgpuRenderer, String> {
        match &self.renderer {
            Some(Ok(r)) => Ok(r),
            Some(Err(e)) => Err(e.clone()),
            None => Err("game service probing GPU adapter".to_string()),
        }
    }

    /// v0.19.1: first successful frame clears the crash
    /// marker — creation alone no longer does. A render
    /// crash before this point leaves the marker, so the
    /// next start forces software instead of crash-looping
    /// hardware (GF65 flash-then-dark).
    fn note_first_frame(&mut self) {
        if !self.first_frame_done {
            self.first_frame_done = true;
            let marker = renderer_marker_path(&self.sock);
            clear_renderer_marker(&marker);
            eprintln!("GAMED first frame rendered; crash marker cleared");
        }
    }

    /// v0.19.1: uncaptured GPU error / device lost during a
    /// frame. Drop the renderer and re-probe in-process;
    /// the still-present crash marker makes the re-probe
    /// software-only after a hardware failure (and refuses
    /// after a software failure). Daemon + socket stay up.
    fn fail_renderer_gpu(&mut self, e: &str) {
        eprintln!("GAMED renderer failed mid-frame: {e}; re-probing (marker forces fallback)");
        self.present = None;
        self.present_error = Some(e.to_string());
        self.renderer = Some(Err(format!(
            "game service restarting after GPU failure: {e}"
        )));
        self.renderer_mode = None;
        self.renderer_retry_at = Some(Instant::now() + Duration::from_secs(1));
    }

    /// Pump networking, collecting events as JSON strings for
    /// the next NET poll reply.
    fn pump_net(&mut self) {
        if let Some(net) = &mut self.net {
            for event in net.poll() {
                let json = match event {
                    NetEvent::PeerJoined { peer_id, name } => format!(
                        "{{\"type\":\"joined\",\"peerId\":{peer_id},\"name\":\"{}\"}}",
                        json_escape(&name)
                    ),
                    NetEvent::PeerLeft { peer_id } => {
                        format!("{{\"type\":\"left\",\"peerId\":{peer_id}}}")
                    }
                    NetEvent::Welcomed {
                        peer_id,
                        seed,
                        host_name,
                    } => format!(
                        "{{\"type\":\"welcomed\",\"peerId\":{peer_id},\"seed\":{seed},\"hostName\":\"{}\"}}",
                        json_escape(&host_name)
                    ),
                    NetEvent::Started { seed } => {
                        format!("{{\"type\":\"started\",\"seed\":{seed}}}")
                    }
                    NetEvent::Snapshot { .. } => continue,
                    NetEvent::Input { peer_id, payload } => format!(
                        "{{\"type\":\"input\",\"peerId\":{peer_id},\"data\":\"{}\"}}",
                        json_escape(&String::from_utf8_lossy(&payload))
                    ),
                };
                self.net_events.push(json);
            }
        }
    }

    /// NET <json> verb: {"op":"host","name":"Kevon","port":47921,
    /// "seed":7,"transport":"udp"} / {"op":"join","code":"..."} /
    /// {"op":"join","addr":"192.168.1.5:47921"} / {"op":"start"} /
    /// {"op":"snapshot","entities":[[id,kind,x,y,z,rotY,c0,c1,c2,c3]]} /
    /// {"op":"poll"} -> events + interpolated remote entities /
    /// {"op":"leave"} / {"op":"status"}.
    /// LAN/direct only — the code encodes the host address; no
    /// NAT traversal or matchmaking (labeled in replies).
    fn handle_net(&mut self, json: &str) -> String {
        self.pump_net();
        let root = match sevyn_game_engine::json::parse(json) {
            Ok(r) => r,
            Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
        };
        let op = root.get("op").and_then(|v| v.as_str()).unwrap_or("");
        let name = root
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("Player")
            .to_string();
        match op {
            "host" => {
                let port = root.get("port").and_then(|v| v.as_usize()).unwrap_or(47921) as u16;
                let seed = root.get("seed").and_then(|v| v.as_usize()).unwrap_or(7) as u32;
                let transport = root
                    .get("transport")
                    .and_then(|v| v.as_str())
                    .unwrap_or("udp");
                let session = if transport == "tcp" {
                    NetSession::host_tcp(&name, port, seed)
                } else {
                    NetSession::host_udp(&name, port, seed)
                };
                match session {
                    Ok(net) => {
                        let bound_port = net.local_addr().map(|a| a.port()).unwrap_or(port);
                        let lan = sevyn_game_engine::net::lan_ipv4();
                        let code = lan.and_then(|ip| {
                            sevyn_game_engine::net::session_code(std::net::SocketAddr::from((
                                ip, bound_port,
                            )))
                        });
                        self.net = Some(net);
                        format!(
                            "{{\"ok\":true,\"hosting\":true,\"port\":{bound_port},\"code\":{},\"lanIp\":{},\"seed\":{seed},\"transport\":\"{transport}\",\"note\":\"LAN/direct only — no NAT traversal or matchmaking\"}}",
                            code.map(|c| format!("\"{c}\"")).unwrap_or_else(|| "null".into()),
                            lan.map(|ip| format!("\"{ip}\"")).unwrap_or_else(|| "null".into()),
                        )
                    }
                    Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
                }
            }
            "join" => {
                let addr = if let Some(code) = root.get("code").and_then(|v| v.as_str()) {
                    sevyn_game_engine::net::parse_session_code(code)
                } else if let Some(addr) = root.get("addr").and_then(|v| v.as_str()) {
                    addr.parse().ok()
                } else {
                    None
                };
                let Some(addr) = addr else {
                    return "{\"ok\":false,\"error\":\"join needs a valid code or addr\"}".into();
                };
                let transport = root
                    .get("transport")
                    .and_then(|v| v.as_str())
                    .unwrap_or("udp");
                let session = if transport == "tcp" {
                    NetSession::join_tcp(&name, addr)
                } else {
                    NetSession::join_udp(&name, addr)
                };
                match session {
                    Ok(net) => {
                        self.net = Some(net);
                        format!(
                            "{{\"ok\":true,\"joining\":\"{addr}\",\"transport\":\"{transport}\"}}"
                        )
                    }
                    Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
                }
            }
            "start" => match &mut self.net {
                Some(net) if net.is_host => {
                    net.broadcast_start();
                    "{\"ok\":true,\"started\":true}".into()
                }
                Some(_) => "{\"ok\":false,\"error\":\"only the host starts\"}".into(),
                None => "{\"ok\":false,\"error\":\"no net session\"}".into(),
            },
            "snapshot" => {
                let entities: Vec<NetEntity> = root
                    .get("entities")
                    .and_then(|v| v.as_arr())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|e| {
                                let a = e.as_arr()?;
                                let f = |i: usize| {
                                    a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32
                                };
                                Some(NetEntity {
                                    id: f(0) as u32,
                                    kind: f(1) as u16,
                                    pos: [f(2), f(3), f(4)],
                                    rot_y: f(5),
                                    custom: [f(6), f(7), f(8), f(9)],
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                match &mut self.net {
                    Some(net) => {
                        net.broadcast_snapshot(&entities);
                        "{\"ok\":true}".into()
                    }
                    None => "{\"ok\":false,\"error\":\"no net session\"}".into(),
                }
            }
            "poll" => {
                self.pump_net();
                let events = std::mem::take(&mut self.net_events);
                match &self.net {
                    Some(net) => {
                        let remote: Vec<String> = net
                            .all_remote_entities()
                            .iter()
                            .map(|e| {
                                format!(
                                    "[{},{},{},{},{},{},{},{},{},{}]",
                                    e.id,
                                    e.kind,
                                    e.pos[0],
                                    e.pos[1],
                                    e.pos[2],
                                    e.rot_y,
                                    e.custom[0],
                                    e.custom[1],
                                    e.custom[2],
                                    e.custom[3]
                                )
                            })
                            .collect();
                        let peers: Vec<String> = net
                            .peer_names()
                            .iter()
                            .map(|(id, name)| {
                                format!(
                                    "{{\"peerId\":{id},\"name\":\"{}\",\"rttMs\":{}}}",
                                    json_escape(name),
                                    net.peer_rtt_ms(*id)
                                )
                            })
                            .collect();
                        format!(
                            "{{\"ok\":true,\"isHost\":{},\"peerId\":{},\"seed\":{},\"events\":[{}],\"remote\":[{}],\"peers\":[{}]}}",
                            net.is_host,
                            net.peer_id,
                            net.seed,
                            events.join(","),
                            remote.join(","),
                            peers.join(",")
                        )
                    }
                    None => "{\"ok\":false,\"error\":\"no net session\"}".into(),
                }
            }
            "leave" => {
                if let Some(net) = &mut self.net {
                    net.leave();
                    net.poll();
                }
                self.net = None;
                "{\"ok\":true,\"left\":true}".into()
            }
            "status" => match &self.net {
                Some(net) => format!(
                    "{{\"ok\":true,\"isHost\":{},\"peerId\":{},\"peers\":{}}}",
                    net.is_host,
                    net.peer_id,
                    net.peer_count()
                ),
                None => "{\"ok\":true,\"isHost\":false,\"peers\":0,\"session\":null}".into(),
            },
            _ => format!("{{\"ok\":false,\"error\":\"unknown net op {op:?}\"}}"),
        }
    }

    /// PRESENT verb: {"op":"start","width":800,"height":600} /
    /// {"op":"stop"} / {"op":"status"}. Start creates the
    /// Wayland toplevel + wgpu surface; the host then asks
    /// Genesis to adopt this daemon's pid into the game-view
    /// rect. Failure keeps SHM and labels the reason.
    fn handle_present(&mut self, json: &str) -> String {
        let root = match sevyn_game_engine::json::parse(json) {
            Ok(r) => r,
            Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
        };
        let op = root.get("op").and_then(|v| v.as_str()).unwrap_or("status");
        match op {
            "stop" => {
                self.present = None;
                "{\"ok\":true,\"present\":\"shm\"}".into()
            }
            "start" => {
                if self.present.is_some() {
                    return format!("{{\"ok\":true,{}}}", self.present_label());
                }
                let width = root.get("width").and_then(|v| v.as_usize()).unwrap_or(800) as u32;
                let height = root.get("height").and_then(|v| v.as_usize()).unwrap_or(600) as u32;
                match self.start_present(width, height) {
                    Ok(()) => format!(
                        "{{\"ok\":true,\"pid\":{},{}}}",
                        std::process::id(),
                        self.present_label()
                    ),
                    Err(e) => {
                        self.present_error = Some(e.clone());
                        format!(
                            "{{\"ok\":false,\"present\":\"shm\",\"error\":\"{}\"}}",
                            json_escape(&e)
                        )
                    }
                }
            }
            _ => format!(
                "{{\"ok\":true,\"pid\":{},{}}}",
                std::process::id(),
                self.present_label()
            ),
        }
    }

    fn start_present(&mut self, width: u32, height: u32) -> Result<(), String> {
        let renderer = self
            .renderer_or_err()
            .map_err(|e| format!("no wgpu renderer: {e}"))?;
        let wayland = WaylandPresent::connect("sevyn-game", "Sevyn Game", width, height)?;
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        let surface = wayland.create_wgpu_surface(&instance)?;
        let caps = surface.get_capabilities(&renderer.adapter);
        if caps.formats.is_empty() {
            return Err("wgpu adapter does not support this Wayland surface (SHM fallback)".into());
        }
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: wayland.width,
            height: wayland.height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(renderer.device(), &config);
        self.present = Some(PresentState {
            width: wayland.width,
            height: wayland.height,
            wayland,
            surface,
            format,
            presented: 0,
        });
        self.present_error = None;
        Ok(())
    }

    fn render_present(
        &mut self,
        frame: &sevyn_game_engine::protocol::Frame,
        draws: &[MeshDraw],
        lights: &SceneLights,
    ) -> Result<u64, String> {
        // Direct field borrow (disjoint from self.present).
        let renderer = match &self.renderer {
            Some(Ok(r)) => r,
            Some(Err(e)) => return Err(e.clone()),
            None => return Err("game service probing GPU adapter".into()),
        };
        let present = self.present.as_mut().ok_or("present not active")?;
        if present.wayland.closed() {
            return Err("compositor closed the game surface".into());
        }
        if let Some((w, h)) = present.wayland.poll() {
            present.width = w;
            present.height = h;
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: present.format,
                width: w,
                height: h,
                present_mode: wgpu::PresentMode::Fifo,
                alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            present.surface.configure(renderer.device(), &config);
        }
        let surface_texture = present
            .surface
            .get_current_texture()
            .map_err(|e| format!("swapchain acquire failed: {e:?}"))?;
        let view = surface_texture.texture.create_view(&Default::default());
        present.wayland.request_frame_callback();
        renderer.render_frame_to_view(
            &frame.quads,
            draws,
            frame.camera,
            lights,
            &view,
            present.format,
            present.width,
            present.height,
        )?;
        surface_texture.present();
        present.presented += 1;
        let presented = present.presented;
        // Vsync pacing: brief wait for the frame callback so
        // the daemon does not run ahead of the compositor.
        present.wayland.wait_frame(20);
        Ok(presented)
    }

    fn handle(&mut self, line: &str) -> String {
        self.poll_renderer();
        let line = line.trim();
        if line == "PING" {
            return "{\"ok\":true,\"type\":\"pong\"}".into();
        }
        if line == "STATUS" {
            return self.status_json();
        }
        if let Some(rest) = line.strip_prefix("BENCH ") {
            return self.handle_bench(rest);
        }
        if let Some(json) = line.strip_prefix("NET ") {
            return self.handle_net(json);
        }
        if let Some(json) = line.strip_prefix("PRESENT ") {
            return self.handle_present(json);
        }
        if let Some(rest) = line.strip_prefix("RENDER ") {
            let render_t0 = Instant::now();
            let Some((id_s, json)) = rest.split_once(' ') else {
                return "{\"ok\":false,\"error\":\"usage: RENDER <id> <json>\"}".into();
            };
            let Ok(id) = id_s.parse::<u32>() else {
                return "{\"ok\":false,\"error\":\"bad surface id\"}".into();
            };
            if !(1..=4).contains(&id) {
                return "{\"ok\":false,\"error\":\"surface id must be 1..4\"}".into();
            }
            if let Err(e) = self.renderer_or_err() {
                let code = if self.renderer.is_none() {
                    "probing"
                } else {
                    "no-adapter"
                };
                return format!(
                    "{{\"ok\":false,\"code\":\"{code}\",\"error\":\"{}\"}}",
                    json_escape(&e)
                );
            }
            let frame = match parse_frame(json, &mut self.intern) {
                Ok(v) => v,
                Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
            };
            let (w, h) = (frame.width, frame.height);
            // Static-scene cache: store an upload, merge a
            // reference. Unknown id = honest error so the app
            // re-uploads (daemon restart loses the cache).
            let mut frame = frame;
            if let Some((scene_id, instances)) = frame.static_scene.take() {
                if self.static_scenes.len() >= 8 && !self.static_scenes.contains_key(&scene_id) {
                    return "{\"ok\":false,\"error\":\"too many static scenes\"}".into();
                }
                self.static_scenes.insert(scene_id, instances);
            }
            if let Some(scene_id) = frame.use_static.take() {
                match self.static_scenes.get(&scene_id) {
                    Some(instances) => {
                        if frame.meshes.len() + instances.len()
                            > sevyn_game_engine::protocol::MAX_FRAME_INSTANCES
                        {
                            return "{\"ok\":false,\"error\":\"too many instances (static+dynamic)\"}".into();
                        }
                        let mut merged = instances.clone();
                        merged.extend(frame.meshes.iter().cloned());
                        frame.meshes = merged;
                    }
                    None => {
                        return format!(
                            "{{\"ok\":false,\"error\":\"unknown static scene {}\"}}",
                            json_escape(&scene_id)
                        );
                    }
                }
            }
            // v0.15.0 world protocol: expand the optional world
            // object into daemon procedural models (kept alive
            // in world_build until after render).
            let world_build = frame.world.as_ref().map(|w| {
                sevyn_game_engine::world::build_world_session(
                    w,
                    frame.camera.map(|c| c.eye).unwrap_or([0.0, 0.0, 0.0]),
                    Some(&mut self.world_session),
                )
            });
            // Cinematic camera blend (v0.16): seamless handoff.
            if let (Some(build), Some(cam)) = (&world_build, frame.camera.as_mut()) {
                if let Some((pose, weight)) = build.cinematic_camera {
                    let gameplay = sevyn_game_engine::cinematic::CameraPose::new(
                        sevyn_game_engine::math3::Vec3::new(cam.eye[0], cam.eye[1], cam.eye[2]),
                        sevyn_game_engine::math3::Vec3::new(
                            cam.target[0],
                            cam.target[1],
                            cam.target[2],
                        ),
                        cam.fov_degrees,
                    );
                    let blended =
                        sevyn_game_engine::cinematic::blend_cameras(gameplay, pose, weight);
                    cam.eye = [blended.position.x, blended.position.y, blended.position.z];
                    cam.target = [blended.look_at.x, blended.look_at.y, blended.look_at.z];
                    cam.fov_degrees = blended.fov_deg;
                }
            }
            let world_fragment = world_build
                .as_ref()
                .map(|b| format!(",{}", b.stats.to_json()))
                .unwrap_or_default();
            // Load/cache glTF models first (mutable cache), then
            // borrow the renderer. Model stats ride the reply so
            // the editor inspector shows real numbers.
            let mut loaded: Vec<(u64, Arc<Model>)> = Vec::new();
            let mut model_stats: Vec<String> = Vec::new();
            for req in &frame.meshes {
                match self.load_model(&req.model) {
                    Ok((key, model)) => {
                        if frame.model_stats
                            && !model_stats
                                .iter()
                                .any(|s| s.contains(&json_escape(&req.model)))
                        {
                            let warnings: Vec<String> = model
                                .warnings
                                .iter()
                                .map(|w| format!("\"{}\"", json_escape(w)))
                                .collect();
                            let materials: Vec<String> = model
                                .meshes
                                .iter()
                                .map(|m| {
                                    format!(
                                        "{{\"mesh\":\"{}\",\"material\":\"{}\",\"tris\":{},\"texture\":{}}}",
                                        json_escape(&m.name),
                                        json_escape(&m.material_name),
                                        m.triangle_count(),
                                        m.texture.is_some()
                                    )
                                })
                                .collect();
                            let clips: Vec<String> = model
                                .animations
                                .iter()
                                .map(|c| {
                                    format!(
                                        "{{\"name\":\"{}\",\"duration\":{}}}",
                                        json_escape(&c.name),
                                        c.duration
                                    )
                                })
                                .collect();
                            model_stats.push(format!(
                                "{{\"path\":\"{}\",\"tris\":{},\"verts\":{},\"meshes\":{},\"materials\":[{}],\"textures\":{},\"nodes\":{},\"boundsMin\":[{},{},{}],\"boundsMax\":[{},{},{}],\"warnings\":[{}],\"clips\":[{}],\"skins\":{},\"joints\":{},\"hasLights\":{}}}",
                                json_escape(&req.model),
                                model.triangle_count(),
                                model.vertex_count(),
                                model.meshes.len(),
                                materials.join(","),
                                model.texture_count,
                                model.node_count,
                                model.bounds.min[0], model.bounds.min[1], model.bounds.min[2],
                                model.bounds.max[0], model.bounds.max[1], model.bounds.max[2],
                                warnings.join(","),
                                clips.join(","),
                                model.skins.len(),
                                model.skins.first().map(|s| s.joints.len()).unwrap_or(0),
                                model.has_lights
                            ));
                        }
                        loaded.push((key, model));
                    }
                    Err(e) => {
                        return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e));
                    }
                }
            }
            // Pose animated instances: GPU skinning when the
            // model has skins (increment 2 — bind-pose meshes
            // + palettes, vertex shader skins), CPU posed
            // meshes otherwise (morph-only / unskinned).
            // Static instances keep GPU cache keys.
            let mut posed_models: Vec<Option<(Model, Vec<Vec<[f32; 16]>>)>> = Vec::new();
            for (req, (_, model)) in frame.meshes.iter().zip(loaded.iter()) {
                if req.anim.is_some() || !req.morph.is_empty() {
                    let mut mixer = AnimationMixer::new();
                    if let Some(anim) = &req.anim {
                        if let Some(clip) = model.clip_index(&anim.clip) {
                            let a = mixer.play(clip, 0.0);
                            mixer.actions[a].time = anim.time;
                            mixer.actions[a].loop_mode = if anim.looping {
                                LoopMode::Repeat
                            } else {
                                LoopMode::Once
                            };
                        }
                    }
                    let morph = if req.morph.is_empty() {
                        None
                    } else {
                        Some(req.morph.as_slice())
                    };
                    let mut posed = (**model).clone();
                    let palettes = if model.skins.is_empty() {
                        posed.meshes = model.posed_meshes(&mixer, morph);
                        Vec::new()
                    } else {
                        let (meshes, palettes) = model.gpu_skin_meshes(&mixer, morph);
                        posed.meshes = meshes;
                        palettes
                    };
                    posed_models.push(Some((posed, palettes)));
                } else {
                    posed_models.push(None);
                }
            }
            let mut draws: Vec<MeshDraw> = frame
                .meshes
                .iter()
                .zip(loaded.iter())
                .zip(posed_models.iter())
                .map(|((req, (key, model)), posed)| MeshDraw {
                    model: posed.as_ref().map(|(m, _)| m).unwrap_or(model),
                    cache_key: if posed.is_some() { 0 } else { *key },
                    transform: mat_instance_scale3(
                        req.pos,
                        req.rot_y,
                        req.rot_x,
                        req.rot_z,
                        req.scale3.unwrap_or([req.scale, req.scale, req.scale]),
                    ),
                    wireframe: req.wireframe,
                    tint: req.tint,
                    sort_z: req.pos[2],
                    cast_shadow: req.cast_shadow,
                    paint: req.paint.unwrap_or([1.0, 1.0, 1.0]),
                    neon: req.neon.unwrap_or([0.0, 0.0, 0.0]),
                    skin_palettes: posed.as_ref().map(|(_, p)| p.clone()).unwrap_or_default(),
                    // Velocity buffer: previous instance
                    // transform when the sender supplied prevPos
                    // (rotations default to current, scale is
                    // shared); None = static instance.
                    prev_transform: req.prev_pos.map(|prev_pos| {
                        mat_instance_scale3(
                            prev_pos,
                            req.prev_rot_y.unwrap_or(req.rot_y),
                            req.prev_rot_x.unwrap_or(req.rot_x),
                            req.prev_rot_z.unwrap_or(req.rot_z),
                            req.scale3.unwrap_or([req.scale, req.scale, req.scale]),
                        )
                    }),
                })
                .collect();
            if let Some(build) = &world_build {
                for wd in &build.draws {
                    draws.push(MeshDraw {
                        model: &wd.model,
                        cache_key: wd.cache_key,
                        transform: mat_instance([0.0, 0.0, 0.0], 0.0, 0.0, 1.0),
                        wireframe: false,
                        tint: [1.0, 1.0, 1.0, 1.0],
                        sort_z: wd.sort_z,
                        cast_shadow: wd.cast_shadow,
                        paint: wd.paint,
                        neon: [0.0, 0.0, 0.0],
                        skin_palettes: Vec::new(),
                        prev_transform: None,
                    });
                }
            }
            let mut lights = frame
                .lights
                .clone()
                .or_else(|| world_build.as_ref().and_then(|b| b.sky_lights.clone()))
                .unwrap_or_default();
            if lights.frame_index == 0 {
                // Temporal jitter phase for volumetrics/SSAO
                // when the sender does not count frames.
                lights.frame_index = self.frames;
            }
            self.pump_net();
            // v0.21.0: overhead = everything before the
            // renderer (parse/static/world expansion/model
            // load/posing) + previous publish. Adaptive
            // samples render + overhead from here on.
            let pre_ms = render_t0.elapsed().as_secs_f32() * 1000.0;
            if let Ok(renderer) = self.renderer_or_err() {
                renderer.set_frame_overhead_ms(self.last_overhead_ms);
            }
            // Direct swapchain when PRESENT is active: render
            // into the surface texture and present (vsync via
            // frame callback). Any surface failure drops back
            // to SHM with the reason labeled, same frame.
            if self.present.is_some() {
                match self.render_present(&frame, &draws, &lights) {
                    Ok(frame_no) => {
                        self.frames += 1;
                        self.note_first_frame();
                        self.last_overhead_ms = pre_ms;
                        self.bench_push(
                            render_t0.elapsed().as_secs_f32() * 1000.0,
                            w,
                            h,
                            draws.len() as u32,
                        );
                        let renderer = self.renderer_or_err().unwrap();
                        return format!(
                            "{{\"ok\":true,\"frame\":{},\"backend\":\"{}\",\"device\":\"{}\",\"deviceType\":\"{}\",\"software\":{},\"present\":\"swapchain\",\"models\":[{}]{}{}}}",
                            frame_no,
                            json_escape(&renderer.info.backend),
                            json_escape(&renderer.info.name),
                            json_escape(&renderer.info.device_type),
                            renderer.info.software,
                            model_stats.join(","),
                            world_fragment,
                            perf_fragment(renderer, pre_ms, self.model_loads, self.model_cache_hits)
                        );
                    }
                    Err(e) => {
                        self.present = None;
                        self.present_error = Some(e);
                    }
                }
            }
            let render_result = {
                let renderer = self.renderer_or_err().unwrap();
                renderer.render_frame(&frame.quads, &draws, frame.camera, &lights, w, h)
            };
            let rgba = match render_result {
                Ok(r) => r,
                Err(e) => {
                    if is_gpu_failure(&e) {
                        self.fail_renderer_gpu(&e);
                        return format!(
                            "{{\"ok\":false,\"code\":\"game-restarting\",\"error\":\"{}\"}}",
                            json_escape(&e)
                        );
                    }
                    return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e));
                }
            };
            if !self.segments.contains_key(&id) {
                match Segment::open(id) {
                    Ok(seg) => {
                        self.segments.insert(id, seg);
                    }
                    Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
                }
            }
            let publish_t0 = Instant::now();
            let seg = self.segments.get_mut(&id).unwrap();
            seg.publish(&rgba, w, h);
            let frame_no = seg.frame_no;
            self.frames += 1;
            self.note_first_frame();
            self.last_overhead_ms = pre_ms + publish_t0.elapsed().as_secs_f32() * 1000.0;
            self.bench_push(
                render_t0.elapsed().as_secs_f32() * 1000.0,
                w,
                h,
                draws.len() as u32,
            );
            let renderer = self.renderer_or_err().unwrap();
            return format!(
                "{{\"ok\":true,\"frame\":{},\"backend\":\"{}\",\"device\":\"{}\",\"deviceType\":\"{}\",\"software\":{},\"present\":\"shm\",\"models\":[{}]{}{}}}",
                frame_no,
                json_escape(&renderer.info.backend),
                json_escape(&renderer.info.name),
                json_escape(&renderer.info.device_type),
                renderer.info.software,
                model_stats.join(","),
                world_fragment,
                perf_fragment(renderer, self.last_overhead_ms, self.model_loads, self.model_cache_hits)
            );
        }
        "{\"ok\":false,\"error\":\"unknown verb\"}".into()
    }
}

/// RFC3339 UTC from unix seconds (no chrono in the tree).
fn rfc3339_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mo <= 2 { y + 1 } else { y };
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

/// v0.21.0 perf fragment for RENDER replies: apps/HUD can
/// show fps-side truth (EMA incl. daemon overhead, DRS
/// scale, culling) instead of guessing.
fn perf_fragment(renderer: &WgpuRenderer, overhead_ms: f32, model_loads: u64, model_cache_hits: u64) -> String {
    let st = renderer.frame_stats();
    format!(
        ",\"perf\":{{\"frameMsEma\":{},\"overheadMs\":{:.2},\"drsScale\":{:.3},\"renderScale\":{:.3},\"drawsSubmitted\":{},\"drawsCulled\":{},\"stepsDown\":{},\"lastStep\":{},\"modelLoads\":{},\"modelCacheHits\":{}}}",
        st.adaptive_ema_ms
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "null".to_string()),
        overhead_ms,
        st.drs_scale,
        st.effective_quality.render_scale,
        st.draws_submitted,
        st.draws_culled,
        st.adaptive_steps_down,
        st.adaptive_last_step
            .map(|v| format!("\"{v}\""))
            .unwrap_or_else(|| "null".to_string()),
        model_loads,
        model_cache_hits,
    )
}

fn serve_client(stream: UnixStream, daemon: &mut Daemon) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut writer = stream;
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) => {
                if line.len() > 1024 * 1024 {
                    return; // broken client; drop it
                }
                let reply = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    daemon.handle(&line)
                })) {
                    Ok(r) => r,
                    Err(_) => {
                        eprintln!("GAMED request panicked; daemon stays up");
                        "{\"ok\":false,\"code\":\"internal\",\"error\":\"game service request failed (daemon still up)\"}".into()
                    }
                };
                if writeln!(writer, "{reply}").is_err() {
                    return;
                }
                let _ = writer.flush();
            }
        }
    }
}

/// Frame errors that mean the GPU device itself failed
/// (uncaptured wgpu error / device lost, wgpu_backend
/// v0.19.1) vs a bad payload. Only these trigger the
/// software re-probe.
fn is_gpu_failure(e: &str) -> bool {
    e.starts_with("gpu error:") || e.starts_with("gpu device lost:")
}

/// Run one adapter probe in a CHILD process (this same binary,
/// --adapter-probe) so a driver panic/abort/segfault during
/// Vulkan/EGL enumeration kills only the child. Returns Ok(info
/// line) when the child created a renderer, Err(reason) on a
/// clean no-adapter, a crash (signal), or the deadline.
fn probe_child(software: bool) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--adapter-probe");
    if software {
        cmd.arg("--software");
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if software {
        cmd.env("LIBGL_ALWAYS_SOFTWARE", "1")
            .env("GALLIUM_DRIVER", "llvmpipe");
    }
    let mut child = cmd.spawn().map_err(|e| format!("spawn probe: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let out = child
                    .wait_with_output()
                    .map_err(|e| format!("probe output: {e}"))?;
                let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                if status.success() && stdout.starts_with("PROBE_OK") {
                    return Ok(stdout);
                }
                if stdout.starts_with("PROBE_ERR") {
                    return Err(stdout.trim_start_matches("PROBE_ERR").trim().to_string());
                }
                // Crash path: signal/abort inside the driver stack.
                let tail: String = stderr
                    .chars()
                    .rev()
                    .take(300)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                return Err(format!(
                    "adapter probe crashed ({status}){}",
                    if tail.is_empty() {
                        String::new()
                    } else {
                        format!(": {tail}")
                    }
                ));
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("adapter probe timed out after 20s (driver hang)".into());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("probe wait: {e}")),
        }
    }
}

/// Which adapter path an in-process renderer creation takes.
/// Recorded in the crash marker so the next start knows what
/// crashed: hardware crash -> force software; software crash ->
/// do not create in-process again (daemon stays up, labeled).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RendererMode {
    Hardware,
    Software,
}

impl RendererMode {
    fn label(self) -> &'static str {
        match self {
            RendererMode::Hardware => "hardware",
            RendererMode::Software => "software",
        }
    }

    /// Marker contents are "<mode>\npid=<pid>\n". Anything that
    /// is not recognizably a software marker is treated as a
    /// hardware crash — the safe direction is forcing software.
    fn parse_marker(content: &str) -> RendererMode {
        match content.lines().next().map(str::trim) {
            Some("software") => RendererMode::Software,
            _ => RendererMode::Hardware,
        }
    }
}

/// Crash marker location: SEVYN_GAMED_RENDERER_MARKER override,
/// else next to the socket (default socket /run/sevyn-game.sock
/// -> /run/sevyn-gamed-renderer-creating; /run is tmpfs, so a
/// reboot clears it).
fn renderer_marker_path(sock: &str) -> String {
    match std::env::var("SEVYN_GAMED_RENDERER_MARKER") {
        Ok(p) if !p.is_empty() => p,
        _ => marker_path_next_to_socket(sock),
    }
}

fn marker_path_next_to_socket(sock: &str) -> String {
    match std::path::Path::new(sock).parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir
            .join("sevyn-gamed-renderer-creating")
            .to_string_lossy()
            .into_owned(),
        _ => "sevyn-gamed-renderer-creating".to_string(),
    }
}

/// The marker a previous process left behind, if any. Absent =
/// last in-process creation succeeded or failed cleanly (or
/// never ran). Present = it segfaulted/aborted mid-creation,
/// because the marker is cleared on every clean return.
fn read_renderer_marker(path: &str) -> Option<RendererMode> {
    match std::fs::read_to_string(path) {
        Ok(content) => Some(RendererMode::parse_marker(&content)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        // Exists but unreadable: assume a crash, force software.
        Err(_) => Some(RendererMode::Hardware),
    }
}

fn write_renderer_marker(path: &str, mode: RendererMode) {
    let content = format!("{}\npid={}\n", mode.label(), std::process::id());
    if let Err(e) = std::fs::write(path, content) {
        // Never block games on the marker, but say so: without
        // it a creation crash will retry the same path.
        eprintln!("GAMED cannot write renderer crash marker {path}: {e}");
    }
}

fn clear_renderer_marker(path: &str) {
    let _ = std::fs::remove_file(path);
}

/// What create_renderer_safely should do, given the env force
/// flag and any crash marker a previous process left.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RendererPlan {
    /// No marker: hardware probe child first, software fallback.
    HardwareFirst,
    /// Env-forced, or a hardware creation crashed last time:
    /// software GL only (labeled software in STATUS).
    SoftwareOnly,
    /// A software creation already crashed in-process: creating
    /// again would crash-loop the daemon. Stay up, report
    /// no-adapter with the reason, keep the marker.
    RefuseSoftwareCrash,
}

fn renderer_plan(force_software: bool, marker: Option<RendererMode>) -> RendererPlan {
    match marker {
        Some(RendererMode::Software) => RendererPlan::RefuseSoftwareCrash,
        Some(RendererMode::Hardware) => RendererPlan::SoftwareOnly,
        None if force_software => RendererPlan::SoftwareOnly,
        None => RendererPlan::HardwareFirst,
    }
}

/// Background renderer creation: hardware probe child first;
/// on failure/crash, software-GL probe child (llvmpipe, labeled
/// software); only then create the renderer in THIS process,
/// with the winning env already set before any EGL init here.
/// catch_unwind is belt-and-braces for unwind builds — release
/// is panic=abort, which is exactly why the probe is a child.
/// The probe child passing does not guarantee the in-process
/// creation survives (driver state differs), so a crash marker
/// is written immediately before WgpuRenderer::new and cleared
/// on success/clean failure: a marker still present at the
/// next start means creation crashed the daemon, and that
/// start forces the labeled software path instead of crashing
/// on hardware again (GF65 dark games, v0.19.0).
fn create_renderer_safely(sock: &str) -> Result<(WgpuRenderer, RendererMode), String> {
    let force_software = std::env::var("SEVYN_GAMED_FORCE_SOFTWARE")
        .map(|v| v == "1")
        .unwrap_or(false);
    let marker = renderer_marker_path(sock);
    let prior_crash = read_renderer_marker(&marker);
    let mut reasons: Vec<String> = Vec::new();
    let mut software = match renderer_plan(force_software, prior_crash) {
        RendererPlan::RefuseSoftwareCrash => {
            return Err(format!(
                "no wgpu adapter (renderer creation previously crashed in-process \
                 even on software GL; crash marker {marker} kept, not retrying \
                 creation — daemon stays up; clear the marker or reboot to retry)"
            ));
        }
        RendererPlan::SoftwareOnly => {
            if prior_crash.is_some() {
                eprintln!(
                    "GAMED renderer crash marker {marker} present: previous \
                     in-process creation crashed; forcing software GL"
                );
                reasons.push(
                    "hardware: previous in-process renderer creation crashed \
                     (crash marker left behind), forced software GL"
                        .to_string(),
                );
            }
            true
        }
        RendererPlan::HardwareFirst => false,
    };
    if !software {
        match probe_child(false) {
            Ok(info) => eprintln!("GAMED hardware probe ok: {info}"),
            Err(e) => {
                eprintln!("GAMED hardware probe failed: {e}; retrying software GL");
                reasons.push(format!("hardware: {e}"));
                software = true;
            }
        }
    }
    if software {
        match probe_child(true) {
            Ok(info) => {
                eprintln!("GAMED software probe ok: {info}");
                // Set before any EGL/Vulkan init in this process.
                std::env::set_var("LIBGL_ALWAYS_SOFTWARE", "1");
                std::env::set_var("GALLIUM_DRIVER", "llvmpipe");
            }
            Err(e) => {
                reasons.push(format!("software GL: {e}"));
                // A prior-crash marker is deliberately kept here:
                // hardware already crashed in-process once, so
                // retries stay software-only until a creation
                // succeeds cleanly (which clears it) or reboot.
                return Err(format!("no wgpu adapter ({})", reasons.join("; ")));
            }
        }
    }
    let mode = if software {
        RendererMode::Software
    } else {
        RendererMode::Hardware
    };
    write_renderer_marker(&marker, mode);
    let created = std::panic::catch_unwind(move || {
        if software {
            WgpuRenderer::new_software()
        } else {
            WgpuRenderer::new()
        }
    });
    match created {
        Ok(Ok(r)) => {
            // v0.19.1: marker is NOT cleared here. It stays
            // until the first successful frame
            // (Daemon::note_first_frame); a render crash
            // before that leaves it for the next start.
            // Record the ACTUAL mode: a hardware-first probe
            // on a software-only machine got llvmpipe, and
            // its crash must not force a futile retry loop.
            let actual = if r.info.software {
                RendererMode::Software
            } else {
                RendererMode::Hardware
            };
            if software && actual != RendererMode::Software {
                clear_renderer_marker(&marker);
                return Err(format!(
                    "no wgpu adapter (software path got non-software adapter {} {}; refusing silent hardware)",
                    r.info.name, r.info.backend
                ));
            }
            write_renderer_marker(&marker, actual);
            Ok((r, actual))
        }
        Ok(Err(e)) => {
            // Clean failure: no crash to remember.
            clear_renderer_marker(&marker);
            Err(format!(
                "no wgpu adapter (probe passed but renderer creation failed: {e})"
            ))
        }
        Err(_) => {
            clear_renderer_marker(&marker);
            Err("no wgpu adapter (renderer creation panicked)".into())
        }
    }
}

fn spawn_renderer_probe(sock: String) -> Receiver<Result<(WgpuRenderer, RendererMode), String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(create_renderer_safely(&sock));
    });
    rx
}

/// What already sits at the socket path, probed by connecting.
/// A live daemon accepts (or queues) the probe connection and
/// serve_client drops it at EOF; a stale socket file left by a
/// dead daemon refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExistingSocket {
    Live,
    Absent,
    /// Refused: the file is stale. Carries the file identity so
    /// claim_socket only unlinks the exact file it probed, never
    /// a live socket another daemon bound in the meantime.
    Stale {
        dev: u64,
        ino: u64,
    },
    /// Connect failed some other way (permissions, ...). Never
    /// unlink on a guess: the socket may belong to a live daemon
    /// we merely cannot reach.
    Unprobeable(String),
}

fn probe_existing_socket(sock: &str) -> ExistingSocket {
    use std::os::unix::fs::MetadataExt;
    match UnixStream::connect(sock) {
        Ok(_) => ExistingSocket::Live,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => ExistingSocket::Absent,
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
            match std::fs::metadata(sock) {
                Ok(m) => ExistingSocket::Stale {
                    dev: m.dev(),
                    ino: m.ino(),
                },
                Err(_) => ExistingSocket::Absent,
            }
        }
        Err(e) => ExistingSocket::Unprobeable(e.to_string()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ClaimError {
    /// A live daemon already owns the socket: duplicate spawn,
    /// exit 0 without touching it.
    AlreadyRunning,
    Failed(String),
}

/// Bind the daemon socket without ever stealing it from a live
/// daemon. The old unconditional remove_file + bind let a
/// duplicate spawn unlink the supervisor daemon's socket; if
/// the duplicate then died in renderer creation, the original
/// was alive but unreachable and the supervisor never respawned
/// it (GF65 dark games, v0.19.0). Only a refused (stale) socket
/// file is removed, and only the exact file that was probed.
fn claim_socket(sock: &str) -> Result<UnixListener, ClaimError> {
    use std::os::unix::fs::MetadataExt;
    // Bounded retries cover the race where another daemon binds
    // or removes the socket between our probe and our bind:
    // re-probe and let the new state decide.
    for _ in 0..3 {
        match probe_existing_socket(sock) {
            ExistingSocket::Live => return Err(ClaimError::AlreadyRunning),
            ExistingSocket::Unprobeable(e) => {
                return Err(ClaimError::Failed(format!(
                    "cannot probe existing socket {sock}: {e}; not unlinking it"
                )));
            }
            ExistingSocket::Absent => match UnixListener::bind(sock) {
                Ok(listener) => return Ok(listener),
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => continue,
                Err(e) => {
                    return Err(ClaimError::Failed(format!("cannot bind {sock}: {e}")));
                }
            },
            ExistingSocket::Stale { dev, ino } => {
                match std::fs::metadata(sock) {
                    Ok(m) if m.dev() == dev && m.ino() == ino => {
                        let _ = std::fs::remove_file(sock);
                    }
                    // Replaced or removed since the probe: the
                    // file now there is not the stale one we
                    // verified. Re-probe instead of unlinking.
                    _ => continue,
                }
                match UnixListener::bind(sock) {
                    Ok(listener) => return Ok(listener),
                    Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => continue,
                    Err(e) => {
                        return Err(ClaimError::Failed(format!("cannot bind {sock}: {e}")));
                    }
                }
            }
        }
    }
    match probe_existing_socket(sock) {
        ExistingSocket::Live => Err(ClaimError::AlreadyRunning),
        _ => Err(ClaimError::Failed(format!(
            "socket {sock} kept changing while claiming it"
        ))),
    }
}

/// `--adapter-probe`: create a renderer and report one line.
/// Exit 0 = adapter works, 2 = clean no-adapter. A driver
/// crash takes this process down with a signal, which the
/// parent daemon reports honestly instead of dying with it.
fn adapter_probe(software: bool) -> i32 {
    let created = std::panic::catch_unwind(move || {
        if software {
            WgpuRenderer::new_software()
        } else {
            WgpuRenderer::new()
        }
    });
    match created {
        Ok(Ok(r)) => {
            if software && !r.info.software {
                println!(
                    "PROBE_ERR software path got non-software adapter {} {}",
                    r.info.name, r.info.backend
                );
                return 2;
            }
            // v0.19.1: probe RENDERS a real mesh frame (coin
            // glTF, shadow/post path), not just creation —
            // the GF65 daemon created fine and died rendering.
            // A crash here kills only this child; the parent
            // falls back to software.
            let frame = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let model = sevyn_game_engine::gltf::load_model_embedded(
                    "coin.glb",
                    &sevyn_game_engine::showcase::coin_glb(),
                )?;
                let draws = vec![MeshDraw {
                    model: &model,
                    cache_key: 1,
                    transform: mat_instance([0.0, 0.9, -8.0], 0.5, 0.0, 1.0),
                    wireframe: false,
                    tint: [1.0, 1.0, 1.0, 1.0],
                    sort_z: -8.0,
                    cast_shadow: true,
                    paint: [1.0, 1.0, 1.0],
                    neon: [0.0, 0.0, 0.0],
                    skin_palettes: Vec::new(),
                    prev_transform: None,
                }];
                let camera = sevyn_game_engine::mesh::Camera3d::runner(0.0, 62.0);
                r.render_frame(&[], &draws, Some(camera), &SceneLights::default(), 320, 240)
            }));
            match frame {
                Ok(Ok(rgba)) if rgba.len() == 320 * 240 * 4 => {
                    println!(
                        "PROBE_OK backend={} device={} type={} software={} frame=320x240",
                        r.info.backend, r.info.name, r.info.device_type, r.info.software
                    );
                    0
                }
                Ok(Ok(rgba)) => {
                    println!("PROBE_ERR probe frame wrong size {}", rgba.len());
                    2
                }
                Ok(Err(e)) => {
                    println!("PROBE_ERR probe frame failed: {e}");
                    2
                }
                Err(_) => {
                    println!("PROBE_ERR probe frame panicked");
                    2
                }
            }
        }
        Ok(Err(e)) => {
            println!("PROBE_ERR {e}");
            2
        }
        Err(_) => {
            println!("PROBE_ERR renderer creation panicked");
            2
        }
    }
}

fn selftest() -> i32 {
    use sevyn_game_engine::render::draw_list;
    use sevyn_game_engine::runner::{Input, Runner, FIXED_DT};
    let renderer = match WgpuRenderer::new() {
        Ok(r) => r,
        Err(e) => {
            println!("GAMED selftest: no adapter: {e}");
            return 1;
        }
    };
    println!(
        "GAMED selftest: backend={} device={} type={} software={}",
        renderer.info.backend,
        renderer.info.name,
        renderer.info.device_type,
        renderer.info.software
    );
    let mut r = Runner::new(7, 0);
    r.advance(
        0.0,
        Input {
            start: true,
            ..Default::default()
        },
    );
    for _ in 0..60 {
        r.advance(FIXED_DT, Input::default());
    }
    let quads = draw_list(&r, 320.0, 240.0);
    // Slice 4: also prove the glTF coin mesh path end-to-end.
    match sevyn_game_engine::gltf::load_model_embedded(
        "coin.glb",
        &sevyn_game_engine::showcase::coin_glb(),
    ) {
        Ok(model) => {
            let camera = sevyn_game_engine::mesh::Camera3d::runner(0.0, 62.0);
            let draws = vec![MeshDraw {
                model: &model,
                cache_key: 1,
                transform: mat_instance([0.0, 0.9, -8.0], 0.5, 0.0, 1.0),
                wireframe: false,
                tint: [1.0, 1.0, 1.0, 1.0],
                sort_z: -8.0,
                cast_shadow: true,
                paint: [1.0, 1.0, 1.0],
                neon: [0.0, 0.0, 0.0],
                skin_palettes: Vec::new(),
                prev_transform: None,
            }];
            match renderer.render_frame(
                &quads,
                &draws,
                Some(camera),
                &SceneLights::default(),
                320,
                240,
            ) {
                Ok(rgba) => {
                    let gold = rgba
                        .chunks_exact(4)
                        .filter(|p| p[0] > 170 && p[1] > 110 && p[2] < 140)
                        .count();
                    println!(
                        "GAMED selftest: glTF coin {} tris, gold_px={}",
                        model.triangle_count(),
                        gold
                    );
                    if gold == 0 {
                        return 1;
                    }
                }
                Err(e) => {
                    println!("GAMED selftest: mesh render failed: {e}");
                    return 1;
                }
            }
        }
        Err(e) => {
            println!("GAMED selftest: coin load failed: {e}");
            return 1;
        }
    }
    match renderer.render(&quads, 320, 240) {
        Ok(rgba) => {
            let checksum: u64 = rgba.iter().map(|b| *b as u64).sum();
            println!(
                "GAMED selftest: frame 320x240 quads={} checksum={}",
                quads.len(),
                checksum
            );
            0
        }
        Err(e) => {
            println!("GAMED selftest: render failed: {e}");
            1
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|a| a.as_str()) == Some("cook") {
        std::process::exit(sevyn_game_engine::cook::run_cli(&args[2..]));
    }
    if args.iter().any(|a| a == "--adapter-probe") {
        std::process::exit(adapter_probe(args.iter().any(|a| a == "--software")));
    }
    if args.iter().any(|a| a == "--selftest") {
        std::process::exit(selftest());
    }
    let sock =
        std::env::var("SEVYN_GAME_SOCK").unwrap_or_else(|_| "/run/sevyn-game.sock".to_string());
    let listener = match claim_socket(&sock) {
        Ok(l) => l,
        Err(ClaimError::AlreadyRunning) => {
            eprintln!(
                "GAMED already running: live daemon on {sock}; \
                 duplicate spawn exiting without unlinking it"
            );
            return;
        }
        Err(ClaimError::Failed(e)) => {
            eprintln!("GAMED {e}");
            std::process::exit(1);
        }
    };
    // World-accessible like gamepadd's socket: rendering quads is
    // the worst a local client can do; the RN host gates apps on
    // the "game" manifest permission before forwarding.
    unsafe {
        let c = std::ffi::CString::new(sock.clone()).unwrap();
        libc::chmod(c.as_ptr(), 0o666);
    }
    // Serve first, probe in the background: binding the socket
    // and answering PING/STATUS must never wait on (or die
    // with) GPU driver enumeration.
    eprintln!(
        "GAMED up: sock={sock} pid={} probing adapter in background",
        std::process::id()
    );
    let mut daemon = Daemon {
        sock: sock.clone(),
        renderer: None,
        renderer_rx: Some(spawn_renderer_probe(sock.clone())),
        renderer_retry_at: None,
        renderer_mode: None,
        first_frame_done: false,
        segments: HashMap::new(),
        intern: HashMap::new(),
        frames: 0,
        models: HashMap::new(),
        model_order: VecDeque::new(),
        model_loads: 0,
        model_cache_hits: 0,
        net: None,
        net_events: Vec::new(),
        static_scenes: HashMap::new(),
        world_session: sevyn_game_engine::world::WorldSession::new(),
        last_overhead_ms: 0.0,
        bench: None,
        bench_meta: None,
        present: None,
        present_error: None,
    };
    for stream in listener.incoming() {
        match stream {
            Ok(s) => serve_client(s, &mut daemon),
            Err(_) => continue,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_sock(name: &str) -> (std::path::PathBuf, String) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "sevyn-gamed-test-{}-{name}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("sevyn-game.sock").to_string_lossy().into_owned();
        (dir, sock)
    }

    #[test]
    fn live_socket_is_not_stolen() {
        let (dir, sock) = temp_sock("live");
        let _owner = UnixListener::bind(&sock).unwrap();
        assert_eq!(probe_existing_socket(&sock), ExistingSocket::Live);
        // Duplicate spawn must refuse, and must not unlink the
        // live daemon's socket (the GF65 dark-games bug).
        assert_eq!(
            claim_socket(&sock).map(|_| ()),
            Err(ClaimError::AlreadyRunning)
        );
        assert!(std::path::Path::new(&sock).exists());
        assert!(UnixStream::connect(&sock).is_ok());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn stale_socket_is_reclaimed() {
        let (dir, sock) = temp_sock("stale");
        {
            let _dead = UnixListener::bind(&sock).unwrap();
        } // listener dropped: socket file remains, connects refuse
        assert!(matches!(
            probe_existing_socket(&sock),
            ExistingSocket::Stale { .. }
        ));
        let _listener = claim_socket(&sock).expect("stale socket reclaimed");
        assert!(UnixStream::connect(&sock).is_ok());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn absent_socket_is_bound() {
        let (dir, sock) = temp_sock("absent");
        assert_eq!(probe_existing_socket(&sock), ExistingSocket::Absent);
        let _listener = claim_socket(&sock).expect("absent socket bound");
        assert_eq!(probe_existing_socket(&sock), ExistingSocket::Live);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn marker_path_sits_next_to_socket() {
        assert_eq!(
            marker_path_next_to_socket("/run/sevyn-game.sock"),
            "/run/sevyn-gamed-renderer-creating"
        );
        assert_eq!(
            marker_path_next_to_socket("/tmp/x/sevyn-game.sock"),
            "/tmp/x/sevyn-gamed-renderer-creating"
        );
        assert_eq!(
            marker_path_next_to_socket("sevyn-game.sock"),
            "sevyn-gamed-renderer-creating"
        );
    }

    #[test]
    fn marker_write_read_clear_roundtrip() {
        let (dir, sock) = temp_sock("marker");
        let marker = marker_path_next_to_socket(&sock);
        assert_eq!(read_renderer_marker(&marker), None);
        write_renderer_marker(&marker, RendererMode::Hardware);
        assert_eq!(read_renderer_marker(&marker), Some(RendererMode::Hardware));
        write_renderer_marker(&marker, RendererMode::Software);
        assert_eq!(read_renderer_marker(&marker), Some(RendererMode::Software));
        clear_renderer_marker(&marker);
        assert_eq!(read_renderer_marker(&marker), None);
        // Garbage contents are treated as a hardware crash:
        // forcing software is the safe direction.
        std::fs::write(&marker, "???\n").unwrap();
        assert_eq!(read_renderer_marker(&marker), Some(RendererMode::Hardware));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn gpu_failure_classification() {
        assert!(is_gpu_failure("gpu error: validation"));
        assert!(is_gpu_failure("gpu device lost: Destroyed x"));
        assert!(!is_gpu_failure("mesh draws require a camera"));
        assert!(!is_gpu_failure("unknown static scene x"));
    }

    #[test]
    fn renderer_plan_matrix() {
        assert_eq!(renderer_plan(false, None), RendererPlan::HardwareFirst);
        assert_eq!(renderer_plan(true, None), RendererPlan::SoftwareOnly);
        // Hardware creation crashed last start: software only,
        // even without the env force flag.
        assert_eq!(
            renderer_plan(false, Some(RendererMode::Hardware)),
            RendererPlan::SoftwareOnly
        );
        // Software creation crashed too: never create in-process
        // again; daemon stays up reporting the reason.
        assert_eq!(
            renderer_plan(false, Some(RendererMode::Software)),
            RendererPlan::RefuseSoftwareCrash
        );
        assert_eq!(
            renderer_plan(true, Some(RendererMode::Software)),
            RendererPlan::RefuseSoftwareCrash
        );
    }
}
