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
//! `sevyn-gamed --selftest` renders the Runner draw-list once
//! and prints adapter + frame stats (exit 0 iff a frame painted).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::time::{SystemTime, UNIX_EPOCH};

use std::sync::Arc;

use sevyn_game_engine::mesh::{mat_instance, Model};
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
            let fd = libc::shm_open(
                cname.as_ptr(),
                libc::O_CREAT | libc::O_RDWR,
                0o644,
            );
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
            std::ptr::copy_nonoverlapping(
                rgba.as_ptr(),
                h.add(HEADER_SIZE),
                rgba.len(),
            );
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            std::ptr::write_volatile(h.add(8) as *mut u32, self.seq & !1);
        }
    }
}

struct Daemon {
    renderer: Result<WgpuRenderer, String>,
    segments: HashMap<u32, Segment>,
    intern: HashMap<String, &'static str>,
    frames: u64,
    /// Loaded glTF models by path, invalidated by mtime+size so
    /// the editor's play-in-editor picks up re-cooked assets.
    models: HashMap<String, (u64, u64, u64, Arc<Model>)>, // (mtime, size, cache_key, model)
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
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("model {path}: {e}"))?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let size = meta.len();
        if let Some((m, s, key, model)) = self.models.get(path) {
            if *m == mtime && *s == size {
                return Ok((*key, model.clone()));
            }
        }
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
            let digest = sevyn_game_engine::sha256::sha256(
                format!("{path}:{mtime}:{size}").as_bytes(),
            );
            u64::from_le_bytes(digest[0..8].try_into().unwrap()) | 1
        };
        let model = Arc::new(model);
        if self.models.len() > 32 {
            self.models.clear();
        }
        self.models
            .insert(path.to_string(), (mtime, size, key, model.clone()));
        Ok((key, model))
    }
}

impl Daemon {
    fn status_json(&self) -> String {
        match &self.renderer {
            Ok(r) => format!(
                "{{\"ok\":true,\"backend\":\"{}\",\"device\":\"{}\",\"deviceType\":\"{}\",\"software\":{},\"frames\":{}}}",
                json_escape(&r.info.backend),
                json_escape(&r.info.name),
                json_escape(&r.info.device_type),
                r.info.software,
                self.frames
            ),
            Err(e) => format!(
                "{{\"ok\":false,\"error\":\"{}\"}}",
                json_escape(e)
            ),
        }
    }

    fn handle(&mut self, line: &str) -> String {
        let line = line.trim();
        if line == "PING" {
            return "{\"ok\":true,\"type\":\"pong\"}".into();
        }
        if line == "STATUS" {
            return self.status_json();
        }
        if let Some(rest) = line.strip_prefix("RENDER ") {
            let Some((id_s, json)) = rest.split_once(' ') else {
                return "{\"ok\":false,\"error\":\"usage: RENDER <id> <json>\"}".into();
            };
            let Ok(id) = id_s.parse::<u32>() else {
                return "{\"ok\":false,\"error\":\"bad surface id\"}".into();
            };
            if !(1..=4).contains(&id) {
                return "{\"ok\":false,\"error\":\"surface id must be 1..4\"}".into();
            }
            if let Err(e) = &self.renderer {
                return format!(
                    "{{\"ok\":false,\"error\":\"{}\"}}",
                    json_escape(e)
                );
            }
            let frame = match parse_frame(json, &mut self.intern) {
                Ok(v) => v,
                Err(e) => {
                    return format!(
                        "{{\"ok\":false,\"error\":\"{}\"}}",
                        json_escape(&e)
                    )
                }
            };
            let (w, h) = (frame.width, frame.height);
            // Load/cache glTF models first (mutable cache), then
            // borrow the renderer. Model stats ride the reply so
            // the editor inspector shows real numbers.
            let mut loaded: Vec<(u64, Arc<Model>)> = Vec::new();
            let mut model_stats: Vec<String> = Vec::new();
            for req in &frame.meshes {
                match self.load_model(&req.model) {
                    Ok((key, model)) => {
                        if !model_stats.iter().any(|s| s.contains(&json_escape(&req.model))) {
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
                            model_stats.push(format!(
                                "{{\"path\":\"{}\",\"tris\":{},\"verts\":{},\"meshes\":{},\"materials\":[{}],\"textures\":{},\"nodes\":{},\"boundsMin\":[{},{},{}],\"boundsMax\":[{},{},{}],\"warnings\":[{}]}}",
                                json_escape(&req.model),
                                model.triangle_count(),
                                model.vertex_count(),
                                model.meshes.len(),
                                materials.join(","),
                                model.texture_count,
                                model.node_count,
                                model.bounds.min[0], model.bounds.min[1], model.bounds.min[2],
                                model.bounds.max[0], model.bounds.max[1], model.bounds.max[2],
                                warnings.join(",")
                            ));
                        }
                        loaded.push((key, model));
                    }
                    Err(e) => {
                        return format!(
                            "{{\"ok\":false,\"error\":\"{}\"}}",
                            json_escape(&e)
                        );
                    }
                }
            }
            let draws: Vec<MeshDraw> = frame
                .meshes
                .iter()
                .zip(loaded.iter())
                .map(|(req, (key, model))| MeshDraw {
                    model,
                    cache_key: *key,
                    transform: mat_instance(req.pos, req.rot_y, req.rot_x, req.scale),
                    wireframe: req.wireframe,
                    tint: req.tint,
                    sort_z: req.pos[2],
                })
                .collect();
            let renderer = self.renderer.as_ref().unwrap();
            let rgba = match renderer.render_frame(&frame.quads, &draws, frame.camera, w, h) {
                Ok(r) => r,
                Err(e) => {
                    return format!(
                        "{{\"ok\":false,\"error\":\"{}\"}}",
                        json_escape(&e)
                    )
                }
            };
            if !self.segments.contains_key(&id) {
                match Segment::open(id) {
                    Ok(seg) => {
                        self.segments.insert(id, seg);
                    }
                    Err(e) => {
                        return format!(
                            "{{\"ok\":false,\"error\":\"{}\"}}",
                            json_escape(&e)
                        )
                    }
                }
            }
            let seg = self.segments.get_mut(&id).unwrap();
            seg.publish(&rgba, w, h);
            self.frames += 1;
            let frame = seg.frame_no;
            return format!(
                "{{\"ok\":true,\"frame\":{},\"backend\":\"{}\",\"device\":\"{}\",\"deviceType\":\"{}\",\"software\":{},\"models\":[{}]}}",
                frame,
                json_escape(&renderer.info.backend),
                json_escape(&renderer.info.name),
                json_escape(&renderer.info.device_type),
                renderer.info.software,
                model_stats.join(",")
            );
        }
        "{\"ok\":false,\"error\":\"unknown verb\"}".into()
    }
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
                let reply = daemon.handle(&line);
                if writeln!(writer, "{reply}").is_err() {
                    return;
                }
                let _ = writer.flush();
            }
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
        renderer.info.backend, renderer.info.name, renderer.info.device_type,
        renderer.info.software
    );
    let mut r = Runner::new(7, 0);
    r.advance(0.0, Input { start: true, ..Default::default() });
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
            }];
            match renderer.render_frame(&quads, &draws, Some(camera), 320, 240) {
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
    if args.iter().any(|a| a == "--selftest") {
        std::process::exit(selftest());
    }
    let sock = std::env::var("SEVYN_GAME_SOCK")
        .unwrap_or_else(|_| "/run/sevyn-game.sock".to_string());
    let _ = std::fs::remove_file(&sock);
    let listener = match UnixListener::bind(&sock) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("GAMED cannot bind {sock}: {e}");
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
    let renderer = WgpuRenderer::new();
    match &renderer {
        Ok(r) => eprintln!(
            "GAMED up: backend={} device={} type={} software={} sock={}",
            r.info.backend, r.info.name, r.info.device_type, r.info.software, sock
        ),
        Err(e) => eprintln!("GAMED up without adapter ({e}); STATUS/RENDER report it"),
    }
    let mut daemon = Daemon {
        renderer,
        segments: HashMap::new(),
        intern: HashMap::new(),
        frames: 0,
        models: HashMap::new(),
    };
    for stream in listener.incoming() {
        match stream {
            Ok(s) => serve_client(s, &mut daemon),
            Err(_) => continue,
        }
    }
}
