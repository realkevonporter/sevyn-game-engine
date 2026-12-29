//! G0 benchmark mode (Gate G0 "Measured", ROADMAP Step 1):
//! fixed-path Underground night-city drive, per quality
//! tier (0/1/2 fixed, adaptation off) plus one adaptive
//! run, warmup discarded, frame-time capture with
//! p50/p95/p99 + 1% lows, results written as
//! benchmark-profiles schema-v1 JSON per run + a summary.
//!
//! One GF65 run publishes the numbers:
//!   cargo run --release --features wgpu --example \
//!     benchmark_g0 -- --width 1920 --height 1080 \
//!     --frames 600 --outdir /tmp/g0 \
//!     --game-version 1.11.4 --driver "<driver version>" \
//!     --os-build "<SevynOS nightly sha>" --refresh 60
//! On SevynOS the same capture runs in-game through the
//! sevyn-gamed BENCH verb (daemon frame times + adapter
//! identity); this example is the standalone/engine path
//! and the CI llvmpipe smoke (labeled SOFTWARE, never G0
//! evidence — see benchmark::BenchResult::g0_eligible).
//!
//! Frame time source: wall time of render_frame including
//! readback wait (the SHM-path cost class). Declared in
//! every result as frame_time_source.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use sevyn_game_engine::benchmark::{
    bench_pose, device_tier_name, g0_run_plan, hardware_fingerprint, BenchCapture, BenchResult,
    BenchTuple,
};
use sevyn_game_engine::city::{generate_city, road_line, CITY_SEED};
use sevyn_game_engine::gltf::load_model_embedded;
use sevyn_game_engine::light::{
    AdaptiveConfig, DirectionalLight, PointLight, RenderQuality, SceneLights, SpotLight,
};
use sevyn_game_engine::mesh::{mat_instance_scale3, Camera3d, Model};
use sevyn_game_engine::png::encode_png_rgba;
use sevyn_game_engine::render::Quad;
use sevyn_game_engine::underground_models::{
    building_authored_height, building_model_name, building_tier_for_height, underground_models,
};
use sevyn_game_engine::wgpu_backend::{MeshDraw, WgpuRenderer};

fn arg(name: &str, default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.to_string())
}

fn key_for(name: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in name.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h | 1
}

/// RFC3339 UTC from unix seconds (no chrono in the tree).
fn rfc3339_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    // Civil-from-days (Howard Hinnant's algorithm).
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

fn main() {
    let w: u32 = arg("--width", "1920").parse().unwrap_or(1920);
    let h: u32 = arg("--height", "1080").parse().unwrap_or(1080);
    let frames: u32 = arg("--frames", "600").parse().unwrap_or(600);
    let refresh: f32 = arg("--refresh", "60").parse().unwrap_or(60.0);
    let outdir = arg("--outdir", "/tmp/sevyn-g0");
    std::fs::create_dir_all(&outdir).unwrap();

    let models: Vec<(String, Model)> = underground_models()
        .into_iter()
        .map(|(n, b)| (n.to_string(), load_model_embedded(n, &b).expect("model")))
        .collect();
    let get = |name: &str| -> &Model { &models.iter().find(|(n, _)| n == name).unwrap().1 };
    let city = generate_city(CITY_SEED);
    let measured_at = rfc3339_now();
    let mut summaries = Vec::new();
    let mut tier1_fps = 0.0f32;

    for run in g0_run_plan(frames) {
        // Fresh renderer per run: adaptive/DRS/TAA state
        // from a previous tier must not leak into the next.
        let renderer = WgpuRenderer::new().expect("adapter");
        let info = renderer.info.clone();
        let total = run.warmup_frames + run.capture_frames;
        let mut capture = BenchCapture::new(run);
        let mut rgba = Vec::new();
        let mut draw_count = 0u32;
        let mut tri_count = 0u64;
        for frame in 0..total {
            let pose = bench_pose(frame, total);
            let camera = Camera3d {
                eye: pose.eye,
                target: pose.target,
                fov_degrees: 66.0,
                near: 0.1,
                far: 400.0,
                prev_eye: None,
                prev_target: None,
            };
            let mut draws: Vec<MeshDraw> = Vec::new();
            let mut tris = 0u64;
            macro_rules! push {
                ($name:expr, $pos:expr, $rot:expr, $scale:expr, $paint:expr, $neon:expr, $cast:expr) => {{
                    let name: String = $name.into();
                    let model = get(&name);
                    tris += model.triangle_count() as u64;
                    draws.push(MeshDraw {
                        model,
                        cache_key: key_for(&name),
                        transform: mat_instance_scale3($pos, $rot, 0.0, 0.0, $scale),
                        wireframe: false,
                        tint: [1.0; 4],
                        sort_z: $pos[2],
                        cast_shadow: $cast,
                        paint: $paint,
                        neon: $neon,
                        skin_palettes: Vec::new(),
                        prev_transform: None,
                    });
                }};
            }
            push!(
                "ground.glb",
                [0.0, 0.0, 0.0],
                0.0,
                [1.0; 3],
                [1.0; 3],
                [0.0; 3],
                false
            );
            for i in 1..7 {
                push!(
                    "road.glb",
                    [road_line(i), 0.0, road_line(3) + 38.0],
                    0.0,
                    [1.0; 3],
                    [1.0; 3],
                    [0.0; 3],
                    false
                );
                push!(
                    "road.glb",
                    [road_line(i), 0.0, road_line(4) + 38.0],
                    0.0,
                    [1.0; 3],
                    [1.0; 3],
                    [0.0; 3],
                    false
                );
                push!(
                    "road.glb",
                    [road_line(3) + 38.0, 0.0, road_line(i)],
                    std::f32::consts::FRAC_PI_2,
                    [1.0; 3],
                    [1.0; 3],
                    [0.0; 3],
                    false
                );
                push!(
                    "intersection.glb",
                    [road_line(i), 0.01, road_line(4)],
                    0.0,
                    [1.0; 3],
                    [1.0; 3],
                    [0.0; 3],
                    false
                );
            }
            for b in &city.buildings {
                let dx = b.x - pose.car[0];
                let dz = b.z - pose.car[2];
                if dx * dx + dz * dz > 240.0 * 240.0 {
                    continue;
                }
                let tier = building_tier_for_height(b.height);
                push!(
                    building_model_name(b.variant, tier),
                    [b.x, 0.0, b.z],
                    if (b.x + b.z) as i32 % 2 == 0 {
                        0.0
                    } else {
                        std::f32::consts::PI
                    },
                    [
                        b.w / 24.0,
                        b.height / building_authored_height(tier),
                        b.d / 24.0
                    ],
                    [1.0; 3],
                    [0.0; 3],
                    false
                );
                if b.sign >= 0 {
                    let (sx, sz, rot) = match b.sign_wall {
                        0 => (b.x, b.z - b.d / 2.0 - 0.15, std::f32::consts::PI),
                        1 => (b.x, b.z + b.d / 2.0 + 0.15, 0.0),
                        2 => (b.x - b.w / 2.0 - 0.15, b.z, -std::f32::consts::FRAC_PI_2),
                        _ => (b.x + b.w / 2.0 + 0.15, b.z, std::f32::consts::FRAC_PI_2),
                    };
                    push!(
                        format!("sign-{}.glb", b.sign),
                        [sx, (b.height * 0.45).min(16.0), sz],
                        rot,
                        [1.0; 3],
                        [1.0; 3],
                        [0.0; 3],
                        false
                    );
                }
            }
            for lamp in &city.streetlights {
                let dx = lamp.x - pose.car[0];
                let dz = lamp.z - pose.car[2];
                if dx * dx + dz * dz > 150.0 * 150.0 {
                    continue;
                }
                push!(
                    "streetlight.glb",
                    [lamp.x, 0.0, lamp.z],
                    lamp.heading,
                    [1.0; 3],
                    [1.0; 3],
                    [0.0; 3],
                    false
                );
            }
            push!(
                "car-coupe.glb",
                pose.car,
                pose.car_heading + std::f32::consts::PI,
                [1.0; 3],
                [0.85, 0.08, 0.12],
                [0.1, 0.9, 1.0],
                true
            );
            push!(
                "skyline.glb",
                [pose.car[0], 0.0, pose.car[2] - 40.0],
                0.0,
                [1.0; 3],
                [1.0; 3],
                [0.0; 3],
                false
            );
            draw_count = draws.len() as u32;
            tri_count = tris;

            // Benchmark scene v1 lighting: up to 64 nearest
            // streetlights as clustered points + 2 headlight
            // spots (declared; scene version bumps if this
            // changes).
            let mut lamps: Vec<_> = city
                .streetlights
                .iter()
                .map(|l| {
                    let dx = l.x - pose.car[0];
                    let dz = l.z - pose.car[2];
                    (dx * dx + dz * dz, l)
                })
                .filter(|(d, _)| *d < 90.0 * 90.0)
                .collect();
            lamps.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let fwd = [pose.car_heading.sin(), pose.car_heading.cos()];
            let right = [fwd[1], -fwd[0]];
            let headlight = |side: f32| SpotLight {
                position: [
                    pose.car[0] + right[0] * 0.6 * side + fwd[0] * 2.1,
                    0.8,
                    pose.car[2] + right[1] * 0.6 * side + fwd[1] * 2.1,
                ],
                direction: [fwd[0], -0.12, fwd[1]],
                color: [1.0, 0.95, 0.85],
                intensity: 130.0,
                range: 70.0,
                inner_cone_degrees: 16.0,
                outer_cone_degrees: 30.0,
                cast_shadow: true,
            };
            let lights = SceneLights {
                directional: Some(DirectionalLight {
                    direction: [0.35, 0.8, 0.45],
                    color: [0.45, 0.55, 0.85],
                    intensity: 0.55,
                    cast_shadow: true,
                }),
                points: lamps
                    .iter()
                    .take(64)
                    .map(|(_, l)| PointLight {
                        position: [l.x, 6.3, l.z],
                        color: [1.0, 0.72, 0.42],
                        intensity: 55.0,
                        range: 42.0,
                        cast_shadow: false,
                    })
                    .collect(),
                spots: vec![headlight(-1.0), headlight(1.0)],
                ambient_sky: [0.10, 0.13, 0.24],
                ambient_ground: [0.05, 0.05, 0.08],
                ambient_intensity: 0.85,
                shadow_center: [pose.car[0], 0.0, pose.car[2]],
                shadow_radius: 55.0,
                exposure: 1.15,
                fog_color: [0.030, 0.045, 0.095],
                fog_density: 0.0055,
                wetness: 0.92,
                bloom: 0.55,
                time: 12.3,
                quality: RenderQuality::for_tier(run.tier),
                ground_y: 0.0,
                fog_height_falloff: 0.18,
                clearcoat: 1.0,
                clearcoat_roughness: 0.07,
                frame_index: frame as u64,
                motion_blur_shutter: 0.5,
                planar_enabled: true,
                planar_budget_ms: 1000.0 / refresh,
                volumetric_strength: 1.0,
                adaptive: AdaptiveConfig {
                    enabled: run.adaptive,
                    target_ms: 1000.0 / refresh,
                    drs_enabled: run.adaptive,
                },
                scene_id: "benchmark-g0".into(),
                probe_gi_strength: 1.0,
                ssr_strength: 0.85,
            };
            let sky = Quad {
                x: 0.0,
                y: 0.0,
                w: w as f32,
                h: h as f32,
                color: "#0a1026",
                radius: 0.0,
                z: -1000.0,
                material: sevyn_game_engine::render::Material::NightSky,
                phase: 0.0,
            };
            let t = Instant::now();
            rgba = renderer
                .render_frame(&[sky], &draws, Some(camera), &lights, w, h)
                .expect("render");
            let ms = t.elapsed().as_secs_f32() * 1000.0;
            let scale = renderer.frame_stats().drs_scale;
            capture.push(ms, if run.adaptive { scale } else { 1.0 });
        }
        let stats = capture.stats().expect("capture");
        if run.tier == 1 && !run.adaptive {
            tier1_fps = stats.avg_fps;
        }
        let fs = renderer.frame_stats();
        let result = BenchResult {
            tuple: BenchTuple {
                hardware_fingerprint: hardware_fingerprint(
                    &info.name,
                    &info.device_type,
                    &info.backend,
                ),
                game_id: "sevyn-underground".into(),
                game_version: arg("--game-version", "unknown"),
                engine_version: env!("CARGO_PKG_VERSION").into(),
                driver_version: arg("--driver", "unknown"),
                os_build: arg("--os-build", "unknown"),
                gpu_api_backend: info.backend.to_lowercase(),
                ram_class: arg("--ram-class", "unknown"),
                storage_class: arg("--storage-class", "unknown"),
                resolution: (w, h),
                refresh_hz: refresh,
            },
            run,
            stats,
            per_system_ms: vec![
                ("cpu_submit".into(), fs.cpu_submit_ms_ema),
                ("shadow".into(), fs.cpu_shadow_ms_ema),
                ("scene".into(), fs.cpu_scene_ms_ema),
                ("post".into(), fs.cpu_post_ms_ema),
            ],
            target_fps: refresh,
            device_tier: device_tier_name(&info.device_type, info.software, tier1_fps).into(),
            display_class: arg("--display-class", "internal"),
            software: info.software,
            adapter_name: info.name.clone(),
            device_type: info.device_type.clone(),
            frame_time_source: "render_frame wall incl readback".into(),
            measured_at: measured_at.clone(),
            draw_calls: draw_count,
            triangles: tri_count,
        };
        let line = result.summary_line();
        println!("{line}");
        summaries.push(line);
        std::fs::write(
            format!("{outdir}/g0-{}.json", run.label()),
            result.profile_json(),
        )
        .unwrap();
        if let Ok(png) = encode_png_rgba(w, h, &rgba) {
            std::fs::write(format!("{outdir}/g0-{}-last-frame.png", run.label()), png).unwrap();
        }
    }
    std::fs::write(format!("{outdir}/summary.txt"), summaries.join("\n") + "\n").unwrap();
    println!("wrote {outdir}/g0-{{tier0,tier1,tier2,adaptive}}.json + summary.txt");
}
