//! v0.21.0 profile: Underground night-city + Hero world-arena
//! payloads through the daemon frame path (parse/expansion +
//! wgpu render + SHM readback) on llvmpipe. Labeled software;
//! llvmpipe ms != GF65 ms — relative cost + adaptive behavior
//! is the signal. Usage:
//!   cargo run --release --features wgpu --example profile_both -- [frames] [outdir]

use std::collections::HashMap;
use std::time::Instant;

use sevyn_game_engine::city::{generate_city, road_line, CITY_SEED};
use sevyn_game_engine::gltf::load_model_embedded;
use sevyn_game_engine::light::{
    AdaptiveConfig, DirectionalLight, PointLight, RenderQuality, SceneLights, SpotLight,
};
use sevyn_game_engine::mesh::{mat_instance, mat_instance_scale3, Camera3d, Model};
use sevyn_game_engine::png::encode_png_rgba;
use sevyn_game_engine::protocol::parse_frame;
use sevyn_game_engine::render::Quad;
use sevyn_game_engine::underground_models::{
    building_authored_height, building_model_name, building_tier_for_height, underground_models,
};
use sevyn_game_engine::wgpu_backend::{MeshDraw, WgpuRenderer};
use sevyn_game_engine::world::{build_world_session, WorldSession};

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        0.0
    } else {
        v[v.len() / 2]
    }
}
fn key_for(name: &str) -> u64 {
    // Daemon file-model keys are nonzero; mirror that.
    let mut h = 0xcbf29ce484222325u64;
    for b in name.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h | 1
}

fn main() {
    let frames: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let outdir = std::env::args().nth(2).unwrap_or_else(|| "/tmp".into());
    std::fs::create_dir_all(&outdir).unwrap();
    let (w, h) = (1280u32, 720u32);

    // ---------- Underground ----------
    {
        let renderer = WgpuRenderer::new().expect("adapter");
        eprintln!(
            "adapter {} {} software={}",
            renderer.info.backend, renderer.info.name, renderer.info.software
        );
        let models: Vec<(String, Model)> = underground_models()
            .into_iter()
            .map(|(n, b)| (n.to_string(), load_model_embedded(n, &b).expect("model")))
            .collect();
        let get = |name: &str| -> &Model { &models.iter().find(|(n, _)| n == name).unwrap().1 };
        let city = generate_city(CITY_SEED);
        let cam_x = road_line(3) + 4.0;
        let cam_z0 = road_line(4) - 6.0;
        let mut times = Vec::new();
        let mut rgba = Vec::new();
        let mut draw_count = 0usize;
        let mut tri_count = 0usize;
        for frame in 0..frames {
            let cam_z = cam_z0 - frame as f32 * 1.2; // driving north
            let camera = Camera3d {
                eye: [cam_x, 4.2, cam_z + 11.0],
                target: [cam_x - 2.0, 2.2, cam_z - 30.0],
                fov_degrees: 66.0,
                near: 0.1,
                far: 400.0,
                prev_eye: None,
                prev_target: None,
            };
            let mut draws: Vec<MeshDraw> = Vec::new();
            macro_rules! push {
                ($name:expr, $pos:expr, $rot:expr, $scale:expr, $paint:expr, $neon:expr, $cast:expr) => {{
                    let name: String = $name.into();
                    let model = get(&name);
                    tri_count += model.triangle_count();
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
            tri_count = 0;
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
                let dx = b.x - cam_x;
                let dz = b.z - cam_z;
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
                let dx = lamp.x - cam_x;
                let dz = lamp.z - cam_z;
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
                [cam_x, 0.42, cam_z],
                std::f32::consts::PI,
                [1.0; 3],
                [0.85, 0.08, 0.12],
                [0.1, 0.9, 1.0],
                true
            );
            push!(
                "skyline.glb",
                [cam_x, 0.0, cam_z - 40.0],
                0.0,
                [1.0; 3],
                [1.0; 3],
                [0.0; 3],
                false
            );
            draw_count = draws.len();
            let mut lights = SceneLights {
                directional: Some(DirectionalLight {
                    direction: [0.35, 0.8, 0.45],
                    color: [0.45, 0.55, 0.85],
                    intensity: 0.55,
                    cast_shadow: true,
                }),
                points: city
                    .streetlights
                    .iter()
                    .filter(|l| (l.x - cam_x).abs() < 60.0 && (l.z - cam_z).abs() < 80.0)
                    .take(6)
                    .map(|l| PointLight {
                        position: [l.x, 6.3, l.z],
                        color: [1.0, 0.72, 0.42],
                        intensity: 55.0,
                        range: 42.0,
                        cast_shadow: false,
                    })
                    .collect(),
                spots: vec![
                    SpotLight {
                        position: [cam_x - 0.6, 0.8, cam_z - 2.1],
                        direction: [0.0, -0.12, -1.0],
                        color: [1.0, 0.95, 0.85],
                        intensity: 130.0,
                        range: 70.0,
                        inner_cone_degrees: 16.0,
                        outer_cone_degrees: 30.0,
                        cast_shadow: true,
                    },
                    SpotLight {
                        position: [cam_x + 0.6, 0.8, cam_z - 2.1],
                        direction: [0.0, -0.12, -1.0],
                        color: [1.0, 0.95, 0.85],
                        intensity: 130.0,
                        range: 70.0,
                        inner_cone_degrees: 16.0,
                        outer_cone_degrees: 30.0,
                        cast_shadow: true,
                    },
                ],
                ambient_sky: [0.10, 0.13, 0.24],
                ambient_ground: [0.05, 0.05, 0.08],
                ambient_intensity: 0.85,
                shadow_center: [cam_x, 0.0, cam_z - 10.0],
                shadow_radius: 55.0,
                exposure: 1.15,
                fog_color: [0.030, 0.045, 0.095],
                fog_density: 0.0055,
                wetness: 0.92,
                bloom: 0.55,
                time: 12.3,
                quality: RenderQuality::for_tier(1),
                ground_y: 0.0,
                fog_height_falloff: 0.18,
                clearcoat: 1.0,
                clearcoat_roughness: 0.04,
                frame_index: frame as u64,
                motion_blur_shutter: 0.5,
                planar_enabled: true,
                planar_budget_ms: 16.7,
                volumetric_strength: 1.0,
                // Underground: explicit adaptive, refresh target.
                adaptive: AdaptiveConfig {
                    enabled: true,
                    target_ms: 16.7,
                    drs_enabled: true,
                },
                scene_id: "underground".into(),
                probe_gi_strength: 1.0,
                ssr_strength: 0.85,
            };
            lights.frame_index = frame as u64;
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
            times.push(t.elapsed().as_secs_f32() * 1000.0);
        }
        let s = renderer.frame_stats();
        println!("UNDERGROUND draws={draw_count} tris={tri_count} frames={frames} median_ms={:.1} last5_median_ms={:.1} first_ms={:.1}",
            median(times.clone()), median(times[times.len().saturating_sub(5)..].to_vec()), times[0]);
        println!("  adaptive ema={:?} target={} seed={:?} steps_down={} last={:?} drs={:.3} saturated={} eff={:?}",
            s.adaptive_ema_ms, s.adaptive_target_ms, s.adaptive_seed_tier, s.adaptive_steps_down, s.adaptive_last_step, s.drs_scale, s.drs_saturated_low, s.effective_quality);
        println!(
            "  draws_submitted={} draws_culled={} submeshes={}",
            s.draws_submitted, s.draws_culled, s.submeshes_submitted
        );
        println!("  cpu_submit_ema={:.1} shadow={:.1} scene={:.1} post={:.1} pool_hits={} pool_misses={}",
            s.cpu_submit_ms_ema, s.cpu_shadow_ms_ema, s.cpu_scene_ms_ema, s.cpu_post_ms_ema,
            renderer.target_pool_hits.load(std::sync::atomic::Ordering::Relaxed),
            renderer.target_pool_misses.load(std::sync::atomic::Ordering::Relaxed));
        std::fs::write(
            format!("{outdir}/underground-llvmpipe.png"),
            encode_png_rgba(w, h, &rgba).unwrap(),
        )
        .unwrap();
    }

    // ---------- Hero ----------
    {
        let renderer = WgpuRenderer::new().expect("adapter");
        let mut session = WorldSession::default();
        let mut intern = HashMap::new();
        let mut parse_ms = Vec::new();
        let mut expand_ms = Vec::new();
        let mut render_ms = Vec::new();
        let mut rgba = Vec::new();
        let mut last_stats = String::new();
        let mut draw_count = 0usize;
        for frame in 0..frames {
            let payload = format!(
                r#"{{"w":{w},"h":{h},"quads":[],
                "camera3d":{{"eye":[0,55,85],"target":[0,0,-70],"fov":62}},
                "world":{{"v":1,"tier":1,"time":{},
                  "terrain":{{"seed":7,"size":600,"amplitude":42,"center":[0,-80],"chunks":2}},
                  "water":{{"level":0,"size":600,"center":[0,-80],"waves":4}},
                  "sky":{{"timeHours":17.4,"latitude":41.76,"dayOfYear":200,"driveLights":true}},
                  "vegetation":{{"density":0.02,"seed":3,"maxInstances":800,"windSpeed":3}},
                  "crowd":{{"pedestrians":40,"vehicles":12,"seed":5,"area":140,"center":[0,-40]}},
                  "actors":[
                    {{"kind":"character","pos":[0,2,-20],"rotY":0.4}},
                    {{"kind":"ragdoll","pos":[3,2,-22],"blend":0.8,"impulse":[60,40,0],"simSeconds":0.6}},
                    {{"kind":"cloth","pos":[-3,4,-24],"width":1.2,"height":1.6,"wind":[3,0,1],"simSeconds":0.8}}],
                  "streaming":{{"cellSize":100,"hlod":true,"virtualGeometry":true,"virtualTexture":true,"gpuVirtual":true}}}}}}"#,
                12.3 + frame as f32 * 0.016
            );
            let t = Instant::now();
            let fr = parse_frame(&payload, &mut intern).expect("parse");
            parse_ms.push(t.elapsed().as_secs_f32() * 1000.0);
            let world = fr.world.as_ref().unwrap();
            let t = Instant::now();
            let build = build_world_session(
                world,
                fr.camera.map(|c| c.eye).unwrap_or([0.0; 3]),
                Some(&mut session),
            );
            expand_ms.push(t.elapsed().as_secs_f32() * 1000.0);
            last_stats = build.stats.to_json();
            draw_count = build.draws.len();
            let draws: Vec<MeshDraw> = build
                .draws
                .iter()
                .map(|wd| MeshDraw {
                    model: &wd.model,
                    cache_key: wd.cache_key,
                    transform: mat_instance([0.0; 3], 0.0, 0.0, 1.0),
                    wireframe: false,
                    tint: [1.0; 4],
                    sort_z: wd.sort_z,
                    cast_shadow: wd.cast_shadow,
                    paint: wd.paint,
                    neon: [0.0; 3],
                    skin_palettes: Vec::new(),
                    prev_transform: None,
                })
                .collect();
            // Hero sends lights with no quality/adaptive fields:
            // daemon defaults tier1 ceiling, adaptive on, 33.3ms.
            let mut lights = build.sky_lights.clone().unwrap_or_default();
            lights.scene_id = "hero".into();
            lights.frame_index = frame as u64;
            let t = Instant::now();
            rgba = renderer
                .render_frame(&fr.quads, &draws, fr.camera, &lights, w, h)
                .expect("render");
            render_ms.push(t.elapsed().as_secs_f32() * 1000.0);
        }
        let s = renderer.frame_stats();
        let total: Vec<f32> = parse_ms
            .iter()
            .zip(&expand_ms)
            .zip(&render_ms)
            .map(|((a, b), c)| a + b + c)
            .collect();
        println!("HERO draws={draw_count} frames={frames} median_total_ms={:.1} parse={:.2} expand={:.1} render={:.1} last5_total={:.1}",
            median(total.clone()), median(parse_ms), median(expand_ms), median(render_ms),
            median(total[total.len().saturating_sub(5)..].to_vec()));
        println!("  adaptive ema={:?} target={} seed={:?} steps_down={} last={:?} drs={:.3} saturated={} eff={:?}",
            s.adaptive_ema_ms, s.adaptive_target_ms, s.adaptive_seed_tier, s.adaptive_steps_down, s.adaptive_last_step, s.drs_scale, s.drs_saturated_low, s.effective_quality);
        println!("  world {}", last_stats);
        std::fs::write(
            format!("{outdir}/hero-llvmpipe.png"),
            encode_png_rgba(w, h, &rgba).unwrap(),
        )
        .unwrap();
    }
}
