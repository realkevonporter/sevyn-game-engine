//! Render one Sevyn Underground night-city frame to PPM —
//! visual proof of the vehicle/city/paint/neon path through
//! the wgpu backend (llvmpipe in CI/sandbox, honest skip when
//! no adapter exists). Realism pass: wet-road streaks, fog,
//! bloom, headlight glow cones, traffic light, storefront,
//! props, skyline backdrop and rain streaks in the same frame
//! the game renders.
//! Usage: cargo run --features wgpu --example render_underground -- [out.ppm]

use sevyn_game_engine::city::{generate_city, road_line, CITY_SEED};
use sevyn_game_engine::gltf::load_model_embedded;
use sevyn_game_engine::light::{DirectionalLight, PointLight, SceneLights, SpotLight};
use sevyn_game_engine::mesh::{mat_instance_scale3, Camera3d, Model};
use sevyn_game_engine::render::Quad;
use sevyn_game_engine::underground_models::{
    building_authored_height, building_model_name, building_tier_for_height, underground_models,
    SIGN_PALETTE,
};
use sevyn_game_engine::wgpu_backend::{MeshDraw, WgpuRenderer};

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/underground.ppm".to_string());
    let renderer = match WgpuRenderer::new() {
        Ok(r) => r,
        Err(e) => {
            println!("honest skip: no adapter ({e})");
            return;
        }
    };
    println!(
        "adapter: {} {} software={}",
        renderer.info.backend, renderer.info.name, renderer.info.software
    );
    let models: Vec<(String, Model)> = underground_models()
        .into_iter()
        .map(|(name, bytes)| {
            (
                name.to_string(),
                load_model_embedded(name, &bytes).expect("model loads"),
            )
        })
        .collect();
    let get = |name: &str| -> &Model { &models.iter().find(|(n, _)| n == name).unwrap().1 };
    let city = generate_city(CITY_SEED);
    // Camera on the centre boulevard looking north (-z).
    let cam_x = road_line(3) + 4.0;
    let cam_z = road_line(4) - 6.0;
    let camera = Camera3d {
        eye: [cam_x, 4.2, cam_z + 11.0],
        target: [cam_x - 2.0, 2.2, cam_z - 30.0],
        fov_degrees: 66.0,
        near: 0.1,
        far: 400.0,
        prev_eye: None,
        prev_target: None,
    };
    let mut draws: Vec<MeshDraw<'_>> = Vec::new();
    macro_rules! push {
        ($model:expr, $pos:expr, $rot:expr, $scale:expr, $paint:expr, $neon:expr, $cast:expr $(,)?) => {
            draws.push(MeshDraw {
                model: $model,
                cache_key: 0,
                transform: mat_instance_scale3($pos, $rot, 0.0, 0.0, $scale),
                wireframe: false,
                tint: [1.0, 1.0, 1.0, 1.0],
                sort_z: $pos[2],
                cast_shadow: $cast,
                paint: $paint,
                neon: $neon,
                skin_palettes: Vec::new(),
                prev_transform: None,
            })
        };
    }
    push!(
        get("ground.glb"),
        [0.0, 0.0, 0.0],
        0.0,
        [1.0, 1.0, 1.0],
        [1.0; 3],
        [0.0; 3],
        false
    );
    // Roads around the camera + intersections.
    for i in 1..7 {
        push!(
            get("road.glb"),
            [road_line(i), 0.0, road_line(3) + 38.0],
            0.0,
            [1.0; 3],
            [1.0; 3],
            [0.0; 3],
            false
        );
        push!(
            get("road.glb"),
            [road_line(i), 0.0, road_line(4) + 38.0],
            0.0,
            [1.0; 3],
            [1.0; 3],
            [0.0; 3],
            false
        );
        push!(
            get("road.glb"),
            [road_line(3) + 38.0, 0.0, road_line(i)],
            std::f32::consts::FRAC_PI_2,
            [1.0; 3],
            [1.0; 3],
            [0.0; 3],
            false
        );
        push!(
            get("intersection.glb"),
            [road_line(i), 0.01, road_line(4)],
            0.0,
            [1.0; 3],
            [1.0; 3],
            [0.0; 3],
            false
        );
    }
    // Buildings within 240 m of the camera, signs included.
    for b in &city.buildings {
        let dx = b.x - cam_x;
        let dz = b.z - cam_z;
        if dx * dx + dz * dz > 240.0 * 240.0 {
            continue;
        }
        let tier = building_tier_for_height(b.height);
        push!(
            get(&building_model_name(b.variant, tier)),
            [b.x, 0.0, b.z],
            // Alternate 180-degree facing so fire escapes /
            // balconies / sign boxes vary along the street.
            if (b.x + b.z) as i32 % 2 == 0 {
                0.0
            } else {
                std::f32::consts::PI
            },
            [
                b.w / 24.0,
                b.height / building_authored_height(tier),
                b.d / 24.0,
            ],
            [1.0; 3],
            [0.0; 3],
            false,
        );
        // Primary + second wall sign (v0.27.0 sign2).
        for (variant, wall) in [(b.sign, b.sign_wall), (b.sign2, b.sign_wall2)] {
            if variant < 0 {
                continue;
            }
            let (sx, sz, rot) = match wall {
                0 => (b.x, b.z - b.d / 2.0 - 0.15, std::f32::consts::PI),
                1 => (b.x, b.z + b.d / 2.0 + 0.15, 0.0),
                2 => (b.x - b.w / 2.0 - 0.15, b.z, -std::f32::consts::FRAC_PI_2),
                _ => (b.x + b.w / 2.0 + 0.15, b.z, std::f32::consts::FRAC_PI_2),
            };
            push!(
                get(&format!("sign-{}.glb", variant)),
                [sx, (b.height * 0.45).min(16.0), sz],
                rot,
                [1.0; 3],
                [1.0; 3],
                [0.0; 3],
                false,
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
            get("streetlight.glb"),
            [lamp.x, 0.0, lamp.z],
            lamp.heading,
            [1.0; 3],
            [1.0; 3],
            [0.0; 3],
            false
        );
    }
    // Player car: red paint, cyan neon, wheels, GT wing.
    let car_pos = [cam_x, 0.42, cam_z];
    push!(
        get("car-coupe.glb"),
        car_pos,
        std::f32::consts::PI,
        [1.0; 3],
        [0.85, 0.08, 0.12],
        [0.1, 0.9, 1.0],
        true
    );
    push!(
        get("spoiler-0.glb"),
        [cam_x, 1.15, cam_z + 2.0],
        std::f32::consts::PI,
        [1.0; 3],
        [0.85, 0.08, 0.12],
        [0.0; 3],
        true
    );
    for (dx, dz) in [
        (-0.82, -1.325),
        (0.82, -1.325),
        (-0.82, 1.325),
        (0.82, 1.325),
    ] {
        push!(
            get("wheel-0.glb"),
            [cam_x + dx, 0.34, cam_z + dz],
            0.0,
            [1.0; 3],
            [0.9, 0.75, 0.2],
            [0.0; 3],
            true
        );
    }
    // Checkpoint arch ahead.
    push!(
        get("arch.glb"),
        [road_line(3), 0.0, cam_z - 46.0],
        0.0,
        [1.0; 3],
        [1.0; 3],
        [0.2, 1.0, 0.55],
        false
    );
    // Realism props: traffic light + storefront + street props
    // along the boulevard, skyline backdrop ring.
    push!(
        get("skyline.glb"),
        [cam_x, 0.0, cam_z - 40.0],
        0.0,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    push!(
        get("traffic-light.glb"),
        [road_line(3) + 8.6, 0.0, cam_z - 34.0],
        std::f32::consts::PI,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    push!(
        get("storefront.glb"),
        [road_line(3) + 17.5, 0.0, cam_z - 22.0],
        -std::f32::consts::FRAC_PI_2,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    push!(
        get("storefront.glb"),
        [road_line(3) - 17.5, 0.0, cam_z - 38.0],
        std::f32::consts::FRAC_PI_2,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    push!(
        get("bench.glb"),
        [cam_x + 6.4, 0.15, cam_z - 14.0],
        -std::f32::consts::FRAC_PI_2,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    push!(
        get("planter.glb"),
        [cam_x + 6.4, 0.15, cam_z - 19.0],
        0.0,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    push!(
        get("hydrant.glb"),
        [cam_x - 6.2, 0.15, cam_z - 11.0],
        0.0,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    push!(
        get("bus-stop.glb"),
        [cam_x - 7.2, 0.15, cam_z - 26.0],
        std::f32::consts::FRAC_PI_2,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    push!(
        get("dumpster.glb"),
        [cam_x + 7.6, 0.0, cam_z - 30.0],
        0.4,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    push!(
        get("billboard.glb"),
        [road_line(3) - 20.0, 0.0, cam_z - 58.0],
        0.35,
        [1.0; 3],
        [1.0; 3],
        [0.0; 3],
        false
    );
    // Rival car ahead-left with headlight beams; player beams too.
    let rival_pos = [cam_x - 3.4, 0.42, cam_z - 17.0];
    push!(
        get("car-sedan.glb"),
        rival_pos,
        std::f32::consts::PI,
        [1.0; 3],
        [0.10, 0.35, 0.95],
        [1.0, 0.25, 0.85],
        true
    );
    for (dx, dz) in [
        (-0.82, -1.325),
        (0.82, -1.325),
        (-0.82, 1.325),
        (0.82, 1.325),
    ] {
        push!(
            get("wheel-1.glb"),
            [rival_pos[0] + dx, 0.34, rival_pos[2] + dz],
            0.0,
            [1.0; 3],
            [0.75, 0.78, 0.82],
            [0.0; 3],
            true
        );
    }
    // Glow cones: mesh rotY is heading; cone opens +Z local, so
    // heading PI points it -Z (direction of travel here).
    for sx in [-0.58f32, 0.58] {
        push!(
            get("glow-cone.glb"),
            [cam_x + sx, 0.68, cam_z - 2.25],
            std::f32::consts::PI,
            [1.0; 3],
            [1.0; 3],
            [0.0; 3],
            false
        );
        push!(
            get("glow-cone.glb"),
            [rival_pos[0] + sx, 0.68, rival_pos[2] - 2.25],
            std::f32::consts::PI,
            [0.8, 0.8, 0.8],
            [1.0; 3],
            [0.0; 3],
            false
        );
    }

    // Point rig (v0.27.0, matches the live sender): neon sign
    // wash lights (range 12-20 m, colour from the sign palette)
    // + nearest streetlights, combined and ordered hero-first
    // (nearest the player car first) so the volumetric/planar/
    // legacy first-12 uniform cap keeps the lights that matter.
    let hero = [cam_x, cam_z];
    let dist2 = |x: f32, z: f32| (x - hero[0]).powi(2) + (z - hero[1]).powi(2);
    let mut neon_points: Vec<(f32, PointLight)> = Vec::new();
    for b in &city.buildings {
        for (variant, wall) in [(b.sign, b.sign_wall), (b.sign2, b.sign_wall2)] {
            if variant < 0 {
                continue;
            }
            // Just off the sign face, toward the road.
            let (sx, sz) = match wall {
                0 => (b.x, b.z - b.d / 2.0 - 2.5),
                1 => (b.x, b.z + b.d / 2.0 + 2.5),
                2 => (b.x - b.w / 2.0 - 2.5, b.z),
                _ => (b.x + b.w / 2.0 + 2.5, b.z),
            };
            let d2 = dist2(sx, sz);
            if d2 > 70.0 * 70.0 {
                continue;
            }
            let c = SIGN_PALETTE[variant as usize].1;
            neon_points.push((
                d2,
                PointLight {
                    position: [sx, 7.0, sz],
                    color: [
                        c[0] as f32 / 255.0,
                        c[1] as f32 / 255.0,
                        c[2] as f32 / 255.0,
                    ],
                    intensity: 38.0,
                    range: 16.0, // staggered 12/16/20 below
                    cast_shadow: false,
                },
            ));
        }
    }
    neon_points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    neon_points.truncate(6);
    for (i, (_, p)) in neon_points.iter_mut().enumerate() {
        p.range = 12.0 + (i % 3) as f32 * 4.0; // 12 / 16 / 20 m
    }
    let mut street_points: Vec<(f32, PointLight)> = city
        .streetlights
        .iter()
        .map(|l| {
            (
                dist2(l.x, l.z),
                PointLight {
                    position: [l.x, 6.3, l.z],
                    color: [1.0, 0.72, 0.42],
                    intensity: 55.0,
                    range: 42.0,
                    cast_shadow: false,
                },
            )
        })
        .filter(|(d2, _)| *d2 < 80.0 * 80.0)
        .collect();
    street_points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    street_points.truncate(6);
    let mut point_rig: Vec<(f32, PointLight)> =
        neon_points.into_iter().chain(street_points).collect();
    point_rig.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let points: Vec<PointLight> = point_rig.into_iter().take(12).map(|(_, p)| p).collect();

    let mut lights = SceneLights {
        directional: Some(DirectionalLight {
            direction: [0.35, 0.8, 0.45],
            color: [0.45, 0.55, 0.85],
            intensity: 0.65,
            cast_shadow: true,
        }),
        points,
        spots: vec![
            SpotLight {
                position: [cam_x - 0.6, 0.8, cam_z - 2.1],
                direction: [0.0, -0.12, -1.0],
                color: [1.0, 0.95, 0.85],
                intensity: 130.0,
                range: 70.0,
                inner_cone_degrees: 16.0,
                outer_cone_degrees: 30.0,
                // Headlights cast real spot shadows (tier 1 = 2 maps).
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
                // Headlights cast real spot shadows (tier 1 = 2 maps).
                cast_shadow: true,
            },
        ],
        ambient_sky: [0.13, 0.17, 0.30],
        ambient_ground: [0.07, 0.07, 0.10],
        ambient_intensity: 1.05,
        shadow_center: [cam_x, 0.0, cam_z - 10.0],
        shadow_radius: 55.0,
        exposure: 1.3,
        fog_color: [0.045, 0.065, 0.13],
        fog_density: 0.0055,
        wetness: 0.92,
        bloom: 0.7,
        time: 12.3,
        quality: sevyn_game_engine::light::RenderQuality::for_tier(1),
        ground_y: 0.0,
        fog_height_falloff: 0.18,
        clearcoat: 1.0,
        clearcoat_roughness: 0.04,
        frame_index: 1,
        // 12-realism: tier-1 quality already enables SSAO /
        // motion blur / planar / volumetric; wetness + fog
        // above gate planar + volumetrics on. Still frame:
        // prev transforms are static, so velocity is zero and
        // the shot stays sharp (motion blur proof is the GPU
        // test, not this still).
        motion_blur_shutter: 0.5,
        planar_enabled: true,
        planar_budget_ms: 33.3,
        volumetric_strength: 1.0,
        // Screenshot = frame 1 at the sender ceiling:
        // adaptive quality OFF here so the shot is
        // comparable across machines/runs. On llvmpipe the
        // live daemon seeds tier0 scales (Cpu adapter) and
        // steps down further under sustained load — that is
        // the adaptive path, not this still. Hero car/wheels
        // are the slice-D models under their original names
        // (car-coupe.glb 11,292 tris, wheel-0.glb ~4.1k);
        // -lod1/-lod2 variants exist for traffic/distance.
        adaptive: sevyn_game_engine::light::AdaptiveConfig {
            enabled: false,
            target_ms: 33.3,
            drs_enabled: false,
        },
        scene_id: "underground-night-city".to_string(),
        probe_gi_strength: 1.0,
        ssr_strength: 0.85,
    };
    // Night sky quad behind everything.
    let sky = Quad {
        x: 0.0,
        y: 0.0,
        w: 960.0,
        h: 540.0,
        color: "#0a1026",
        radius: 0.0,
        z: -1000.0,
        material: sevyn_game_engine::render::Material::NightSky,
        phase: 0.0,
    };
    // Rain streaks: thin screen-space quads (the game projects
    // its 3D rain the same way), deterministic for the shot.
    let mut quads = vec![sky];
    let mut seed = 0x9a17u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 9) as f32 / 8388608.0
    };
    for i in 0..260 {
        let (x, y) = (next() * 960.0, next() * 540.0);
        // Wave 6 depth layers, mirroring game.ts rainQuads.
        let near = i % 4 == 0;
        let len = if near {
            18.0 + next() * 20.0
        } else {
            8.0 + next() * 9.0
        };
        quads.push(Quad {
            x,
            y,
            w: if near { 1.6 } else { 0.9 },
            h: len,
            color: if near { "#bcd8f09e" } else { "#8fb2d452" },
            radius: 0.5,
            z: 900.0,
            material: sevyn_game_engine::render::Material::Particle,
            phase: 0.85,
        });
    }
    // Wave 6 splash rings (mirrors game.ts splashQuads):
    // expanding flat ellipses low in frame.
    for _ in 0..90 {
        let (sx, sy) = (next(), next());
        let depth = 0.58 + sy * 0.40;
        let w = (7.0 + sx * 13.0) * (0.6 + depth * 0.7);
        quads.push(Quad {
            x: sx * 960.0 - w / 2.0,
            y: depth * 540.0,
            w,
            h: (w * 0.22).max(1.6),
            color: "#c8dff266",
            radius: (w * 0.22).max(1.6) / 2.0,
            z: 895.0,
            material: sevyn_game_engine::render::Material::Particle,
            phase: 0.7,
        });
    }
    // Optional second arg: accumulate N frames so TAA
    // history converges (default 1 = seed frame, unjittered).
    let frames: u64 = std::env::args()
        .nth(2)
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1);
    let mut rgba = Vec::new();
    for frame in 0..frames {
        lights.frame_index = frame;
        rgba = renderer
            .render_frame(&quads, &draws, Some(camera), &lights, 960, 540)
            .expect("frame renders");
    }
    let lit_px = rgba
        .chunks_exact(4)
        .filter(|p| p[0] as u32 + p[1] as u32 + p[2] as u32 > 90)
        .count();
    let red_px = rgba
        .chunks_exact(4)
        .filter(|p| {
            p[0] > 110 && (p[0] as u32) > p[1] as u32 * 2 && (p[0] as u32) > p[2] as u32 * 2
        })
        .count();
    let cyan_px = rgba
        .chunks_exact(4)
        .filter(|p| p[2] > 110 && p[1] > 90 && p[0] < 90)
        .count();
    let mut ppm = format!("P6\n960 540\n255\n").into_bytes();
    for p in rgba.chunks_exact(4) {
        ppm.extend_from_slice(&p[0..3]);
    }
    std::fs::write(&out, &ppm).expect("write ppm");
    println!(
        "wrote {out}: {} draws, lit_px={lit_px} red_px={red_px} cyan_px={cyan_px}",
        draws.len()
    );
    let stats = renderer.frame_stats();
    println!(
        "effective_quality={:?} adaptive_enabled={} seed_tier={:?} (ceiling frame, llvmpipe labeled)",
        stats.effective_quality, stats.adaptive_enabled, stats.adaptive_seed_tier
    );
    println!(
        "taa_active={} taa_history_valid={} taa_frames_since_reset={} drs_scale={:.3}",
        stats.taa_active, stats.taa_history_valid, stats.taa_frames_since_reset, stats.drs_scale
    );
}
