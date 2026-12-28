//! v0.20.0 Underground-polish proof (vehicle actors, night sky, flat-seated trees, headlight spots, wet/bloom): RENDER payload with vehicle
//! world actors (synced pose + throttle re-sim + steered),
//! expanded via world::build_world, rendered through the
//! wgpu PBR path to PNG. llvmpipe/software in sandbox/CI —
//! labeled, not GF65.
//! Usage: cargo run --features wgpu --example render_vehicle_actor -- <out.png>

use std::collections::HashMap;

use sevyn_game_engine::mesh::mat_instance;
use sevyn_game_engine::png::encode_png_rgba;
use sevyn_game_engine::protocol::parse_frame;
use sevyn_game_engine::wgpu_backend::{MeshDraw, WgpuRenderer};
use sevyn_game_engine::world::build_world;

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "vehicle-actor.png".into());
    let payload = r#"{"w":960,"h":540,"quads":[],
        "camera3d":{"eye":[11,5,13],"target":[0,1,-4],"fov":58},
        "world":{"v":1,"tier":2,"time":4.0,
          "terrain":{"seed":7,"size":300,"amplitude":0,"center":[0,-40],"chunks":2},
          "vegetation":{"density":0.004,"seed":3,"maxInstances":300,"groundY":0,"center":[0,-40],"size":220},
          "sky":{"timeHours":19.4,"latitude":41.76,"dayOfYear":200,"driveLights":true},
          "actors":[
            {"id":"player","seq":10,"kind":"vehicle","pos":[-4,0,-2],"heading":0.35,
             "vel":[2,0,6],"color":[0.15,0.35,0.95],"steerAngle":0.25,"wheelSpin":1.2,
             "pitch":0.02,"roll":-0.03,"simSeconds":0},
            {"id":"traffic-1","seq":10,"kind":"vehicle","pos":[4,0,-14],"heading":3.0,
             "vel":[-1,0,-8],"color":[0.9,0.25,0.2],"simSeconds":0},
            {"id":"traffic-2","seq":10,"kind":"vehicle","pos":[1,0,4],"heading":-0.2,
             "color":[0.95,0.75,0.15],"throttle":1,"steer":0.4,"simSeconds":0.8},
            {"kind":"character","pos":[-8,0,-8]},
            {"kind":"ragdoll","pos":[8,0,-6],"blend":0.8,"impulse":[60,40,0],"simSeconds":0.6}],
          "streaming":{"cellSize":100}}}"#;
    let mut intern = HashMap::new();
    let frame = parse_frame(payload, &mut intern).expect("parse vehicle frame");
    let world = frame.world.as_ref().expect("world present");
    let build = build_world(world, frame.camera.map(|c| c.eye).unwrap_or([0.0; 3]));
    println!("world stats: {}", build.stats.to_json());
    assert_eq!(build.stats.actors_vehicle, 3);
    let renderer = match WgpuRenderer::new() {
        Ok(r) => r,
        Err(e) => {
            println!("honest skip: no adapter ({e})");
            return;
        }
    };
    eprintln!(
        "adapter {} {} software={} (llvmpipe = software, labeled)",
        renderer.info.backend, renderer.info.name, renderer.info.software
    );
    let draws: Vec<MeshDraw> = build
        .draws
        .iter()
        .map(|wd| MeshDraw {
            model: &wd.model,
            cache_key: wd.cache_key,
            transform: mat_instance([0.0, 0.0, 0.0], 0.0, 0.0, 1.0),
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
    let mut lights = build.sky_lights.clone().unwrap_or_default();
    // Underground-like night rig: wet road, bloom, and a
    // headlight spot pair on the player car (near-field cap
    // + smoothstep cone keep the pool from blowing out).
    lights.wetness = 0.85;
    lights.ambient_intensity = lights.ambient_intensity.max(0.35);
    lights.bloom = 0.55;
    lights.adaptive.enabled = false;
    for side in [-0.6f32, 0.6] {
        lights.spots.push(sevyn_game_engine::light::SpotLight {
            position: [-4.0 + side, 0.7, 0.2],
            direction: [0.34, -0.12, 0.93],
            color: [1.0, 0.95, 0.85],
            intensity: 60.0,
            range: 45.0,
            inner_cone_degrees: 14.0,
            outer_cone_degrees: 28.0,
            cast_shadow: false,
        });
    }
    let (w, h) = (960u32, 540u32);
    let rgba = renderer
        .render_frame(&frame.quads, &draws, frame.camera, &lights, w, h)
        .expect("render");
    std::fs::write(&out, encode_png_rgba(w, h, &rgba).expect("png")).expect("write png");
    let lit_px = rgba
        .chunks_exact(4)
        .filter(|px| px[0] as u32 + px[1] as u32 + px[2] as u32 > 60)
        .count();
    println!("{out} {w}x{h} vehicle actors lit_px={lit_px} (llvmpipe software)");
}
