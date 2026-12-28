//! v0.15.0 world-protocol proof: parse a RENDER payload with a
//! "world" object, expand it via world::build_world, render
//! through the wgpu PBR path to PNG. llvmpipe/software in
//! sandbox/CI — labeled, not GF65.
//! Usage: cargo run --features wgpu --example render_world_daemon -- <out.png>

use std::collections::HashMap;

use sevyn_game_engine::mesh::mat_instance;
use sevyn_game_engine::png::encode_png_rgba;
use sevyn_game_engine::protocol::parse_frame;
use sevyn_game_engine::wgpu_backend::{MeshDraw, WgpuRenderer};
use sevyn_game_engine::world::build_world;

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "world-daemon.png".into());
    let payload = r#"{"w":960,"h":540,"quads":[],
        "camera3d":{"eye":[0,55,85],"target":[0,0,-70],"fov":62},
        "world":{"v":1,"tier":1,"time":12.3,
          "terrain":{"seed":7,"size":600,"amplitude":42,"center":[0,-80],"chunks":2},
          "water":{"level":0,"size":600,"center":[0,-80],"waves":4},
          "sky":{"timeHours":17.4,"latitude":41.76,"dayOfYear":200,"driveLights":true},
          "vegetation":{"density":0.02,"seed":3,"maxInstances":800,"windSpeed":3},
          "crowd":{"pedestrians":40,"vehicles":12,"seed":5,"area":140,"center":[0,-40]},
          "actors":[
            {"kind":"character","pos":[0,2,-20],"rotY":0.4},
            {"kind":"ragdoll","pos":[3,2,-22],"blend":0.8,"impulse":[60,40,0],"simSeconds":0.6},
            {"kind":"cloth","pos":[-3,4,-24],"width":1.2,"height":1.6,"wind":[3,0,1],"simSeconds":0.8}],
          "streaming":{"cellSize":100,"hlod":true,"virtualGeometry":true,
                       "virtualTexture":true,"gpuVirtual":true}}}"#;
    let mut intern = HashMap::new();
    let frame = parse_frame(payload, &mut intern).expect("parse world frame");
    let world = frame.world.as_ref().expect("world present");
    let build = build_world(world, frame.camera.map(|c| c.eye).unwrap_or([0.0; 3]));
    println!("world stats: {}", build.stats.to_json());
    let renderer = WgpuRenderer::new().expect("wgpu adapter");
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
    let lights = build.sky_lights.clone().unwrap_or_default();
    let (w, h) = (960u32, 540u32);
    let rgba = renderer
        .render_frame(&frame.quads, &draws, frame.camera, &lights, w, h)
        .expect("render");
    std::fs::write(&out, encode_png_rgba(w, h, &rgba).expect("png")).expect("write png");
    println!("{out} {w}x{h} daemon world protocol (llvmpipe software)");
}
