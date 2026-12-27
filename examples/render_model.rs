//! Render a glTF model with the wgpu textured-mesh path to a
//! PPM (slice 4 verification: llvmpipe in CI/sandbox, real GPU
//! on device). Usage:
//!   cargo run --features wgpu --example render_model -- \
//!     [model.glb] [out.ppm] [yaw-radians]

use sevyn_game_engine::mesh::{mat_instance, orbit_eye, Camera3d};
use sevyn_game_engine::wgpu_backend::{MeshDraw, WgpuRenderer};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "assets/coin.glb".into());
    let out_path = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "/tmp/model.ppm".into());
    let yaw: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.6);

    let bytes = std::fs::read(&model_path).expect("read model");
    let base = std::path::Path::new(&model_path)
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_default();
    let model = sevyn_game_engine::gltf::load_model(&model_path, &bytes, &|uri| {
        std::fs::read(base.join(uri)).map_err(|e| e.to_string())
    })
    .expect("load model");
    println!(
        "model {}: {} tris, {} meshes, warnings {:?}",
        model.name,
        model.triangle_count(),
        model.meshes.len(),
        model.warnings
    );
    let renderer = match WgpuRenderer::new() {
        Ok(r) => r,
        Err(e) => {
            println!("no wgpu adapter: {e} (honest skip)");
            return;
        }
    };
    println!(
        "adapter: {} {} {} software={}",
        renderer.info.backend,
        renderer.info.name,
        renderer.info.device_type,
        renderer.info.software
    );
    let center = model.bounds.center();
    let dist = model.bounds.radius() * 3.2;
    let camera = Camera3d {
        eye: orbit_eye(center, yaw, 0.35, dist),
        target: center,
        fov_degrees: 50.0,
        near: 0.01,
        far: dist * 10.0,
        prev_eye: None,
        prev_target: None,
    };
    let draws = vec![MeshDraw {
        model: &model,
        cache_key: 0,
        transform: mat_instance([0.0, 0.0, 0.0], 0.0, 0.0, 1.0),
        wireframe: false,
        tint: [1.0, 1.0, 1.0, 1.0],
        sort_z: 0.0,
        cast_shadow: true,
        paint: [1.0, 1.0, 1.0],
        neon: [0.0, 0.0, 0.0],
        skin_palettes: Vec::new(),
        prev_transform: None,
    }];
    let (w, h) = (480u32, 360u32);
    let rgba = renderer
        .render_frame(
            &[],
            &draws,
            Some(camera),
            &sevyn_game_engine::light::SceneLights::default(),
            w,
            h,
        )
        .expect("render");
    let checksum: u64 = rgba.iter().map(|b| *b as u64).sum();
    let gold = rgba
        .chunks_exact(4)
        .filter(|p| p[0] > 140 && p[1] > 90 && p[2] < 170)
        .count();
    println!("frame {w}x{h} checksum={checksum} goldish_px={gold}");
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    for px in rgba.chunks_exact(4) {
        ppm.extend_from_slice(&px[0..3]);
    }
    std::fs::write(&out_path, ppm).expect("write ppm");
    println!("wrote {out_path}");
}
