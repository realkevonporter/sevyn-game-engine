//! Increment-2 showcase render (v0.12.0): clustered forward
//! lighting with 128 point lights + shadow-atlas spots,
//! probe GI and SSR over a smooth street. Software adapter
//! (llvmpipe) output is labeled as such — this is a
//! correctness/look proof, not a GF65 perf claim.
//! Usage: cargo run --features wgpu --example render_clustered -- <out.ppm>

use sevyn_game_engine::light::{PointLight, RenderQuality, SceneLights, SpotLight};
use sevyn_game_engine::mesh::{mat_identity, mat_instance, Bounds, Camera3d, DrawMesh, MeshVertex, Model};
use sevyn_game_engine::wgpu_backend::{MeshDraw, WgpuRenderer};

fn mesh(
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    base_color: [f32; 4],
    roughness: f32,
    emissive: [f32; 3],
) -> DrawMesh {
    DrawMesh {
        name: "inc2".into(),
        vertices,
        indices,
        base_color,
        texture: None,
        double_sided: true,
        material_name: "inc2".into(),
        metallic: 0.0,
        roughness,
        metallic_roughness_texture: None,
        normal_texture: None,
        normal_scale: 1.0,
        emissive,
        emissive_texture: None,
        paint_slot: 0,
        alpha_mode: sevyn_game_engine::mesh::AlphaMode::Opaque,
        alpha_cutoff: 0.5,
        joints: Vec::new(),
        joint_weights: Vec::new(),
        skin: None,
        morph_targets: Vec::new(),
        node: 0,
        dynamic: false,
    }
}

fn model(meshes: Vec<DrawMesh>) -> Model {
    Model {
        name: "inc2".into(),
        meshes,
        bounds: Bounds::empty(),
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

fn cube(size: f32, color: [f32; 4], roughness: f32) -> Model {
    let s = size / 2.0;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]]),
        ([0.0, 0.0, -1.0], [[s, -s, -s], [-s, -s, -s], [-s, s, -s], [s, s, -s]]),
        ([1.0, 0.0, 0.0], [[s, -s, s], [s, -s, -s], [s, s, -s], [s, s, s]]),
        ([-1.0, 0.0, 0.0], [[-s, -s, -s], [-s, -s, s], [-s, s, s], [-s, s, -s]]),
        ([0.0, 1.0, 0.0], [[-s, s, s], [s, s, s], [s, s, -s], [-s, s, -s]]),
        ([0.0, -1.0, 0.0], [[-s, -s, -s], [s, -s, -s], [s, -s, s], [-s, -s, s]]),
    ];
    let mut verts = Vec::new();
    let mut idx = Vec::new();
    for (normal, corners) in faces {
        let base = verts.len() as u32;
        for pos in corners {
            verts.push(MeshVertex { pos, normal, uv: [0.0, 0.0] });
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    model(vec![mesh(verts, idx, color, roughness, [0.0; 3])])
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .expect("usage: render_clustered <out.ppm>");
    let renderer = WgpuRenderer::new().expect("wgpu adapter");
    eprintln!(
        "adapter {} {} software={} (llvmpipe = software, labeled)",
        renderer.info.backend, renderer.info.name, renderer.info.software
    );
    // Smooth street (SSR + probe GI read on it).
    let gv = |x: f32, z: f32| MeshVertex {
        pos: [x, 0.0, z],
        normal: [0.0, 1.0, 0.0],
        uv: [0.0, 0.0],
    };
    let ground = model(vec![mesh(
        vec![gv(-16.0, -34.0), gv(16.0, -34.0), gv(16.0, 12.0), gv(-16.0, 12.0)],
        vec![0, 2, 1, 0, 3, 2],
        [0.16, 0.16, 0.18, 1.0],
        0.12,
        [0.0; 3],
    )]);
    // Emissive sign at the end of the street (SSR target).
    let sv = |x: f32, y: f32| MeshVertex {
        pos: [x, y, -26.0],
        normal: [0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
    };
    let sign = model(vec![mesh(
        vec![sv(-4.0, 1.0), sv(4.0, 1.0), sv(4.0, 6.0), sv(-4.0, 6.0)],
        vec![0, 1, 2, 0, 2, 3],
        [0.1, 0.0, 0.1, 1.0],
        0.5,
        [2.6, 0.25, 1.8],
    )]);
    let building_a = cube(3.0, [0.35, 0.32, 0.38, 1.0], 0.7);
    let building_b = cube(2.2, [0.28, 0.34, 0.42, 1.0], 0.6);

    let mut draws: Vec<MeshDraw> = Vec::new();
    draws.push(MeshDraw {
        model: &ground,
        cache_key: 1,
        transform: mat_identity(),
        wireframe: false,
        tint: [1.0; 4],
        sort_z: -2.0,
        cast_shadow: false,
        paint: [1.0; 3],
        neon: [0.0; 3],
        skin_palettes: Vec::new(),
        prev_transform: None,
    });
    draws.push(MeshDraw {
        model: &sign,
        cache_key: 2,
        transform: mat_identity(),
        wireframe: false,
        tint: [1.0; 4],
        sort_z: -1.0,
        cast_shadow: false,
        paint: [1.0; 3],
        neon: [0.0; 3],
        skin_palettes: Vec::new(),
        prev_transform: None,
    });
    for i in 0..10 {
        let z = -4.0 - i as f32 * 2.6;
        for (side, m) in [(-6.5f32, &building_a), (6.5f32, &building_b)] {
            draws.push(MeshDraw {
                model: m,
                cache_key: 3,
                transform: mat_instance([side, 1.5, z], 0.0, 0.0, 1.0),
                wireframe: false,
                tint: [1.0; 4],
                sort_z: z,
                cast_shadow: true,
                paint: [1.0; 3],
                neon: [0.0; 3],
                skin_palettes: Vec::new(),
                prev_transform: None,
            });
        }
    }

    let mut lights = SceneLights {
        directional: None,
        ambient_sky: [0.08, 0.10, 0.20],
        ambient_ground: [0.04, 0.04, 0.06],
        ambient_intensity: 0.35,
        shadow_center: [0.0, 0.0, -12.0],
        shadow_radius: 26.0,
        wetness: 0.4,
        bloom: 0.5,
        ..SceneLights::default()
    };
    lights.adaptive.enabled = false;
    lights.quality = RenderQuality::for_tier(2);
    lights.quality.taa_enabled = false;
    // 128 clustered point lights: two rows of coloured lamps.
    let palette: [[f32; 3]; 4] = [
        [1.0, 0.55, 0.25],
        [0.3, 0.7, 1.0],
        [1.0, 0.3, 0.6],
        [0.5, 1.0, 0.6],
    ];
    for i in 0..128 {
        let row = i / 64;
        let col = i % 64;
        let x = if row == 0 { -4.6 } else { 4.6 };
        let z = 4.0 - col as f32 * 0.55;
        lights.points.push(PointLight {
            position: [x, 1.6, z],
            color: palette[i % 4],
            intensity: 2.2,
            range: 5.0,
            cast_shadow: false,
        });
    }
    // Shadow-atlas spots down the street.
    for i in 0..6 {
        lights.spots.push(SpotLight {
            position: [0.0, 7.0, 2.0 - i as f32 * 5.0],
            direction: [0.0, -1.0, -0.15],
            color: [1.0, 0.9, 0.75],
            intensity: 90.0,
            range: 34.0,
            inner_cone_degrees: 22.0,
            outer_cone_degrees: 42.0,
            cast_shadow: true,
        });
    }
    let camera = Camera3d {
        eye: [0.0, 3.2, 10.0],
        target: [0.0, 1.2, -14.0],
        fov_degrees: 58.0,
        near: 0.1,
        far: 120.0,
        prev_eye: None,
        prev_target: None,
    };
    let (w, h) = (960u32, 600u32);
    let rgba = renderer
        .render_frame(&[], &draws, Some(camera), &lights, w, h)
        .expect("render");
    let stats = renderer.frame_stats();
    eprintln!(
        "cluster_lights={} overflow={} spot_shadows={} atlas_evictions={} probe_gi={} ssr={}",
        stats.cluster_lights,
        stats.cluster_overflow,
        stats.spot_shadows_active,
        stats.atlas_evictions,
        stats.probe_gi_active,
        stats.ssr_active
    );
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    for px in rgba.chunks_exact(4) {
        ppm.extend_from_slice(&px[0..3]);
    }
    std::fs::write(&out, ppm).expect("write ppm");
    println!("{out} {w}x{h} clustered128+atlas+probe+ssr (llvmpipe software)");
}
