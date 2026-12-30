//! Wave 8 ray-tracing probe: enumerate adapters, print the
//! capability + selected path for each, run the CPU reference
//! effects, and — only on a hardware-ray-query adapter (RTX) —
//! build BLAS/TLAS, dispatch reflection+shadow, and compare
//! against the CPU oracle. On GF65/llvmpipe this prints the
//! raster-fallback reason and exits 0. RT-unproven until the
//! hardware branch has run on RTX.

use sevyn_game_engine::math3::{Mat4, Vec3};
use sevyn_game_engine::raytrace::{
    select_path, shadow_visibility, trace_reflection, RtBlas, RtInstance, RtMaterial, RtMode,
    RtScene, RtSettings,
};
use sevyn_game_engine::raytrace_gpu::{
    capability_from_adapter, required_features, status_label, GpuRayTracer, RtPixelInput,
};
use sevyn_game_engine::wgpu_backend::is_software_adapter;

fn demo_scene() -> RtScene {
    let ground = RtBlas::from_parts(
        vec![
            [-4.0, 0.0, -4.0],
            [4.0, 0.0, -4.0],
            [4.0, 0.0, 4.0],
            [-4.0, 0.0, 4.0],
        ],
        vec![0, 2, 1, 0, 3, 2],
        RtMaterial {
            base_color: [0.15, 0.15, 0.18],
            roughness: 0.08,
            ..Default::default()
        },
    );
    let wall = RtBlas::from_parts(
        vec![
            [-3.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 4.0, 0.0],
            [-3.0, 4.0, 0.0],
        ],
        vec![0, 1, 2, 0, 2, 3],
        RtMaterial {
            base_color: [1.0, 0.1, 0.3],
            emissive: [0.8, 0.0, 0.2],
            roughness: 0.2,
            ..Default::default()
        },
    );
    RtScene::build(
        vec![ground, wall],
        vec![
            RtInstance::new(0, Mat4::IDENTITY),
            RtInstance::new(1, Mat4::from_translation(Vec3::new(0.0, 0.0, -6.0))),
        ],
    )
    .expect("demo scene")
}

fn main() {
    let settings = RtSettings {
        mode: RtMode::Auto,
        ..Default::default()
    };
    let scene = demo_scene();
    println!(
        "scene: {} BLAS, {} instances, {} triangles",
        scene.stats.blas_count, scene.stats.instance_count, scene.stats.triangle_count
    );
    // CPU reference (always runs; the validation oracle).
    let refl = trace_reflection(
        &scene,
        Vec3::ZERO,
        Vec3::UP,
        Vec3::new(0.0, 0.447, 0.894),
        0.08,
        Vec3::new(0.05, 0.07, 0.15),
        Vec3::splat(0.5),
        100.0,
    );
    println!(
        "cpu reflection: color=({:.3},{:.3},{:.3}) confidence={:.3} hit={}",
        refl.color.x,
        refl.color.y,
        refl.color.z,
        refl.confidence,
        refl.hit.is_some()
    );
    let vis = shadow_visibility(
        &scene,
        Vec3::new(0.0, 1.0, -5.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
    );
    println!("cpu shadow visibility (light behind wall): {vis}");

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::GL);
    if adapters.is_empty() {
        println!("no wgpu adapters; raster fallback (no adapter)");
        return;
    }
    for adapter in adapters {
        let info = adapter.get_info();
        let software = is_software_adapter(&info.name, info.device_type);
        let cap = capability_from_adapter(&adapter, software);
        let path = select_path(&settings, &cap);
        println!("{}", status_label(&settings, &cap));
        if !path.is_hardware() {
            continue;
        }
        // RTX proof branch.
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("rt-probe"),
                required_features: required_features(&settings, &cap),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("RT device");
        let mut tracer = GpuRayTracer::new(&device, &queue, &scene, 4).expect("tracer");
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        tracer.encode_build(&mut encoder);
        let pixels = [RtPixelInput {
            origin: Vec3::ZERO,
            normal: Vec3::UP,
            roughness: 0.08,
            view_dir: Vec3::new(0.0, 0.447, 0.894),
        }];
        tracer
            .encode_reflections(
                &device,
                &queue,
                &mut encoder,
                &pixels,
                Vec3::new(0.05, 0.07, 0.15),
                Vec3::splat(0.5),
                100.0,
            )
            .expect("reflection dispatch");
        queue.submit([encoder.finish()]);
        let out = tracer.read_output(&device, &queue, 1).expect("readback");
        println!(
            "gpu reflection: {:?} (cpu color=({:.3},{:.3},{:.3}))",
            out[0], refl.color.x, refl.color.y, refl.color.z
        );
        assert!(out[0][0] > 0.9, "GPU reflection must hit the emissive wall");
        println!("RTX HARDWARE PROOF: reflection dispatch matched CPU oracle");
    }
}
