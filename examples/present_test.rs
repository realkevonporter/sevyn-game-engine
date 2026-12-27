//! Direct swapchain smoke: connect to the compositor, present
//! animated Runner frames, report frame-callback pacing.
//! Usage: WAYLAND_DISPLAY=... cargo run --features wgpu --example present_test
use sevyn_game_engine::light::SceneLights;
use sevyn_game_engine::mesh::{mat_instance, Camera3d};
use sevyn_game_engine::present::WaylandPresent;
use sevyn_game_engine::wgpu_backend::{MeshDraw, WgpuRenderer};

fn main() {
    let mut present = match WaylandPresent::connect("sevyn-game", "Sevyn Game", 640, 480) {
        Ok(p) => p,
        Err(e) => {
            println!("PRESENT honest-unavailable: {e}");
            std::process::exit(2);
        }
    };
    println!("PRESENT connected {}x{}", present.width, present.height);
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        ..Default::default()
    });
    let surface = present.create_wgpu_surface(&instance).expect("surface");
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: Some(&surface),
    }))
    .or_else(|| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            force_fallback_adapter: true,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
    })
    .expect("adapter for surface");
    let renderer = WgpuRenderer::from_adapter(adapter).expect("renderer");
    println!(
        "PRESENT adapter {} {} software={}",
        renderer.info.backend, renderer.info.name, renderer.info.software
    );
    let caps = surface.get_capabilities(&{
        // Re-request adapter handle for caps via a fresh one is
        // not possible; use device limits path instead below.
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            force_fallback_adapter: true,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("caps adapter")
    });
    println!("PRESENT formats {:?}", caps.formats);
    let format = caps
        .formats
        .iter()
        .copied()
        .find(|f| !f.is_srgb())
        .unwrap_or(caps.formats[0]);
    let mut config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: present.width,
        height: present.height,
        present_mode: wgpu::PresentMode::Fifo,
        alpha_mode: caps.alpha_modes[0],
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    };
    surface.configure(renderer.device(), &config);
    let model = sevyn_game_engine::gltf::load_model_embedded(
        "runner.glb",
        &sevyn_game_engine::showcase::runner_glb(),
    )
    .unwrap();
    let camera = Camera3d {
        eye: [1.8, 1.3, 3.4],
        target: [0.0, 0.85, 0.0],
        fov_degrees: 50.0,
        near: 0.05,
        far: 60.0,
        prev_eye: None,
        prev_target: None,
    };
    let lights = SceneLights::default();
    let mut presented = 0;
    let mut frame_callbacks = 0;
    for i in 0..90 {
        if let Some((w, h)) = present.poll() {
            config.width = w;
            config.height = h;
            surface.configure(renderer.device(), &config);
            println!("PRESENT resize {w}x{h}");
        }
        let frame = match surface.get_current_texture() {
            Ok(f) => f,
            Err(e) => {
                println!("PRESENT get_current_texture {e:?}");
                continue;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let mut mixer = sevyn_game_engine::anim::AnimationMixer::new();
        let a = mixer.play(0, 0.0);
        mixer.actions[a].time = i as f32 / 60.0;
        let mut posed = model.clone();
        posed.meshes = model.posed_meshes(&mixer, None);
        let draw = MeshDraw {
            model: &posed,
            cache_key: 0,
            transform: mat_instance([0.0, 0.0, 0.0], 2.6, 0.0, 1.0),
            wireframe: false,
            tint: [1.0; 4],
            sort_z: 0.0,
            cast_shadow: true,
            paint: [1.0, 1.0, 1.0],
            neon: [0.0, 0.0, 0.0],
            skin_palettes: Vec::new(),
            prev_transform: None,
        };
        present.request_frame_callback();
        renderer
            .render_frame_to_view(
                &[],
                &[draw],
                Some(camera),
                &lights,
                &view,
                format,
                config.width,
                config.height,
            )
            .expect("render to surface");
        frame.present();
        presented += 1;
        if present.wait_frame(100) {
            frame_callbacks += 1;
        }
        if present.closed() {
            println!("PRESENT closed by compositor");
            break;
        }
    }
    println!("PRESENT presented={presented} frame_callbacks={frame_callbacks}");
    if presented == 0 {
        std::process::exit(1);
    }
}
