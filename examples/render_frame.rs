//! Render one Runner frame to a PPM for visual inspection.
//! Usage: cargo run --features wgpu --example render_frame -- <out.ppm> [steps]

use sevyn_game_engine::render::draw_list;
use sevyn_game_engine::runner::{Input, Runner, FIXED_DT};
use sevyn_game_engine::wgpu_backend::WgpuRenderer;

fn main() {
    let out = std::env::args().nth(1).expect("usage: render_frame <out.ppm> [steps]");
    let steps: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(200);
    let renderer = WgpuRenderer::new().expect("wgpu adapter");
    eprintln!("adapter {} {} software={}", renderer.info.backend, renderer.info.name, renderer.info.software);
    let mut r = Runner::new(7, 0);
    r.advance(0.0, Input { start: true, ..Default::default() });
    for i in 0..steps {
        let input = if i == steps.saturating_sub(18) {
            Input { jump: true, ..Default::default() }
        } else if i % 70 == 30 {
            Input { steer: 1, ..Default::default() }
        } else if i % 70 == 65 {
            Input { steer: -1, ..Default::default() }
        } else {
            Input::default()
        };
        r.advance(FIXED_DT, input);
    }
    let quads = draw_list(&r, 960.0, 640.0);
    let rgba = renderer.render(&quads, 960, 640).expect("render");
    let mut ppm = format!("P6\n960 640\n255\n").into_bytes();
    for px in rgba.chunks_exact(4) {
        ppm.extend_from_slice(&px[0..3]);
    }
    std::fs::write(&out, ppm).expect("write ppm");
    println!("{out} quads={} status={:?} score={}", quads.len(), r.status, r.score());
}
