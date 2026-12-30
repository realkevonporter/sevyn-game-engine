//! Leap C A/B evidence: CPU-reference night sky + grade,
//! before (pre-leap formulas, replicated below) vs after
//! (water_sky::night_sky_colour + postfx::grade_colour),
//! side by side in one PPM. This is the CPU mirror the WGSL
//! splices in wgpu_backend.rs implement; it is NOT a GPU
//! frame (sandbox has no wgpu adapter — render_underground
//! honest-skips there). Scene: sky over a dark street band
//! with neon signs + headlight cores as HDR orbs, so bloom
//! halation/restraint and the grade are visible too.
//! Usage: cargo run --features wgpu --example render_night_sky_grade -- [out.ppm]

use sevyn_game_engine::light::{inverse_aces, srgb_to_linear};
use sevyn_game_engine::postfx::{aces_film, grade_colour, GradeParams};
use sevyn_game_engine::water_sky::{night_sky_colour, NightSkyParams};

fn hash(x: f32, y: f32) -> f32 {
    let s = (x * 127.1 + y * 311.7).sin() * 43758.5453;
    s - s.floor()
}

/// Pre-leap mat-14 sky, verbatim math.
fn old_sky(uv: (f32, f32)) -> [f32; 3] {
    let top = [0.015, 0.025, 0.075];
    let horizon = [0.10, 0.13, 0.26];
    let t = (uv.1 / 0.62).clamp(0.0, 1.0);
    let mut rgb = [
        top[0] + (horizon[0] - top[0]) * t,
        top[1] + (horizon[1] - top[1]) * t,
        top[2] + (horizon[2] - top[2]) * t,
    ];
    let cell = ((uv.0 * 420.0).floor(), (uv.1 * 260.0).floor());
    if hash(cell.0, cell.1) >= 0.997 {
        let s = 1.0 - uv.1.clamp(0.0, 1.0);
        rgb[0] += 0.9 * s;
        rgb[1] += 0.95 * s;
        rgb[2] += s;
    }
    let md = ((uv.0 * 1.6 - 1.22).powi(2) + (uv.1 - 0.14).powi(2)).sqrt();
    let glow = (1.0 - md).clamp(0.0, 1.0).powi(6) * 0.8;
    rgb[0] += 0.85 * glow;
    rgb[1] += 0.90 * glow;
    rgb[2] += glow;
    if md < 0.045 {
        rgb = [rgb[0] + 0.95, rgb[1] + 0.97, rgb[2] + 1.0];
    }
    rgb.map(|c| c.clamp(0.0, 1.0))
}

/// HDR scene: sky authored colour through the real quad
/// path transfer (srgb_decode + inverse-ACES), so composite
/// returns it ~unchanged before grade/bloom
/// above y=0.62, dark street below, neon/headlight orbs.
fn scene(uv: (f32, f32), sky: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let mut rgb = if uv.1 < 0.62 {
        sky.map(|c| inverse_aces(srgb_to_linear(c)))
    } else {
        let road = 0.012 + 0.01 * (uv.1 - 0.62);
        [road * 0.9, road, road * 1.4]
    };
    // Building silhouettes.
    for (x0, x1, top) in [
        (0.02, 0.16, 0.30),
        (0.20, 0.30, 0.42),
        (0.78, 0.92, 0.26),
        (0.94, 1.0, 0.45),
    ] {
        if uv.0 > x0 && uv.0 < x1 && uv.1 > top && uv.1 < 0.66 {
            rgb = [0.008, 0.010, 0.020];
            // Lit windows.
            let w = hash((uv.0 * 220.0).floor(), (uv.1 * 160.0).floor());
            if w > 0.93 {
                rgb = [0.55, 0.38, 0.16];
            }
        }
    }
    // HDR orbs: (pos, colour, radius) neon + headlights.
    let mut bloom = [0.0f32; 3];
    for (pos, col, r) in [
        ((0.24, 0.52), [0.2, 2.6, 3.2], 0.012),  // cyan neon
        ((0.84, 0.48), [3.2, 0.35, 1.6], 0.012), // magenta neon
        ((0.44, 0.74), [4.5, 4.2, 3.6], 0.016),  // headlight L
        ((0.56, 0.74), [4.5, 4.2, 3.6], 0.016),  // headlight R
        ((0.50, 0.58), [3.0, 0.5, 0.2], 0.008),  // taillight
    ] {
        let d = (((uv.0 - pos.0) * 1.78).powi(2) + (uv.1 - pos.1).powi(2)).sqrt();
        let core = (-d * d / (r * r)).exp();
        let halo = (-d * d / (r * r * 36.0)).exp() * 0.35;
        for i in 0..3 {
            rgb[i] += col[i] * core;
            bloom[i] += col[i] * (core + halo);
        }
    }
    (rgb, bloom)
}

/// Pre-leap composite: ACES + sat 1.16 + linear pivot.
fn old_grade(scene: [f32; 3], bloom: [f32; 3], uv: (f32, f32)) -> [f32; 3] {
    let mut m = [0.0; 3];
    for i in 0..3 {
        m[i] = aces_film(scene[i] + bloom[i] * 0.62);
    }
    let lum = m[0] * 0.2126 + m[1] * 0.7152 + m[2] * 0.0722;
    for c in m.iter_mut() {
        *c = (lum + (*c - lum) * 1.16).clamp(0.0, 1.0);
        *c = ((*c - 0.5) * 1.07 + 0.5).clamp(0.0, 1.0);
    }
    let px = (uv.0 - 0.5) * 1.78;
    let py = uv.1 - 0.5;
    let vd = (px * px + py * py).sqrt() * 0.693;
    let t = ((vd - 0.42) / 0.53).clamp(0.0, 1.0);
    let vig = 1.0 - 0.34 * t * t * (3.0 - 2.0 * t);
    m.map(|c| (c * vig).clamp(0.0, 1.0))
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/night-sky-grade-ab.ppm".into());
    let (w, h) = (1280u32, 360u32); // two 640x360 panels
    let sky_params = NightSkyParams::default();
    let grade = GradeParams::default();
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            let panel = x / 640;
            let uv = ((x % 640) as f32 / 640.0, y as f32 / h as f32);
            let rgb = if panel == 0 {
                let (s, b) = scene(uv, old_sky(uv));
                old_grade(s, b, uv)
            } else {
                let sky = night_sky_colour(uv, 640.0 / 360.0, &sky_params);
                let (s, b) = scene(uv, [sky.x, sky.y, sky.z]);
                let ign = hash(x as f32, y as f32);
                grade_colour(s, b, uv, 640.0 / 360.0, ign, &grade)
            };
            // Display encode.
            for c in rgb {
                ppm.push((c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8);
            }
        }
    }
    std::fs::write(&out, ppm).expect("write ppm");
    println!("wrote {out}: left=before right=after (CPU reference, not GPU)");
}
