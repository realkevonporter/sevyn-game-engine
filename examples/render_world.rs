//! v0.13 world proof: CPU raycast of the integrated terrain +
//! Gerstner water + sky/fog modules (honest CPU proof render,
//! not GF65/wgpu). Usage: render_world [out.png]
use sevyn_game_engine::math3::Vec3;
use sevyn_game_engine::png::encode_png_rgba;
use sevyn_game_engine::terrain::{default_splat_rules, splat_weights, Heightmap, TerrainCounters};
use sevyn_game_engine::water_sky::{
    evaluate_water_surface, sky_gradient, sky_state, GerstnerWave, WaterSkyCounters,
    WaterSkyQuality, Wave,
};

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "world.png".into());
    // Island terrain: radial falloff + ridged noise-ish sines.
    let hm = Heightmap::from_fn(257, 257, 600.0, |u, v| {
        let (x, z) = ((u - 0.5) * 2.0, (v - 0.5) * 2.0);
        let r = (x * x + z * z).sqrt();
        let hills = (x * 5.1).sin() * (z * 4.3).cos() * 14.0
            + (x * 11.0 + z * 7.0).sin() * 5.0
            + (x * 43.0).sin() * (z * 39.0).cos() * 1.4
            + (x * 97.0 + z * 61.0).sin() * 0.5
            + (1.0 - r).max(0.0).powf(1.6) * 55.0;
        hills - r * r * 38.0 - 6.0
    });
    let rules = default_splat_rules();
    let palette = [
        Vec3::new(0.76, 0.70, 0.50), // sand
        Vec3::new(0.25, 0.45, 0.20), // grass
        Vec3::new(0.16, 0.30, 0.16), // forest
        Vec3::new(0.42, 0.40, 0.38), // rock
        Vec3::new(0.92, 0.94, 0.97), // snow
    ];
    let sky = sky_state(17.4, 41.76, 200); // Hartford golden hour
    let quality = WaterSkyQuality::for_tier(2);
    let gerstner = [
        GerstnerWave {
            direction: Vec3::new(1.0, 0.0, 0.35),
            wavelength_m: 26.0,
            amplitude_m: 0.22,
            steepness: 0.55,
            speed_factor: 1.0,
        },
        GerstnerWave {
            direction: Vec3::new(-0.6, 0.0, 1.0),
            wavelength_m: 15.0,
            amplitude_m: 0.13,
            steepness: 0.45,
            speed_factor: 1.0,
        },
    ];
    let detail = [Wave {
        direction: Vec3::new(0.8, 0.0, -0.6),
        wavelength_m: 4.5,
        amplitude_m: 0.05,
        speed_factor: 1.0,
    }];
    let cam = Vec3::new(300.0, 46.0, 40.0);
    let look = Vec3::new(300.0, 8.0, 330.0);
    let fwd = (look - cam).normalized();
    let right = fwd.cross(Vec3::new(0.0, 1.0, 0.0)).normalized();
    let up = right.cross(fwd);
    let (w, h) = (960u32, 540u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let mut tc = TerrainCounters::default();
    let mut wc = WaterSkyCounters::default();
    for y in 0..h {
        for x in 0..w {
            let nx = (x as f32 / w as f32 - 0.5) * 1.7;
            let ny = (0.5 - y as f32 / h as f32) * 0.96;
            let dir = (fwd + right * nx + up * ny).normalized();
            let mut col = sky_gradient(&sky, dir);
            let hit = hm.raycast(cam, dir, 900.0, 1.6, &mut tc);
            // Water plane y=0 crossing.
            let water_t = if dir.y < -0.0001 {
                Some(-cam.y / dir.y)
            } else {
                None
            };
            let terrain_t = hit.map(|(t, _)| t);
            if let Some(wt) = water_t.filter(|wt| terrain_t.map_or(true, |tt| *wt < tt)) {
                let p = cam + dir * wt;
                let s = evaluate_water_surface(&gerstner, &detail, p, 3.0, &quality, &mut wc);
                let n = s.normal;
                let fres: f32 = 0.02 + 0.98 * (1.0 - (dir * -1.0).dot(n).max(0.0)).powi(5);
                let deep = Vec3::new(0.02, 0.10, 0.16);
                let refl = sky_gradient(&sky, dir - n * (2.0 * dir.dot(n)));
                col = deep.lerp(refl, fres.clamp(0.0, 1.0));
                let fog = 1.0 - (-wt / 700.0).exp();
                col = col.lerp(sky.fog_colour, fog * 0.7);
            } else if let Some((t, p)) = hit {
                let n = hm.normal_world(p.x, p.z);
                let slope = hm.slope_world(p.x, p.z);
                let weights = splat_weights(&rules, p.y, slope);
                let mut albedo = Vec3::ZERO;
                for (i, wt) in weights.iter().enumerate() {
                    albedo = albedo + palette[i.min(palette.len() - 1)] * *wt;
                }
                let diff = n.dot(sky.sun.direction).max(0.0);
                let light = sky.ambient_colour * sky.ambient_intensity
                    + sky.sun_colour * (diff * sky.sun_intensity * 0.55);
                col = Vec3::new(albedo.x * light.x, albedo.y * light.y, albedo.z * light.z);
                let fog = 1.0 - (-t / 650.0).exp();
                col = col.lerp(sky.fog_colour, fog * 0.75);
            }
            let i = ((y * w + x) * 4) as usize;
            for (c, v) in [col.x, col.y, col.z].iter().enumerate() {
                rgba[i + c] = (v.clamp(0.0, 1.0).powf(0.85) * 255.0) as u8;
            }
            rgba[i + 3] = 255;
        }
    }
    let png = encode_png_rgba(w, h, &rgba).expect("png");
    std::fs::write(&out, png).expect("write");
    println!(
        "wrote {out} terrain_raycasts={} steps={} water_evals={}",
        tc.raycasts, tc.raycast_steps, wc.surface_evals
    );
}
