//! Camera projection to a painter-ordered draw-list.
//!
//! This is the render contract every backend consumes: the wgpu
//! backend turns the list into instanced geometry with
//! procedural materials (slice 3), and the RN Views fallback
//! draws the same quads in their base colours. Camera matches
//! the embed: FOV 62 base (plus speed/juice kick), behind/above
//! the player, with crash/landing shake.
//!
//! Every quad carries a `Material` id and a `phase` (world-space
//! seed / scroll offset / life fraction) so the wgpu shader can
//! shade asphalt grain, grass, worn lane paint, hazard stripes,
//! coin shine, foliage and sky gradient procedurally — no
//! texture assets anywhere.

use crate::runner::Runner;
use crate::Kind;

pub const FOV_DEGREES: f32 = 62.0;

/// Procedural material ids (wire-stable: drawListJson + the wgpu
/// shader switch on these numbers; mirrored in ts/engine.ts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Material {
    Flat = 0,
    Asphalt = 1,
    Grass = 2,
    LanePaint = 3,
    Sky = 4,
    Coin = 5,
    HazardLow = 6,
    HazardHigh = 7,
    HazardFull = 8,
    Foliage = 9,
    Trunk = 10,
    Player = 11,
    Particle = 12,
    Shadow = 13,
    /// Night sky gradient + stars + moon (Underground).
    NightSky = 14,
}

impl Material {
    pub fn id(&self) -> u8 {
        *self as u8
    }

    pub fn from_id(id: i64) -> Material {
        match id {
            1 => Material::Asphalt,
            2 => Material::Grass,
            3 => Material::LanePaint,
            4 => Material::Sky,
            5 => Material::Coin,
            6 => Material::HazardLow,
            7 => Material::HazardHigh,
            8 => Material::HazardFull,
            9 => Material::Foliage,
            10 => Material::Trunk,
            11 => Material::Player,
            12 => Material::Particle,
            13 => Material::Shadow,
            14 => Material::NightSky,
            _ => Material::Flat,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quad {
    /// Screen-space rect (pixels, origin top-left).
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub color: &'static str,
    /// Corner radius in pixels (coins/player read as round).
    pub radius: f32,
    /// Depth used for painter ordering (smaller = farther).
    pub z: f32,
    /// Procedural material for the wgpu shader (Flat = base
    /// colour only, which is what the RN Views fallback draws).
    pub material: Material,
    /// Material phase: ground scroll offset, coin spin angle,
    /// particle life fraction, sky band index — per material.
    pub phase: f32,
}

pub struct Camera {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub fov: f32,
}

impl Camera {
    pub fn follow(player_x: f32) -> Self {
        Camera { x: player_x * 0.45, y: 5.4, z: 8.6, fov: FOV_DEGREES }
    }

    /// Follow with juice: FOV kick + deterministic shake offset
    /// (seeded by sim time, so replays shake identically).
    pub fn follow_juiced(runner: &Runner, player_x: f32) -> Self {
        let t = runner.time;
        let shake = runner.shake;
        Camera {
            x: player_x * 0.45 + shake * 0.32 * (t * 47.0).sin(),
            y: 5.4 + shake * 0.22 * (t * 59.0).cos(),
            z: 8.6,
            fov: runner.fov(),
        }
    }

    /// Project a world point to screen; None when behind camera.
    pub fn project(&self, p: (f32, f32, f32), width: f32, height: f32) -> Option<(f32, f32, f32)> {
        let dz = self.z - p.2;
        if dz <= 0.5 {
            return None;
        }
        let focal = (height / 2.0) / (self.fov.to_radians() / 2.0).tan();
        let sx = width / 2.0 + (p.0 - self.x) * focal / dz;
        let sy = height * 0.58 - (p.1 - self.y) * focal / dz;
        Some((sx, sy, focal / dz))
    }
}

#[allow(clippy::too_many_arguments)]
fn push_box(
    out: &mut Vec<Quad>,
    cam: &Camera,
    center_x: f32,
    base_y: f32,
    z: f32,
    w: f32,
    h: f32,
    color: &'static str,
    radius: f32,
    material: Material,
    phase: f32,
    width: f32,
    height: f32,
) {
    if let Some((sx, sy, scale)) = cam.project((center_x, base_y, z), width, height) {
        let qw = w * scale;
        let qh = h * scale;
        out.push(Quad {
            x: sx - qw / 2.0,
            y: sy - qh,
            w: qw,
            h: qh,
            color,
            radius: radius * scale,
            z,
            material,
            phase,
        });
    }
}

/// Blob shadow on the ground under an entity: grounds the
/// billboard quads (the embed has real 3D shadows; this is the
/// draw-list equivalent, alpha in the colour).
#[allow(clippy::too_many_arguments)]
fn push_shadow(
    out: &mut Vec<Quad>,
    cam: &Camera,
    center_x: f32,
    z: f32,
    w: f32,
    strength: f32,
    width: f32,
    height: f32,
) {
    let color = if strength > 0.75 {
        "#00000066"
    } else if strength > 0.45 {
        "#0000004d"
    } else {
        "#00000033"
    };
    push_box(out, cam, center_x, 0.02, z, w, 0.18, color, 0.03, Material::Shadow, strength, width, height);
}

/// Build the full frame: sky gradient bands, ground bands with
/// asphalt/grass materials, lane dashes, trees, obstacles,
/// coins, particles, shadows and the player — sorted far to
/// near. Player/distance/entities are render-interpolated
/// between fixed steps (runner.alpha()).
pub fn draw_list(runner: &Runner, width: f32, height: f32) -> Vec<Quad> {
    let (player_x, player_y) = runner.render_player();
    let distance = runner.render_distance();
    let alpha = runner.alpha();
    let cam = Camera::follow_juiced(runner, player_x);
    let mut out: Vec<Quad> = Vec::new();

    // Sky: gradient bands (material Sky shades by screen height
    // in wgpu; the fallback Views draw the band colours).
    let sky_bands = ["#6db9e8", "#87ceeb", "#a8dcf5", "#cdeffb"];
    for (i, color) in sky_bands.iter().enumerate() {
        out.push(Quad {
            x: 0.0,
            y: height * 0.16 * i as f32,
            w: width,
            h: height * 0.16 + 1.0,
            color,
            radius: 0.0,
            z: -100.0,
            material: Material::Sky,
            phase: i as f32,
        });
    }

    // Ground: alternating bands scrolling with distance, green
    // sides, dark track (embed look). Phase carries the world
    // scroll so asphalt grain / grass texture moves with the
    // track instead of swimming on screen.
    let band = 4.0;
    let offset = distance % (band * 2.0);
    for i in 0..18 {
        let z = 6.0 - i as f32 * band + offset;
        let phase = distance + z;
        // Ground band as a perspective rect: width projected at
        // the far edge, vertical span far-edge -> near-edge, so
        // grass/asphalt fill the frame with no sky gaps.
        let y_far = cam.project((0.0, 0.0, z), width, height).map(|p| p.1);
        let y_near = cam
            .project((0.0, 0.0, z + band), width, height)
            .map(|p| p.1)
            .unwrap_or(height);
        if let Some(y_top) = y_far {
            let span_h = (y_near - y_top).max(1.0);
            let shade = if i % 2 == 0 { "#2f9e44" } else { "#2b9340" };
            if let (Some((lx, _, _)), Some((rx, _, _))) = (
                cam.project((-80.0, 0.0, z), width, height),
                cam.project((80.0, 0.0, z), width, height),
            ) {
                out.push(Quad {
                    x: lx,
                    y: y_top,
                    w: rx - lx,
                    h: span_h + 1.0,
                    color: shade,
                    radius: 0.0,
                    z,
                    material: Material::Grass,
                    phase,
                });
            }
            if let (Some((lx, _, _)), Some((rx, _, _))) = (
                cam.project((-3.9, 0.0, z), width, height),
                cam.project((3.9, 0.0, z), width, height),
            ) {
                out.push(Quad {
                    x: lx,
                    y: y_top,
                    w: rx - lx,
                    h: span_h + 1.0,
                    color: if i % 2 == 0 { "#454b57" } else { "#3f4550" },
                    radius: 0.0,
                    z: z + 0.01,
                    material: Material::Asphalt,
                    phase,
                });
            }
            // Lane dashes + edge lines as perspective strips
            // inside the band (dash occupies the far half).
            let dash_top = y_top;
            let dash_h = (span_h * 0.52).max(1.0);
            for (strip_x, strip_w, color) in [
                (-1.1_f32, 0.15_f32, "#f8fafc"),
                (1.1, 0.15, "#f8fafc"),
            ] {
                if let (Some((lx, _, _)), Some((rx, _, _))) = (
                    cam.project((strip_x - strip_w / 2.0, 0.0, z), width, height),
                    cam.project((strip_x + strip_w / 2.0, 0.0, z), width, height),
                ) {
                    out.push(Quad {
                        x: lx,
                        y: dash_top,
                        w: (rx - lx).max(1.0),
                        h: dash_h,
                        color,
                        radius: 0.0,
                        z: z + 0.02,
                        material: Material::LanePaint,
                        phase,
                    });
                }
            }
            for edge_x in [-3.78_f32, 3.78] {
                if let (Some((lx, _, _)), Some((rx, _, _))) = (
                    cam.project((edge_x - 0.09, 0.0, z), width, height),
                    cam.project((edge_x + 0.09, 0.0, z), width, height),
                ) {
                    out.push(Quad {
                        x: lx,
                        y: y_top,
                        w: (rx - lx).max(1.0),
                        h: span_h + 1.0,
                        color: "#f97316",
                        radius: 0.0,
                        z: z + 0.02,
                        material: Material::LanePaint,
                        phase,
                    });
                }
            }
        }
    }

    // Entities sit one step ahead of the interpolated render
    // state; pull them back by the un-stepped fraction.
    let z_lag = runner.last_travel * (1.0 - alpha);
    for (_, kind, pos) in runner.world.iter() {
        let z = pos.z - z_lag;
        match kind {
            Kind::Tree => {
                push_shadow(&mut out, &cam, pos.x, z, 1.6, 0.5, width, height);
                push_box(&mut out, &cam, pos.x, 0.0, z, 0.35, 1.1, "#7c4a21", 0.0, Material::Trunk, pos.x, width, height);
                push_box(&mut out, &cam, pos.x, 0.9, z, 1.7, 2.6, "#1e7a34", 0.8, Material::Foliage, pos.x * 3.0 + distance * 0.0, width, height);
            }
            Kind::ObstacleLow => {
                push_shadow(&mut out, &cam, pos.x, z, 2.0, 0.85, width, height);
                push_box(&mut out, &cam, pos.x, 0.0, z, 1.9, 0.8, "#f97316", 0.08, Material::HazardLow, 0.0, width, height);
            }
            Kind::ObstacleHigh => {
                push_shadow(&mut out, &cam, pos.x, z, 2.0, 0.7, width, height);
                push_box(&mut out, &cam, pos.x, 1.05, z, 1.9, 0.55, "#ef4444", 0.08, Material::HazardHigh, 0.0, width, height);
                push_box(&mut out, &cam, pos.x - 0.85, 0.0, z, 0.16, 1.6, "#991b1b", 0.0, Material::Flat, 0.0, width, height);
                push_box(&mut out, &cam, pos.x + 0.85, 0.0, z, 0.16, 1.6, "#991b1b", 0.0, Material::Flat, 0.0, width, height);
            }
            Kind::ObstacleFull => {
                push_shadow(&mut out, &cam, pos.x, z, 2.0, 0.9, width, height);
                push_box(&mut out, &cam, pos.x, 0.0, z, 1.9, 2.1, "#7c3aed", 0.08, Material::HazardFull, 0.0, width, height);
            }
            Kind::Coin => {
                // Spin: width squashes with cos(angle); the Coin
                // material adds rim + shine in the shader.
                let spin = runner.time * 4.2 + pos.z * 0.35;
                let squash = spin.cos().abs().clamp(0.16, 1.0);
                push_shadow(&mut out, &cam, pos.x, z, 0.7, 0.4, width, height);
                push_box(
                    &mut out, &cam, pos.x, pos.y - 0.32, z,
                    0.64 * squash, 0.64, "#fbbf24", 0.32,
                    Material::Coin, spin, width, height,
                );
            }
            Kind::Player | Kind::Particle => {}
        }
    }

    // Particles: soft round quads, phase = life fraction (the
    // instance conversion fades alpha by it).
    for (_, pos, p) in runner.world.iter_particles() {
        let frac = (p.life / p.max_life).clamp(0.0, 1.0);
        let size = p.size * (0.45 + 0.55 * frac);
        push_box(
            &mut out, &cam, pos.x, pos.y - size / 2.0, pos.z - z_lag,
            size, size, p.color, size / 2.0,
            Material::Particle, frac, width, height,
        );
    }

    // Player: capsule body + head + cap (embed silhouette); slide
    // and landing squash the capsule, jump stretches it, lane
    // spring velocity leans it.
    let slide = runner.sliding();
    let squash = if runner.squash_left > 0.0 {
        (runner.squash_left / 0.16).clamp(0.0, 1.0) * 0.32
    } else {
        0.0
    };
    let body_h = (if slide { 0.65 } else { 1.15 }) * (1.0 - squash);
    let body_w = 0.72 * (1.0 + squash * 0.7);
    let lean = (runner.player_vx * 0.012).clamp(-0.09, 0.09);
    push_shadow(
        &mut out, &cam, player_x, 0.0,
        0.95 / (1.0 + player_y * 0.55),
        (1.0 - player_y * 0.32).clamp(0.25, 1.0),
        width, height,
    );
    push_box(
        &mut out, &cam, player_x + lean, player_y, 0.0,
        body_w, body_h, "#2563eb", 0.36, Material::Player, lean, width, height,
    );
    if !slide {
        push_box(
            &mut out, &cam, player_x + lean * 1.8, player_y + body_h - 0.03, 0.0,
            0.52, 0.52, "#f2c79b", 0.26, Material::Flat, 0.0, width, height,
        );
        push_box(
            &mut out, &cam, player_x + lean * 1.8, player_y + body_h + 0.33, 0.0,
            0.6, 0.2, "#f97316", 0.1, Material::Flat, 0.0, width, height,
        );
    }

    out.sort_by(|a, b| a.z.partial_cmp(&b.z).unwrap_or(std::cmp::Ordering::Equal));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{Input, Runner, FIXED_DT};

    #[test]
    fn projection_centres_and_scales_with_depth() {
        let cam = Camera::follow(0.0);
        let (sx, _, near) = cam.project((0.0, 0.0, 0.0), 800.0, 600.0).unwrap();
        assert!((sx - 400.0).abs() < 0.01);
        let (_, _, far) = cam.project((0.0, 0.0, -40.0), 800.0, 600.0).unwrap();
        assert!(near > far * 3.0, "near scale {near} vs far {far}");
        assert!(cam.project((0.0, 0.0, 20.0), 800.0, 600.0).is_none());
        // FOV kick widens the projection (focal shrinks).
        let mut kicked = Camera::follow(0.0);
        kicked.fov = 70.0;
        let (_, _, kicked_scale) = kicked.project((0.0, 0.0, 0.0), 800.0, 600.0).unwrap();
        assert!(kicked_scale < near);
    }

    #[test]
    fn draw_list_is_painter_sorted_and_has_player() {
        let mut r = Runner::new(7, 0);
        r.advance(0.0, Input { start: true, ..Default::default() });
        for _ in 0..120 {
            r.advance(FIXED_DT, Input::default());
        }
        let quads = draw_list(&r, 960.0, 640.0);
        assert!(quads.len() > 40, "track + entities drawn: {}", quads.len());
        for w in quads.windows(2) {
            assert!(w[0].z <= w[1].z, "far to near");
        }
        assert!(quads.iter().any(|q| q.color == "#2563eb"), "player body present");
    }

    #[test]
    fn materials_cover_sky_track_entities_and_particles() {
        let mut r = Runner::new(7, 0);
        r.advance(0.0, Input { start: true, ..Default::default() });
        for _ in 0..240 {
            r.advance(FIXED_DT, Input::default());
        }
        let quads = draw_list(&r, 960.0, 640.0);
        let has = |m: Material| quads.iter().any(|q| q.material == m);
        for m in [
            Material::Sky,
            Material::Asphalt,
            Material::Grass,
            Material::LanePaint,
            Material::Player,
            Material::Shadow,
        ] {
            assert!(has(m), "missing material {m:?}");
        }
        // Ground phase scrolls with distance (texture-locked).
        let phases: Vec<f32> = quads
            .iter()
            .filter(|q| q.material == Material::Asphalt)
            .map(|q| q.phase)
            .collect();
        assert!(phases.iter().all(|p| *p > -80.0));
        // Material ids are wire-stable.
        assert_eq!(Material::Flat.id(), 0);
        assert_eq!(Material::Asphalt.id(), 1);
        assert_eq!(Material::Shadow.id(), 13);
        assert_eq!(Material::from_id(99), Material::Flat);
        assert_eq!(Material::from_id(5), Material::Coin);
    }

    #[test]
    fn coin_and_particle_quads_carry_phase() {
        let mut r = Runner::new(5, 0);
        r.advance(0.0, Input { start: true, ..Default::default() });
        r.world.spawn(Kind::Coin, Position { x: 0.0, y: 0.9, z: -8.0 });
        r.advance(FIXED_DT, Input { jump: true, ..Default::default() });
        let quads = draw_list(&r, 800.0, 600.0);
        assert!(quads.iter().any(|q| q.material == Material::Coin));
        let particles: Vec<_> = quads
            .iter()
            .filter(|q| q.material == Material::Particle)
            .collect();
        assert!(!particles.is_empty(), "jump dust drawn");
        assert!(particles.iter().all(|q| q.phase > 0.0 && q.phase <= 1.0));
    }

    use crate::Position;
}
