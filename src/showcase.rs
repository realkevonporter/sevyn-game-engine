//! Procedurally authored showcase model (slice 4): the Runner
//! coin as a real glTF asset. `examples/gen_coin.rs` writes
//! assets/coin.glb from this geometry + a generated PNG face
//! texture; the Runner bundle ships that .glb and sevyn-gamed
//! loads/renders it for every coin on the track — the pipeline
//! exercised end-to-end in gameplay, not fixture-only.
//!
//! Geometry: a 28-segment disc (front/back fans + rim) with
//! planar UVs on the faces so the face texture (gold radial,
//! embossed ring, Sevyn star) maps cleanly; rim UVs wrap the
//! texture edge. Radius 0.32, thickness 0.09 — the same size
//! the slice-3 coin quad used, so gameplay spacing is unchanged.

use crate::mesh::MeshVertex;

pub const COIN_RADIUS: f32 = 0.32;
pub const COIN_THICKNESS: f32 = 0.09;
const SEGMENTS: usize = 28;

pub fn coin_geometry() -> (Vec<MeshVertex>, Vec<u32>) {
    let mut verts: Vec<MeshVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let half = COIN_THICKNESS / 2.0;
    let ring_point = |i: usize| -> (f32, f32) {
        let a = (i % SEGMENTS) as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
        (COIN_RADIUS * a.cos(), COIN_RADIUS * a.sin())
    };
    // Front face (+Z), fan around a centre vertex.
    let front_centre = verts.len() as u32;
    verts.push(MeshVertex {
        pos: [0.0, 0.0, half],
        normal: [0.0, 0.0, 1.0],
        uv: [0.5, 0.5],
    });
    let front_start = verts.len() as u32;
    for i in 0..SEGMENTS {
        let (x, y) = ring_point(i);
        verts.push(MeshVertex {
            pos: [x, y, half],
            normal: [0.0, 0.0, 1.0],
            uv: [0.5 + x / (2.0 * COIN_RADIUS), 0.5 - y / (2.0 * COIN_RADIUS)],
        });
    }
    for i in 0..SEGMENTS as u32 {
        let a = front_start + i;
        let b = front_start + (i + 1) % SEGMENTS as u32;
        indices.extend_from_slice(&[front_centre, a, b]);
    }
    // Back face (-Z), reversed winding.
    let back_centre = verts.len() as u32;
    verts.push(MeshVertex {
        pos: [0.0, 0.0, -half],
        normal: [0.0, 0.0, -1.0],
        uv: [0.5, 0.5],
    });
    let back_start = verts.len() as u32;
    for i in 0..SEGMENTS {
        let (x, y) = ring_point(i);
        verts.push(MeshVertex {
            pos: [x, y, -half],
            normal: [0.0, 0.0, -1.0],
            uv: [0.5 - x / (2.0 * COIN_RADIUS), 0.5 - y / (2.0 * COIN_RADIUS)],
        });
    }
    for i in 0..SEGMENTS as u32 {
        let a = back_start + i;
        let b = back_start + (i + 1) % SEGMENTS as u32;
        indices.extend_from_slice(&[back_centre, b, a]);
    }
    // Rim: quads between front/back rings, radial normals.
    let rim_start = verts.len() as u32;
    for i in 0..=SEGMENTS {
        let (x, y) = ring_point(i);
        let n = [x / COIN_RADIUS, y / COIN_RADIUS, 0.0];
        let u = i as f32 / SEGMENTS as f32;
        verts.push(MeshVertex {
            pos: [x, y, half],
            normal: n,
            uv: [u, 0.02],
        });
        verts.push(MeshVertex {
            pos: [x, y, -half],
            normal: n,
            uv: [u, 0.98],
        });
    }
    for i in 0..SEGMENTS as u32 {
        let a = rim_start + i * 2;
        indices.extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
    }
    (verts, indices)
}

/// 64x64 RGBA coin face: gold radial gradient, darker embossed
/// ring, lighter star in the centre (point-in-polygon fill).
pub fn coin_texture_rgba() -> (u32, u32, Vec<u8>) {
    const SIZE: u32 = 64;
    // 5-point star polygon (outer/inner radii in unit space).
    let mut star: Vec<(f32, f32)> = Vec::new();
    for i in 0..10 {
        let r = if i % 2 == 0 { 0.42 } else { 0.18 };
        let a = -std::f32::consts::FRAC_PI_2 + i as f32 * std::f32::consts::PI / 5.0;
        star.push((r * a.cos(), r * a.sin()));
    }
    let in_star = |x: f32, y: f32| -> bool {
        let mut inside = false;
        let mut j = star.len() - 1;
        for i in 0..star.len() {
            let (xi, yi) = star[i];
            let (xj, yj) = star[j];
            if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
                inside = !inside;
            }
            j = i;
        }
        inside
    };
    let mut rgba = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for py in 0..SIZE {
        for px in 0..SIZE {
            let x = (px as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let y = (py as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let d = (x * x + y * y).sqrt();
            // Base gold, brighter toward upper-left light.
            let light = (0.85 + 0.30 * (-x * 0.5 - y * 0.5)).clamp(0.6, 1.15);
            let (mut r, mut g, mut b) = (251.0 * light, 191.0 * light, 36.0 * light);
            if (0.78..0.88).contains(&d) {
                // Embossed ring.
                r *= 0.72;
                g *= 0.62;
                b *= 0.45;
            }
            if d > 0.96 {
                r *= 0.80;
                g *= 0.70;
                b *= 0.50;
            }
            if in_star(x, -y) {
                r = (r * 1.12).min(255.0);
                g = (g * 1.10).min(255.0);
                b = (b * 1.6 + 40.0).min(255.0);
            }
            rgba.extend_from_slice(&[r as u8, g as u8, b as u8, 255]);
        }
    }
    (SIZE, SIZE, rgba)
}

/// The complete coin.glb bytes (geometry + PNG face texture).
pub fn coin_glb() -> Vec<u8> {
    let (verts, indices) = coin_geometry();
    let (w, h, rgba) = coin_texture_rgba();
    let png = crate::png::encode_png_rgba(w, h, &rgba).expect("coin texture encodes");
    crate::gltf::write_glb(
        "sevyn-coin",
        &verts,
        &indices,
        [1.0, 1.0, 1.0, 1.0],
        Some(("coin-face.png", &png)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coin_geometry_is_a_closed_disc() {
        let (verts, indices) = coin_geometry();
        // 2 fans (28 tris each) + rim (56 tris).
        assert_eq!(indices.len() / 3, 28 * 2 + 56);
        assert!(indices.iter().all(|&i| (i as usize) < verts.len()));
        let max_r = verts
            .iter()
            .map(|v| (v.pos[0] * v.pos[0] + v.pos[1] * v.pos[1]).sqrt())
            .fold(0.0f32, f32::max);
        assert!((max_r - COIN_RADIUS).abs() < 1e-6);
    }

    #[test]
    fn coin_glb_loads_through_the_real_loader() {
        let model = crate::gltf::load_model_embedded("coin.glb", &coin_glb()).unwrap();
        assert_eq!(model.triangle_count(), 112);
        assert!((model.bounds.size()[0] - 0.64).abs() < 0.01);
        assert!((model.bounds.size()[2] - COIN_THICKNESS).abs() < 0.001);
        #[cfg(feature = "textures")]
        {
            let tex = model.meshes[0].texture.as_ref().expect("face texture");
            assert_eq!((tex.width, tex.height), (64, 64));
        }
    }
}
