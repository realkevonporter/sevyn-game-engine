//! Procedurally authored Sevyn Underground models (2026-12-26).
//! Every car, building, road tile, sign and prop is original
//! geometry + generated textures written here — no external
//! assets, no real car designs, no borrowed signage. Cars are
//! authored nose +Z (vehicle.rs heading convention), origin at
//! ground centre between the axles; wheels are separate models
//! so they spin/steer and swap in the garage. "paint" and "neon"
//! material names are the per-instance colour slots (mesh.rs
//! paint_slot): garage paint/neon ride the wire protocol, not
//! new model files per colour.
//!
//! `examples/gen_underground.rs` writes assets/underground/*.glb;
//! the SevynOS bundle stages the same files (hash-verified in
//! make-bundles.py) and sevyn-gamed renders them.

use crate::gltf::{write_glb_scene, GlbMaterial, GlbMesh, GlbNode, GlbPrim, GlbScene};
use crate::mesh::MeshVertex;
use crate::Rng;

// ---------------------------------------------------------------------
// Geometry builder: boxes / wedges / cylinders / planes grouped by
// material index into one mesh's primitives.
// ---------------------------------------------------------------------

#[derive(Default)]
struct Builder {
    prims: Vec<(usize, Vec<MeshVertex>, Vec<u32>)>,
}

impl Builder {
    fn prim(&mut self, material: usize) -> &mut (usize, Vec<MeshVertex>, Vec<u32>) {
        if let Some(i) = self.prims.iter().position(|(m, _, _)| *m == material) {
            return &mut self.prims[i];
        }
        self.prims.push((material, Vec::new(), Vec::new()));
        let i = self.prims.len() - 1;
        &mut self.prims[i]
    }

    fn quad(&mut self, material: usize, corners: [[f32; 3]; 4], normal: [f32; 3]) {
        self.quad_uv(
            material,
            corners,
            normal,
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        );
    }

    fn quad_uv(
        &mut self,
        material: usize,
        corners: [[f32; 3]; 4],
        normal: [f32; 3],
        uvs: [[f32; 2]; 4],
    ) {
        let (_, verts, indices) = self.prim(material);
        let base = verts.len() as u32;
        for (i, pos) in corners.iter().enumerate() {
            verts.push(MeshVertex {
                pos: *pos,
                normal,
                uv: uvs[i],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Axis-aligned box. UVs 0..1 per face (textures tile by
    /// authoring repeat into the texture itself).
    fn box_part(&mut self, material: usize, center: [f32; 3], size: [f32; 3]) {
        let (x0, x1) = (center[0] - size[0] / 2.0, center[0] + size[0] / 2.0);
        let (y0, y1) = (center[1] - size[1] / 2.0, center[1] + size[1] / 2.0);
        let (z0, z1) = (center[2] - size[2] / 2.0, center[2] + size[2] / 2.0);
        // +Z, -Z, +X, -X, +Y, -Y (winding outward).
        self.quad(
            material,
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
        );
        self.quad(
            material,
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
            [0.0, 0.0, -1.0],
        );
        self.quad(
            material,
            [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
            [1.0, 0.0, 0.0],
        );
        self.quad(
            material,
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
            [-1.0, 0.0, 0.0],
        );
        self.quad(
            material,
            [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
            [0.0, 1.0, 0.0],
        );
        self.quad(
            material,
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
        );
    }

    /// Wedge rising toward -Z (windshields: tall at the cabin).
    fn wedge_rev(&mut self, material: usize, center: [f32; 3], size: [f32; 3], low: f32) {
        // Build rising +Z into a scratch builder, mirror z.
        let mut scratch = Builder::default();
        scratch.wedge(material, [center[0], center[1], -center[2]], size, low);
        for (mat, verts, indices) in scratch.prims {
            let (_, my_verts, my_indices) = self.prim(mat);
            let base = my_verts.len() as u32;
            for mut v in verts {
                v.pos[2] = -v.pos[2];
                v.normal[2] = -v.normal[2];
                my_verts.push(v);
            }
            // Mirroring flips winding; swap each triangle.
            for tri in indices.chunks_exact(3) {
                my_indices.extend_from_slice(&[base + tri[0], base + tri[2], base + tri[1]]);
            }
        }
    }

    /// Wedge rising toward +Z: footprint size[0] x size[2], height
    /// size[1] at the +Z edge, `low` height at the -Z edge.
    /// Ramps (windshields use wedge_rev).
    fn wedge(&mut self, material: usize, center: [f32; 3], size: [f32; 3], low: f32) {
        let (x0, x1) = (center[0] - size[0] / 2.0, center[0] + size[0] / 2.0);
        let y0 = center[1] - size[1] / 2.0;
        let y_top = center[1] + size[1] / 2.0;
        let y_low = y0 + low;
        let (z0, z1) = (center[2] - size[2] / 2.0, center[2] + size[2] / 2.0);
        // Sloped top.
        let slope_len = (size[2] * size[2] + (y_top - y_low) * (y_top - y_low)).sqrt();
        let n = [0.0, size[2] / slope_len, -(y_top - y_low) / slope_len];
        self.quad(
            material,
            [
                [x0, y_low, z0],
                [x1, y_low, z0],
                [x1, y_top, z1],
                [x0, y_top, z1],
            ],
            n,
        );
        // Back (+Z tall face), front (-Z low face), sides, bottom.
        self.quad(
            material,
            [[x0, y0, z1], [x1, y0, z1], [x1, y_top, z1], [x0, y_top, z1]],
            [0.0, 0.0, 1.0],
        );
        if low > 0.001 {
            self.quad(
                material,
                [[x1, y0, z0], [x0, y0, z0], [x0, y_low, z0], [x1, y_low, z0]],
                [0.0, 0.0, -1.0],
            );
        }
        let (_, verts, indices) = self.prim(material);
        for (x, flip) in [(x1, false), (x0, true)] {
            let base = verts.len() as u32;
            let pts = [[x, y0, z0], [x, y0, z1], [x, y_top, z1], [x, y_low, z0]];
            for p in pts {
                verts.push(MeshVertex {
                    pos: p,
                    normal: [if flip { -1.0 } else { 1.0 }, 0.0, 0.0],
                    uv: [0.0, 0.0],
                });
            }
            if flip {
                indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
            } else {
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        self.quad(
            material,
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
        );
    }

    /// Cylinder with axis along X (wheels): centre, radius, width.
    fn cylinder_x(
        &mut self,
        material: usize,
        center: [f32; 3],
        radius: f32,
        width: f32,
        segments: usize,
    ) {
        let (x0, x1) = (center[0] - width / 2.0, center[0] + width / 2.0);
        for i in 0..segments {
            let a0 = i as f32 / segments as f32 * std::f32::consts::TAU;
            let a1 = (i + 1) as f32 / segments as f32 * std::f32::consts::TAU;
            let (s0, c0) = (a0.sin(), a0.cos());
            let (s1, c1) = (a1.sin(), a1.cos());
            let n = [0.0, (s0 + s1) / 2.0, (c0 + c1) / 2.0];
            self.quad(
                material,
                [
                    [x0, center[1] + radius * s0, center[2] + radius * c0],
                    [x1, center[1] + radius * s0, center[2] + radius * c0],
                    [x1, center[1] + radius * s1, center[2] + radius * c1],
                    [x0, center[1] + radius * s1, center[2] + radius * c1],
                ],
                n,
            );
            // Side caps as triangle fans to the centre.
            for (x, flip) in [(x1, false), (x0, true)] {
                let (_, verts, indices) = self.prim(material);
                let base = verts.len() as u32;
                let normal = [if flip { -1.0 } else { 1.0 }, 0.0, 0.0];
                verts.push(MeshVertex {
                    pos: [x, center[1], center[2]],
                    normal,
                    uv: [0.5, 0.5],
                });
                verts.push(MeshVertex {
                    pos: [x, center[1] + radius * s0, center[2] + radius * c0],
                    normal,
                    uv: [0.5 + c0 * 0.5, 0.5 - s0 * 0.5],
                });
                verts.push(MeshVertex {
                    pos: [x, center[1] + radius * s1, center[2] + radius * c1],
                    normal,
                    uv: [0.5 + c1 * 0.5, 0.5 - s1 * 0.5],
                });
                if flip {
                    indices.extend_from_slice(&[base, base + 2, base + 1]);
                } else {
                    indices.extend_from_slice(&[base, base + 1, base + 2]);
                }
            }
        }
    }

    /// Vertical plane facing +Z (signs), double-sided material
    /// handles the back.
    fn plane_z(&mut self, material: usize, center: [f32; 3], w: f32, h: f32) {
        let (x0, x1) = (center[0] - w / 2.0, center[0] + w / 2.0);
        let (y0, y1) = (center[1] - h / 2.0, center[1] + h / 2.0);
        self.quad(
            material,
            [
                [x0, y0, center[2]],
                [x1, y0, center[2]],
                [x1, y1, center[2]],
                [x0, y1, center[2]],
            ],
            [0.0, 0.0, 1.0],
        );
    }

    /// Ground plane facing +Y with explicit UV rect.
    fn ground(&mut self, material: usize, center: [f32; 3], w: f32, d: f32) {
        let (x0, x1) = (center[0] - w / 2.0, center[0] + w / 2.0);
        let (z0, z1) = (center[2] - d / 2.0, center[2] + d / 2.0);
        self.quad_uv(
            material,
            [
                [x0, center[1], z1],
                [x1, center[1], z1],
                [x1, center[1], z0],
                [x0, center[1], z0],
            ],
            [0.0, 1.0, 0.0],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        );
    }

    fn finish(self, name: &str, materials: Vec<GlbMaterial>) -> Vec<u8> {
        let prims = self
            .prims
            .into_iter()
            .map(|(material, vertices, indices)| GlbPrim {
                vertices,
                indices,
                material: Some(material),
                joints: Vec::new(),
                joint_weights: Vec::new(),
                morph_targets: Vec::new(),
            })
            .collect();
        let scene = GlbScene {
            nodes: vec![GlbNode {
                name: name.to_string(),
                translation: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                children: Vec::new(),
                mesh: Some(0),
                skin: None,
                weights: Vec::new(),
            }],
            roots: vec![0],
            meshes: vec![GlbMesh {
                name: name.to_string(),
                prims,
                weights: Vec::new(),
            }],
            materials,
            skins: Vec::new(),
            animations: Vec::new(),
        };
        write_glb_scene(&scene)
    }
}

fn mat(name: &str, base: [f32; 4], metallic: f32, roughness: f32) -> GlbMaterial {
    GlbMaterial {
        name: name.to_string(),
        base_color: base,
        metallic,
        roughness,
        ..Default::default()
    }
}

fn emissive_mat(name: &str, base: [f32; 4], emissive: [f32; 3]) -> GlbMaterial {
    GlbMaterial {
        name: name.to_string(),
        base_color: base,
        metallic: 0.0,
        roughness: 0.4,
        emissive,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------
// Generated textures (RGBA -> PNG). All patterns original.
// ---------------------------------------------------------------------

fn png(name: &str, w: u32, h: u32, rgba: Vec<u8>) -> (String, Vec<u8>) {
    (
        name.to_string(),
        crate::png::encode_png_rgba(w, h, &rgba).expect("texture encodes"),
    )
}

fn tex(w: u32, h: u32, mut fill: impl FnMut(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            out.extend_from_slice(&fill(x, y));
        }
    }
    out
}

/// Building facade pair: dark base + emissive lit windows.
/// Variant changes palette + lit pattern (seeded).
fn building_textures(variant: u8) -> ((String, Vec<u8>), (String, Vec<u8>)) {
    let (w, h) = (64u32, 128u32);
    let palettes: [([u8; 3], [u8; 3]); 4] = [
        ([24, 26, 34], [255, 196, 110]), // warm windows
        ([18, 22, 30], [150, 220, 255]), // cool windows
        ([30, 24, 28], [255, 170, 190]), // rose windows
        ([20, 28, 26], [170, 255, 205]), // mint windows
    ];
    let (wall, lit) = palettes[variant as usize % 4];
    let mut rng = Rng(0xb011_d000 + variant as u32 * 7919);
    // Window grid 8 x 16; decide lit per window up front.
    let mut lit_map = [[false; 8]; 16];
    let mut warm_map = [[0u8; 8]; 16];
    for row in lit_map.iter_mut() {
        for cell in row.iter_mut() {
            *cell = rng.next_f32() < 0.52;
        }
    }
    for row in warm_map.iter_mut() {
        for cell in row.iter_mut() {
            *cell = (rng.next_f32() * 60.0) as u8;
        }
    }
    let window_at = |x: u32, y: u32| -> Option<(usize, usize)> {
        let col = (x / 8) as usize;
        let row = (y / 8) as usize;
        let (lx, ly) = (x % 8, y % 8);
        if (1..7).contains(&lx) && (2..6).contains(&ly) && col < 8 && row < 16 {
            Some((col, row))
        } else {
            None
        }
    };
    let base = tex(w, h, |x, y| {
        // Subtle vertical shading + floor lines.
        let shade = if y % 8 == 0 { 6 } else { 0 };
        match window_at(x, y) {
            Some(_) => [10, 12, 18, 255],
            None => [
                wall[0].saturating_sub(shade),
                wall[1].saturating_sub(shade),
                wall[2].saturating_sub(shade),
                255,
            ],
        }
    });
    let emissive = tex(w, h, |x, y| match window_at(x, y) {
        Some((col, row)) if lit_map[row][col] => {
            let warm = warm_map[row][col];
            [
                lit[0].saturating_sub(warm / 2),
                lit[1].saturating_sub(warm / 3),
                lit[2].saturating_sub(warm),
                255,
            ]
        }
        _ => [0, 0, 0, 255],
    });
    (
        png(&format!("facade-{variant}.png"), w, h, base),
        png(&format!("facade-{variant}-lit.png"), w, h, emissive),
    )
}

/// Road surface: asphalt noise, edge lines, double-yellow centre,
/// dashed lane lines. Tile covers 16 m wide x 76 m long; the
/// texture repeats dashes along its length.
fn road_texture() -> (String, Vec<u8>) {
    let (w, h) = (64u32, 128u32);
    let mut rng = Rng(0x20ad);
    let noise: Vec<u8> = (0..(w * h))
        .map(|_| (rng.next_f32() * 14.0) as u8)
        .collect();
    let rgba = tex(w, h, |x, y| {
        let n = noise[(y * w + x) as usize];
        let asphalt = [26 + n, 27 + n, 32 + n, 255];
        // Edge lines (solid, worn white).
        if x == 2 || x == w - 3 {
            return [168, 172, 178, 255];
        }
        // Double yellow centre.
        if x == w / 2 - 2 || x == w / 2 + 1 {
            return [196, 158, 44, 255];
        }
        // Dashed lane lines at quarter points.
        if (x == w / 4 || x == 3 * w / 4) && (y % 32) < 17 {
            return [150, 154, 160, 255];
        }
        asphalt
    });
    png("road.png", w, h, rgba)
}

fn intersection_texture() -> (String, Vec<u8>) {
    let (w, h) = (64u32, 64u32);
    let mut rng = Rng(0x1a7e);
    let noise: Vec<u8> = (0..(w * h))
        .map(|_| (rng.next_f32() * 14.0) as u8)
        .collect();
    let rgba = tex(w, h, |x, y| {
        let n = noise[(y * w + x) as usize];
        // Crosswalk stripes on all four approaches.
        let cross = ((4..12).contains(&y) || (h - 12..h - 4).contains(&y)) && (x % 8) < 4
            || ((4..12).contains(&x) || (w - 12..w - 4).contains(&x)) && (y % 8) < 4;
        if cross {
            return [140, 144, 150, 255];
        }
        [26 + n, 27 + n, 32 + n, 255]
    });
    png("intersection.png", w, h, rgba)
}

fn sidewalk_texture() -> (String, Vec<u8>) {
    let (w, h) = (64u32, 64u32);
    let mut rng = Rng(0x51de);
    let noise: Vec<u8> = (0..(w * h))
        .map(|_| (rng.next_f32() * 10.0) as u8)
        .collect();
    let rgba = tex(w, h, |x, y| {
        let n = noise[(y * w + x) as usize];
        if x % 16 == 0 || y % 16 == 0 {
            return [34, 36, 42, 255];
        }
        [52 + n, 54 + n, 60 + n, 255]
    });
    png("sidewalk.png", w, h, rgba)
}

fn plaza_texture() -> (String, Vec<u8>) {
    let (w, h) = (128u32, 128u32);
    let mut rng = Rng(0x91a2);
    let noise: Vec<u8> = (0..(w * h))
        .map(|_| (rng.next_f32() * 12.0) as u8)
        .collect();
    let rgba = tex(w, h, |x, y| {
        let n = noise[(y * w + x) as usize];
        let dx = x as f32 - 64.0;
        let dy = y as f32 - 64.0;
        let dist = (dx * dx + dy * dy).sqrt();
        // Painted drift ring + centre star-ish cross.
        if (dist - 46.0).abs() < 2.0 {
            return [34, 211, 238, 255];
        }
        if (dist - 23.0).abs() < 1.5 {
            return [244, 114, 182, 255];
        }
        if x % 16 == 0 || y % 16 == 0 {
            return [30, 32, 38, 255];
        }
        [40 + n, 42 + n, 48 + n, 255]
    });
    png("plaza.png", w, h, rgba)
}

// Tiny 5x7 bitmap font for original neon signage (A-Z, 0-9, space).
fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'D' => [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1b, 0x11],
        'X' => [0x11, 0x0a, 0x04, 0x04, 0x04, 0x0a, 0x11],
        'Y' => [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
        '3' => [0x0e, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        _ => [0; 7],
    }
}

/// Neon sign texture: glowing text + border on near-black.
fn sign_texture(text: &str, color: [u8; 3]) -> (String, Vec<u8>) {
    let scale = 3u32;
    let char_w = 6 * scale;
    let w = (text.len() as u32 * char_w + 24).max(96);
    let h = 7 * scale + 24;
    let rgba = tex(w, h, |x, y| {
        // Border tube.
        if x < 3 || y < 3 || x >= w - 3 || y >= h - 3 {
            return [color[0] / 2, color[1] / 2, color[2] / 2, 255];
        }
        let lx = x as i32 - 12;
        let ly = y as i32 - 12;
        if lx >= 0 && ly >= 0 {
            let ci = (lx as u32 / char_w) as usize;
            if ci < text.len() {
                let gx = (lx as u32 % char_w) / scale;
                let gy = ly as u32 / scale;
                if gx < 5 && gy < 7 {
                    let row = glyph(text.chars().nth(ci).unwrap_or(' '))[gy as usize];
                    if row & (0x10 >> gx) != 0 {
                        return [color[0], color[1], color[2], 255];
                    }
                }
            }
        }
        [6, 6, 10, 255]
    });
    png(
        &format!("sign-{}.png", text.to_lowercase().replace(' ', "-")),
        w,
        h,
        rgba,
    )
}

// ---------------------------------------------------------------------
// Cars. Three original body styles sharing the paint/glass/trim/
// light/neon material set. Dimensions: length ~4.4, width 1.86,
// wheelbase 2.65 (axles at z = +/-1.325), wheel radius 0.34.
// ---------------------------------------------------------------------

const M_PAINT: usize = 0;
const M_GLASS: usize = 1;
const M_TRIM: usize = 2;
const M_HEAD: usize = 3;
const M_TAIL: usize = 4;
const M_NEON: usize = 5;
const M_CHROME: usize = 6;

fn car_materials() -> Vec<GlbMaterial> {
    vec![
        mat("paint", [1.0, 1.0, 1.0, 1.0], 0.55, 0.32),
        mat("glass", [0.05, 0.08, 0.14, 1.0], 0.9, 0.12),
        mat("trim", [0.04, 0.04, 0.05, 1.0], 0.2, 0.7),
        emissive_mat("headlight", [0.9, 0.92, 0.85, 1.0], [2.4, 2.3, 1.9]),
        emissive_mat("taillight", [0.35, 0.02, 0.03, 1.0], [2.2, 0.12, 0.18]),
        emissive_mat("neon", [0.05, 0.05, 0.05, 1.0], [1.0, 1.0, 1.0]),
        mat("chrome", [0.75, 0.78, 0.82, 1.0], 0.95, 0.18),
    ]
}

/// Shared car construction; `style`: 0 hatch, 1 coupe, 2 sedan.
fn car_glb(style: u8) -> Vec<u8> {
    let mut b = Builder::default();
    // Lower body + sills + bumpers.
    b.box_part(M_PAINT, [0.0, 0.52, 0.0], [1.82, 0.52, 4.35]);
    b.box_part(M_TRIM, [0.0, 0.30, 2.12], [1.86, 0.30, 0.28]); // front bumper
    b.box_part(M_TRIM, [0.0, 0.32, -2.12], [1.86, 0.34, 0.28]); // rear bumper
    b.box_part(M_TRIM, [0.0, 0.24, 0.0], [1.88, 0.16, 3.4]); // side skirts
                                                             // Hood panel.
    b.box_part(M_PAINT, [0.0, 0.80, 1.55], [1.70, 0.10, 1.15]);
    // Front fascia + grille + headlights.
    b.box_part(M_TRIM, [0.0, 0.62, 2.20], [1.30, 0.22, 0.06]);
    b.box_part(M_HEAD, [-0.62, 0.66, 2.20], [0.42, 0.14, 0.06]);
    b.box_part(M_HEAD, [0.62, 0.66, 2.20], [0.42, 0.14, 0.06]);
    // Taillight bar.
    b.box_part(M_TAIL, [0.0, 0.72, -2.20], [1.55, 0.13, 0.06]);
    // Exhausts.
    b.cylinder_x(M_CHROME, [-0.55, 0.28, -2.30], 0.055, 0.10, 10);
    b.cylinder_x(M_CHROME, [0.55, 0.28, -2.30], 0.055, 0.10, 10);
    // Underglow neon strip (slot colour) — visible at night.
    b.box_part(M_NEON, [0.0, 0.07, 0.0], [2.0, 0.05, 3.9]);
    // Wheel-arch darkness behind wheels.
    for (x, z) in [
        (-0.86, 1.325),
        (0.86, 1.325),
        (-0.86, -1.325),
        (0.86, -1.325),
    ] {
        b.box_part(M_TRIM, [x, 0.36, z], [0.16, 0.72, 0.86]);
    }
    match style {
        0 => {
            // Hatch: tall cabin, short rear deck, roof spoiler lip.
            b.box_part(M_GLASS, [0.0, 1.08, -0.25], [1.58, 0.52, 2.05]);
            b.box_part(M_PAINT, [0.0, 1.37, -0.30], [1.62, 0.08, 1.95]);
            b.wedge_rev(M_PAINT, [0.0, 1.02, 0.95], [1.58, 0.55, 0.75], 0.06);
            b.box_part(M_PAINT, [0.0, 0.86, -1.72], [1.74, 0.30, 0.85]);
            b.box_part(M_TRIM, [0.0, 1.44, -1.28], [1.50, 0.06, 0.34]);
        }
        1 => {
            // Coupe: low cabin set back, long hood, ducktail.
            b.box_part(M_GLASS, [0.0, 1.02, -0.55], [1.50, 0.44, 1.70]);
            b.box_part(M_PAINT, [0.0, 1.27, -0.60], [1.54, 0.08, 1.55]);
            b.wedge_rev(M_PAINT, [0.0, 0.96, 0.55], [1.50, 0.44, 0.85], 0.05);
            b.box_part(M_PAINT, [0.0, 0.84, -1.80], [1.76, 0.26, 0.80]);
            b.box_part(M_PAINT, [0.0, 1.00, -2.14], [1.66, 0.07, 0.22]);
        }
        _ => {
            // Sedan: three-box, upright cabin, trunk deck.
            b.box_part(M_GLASS, [0.0, 1.10, -0.15], [1.56, 0.54, 1.95]);
            b.box_part(M_PAINT, [0.0, 1.40, -0.18], [1.60, 0.08, 1.80]);
            b.wedge_rev(M_PAINT, [0.0, 1.04, 1.02], [1.56, 0.56, 0.70], 0.06);
            b.box_part(M_PAINT, [0.0, 0.88, -1.78], [1.76, 0.30, 0.82]);
            b.box_part(M_CHROME, [0.0, 0.62, 2.21], [0.9, 0.05, 0.04]);
        }
    }
    // Mirrors.
    b.box_part(M_PAINT, [-0.98, 1.02, 0.72], [0.16, 0.10, 0.22]);
    b.box_part(M_PAINT, [0.98, 1.02, 0.72], [0.16, 0.10, 0.22]);
    let name = ["car-hatch", "car-coupe", "car-sedan"][style as usize];
    b.finish(name, car_materials())
}

/// Wheel: tire + rim in the paint slot (garage rim colour).
/// Style: 0 five-spoke, 1 mesh, 2 dish. Axis along X, radius
/// 0.34 (vehicle::WHEEL_RADIUS), width 0.27.
fn wheel_glb(style: u8) -> Vec<u8> {
    let mut b = Builder::default();
    b.cylinder_x(0, [0.0, 0.0, 0.0], 0.34, 0.27, 20); // tire
    b.cylinder_x(1, [0.0, 0.0, 0.0], 0.215, 0.285, 20); // rim barrel
    match style {
        0 => {
            for i in 0..5 {
                let a = i as f32 / 5.0 * std::f32::consts::TAU;
                let (y, z) = (a.sin() * 0.11, a.cos() * 0.11);
                b.box_part(1, [0.0, y, z], [0.30, 0.09, 0.09]);
            }
        }
        1 => {
            for i in 0..10 {
                let a = i as f32 / 10.0 * std::f32::consts::TAU;
                let (y, z) = (a.sin() * 0.12, a.cos() * 0.12);
                b.box_part(1, [0.0, y, z], [0.30, 0.045, 0.045]);
            }
        }
        _ => {
            b.cylinder_x(1, [0.0, 0.0, 0.0], 0.19, 0.30, 20);
            b.cylinder_x(0, [0.0, 0.0, 0.0], 0.07, 0.32, 12);
        }
    }
    b.cylinder_x(2, [0.0, 0.0, 0.0], 0.055, 0.31, 10); // hub
    let materials = vec![
        mat("tire", [0.03, 0.03, 0.035, 1.0], 0.0, 0.92),
        mat("paint", [1.0, 1.0, 1.0, 1.0], 0.85, 0.25),
        mat("chrome", [0.75, 0.78, 0.82, 1.0], 0.95, 0.18),
    ];
    b.finish(&format!("wheel-{style}"), materials)
}

/// Spoilers (garage body kit): 0 GT wing, 1 lip. Mounted at the
/// rear deck by the game (instance offset), paint slot.
fn spoiler_glb(style: u8) -> Vec<u8> {
    let mut b = Builder::default();
    if style == 0 {
        b.box_part(0, [-0.55, 0.16, 0.0], [0.07, 0.32, 0.30]);
        b.box_part(0, [0.55, 0.16, 0.0], [0.07, 0.32, 0.30]);
        b.box_part(0, [0.0, 0.36, 0.0], [1.72, 0.06, 0.42]);
        b.box_part(1, [-0.88, 0.30, 0.0], [0.04, 0.24, 0.46]);
        b.box_part(1, [0.88, 0.30, 0.0], [0.04, 0.24, 0.46]);
    } else {
        b.box_part(0, [0.0, 0.05, 0.0], [1.70, 0.09, 0.34]);
    }
    let materials = vec![
        mat("paint", [1.0, 1.0, 1.0, 1.0], 0.55, 0.32),
        mat("trim", [0.04, 0.04, 0.05, 1.0], 0.2, 0.7),
    ];
    b.finish(&format!("spoiler-{style}"), materials)
}

// ---------------------------------------------------------------------
// City props.
// ---------------------------------------------------------------------

/// Building: 24 x 36 x 24 authored, instance scale3 to lot size.
/// Facade on sides, dark roof, parapet + rooftop box + antenna
/// light (emissive red dot material).
fn building_glb(variant: u8) -> Vec<u8> {
    let mut b = Builder::default();
    let (base_tex, lit_tex) = building_textures(variant);
    // Sides as explicit quads so UVs run 0..1 up the facade.
    let (hw, hd, h) = (12.0f32, 12.0f32, 36.0f32);
    b.quad(
        0,
        [[-hw, 0.0, hd], [hw, 0.0, hd], [hw, h, hd], [-hw, h, hd]],
        [0.0, 0.0, 1.0],
    );
    b.quad(
        0,
        [[hw, 0.0, -hd], [-hw, 0.0, -hd], [-hw, h, -hd], [hw, h, -hd]],
        [0.0, 0.0, -1.0],
    );
    b.quad(
        0,
        [[hw, 0.0, hd], [hw, 0.0, -hd], [hw, h, -hd], [hw, h, hd]],
        [1.0, 0.0, 0.0],
    );
    b.quad(
        0,
        [[-hw, 0.0, -hd], [-hw, 0.0, hd], [-hw, h, hd], [-hw, h, -hd]],
        [-1.0, 0.0, 0.0],
    );
    b.box_part(1, [0.0, h + 0.15, 0.0], [24.4, 0.3, 24.4]); // parapet slab
    b.box_part(1, [4.0, h + 1.1, -3.0], [7.0, 1.9, 6.0]); // rooftop plant
    b.box_part(2, [-6.0, h + 2.6, 5.0], [0.18, 5.2, 0.18]); // antenna
    b.box_part(3, [-6.0, h + 5.3, 5.0], [0.42, 0.42, 0.42]); // beacon
                                                             // Ground-floor entrance glow on +Z face.
    b.box_part(4, [0.0, 1.5, hd + 0.06], [5.0, 3.0, 0.12]);
    let mut facade = mat("facade", [1.0, 1.0, 1.0, 1.0], 0.05, 0.85);
    facade.png_texture = Some(base_tex);
    facade.emissive = [1.35, 1.35, 1.35];
    facade.emissive_png_texture = Some(lit_tex);
    let materials = vec![
        facade,
        mat("roof", [0.07, 0.07, 0.09, 1.0], 0.0, 0.95),
        mat("antenna", [0.16, 0.17, 0.2, 1.0], 0.6, 0.5),
        emissive_mat("beacon", [0.3, 0.02, 0.02, 1.0], [2.6, 0.15, 0.15]),
        emissive_mat("shopfront", [0.10, 0.12, 0.14, 1.0], [0.16, 0.20, 0.26]),
    ];
    b.finish(&format!("building-{variant}"), materials)
}

fn road_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.ground(0, [0.0, 0.0, 0.0], 16.0, 76.0);
    let mut m = mat("road", [1.0, 1.0, 1.0, 1.0], 0.0, 0.94);
    m.png_texture = Some(road_texture());
    b.finish("road", vec![m])
}

fn intersection_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.ground(0, [0.0, 0.0, 0.0], 16.0, 16.0);
    let mut m = mat("intersection", [1.0, 1.0, 1.0, 1.0], 0.0, 0.94);
    m.png_texture = Some(intersection_texture());
    b.finish("intersection", vec![m])
}

fn block_base_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_part(0, [0.0, 0.06, 0.0], [60.0, 0.12, 60.0]);
    let mut m = mat("sidewalk", [1.0, 1.0, 1.0, 1.0], 0.0, 0.95);
    m.png_texture = Some(sidewalk_texture());
    b.finish("block-base", vec![m])
}

fn plaza_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.ground(0, [0.0, 0.02, 0.0], 60.0, 60.0);
    let mut m = mat("plaza", [1.0, 1.0, 1.0, 1.0], 0.0, 0.92);
    m.png_texture = Some(plaza_texture());
    b.finish("plaza", vec![m])
}

fn ground_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.ground(0, [0.0, -0.05, 0.0], 620.0, 620.0);
    b.finish(
        "ground",
        vec![mat("ground", [0.05, 0.055, 0.07, 1.0], 0.0, 1.0)],
    )
}

fn streetlight_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.cylinder_x(0, [0.0, 3.25, 0.0], 0.09, 0.18, 8); // pole (approx)
    b.box_part(0, [0.0, 3.25, 0.0], [0.16, 6.5, 0.16]);
    b.box_part(0, [0.0, 6.45, 0.85], [0.12, 0.12, 1.9]); // arm toward +Z
    b.box_part(1, [0.0, 6.38, 1.72], [0.34, 0.14, 0.72]); // lamp head
    let materials = vec![
        mat("pole", [0.14, 0.15, 0.18, 1.0], 0.7, 0.45),
        emissive_mat("lamp", [0.9, 0.8, 0.6, 1.0], [3.2, 2.5, 1.5]),
    ];
    b.finish("streetlight", materials)
}

fn sign_glb(variant: u8) -> Vec<u8> {
    // Original business names for the district.
    let (text, color) = [
        ("NOODLE BAR", [255, 92, 168]),
        ("HOTEL SEVYN", [92, 225, 255]),
        ("RAMEN 24H", [255, 196, 64]),
        ("CLUB NOVA", [167, 139, 250]),
    ][variant as usize % 4];
    let mut b = Builder::default();
    b.box_part(1, [0.0, 0.0, -0.09], [7.2, 2.1, 0.18]);
    b.plane_z(0, [0.0, 0.0, 0.01], 7.0, 1.95);
    let mut sign = emissive_mat("sign", [0.05, 0.05, 0.06, 1.0], [1.6, 1.6, 1.6]);
    sign.emissive_png_texture = Some(sign_texture(text, color));
    sign.double_sided = true;
    let materials = vec![sign, mat("sign-back", [0.06, 0.06, 0.08, 1.0], 0.3, 0.7)];
    b.finish(&format!("sign-{variant}"), materials)
}

fn billboard_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_part(1, [-4.5, 3.0, 0.0], [0.35, 6.0, 0.35]);
    b.box_part(1, [4.5, 3.0, 0.0], [0.35, 6.0, 0.35]);
    b.box_part(1, [0.0, 8.2, -0.12], [13.4, 4.3, 0.24]);
    b.plane_z(0, [0.0, 8.2, 0.01], 13.0, 4.0);
    let mut panel = emissive_mat("billboard", [0.05, 0.05, 0.08, 1.0], [1.35, 1.35, 1.35]);
    panel.emissive_png_texture = Some(sign_texture("SEVYN UNDERGROUND", [34, 211, 238]));
    panel.double_sided = true;
    let materials = vec![panel, mat("frame", [0.10, 0.11, 0.14, 1.0], 0.6, 0.5)];
    b.finish("billboard", materials)
}

/// Checkpoint arch: posts + glowing top bar (neon slot so race
/// colour rides the instance), 14 m span, 6 m tall.
fn arch_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_part(1, [-7.0, 3.0, 0.0], [0.55, 6.0, 0.55]);
    b.box_part(1, [7.0, 3.0, 0.0], [0.55, 6.0, 0.55]);
    b.box_part(0, [0.0, 6.15, 0.0], [14.6, 0.65, 0.65]);
    b.box_part(0, [-7.0, 3.0, 0.32], [0.18, 6.0, 0.12]);
    b.box_part(0, [7.0, 3.0, 0.32], [0.18, 6.0, 0.12]);
    let materials = vec![
        emissive_mat("neon", [0.05, 0.05, 0.05, 1.0], [1.0, 1.0, 1.0]),
        mat("arch-post", [0.09, 0.10, 0.13, 1.0], 0.6, 0.45),
    ];
    b.finish("arch", materials)
}

fn cone_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_part(0, [0.0, 0.03, 0.0], [0.42, 0.06, 0.42]);
    // Cone as stacked cylinders (axis X approx: rotate by using
    // boxes is worse; cylinder_x axis is X so build with wedge
    // stack of boxes tapering).
    b.box_part(0, [0.0, 0.18, 0.0], [0.34, 0.24, 0.34]);
    b.box_part(1, [0.0, 0.36, 0.0], [0.26, 0.12, 0.26]);
    b.box_part(0, [0.0, 0.52, 0.0], [0.16, 0.22, 0.16]);
    let materials = vec![
        emissive_mat("cone", [0.85, 0.32, 0.05, 1.0], [0.35, 0.10, 0.01]),
        mat("cone-band", [0.9, 0.9, 0.9, 1.0], 0.0, 0.5),
    ];
    b.finish("cone", materials)
}

fn barrier_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_part(0, [0.0, 0.55, 0.0], [2.4, 0.85, 0.45]);
    b.box_part(1, [0.0, 0.82, 0.24], [2.4, 0.22, 0.03]);
    b.box_part(1, [0.0, 0.82, -0.24], [2.4, 0.22, 0.03]);
    let materials = vec![
        mat("barrier", [0.55, 0.57, 0.60, 1.0], 0.0, 0.9),
        emissive_mat("barrier-stripe", [0.9, 0.45, 0.05, 1.0], [0.5, 0.2, 0.02]),
    ];
    b.finish("barrier", materials)
}

/// Launch ramp matching city::Ramp defaults (13 x 7 x 2.4),
/// rising toward +Z.
fn ramp_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.wedge(0, [0.0, 1.2, 0.0], [7.0, 2.4, 13.0], 0.02);
    b.box_part(1, [0.0, 2.42, 6.35], [7.0, 0.10, 0.35]); // lip stripe
    let materials = vec![
        mat("ramp", [0.16, 0.17, 0.20, 1.0], 0.55, 0.5),
        emissive_mat("ramp-lip", [0.95, 0.75, 0.1, 1.0], [0.9, 0.65, 0.08]),
    ];
    b.finish("ramp", materials)
}

/// Collectible neon shard: octahedron, neon slot.
fn shard_glb() -> Vec<u8> {
    let mut b = Builder::default();
    let top = [0.0, 0.75, 0.0];
    let bottom = [0.0, -0.75, 0.0];
    let ring = [
        [0.42, 0.0, 0.0],
        [0.0, 0.0, 0.42],
        [-0.42, 0.0, 0.0],
        [0.0, 0.0, -0.42],
    ];
    for i in 0..4 {
        let a = ring[i];
        let c = ring[(i + 1) % 4];
        let (_, verts, indices) = b.prim(0);
        let base = verts.len() as u32;
        for p in [top, a, c] {
            verts.push(MeshVertex {
                pos: p,
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
        let base = verts.len() as u32;
        for p in [bottom, c, a] {
            verts.push(MeshVertex {
                pos: p,
                normal: [0.0, -1.0, 0.0],
                uv: [0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    let materials = vec![emissive_mat(
        "neon",
        [0.05, 0.05, 0.05, 1.0],
        [1.0, 1.0, 1.0],
    )];
    b.finish("shard", materials)
}

/// Perimeter wall segment (instance scale3 stretches it).
fn wall_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_part(0, [0.0, 2.2, 0.0], [38.0, 4.4, 1.2]);
    b.box_part(1, [0.0, 4.55, 0.0], [38.0, 0.30, 1.35]); // neon cap
    let materials = vec![
        mat("wall", [0.10, 0.11, 0.14, 1.0], 0.2, 0.85),
        emissive_mat("neon", [0.05, 0.05, 0.05, 1.0], [1.0, 1.0, 1.0]),
    ];
    b.finish("wall", materials)
}

/// Every Underground model: (file name, GLB bytes). The example
/// writes them; tests load them through the real glTF pipeline.
pub fn underground_models() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("car-hatch.glb", car_glb(0)),
        ("car-coupe.glb", car_glb(1)),
        ("car-sedan.glb", car_glb(2)),
        ("wheel-0.glb", wheel_glb(0)),
        ("wheel-1.glb", wheel_glb(1)),
        ("wheel-2.glb", wheel_glb(2)),
        ("spoiler-0.glb", spoiler_glb(0)),
        ("spoiler-1.glb", spoiler_glb(1)),
        ("building-0.glb", building_glb(0)),
        ("building-1.glb", building_glb(1)),
        ("building-2.glb", building_glb(2)),
        ("building-3.glb", building_glb(3)),
        ("road.glb", road_glb()),
        ("intersection.glb", intersection_glb()),
        ("block-base.glb", block_base_glb()),
        ("plaza.glb", plaza_glb()),
        ("ground.glb", ground_glb()),
        ("streetlight.glb", streetlight_glb()),
        ("sign-0.glb", sign_glb(0)),
        ("sign-1.glb", sign_glb(1)),
        ("sign-2.glb", sign_glb(2)),
        ("sign-3.glb", sign_glb(3)),
        ("billboard.glb", billboard_glb()),
        ("arch.glb", arch_glb()),
        ("cone.glb", cone_glb()),
        ("barrier.glb", barrier_glb()),
        ("ramp.glb", ramp_glb()),
        ("shard.glb", shard_glb()),
        ("wall.glb", wall_glb()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_model_loads_through_the_real_loader() {
        for (name, bytes) in underground_models() {
            let model = crate::gltf::load_model_embedded(name, &bytes)
                .unwrap_or_else(|e| panic!("{name} loads: {e}"));
            assert!(model.triangle_count() > 0, "{name} has triangles");
            assert!(
                bytes.len() < 400_000,
                "{name} stays bundle-small: {}",
                bytes.len()
            );
        }
    }

    #[test]
    fn cars_have_paint_and_neon_slots_and_real_size() {
        for name in ["car-hatch.glb", "car-coupe.glb", "car-sedan.glb"] {
            let bytes = underground_models()
                .into_iter()
                .find(|(n, _)| *n == name)
                .unwrap()
                .1;
            let model = crate::gltf::load_model_embedded(name, &bytes).unwrap();
            assert!(
                model.meshes.iter().any(|m| m.paint_slot == 1),
                "{name} paint slot"
            );
            assert!(
                model.meshes.iter().any(|m| m.paint_slot == 2),
                "{name} neon slot"
            );
            let size = model.bounds.size();
            assert!(size[2] > 4.2 && size[2] < 4.8, "{name} length {}", size[2]);
            assert!(size[0] > 1.8 && size[0] < 2.2, "{name} width {}", size[0]);
            assert!(size[1] > 1.2 && size[1] < 1.6, "{name} height {}", size[1]);
            // Nose is +Z: headlights sit at max z.
            assert!(model.bounds.max[2] > 2.15);
        }
        // Wheel radius matches the physics constant.
        let wheel = underground_models()
            .into_iter()
            .find(|(n, _)| *n == "wheel-0.glb")
            .unwrap()
            .1;
        let model = crate::gltf::load_model_embedded("wheel-0.glb", &wheel).unwrap();
        let size = model.bounds.size();
        assert!((size[1] - crate::vehicle::WHEEL_RADIUS * 2.0).abs() < 0.02);
    }

    #[test]
    fn buildings_carry_emissive_window_textures() {
        let bytes = underground_models()
            .into_iter()
            .find(|(n, _)| *n == "building-0.glb")
            .unwrap()
            .1;
        let model = crate::gltf::load_model_embedded("building-0.glb", &bytes).unwrap();
        let facade = model
            .meshes
            .iter()
            .find(|m| m.material_name == "facade")
            .expect("facade mesh");
        // Texture decode needs the `textures` feature (daemon
        // build); core builds keep the images embedded — assert
        // presence in the GLB either way, decode when available.
        let glb_text = String::from_utf8_lossy(&bytes);
        assert!(
            glb_text.contains("facade-0.png"),
            "base facade image embedded"
        );
        assert!(
            glb_text.contains("facade-0-lit.png"),
            "lit windows image embedded"
        );
        assert!(facade.emissive[0] > 1.0, "emissive factor drives windows");
        let Some(emissive) = facade.emissive_texture.as_ref() else {
            return; // core build: decode proven by wgpu-feature CI
        };
        // Some windows lit, most of the facade dark.
        let lit = emissive
            .rgba
            .chunks_exact(4)
            .filter(|p| p[0] > 80 || p[1] > 80)
            .count();
        let total = emissive.rgba.len() / 4;
        assert!(
            lit > total / 20 && lit < total / 2,
            "lit fraction {lit}/{total}"
        );
    }
}
