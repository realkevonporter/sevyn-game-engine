//! Procedurally authored Sevyn Underground models — realism
//! pass (2026-12-26, Kevon: "more realistic like nfsu2").
//! Every car, building, road tile, sign and prop is original
//! geometry + generated PBR textures written here — no external
//! assets, no real car designs, no borrowed signage, no EA IP.
//! Cars are authored nose +Z (vehicle.rs heading convention),
//! origin at ground centre between the axles; wheels are
//! separate models so they spin/steer and swap in the garage.
//! "paint" and "neon" material names are the per-instance
//! colour slots (mesh.rs paint_slot).
//!
//! Realism pass: lofted smooth-shaded car bodies with wheel
//! arches, interior behind tinted glass, detailed wheels with
//! brake discs/calipers, 256px procedural albedo + normal +
//! metallic-roughness maps (wet asphalt aggregate + puddle
//! masks, concrete, facades with storefronts, paint flake,
//! tire tread), detailed city props (traffic lights,
//! storefronts, benches, planters, hydrants, dumpsters,
//! bus stops), headlight glow cones and a skyline backdrop.
//!
//! `examples/gen_underground.rs` writes assets/underground/*.glb;
//! the SevynOS bundle stages the same files (hash-verified in
//! make-bundles.py) and sevyn-gamed renders them.

use crate::gltf::{write_glb_scene, GlbMaterial, GlbMesh, GlbNode, GlbPrim, GlbScene};
use crate::mesh::MeshVertex;
use crate::Rng;

// ---------------------------------------------------------------------
// Geometry builder: boxes / wedges / cylinders / lofts / rotated
// boxes grouped by material index into one mesh's primitives.
// ---------------------------------------------------------------------

#[derive(Default)]
struct Builder {
    prims: Vec<(usize, Vec<MeshVertex>, Vec<u32>)>,
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-6);
    [a[0] / l, a[1] / l, a[2] / l]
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

    /// Quad with computed flat normal (winding = outward).
    fn quad_auto(&mut self, material: usize, corners: [[f32; 3]; 4]) {
        let n = norm3(cross3(
            sub3(corners[1], corners[0]),
            sub3(corners[3], corners[0]),
        ));
        self.quad(material, corners, n);
    }

    fn tri(&mut self, material: usize, corners: [[f32; 3]; 3]) {
        let n = norm3(cross3(
            sub3(corners[1], corners[0]),
            sub3(corners[2], corners[0]),
        ));
        let (_, verts, indices) = self.prim(material);
        let base = verts.len() as u32;
        for pos in corners {
            verts.push(MeshVertex {
                pos,
                normal: n,
                uv: [0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    /// Axis-aligned box. UVs 0..1 per face.
    fn box_part(&mut self, material: usize, center: [f32; 3], size: [f32; 3]) {
        let (x0, x1) = (center[0] - size[0] / 2.0, center[0] + size[0] / 2.0);
        let (y0, y1) = (center[1] - size[1] / 2.0, center[1] + size[1] / 2.0);
        let (z0, z1) = (center[2] - size[2] / 2.0, center[2] + size[2] / 2.0);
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

    /// Box rotated by Euler angles (pitch X, yaw Y, roll Z,
    /// radians) around its centre — awnings, pillars, spokes,
    /// diffuser fins, mirror stalks.
    fn box_rot(&mut self, material: usize, center: [f32; 3], size: [f32; 3], euler: [f32; 3]) {
        let (sx, cx) = euler[0].sin_cos();
        let (sy, cy) = euler[1].sin_cos();
        let (sz, cz) = euler[2].sin_cos();
        let rot = |p: [f32; 3]| -> [f32; 3] {
            // roll Z, then pitch X, then yaw Y
            let (x, y, z) = (p[0] * cz - p[1] * sz, p[0] * sz + p[1] * cz, p[2]);
            let (x, y, z) = (x, y * cx - z * sx, y * sx + z * cx);
            let (x, y, z) = (x * cy + z * sy, y, -x * sy + z * cy);
            [center[0] + x, center[1] + y, center[2] + z]
        };
        let (hx, hy, hz) = (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0);
        let c = [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ];
        let faces = [
            [4, 5, 6, 7],
            [1, 0, 3, 2],
            [5, 1, 2, 6],
            [0, 4, 7, 3],
            [7, 6, 2, 3],
            [0, 1, 5, 4],
        ];
        for f in faces {
            self.quad_auto(
                material,
                [rot(c[f[0]]), rot(c[f[1]]), rot(c[f[2]]), rot(c[f[3]])],
            );
        }
    }

    /// Tapered box: top face scaled by (tx, tz) relative to the
    /// bottom — seats, lamp heads, planters, spoilers.
    fn box_taper(
        &mut self,
        material: usize,
        center: [f32; 3],
        size: [f32; 3],
        top_scale: [f32; 2],
    ) {
        let (hx, hy, hz) = (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0);
        let (tx, tz) = (hx * top_scale[0], hz * top_scale[1]);
        let b = [
            [center[0] - hx, center[1] - hy, center[2] - hz],
            [center[0] + hx, center[1] - hy, center[2] - hz],
            [center[0] + hx, center[1] - hy, center[2] + hz],
            [center[0] - hx, center[1] - hy, center[2] + hz],
        ];
        let t = [
            [center[0] - tx, center[1] + hy, center[2] - tz],
            [center[0] + tx, center[1] + hy, center[2] - tz],
            [center[0] + tx, center[1] + hy, center[2] + tz],
            [center[0] - tx, center[1] + hy, center[2] + tz],
        ];
        self.quad_auto(material, [b[3], b[2], t[2], t[3]]);
        self.quad_auto(material, [b[1], b[0], t[0], t[1]]);
        self.quad_auto(material, [b[2], b[1], t[1], t[2]]);
        self.quad_auto(material, [b[0], b[3], t[3], t[0]]);
        self.quad_auto(material, [t[3], t[2], t[1], t[0]]);
        self.quad_auto(material, [b[0], b[1], b[2], b[3]]);
    }

    /// Wedge rising toward +Z: footprint size[0] x size[2],
    /// height size[1] at the +Z edge, `low` at the -Z edge.
    fn wedge(&mut self, material: usize, center: [f32; 3], size: [f32; 3], low: f32) {
        let (x0, x1) = (center[0] - size[0] / 2.0, center[0] + size[0] / 2.0);
        let y0 = center[1] - size[1] / 2.0;
        let y_top = center[1] + size[1] / 2.0;
        let y_low = y0 + low;
        let (z0, z1) = (center[2] - size[2] / 2.0, center[2] + size[2] / 2.0);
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
        self.quad_auto(
            material,
            [[x1, y0, z0], [x1, y0, z1], [x1, y_top, z1], [x1, y_low, z0]],
        );
        self.quad_auto(
            material,
            [[x0, y0, z1], [x0, y0, z0], [x0, y_low, z0], [x0, y_top, z1]],
        );
        self.quad(
            material,
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
        );
    }

    /// Cylinder axis X (wheels): tread material on the barrel
    /// (u wraps `u_repeat` times), cap material on the sides
    /// (radial UVs for sidewall / brake-disc textures).
    #[allow(clippy::too_many_arguments)]
    fn cylinder_x2(
        &mut self,
        barrel_mat: usize,
        cap_mat: usize,
        center: [f32; 3],
        radius: f32,
        width: f32,
        segments: usize,
        u_repeat: f32,
    ) {
        let (x0, x1) = (center[0] - width / 2.0, center[0] + width / 2.0);
        for i in 0..segments {
            let a0 = i as f32 / segments as f32 * std::f32::consts::TAU;
            let a1 = (i + 1) as f32 / segments as f32 * std::f32::consts::TAU;
            let (s0, c0) = (a0.sin(), a0.cos());
            let (s1, c1) = (a1.sin(), a1.cos());
            let n = norm3([0.0, (s0 + s1) / 2.0, (c0 + c1) / 2.0]);
            let (u0, u1) = (
                i as f32 / segments as f32 * u_repeat,
                (i + 1) as f32 / segments as f32 * u_repeat,
            );
            self.quad_uv(
                barrel_mat,
                [
                    [x0, center[1] + radius * s0, center[2] + radius * c0],
                    [x1, center[1] + radius * s0, center[2] + radius * c0],
                    [x1, center[1] + radius * s1, center[2] + radius * c1],
                    [x0, center[1] + radius * s1, center[2] + radius * c1],
                ],
                n,
                [[u0, 1.0], [u0, 0.0], [u1, 0.0], [u1, 1.0]],
            );
            for (x, flip) in [(x1, false), (x0, true)] {
                let (_, verts, indices) = self.prim(cap_mat);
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

    fn cylinder_x(
        &mut self,
        material: usize,
        center: [f32; 3],
        radius: f32,
        width: f32,
        segments: usize,
    ) {
        self.cylinder_x2(material, material, center, radius, width, segments, 1.0);
    }

    /// Cylinder axis Y (poles, hydrant, bollards), optional taper.
    fn cylinder_y(
        &mut self,
        material: usize,
        center: [f32; 3],
        r_bottom: f32,
        r_top: f32,
        height: f32,
        segments: usize,
    ) {
        let (y0, y1) = (center[1] - height / 2.0, center[1] + height / 2.0);
        for i in 0..segments {
            let a0 = i as f32 / segments as f32 * std::f32::consts::TAU;
            let a1 = (i + 1) as f32 / segments as f32 * std::f32::consts::TAU;
            let (s0, c0) = (a0.sin(), a0.cos());
            let (s1, c1) = (a1.sin(), a1.cos());
            let n = norm3([(s0 + s1) / 2.0, 0.0, (c0 + c1) / 2.0]);
            self.quad(
                material,
                [
                    [center[0] + r_bottom * s0, y0, center[2] + r_bottom * c0],
                    [center[0] + r_bottom * s1, y0, center[2] + r_bottom * c1],
                    [center[0] + r_top * s1, y1, center[2] + r_top * c1],
                    [center[0] + r_top * s0, y1, center[2] + r_top * c0],
                ],
                n,
            );
            // Top cap fan.
            self.tri(
                material,
                [
                    [center[0], y1, center[2]],
                    [center[0] + r_top * s1, y1, center[2] + r_top * c1],
                    [center[0] + r_top * s0, y1, center[2] + r_top * c0],
                ],
            );
        }
    }

    /// Cylinder axis Z (exhaust tips, lamp arms).
    fn cylinder_z(
        &mut self,
        material: usize,
        center: [f32; 3],
        radius: f32,
        length: f32,
        segments: usize,
    ) {
        let (z0, z1) = (center[2] - length / 2.0, center[2] + length / 2.0);
        for i in 0..segments {
            let a0 = i as f32 / segments as f32 * std::f32::consts::TAU;
            let a1 = (i + 1) as f32 / segments as f32 * std::f32::consts::TAU;
            let (s0, c0) = (a0.sin(), a0.cos());
            let (s1, c1) = (a1.sin(), a1.cos());
            let n = norm3([(s0 + s1) / 2.0, (c0 + c1) / 2.0, 0.0]);
            self.quad(
                material,
                [
                    [center[0] + radius * s0, center[1] + radius * c0, z0],
                    [center[0] + radius * s1, center[1] + radius * c1, z0],
                    [center[0] + radius * s1, center[1] + radius * c1, z1],
                    [center[0] + radius * s0, center[1] + radius * c0, z1],
                ],
                n,
            );
            self.tri(
                material,
                [
                    [center[0], center[1], z1],
                    [center[0] + radius * s0, center[1] + radius * c0, z1],
                    [center[0] + radius * s1, center[1] + radius * c1, z1],
                ],
            );
        }
    }

    /// Lofted smooth-shaded body: cross-sections along Z. Each
    /// section is (z, half-profile points (x>=0, y) from bottom
    /// centre to top centre); the profile mirrors to -X. Vertex
    /// normals are averaged across faces — sculpted panels, not
    /// boxes. End caps fan to the section centroid.
    fn loft(&mut self, material: usize, sections: &[(f32, Vec<(f32, f32)>)]) {
        // Full ring per section: right profile bottom->top, then
        // left profile top->bottom (excluding centre duplicates).
        let rings: Vec<Vec<[f32; 3]>> = sections
            .iter()
            .map(|(z, profile)| {
                let mut ring: Vec<[f32; 3]> = profile.iter().map(|(x, y)| [*x, *y, *z]).collect();
                for (x, y) in profile.iter().rev() {
                    if *x > 0.001 {
                        ring.push([-x, *y, *z]);
                    }
                }
                ring
            })
            .collect();
        let ring_len = rings[0].len();
        // Build indexed geometry locally, smooth normals, then
        // append to the material prim.
        let mut verts: Vec<MeshVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        for (si, ring) in rings.iter().enumerate() {
            for (pi, pos) in ring.iter().enumerate() {
                verts.push(MeshVertex {
                    pos: *pos,
                    normal: [0.0, 1.0, 0.0],
                    uv: [pi as f32 / ring_len as f32 * 2.0, si as f32 * 0.35],
                });
            }
        }
        for si in 0..rings.len() - 1 {
            for pi in 0..ring_len {
                let pj = (pi + 1) % ring_len;
                let a = (si * ring_len + pi) as u32;
                let b = (si * ring_len + pj) as u32;
                let c = ((si + 1) * ring_len + pj) as u32;
                let d = ((si + 1) * ring_len + pi) as u32;
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        // End caps (flat fans, own vertices so normals stay flat).
        for (si, flip) in [(0usize, true), (rings.len() - 1, false)] {
            let ring = &rings[si];
            let centroid = [
                ring.iter().map(|p| p[0]).sum::<f32>() / ring.len() as f32,
                ring.iter().map(|p| p[1]).sum::<f32>() / ring.len() as f32,
                ring[0][2],
            ];
            let base = verts.len() as u32;
            verts.push(MeshVertex {
                pos: centroid,
                normal: [0.0, 0.0, if flip { -1.0 } else { 1.0 }],
                uv: [0.5, 0.5],
            });
            for pos in ring {
                verts.push(MeshVertex {
                    pos: *pos,
                    normal: [0.0, 0.0, if flip { -1.0 } else { 1.0 }],
                    uv: [0.5 + pos[0] * 0.25, 0.5 - pos[1] * 0.25],
                });
            }
            for pi in 0..ring_len {
                let pj = (pi + 1) % ring_len;
                if flip {
                    indices.extend_from_slice(&[base, base + 1 + pj as u32, base + 1 + pi as u32]);
                } else {
                    indices.extend_from_slice(&[base, base + 1 + pi as u32, base + 1 + pj as u32]);
                }
            }
        }
        // Smooth normals for the lofted surface (not caps).
        let surface_verts = rings.len() * ring_len;
        let mut accum = vec![[0.0f32; 3]; verts.len()];
        for tri in indices.chunks_exact(3) {
            let (a, b, c) = (
                verts[tri[0] as usize].pos,
                verts[tri[1] as usize].pos,
                verts[tri[2] as usize].pos,
            );
            let n = cross3(sub3(b, a), sub3(c, a));
            for idx in tri {
                let acc = &mut accum[*idx as usize];
                acc[0] += n[0];
                acc[1] += n[1];
                acc[2] += n[2];
            }
        }
        for i in 0..surface_verts {
            verts[i].normal = norm3(accum[i]);
        }
        let (_, my_verts, my_indices) = self.prim(material);
        let base = my_verts.len() as u32;
        my_verts.extend(verts);
        my_indices.extend(indices.iter().map(|i| i + base));
    }

    /// Icosahedron blob (shrubs, rocks) with jittered radius.
    fn blob(&mut self, material: usize, center: [f32; 3], radius: f32, seed: u32) {
        let t = (1.0 + 5.0f32.sqrt()) / 2.0;
        let raw = [
            [-1.0, t, 0.0],
            [1.0, t, 0.0],
            [-1.0, -t, 0.0],
            [1.0, -t, 0.0],
            [0.0, -1.0, t],
            [0.0, 1.0, t],
            [0.0, -1.0, -t],
            [0.0, 1.0, -t],
            [t, 0.0, -1.0],
            [t, 0.0, 1.0],
            [-t, 0.0, -1.0],
            [-t, 0.0, 1.0],
        ];
        let faces = [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        let mut rng = Rng(seed);
        let jitter: Vec<f32> = (0..12).map(|_| 0.82 + rng.next_f32() * 0.36).collect();
        let pt = |i: usize| -> [f32; 3] {
            let n = norm3(raw[i]);
            [
                center[0] + n[0] * radius * jitter[i],
                center[1] + n[1] * radius * jitter[i] * 0.82,
                center[2] + n[2] * radius * jitter[i],
            ]
        };
        for f in faces {
            self.tri(material, [pt(f[0]), pt(f[1]), pt(f[2])]);
        }
    }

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

    fn ground(&mut self, material: usize, center: [f32; 3], w: f32, d: f32) {
        self.ground_uv(material, center, w, d, 1.0);
    }

    fn ground_uv(&mut self, material: usize, center: [f32; 3], w: f32, d: f32, uv_repeat: f32) {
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
            [
                [0.0, uv_repeat],
                [uv_repeat, uv_repeat],
                [uv_repeat, 0.0],
                [0.0, 0.0],
            ],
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
// Generated PBR textures (RGBA -> PNG). All patterns original.
// Albedo + tangent-space normal + metallic-roughness (G=rough,
// B=metal) triples for the hero surfaces.
// ---------------------------------------------------------------------

fn png(name: &str, w: u32, h: u32, mut rgba: Vec<u8>) -> (String, Vec<u8>) {
    // Quantize RGB to steps of 4: procedural noise otherwise
    // defeats deflate; the step is invisible on night surfaces
    // and cuts GLB size several-fold.
    for px in rgba.chunks_exact_mut(4) {
        for c in px.iter_mut().take(3) {
            *c = (*c / 4) * 4;
        }
    }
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

/// Deterministic value-noise hash (tileable when coords wrap at
/// the lattice period the caller chooses).
fn hash2i(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = seed ^ (x as u32).wrapping_mul(0x9e37_79b1) ^ (y as u32).wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    (h & 0xffff) as f32 / 65535.0
}

fn vnoise(x: f32, y: f32, seed: u32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (xf, yf) = (x - xi as f32, y - yi as f32);
    let (u, v) = (xf * xf * (3.0 - 2.0 * xf), yf * yf * (3.0 - 2.0 * yf));
    let a = hash2i(xi, yi, seed);
    let b = hash2i(xi + 1, yi, seed);
    let c = hash2i(xi, yi + 1, seed);
    let d = hash2i(xi + 1, yi + 1, seed);
    a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v
}

fn fbm(x: f32, y: f32, seed: u32) -> f32 {
    vnoise(x, y, seed) * 0.55
        + vnoise(x * 2.13, y * 2.13, seed ^ 0x51) * 0.28
        + vnoise(x * 4.41, y * 4.41, seed ^ 0xa7) * 0.17
}

/// Height field -> tangent-space normal map (wrapping edges).
fn normal_from_height(
    name: &str,
    w: u32,
    h: u32,
    height: &[f32],
    strength: f32,
) -> (String, Vec<u8>) {
    let at = |x: i32, y: i32| -> f32 {
        let x = x.rem_euclid(w as i32) as u32;
        let y = y.rem_euclid(h as i32) as u32;
        height[(y * w + x) as usize]
    };
    let rgba = tex(w, h, |x, y| {
        let dx = (at(x as i32 + 1, y as i32) - at(x as i32 - 1, y as i32)) * strength;
        let dy = (at(x as i32, y as i32 + 1) - at(x as i32, y as i32 - 1)) * strength;
        let n = norm3([-dx, dy, 1.0]);
        [
            ((n[0] * 0.5 + 0.5) * 255.0) as u8,
            ((n[1] * 0.5 + 0.5) * 255.0) as u8,
            ((n[2] * 0.5 + 0.5) * 255.0) as u8,
            255,
        ]
    });
    png(name, w, h, rgba)
}

fn blend(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t) as u8,
    ]
}

/// Puddle mask shared by road-like surfaces: blobby ellipses
/// from thresholded fbm. 1 = standing water.
fn puddle_mask(x: f32, y: f32, seed: u32) -> f32 {
    let n = fbm(x, y, seed);
    ((n - 0.62) / 0.10).clamp(0.0, 1.0)
}

#[derive(Clone)]
struct SurfaceMaps {
    base: (String, Vec<u8>),
    normal: (String, Vec<u8>),
    mr: (String, Vec<u8>),
}

/// Wet asphalt road tile 16 m x 76 m: aggregate speckle, tar
/// seams, cracks, oil stains, puddles, worn edge/centre/lane
/// paint. MR carries the puddle mask (roughness ~0.05 in
/// standing water) that the wet-streak shader reflects from.
fn road_maps() -> SurfaceMaps {
    static CACHE: std::sync::OnceLock<SurfaceMaps> = std::sync::OnceLock::new();
    CACHE.get_or_init(road_maps_uncached).clone()
}

fn road_maps_uncached() -> SurfaceMaps {
    let (w, h) = (192u32, 384u32);
    let mut height = vec![0.0f32; (w * h) as usize];
    let mut rough = vec![0u8; (w * h) as usize];
    let base = tex(w, h, |x, y| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        let agg = fbm(x as f32 * 0.55, y as f32 * 0.55, 0x20ad);
        let speckle = hash2i(x as i32, y as i32, 0x59ec);
        let puddle = puddle_mask(fx * 5.0, fy * 22.0, 0x9dd1e);
        let oil = ((fbm(fx * 3.0 + 9.0, fy * 14.0, 0x0115) - 0.58) / 0.12).clamp(0.0, 1.0);
        // Cracks: thin dark veins where a noise ridge crosses.
        let ridge = (fbm(fx * 7.0, fy * 30.0, 0xc4ac) - 0.5).abs();
        let crack = if ridge < 0.012 { 0.55 } else { 0.0 };
        let mut col = [
            (34.0 + agg * 13.0 + speckle * 5.0) as u8,
            (35.0 + agg * 13.0 + speckle * 5.0) as u8,
            (41.0 + agg * 15.0 + speckle * 6.0) as u8,
        ];
        col = blend(col, [16, 17, 22], oil * 0.7);
        col = blend(col, [12, 14, 20], puddle * 0.85);
        col = blend(col, [10, 10, 12], crack);
        // Worn paint: erosion noise eats the stripes.
        let wear = fbm(x as f32 * 0.22, y as f32 * 0.22, 0x9ea4);
        let paint_alpha = (0.92 - wear * 0.75).clamp(0.08, 0.92);
        let edge = x < 7 || x > w - 8;
        let centre = (w / 2 - 9..w / 2 - 4).contains(&x) || (w / 2 + 4..w / 2 + 9).contains(&x);
        let dash = (x.abs_diff(w / 4) < 3 || x.abs_diff(3 * w / 4) < 3) && (y % 128) < 64;
        if edge || dash {
            col = blend(col, [205, 210, 216], paint_alpha * (1.0 - puddle * 0.5));
        }
        if centre {
            col = blend(col, [216, 172, 52], paint_alpha * (1.0 - puddle * 0.5));
        }
        // Tar seams across the tile.
        if y % 170 < 3 {
            col = blend(col, [14, 14, 17], 0.8);
        }
        let idx = (y * w + x) as usize;
        height[idx] = agg * 0.35 + speckle * 0.12 - puddle * 0.5 - crack * 0.3;
        rough[idx] = if puddle > 0.5 {
            14
        } else if edge || centre || dash {
            78
        } else {
            (150.0 - puddle * 110.0 - oil * 50.0) as u8
        };
        [col[0], col[1], col[2], 255]
    });
    let mr = tex(w, h, |x, y| [0, rough[(y * w + x) as usize], 0, 255]);
    SurfaceMaps {
        base: png("road.png", w, h, base),
        normal: normal_from_height("road-normal.png", w, h, &height, 1.6),
        mr: png("road-mr.png", w, h, mr),
    }
}

fn intersection_maps() -> SurfaceMaps {
    let (w, h) = (192u32, 192u32);
    let mut height = vec![0.0f32; (w * h) as usize];
    let mut rough = vec![0u8; (w * h) as usize];
    let base = tex(w, h, |x, y| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        let agg = fbm(x as f32 * 0.55, y as f32 * 0.55, 0x1a7e);
        let speckle = hash2i(x as i32, y as i32, 0x59ec);
        let puddle = puddle_mask(fx * 4.0 + 3.0, fy * 4.0, 0x9dd1e);
        let mut col = [
            (34.0 + agg * 13.0 + speckle * 5.0) as u8,
            (35.0 + agg * 13.0 + speckle * 5.0) as u8,
            (41.0 + agg * 15.0 + speckle * 6.0) as u8,
        ];
        col = blend(col, [12, 14, 20], puddle * 0.85);
        // Worn crosswalks on all four approaches + stop lines.
        let wear = fbm(x as f32 * 0.22, y as f32 * 0.22, 0x9ea4);
        let paint_alpha = (0.9 - wear * 0.8).clamp(0.05, 0.9);
        let cross = (((14..40).contains(&y) || (h - 40..h - 14).contains(&y))
            && (x % 32) < 18
            && (40..w - 40).contains(&x))
            || (((14..40).contains(&x) || (w - 40..w - 14).contains(&x))
                && (y % 32) < 18
                && (40..h - 40).contains(&y));
        let stop = ((43..48).contains(&y) && x > w / 2 && x < w - 20)
            || ((h - 48..h - 43).contains(&y) && x < w / 2 && x > 20);
        if cross || stop {
            col = blend(col, [200, 205, 212], paint_alpha * (1.0 - puddle * 0.5));
        }
        // Manhole cover.
        let (dx, dy) = (x as f32 - 142.0, y as f32 - 52.0);
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 13.0 {
            let ring = if (dist % 5.0) < 1.6 { 0.6 } else { 0.0 };
            col = blend(col, [52, 54, 60], 0.85 - ring * 0.4);
        }
        let idx = (y * w + x) as usize;
        height[idx] = agg * 0.35 + speckle * 0.12 - puddle * 0.5;
        rough[idx] = if puddle > 0.5 {
            14
        } else if cross {
            80
        } else {
            148
        };
        [col[0], col[1], col[2], 255]
    });
    let mr = tex(w, h, |x, y| [0, rough[(y * w + x) as usize], 0, 255]);
    SurfaceMaps {
        base: png("intersection.png", w, h, base),
        normal: normal_from_height("intersection-normal.png", w, h, &height, 1.6),
        mr: png("intersection-mr.png", w, h, mr),
    }
}

/// Concrete sidewalk / block base: slabs, joints, stains, gum.
fn concrete_maps(name: &str, seed: u32) -> SurfaceMaps {
    static CACHE: std::sync::OnceLock<SurfaceMaps> = std::sync::OnceLock::new();
    if name == "sidewalk" {
        return CACHE
            .get_or_init(|| concrete_maps_uncached(name, seed))
            .clone();
    }
    concrete_maps_uncached(name, seed)
}

fn concrete_maps_uncached(name: &str, seed: u32) -> SurfaceMaps {
    let (w, h) = (160u32, 160u32);
    let mut height = vec![0.0f32; (w * h) as usize];
    let mut rough = vec![0u8; (w * h) as usize];
    let base = tex(w, h, |x, y| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        let grain = fbm(x as f32 * 0.4, y as f32 * 0.4, seed);
        let speckle = hash2i(x as i32, y as i32, seed ^ 0x59);
        let stain = ((fbm(fx * 4.0, fy * 4.0, seed ^ 0x57) - 0.55) / 0.15).clamp(0.0, 1.0);
        let puddle = puddle_mask(fx * 3.0 + 7.0, fy * 3.0, 0x9dd1e);
        let slab = ((x / 64) + (y / 64)) % 2;
        let mut col = [
            (92.0 + grain * 26.0 + speckle * 10.0 + slab as f32 * 5.0) as u8,
            (94.0 + grain * 26.0 + speckle * 10.0 + slab as f32 * 5.0) as u8,
            (102.0 + grain * 28.0 + speckle * 10.0 + slab as f32 * 5.0) as u8,
        ];
        col = blend(col, [38, 40, 46], stain * 0.55);
        col = blend(col, [30, 34, 44], puddle * 0.6);
        let joint = x % 64 < 3 || y % 64 < 3;
        if joint {
            col = blend(col, [26, 28, 34], 0.9);
        }
        // Gum spots.
        if hash2i(x as i32 / 3, y as i32 / 3, seed ^ 0x600d) > 0.985 {
            col = blend(col, [30, 30, 34], 0.8);
        }
        let idx = (y * w + x) as usize;
        height[idx] = grain * 0.5 + speckle * 0.3 - if joint { 0.9 } else { 0.0 } - puddle * 0.5;
        rough[idx] = if puddle > 0.5 { 26 } else { 128 };
        [col[0], col[1], col[2], 255]
    });
    let mr = tex(w, h, |x, y| [0, rough[(y * w + x) as usize], 0, 255]);
    SurfaceMaps {
        base: png(&format!("{name}.png"), w, h, base),
        normal: normal_from_height(&format!("{name}-normal.png"), w, h, &height, 1.2),
        mr: png(&format!("{name}-mr.png"), w, h, mr),
    }
}

fn plaza_maps() -> SurfaceMaps {
    let (w, h) = (192u32, 192u32);
    let mut height = vec![0.0f32; (w * h) as usize];
    let mut rough = vec![0u8; (w * h) as usize];
    let base = tex(w, h, |x, y| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        let grain = fbm(x as f32 * 0.4, y as f32 * 0.4, 0x91a2);
        let puddle = puddle_mask(fx * 3.5 + 11.0, fy * 3.5, 0x9dd1e);
        let checker = ((x / 32) + (y / 32)) % 2;
        let mut col = [
            (56.0 + grain * 26.0 + checker as f32 * 9.0) as u8,
            (58.0 + grain * 26.0 + checker as f32 * 9.0) as u8,
            (68.0 + grain * 30.0 + checker as f32 * 9.0) as u8,
        ];
        col = blend(col, [24, 28, 38], puddle * 0.7);
        let dx = x as f32 - 96.0;
        let dy = y as f32 - 96.0;
        let dist = (dx * dx + dy * dy).sqrt();
        let wear = fbm(x as f32 * 0.2, y as f32 * 0.2, 0x9ea4);
        if (dist - 69.0).abs() < 3.0 {
            col = blend(col, [34, 211, 238], (0.85 - wear * 0.6).clamp(0.1, 0.85));
        }
        if (dist - 35.0).abs() < 2.2 {
            col = blend(col, [244, 114, 182], (0.85 - wear * 0.6).clamp(0.1, 0.85));
        }
        let joint = x % 32 < 2 || y % 32 < 2;
        if joint {
            col = blend(col, [30, 32, 40], 0.85);
        }
        let idx = (y * w + x) as usize;
        height[idx] = grain * 0.5 - if joint { 0.8 } else { 0.0 } - puddle * 0.5;
        rough[idx] = if puddle > 0.5 { 18 } else { 104 };
        [col[0], col[1], col[2], 255]
    });
    let mr = tex(w, h, |x, y| [0, rough[(y * w + x) as usize], 0, 255]);
    SurfaceMaps {
        base: png("plaza.png", w, h, base),
        normal: normal_from_height("plaza-normal.png", w, h, &height, 1.2),
        mr: png("plaza-mr.png", w, h, mr),
    }
}

/// Building facade: base + emissive lit windows + MR + normal.
/// 8 window columns x 13 floors over a storefront ground floor
/// with awning stripes and warm shop glass. Variant = palette,
/// lit pattern, vertical neon strip colour.
fn building_maps(variant: u8) -> (SurfaceMaps, (String, Vec<u8>)) {
    let (w, h) = (192u32, 384u32);
    let palettes: [([u8; 3], [u8; 3], [u8; 3]); 4] = [
        ([46, 48, 60], [255, 196, 110], [255, 92, 168]),
        ([36, 42, 56], [150, 220, 255], [92, 225, 255]),
        ([54, 44, 52], [255, 170, 190], [167, 139, 250]),
        ([38, 52, 50], [170, 255, 205], [52, 255, 170]),
    ];
    let (wall, lit, neon) = palettes[variant as usize % 4];
    let mut rng = Rng(0xb011_d000 + variant as u32 * 7919);
    let (cols, floors) = (8usize, 13usize);
    let mut lit_map = [[0.0f32; 8]; 13];
    let mut blind_map = [[0.0f32; 8]; 13];
    for row in lit_map.iter_mut() {
        for cell in row.iter_mut() {
            *cell = if rng.next_f32() < 0.52 {
                0.45 + rng.next_f32() * 0.55
            } else {
                0.0
            };
        }
    }
    for row in blind_map.iter_mut() {
        for cell in row.iter_mut() {
            *cell = rng.next_f32();
        }
    }
    // Layout: storefront bottom 64px, parapet top 16px.
    let shop_h = 48u32;
    let win_area_h = h - shop_h - 16;
    let cell_w = w / cols as u32;
    let cell_h = win_area_h / floors as u32;
    let window_at = |x: u32, y: u32| -> Option<(usize, usize, u32, u32)> {
        if y < 16 || y >= 16 + win_area_h {
            return None;
        }
        let col = (x / cell_w) as usize;
        let row = ((y - 16) / cell_h) as usize;
        if col >= cols || row >= floors {
            return None;
        }
        let (lx, ly) = (x % cell_w, (y - 16) % cell_h);
        if (6..cell_w - 6).contains(&lx) && (5..cell_h - 7).contains(&ly) {
            Some((col, row, lx, ly))
        } else {
            None
        }
    };
    let mut height = vec![0.0f32; (w * h) as usize];
    let mut rough = vec![205u8; (w * h) as usize];
    let base = tex(w, h, |x, y| {
        let grain = fbm(x as f32 * 0.3, y as f32 * 0.3, 0xfac0 + variant as u32);
        let mut col = [
            (wall[0] as f32 + grain * 18.0) as u8,
            (wall[1] as f32 + grain * 18.0) as u8,
            (wall[2] as f32 + grain * 20.0) as u8,
        ];
        // Floor slab lines + grime streaks under windows.
        if y >= 16 && (y - 16) % cell_h < 2 {
            col = blend(col, [18, 19, 26], 0.7);
        }
        let streak = fbm(x as f32 * 0.9, 3.0, 0x5717);
        if streak > 0.68 {
            col = blend(col, [20, 21, 27], (streak - 0.68) * 1.4);
        }
        let idx = (y * w + x) as usize;
        if y >= h - shop_h {
            // Storefront: pillars, glass, awning band at top.
            let ly = y - (h - shop_h);
            if ly < 12 {
                let stripe = (x / 16) % 2 == 0;
                col = if stripe { neon } else { [24, 24, 30] };
                col = blend(col, [0, 0, 0], 0.45);
            } else if x % 64 < 8 {
                col = blend(wall, [0, 0, 0], 0.25);
            } else {
                col = [26, 30, 38];
                rough[idx] = 30;
            }
            height[idx] = 0.2;
        } else if let Some((col_i, row_i, lx, ly)) = window_at(x, y) {
            // Frame, mullions, blind, glass.
            let frame =
                lx < 8 || lx >= cell_w - 8 || ly < 7 || ly >= cell_h - 9 || lx == cell_w / 2;
            if frame {
                col = [22, 23, 30];
                height[idx] = 0.55;
            } else {
                let blind = blind_map[row_i][col_i];
                let blind_line = (ly as f32 / cell_h as f32) < blind * 0.7;
                col = if blind_line && lit_map[row_i][col_i] > 0.0 {
                    blend(lit, [60, 55, 50], 0.55)
                } else {
                    [14, 18, 28]
                };
                height[idx] = 0.0;
                rough[idx] = 26;
            }
        } else {
            height[idx] = 0.45 + grain * 0.15;
        }
        // Vertical neon strip on the left edge (variant colour).
        if (2..4).contains(&x) && y > 20 && y < h - shop_h {
            col = blend(col, neon, 0.85);
        }
        [col[0], col[1], col[2], 255]
    });
    let emissive = tex(w, h, |x, y| {
        let idx = (y * w + x) as usize;
        let _ = idx;
        if y >= h - shop_h {
            let ly = y - (h - shop_h);
            if ly < 12 {
                let stripe = (x / 16) % 2 == 0;
                if stripe {
                    return [neon[0] / 2, neon[1] / 2, neon[2] / 2, 255];
                }
                return [0, 0, 0, 255];
            }
            if x % 64 >= 8 {
                // Warm shop interior with shelf silhouettes.
                let shelf = (y % 11) < 3 || hash2i(x as i32 / 5, y as i32 / 7, 0x5409) > 0.58;
                if shelf {
                    return [70, 48, 26, 255];
                }
                return [126, 92, 54, 255];
            }
            return [0, 0, 0, 255];
        }
        if (2..4).contains(&x) && y > 20 {
            return [neon[0], neon[1], neon[2], 255];
        }
        match window_at(x, y) {
            Some((col_i, row_i, lx, ly)) => {
                let frame =
                    lx < 8 || lx >= cell_w - 8 || ly < 7 || ly >= cell_h - 9 || lx == cell_w / 2;
                let intensity = lit_map[row_i][col_i];
                if frame || intensity <= 0.0 {
                    [0, 0, 0, 255]
                } else {
                    let blind = blind_map[row_i][col_i];
                    let dim = if (ly as f32 / cell_h as f32) < blind * 0.7 {
                        0.45
                    } else {
                        1.0
                    };
                    let k = intensity * dim;
                    [
                        (lit[0] as f32 * k) as u8,
                        (lit[1] as f32 * k) as u8,
                        (lit[2] as f32 * k) as u8,
                        255,
                    ]
                }
            }
            None => [0, 0, 0, 255],
        }
    });
    let mr = tex(w, h, |x, y| [0, rough[(y * w + x) as usize], 0, 255]);
    (
        SurfaceMaps {
            base: png(&format!("facade-{variant}.png"), w, h, base),
            normal: normal_from_height(&format!("facade-{variant}-normal.png"), w, h, &height, 2.2),
            mr: png(&format!("facade-{variant}-mr.png"), w, h, mr),
        },
        png(&format!("facade-{variant}-lit.png"), w, h, emissive),
    )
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

/// Neon sign texture with a soft glow halo (dilated dim pass
/// under a bright core) — bloom picks the core up at night.
fn sign_texture(text: &str, color: [u8; 3]) -> (String, Vec<u8>) {
    let scale = 4u32;
    let char_w = 6 * scale;
    let w = (text.len() as u32 * char_w + 32).max(128);
    let h = 7 * scale + 32;
    let lit = |x: i32, y: i32| -> bool {
        if x < 4 || y < 4 || x >= w as i32 - 4 || y >= h as i32 - 4 {
            return x >= 0 && y >= 0 && x < w as i32 && y < h as i32;
        }
        let lx = x - 16;
        let ly = y - 16;
        if lx < 0 || ly < 0 {
            return false;
        }
        let ci = (lx as u32 / char_w) as usize;
        if ci >= text.len() {
            return false;
        }
        let gx = (lx as u32 % char_w) / scale;
        let gy = ly as u32 / scale;
        if gx >= 5 || gy >= 7 {
            return false;
        }
        let row = glyph(text.chars().nth(ci).unwrap_or(' '))[gy as usize];
        row & (0x10 >> gx) != 0
    };
    let rgba = tex(w, h, |x, y| {
        if lit(x as i32, y as i32) {
            return [color[0], color[1], color[2], 255];
        }
        // Halo: any lit texel within 3px glows dim.
        for dy in -3..=3i32 {
            for dx in -3..=3i32 {
                if lit(x as i32 + dx, y as i32 + dy) {
                    let fall = 1.0 - ((dx * dx + dy * dy) as f32).sqrt() / 4.5;
                    let k = (fall * 0.42).clamp(0.0, 0.42);
                    return [
                        (color[0] as f32 * k) as u8 + 5,
                        (color[1] as f32 * k) as u8 + 5,
                        (color[2] as f32 * k) as u8 + 8,
                        255,
                    ];
                }
            }
        }
        [5, 5, 9, 255]
    });
    png(
        &format!("sign-{}.png", text.to_lowercase().replace(' ', "-")),
        w,
        h,
        rgba,
    )
}

/// Car paint maps: near-white flake albedo (multiplies the
/// instance paint colour), orange-peel normal, roughness
/// variation for the clearcoat lobe.
fn paint_maps() -> SurfaceMaps {
    static CACHE: std::sync::OnceLock<SurfaceMaps> = std::sync::OnceLock::new();
    CACHE.get_or_init(paint_maps_uncached).clone()
}

fn paint_maps_uncached() -> SurfaceMaps {
    let (w, h) = (160u32, 160u32);
    let mut height = vec![0.0f32; (w * h) as usize];
    let base = tex(w, h, |x, y| {
        let flake = hash2i(x as i32, y as i32, 0xf1a6);
        let peel = fbm(x as f32 * 0.8, y as f32 * 0.8, 0x9ee1);
        height[(y * w + x) as usize] = peel;
        let v = (232.0 + flake * 23.0) as u8;
        [v, v, v, 255]
    });
    let mr = tex(w, h, |x, y| {
        let r = 62.0 + fbm(x as f32 * 0.3, y as f32 * 0.3, 0x9ee1) * 36.0;
        [0, r as u8, 40, 255]
    });
    SurfaceMaps {
        base: png("paint-flake.png", w, h, base),
        normal: normal_from_height("paint-normal.png", w, h, &height, 0.35),
        mr: png("paint-mr.png", w, h, mr),
    }
}

/// Tinted glass: dark blue-grey with faint diagonal reflection
/// streaks; very low roughness so the env reflection reads.
fn glass_texture() -> (String, Vec<u8>) {
    let (w, h) = (128u32, 128u32);
    let rgba = tex(w, h, |x, y| {
        let grad = y as f32 / h as f32;
        let streak = ((x + y * 2) % 64) as f32;
        let shine = if streak < 9.0 {
            (1.0 - streak / 9.0) * 26.0
        } else {
            0.0
        };
        [
            (16.0 + grad * 14.0 + shine * 0.7) as u8,
            (24.0 + grad * 18.0 + shine * 0.85) as u8,
            (38.0 + grad * 26.0 + shine) as u8,
            255,
        ]
    });
    png("glass.png", w, h, rgba)
}

/// Carbon-fibre weave for splitter / diffuser / spoiler.
fn carbon_texture() -> (String, Vec<u8>) {
    let (w, h) = (128u32, 128u32);
    let rgba = tex(w, h, |x, y| {
        let cell = ((x / 8) + (y / 8)) % 2;
        let thread = if cell == 0 { x % 8 } else { y % 8 } as f32;
        let v = (26.0 + (thread / 8.0 * std::f32::consts::PI).sin() * 30.0) as u8;
        [v, v, v + 4, 255]
    });
    png("carbon.png", w, h, rgba)
}

/// Tire tread (barrel, u repeats around) + sidewall (caps,
/// radial) + normal from the tread blocks.
fn tire_maps() -> SurfaceMaps {
    let (w, h) = (128u32, 64u32);
    let mut height = vec![0.0f32; (w * h) as usize];
    let base = tex(w, h, |x, y| {
        // Chevron tread blocks with circumferential grooves.
        let groove = y == 10 || y == 31 || y == 32 || y == 53;
        let chevron = ((x + (y as i32 - 32).abs() as u32 / 2) % 32) < 7;
        let wear = fbm(x as f32 * 0.4, y as f32 * 0.4, 0x71e5);
        let mut v = 26.0 + wear * 14.0;
        if groove || chevron {
            v = 12.0 + wear * 6.0;
        }
        height[(y * w + x) as usize] = if groove || chevron { 0.0 } else { 1.0 };
        [v as u8, v as u8, (v + 3.0) as u8, 255]
    });
    let mr = tex(w, h, |_, _| [0, 225, 0, 255]);
    SurfaceMaps {
        base: png("tire-tread.png", w, h, base),
        normal: normal_from_height("tire-normal.png", w, h, &height, 2.4),
        mr: png("tire-mr.png", w, h, mr),
    }
}

fn sidewall_texture() -> (String, Vec<u8>) {
    let (w, h) = (256u32, 256u32);
    let rgba = tex(w, h, |x, y| {
        let dx = x as f32 - 128.0;
        let dy = y as f32 - 128.0;
        let dist = (dx * dx + dy * dy).sqrt() / 128.0;
        let ring = if (dist - 0.92).abs() < 0.015 || (dist - 0.72).abs() < 0.012 {
            22.0
        } else {
            0.0
        };
        // Raised lettering ticks around the ring.
        let ang = dy.atan2(dx);
        let ticks = if (0.78..0.88).contains(&dist) && (ang * 28.0).sin() > 0.55 {
            16.0
        } else {
            0.0
        };
        let v = (24.0 + ring + ticks) as u8;
        [v, v, v + 3, 255]
    });
    png("tire-sidewall.png", w, h, rgba)
}

/// Brake disc face: drilled holes + swept ring.
fn brake_texture() -> (String, Vec<u8>) {
    let (w, h) = (256u32, 256u32);
    let rgba = tex(w, h, |x, y| {
        let dx = x as f32 - 128.0;
        let dy = y as f32 - 128.0;
        let dist = (dx * dx + dy * dy).sqrt() / 128.0;
        if dist > 0.98 {
            return [30, 30, 34, 255];
        }
        let ang = dy.atan2(dx);
        let drilled = (0.55..0.92).contains(&dist)
            && ((ang * 18.0).sin() > 0.86)
            && ((dist * 22.0) % 1.0) < 0.4;
        if drilled {
            return [22, 22, 26, 255];
        }
        let sweep = 120.0 + (dist * 90.0).sin() * 18.0;
        [sweep as u8, (sweep + 4.0) as u8, (sweep + 10.0) as u8, 255]
    });
    png("brake-disc.png", w, h, rgba)
}

/// Headlight lens emissive: DRL strip + twin projector rings.
fn headlight_texture() -> (String, Vec<u8>) {
    let (w, h) = (256u32, 64u32);
    let rgba = tex(w, h, |x, y| {
        let drl = (8..16).contains(&y);
        let proj = |cx: f32| -> f32 {
            let dx = x as f32 - cx;
            let dy = y as f32 - 38.0;
            let d = (dx * dx + dy * dy).sqrt();
            if d < 9.0 {
                1.0
            } else if (d - 14.0).abs() < 3.0 {
                0.75
            } else {
                0.0
            }
        };
        let k = (if drl { 0.95f32 } else { 0.0 })
            .max(proj(64.0))
            .max(proj(150.0));
        let amber = x > 218 && (20..48).contains(&y);
        if amber {
            return [255, 150, 40, 255];
        }
        [
            (30.0 + k * 225.0) as u8,
            (34.0 + k * 218.0) as u8,
            (44.0 + k * 200.0) as u8,
            255,
        ]
    });
    png("headlight.png", w, h, rgba)
}

/// Taillight emissive: segmented LED bar.
fn taillight_texture() -> (String, Vec<u8>) {
    let (w, h) = (256u32, 48u32);
    let rgba = tex(w, h, |x, y| {
        let seg = (x % 32) < 24;
        let bar = (14..34).contains(&y);
        if seg && bar {
            [255, 36, 48, 255]
        } else if bar {
            [90, 12, 18, 255]
        } else {
            [36, 6, 10, 255]
        }
    });
    png("taillight.png", w, h, rgba)
}

fn foliage_texture() -> (String, Vec<u8>) {
    let (w, h) = (128u32, 128u32);
    let rgba = tex(w, h, |x, y| {
        let n = fbm(x as f32 * 0.35, y as f32 * 0.35, 0xf011);
        let leaf = hash2i(x as i32 / 2, y as i32 / 2, 0x1eaf);
        [
            (14.0 + n * 22.0) as u8,
            (34.0 + n * 44.0 + leaf * 18.0) as u8,
            (18.0 + n * 24.0) as u8,
            255,
        ]
    });
    png("foliage.png", w, h, rgba)
}

/// Storefront interior emissive: shelves, counter, hanging
/// lamps — original shop dressing behind glass.
fn storefront_texture() -> (String, Vec<u8>) {
    let (w, h) = (256u32, 128u32);
    let rgba = tex(w, h, |x, y| {
        // Hanging lamps.
        for cx in [42.0f32, 128.0, 214.0] {
            let dx = x as f32 - cx;
            let dy = y as f32 - 22.0;
            if dx * dx + dy * dy < 90.0 {
                return [255, 224, 160, 255];
            }
            if x as f32 == cx && y < 14 {
                return [40, 34, 28, 255];
            }
        }
        // Shelf rows with product blocks.
        if y > 44 && y < 104 {
            if (y - 44) % 20 < 3 {
                return [74, 54, 36, 255];
            }
            let product = hash2i(x as i32 / 10, y as i32 / 20, 0x9a0d);
            if product > 0.35 {
                let palette = [
                    [196, 92, 84],
                    [92, 168, 196],
                    [196, 172, 92],
                    [120, 196, 140],
                    [176, 124, 196],
                ];
                let c = palette[(product * 17.0) as usize % palette.len()];
                return [c[0], c[1], c[2], 255];
            }
        }
        if y >= 104 {
            return [88, 62, 40, 255]; // counter / floor
        }
        [238, 206, 158, 255] // warm back wall
    });
    png("storefront.png", w, h, rgba)
}

/// Distant skyline silhouette emissive windows (backdrop ring).
fn skyline_texture() -> (String, Vec<u8>) {
    let (w, h) = (512u32, 256u32);
    let mut rng = Rng(0x5411);
    let towers: Vec<(u32, u32, u32)> = (0..26)
        .map(|i| {
            let tw = 14 + (rng.next_f32() * 22.0) as u32;
            let th = 70 + (rng.next_f32() * 170.0) as u32;
            (i * 20, tw, th)
        })
        .collect();
    let rgba = tex(w, h, |x, y| {
        for (tx, tw, th) in &towers {
            if x >= *tx && x < tx + tw && y >= h - th {
                // Window grid.
                if x % 5 < 3 && y % 7 < 4 {
                    let lit = hash2i(x as i32 / 5, y as i32 / 7, 0x1117);
                    if lit > 0.55 {
                        return if lit > 0.85 {
                            [170, 220, 255, 255]
                        } else {
                            [255, 200, 130, 255]
                        };
                    }
                }
                return [10, 12, 20, 255];
            }
        }
        [0, 0, 0, 0]
    });
    png("skyline.png", w, h, rgba)
}

/// Headlight beam gradient (alpha falls along length + edges).
fn glow_gradient_texture() -> (String, Vec<u8>) {
    let (w, h) = (64u32, 64u32);
    let rgba = tex(w, h, |x, y| {
        let u = x as f32 / w as f32;
        let v = (y as f32 / h as f32 - 0.5).abs() * 2.0;
        let a = ((1.0 - u) * (1.0 - v * v)).clamp(0.0, 1.0);
        [255, 240, 210, (a * 255.0) as u8]
    });
    png("glow-gradient.png", w, h, rgba)
}

fn apply_maps(m: &mut GlbMaterial, maps: SurfaceMaps) {
    m.png_texture = Some(maps.base);
    m.normal_png_texture = Some(maps.normal);
    m.mr_png_texture = Some(maps.mr);
}

// ---------------------------------------------------------------------
// Cars. Three original body styles, lofted smooth-shaded panels
// with wheel arches, interior behind tinted glass, shared
// paint/glass/trim/light/neon material set. Length ~4.4,
// width 1.9, wheelbase 2.65 (axles z = +/-1.325), wheel r 0.34.
// ---------------------------------------------------------------------

const M_PAINT: usize = 0;
const M_GLASS: usize = 1;
const M_TRIM: usize = 2;
const M_HEAD: usize = 3;
const M_TAIL: usize = 4;
const M_NEON: usize = 5;
const M_CHROME: usize = 6;
const M_INTERIOR: usize = 7;
const M_DARK: usize = 8;
const M_PLATE: usize = 9;

fn car_materials() -> Vec<GlbMaterial> {
    let mut paint = mat("paint", [1.0, 1.0, 1.0, 1.0], 0.35, 1.0);
    apply_maps(&mut paint, paint_maps());
    paint.normal_scale = 0.6;
    let mut glass = mat("glass", [0.55, 0.65, 0.85, 0.62], 0.9, 0.08);
    glass.png_texture = Some(glass_texture());
    glass.alpha_mode = crate::mesh::AlphaMode::Blend;
    let mut trim = mat("trim", [0.5, 0.5, 0.55, 1.0], 0.3, 0.42);
    trim.png_texture = Some(carbon_texture());
    let mut head = emissive_mat("headlight", [0.9, 0.92, 0.85, 1.0], [2.6, 2.5, 2.1]);
    head.emissive_png_texture = Some(headlight_texture());
    let mut tail = emissive_mat("taillight", [0.35, 0.02, 0.03, 1.0], [2.4, 0.22, 0.28]);
    tail.emissive_png_texture = Some(taillight_texture());
    vec![
        paint,
        glass,
        trim,
        head,
        tail,
        emissive_mat("neon", [0.05, 0.05, 0.05, 1.0], [1.0, 1.0, 1.0]),
        mat("chrome", [0.75, 0.78, 0.82, 1.0], 0.95, 0.16),
        mat("interior", [0.07, 0.07, 0.09, 1.0], 0.0, 0.92),
        mat("dark-plastic", [0.05, 0.05, 0.06, 1.0], 0.1, 0.8),
        emissive_mat("plate", [0.85, 0.87, 0.9, 1.0], [0.35, 0.36, 0.38]),
    ]
}

/// Lower-body loft section profile from (half width, bottom y,
/// shoulder y, top y, top half width).
fn body_profile(w: f32, bottom: f32, shoulder: f32, top: f32, top_half: f32) -> Vec<(f32, f32)> {
    vec![
        (0.0, bottom),
        (w * 0.58, bottom),
        (w * 0.90, bottom + 0.05),
        (w, (bottom + shoulder) / 2.0),
        (w * 0.985, shoulder),
        (top_half, top),
        (0.0, top),
    ]
}

fn cabin_profile(w: f32, base: f32, top: f32) -> Vec<(f32, f32)> {
    vec![
        (0.0, base),
        (w * 0.70, base),
        (w, base + 0.09),
        (w * 0.94, (base + top) / 2.0),
        (w * 0.80, top - 0.07),
        (w * 0.45, top),
        (0.0, top),
    ]
}

/// Shared car construction; `style`: 0 hatch, 1 coupe, 2 sedan.
fn car_glb(style: u8) -> Vec<u8> {
    let mut b = Builder::default();

    // --- Interior first (drawn before the glass prim) ---
    b.box_part(M_INTERIOR, [0.0, 0.52, -0.1], [1.44, 0.10, 2.5]); // floor tub
    b.box_taper(
        M_INTERIOR,
        [0.0, 0.86, 0.78],
        [1.42, 0.34, 0.42],
        [0.92, 0.7],
    ); // dash
    b.box_part(M_DARK, [0.0, 0.94, 0.62], [0.44, 0.20, 0.05]); // dash screen
    b.box_part(M_INTERIOR, [0.0, 0.62, 0.05], [0.30, 0.24, 1.1]); // console
    for sx in [-0.38f32, 0.38] {
        b.box_taper(
            M_INTERIOR,
            [sx, 0.62, -0.18],
            [0.56, 0.16, 0.58],
            [0.85, 0.85],
        );
        b.box_rot(
            M_INTERIOR,
            [sx, 0.92, -0.52],
            [0.56, 0.72, 0.16],
            [-0.30, 0.0, 0.0],
        );
        b.box_part(M_INTERIOR, [sx, 1.24, -0.66], [0.30, 0.16, 0.12]); // headrest
    }
    b.box_part(M_INTERIOR, [0.0, 0.66, -1.02], [1.36, 0.34, 0.42]); // rear bench
                                                                    // Steering wheel: ring of small boxes, left-hand drive.
    for i in 0..12 {
        let a = i as f32 / 12.0 * std::f32::consts::TAU;
        b.box_rot(
            M_DARK,
            [-0.38 + a.cos() * 0.19, 0.96 + a.sin() * 0.19, 0.48],
            [0.045, 0.10, 0.045],
            [0.0, 0.0, a],
        );
    }
    b.cylinder_z(M_DARK, [-0.38, 0.96, 0.56], 0.035, 0.22, 8);

    // --- Lofted lower body with wheel arches ---
    // (z, half_w, bottom, shoulder, top, top_half)
    let rear_top = [1.02f32, 0.94, 0.96][style as usize];
    let sections: Vec<(f32, Vec<(f32, f32)>)> = [
        (-2.18, 0.87, 0.26, 0.70, rear_top - 0.14, 0.60),
        (-2.05, 0.92, 0.18, 0.76, rear_top - 0.06, 0.68),
        (-1.80, 0.94, 0.30, 0.78, rear_top, 0.70),
        (-1.56, 0.95, 0.48, 0.79, rear_top, 0.70),
        (-1.325, 0.95, 0.62, 0.80, rear_top, 0.70),
        (-1.09, 0.95, 0.48, 0.80, rear_top, 0.70),
        (-0.86, 0.94, 0.30, 0.80, 0.95, 0.72),
        (-0.50, 0.93, 0.16, 0.80, 0.94, 0.72),
        (0.10, 0.93, 0.16, 0.80, 0.93, 0.72),
        (0.60, 0.93, 0.16, 0.80, 0.92, 0.72),
        (0.86, 0.94, 0.30, 0.79, 0.91, 0.71),
        (1.09, 0.95, 0.48, 0.78, 0.90, 0.70),
        (1.325, 0.95, 0.62, 0.78, 0.89, 0.69),
        (1.56, 0.95, 0.48, 0.77, 0.88, 0.68),
        (1.80, 0.94, 0.30, 0.75, 0.86, 0.66),
        (2.02, 0.90, 0.18, 0.67, 0.79, 0.59),
        (2.20, 0.83, 0.26, 0.57, 0.67, 0.50),
    ]
    .iter()
    .map(|(z, w, bot, sh, top, th)| (*z, body_profile(*w, *bot, *sh, *top, *th)))
    .collect();
    b.loft(M_PAINT, &sections);
    // Underbody + arch tubs (dark, behind wheels).
    b.box_part(M_DARK, [0.0, 0.20, 0.0], [1.55, 0.22, 3.9]);
    for (x, z) in [
        (-0.80, 1.325),
        (0.80, 1.325),
        (-0.80, -1.325),
        (0.80, -1.325),
    ] {
        b.box_part(M_DARK, [x, 0.42, z], [0.30, 0.72, 0.95]);
    }
    // Fender flares: segmented arc trim over each arch.
    for sx in [-1.0f32, 1.0] {
        for az in [1.325f32, -1.325] {
            for i in 0..7 {
                let a = (i as f32 / 6.0) * std::f32::consts::PI;
                b.box_rot(
                    M_PAINT,
                    [sx * 0.95, 0.34 + a.sin() * 0.45, az + a.cos() * 0.45],
                    [0.07, 0.10, 0.24],
                    [a - std::f32::consts::FRAC_PI_2, 0.0, 0.0],
                );
            }
        }
    }

    // --- Cabin glass + roof + pillars per style ---
    let (cabin_z0, cabin_z1, roof_y, cabin_w) = match style {
        0 => (-1.52, 1.02, 1.36, 0.80), // hatch: tall, upright rear
        1 => (-1.30, 1.00, 1.26, 0.78), // coupe: low, set back
        _ => (-1.18, 1.08, 1.38, 0.80), // sedan: three-box
    };
    let cabin_sections: Vec<(f32, Vec<(f32, f32)>)> = [
        (cabin_z0, cabin_w * 0.86, 0.90, roof_y - 0.30),
        (cabin_z0 + 0.42, cabin_w * 0.97, 0.88, roof_y - 0.05),
        ((cabin_z0 + cabin_z1) / 2.0 - 0.25, cabin_w, 0.88, roof_y),
        ((cabin_z0 + cabin_z1) / 2.0 + 0.35, cabin_w, 0.88, roof_y),
        (cabin_z1 - 0.38, cabin_w * 0.96, 0.88, roof_y - 0.16),
        (cabin_z1, cabin_w * 0.82, 0.90, 0.94),
    ]
    .iter()
    .map(|(z, w, base, top)| (*z, cabin_profile(*w, *base, *top)))
    .collect();
    // Roof panel (paint loft slab) before glass so glass draws last.
    let roof_sections: Vec<(f32, Vec<(f32, f32)>)> = [
        (cabin_z0 + 0.38, roof_y - 0.06),
        ((cabin_z0 + cabin_z1) / 2.0 - 0.25, roof_y + 0.015),
        ((cabin_z0 + cabin_z1) / 2.0 + 0.35, roof_y + 0.015),
        (cabin_z1 - 0.34, roof_y - 0.13),
    ]
    .iter()
    .map(|(z, y)| {
        (
            *z,
            vec![
                (0.0, *y - 0.07),
                (cabin_w * 0.72, *y - 0.07),
                (cabin_w * 0.84, *y - 0.02),
                (cabin_w * 0.60, *y + 0.035),
                (0.0, *y + 0.045),
            ],
        )
    })
    .collect();
    b.loft(M_PAINT, &roof_sections);
    // A-pillars + C-pillars (paint) over the glass edges.
    for sx in [-1.0f32, 1.0] {
        b.box_rot(
            M_PAINT,
            [sx * cabin_w * 0.92, (0.92 + roof_y) / 2.0, cabin_z1 - 0.20],
            [0.07, roof_y - 0.82, 0.09],
            [0.62, 0.0, sx * 0.10],
        );
        b.box_rot(
            M_PAINT,
            [sx * cabin_w * 0.94, (0.92 + roof_y) / 2.0, cabin_z0 + 0.22],
            [0.08, roof_y - 0.80, 0.16],
            [-0.55, 0.0, sx * 0.08],
        );
        // Chrome window surround strip.
        b.box_part(
            M_CHROME,
            [sx * (cabin_w + 0.005), 0.90, (cabin_z0 + cabin_z1) / 2.0],
            [0.025, 0.035, cabin_z1 - cabin_z0 - 0.3],
        );
    }
    // Shark-fin antenna.
    b.box_taper(
        M_PAINT,
        [0.0, roof_y + 0.09, cabin_z0 + 0.55],
        [0.05, 0.14, 0.30],
        [0.4, 0.35],
    );

    // --- Front fascia ---
    b.box_taper(M_TRIM, [0.0, 0.17, 2.16], [1.78, 0.14, 0.42], [0.94, 0.55]); // splitter
    b.box_part(M_DARK, [0.0, 0.52, 2.205], [1.06, 0.26, 0.05]); // grille
    b.box_part(M_CHROME, [0.0, 0.60, 2.235], [1.02, 0.045, 0.02]); // grille bar
    for sx in [-1.0f32, 1.0] {
        b.box_part(M_DARK, [sx * 0.68, 0.34, 2.19], [0.44, 0.20, 0.08]); // intakes
        b.box_taper(
            M_DARK,
            [sx * 0.58, 0.68, 2.14],
            [0.56, 0.17, 0.20],
            [0.9, 0.6],
        ); // headlight housing
        b.plane_z(M_HEAD, [sx * 0.58, 0.68, 2.245], 0.52, 0.13);
        b.cylinder_z(M_HEAD, [sx * 0.72, 0.32, 2.22], 0.055, 0.05, 12); // fog lamp
    }
    // Hood vents.
    for sx in [-1.0f32, 1.0] {
        b.box_rot(
            M_DARK,
            [sx * 0.42, 0.905, 1.52],
            [0.34, 0.03, 0.52],
            [0.10, 0.0, 0.0],
        );
        for i in 0..4 {
            b.box_rot(
                M_TRIM,
                [sx * 0.42, 0.925, 1.36 + i as f32 * 0.11],
                [0.30, 0.015, 0.05],
                [0.10, 0.0, 0.0],
            );
        }
    }

    // --- Rear ---
    b.box_taper(M_TRIM, [0.0, 0.24, -2.14], [1.72, 0.30, 0.30], [0.96, 0.7]); // diffuser
    for i in 0..5 {
        b.box_part(
            M_DARK,
            [-0.56 + i as f32 * 0.28, 0.20, -2.26],
            [0.035, 0.24, 0.22],
        );
    }
    for sx in [-1.0f32, 1.0] {
        b.cylinder_z(M_CHROME, [sx * 0.58, 0.30, -2.26], 0.058, 0.20, 14);
        b.cylinder_z(M_DARK, [sx * 0.58, 0.30, -2.35], 0.045, 0.03, 14);
    }
    b.plane_z(M_TAIL, [0.0, 0.74, -2.195], 1.52, 0.14);
    // Rear plane faces -Z: mirror by a second rotated plane is
    // unnecessary — material is single-sided +Z; add back quad.
    b.quad(
        M_TAIL,
        [
            [0.76, 0.67, -2.20],
            [-0.76, 0.67, -2.20],
            [-0.76, 0.81, -2.20],
            [0.76, 0.81, -2.20],
        ],
        [0.0, 0.0, -1.0],
    );
    b.box_part(M_PLATE, [0.0, 0.50, -2.20], [0.46, 0.13, 0.025]);
    b.cylinder_z(M_CHROME, [0.0, 0.90, -2.16], 0.05, 0.03, 12); // badge
    if style == 1 {
        b.box_rot(
            M_PAINT,
            [0.0, 1.00, -2.12],
            [1.62, 0.06, 0.26],
            [-0.18, 0.0, 0.0],
        );
    }
    if style == 0 {
        b.box_rot(
            M_TRIM,
            [0.0, 1.40, -1.62],
            [1.44, 0.05, 0.36],
            [-0.22, 0.0, 0.0],
        );
    }

    // --- Sides: skirts, neon, handles, mirrors, indicators ---
    for sx in [-1.0f32, 1.0] {
        b.box_taper(
            M_TRIM,
            [sx * 0.92, 0.20, 0.0],
            [0.10, 0.20, 1.72],
            [0.8, 0.92],
        ); // side skirt
        b.box_part(M_NEON, [sx * 0.965, 0.13, 0.0], [0.03, 0.045, 1.66]);
        b.box_part(M_CHROME, [sx * 0.945, 0.74, -0.28], [0.03, 0.035, 0.24]); // handle
        if style == 2 {
            b.box_part(M_CHROME, [sx * 0.945, 0.74, -1.02], [0.03, 0.035, 0.24]);
        }
        b.box_part(M_HEAD, [sx * 0.955, 0.66, 0.92], [0.025, 0.05, 0.14]); // indicator
                                                                           // Mirror: stalk + housing + glass.
        b.box_rot(
            M_DARK,
            [sx * 0.90, 0.98, 0.78],
            [0.16, 0.04, 0.05],
            [0.0, 0.0, sx * 0.25],
        );
        b.box_taper(
            M_PAINT,
            [sx * 1.02, 1.04, 0.76],
            [0.20, 0.13, 0.24],
            [0.85, 0.85],
        );
        b.box_part(M_CHROME, [sx * 1.02, 1.04, 0.635], [0.16, 0.10, 0.015]);
    }
    b.cylinder_x(M_DARK, [0.945, 0.78, -1.72], 0.07, 0.03, 14); // fuel cap
                                                                // Wipers resting on the windshield base.
    for sx in [-0.34f32, 0.34] {
        b.box_rot(
            M_DARK,
            [sx, 0.96, cabin_z1 - 0.06],
            [0.035, 0.02, 0.52],
            [0.55, sx * 0.4, 0.0],
        );
    }
    // Underglow neon sheet (slot colour).
    b.box_part(M_NEON, [0.0, 0.06, 0.0], [2.02, 0.04, 3.95]);

    // --- Glass last (blend prim draws after interior/paint) ---
    b.loft(M_GLASS, &cabin_sections);

    let name = ["car-hatch", "car-coupe", "car-sedan"][style as usize];
    b.finish(name, car_materials())
}

/// Wheel: treaded tire + sidewall, twin-five-spoke rim in the
/// paint slot (garage rim colour), drilled brake disc + caliper.
/// Axis X, radius 0.34 (vehicle::WHEEL_RADIUS), width 0.27.
fn wheel_glb(style: u8) -> Vec<u8> {
    let mut b = Builder::default();
    // 0 tread, 1 sidewall, 2 paint rim, 3 chrome, 4 brake, 5 caliper, 6 barrel
    b.cylinder_x2(0, 1, [0.0, 0.0, 0.0], 0.34, 0.27, 36, 12.0);
    b.cylinder_x2(6, 6, [0.0, 0.0, 0.0], 0.218, 0.23, 28, 1.0); // rim barrel
    b.cylinder_x2(6, 4, [0.0, 0.0, 0.0], 0.185, 0.035, 28, 1.0); // brake disc
    b.box_rot(5, [0.0, 0.10, -0.13], [0.09, 0.17, 0.10], [0.65, 0.0, 0.0]); // caliper
    match style {
        0 => {
            // Twin five-spoke.
            for i in 0..5 {
                let a = i as f32 / 5.0 * std::f32::consts::TAU;
                for off in [-0.10f32, 0.10] {
                    let ang = a + off;
                    b.box_rot(
                        2,
                        [0.0, ang.sin() * 0.115, ang.cos() * 0.115],
                        [0.26, 0.23, 0.052],
                        [-ang, 0.0, 0.0],
                    );
                }
            }
        }
        1 => {
            // Fine mesh: 14 slim spokes.
            for i in 0..14 {
                let a = i as f32 / 14.0 * std::f32::consts::TAU;
                b.box_rot(
                    2,
                    [0.0, a.sin() * 0.115, a.cos() * 0.115],
                    [0.26, 0.23, 0.032],
                    [-a, 0.0, 0.0],
                );
            }
        }
        _ => {
            // Dish with five windows.
            b.cylinder_x2(2, 2, [0.0, 0.0, 0.0], 0.205, 0.24, 28, 1.0);
            for i in 0..5 {
                let a = i as f32 / 5.0 * std::f32::consts::TAU;
                b.cylinder_x(6, [0.0, a.sin() * 0.13, a.cos() * 0.13], 0.048, 0.26, 12);
            }
        }
    }
    b.cylinder_x(3, [0.0, 0.0, 0.0], 0.058, 0.28, 14); // hub
    for i in 0..5 {
        let a = i as f32 / 5.0 * std::f32::consts::TAU + 0.3;
        b.cylinder_x(3, [0.0, a.sin() * 0.038, a.cos() * 0.038], 0.013, 0.29, 8);
    }
    let mut tread = mat("tire", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut tread, tire_maps());
    tread.normal_scale = 1.4;
    let mut sidewall = mat("sidewall", [1.0, 1.0, 1.0, 1.0], 0.0, 0.9);
    sidewall.png_texture = Some(sidewall_texture());
    let mut paint = mat("paint", [1.0, 1.0, 1.0, 1.0], 0.85, 0.24);
    paint.png_texture = Some(paint_maps().base);
    let mut brake = mat("brake", [1.0, 1.0, 1.0, 1.0], 0.9, 0.38);
    brake.png_texture = Some(brake_texture());
    let materials = vec![
        tread,
        sidewall,
        paint,
        mat("chrome", [0.75, 0.78, 0.82, 1.0], 0.95, 0.16),
        brake,
        emissive_mat("caliper", [0.55, 0.04, 0.05, 1.0], [0.30, 0.02, 0.02]),
        mat("barrel", [0.10, 0.10, 0.12, 1.0], 0.7, 0.5),
    ];
    b.finish(&format!("wheel-{style}"), materials)
}

/// Spoilers (garage body kit): 0 GT wing, 1 lip. Paint slot.
fn spoiler_glb(style: u8) -> Vec<u8> {
    let mut b = Builder::default();
    if style == 0 {
        for sx in [-0.55f32, 0.55] {
            b.box_rot(1, [sx, 0.17, 0.02], [0.06, 0.36, 0.30], [0.16, 0.0, 0.0]);
        }
        // Airfoil-ish wing: tapered slab, slight pitch.
        b.box_rot(0, [0.0, 0.38, 0.0], [1.74, 0.075, 0.44], [0.20, 0.0, 0.0]);
        b.box_rot(0, [0.0, 0.345, 0.10], [1.74, 0.03, 0.30], [0.14, 0.0, 0.0]);
        for sx in [-0.89f32, 0.89] {
            b.box_taper(1, [sx, 0.32, 0.0], [0.035, 0.28, 0.52], [1.0, 0.72]);
        }
    } else {
        b.box_rot(0, [0.0, 0.06, 0.0], [1.70, 0.07, 0.36], [-0.16, 0.0, 0.0]);
        b.box_part(1, [0.0, 0.015, 0.10], [1.66, 0.03, 0.20]);
    }
    let mut paint = mat("paint", [1.0, 1.0, 1.0, 1.0], 0.35, 1.0);
    apply_maps(&mut paint, paint_maps());
    let mut trim = mat("trim", [0.5, 0.5, 0.55, 1.0], 0.3, 0.42);
    trim.png_texture = Some(carbon_texture());
    b.finish(&format!("spoiler-{style}"), vec![paint, trim])
}

// ---------------------------------------------------------------------
// City props.
// ---------------------------------------------------------------------

/// Building: 24 x 36 x 24 authored, instance scale3 to lot size.
/// PBR facade (storefront ground floor, lit windows, neon strip),
/// awnings, AC units, parapet, rooftop plant + water tank,
/// antenna beacon, entrance canopy.
fn building_glb(variant: u8) -> Vec<u8> {
    let mut b = Builder::default();
    let (maps, lit_tex) = building_maps(variant);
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
    b.box_part(1, [0.0, h + 0.22, 0.0], [24.7, 0.45, 24.7]); // parapet slab
    b.box_part(1, [4.0, h + 1.2, -3.0], [7.0, 2.0, 6.0]); // rooftop plant
    b.box_part(1, [-3.0, h + 0.8, 4.0], [4.5, 1.2, 3.5]); // HVAC
    b.cylinder_y(1, [7.5, h + 2.2, 6.0], 1.7, 1.7, 3.6, 14); // water tank
    b.cylinder_y(1, [7.5, h + 4.4, 6.0], 0.15, 1.85, 0.9, 14); // tank cone roof
    b.box_part(2, [-6.0, h + 2.8, 5.0], [0.18, 5.6, 0.18]); // antenna
    b.box_part(3, [-6.0, h + 5.8, 5.0], [0.44, 0.44, 0.44]); // beacon
                                                             // Storefront awnings front + back, entrance canopy + doors.
    for side in [1.0f32, -1.0] {
        b.box_rot(
            4,
            [0.0, 4.35, side * (hd + 0.85)],
            [19.0, 0.10, 1.5],
            [side * 0.42, 0.0, 0.0],
        );
        b.box_part(5, [0.0, 1.55, side * (hd + 0.07)], [4.6, 3.1, 0.14]); // doors glow
        b.box_part(1, [0.0, 3.35, side * (hd + 0.75)], [6.2, 0.16, 1.7]); // canopy
    }
    // AC units under random windows on front/back faces.
    let mut rng = Rng(0xac00 + variant as u32 * 131);
    for side in [1.0f32, -1.0] {
        for floor in 1..9 {
            for col in 0..8 {
                if rng.next_f32() < 0.30 {
                    let x = -10.5 + col as f32 * 3.0;
                    let y = 5.2 + floor as f32 * 3.35;
                    b.box_part(2, [x, y, side * (hd + 0.28)], [1.15, 0.75, 0.55]);
                }
            }
        }
    }
    let mut facade = mat("facade", [1.0, 1.0, 1.0, 1.0], 0.05, 1.0);
    apply_maps(&mut facade, maps);
    facade.emissive = [1.0, 1.0, 1.0];
    facade.emissive_png_texture = Some(lit_tex);
    facade.normal_scale = 1.2;
    let neon_colors = [
        [1.0, 0.36, 0.66],
        [0.36, 0.88, 1.0],
        [0.65, 0.55, 1.0],
        [0.20, 1.0, 0.67],
    ];
    let nc = neon_colors[variant as usize % 4];
    let materials = vec![
        facade,
        mat("roof", [0.07, 0.07, 0.09, 1.0], 0.0, 0.95),
        mat("metal", [0.30, 0.32, 0.36, 1.0], 0.7, 0.5),
        emissive_mat("beacon", [0.3, 0.02, 0.02, 1.0], [2.8, 0.16, 0.16]),
        emissive_mat(
            "awning",
            [nc[0] * 0.16, nc[1] * 0.16, nc[2] * 0.16, 1.0],
            [nc[0] * 0.20, nc[1] * 0.20, nc[2] * 0.20],
        ),
        emissive_mat("shopfront", [0.10, 0.12, 0.14, 1.0], [0.55, 0.42, 0.24]),
    ];
    b.finish(&format!("building-{variant}"), materials)
}

fn road_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.ground(0, [0.0, 0.0, 0.0], 16.0, 76.0);
    // Curbs + raised sidewalk strips along both edges.
    for sx in [-1.0f32, 1.0] {
        b.box_part(1, [sx * 8.05, 0.07, 0.0], [0.28, 0.14, 76.0]); // curb
        b.box_part(1, [sx * 9.05, 0.075, 0.0], [1.75, 0.15, 76.0]); // sidewalk
    }
    // Drain grates.
    for z in [-28.0f32, -9.0, 10.0, 29.0] {
        b.box_part(2, [7.55, 0.012, z], [0.7, 0.025, 1.1]);
        b.box_part(2, [-7.55, 0.012, z + 5.0], [0.7, 0.025, 1.1]);
    }
    let mut m = mat("road", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut m, road_maps());
    m.normal_scale = 0.55;
    let mut concrete = mat("sidewalk", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut concrete, concrete_maps("sidewalk", 0x51de));
    let materials = vec![
        m,
        concrete,
        mat("drain", [0.16, 0.17, 0.20, 1.0], 0.8, 0.45),
    ];
    b.finish("road", materials)
}

fn intersection_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.ground(0, [0.0, 0.0, 0.0], 16.0, 16.0);
    // Corner sidewalk pads with curb ramps.
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            b.box_part(1, [sx * 9.05, 0.075, sz * 9.05], [1.95, 0.15, 1.95]);
            b.wedge(1, [sx * 8.35, 0.05, sz * 9.05], [0.6, 0.10, 1.6], 0.01);
        }
    }
    let mut m = mat("intersection", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut m, intersection_maps());
    m.normal_scale = 0.55;
    let mut concrete = mat("sidewalk", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut concrete, concrete_maps("sidewalk", 0x51de));
    b.finish("intersection", vec![m, concrete])
}

fn block_base_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_part(0, [0.0, 0.06, 0.0], [60.0, 0.12, 60.0]);
    // Perimeter curb lip.
    for s in [-1.0f32, 1.0] {
        b.box_part(0, [s * 29.85, 0.10, 0.0], [0.3, 0.2, 60.0]);
        b.box_part(0, [0.0, 0.10, s * 29.85], [60.0, 0.2, 0.3]);
    }
    let mut m = mat("sidewalk", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut m, concrete_maps("sidewalk", 0x51de));
    b.finish("block-base", vec![m])
}

fn plaza_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.ground(0, [0.0, 0.02, 0.0], 60.0, 60.0);
    // Centre medallion + corner planters baked in.
    b.cylinder_y(1, [0.0, 0.10, 0.0], 3.2, 3.2, 0.16, 28);
    b.cylinder_y(2, [0.0, 0.55, 0.0], 0.35, 0.22, 0.9, 12);
    let mut m = mat("plaza", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut m, plaza_maps());
    let materials = vec![
        m,
        mat("medallion", [0.14, 0.16, 0.22, 1.0], 0.4, 0.5),
        emissive_mat("fountain-glow", [0.1, 0.2, 0.3, 1.0], [0.25, 0.75, 0.95]),
    ];
    b.finish("plaza", materials)
}

fn ground_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.ground_uv(0, [0.0, -0.05, 0.0], 900.0, 900.0, 56.0);
    let mut m = mat("ground", [0.42, 0.44, 0.52, 1.0], 0.0, 1.0);
    apply_maps(&mut m, road_maps());
    b.finish("ground", vec![m])
}

fn streetlight_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.cylinder_y(0, [0.0, 0.35, 0.0], 0.24, 0.17, 0.7, 12); // base flare
    b.cylinder_y(0, [0.0, 3.4, 0.0], 0.105, 0.065, 6.2, 12); // tapered pole
                                                             // Curved arm: three segments rising toward +Z.
    b.box_rot(0, [0.0, 6.62, 0.45], [0.09, 0.09, 1.05], [0.30, 0.0, 0.0]);
    b.box_rot(0, [0.0, 6.92, 1.25], [0.085, 0.085, 0.95], [0.10, 0.0, 0.0]);
    b.box_part(0, [0.0, 6.98, 1.95], [0.08, 0.08, 0.75]);
    b.box_taper(0, [0.0, 6.92, 2.35], [0.36, 0.16, 0.95], [0.8, 0.75]); // head
    b.box_part(1, [0.0, 6.83, 2.35], [0.28, 0.035, 0.78]); // lens
    let materials = vec![
        mat("pole", [0.16, 0.18, 0.22, 1.0], 0.75, 0.42),
        emissive_mat("lamp", [0.9, 0.8, 0.6, 1.0], [3.6, 2.8, 1.7]),
    ];
    b.finish("streetlight", materials)
}

fn sign_glb(variant: u8) -> Vec<u8> {
    let (text, color) = [
        ("NOODLE BAR", [255, 92, 168]),
        ("HOTEL SEVYN", [92, 225, 255]),
        ("RAMEN 24H", [255, 196, 64]),
        ("CLUB NOVA", [167, 139, 250]),
    ][variant as usize % 4];
    let mut b = Builder::default();
    b.box_part(1, [0.0, 0.0, -0.10], [7.4, 2.25, 0.20]);
    b.box_part(1, [-2.6, -1.45, -0.10], [0.14, 0.7, 0.14]); // mounts
    b.box_part(1, [2.6, -1.45, -0.10], [0.14, 0.7, 0.14]);
    b.plane_z(0, [0.0, 0.0, 0.015], 7.15, 2.05);
    let mut sign = emissive_mat("sign", [0.05, 0.05, 0.06, 1.0], [1.9, 1.9, 1.9]);
    sign.emissive_png_texture = Some(sign_texture(text, color));
    sign.double_sided = true;
    let materials = vec![sign, mat("sign-back", [0.08, 0.09, 0.12, 1.0], 0.5, 0.6)];
    b.finish(&format!("sign-{variant}"), materials)
}

fn billboard_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.cylinder_y(1, [-4.5, 3.0, 0.0], 0.20, 0.16, 6.0, 10);
    b.cylinder_y(1, [4.5, 3.0, 0.0], 0.20, 0.16, 6.0, 10);
    b.box_part(1, [0.0, 8.2, -0.14], [13.6, 4.5, 0.28]);
    b.plane_z(0, [0.0, 8.2, 0.015], 13.2, 4.15);
    // Floodlight bar under the panel.
    b.box_part(1, [0.0, 5.75, 0.55], [12.0, 0.10, 0.10]);
    for i in 0..6 {
        b.box_part(2, [-5.0 + i as f32 * 2.0, 5.85, 0.55], [0.34, 0.16, 0.22]);
    }
    let mut panel = emissive_mat("billboard", [0.05, 0.05, 0.08, 1.0], [1.55, 1.55, 1.55]);
    panel.emissive_png_texture = Some(sign_texture("SEVYN UNDERGROUND", [34, 211, 238]));
    panel.double_sided = true;
    let materials = vec![
        panel,
        mat("frame", [0.12, 0.13, 0.17, 1.0], 0.65, 0.5),
        emissive_mat("flood", [0.9, 0.9, 0.85, 1.0], [2.2, 2.1, 1.9]),
    ];
    b.finish("billboard", materials)
}

/// Checkpoint arch: truss posts + glowing top bar (neon slot).
fn arch_glb() -> Vec<u8> {
    let mut b = Builder::default();
    for sx in [-7.0f32, 7.0] {
        b.box_part(1, [sx, 3.0, 0.0], [0.55, 6.0, 0.55]);
        b.box_part(1, [sx, 0.35, 0.0], [1.15, 0.7, 1.15]); // foot
        for i in 0..4 {
            b.box_rot(
                1,
                [sx, 1.1 + i as f32 * 1.35, 0.30],
                [0.10, 1.5, 0.10],
                [0.0, 0.0, if i % 2 == 0 { 0.5 } else { -0.5 }],
            );
        }
        b.box_part(0, [sx, 3.0, 0.34], [0.16, 6.0, 0.10]);
    }
    b.box_part(0, [0.0, 6.2, 0.0], [14.6, 0.62, 0.62]);
    b.box_part(1, [0.0, 5.78, 0.0], [14.6, 0.16, 0.40]);
    for i in 0..7 {
        b.box_part(0, [-6.0 + i as f32 * 2.0, 5.60, 0.0], [0.14, 0.28, 0.14]);
    }
    let materials = vec![
        emissive_mat("neon", [0.05, 0.05, 0.05, 1.0], [1.0, 1.0, 1.0]),
        mat("arch-post", [0.11, 0.12, 0.16, 1.0], 0.65, 0.42),
    ];
    b.finish("arch", materials)
}

fn cone_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_part(0, [0.0, 0.03, 0.0], [0.44, 0.06, 0.44]);
    b.cylinder_y(0, [0.0, 0.20, 0.0], 0.20, 0.145, 0.28, 14);
    b.cylinder_y(1, [0.0, 0.40, 0.0], 0.145, 0.105, 0.14, 14);
    b.cylinder_y(0, [0.0, 0.58, 0.0], 0.105, 0.035, 0.24, 14);
    let materials = vec![
        emissive_mat("cone", [0.85, 0.32, 0.05, 1.0], [0.38, 0.11, 0.01]),
        emissive_mat("cone-band", [0.92, 0.92, 0.92, 1.0], [0.55, 0.55, 0.55]),
    ];
    b.finish("cone", materials)
}

fn barrier_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_taper(0, [0.0, 0.52, 0.0], [2.4, 1.04, 0.55], [0.92, 0.45]);
    b.box_part(1, [0.0, 0.84, 0.235], [2.4, 0.24, 0.03]);
    b.box_part(1, [0.0, 0.84, -0.235], [2.4, 0.24, 0.03]);
    for i in 0..4 {
        b.box_part(2, [-0.9 + i as f32 * 0.6, 1.08, 0.0], [0.16, 0.10, 0.16]);
    }
    let mut concrete = mat("barrier", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut concrete, concrete_maps("sidewalk", 0x51de));
    let materials = vec![
        concrete,
        emissive_mat("barrier-stripe", [0.9, 0.45, 0.05, 1.0], [0.55, 0.22, 0.02]),
        emissive_mat("barrier-light", [0.9, 0.6, 0.1, 1.0], [1.6, 0.9, 0.15]),
    ];
    b.finish("barrier", materials)
}

/// Launch ramp (13 x 7 x 2.4), rising toward +Z, chevron lip.
fn ramp_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.wedge(0, [0.0, 1.2, 0.0], [7.0, 2.4, 13.0], 0.02);
    b.box_part(1, [0.0, 2.44, 6.35], [7.0, 0.10, 0.35]);
    for i in 0..6 {
        b.box_rot(
            1,
            [-2.9 + i as f32 * 1.16, 1.28, 0.2],
            [0.55, 0.03, 2.6],
            [0.185, 0.0, 0.0],
        );
    }
    let mut deck = mat("ramp", [0.55, 0.57, 0.62, 1.0], 0.55, 0.5);
    deck.png_texture = Some(carbon_texture());
    let materials = vec![
        deck,
        emissive_mat("ramp-lip", [0.95, 0.75, 0.1, 1.0], [0.95, 0.68, 0.08]),
    ];
    b.finish("ramp", materials)
}

fn shard_glb() -> Vec<u8> {
    let mut b = Builder::default();
    let top = [0.0, 0.78, 0.0];
    let bottom = [0.0, -0.78, 0.0];
    let ring = [
        [0.44, 0.0, 0.0],
        [0.0, 0.0, 0.44],
        [-0.44, 0.0, 0.0],
        [0.0, 0.0, -0.44],
    ];
    for i in 0..4 {
        let a = ring[i];
        let c = ring[(i + 1) % 4];
        b.tri(0, [top, a, c]);
        b.tri(0, [bottom, c, a]);
    }
    // Inner core glow cube.
    b.box_rot(0, [0.0, 0.0, 0.0], [0.30, 0.30, 0.30], [0.6, 0.6, 0.0]);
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
    for i in 0..8 {
        b.box_part(2, [-16.6 + i as f32 * 4.75, 2.2, 0.63], [0.35, 4.4, 0.10]);
    }
    let mut concrete = mat("wall", [0.62, 0.64, 0.72, 1.0], 0.1, 1.0);
    apply_maps(&mut concrete, concrete_maps("sidewalk", 0x51de));
    let materials = vec![
        concrete,
        emissive_mat("neon", [0.05, 0.05, 0.05, 1.0], [1.0, 1.0, 1.0]),
        mat("wall-rib", [0.14, 0.15, 0.19, 1.0], 0.4, 0.7),
    ];
    b.finish("wall", materials)
}

// --- New realism props ---

/// Traffic light: corner pole, mast arm over the road (+Z),
/// three-lamp head (green lit), pedestrian signal.
fn traffic_light_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.cylinder_y(0, [0.0, 0.3, 0.0], 0.26, 0.18, 0.6, 12);
    b.cylinder_y(0, [0.0, 3.1, 0.0], 0.11, 0.075, 5.6, 12);
    b.box_rot(0, [0.0, 5.95, 1.9], [0.10, 0.10, 3.9], [0.035, 0.0, 0.0]); // mast arm
                                                                          // Signal head hanging at arm end, lamps facing -Z (traffic).
    b.box_part(0, [0.0, 5.35, 3.75], [0.42, 1.15, 0.34]);
    b.box_part(0, [0.0, 5.98, 3.75], [0.10, 0.24, 0.10]);
    for (i, lamp_mat) in [1usize, 2, 3].iter().enumerate() {
        let y = 5.72 - i as f32 * 0.37;
        b.cylinder_z(*lamp_mat, [0.0, y, 3.56], 0.125, 0.05, 16);
        b.box_part(0, [0.0, y + 0.13, 3.48], [0.34, 0.05, 0.24]); // visor
    }
    // Pedestrian signal on the pole.
    b.box_part(0, [0.0, 3.1, -0.22], [0.36, 0.42, 0.18]);
    b.box_part(4, [0.0, 3.1, -0.325], [0.26, 0.32, 0.03]);
    let materials = vec![
        mat("signal-pole", [0.13, 0.14, 0.17, 1.0], 0.7, 0.45),
        emissive_mat("lamp-red", [0.25, 0.03, 0.03, 1.0], [0.22, 0.02, 0.02]),
        emissive_mat("lamp-amber", [0.28, 0.16, 0.03, 1.0], [0.20, 0.11, 0.01]),
        emissive_mat("lamp-green", [0.05, 0.35, 0.12, 1.0], [0.25, 2.6, 0.75]),
        emissive_mat("ped-walk", [0.8, 0.85, 0.9, 1.0], [1.1, 1.25, 1.4]),
    ];
    b.finish("traffic-light", materials)
}

/// Storefront module (14 m): lit interior behind glass, striped
/// awning, neon sign band with original text.
fn storefront_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_part(0, [0.0, 2.1, -0.30], [14.0, 4.2, 0.6]); // shell
    b.plane_z(1, [0.0, 1.85, 0.02], 12.6, 3.1); // interior glow
    for i in 0..7 {
        b.box_part(0, [-6.3 + i as f32 * 2.1, 1.85, 0.06], [0.14, 3.2, 0.10]); // mullions
    }
    b.box_rot(2, [0.0, 3.85, 0.85], [13.6, 0.09, 1.9], [0.42, 0.0, 0.0]); // awning
    b.plane_z(3, [0.0, 4.65, 0.05], 9.5, 0.95); // sign band
    b.box_part(0, [0.0, 4.65, -0.06], [9.8, 1.1, 0.18]);
    let mut interior = emissive_mat(
        "storefront-interior",
        [0.2, 0.16, 0.1, 1.0],
        [1.25, 1.25, 1.25],
    );
    interior.emissive_png_texture = Some(storefront_texture());
    let mut sign = emissive_mat("sign", [0.05, 0.05, 0.06, 1.0], [1.8, 1.8, 1.8]);
    sign.emissive_png_texture = Some(sign_texture("OPEN LATE", [255, 196, 64]));
    let materials = vec![
        mat("storefront-frame", [0.10, 0.11, 0.14, 1.0], 0.5, 0.6),
        interior,
        emissive_mat("awning", [0.30, 0.10, 0.16, 1.0], [0.34, 0.10, 0.18]),
        sign,
    ];
    b.finish("storefront", materials)
}

fn bench_glb() -> Vec<u8> {
    let mut b = Builder::default();
    for i in 0..4 {
        b.box_part(0, [0.0, 0.46, -0.24 + i as f32 * 0.16], [2.2, 0.045, 0.13]);
    }
    for i in 0..3 {
        b.box_rot(
            0,
            [0.0, 0.72 + i as f32 * 0.17, -0.34 - i as f32 * 0.035],
            [2.2, 0.13, 0.04],
            [-0.20, 0.0, 0.0],
        );
    }
    for sx in [-0.95f32, 0.95] {
        b.box_part(1, [sx, 0.23, 0.18], [0.08, 0.46, 0.08]);
        b.box_part(1, [sx, 0.23, -0.30], [0.08, 0.46, 0.08]);
        b.box_rot(1, [sx, 0.62, -0.02], [0.07, 0.05, 0.62], [0.06, 0.0, 0.0]); // armrest
    }
    let materials = vec![
        mat("bench-wood", [0.36, 0.22, 0.12, 1.0], 0.0, 0.8),
        mat("bench-iron", [0.09, 0.10, 0.12, 1.0], 0.75, 0.45),
    ];
    b.finish("bench", materials)
}

fn planter_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_taper(0, [0.0, 0.35, 0.0], [2.4, 0.7, 1.1], [1.04, 1.06]);
    b.box_part(1, [0.0, 0.68, 0.0], [2.25, 0.08, 0.95]); // soil
    b.blob(2, [-0.72, 1.05, 0.0], 0.52, 0xb1a1);
    b.blob(2, [0.05, 1.18, 0.08], 0.62, 0xb1a2);
    b.blob(2, [0.78, 1.02, -0.05], 0.48, 0xb1a3);
    let mut concrete = mat("planter", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut concrete, concrete_maps("sidewalk", 0x51de));
    let mut foliage = mat("foliage", [1.0, 1.0, 1.0, 1.0], 0.0, 0.95);
    foliage.png_texture = Some(foliage_texture());
    let materials = vec![
        concrete,
        mat("soil", [0.10, 0.07, 0.05, 1.0], 0.0, 1.0),
        foliage,
    ];
    b.finish("planter", materials)
}

fn hydrant_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.cylinder_y(0, [0.0, 0.06, 0.0], 0.24, 0.24, 0.12, 14);
    b.cylinder_y(0, [0.0, 0.42, 0.0], 0.17, 0.15, 0.62, 14);
    b.cylinder_y(0, [0.0, 0.82, 0.0], 0.15, 0.05, 0.22, 14); // bonnet
    b.cylinder_y(1, [0.0, 0.97, 0.0], 0.055, 0.055, 0.09, 6); // nut
    for a in [0.0f32, 2.1, 4.2] {
        let (x, z) = (a.sin() * 0.19, a.cos() * 0.19);
        b.box_rot(1, [x, 0.52, z], [0.13, 0.13, 0.13], [0.0, a, 0.0]);
    }
    let materials = vec![
        emissive_mat("hydrant-red", [0.62, 0.08, 0.07, 1.0], [0.16, 0.015, 0.015]),
        mat("hydrant-cap", [0.55, 0.57, 0.60, 1.0], 0.85, 0.35),
    ];
    b.finish("hydrant", materials)
}

fn dumpster_glb() -> Vec<u8> {
    let mut b = Builder::default();
    b.box_taper(0, [0.0, 0.72, 0.0], [2.3, 1.25, 1.25], [1.03, 1.05]);
    b.box_rot(0, [-0.58, 1.42, 0.0], [1.12, 0.08, 1.30], [0.0, 0.0, 0.03]); // lids
    b.box_rot(0, [0.58, 1.44, 0.0], [1.12, 0.08, 1.30], [0.0, 0.0, -0.02]);
    for i in 0..5 {
        b.box_part(1, [-0.92 + i as f32 * 0.46, 0.72, 0.645], [0.09, 1.1, 0.04]);
        // ribs
    }
    for (x, z) in [(-0.9, 0.45), (0.9, 0.45), (-0.9, -0.45), (0.9, -0.45)] {
        b.cylinder_x(1, [x, 0.11, z], 0.11, 0.08, 12);
    }
    b.box_part(2, [0.0, 0.95, 0.66], [0.9, 0.34, 0.02]); // stencil plate
    let materials = vec![
        mat("dumpster", [0.10, 0.26, 0.16, 1.0], 0.45, 0.62),
        mat("dumpster-dark", [0.07, 0.10, 0.09, 1.0], 0.5, 0.7),
        emissive_mat("dumpster-plate", [0.8, 0.8, 0.75, 1.0], [0.28, 0.28, 0.26]),
    ];
    b.finish("dumpster", materials)
}

fn bus_stop_glb() -> Vec<u8> {
    let mut b = Builder::default();
    for x in [-2.2f32, 2.2] {
        b.cylinder_y(0, [x, 1.3, -0.55], 0.06, 0.06, 2.6, 10);
        b.cylinder_y(0, [x, 1.3, 0.55], 0.06, 0.06, 2.6, 10);
    }
    b.box_rot(0, [0.0, 2.68, 0.0], [5.0, 0.09, 1.7], [0.10, 0.0, 0.0]); // roof
    b.box_part(1, [0.0, 1.35, -0.58], [4.5, 2.2, 0.04]); // glass back
    b.box_part(2, [0.0, 0.55, -0.25], [4.2, 0.09, 0.45]); // bench seat
    b.plane_z(3, [1.85, 1.45, -0.50], 0.95, 1.5); // ad panel
    let mut glass = mat("shelter-glass", [0.55, 0.68, 0.85, 0.38], 0.9, 0.08);
    glass.alpha_mode = crate::mesh::AlphaMode::Blend;
    glass.double_sided = true;
    let mut ad = emissive_mat("ad-panel", [0.06, 0.08, 0.12, 1.0], [1.5, 1.5, 1.5]);
    ad.emissive_png_texture = Some(sign_texture("NIGHT LINE", [92, 225, 255]));
    let materials = vec![
        mat("shelter-frame", [0.14, 0.16, 0.20, 1.0], 0.75, 0.4),
        glass,
        mat("shelter-bench", [0.36, 0.22, 0.12, 1.0], 0.0, 0.8),
        ad,
    ];
    b.finish("bus-stop", materials)
}

/// Headlight beam cone: origin at the lamp, opening toward +Z,
/// alpha-gradient blend. Instance tint colours it (warm head /
/// red tail / amber streetlight halo by scale).
fn glow_cone_glb() -> Vec<u8> {
    let mut b = Builder::default();
    let segments = 18usize;
    let rings = [(0.0f32, 0.16f32), (3.0, 0.62), (6.5, 1.15), (9.5, 1.65)];
    for (ri, (z0, r0)) in rings.iter().enumerate().take(rings.len() - 1) {
        let (z1, r1) = rings[ri + 1];
        for i in 0..segments {
            let a0 = i as f32 / segments as f32 * std::f32::consts::TAU;
            let a1 = (i + 1) as f32 / segments as f32 * std::f32::consts::TAU;
            let (u0, u1) = (*z0 / 9.5, z1 / 9.5);
            b.quad_uv(
                0,
                [
                    [r0 * a0.cos(), r0 * a0.sin(), *z0],
                    [r0 * a1.cos(), r0 * a1.sin(), *z0],
                    [r1 * a1.cos(), r1 * a1.sin(), z1],
                    [r1 * a0.cos(), r1 * a0.sin(), z1],
                ],
                [0.0, 0.0, 1.0],
                [[u0, 0.5], [u0, 0.5], [u1, 0.5], [u1, 0.5]],
            );
        }
    }
    let mut glow = emissive_mat("neon", [1.0, 0.94, 0.82, 0.20], [1.35, 1.25, 1.05]);
    glow.png_texture = Some(glow_gradient_texture());
    glow.emissive_png_texture = Some(glow_gradient_texture());
    glow.alpha_mode = crate::mesh::AlphaMode::Blend;
    glow.double_sided = true;
    b.finish("glow-cone", vec![glow])
}

/// Distant skyline backdrop ring (radius 300, height 95),
/// inward-facing alpha-masked silhouette towers.
fn skyline_glb() -> Vec<u8> {
    let mut b = Builder::default();
    let segments = 28usize;
    let radius = 300.0f32;
    for i in 0..segments {
        let a0 = i as f32 / segments as f32 * std::f32::consts::TAU;
        let a1 = (i + 1) as f32 / segments as f32 * std::f32::consts::TAU;
        let (x0, z0) = (radius * a0.sin(), radius * a0.cos());
        let (x1, z1) = (radius * a1.sin(), radius * a1.cos());
        let u0 = i as f32 / segments as f32 * 7.0;
        let u1 = (i + 1) as f32 / segments as f32 * 7.0;
        b.quad_uv(
            0,
            [[x1, 0.0, z1], [x0, 0.0, z0], [x0, 95.0, z0], [x1, 95.0, z1]],
            [-a0.sin(), 0.0, -a0.cos()],
            [[u1, 1.0], [u0, 1.0], [u0, 0.0], [u1, 0.0]],
        );
    }
    let mut sky = emissive_mat("skyline", [0.05, 0.06, 0.10, 1.0], [0.85, 0.85, 0.9]);
    sky.png_texture = Some(skyline_texture());
    sky.emissive_png_texture = Some(skyline_texture());
    sky.alpha_mode = crate::mesh::AlphaMode::Mask;
    sky.double_sided = true;
    b.finish("skyline", vec![sky])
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
        ("traffic-light.glb", traffic_light_glb()),
        ("storefront.glb", storefront_glb()),
        ("bench.glb", bench_glb()),
        ("planter.glb", planter_glb()),
        ("hydrant.glb", hydrant_glb()),
        ("dumpster.glb", dumpster_glb()),
        ("bus-stop.glb", bus_stop_glb()),
        ("glow-cone.glb", glow_cone_glb()),
        ("skyline.glb", skyline_glb()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_model_loads_through_the_real_loader() {
        let models = underground_models();
        assert_eq!(models.len(), 38, "29 v1 models + 9 realism props");
        for (name, bytes) in models {
            let model = crate::gltf::load_model_embedded(name, &bytes)
                .unwrap_or_else(|e| panic!("{name} loads: {e}"));
            assert!(model.triangle_count() > 0, "{name} has triangles");
            assert!(
                bytes.len() < 900_000,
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
            assert!(size[2] > 4.2 && size[2] < 4.9, "{name} length {}", size[2]);
            assert!(size[0] > 1.85 && size[0] < 2.25, "{name} width {}", size[0]);
            assert!(size[1] > 1.2 && size[1] < 1.65, "{name} height {}", size[1]);
            assert!(model.bounds.max[2] > 2.15, "{name} nose +Z");
            // Realism: lofted body is far denser than the v1 boxes
            // and carries interior + blended glass prims.
            assert!(
                model.triangle_count() > 1800,
                "{name} detailed: {} tris",
                model.triangle_count()
            );
            assert!(
                model.meshes.iter().any(|m| m.material_name == "interior"),
                "{name} interior"
            );
            assert!(
                model
                    .meshes
                    .iter()
                    .any(|m| m.material_name == "glass"
                        && m.alpha_mode == crate::mesh::AlphaMode::Blend),
                "{name} tinted blend glass"
            );
        }
        let wheel = underground_models()
            .into_iter()
            .find(|(n, _)| *n == "wheel-0.glb")
            .unwrap()
            .1;
        let model = crate::gltf::load_model_embedded("wheel-0.glb", &wheel).unwrap();
        let size = model.bounds.size();
        assert!((size[1] - crate::vehicle::WHEEL_RADIUS * 2.0).abs() < 0.02);
        assert!(
            model.meshes.iter().any(|m| m.material_name == "brake"),
            "brake disc present"
        );
    }

    #[test]
    fn pbr_maps_ride_the_glb() {
        // Road: albedo + normal + MR with a real puddle mask
        // (near-zero roughness texels) for wet reflections.
        let bytes = underground_models()
            .into_iter()
            .find(|(n, _)| *n == "road.glb")
            .unwrap()
            .1;
        let text = String::from_utf8_lossy(&bytes);
        for marker in ["road.png", "road-normal.png", "road-mr.png"] {
            assert!(text.contains(marker), "road embeds {marker}");
        }
        let model = crate::gltf::load_model_embedded("road.glb", &bytes).unwrap();
        let road = model
            .meshes
            .iter()
            .find(|m| m.material_name == "road")
            .expect("road mesh");
        if let Some(mr) = road.metallic_roughness_texture.as_ref() {
            let puddle = mr.rgba.chunks_exact(4).filter(|p| p[1] < 30).count();
            let total = mr.rgba.len() / 4;
            assert!(
                puddle > total / 50 && puddle < total / 3,
                "puddle mask fraction {puddle}/{total}"
            );
            assert!(road.normal_texture.is_some(), "road normal map decoded");
        }
        // Facade: emissive windows + normal + MR.
        let bytes = underground_models()
            .into_iter()
            .find(|(n, _)| *n == "building-0.glb")
            .unwrap()
            .1;
        let text = String::from_utf8_lossy(&bytes);
        for marker in [
            "facade-0.png",
            "facade-0-lit.png",
            "facade-0-normal.png",
            "facade-0-mr.png",
        ] {
            assert!(text.contains(marker), "facade embeds {marker}");
        }
        let model = crate::gltf::load_model_embedded("building-0.glb", &bytes).unwrap();
        let facade = model
            .meshes
            .iter()
            .find(|m| m.material_name == "facade")
            .expect("facade mesh");
        assert!(facade.emissive[0] >= 1.0, "emissive factor drives windows");
        if let Some(emissive) = facade.emissive_texture.as_ref() {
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
}
