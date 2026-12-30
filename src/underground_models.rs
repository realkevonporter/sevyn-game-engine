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
//! Building realism pass: 6 facade styles x 4 height tiers
//! (brick/concrete/glass/stone/metal/painted-brick PBR with
//! per-window states, storefronts, depth geometry — see
//! BUILDING_STYLES). Realism pass: lofted smooth-shaded car
//! bodies with wheel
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

    /// Annulus (hollow ring) axis X: outer barrel, inner barrel
    /// and annular side faces between `inner_radius` and
    /// `outer_radius` — never a full disc cap. Wheels are built
    /// from these (tire sidewall, rim barrel/lip, brake disc):
    /// a capped cylinder's side face is an opaque disc in front
    /// of the spokes, which is exactly how every wheel read as
    /// a black disc (2026-12-30). Cap UVs stay radial (scaled
    /// by r/outer) so sidewall/brake textures keep their place.
    #[allow(clippy::too_many_arguments)]
    fn annulus_x(
        &mut self,
        barrel_mat: usize,
        cap_mat: usize,
        center: [f32; 3],
        outer_radius: f32,
        inner_radius: f32,
        width: f32,
        segments: usize,
        u_repeat: f32,
    ) {
        let (x0, x1) = (center[0] - width / 2.0, center[0] + width / 2.0);
        let pt = |x: f32, r: f32, s: f32, c: f32| [x, center[1] + r * s, center[2] + r * c];
        let cap_uv = |r: f32, s: f32, c: f32| {
            let k = r / outer_radius * 0.5;
            [0.5 + c * k, 0.5 - s * k]
        };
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
            // Outer barrel (tread / rim well outer surface).
            self.quad_uv(
                barrel_mat,
                [
                    pt(x0, outer_radius, s0, c0),
                    pt(x1, outer_radius, s0, c0),
                    pt(x1, outer_radius, s1, c1),
                    pt(x0, outer_radius, s1, c1),
                ],
                n,
                [[u0, 1.0], [u0, 0.0], [u1, 0.0], [u1, 1.0]],
            );
            // Inner barrel, normal pointing at the axis (the
            // surface seen through the spoke pockets).
            self.quad_uv(
                cap_mat,
                [
                    pt(x1, inner_radius, s0, c0),
                    pt(x0, inner_radius, s0, c0),
                    pt(x0, inner_radius, s1, c1),
                    pt(x1, inner_radius, s1, c1),
                ],
                [-n[0], -n[1], -n[2]],
                [[u0, 1.0], [u0, 0.0], [u1, 0.0], [u1, 1.0]],
            );
            // Annular side faces: ring only, centre stays open.
            self.quad_uv(
                cap_mat,
                [
                    pt(x1, outer_radius, s0, c0),
                    pt(x1, inner_radius, s0, c0),
                    pt(x1, inner_radius, s1, c1),
                    pt(x1, outer_radius, s1, c1),
                ],
                [1.0, 0.0, 0.0],
                [
                    cap_uv(outer_radius, s0, c0),
                    cap_uv(inner_radius, s0, c0),
                    cap_uv(inner_radius, s1, c1),
                    cap_uv(outer_radius, s1, c1),
                ],
            );
            self.quad_uv(
                cap_mat,
                [
                    pt(x0, outer_radius, s0, c0),
                    pt(x0, outer_radius, s1, c1),
                    pt(x0, inner_radius, s1, c1),
                    pt(x0, inner_radius, s0, c0),
                ],
                [-1.0, 0.0, 0.0],
                [
                    cap_uv(outer_radius, s0, c0),
                    cap_uv(outer_radius, s1, c1),
                    cap_uv(inner_radius, s1, c1),
                    cap_uv(inner_radius, s0, c0),
                ],
            );
        }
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

    /// Non-uniform scale of everything built so far (SUV body:
    /// taller/wider variant of the shared construction, every
    /// panel gap/light/interior piece lifts coherently).
    /// Normals renormalise through the inverse scale.
    fn scale_all(&mut self, scale: [f32; 3]) {
        for (_, verts, _) in &mut self.prims {
            for v in verts.iter_mut() {
                v.pos = [v.pos[0] * scale[0], v.pos[1] * scale[1], v.pos[2] * scale[2]];
                v.normal = norm3([
                    v.normal[0] / scale[0],
                    v.normal[1] / scale[1],
                    v.normal[2] / scale[2],
                ]);
            }
        }
    }

    /// Flat quad on a car flank (x = sx * |x|), wound outward —
    /// cheap panel-gap / crease / lens geometry for traffic LODs
    /// where a full box per segment would blow the tri budget.
    fn flank_quad(&mut self, material: usize, sx: f32, x: f32, y0: f32, y1: f32, z0: f32, z1: f32) {
        let x = sx * x;
        let corners = if sx > 0.0 {
            [[x, y0, z1], [x, y0, z0], [x, y1, z0], [x, y1, z1]]
        } else {
            [[x, y0, z0], [x, y0, z1], [x, y1, z1], [x, y1, z0]]
        };
        self.quad(material, corners, [sx, 0.0, 0.0]);
    }

    /// Flat quad facing -Z (rear light bars / tailgate panel).
    fn rear_quad(&mut self, material: usize, x0: f32, x1: f32, y0: f32, y1: f32, z: f32) {
        let (x0, x1) = (x0.min(x1), x0.max(x1));
        self.quad(
            material,
            [[x1, y0, z], [x0, y0, z], [x0, y1, z], [x1, y1, z]],
            [0.0, 0.0, -1.0],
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

fn png(name: &str, w: u32, h: u32, rgba: Vec<u8>) -> (String, Vec<u8>) {
    png_step(name, w, h, rgba, 4)
}

fn png_step(name: &str, w: u32, h: u32, mut rgba: Vec<u8>, step: u8) -> (String, Vec<u8>) {
    // Quantize RGB to steps: procedural noise otherwise
    // defeats deflate; the step is invisible on night surfaces
    // and cuts GLB size several-fold.
    for px in rgba.chunks_exact_mut(4) {
        for c in px.iter_mut().take(3) {
            *c = (*c / step) * step;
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
    // v0.27.0: threshold 0.62 -> 0.55 — standing water covers
    // materially more of the road/sidewalk/plaza tiles, which
    // is where the wet streaks + planar reflections live.
    ((n - 0.55) / 0.10).clamp(0.0, 1.0)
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
        // Wave 6: aggregate at paving scale, not per-pixel
        // gravel (speckle amp cut below too).
        let agg = fbm(x as f32 * 0.30, y as f32 * 0.30, 0x20ad);
        let speckle = hash2i(x as i32, y as i32, 0x59ec);
        let puddle = puddle_mask(fx * 5.0, fy * 22.0, 0x9dd1e);
        let oil = ((fbm(fx * 3.0 + 9.0, fy * 14.0, 0x0115) - 0.58) / 0.12).clamp(0.0, 1.0);
        // Cracks: thin dark veins where a noise ridge crosses.
        let ridge = (fbm(fx * 7.0, fy * 30.0, 0xc4ac) - 0.5).abs();
        let crack = if ridge < 0.012 { 0.55 } else { 0.0 };
        // v0.27.0: base asphalt lifted [34,35,41] -> [52,54,62]
        // (it crushed to black under the night grade; wet
        // darkening in-shader still takes it down where wet).
        let mut col = [
            (50.0 + agg * 11.0 + speckle * 2.5) as u8,
            (52.0 + agg * 11.0 + speckle * 2.5) as u8,
            (60.0 + agg * 12.0 + speckle * 3.0) as u8,
        ];
        col = blend(col, [24, 25, 31], oil * 0.7);
        col = blend(col, [20, 24, 34], puddle * 0.85);
        col = blend(col, [10, 10, 12], crack);
        // Worn paint: erosion noise eats the stripes.
        // v0.27.0 paint: 3 px lines (192 px / 16 m = 12 px/m, so
        // 3 px = a real 25 cm line; the old 7 px edge lines read
        // as white slabs), dimmer + more worn paint.
        let wear = fbm(x as f32 * 0.22, y as f32 * 0.22, 0x9ea4);
        let paint_alpha = (0.62 - wear * 0.55).clamp(0.05, 0.62);
        let edge = x < 3 || x > w - 4;
        let centre = (w / 2 - 7..w / 2 - 4).contains(&x) || (w / 2 + 4..w / 2 + 7).contains(&x);
        let dash = (x.abs_diff(w / 4) < 2 || x.abs_diff(3 * w / 4) < 2) && (y % 128) < 64;
        if edge || dash {
            col = blend(col, [168, 173, 180], paint_alpha * (1.0 - puddle * 0.5));
        }
        if centre {
            col = blend(col, [178, 140, 46], paint_alpha * (1.0 - puddle * 0.5));
        }
        // Tar seams across the tile.
        if y % 170 < 3 {
            col = blend(col, [14, 14, 17], 0.8);
        }
        let idx = (y * w + x) as usize;
        height[idx] = agg * 0.20 + speckle * 0.04 - puddle * 0.5 - crack * 0.3;
        // Dry bake (slice D): asphalt 0.85 (217), worn paint
        // 0.65 (166), puddle mask 0.05 (13). The shader lerps
        // dry->wet (0.2..0.55) by scene wetness; standing
        // water stays near-mirror via the mask.
        rough[idx] = if puddle > 0.5 {
            13
        } else if edge || centre || dash {
            (166.0 - puddle * 120.0) as u8
        } else {
            (217.0 - puddle * puddle * 190.0 - oil * 55.0) as u8
        };
        [col[0], col[1], col[2], 255]
    });
    let mr = tex(w, h, |x, y| [0, rough[(y * w + x) as usize], 0, 255]);
    SurfaceMaps {
        base: png("road.png", w, h, base),
        normal: normal_from_height("road-normal.png", w, h, &height, 0.9),
        mr: png("road-mr.png", w, h, mr),
    }
}

fn intersection_maps() -> SurfaceMaps {
    let (w, h) = (192u32, 192u32);
    let mut height = vec![0.0f32; (w * h) as usize];
    let mut rough = vec![0u8; (w * h) as usize];
    let base = tex(w, h, |x, y| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        let agg = fbm(x as f32 * 0.30, y as f32 * 0.30, 0x1a7e);
        let speckle = hash2i(x as i32, y as i32, 0x59ec);
        let puddle = puddle_mask(fx * 4.0 + 3.0, fy * 4.0, 0x9dd1e);
        let mut col = [
            (50.0 + agg * 11.0 + speckle * 2.5) as u8,
            (52.0 + agg * 11.0 + speckle * 2.5) as u8,
            (60.0 + agg * 12.0 + speckle * 3.0) as u8,
        ];
        col = blend(col, [20, 24, 34], puddle * 0.85);
        // Worn crosswalks on all four approaches + stop lines.
        // v0.27.0: narrower bars, dimmer/more-worn paint (the
        // old crosswalk read as white slabs under headlights).
        let wear = fbm(x as f32 * 0.22, y as f32 * 0.22, 0x9ea4);
        let paint_alpha = (0.60 - wear * 0.55).clamp(0.05, 0.60);
        let cross = (((16..38).contains(&y) || (h - 38..h - 16).contains(&y))
            && (x % 32) < 12
            && (40..w - 40).contains(&x))
            || (((16..38).contains(&x) || (w - 38..w - 16).contains(&x))
                && (y % 32) < 12
                && (40..h - 40).contains(&y));
        let stop = ((44..47).contains(&y) && x > w / 2 && x < w - 20)
            || ((h - 47..h - 44).contains(&y) && x < w / 2 && x > 20);
        if cross || stop {
            col = blend(col, [165, 170, 178], paint_alpha * (1.0 - puddle * 0.5));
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
            13
        } else if cross || stop {
            166
        } else {
            (217.0 - puddle * puddle * 190.0) as u8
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
        rough[idx] = if puddle > 0.5 { 20 } else { 230 }; // dry pavement 0.90, puddle ~0.08
        [col[0], col[1], col[2], 255]
    });
    let mr = tex(w, h, |x, y| [0, rough[(y * w + x) as usize], 0, 255]);
    SurfaceMaps {
        base: png_step(&format!("{name}.png"), w, h, base, 8),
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
        rough[idx] = if puddle > 0.5 { 16 } else { 204 }; // dry plaza stone 0.80, puddle ~0.06
        [col[0], col[1], col[2], 255]
    });
    let mr = tex(w, h, |x, y| [0, rough[(y * w + x) as usize], 0, 255]);
    SurfaceMaps {
        base: png("plaza.png", w, h, base),
        normal: normal_from_height("plaza-normal.png", w, h, &height, 1.2),
        mr: png("plaza-mr.png", w, h, mr),
    }
}

/// Building realism pass (2026-12-26, Kevon: "the buildings
/// still look fake"). Diagnosis of the realism-pass frame: one
/// 24x36 m facade texture was instance-stretched to heights of
/// 11..68 m (windows smeared 0.3x..1.9x), every lit window on a
/// building shared one colour, walls were near-black slabs with
/// no material identity, and the ground floor was blocky
/// emissive camo. The fix is architectural, not a re-tint:
///
/// - 6 facade styles (brick, concrete panel, glass curtain
///   wall, stone ashlar, metal panel, painted brick) x 4 height
///   tiers authored at real floor heights, so instance Y-scale
///   stays within ~0.74..1.28 and windows keep their shape.
/// - Procedural PBR maps per style/tier (albedo + normal +
///   metallic-roughness + emissive): brick courses / panel
///   seams / ashlar blocks, grime streaks under sills, floor
///   banding, baked AO (cornice, reveals, base, under awnings)
///   and baked light spill (lit-window halos, shop glow).
/// - Per-window seeded states: dark reflective glass with sky
///   streak, warm/cool/neutral lit with varied intensity,
///   blinds, curtains, dim, TV-blue, boarded, louver vent.
/// - Ground-floor storefronts in texture AND geometry:
///   display windows with soft interior (shelves, lamps,
///   counter), recessed entry with glass doors, shuttered bay,
///   columns, striped awnings, protruding sign boxes with
///   original neon text, sidewalk light-spill quads.
/// - Depth geometry: cornices/parapets, floor-band ledges,
///   pilasters/fins, balconies, fire escapes, AC units aligned
///   to the window grid, corner pipes, setback upper floors
///   with terrace, rooftop water towers/HVAC/vents/antennas.
/// All original procedural assets; no external IP.
pub const BUILDING_STYLES: u8 = 6;
/// Wall-sign variants (sign-0..sign-9.glb; v0.27.0: 4 -> 10).
/// city.rs rolls `sign`/`sign2` in this range and ts/engine.ts
/// mirrors the count + model list — keep all three in step.
/// Texts/colours are original generic shop names, no brands.
pub const SIGN_VARIANTS: u8 = 10;
pub const SIGN_PALETTE: [(&str, [u8; 3]); SIGN_VARIANTS as usize] = [
    ("NOODLE BAR", [255, 92, 168]),
    ("HOTEL", [92, 225, 255]),
    ("GARAGE", [255, 176, 64]),
    ("TUNER SHOP", [167, 139, 250]),
    ("24H MART", [52, 255, 170]),
    ("RAMEN", [255, 110, 64]),
    ("CLUB NEON", [255, 64, 200]),
    ("AUTO PARTS", [80, 160, 255]),
    ("DINER", [255, 214, 110]),
    ("KARAOKE", [64, 255, 214]),
];
/// (floors above the shop, authored height in metres).
/// Shop floor 4.2 m + 3.2 m floors + 1.0 m cornice band.
pub const BUILDING_TIERS: [(u8, f32); 4] = [(3, 14.8), (6, 24.4), (10, 37.2), (15, 53.2)];

pub fn building_tier_for_height(height: f32) -> usize {
    if height < 19.0 {
        0
    } else if height < 30.0 {
        1
    } else if height < 44.5 {
        2
    } else {
        3
    }
}

pub fn building_authored_height(tier: usize) -> f32 {
    BUILDING_TIERS[tier.min(3)].1
}

pub fn building_model_name(style: u8, tier: usize) -> String {
    format!("building-{}-{}.glb", style % BUILDING_STYLES, tier.min(3))
}

struct FacadeStyle {
    wall: [u8; 3],
    wall_alt: [u8; 3],
    trim: [u8; 3],
    frame: [u8; 3],
    cols: usize,
    /// Window width as a fraction of the bay.
    win_frac: f32,
    /// Window height in metres.
    win_h: f32,
    lit_ratio: f32,
    neon: [u8; 3],
    sign_text: &'static str,
    /// Shop interior warmth: 0 cool white, 1 warm amber.
    shop_warm: f32,
}

fn facade_style(style: u8) -> FacadeStyle {
    match style % BUILDING_STYLES {
        // 0: red-brown brick, stone trim, punched windows.
        0 => FacadeStyle {
            wall: [146, 98, 76],
            wall_alt: [118, 74, 60],
            trim: [168, 156, 138],
            frame: [38, 34, 32],
            cols: 6,
            win_frac: 0.46,
            win_h: 1.7,
            lit_ratio: 0.52,
            neon: [255, 92, 168],
            sign_text: "NOODLE BAR",
            shop_warm: 0.9,
        },
        // 1: light concrete panel, ribbon windows, spandrels.
        1 => FacadeStyle {
            wall: [148, 150, 156],
            wall_alt: [128, 132, 140],
            trim: [104, 108, 118],
            frame: [44, 48, 56],
            cols: 8,
            win_frac: 0.72,
            win_h: 1.5,
            lit_ratio: 0.48,
            neon: [92, 225, 255],
            sign_text: "HOTEL SEVYN",
            shop_warm: 0.45,
        },
        // 2: glass curtain wall, teal reflective panes + fins.
        2 => FacadeStyle {
            wall: [52, 78, 92],
            wall_alt: [38, 62, 78],
            trim: [70, 84, 96],
            frame: [26, 34, 42],
            cols: 10,
            win_frac: 0.86,
            win_h: 2.3,
            lit_ratio: 0.42,
            neon: [52, 255, 190],
            sign_text: "SEVYN TOWER",
            shop_warm: 0.25,
        },
        // 3: stone ashlar, tall windows, heavy cornice.
        3 => FacadeStyle {
            wall: [156, 144, 124],
            wall_alt: [136, 124, 106],
            trim: [178, 168, 148],
            frame: [52, 46, 40],
            cols: 6,
            win_frac: 0.50,
            win_h: 1.95,
            lit_ratio: 0.50,
            neon: [255, 196, 64],
            sign_text: "RAMEN 24H",
            shop_warm: 0.85,
        },
        // 4: dark metal panel, vertical seams, sheen variation.
        4 => FacadeStyle {
            wall: [84, 92, 106],
            wall_alt: [66, 74, 88],
            trim: [118, 128, 144],
            frame: [30, 34, 42],
            cols: 8,
            win_frac: 0.58,
            win_h: 1.8,
            lit_ratio: 0.46,
            neon: [167, 139, 250],
            sign_text: "CLUB NOVA",
            shop_warm: 0.35,
        },
        // 5: painted brick (cream), balconies, teal shopfront.
        _ => FacadeStyle {
            wall: [172, 158, 132],
            wall_alt: [150, 136, 112],
            trim: [92, 128, 124],
            frame: [46, 58, 56],
            cols: 6,
            win_frac: 0.52,
            win_h: 1.85,
            lit_ratio: 0.56,
            neon: [255, 150, 90],
            sign_text: "NIGHT CAFE",
            shop_warm: 0.95,
        },
    }
}

/// Per-window seeded state. kind: 0 dark reflective, 1 lit,
/// 2 dim, 3 TV-blue, 4 boarded, 5 louver vent.
#[derive(Clone, Copy)]
struct WindowState {
    kind: u8,
    temp: [u8; 3],
    intensity: f32,
    blind: f32,
    curtain: f32,
    seed: u32,
}

fn window_states(style: u8, tier: usize, cols: usize, floors: usize) -> Vec<WindowState> {
    let st = facade_style(style);
    let mut rng = Rng(0xb011_d000
        ^ (style as u32).wrapping_mul(0x9e37_79b1)
        ^ (tier as u32).wrapping_mul(7919));
    let temps: [[u8; 3]; 5] = [
        [255, 178, 102], // warm tungsten
        [255, 205, 140], // warm white
        [255, 232, 196], // neutral
        [196, 224, 255], // cool white
        [160, 200, 255], // daylight LED
    ];
    let mut out = Vec::with_capacity(cols * floors);
    for _ in 0..cols * floors {
        let roll = rng.next_f32();
        let kind = if roll < st.lit_ratio {
            1
        } else if roll < st.lit_ratio + 0.07 {
            2
        } else if roll < st.lit_ratio + 0.10 {
            3
        } else if roll < st.lit_ratio + 0.115 && style != 2 {
            4
        } else if roll < st.lit_ratio + 0.145 && style == 4 {
            5
        } else {
            0
        };
        // Warm temps dominate homes (brick/stone/painted),
        // cool temps dominate offices (glass/concrete/metal).
        let warm_bias = matches!(style % BUILDING_STYLES, 0 | 3 | 5);
        let ti = if warm_bias {
            (rng.next_f32() * 3.2) as usize
        } else {
            1 + (rng.next_f32() * 4.0) as usize
        }
        .min(4);
        out.push(WindowState {
            kind,
            temp: temps[ti],
            intensity: 0.45 + rng.next_f32() * 0.65,
            blind: if rng.next_f32() < 0.45 {
                0.25 + rng.next_f32() * 0.75
            } else {
                0.0
            },
            curtain: if rng.next_f32() < 0.35 {
                0.15 + rng.next_f32() * 0.4
            } else {
                0.0
            },
            seed: (rng.next_f32() * 1_000_000.0) as u32,
        });
    }
    out
}

/// Facade PBR maps for one style/tier, cached: generation is
/// the expensive part and tests/examples ask repeatedly.
fn building_maps(style: u8, tier: usize) -> (SurfaceMaps, (String, Vec<u8>)) {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(u8, usize), (SurfaceMaps, (String, Vec<u8>))>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap().get(&(style, tier)) {
        return hit.clone();
    }
    let made = building_maps_uncached(style, tier);
    cache.lock().unwrap().insert((style, tier), made.clone());
    made
}

fn scale_col(c: [u8; 3], k: f32) -> [u8; 3] {
    [
        (c[0] as f32 * k).clamp(0.0, 255.0) as u8,
        (c[1] as f32 * k).clamp(0.0, 255.0) as u8,
        (c[2] as f32 * k).clamp(0.0, 255.0) as u8,
    ]
}

fn building_maps_uncached(style: u8, tier: usize) -> (SurfaceMaps, (String, Vec<u8>)) {
    let st = facade_style(style);
    let style = style % BUILDING_STYLES;
    let (floors, authored_h) = BUILDING_TIERS[tier.min(3)];
    let floors = floors as usize;
    // 16 px per metre on both axes: 24 m wide, authored height.
    let w = 384u32;
    let h = (authored_h * 16.0).round() as u32;
    let shop_h = 67u32; // 4.2 m
    let cornice_h = 16u32; // 1.0 m
    let floor_h = (h - shop_h - cornice_h) as f32 / floors as f32;
    let bay_w = w as f32 / st.cols as f32;
    let win_w = bay_w * st.win_frac;
    let win_h = st.win_h * 16.0;
    let states = window_states(style, tier, st.cols, floors);
    // Shop bays: 4 across; one entry, sometimes one shuttered.
    let door_bay = (style as usize + tier) % 4;
    let shutter_bay = if (style as usize * 3 + tier) % 3 == 0 {
        Some((door_bay + 2) % 4)
    } else {
        None
    };
    let seed = 0xfac0u32 ^ (style as u32) * 131 ^ (tier as u32) * 17;

    // Window rect (px) for a cell: row 0 = top floor.
    let win_rect = |col: usize, row: usize| -> (f32, f32, f32, f32) {
        let cx = (col as f32 + 0.5) * bay_w;
        let floor_top = cornice_h as f32 + row as f32 * floor_h;
        // Sill 0.75 m above the floor line (glass: 0.35 m).
        let sill_above = if style == 2 { 0.35 } else { 0.75 } * 16.0;
        let y1 = floor_top + floor_h - sill_above;
        (cx - win_w / 2.0, y1 - win_h, cx + win_w / 2.0, y1)
    };

    let mut base = vec![0u8; (w * h * 4) as usize];
    let mut emissive = vec![0u8; (w * h * 4) as usize];
    let mut height = vec![0.0f32; (w * h) as usize];
    let mut rough = vec![210u8; (w * h) as usize];
    let mut metal = vec![0u8; (w * h) as usize];

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let fx = x as f32;
            let fy = y as f32;
            let grain = hash2i(x as i32 / 2, y as i32 / 2, seed ^ 0x6a1);
            let blotch = vnoise(fx * 0.045, fy * 0.045, seed ^ 0xb10);
            let mut col = blend(st.wall_alt, st.wall, 0.35 + blotch * 0.65);
            col = scale_col(col, 0.955 + grain * 0.09);
            let mut emi = [0u8; 3];
            let mut ht = 0.55f32;
            let mut rgh = 212u8;
            let mut met = 0u8;

            if y < cornice_h {
                // Cornice band: trim stone/metal, dentil shadow
                // line, AO under the cap.
                let dentil = (x / 8) % 2 == 0 && (10..14).contains(&y);
                col = scale_col(st.trim, if dentil { 0.62 } else { 0.94 });
                if y < 3 {
                    col = scale_col(col, 1.12);
                }
                if y >= cornice_h - 2 {
                    col = scale_col(col, 0.45);
                }
                ht = 0.85;
                rgh = 180;
            } else if y >= h - shop_h {
                // ---- ground-floor storefront ----
                let ly = y - (h - shop_h); // 0 at shop top
                let bay = ((x / 96) as usize).min(3);
                let lx = x % 96;
                if ly < 15 {
                    // Fascia / sign band: dark panel, neon edge
                    // line, AO gradient under it.
                    col = [30, 32, 40];
                    if ly >= 13 {
                        col = scale_col(st.neon, 0.55);
                        emi = scale_col(st.neon, 0.8);
                    }
                    ht = 0.7;
                    rgh = 120;
                } else if lx < 7 || lx >= 89 {
                    // Shop column / pier with capital shadow.
                    col = scale_col(st.trim, if ly < 20 { 0.7 } else { 0.92 });
                    col = scale_col(col, 0.94 + grain * 0.1);
                    ht = 0.8;
                    rgh = 185;
                } else if ly >= shop_h - 9 {
                    // Stone plinth, scuffed, AO at the pavement.
                    col = scale_col([74, 72, 78], 0.8 + grain * 0.35);
                    if ly >= shop_h - 3 {
                        col = scale_col(col, 0.55);
                    }
                    ht = 0.65;
                    rgh = 200;
                } else if Some(bay) == shutter_bay {
                    // Closed roller shutter: slats, centre rail,
                    // faded poster rectangles.
                    let slat = (ly % 4) < 2;
                    col = scale_col([96, 100, 108], if slat { 1.0 } else { 0.72 });
                    col = scale_col(col, 0.9 + blotch * 0.2);
                    if (18..44).contains(&lx) && (24..48).contains(&ly) {
                        col = blend(col, [168, 120, 92], 0.75);
                    }
                    ht = 0.4 + if slat { 0.15 } else { 0.0 };
                    rgh = 95;
                    met = 160;
                } else if bay == door_bay && (30..66).contains(&lx) {
                    // Recessed entry: dark reveal, glass double
                    // doors with push bars, warm transom glow.
                    let door_l = lx < 48;
                    let edge = lx == 30 || lx == 65 || lx == 47 || lx == 48;
                    if ly < 24 {
                        col = scale_col(st.neon, 0.35);
                        emi = scale_col(st.neon, 0.6);
                    } else if edge || ly >= shop_h - 12 {
                        col = st.frame;
                    } else if (38..41).contains(&ly) {
                        col = [150, 154, 160]; // push bar
                        met = 200;
                        rgh = 60;
                    } else {
                        let warm = blend([70, 96, 120], [150, 104, 58], st.shop_warm);
                        col = scale_col(warm, if door_l { 0.85 } else { 0.7 });
                        emi = scale_col(warm, 0.52);
                        rgh = 24;
                    }
                    ht = 0.12;
                } else {
                    // Display window: soft interior — back wall
                    // gradient, hanging lamps, shelf boards with
                    // muted product blocks, counter. Large shapes
                    // only; the old camo came from tiny hash cells.
                    let u = lx as f32 / 96.0;
                    let v = (ly - 15) as f32 / (shop_h - 24) as f32;
                    let back = blend([196, 214, 228], [238, 196, 138], st.shop_warm);
                    let mut interior = scale_col(back, 1.02 - v * 0.38);
                    // Shelf boards + product blocks.
                    let shelf_row = ((v * 3.0) as i32).clamp(0, 2);
                    let shelf_v = v * 3.0 - shelf_row as f32;
                    if v > 0.30 && v < 0.88 {
                        if shelf_v > 0.88 {
                            interior = scale_col([92, 70, 48], 0.9);
                        } else {
                            let cell =
                                hash2i((lx / 13) as i32, shelf_row * 7 + bay as i32, seed ^ 0x5409);
                            if cell > 0.30 {
                                let palette = [
                                    [172, 108, 96],
                                    [104, 148, 168],
                                    [184, 156, 100],
                                    [120, 164, 128],
                                    [156, 124, 168],
                                    [196, 176, 150],
                                ];
                                let c = palette[(cell * 23.0) as usize % palette.len()];
                                interior = blend(interior, c, 0.52);
                            }
                        }
                    }
                    if v >= 0.88 {
                        interior = scale_col([96, 72, 50], 0.95 - u * 0.15); // counter
                    }
                    // Hanging lamps: bright cores near the top.
                    let mut lamp = 0.0f32;
                    for cx in [24.0f32, 48.0, 72.0] {
                        let dx = lx as f32 - cx;
                        let dy = ly as f32 - 23.0;
                        let d2 = dx * dx + dy * dy;
                        if d2 < 120.0 {
                            lamp = lamp.max(1.0 - d2 / 120.0);
                        }
                    }
                    interior = blend(interior, [255, 240, 205], lamp * 0.9);
                    // Mullions + glass reflection streak.
                    if lx % 24 < 2 || ly == 15 {
                        col = st.frame;
                        ht = 0.45;
                        rgh = 90;
                        met = 120;
                    } else {
                        let streak = ((fx + fy * 0.6) % 90.0) < 7.0;
                        col = scale_col(interior, 0.32);
                        if streak {
                            col = blend(col, [190, 215, 235], 0.30);
                        }
                        emi = scale_col(interior, 0.52 + lamp * 0.34);
                        ht = 0.15;
                        rgh = 22;
                    }
                }
                // AO under the fascia.
                if (15..22).contains(&ly) {
                    col = scale_col(col, 0.72 + (ly - 15) as f32 * 0.04);
                }
            } else {
                // ---- upper floors ----
                // Wall material pattern per style.
                match style {
                    0 | 5 => {
                        // Brick courses: 3 px course, 11 px brick,
                        // staggered, per-brick hue, mortar lines.
                        let course = (y / 3) as i32;
                        let offset = if course % 2 == 0 { 0 } else { 6 };
                        let brick = ((x as i32 + offset) / 11) as i32;
                        let bh = hash2i(brick, course, seed ^ 0xb21c);
                        if y % 3 == 2 || (x as i32 + offset) % 11 == 10 {
                            col = scale_col(st.trim, 0.52);
                            ht = 0.42;
                        } else {
                            col = blend(st.wall_alt, st.wall, bh);
                            if bh > 0.93 {
                                col = scale_col(col, 0.62); // dark header
                            }
                            if style == 5 {
                                // Painted brick: peeling patches
                                // reveal the brick beneath.
                                let peel = vnoise(fx * 0.03, fy * 0.03, seed ^ 0x9ee1);
                                if peel > 0.72 {
                                    col = blend(col, [128, 84, 66], (peel - 0.72) * 2.6);
                                }
                            }
                            col = scale_col(col, 0.93 + grain * 0.14);
                            ht = 0.58;
                        }
                        rgh = 218;
                    }
                    1 => {
                        // Concrete panels: floor-height panels,
                        // seams, form-tie holes, patch stains.
                        let seam = x % 64 < 2 || ((fy - cornice_h as f32) % floor_h) < 2.0;
                        if seam {
                            col = scale_col(col, 0.55);
                            ht = 0.40;
                        }
                        if x % 64 == 32
                            && ((fy - cornice_h as f32) % floor_h - floor_h / 2.0).abs() < 1.5
                        {
                            col = scale_col(col, 0.6);
                        }
                        let patch = vnoise(fx * 0.02 + 7.0, fy * 0.02, seed ^ 0x9a7c);
                        if patch > 0.74 {
                            col = scale_col(col, 0.88);
                        }
                        rgh = 205;
                    }
                    2 => {
                        // Curtain wall: spandrel panel below each
                        // window band, dark teal, subtle sheen.
                        let in_floor = (fy - cornice_h as f32) % floor_h;
                        col = blend(st.wall_alt, st.wall, 0.4 + blotch * 0.6);
                        if in_floor > floor_h - 9.0 {
                            col = scale_col(col, 0.72);
                        }
                        col = scale_col(col, 0.95 + grain * 0.1);
                        rgh = 60;
                        met = 90;
                        ht = 0.5;
                    }
                    3 => {
                        // Stone ashlar: 48x17 blocks, bevel light
                        // top / shadow bottom, staggered joints.
                        let row = (y / 17) as i32;
                        let offset = if row % 2 == 0 { 0 } else { 24 };
                        let block = ((x as i32 + offset) / 48) as i32;
                        let bh = hash2i(block, row, seed ^ 0x570e);
                        col = blend(st.wall_alt, st.wall, 0.3 + bh * 0.7);
                        col = scale_col(col, 0.94 + grain * 0.12);
                        if y % 17 == 0 {
                            col = scale_col(col, 1.14);
                        } else if y % 17 == 16 {
                            col = scale_col(col, 0.58);
                            ht = 0.40;
                        } else if (x as i32 + offset) % 48 == 47 {
                            col = scale_col(col, 0.66);
                            ht = 0.42;
                        }
                        rgh = 210;
                    }
                    _ => {
                        // Metal panel: vertical seams every 32 px,
                        // per-panel tone + sheen, rivet dots.
                        let panel = (x / 32) as i32;
                        let ph = hash2i(panel, tier as i32, seed ^ 0x9e7a);
                        col = blend(st.wall_alt, st.wall, ph);
                        let sheen = 1.0 - ((x % 32) as f32 / 32.0 - 0.5).abs() * 0.22;
                        col = scale_col(col, sheen * (0.96 + grain * 0.08));
                        if x % 32 < 2 {
                            col = scale_col(col, 0.5);
                            ht = 0.38;
                        }
                        if x % 32 == 4 && y % 26 == 4 {
                            col = scale_col(col, 1.25);
                        }
                        rgh = 88;
                        met = 185;
                    }
                }
                // Floor band shadow line + grime streaks.
                let in_floor = (fy - cornice_h as f32) % floor_h;
                if in_floor < 2.0 {
                    col = scale_col(col, 0.62);
                } else if in_floor < 6.0 {
                    col = scale_col(col, 0.86);
                }
                let streak = vnoise(fx * 0.35, 3.0, seed ^ 0x5717);
                if streak > 0.66 {
                    col = scale_col(col, 1.0 - (streak - 0.66) * 1.1);
                }
                // Wave 6: rain-washed band low on each floor
                // (splash-back + runoff darkening toward the
                // floor line) so walls are not one flat tone.
                let in_floor2 = (fy - cornice_h as f32) % floor_h;
                let wash = (in_floor2 / floor_h).clamp(0.0, 1.0);
                col = scale_col(col, 1.0 - wash * wash * 0.13);
                // Corner AO.
                let edge = fx.min(w as f32 - fx);
                if edge < 10.0 {
                    col = scale_col(col, 0.78 + edge * 0.022);
                }

                // Window cell?
                let col_i = ((fx / bay_w) as usize).min(st.cols - 1);
                let row_i = (((fy - cornice_h as f32) / floor_h) as usize).min(floors - 1);
                let (wx0, wy0, wx1, wy1) = win_rect(col_i, row_i);
                // Lintel (brick/stone) + sill shadow painted on
                // the wall around the opening.
                if matches!(style, 0 | 3 | 5)
                    && fx >= wx0 - 3.0
                    && fx < wx1 + 3.0
                    && fy >= wy0 - 5.0
                    && fy < wy0 - 1.0
                {
                    col = scale_col(st.trim, 0.96);
                    ht = 0.72;
                }
                if fx >= wx0 - 2.0 && fx < wx1 + 2.0 && fy >= wy1 && fy < wy1 + 3.0 {
                    col = scale_col(st.trim, if fy < wy1 + 1.0 { 1.05 } else { 0.55 });
                    ht = 0.78;
                }
                // Wave 6: drip streak under each sill — dark
                // runoff tongue fading down the wall, seeded
                // per window so it is not a uniform stripe.
                if fy >= wy1 + 3.0 && fy < wy1 + floor_h * 0.55 {
                    let drip_seed =
                        hash2i(col_i as i32 * 7, row_i as i32 * 13, seed ^ 0xd219);
                    if drip_seed > 0.35 {
                        let cxw = (wx0 + wx1) * 0.5
                            + (drip_seed - 0.65) * (wx1 - wx0) * 0.5;
                        let dxw = (fx - cxw).abs();
                        let fade = 1.0 - (fy - wy1) / (floor_h * 0.55);
                        if dxw < 3.5 {
                            col = scale_col(
                                col,
                                1.0 - 0.34 * fade * (1.0 - dxw / 3.5),
                            );
                        }
                    }
                }
                if fx >= wx0 && fx < wx1 && fy >= wy0 && fy < wy1 {
                    let ws = states[row_i * st.cols + col_i];
                    let u = (fx - wx0) / (wx1 - wx0);
                    let v = (fy - wy0) / (wy1 - wy0);
                    let frame_px = if style == 2 { 2.0 } else { 3.0 };
                    let in_frame = fx < wx0 + frame_px
                        || fx >= wx1 - frame_px
                        || fy < wy0 + frame_px
                        || fy >= wy1 - frame_px;
                    // Mullions: centre vertical (+ transom for
                    // tall windows, sash bars for warehouse feel
                    // on brick).
                    let mullion = (u - 0.5).abs() * (wx1 - wx0) < 1.2
                        || (st.win_h > 1.8 && (v - 0.32).abs() * (wy1 - wy0) < 1.2);
                    if in_frame || mullion {
                        col = scale_col(st.frame, 0.9 + grain * 0.2);
                        // Reveal shading: top reveal darkest.
                        if fy < wy0 + frame_px {
                            col = scale_col(col, 0.55);
                        }
                        ht = 0.30;
                        rgh = 95;
                        met = 130;
                    } else {
                        // Glass / interior.
                        ht = 0.08;
                        let blinded = ws.blind > 0.0 && v < ws.blind;
                        let curtained = ws.curtain > 0.0
                            && (u < ws.curtain * 0.5 || u > 1.0 - ws.curtain * 0.5);
                        match ws.kind {
                            4 => {
                                // Boarded: plywood planks + nails.
                                let plank = ((v * 4.0) as i32) % 2 == 0;
                                col = scale_col([138, 110, 78], if plank { 1.0 } else { 0.82 });
                                col = scale_col(col, 0.9 + grain * 0.2);
                                if (v * 4.0).fract() < 0.06 {
                                    col = scale_col(col, 0.55);
                                }
                                ht = 0.35;
                                rgh = 200;
                            }
                            5 => {
                                // Louver vent slats.
                                col = scale_col(
                                    [70, 78, 88],
                                    if (fy as i32 % 4) < 2 { 1.05 } else { 0.6 },
                                );
                                ht = 0.3;
                                rgh = 110;
                                met = 150;
                            }
                            1 | 2 | 3 => {
                                let (temp, k) = if ws.kind == 3 {
                                    ([140, 180, 255], 0.55)
                                } else if ws.kind == 2 {
                                    (ws.temp, ws.intensity * 0.30)
                                } else {
                                    (ws.temp, ws.intensity)
                                };
                                // Interior: ceiling-bright top,
                                // darker floor, lamp glow, furniture
                                // / plant silhouettes at the sill.
                                let mut interior = scale_col(temp, (1.0 - v * 0.58) * k.max(0.12));
                                let lamp_x = 0.25 + hash2i(ws.seed as i32, 3, 0x1a99) * 0.5;
                                let dx = (u - lamp_x) * (wx1 - wx0);
                                let dy = (v - 0.30) * (wy1 - wy0);
                                let glow = (1.0 - (dx * dx + dy * dy) / 260.0).clamp(0.0, 1.0);
                                interior = blend(interior, [255, 244, 214], glow * 0.32);
                                let sil = hash2i(ws.seed as i32, 7, 0x5117);
                                if v > 0.78 && u > sil * 0.6 && u < sil * 0.6 + 0.34 {
                                    interior = scale_col(interior, 0.38);
                                }
                                if hash2i(ws.seed as i32, 11, 0x9a17) > 0.6
                                    && v > 0.55
                                    && v < 0.8
                                    && u > 0.62
                                    && u < 0.9
                                {
                                    interior = scale_col(interior, 0.55); // picture / shelf
                                }
                                if blinded {
                                    let slat = if (fy as i32 % 3) == 0 { 0.62 } else { 0.92 };
                                    interior = blend(interior, scale_col(temp, 0.62), 0.65);
                                    interior = scale_col(interior, slat);
                                }
                                if curtained {
                                    interior = blend(interior, scale_col(temp, 0.5), 0.7);
                                    interior =
                                        scale_col(interior, 0.85 + ((fx as i32 % 4) as f32) * 0.05);
                                }
                                // Wave 6 blow-out fix: v0.27 pushed
                                // every lit window over the 1.25
                                // bloom knee (texel ~1.0 x factor
                                // 1.6), so windows rendered flat
                                // white-yellow with no interior.
                                // Now peak window HDR ~0.8: colour
                                // and silhouettes survive ACES,
                                // only signs/lamps bloom.
                                col = scale_col(interior, 0.34);
                                emi = scale_col(interior, 0.86);
                                rgh = 38;
                            }
                            _ => {
                                // Dark reflective glass: sky gradient
                                // + diagonal neon streak + faint
                                // curtain / interior shadow.
                                // Wave 6: per-window glass tone —
                                // identical dark panes read as a
                                // printed grid; real glass varies
                                // with interior depth/curtains.
                                let gtone = 0.75
                                    + hash2i(ws.seed as i32, 23, 0x91a5) * 0.55;
                                let sky = scale_col(
                                    blend([24, 36, 56], [62, 90, 124], 1.0 - v),
                                    gtone,
                                );
                                col = sky;
                                let streak = ((fx * 0.7 + fy
                                    + hash2i(ws.seed as i32, 29, 0x77c1) * 40.0)
                                    % 64.0)
                                    < 5.0;
                                if streak {
                                    col = blend(col, scale_col(st.neon, 0.8), 0.28);
                                }
                                if curtained {
                                    col = blend(col, [88, 84, 80], 0.55);
                                } else if blinded {
                                    col = blend(col, [96, 100, 106], 0.5);
                                    if (fy as i32 % 3) == 0 {
                                        col = scale_col(col, 0.7);
                                    }
                                }
                                col = scale_col(col, 0.955 + grain * 0.09);
                                rgh = 16;
                            }
                        }
                    }
                }
            }

            base[idx * 4] = col[0];
            base[idx * 4 + 1] = col[1];
            base[idx * 4 + 2] = col[2];
            base[idx * 4 + 3] = 255;
            emissive[idx * 4] = emi[0];
            emissive[idx * 4 + 1] = emi[1];
            emissive[idx * 4 + 2] = emi[2];
            emissive[idx * 4 + 3] = 255;
            height[idx] = ht;
            rough[idx] = rgh;
            metal[idx] = met;
        }
    }

    // Baked light spill: soft halos below lit windows and a
    // warm wash above the shop fascia, painted into emissive.
    let mut add_spill = |x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3], peak: f32| {
        for yy in y0.max(0)..y1.min(h as i32) {
            let tv = (yy - y0) as f32 / (y1 - y0).max(1) as f32;
            for xx in x0.max(0)..x1.min(w as i32) {
                let tu = (xx - x0) as f32 / (x1 - x0).max(1) as f32;
                let fall = (1.0 - tv) * (1.0 - (tu - 0.5).abs() * 2.0).max(0.0);
                let k = peak * fall;
                if k <= 0.01 {
                    continue;
                }
                let idx = (yy as u32 * w + xx as u32) as usize;
                for c in 0..3 {
                    let add = (color[c] as f32 * k) as u32;
                    emissive[idx * 4 + c] = (emissive[idx * 4 + c] as u32 + add).min(255) as u8;
                }
            }
        }
    };
    for row in 0..floors {
        for col_i in 0..st.cols {
            let ws = states[row * st.cols + col_i];
            if ws.kind == 1 {
                let (wx0, _wy0, wx1, wy1) = win_rect(col_i, row);
                add_spill(
                    wx0 as i32 - 4,
                    wy1 as i32 + 2,
                    wx1 as i32 + 4,
                    wy1 as i32 + 16,
                    ws.temp,
                    0.10 * ws.intensity,
                );
            }
        }
    }
    // Shop glow wash on the first floor + neon fascia spill.
    add_spill(
        8,
        (h - shop_h) as i32 - 26,
        w as i32 - 8,
        (h - shop_h) as i32,
        blend([255, 190, 120], st.neon, 0.35),
        0.13,
    );

    // Normal + MR at half resolution (relief survives, bundle
    // size halves); albedo + emissive stay full.
    let (hw2, hh2) = (w / 2, h / 2);
    let mut height2 = vec![0.0f32; (hw2 * hh2) as usize];
    let mr = tex(hw2, hh2, |x, y| {
        let mut r = 0u32;
        let mut m = 0u32;
        let mut ht = 0.0f32;
        for dy in 0..2 {
            for dx in 0..2 {
                let idx = ((y * 2 + dy) * w + x * 2 + dx) as usize;
                r += rough[idx] as u32;
                m += metal[idx] as u32;
                ht += height[idx];
            }
        }
        height2[(y * hw2 + x) as usize] = ht / 4.0;
        [0, (r / 4) as u8, (m / 4) as u8, 255]
    });
    let name = format!("facade-{style}-{tier}");
    (
        SurfaceMaps {
            base: png_step(&format!("{name}.png"), w, h, base, 8),
            normal: normal_from_height(&format!("{name}-normal.png"), hw2, hh2, &height2, 3.1),
            mr: png(&format!("{name}-mr.png"), hw2, hh2, mr),
        },
        png_step(&format!("{name}-lit.png"), w, h, emissive, 8),
    )
}

/// Striped awning canvas (style colour + cream), scalloped
/// valance shading baked into the lower rows.
fn awning_texture(color: [u8; 3]) -> (String, Vec<u8>) {
    let (w, h) = (128u32, 64u32);
    let rgba = tex(w, h, |x, y| {
        let stripe = (x / 16) % 2 == 0;
        let mut col = if stripe { color } else { [232, 224, 208] };
        let shade = 0.82 + (y as f32 / h as f32) * 0.18;
        col = scale_col(col, shade);
        if y > h - 10 && (x % 16) < 8 {
            col = scale_col(col, 0.78); // scallop shadow
        }
        [col[0], col[1], col[2], 255]
    });
    png(
        &format!("awning-{}-{}-{}.png", color[0], color[1], color[2]),
        w,
        h,
        rgba,
    )
}

/// Sidewalk light-spill gradient: alpha + emissive fall off
/// away from the shopfront (v=1 edge is at the facade).
fn spill_texture() -> (String, Vec<u8>) {
    let (w, h) = (64u32, 64u32);
    let rgba = tex(w, h, |x, y| {
        let u = x as f32 / w as f32;
        let v = y as f32 / h as f32;
        let edge = (1.0 - (u - 0.5).abs() * 2.0).clamp(0.0, 1.0);
        let a = (v * v * edge.powf(0.6) * 0.55).clamp(0.0, 0.55);
        [255, 214, 160, (a * 255.0) as u8]
    });
    png("spill.png", w, h, rgba)
}

// Tiny 5x7 bitmap font for signage text (A-Z, 0-9, space,
// and the punctuation real OSM names carry). Lowercase is
// uppercased by the texture builder; styling is original
// Sevyn neon/fascia/guide-panel work, never a copied logo.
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
        // Punctuation in real OSM business/destination names
        // (Dunkin', Barnes & Noble, M&M Bistro, I-84 East).
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '&' => [0x0c, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0d],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0c, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        ':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0e, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        _ => [0; 7],
    }
}

/// Neon sign texture with a soft glow halo (dilated dim pass
/// under a bright core) — bloom picks the core up at night.
fn sign_texture(text: &str, color: [u8; 3]) -> (String, Vec<u8>) {
    sign_texture_lines(&[text], color, [5, 5, 9])
}

/// Multi-line sign texture: business fascias (one line, name
/// wrapped by the caller when long) and green highway guide
/// panels (exit / route / destinations). Text is uppercased;
/// characters outside the 5x7 font render as spaces, so an
/// accented OSM name degrades honestly instead of panicking.
fn sign_texture_lines(
    lines: &[&str],
    color: [u8; 3],
    bg: [u8; 3],
) -> (String, Vec<u8>) {
    let (w, h, rgba) = sign_texture_rgba(lines, color, bg);
    let slug: String = lines
        .join("-")
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    png(&format!("sign-{}.png", slug.trim_matches('-')), w, h, rgba)
}

/// Raw RGBA behind sign_texture_lines (tests assert glyph
/// texels without needing the textures feature's PNG decode).
fn sign_texture_rgba(
    lines: &[&str],
    color: [u8; 3],
    bg: [u8; 3],
) -> (u32, u32, Vec<u8>) {
    let scale = 4u32;
    let char_w = 6 * scale;
    let line_h = 9 * scale;
    let upper: Vec<String> = lines
        .iter()
        .map(|l| {
            l.chars()
                .map(|c| {
                    let u = c.to_ascii_uppercase();
                    if u.is_ascii() { u } else { ' ' }
                })
                .collect()
        })
        .collect();
    let cols = upper.iter().map(|l| l.len()).max().unwrap_or(0) as u32;
    let w = (cols * char_w + 32).max(128);
    let h = (upper.len().max(1) as u32) * line_h + 24;
    let lit = |x: i32, y: i32| -> bool {
        if x < 4 || y < 4 || x >= w as i32 - 4 || y >= h as i32 - 4 {
            return x >= 0 && y >= 0 && x < w as i32 && y < h as i32;
        }
        let lx = x - 16;
        let ly = y - 12;
        if lx < 0 || ly < 0 {
            return false;
        }
        let li = (ly as u32 / line_h) as usize;
        if li >= upper.len() {
            return false;
        }
        let line = &upper[li];
        // Centre each line in the panel.
        let line_w = line.len() as i32 * char_w as i32;
        let gx0 = lx - ((w as i32 - 32 - line_w) / 2).max(0);
        if gx0 < 0 {
            return false;
        }
        let ci = (gx0 as u32 / char_w) as usize;
        if ci >= line.len() {
            return false;
        }
        let gx = (gx0 as u32 % char_w) / scale;
        let gy = (ly as u32 % line_h) / scale;
        if gx >= 5 || gy >= 7 {
            return false;
        }
        let row = glyph(line.chars().nth(ci).unwrap_or(' '))[gy as usize];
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
                        ((color[0] as f32 * k) as u8).saturating_add(bg[0]),
                        ((color[1] as f32 * k) as u8).saturating_add(bg[1]),
                        ((color[2] as f32 * k) as u8).saturating_add(bg[2]),
                        255,
                    ];
                }
            }
        }
        [bg[0], bg[1], bg[2], 255]
    });
    (w, h, rgba)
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
        // v0.27.0: roughness range 62..98 -> 40..68 (0.16..0.27)
        // and metal flake 40 -> 90, so paint holds a tinted
        // neon/streetlight reflection instead of going matte.
        let r = 40.0 + fbm(x as f32 * 0.3, y as f32 * 0.3, 0x9ee1) * 28.0;
        [0, r as u8, 90, 255]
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
            (1.0 - streak / 9.0) * 42.0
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

/// Storefront interior emissive: warm back wall, hanging
/// lamps with halos, shelf boards with muted product blocks,
/// counter with stools, poster rectangles — large soft shapes
/// (the old tiny hash cells read as camo at street distance).
fn storefront_texture() -> (String, Vec<u8>) {
    let (w, h) = (384u32, 192u32);
    let rgba = tex(w, h, |x, y| {
        let u = x as f32 / w as f32;
        let v = y as f32 / h as f32;
        // Back wall + ceiling falloff.
        let mut col = scale_col([240, 204, 152], 1.04 - v * 0.42);
        // Shelf boards with product blocks.
        if v > 0.34 && v < 0.82 {
            let row = ((v - 0.34) / 0.16) as i32;
            let row_v = (v - 0.34) / 0.16 - row as f32;
            if row_v > 0.88 {
                col = [96, 72, 48];
            } else {
                let cell = hash2i((x / 22) as i32, row * 5, 0x9a0d);
                if cell > 0.28 {
                    let palette = [
                        [176, 112, 98],
                        [108, 152, 172],
                        [188, 160, 104],
                        [124, 168, 132],
                        [160, 128, 172],
                        [200, 180, 154],
                    ];
                    let c = palette[(cell * 19.0) as usize % palette.len()];
                    col = blend(col, c, 0.58);
                }
            }
        }
        // Counter + stool silhouettes.
        if v >= 0.82 {
            col = scale_col([104, 78, 54], 1.0 - u * 0.18);
            if v > 0.90 && (x % 64) > 24 && (x % 64) < 40 {
                col = [62, 46, 34];
            }
        }
        // Hanging lamps: cord, shade, bright core + halo.
        for cx in [64.0f32, 192.0, 320.0] {
            let dx = x as f32 - cx;
            if dx.abs() < 1.5 && y < 26 {
                col = [52, 44, 36];
            }
            let dy = y as f32 - 36.0;
            let d2 = dx * dx + dy * dy;
            if d2 < 900.0 {
                col = blend(col, [255, 238, 200], (1.0 - d2 / 900.0) * 0.75);
            }
            if d2 < 110.0 {
                col = [255, 246, 220];
            }
        }
        // Poster rectangles on the glass.
        if (28..76).contains(&x) && (58..118).contains(&y) {
            col = blend(col, [92, 180, 205], 0.82);
            if (38..66).contains(&x) && (70..84).contains(&y) {
                col = [240, 244, 248];
            }
        }
        if (312..356).contains(&x) && (66..122).contains(&y) {
            col = blend(col, [226, 120, 150], 0.82);
            if (322..346).contains(&x) && (78..92).contains(&y) {
                col = [250, 240, 226];
            }
        }
        [col[0], col[1], col[2], 255]
    });
    png("storefront.png", w, h, rgba)
}

/// Distant skyline silhouette: varied tower widths/heights
/// with setbacks and antennas, warm/cool lit windows, rooftop
/// beacons, haze lightening toward the base (alpha-masked).
fn skyline_texture() -> (String, Vec<u8>) {
    let (w, h) = (1024u32, 384u32);
    let mut rng = Rng(0x5411);
    // (x, width, height, setback width shrink, antenna)
    let mut towers: Vec<(u32, u32, u32, u32, bool)> = Vec::new();
    let mut tx = 0u32;
    while tx < w {
        let tw = 26 + (rng.next_f32() * 46.0) as u32;
        let th = 110 + (rng.next_f32() * 250.0) as u32;
        let shrink = if rng.next_f32() < 0.45 {
            6 + (rng.next_f32() * 12.0) as u32
        } else {
            0
        };
        towers.push((tx, tw, th, shrink, rng.next_f32() < 0.3));
        tx += tw + 2 + (rng.next_f32() * 10.0) as u32;
    }
    let rgba = tex(w, h, |x, y| {
        for (i, (tx, tw, th, shrink, antenna)) in towers.iter().enumerate() {
            let top = h - th;
            // Setback: top 18% narrower.
            let inset = if y < top + th / 5 { *shrink } else { 0 };
            if x >= tx + inset && x < tx + tw - inset && y >= top {
                // Antenna + beacon.
                if *antenna && x == tx + tw / 2 && y >= top.saturating_sub(26) && y < top {
                    return [16, 20, 32, 255];
                }
                let haze = (y as f32 / h as f32).powf(1.6);
                let body = blend([14, 18, 30], [52, 66, 96], haze * 0.75);
                // Window grid with per-window state.
                let cell_x = (x - tx) / 7;
                let cell_y = (y - top) / 10;
                if (x - tx) % 7 < 4
                    && (y - top) % 10 < 6
                    && x > tx + inset + 2
                    && x + 3 < tx + tw - inset
                {
                    let lit = hash2i(cell_x as i32 + i as i32 * 131, cell_y as i32, 0x1117);
                    if lit > 0.58 {
                        let warm = hash2i(cell_x as i32, cell_y as i32 + i as i32 * 57, 0x7e99);
                        let c = if warm > 0.72 {
                            [168, 214, 255]
                        } else if warm > 0.4 {
                            [255, 214, 150]
                        } else {
                            [255, 186, 112]
                        };
                        let k = 0.45 + lit * 0.55 - haze * 0.25;
                        return [
                            (c[0] as f32 * k) as u8,
                            (c[1] as f32 * k) as u8,
                            (c[2] as f32 * k) as u8,
                            255,
                        ];
                    }
                    return [
                        scale_col(body, 1.25)[0],
                        scale_col(body, 1.25)[1],
                        scale_col(body, 1.25)[2],
                        255,
                    ];
                }
                return [body[0], body[1], body[2], 255];
            }
            if *antenna && x == tx + tw / 2 && y + 27 == h - th {
                return [255, 70, 70, 255]; // beacon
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
// Cars. Four original body styles (hatch/coupe/sedan/SUV),
// lofted smooth-shaded panels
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
    let mut paint = mat("paint", [1.0, 1.0, 1.0, 1.0], 0.5, 1.0);
    apply_maps(&mut paint, paint_maps());
    paint.normal_scale = 0.6;
    let mut glass = mat("glass", [0.55, 0.65, 0.85, 0.62], 0.9, 0.04);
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
    // 11-point half-profile (leap B): rocker tuck, haunch swell
    // at 62% of the flank, a shoulder crease that pinches in
    // before the tumblehome, then a crowned deck/hood. The old
    // 7-point profile read as a slab side with a flat top; the
    // smooth loft normals now roll over real curvature and the
    // crease catches a highlight line down the flank.
    let flank = shoulder - bottom;
    vec![
        (0.0, bottom),
        (w * 0.52, bottom),
        (w * 0.82, bottom + 0.02),
        (w * 0.96, bottom + flank * 0.28),
        (w, bottom + flank * 0.62),
        (w * 0.99, shoulder),
        (w * 0.925, shoulder + (top - shoulder) * 0.42),
        (top_half + 0.075, top - 0.035),
        (top_half * 0.62, top + 0.012),
        (top_half * 0.30, top + 0.02),
        (0.0, top + 0.022),
    ]
}

fn cabin_profile(w: f32, base: f32, top: f32) -> Vec<(f32, f32)> {
    // 10-point glasshouse profile (leap B): near-vertical lower
    // glass, tumblehome rolling into a crowned roof rail instead
    // of the old straight chamfer to a flat top.
    let h = top - base;
    vec![
        (0.0, base),
        (w * 0.62, base),
        (w * 0.92, base + 0.035),
        (w, base + h * 0.30),
        (w * 0.975, base + h * 0.56),
        (w * 0.905, base + h * 0.78),
        (w * 0.80, top - 0.055),
        (w * 0.62, top - 0.012),
        (w * 0.34, top + 0.012),
        (0.0, top + 0.016),
    ]
}

/// Densify loft sections for a LOD: hero interpolates a
/// midpoint section between every authored pair (the authored
/// 10/11-point profiles carry the curvature now — linear
/// profile subdivision only added tris, no shape); far keeps a
/// section subset (arch stations kept) and decimates profile
/// points so the silhouette survives at ~half the ring.
fn lod_sections(sections: Vec<(f32, Vec<(f32, f32)>)>, lod: u8) -> Vec<(f32, Vec<(f32, f32)>)> {
    match lod {
        0 => {
            let mut out = Vec::new();
            for pair in sections.windows(2) {
                out.push((pair[0].0, pair[0].1.clone()));
                let mid_profile: Vec<(f32, f32)> = pair[0]
                    .1
                    .iter()
                    .zip(pair[1].1.iter())
                    .map(|(a, b)| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0))
                    .collect();
                out.push(((pair[0].0 + pair[1].0) / 2.0, mid_profile));
            }
            let last = sections.last().unwrap();
            out.push((last.0, last.1.clone()));
            out
        }
        2 => {
            let last = sections.len() - 1;
            sections
                .into_iter()
                .enumerate()
                .filter(|(i, _)| i % 2 == 0 || *i == last)
                .map(|(_, (z, profile))| {
                    let plast = profile.len() - 1;
                    let profile = profile
                        .into_iter()
                        .enumerate()
                        .filter(|(i, _)| i % 2 == 0 || *i == plast)
                        .map(|(_, pt)| pt)
                        .collect();
                    (z, profile)
                })
                .collect()
        }
        _ => sections,
    }
}

/// Shared car construction; `style`: 0 hatch, 1 coupe, 2 sedan,
/// 3 SUV (tall/wide scale of the shared construction + roof
/// rails, side steps, squared arch trim, upright tail).
/// `lod`: 0 hero (player/garage, 8-12k tris: densified lofts,
/// panel-gap geometry, light/grille/interior/underbody detail),
/// 1 traffic mid (the previous production detail, ~2.2k),
/// 2 far (silhouette + lights/neon, ~1k). Original design.
fn car_glb(style: u8, lod: u8) -> Vec<u8> {
    let hero = lod == 0;
    let far = lod == 2;
    let mut b = Builder::default();

    // --- Interior first (drawn before the glass prim) ---
    // Far LOD: tinted glass over a dark tub only.
    b.box_part(M_INTERIOR, [0.0, 0.52, -0.1], [1.44, 0.10, 2.5]); // floor tub
    if !far {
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
    }

    // --- Lofted lower body with wheel arches ---
    // (z, half_w, bottom, shoulder, top, top_half)
    let rear_top = [1.02f32, 0.94, 0.96, 1.06][style as usize];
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
    .map(|(z, w, bot, sh, top, th)| {
        // Leap B silhouette split: coupe drops its nose and
        // pinches the shoulder (long-hood GT stance), hatch
        // keeps a high square tail, sedan sits a touch wider
        // and taller-shouldered, SUV pre-scales here and takes
        // the tall/wide scale_all at the end.
        let (mut w, mut sh, mut top, mut th) = (*w, *sh, *top, *th);
        match style {
            1 => {
                w *= 0.99;
                sh -= 0.02;
                if *z > 0.6 {
                    top -= 0.055 * ((*z - 0.6) / 1.6);
                }
                if *z < -1.3 {
                    top -= 0.02;
                }
            }
            0 => {
                if *z < -1.3 {
                    th += 0.05; // square hatch tail, less taper
                }
                if *z > 1.5 {
                    top += 0.015;
                }
            }
            2 => {
                w *= 1.01;
                sh += 0.012;
            }
            _ => {
                w *= 1.02;
                sh += 0.03;
                top += 0.05;
                th += 0.05;
            }
        }
        (*z, body_profile(w, *bot, sh, top, th))
    })
    .collect();
    b.loft(M_PAINT, &lod_sections(sections, lod));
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
            let flare_steps = if hero {
                13
            } else if far {
                5
            } else {
                7
            };
            for i in 0..flare_steps {
                let a = (i as f32 / (flare_steps - 1) as f32) * std::f32::consts::PI;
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
        1 => (-1.34, 0.96, 1.25, 0.77), // coupe: low, set back, long hood
        3 => (-1.60, 0.98, 1.44, 0.82), // SUV: long roof (scaled tall later)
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
                (cabin_w * 0.58, *y - 0.07),
                (cabin_w * 0.78, *y - 0.045),
                (cabin_w * 0.86, *y - 0.005),
                (cabin_w * 0.74, *y + 0.032),
                (cabin_w * 0.46, *y + 0.048),
                (0.0, *y + 0.055),
            ],
        )
    })
    .collect();
    b.loft(M_PAINT, &lod_sections(roof_sections, lod));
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
        if far {
            break;
        }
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
    for i in 0..if far { 0 } else { 5 } {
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

    // --- Light signatures per style (leap B): coupe slim DRL
    // brow + ducktail brake strip, hatch full-width rear bar,
    // sedan segmented rear lamps, SUV stacked quad lamps +
    // upright tail lamps. Quads/boxes only; far keeps the bar.
    for sx in [-1.0f32, 1.0] {
        // Wrap-around headlight side lens on the fender.
        b.flank_quad(M_HEAD, sx, 0.905, 0.645, 0.71, 1.94, 2.13);
        if !far {
            // DRL brow over each headlight.
            b.plane_z(M_HEAD, [sx * 0.58, 0.775, 2.245], 0.52, 0.028);
            // Reverse lamp inset in the rear cluster.
            b.quad(
                M_PLATE,
                [
                    [sx * 0.74, 0.635, -2.215],
                    [sx * 0.58, 0.635, -2.215],
                    [sx * 0.58, 0.685, -2.215],
                    [sx * 0.74, 0.685, -2.215],
                ],
                [0.0, 0.0, -1.0],
            );
        }
        if style == 3 && !far {
            // Stacked second lamp row (SUV signature).
            b.box_taper(M_DARK, [sx * 0.58, 0.50, 2.15], [0.50, 0.12, 0.16], [0.9, 0.6]);
            for dx in [0.44f32, 0.68] {
                if hero {
                    b.cylinder_z(M_HEAD, [sx * dx, 0.50, 2.24], 0.042, 0.03, 12);
                } else {
                    b.plane_z(M_HEAD, [sx * dx, 0.50, 2.24], 0.075, 0.075);
                }
            }
            b.rear_quad(M_TAIL, sx * 0.77, sx * 0.87, 0.69, 1.03, -2.19);
        }
    }
    if style == 0 || style == 3 {
        // Full-width rear light bar (hatch/SUV), segmented.
        let segs = if far { 5 } else { 11 };
        for i in 0..segs {
            let x = -0.70 + i as f32 * (1.40 / (segs - 1) as f32);
            b.rear_quad(M_TAIL, x - 0.052, x + 0.052, 0.822, 0.868, -2.20);
        }
    }
    if style == 1 && !far {
        // Coupe third brake strip in the ducktail.
        for i in 0..7 {
            let x = -0.42 + i as f32 * 0.14;
            b.rear_quad(M_TAIL, x - 0.055, x + 0.055, 1.0, 1.03, -2.21);
        }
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
        if style == 2 || style == 3 {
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
        b.box_part(M_DARK, [sx * 1.02, 0.972, 0.76], [0.18, 0.025, 0.22]); // lower cap
        if !far {
            b.flank_quad(M_HEAD, sx, 1.118, 1.005, 1.035, 0.66, 0.86); // mirror indicator
        }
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

    if hero {
        car_hero_detail(&mut b, style, cabin_z0, cabin_z1, roof_y, cabin_w);
    } else if lod == 1 {
        car_traffic_detail(&mut b, style, cabin_z0, cabin_z1, roof_y, cabin_w);
    }

    // --- Glass last (blend prim draws after interior/paint) ---
    b.loft(M_GLASS, &lod_sections(cabin_sections, lod));

    if style == 3 {
        // SUV: tall/wide scale of the whole construction, then
        // SUV-only kit in final coordinates — roof rails, side
        // steps, squared arch trim, roof spoiler, upright tail
        // panel. Wheels stay the shared 0.34 m radius; the arch
        // apex lifts to ~0.73 so the tyre tucks with clearance.
        b.scale_all([1.04, 1.18, 1.0]);
        let roof_top = (roof_y + 0.055) * 1.18;
        for sx in [-1.0f32, 1.0] {
            b.box_part(M_CHROME, [sx * 0.60, roof_top + 0.035, -0.35], [0.04, 0.035, 1.65]);
            if hero {
                for rz in [-1.18f32, -0.32, 0.54] {
                    b.box_part(M_DARK, [sx * 0.62, roof_top + 0.012, rz], [0.07, 0.035, 0.12]);
                }
            }
            b.box_taper(M_TRIM, [sx * 0.99, 0.17, 0.0], [0.16, 0.07, 1.80], [0.85, 0.95]);
            // Squared arch trim over the round flare.
            for az in [1.325f32, -1.325] {
                b.flank_quad(M_TRIM, sx, 1.005, 0.815, 0.905, az - 0.51, az + 0.51);
                for dz in [-0.48f32, 0.48] {
                    b.flank_quad(M_TRIM, sx, 1.005, 0.37, 0.83, az + dz - 0.045, az + dz + 0.045);
                }
            }
        }
        b.box_rot(M_TRIM, [0.0, roof_top + 0.02, -1.72], [1.42, 0.05, 0.38], [-0.16, 0.0, 0.0]);
        b.rear_quad(M_DARK, -0.65, 0.65, 0.83, 1.13, -2.205); // tailgate panel
        b.rear_quad(M_CHROME, -0.45, 0.45, 1.082, 1.118, -2.215);
    }

    let base = ["car-hatch", "car-coupe", "car-sedan", "car-suv"][style as usize];
    let name = match lod {
        0 => base.to_string(),
        1 => format!("{base}-lod1"),
        _ => format!("{base}-lod2"),
    };
    b.finish(&name, car_materials())
}

/// 2013 Honda Accord EX-L sedan hero car (Kevon 2026-12-30:
/// "Underground cars don't look real, design the main car as a
/// 2013 Honda Accord EX-L"). Authored to the real car's
/// published dimensions, nose +Z, origin at ground centre
/// between the axles (front axle z = +wheelbase/2). The shape
/// cues are the 9th-generation sedan's: chrome grille bar over
/// a mesh grille, swept projector headlights with an LED DRL
/// strip, fog lamps, sculpted hood character lines, fastback-
/// ish greenhouse with chrome window surround, body-colour
/// mirrors with turn signals, chrome door handles, a character
/// crease through the handles, wrap-around taillights joined
/// by a chrome trunk bar, dual exhaust, shark-fin antenna,
/// panel gaps, and a leather interior visible through tinted
/// glass. The badge is a generic roundel — no Honda logo or
/// other trademark is reproduced. Wheels are the separate
/// `wheel-4` model (EX-L 17-inch split-spoke alloy) so they
/// spin/steer and swap in the garage like the other wheels.
pub const ACCORD_LENGTH_M: f32 = 4.862;
pub const ACCORD_WIDTH_M: f32 = 1.849; // body, mirrors excluded
pub const ACCORD_HEIGHT_M: f32 = 1.466;
pub const ACCORD_WHEELBASE_M: f32 = 2.776;
pub const ACCORD_TIRE_OD_M: f32 = 0.668; // P215/55R17
pub const ACCORD_RIM_DIAMETER_M: f32 = 0.4318; // 17 inch
pub const ACCORD_FRONT_AXLE_Z: f32 = ACCORD_WHEELBASE_M / 2.0;
pub const ACCORD_REAR_AXLE_Z: f32 = -ACCORD_WHEELBASE_M / 2.0;

const M_LEATHER: usize = 10;
const M_AMBER: usize = 11;
const M_WOOD: usize = 12;

fn accord_materials() -> Vec<GlbMaterial> {
    let mut mats = car_materials();
    // Clearcoat-look paint: the paint slot already gets the
    // renderer's clearcoat lobe; raise the metallic factor and
    // drop roughness so the flake MR map (rough ~0.16-0.27,
    // metal ~0.35, v0.27.0) lands at a glossy metallic-paint
    // response with a tinted reflection (effective metallic
    // ~0.26) instead of the flatter generic-car finish.
    mats[M_PAINT].metallic = 0.75;
    mats[M_PAINT].roughness = 0.68;
    // Deeper glass tint than the generic cars: the EX-L cabin
    // reads through it, but the glass itself stays dark.
    mats[M_GLASS].base_color = [0.28, 0.38, 0.54, 0.70];
    mats[M_GLASS].roughness = 0.035;
    // Chrome trim (grille bar, window surround, handles) at a
    // lower metallic factor so it reads silver in the night
    // env instead of going black between reflections.
    mats[M_CHROME].base_color = [0.86, 0.88, 0.92, 1.0];
    mats[M_CHROME].metallic = 0.60;
    mats[M_CHROME].roughness = 0.22;
    // EX-L ivory leather (visible through the tint), amber
    // indicators, and the EX-L woodgrain dash/console trim.
    mats.push(mat("leather", [0.62, 0.50, 0.36, 1.0], 0.0, 0.72));
    mats.push(emissive_mat(
        "amber",
        [0.45, 0.16, 0.02, 1.0],
        [1.9, 0.62, 0.08],
    ));
    mats.push(mat("wood-trim", [0.23, 0.12, 0.06, 1.0], 0.1, 0.32));
    mats
}

/// Lower-body loft stations: (z, half width, bottom y, crease
/// y, beltline y, deck/hood crown y, crown half width). Max
/// half width 0.9245 = 1.849 m body width; nose bumper z = +2.338 and
/// tail bumper z = -2.524 give the 4.862 m length on the 2.776 m
/// wheelbase (0.950 m front overhang, 1.136 m rear). Bottom y
/// rises on a 0.30 m circle around each axle so the arch lip
/// clears the 0.334 m tire radius with a stock gap.
const ACCORD_STATIONS: [[f32; 7]; 28] = [
    [-2.490, 0.795, 0.320, 0.760, 0.880, 1.015, 0.600],
    [-2.470, 0.865, 0.260, 0.790, 0.915, 1.055, 0.660],
    [-2.340, 0.900, 0.205, 0.815, 0.945, 1.080, 0.695],
    [-2.120, 0.916, 0.175, 0.835, 0.962, 1.098, 0.710],
    [-1.920, 0.923, 0.165, 0.845, 0.970, 1.105, 0.715],
    [-1.780, 0.9245, 0.200, 0.850, 0.972, 1.100, 0.715],
    [-1.688, 0.9245, 0.334, 0.855, 0.975, 1.095, 0.710],
    [-1.588, 0.9245, 0.558, 0.860, 0.978, 1.090, 0.710],
    [-1.388, 0.9245, 0.634, 0.865, 0.980, 1.085, 0.705],
    [-1.188, 0.9245, 0.558, 0.865, 0.980, 1.080, 0.705],
    [-1.088, 0.922, 0.334, 0.860, 0.978, 1.075, 0.705],
    [-0.988, 0.920, 0.200, 0.855, 0.975, 1.070, 0.700],
    [-0.700, 0.918, 0.165, 0.850, 0.972, 0.998, 0.700],
    [-0.300, 0.916, 0.160, 0.845, 0.968, 0.995, 0.700],
    [0.100, 0.916, 0.160, 0.840, 0.965, 0.995, 0.705],
    [0.550, 0.918, 0.160, 0.840, 0.962, 1.005, 0.700],
    [0.850, 0.920, 0.170, 0.835, 0.955, 1.000, 0.695],
    [0.988, 0.922, 0.200, 0.830, 0.950, 0.985, 0.690],
    [1.088, 0.923, 0.334, 0.830, 0.948, 0.975, 0.685],
    [1.188, 0.924, 0.558, 0.828, 0.945, 0.965, 0.680],
    [1.388, 0.924, 0.634, 0.825, 0.940, 0.950, 0.670],
    [1.588, 0.922, 0.558, 0.820, 0.932, 0.925, 0.660],
    [1.688, 0.920, 0.334, 0.815, 0.925, 0.905, 0.650],
    [1.788, 0.916, 0.200, 0.805, 0.912, 0.880, 0.635],
    [1.950, 0.905, 0.170, 0.790, 0.890, 0.845, 0.610],
    [2.100, 0.888, 0.165, 0.765, 0.860, 0.810, 0.580],
    [2.240, 0.862, 0.170, 0.730, 0.820, 0.775, 0.540],
    [2.300, 0.815, 0.240, 0.680, 0.760, 0.735, 0.500],
];

/// Piecewise-linear station column (1 = half width, 3 = crease
/// y, 5 = crown y) at an arbitrary z — panel-gap, crease and
/// handle geometry hugs the loft instead of floating off it.
fn accord_station_at(z: f32, col: usize) -> f32 {
    let s = &ACCORD_STATIONS;
    if z <= s[0][0] {
        return s[0][col];
    }
    for pair in s.windows(2) {
        if z <= pair[1][0] {
            let t = (z - pair[0][0]) / (pair[1][0] - pair[0][0]);
            return pair[0][col] + (pair[1][col] - pair[0][col]) * t;
        }
    }
    s[s.len() - 1][col]
}

/// Body surface |x| at (z, y), approximated from the profile
/// shape: tucked rocker, max width at the crease, tumblehome
/// above the beltline.
fn accord_flank_x(z: f32, y: f32) -> f32 {
    let w = accord_station_at(z, 1);
    let crease = accord_station_at(z, 3);
    let belt = accord_station_at(z, 4);
    let f = if y < 0.42 {
        0.925
    } else if y < crease - 0.16 {
        0.925 + 0.065 * ((y - 0.42) / (crease - 0.58).max(0.05)).clamp(0.0, 1.0)
    } else if y <= crease + 0.03 {
        1.0
    } else if y <= belt {
        0.992 - 0.027 * ((y - crease) / (belt - crease).max(0.05)).clamp(0.0, 1.0)
    } else {
        0.94
    };
    w * f + 0.003
}

/// 12-point Accord half-profile: tucked rocker, lower-flank
/// sculpt, max width just under the character crease, crease
/// pinch, beltline shoulder, tumblehome to a crowned
/// hood/deck. `top` is the crown height (no overshoot, so the
/// authored heights are the real heights).
fn accord_profile(st: [f32; 7]) -> Vec<(f32, f32)> {
    let (_, w, bot, crease, belt, top, th) = (st[0], st[1], st[2], st[3], st[4], st[5], st[6]);
    vec![
        (0.0, bot),
        (w * 0.52, bot),
        (w * 0.83, bot + 0.02),
        (w * 0.955, bot + (crease - bot) * 0.42),
        (w * 0.992, crease - 0.085),
        (w, crease - 0.012),
        (w * 0.990, crease + 0.028),
        (w * 0.965, belt),
        (th + 0.095, belt + (top - belt) * 0.45),
        (th + 0.015, belt + (top - belt) * 0.82),
        (th * 0.60, top - 0.004),
        (0.0, top),
    ]
}

/// LOD section handling for the Accord lofts: hero densifies
/// (midpoint sections, full profile); lod1 keeps every station
/// (arch shape survives) with a decimated profile; lod2 keeps
/// a station subset (arch centres, nose and tail included)
/// with a further decimated profile.
fn accord_sections(
    sections: Vec<(f32, Vec<(f32, f32)>)>,
    lod: u8,
    lod1_profile: &[usize],
    lod2_profile: &[usize],
    lod1_stations: &[usize],
    lod2_stations: &[usize],
) -> Vec<(f32, Vec<(f32, f32)>)> {
    let decimate = |sections: Vec<(f32, Vec<(f32, f32)>)>, keep: &[usize]| {
        sections
            .into_iter()
            .map(|(z, profile)| {
                (
                    z,
                    keep.iter()
                        .filter(|i| **i < profile.len())
                        .map(|i| profile[*i])
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
    };
    match lod {
        0 => lod_sections(sections, 0),
        1 => {
            let kept: Vec<_> = if lod1_stations.is_empty() {
                sections
            } else {
                sections
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| lod1_stations.contains(i))
                    .map(|(_, s)| s)
                    .collect()
            };
            decimate(kept, lod1_profile)
        }
        _ => {
            let kept: Vec<_> = sections
                .into_iter()
                .enumerate()
                .filter(|(i, _)| lod2_stations.contains(i))
                .map(|(_, s)| s)
                .collect();
            decimate(kept, lod2_profile)
        }
    }
}

/// EX-L leather interior: bolstered front buckets, rear bench,
/// dual-screen centre stack (the 9th-gen Accord's signature
/// dash), wood trim, 3-spoke steering wheel, console + shifter,
/// door cards. Hero gets stitching/vents/buttons; lod1 keeps
/// the shapes that read through tint; lod2 silhouettes only.
fn accord_interior(b: &mut Builder, lod: u8) {
    let hero = lod == 0;
    let far = lod == 2;
    b.box_part(M_INTERIOR, [0.0, 0.50, -0.15], [1.46, 0.10, 2.45]); // floor tub
                                                                    // Dash: broad tapered slab + cowl top, dual screens.
    b.box_taper(
        M_INTERIOR,
        [0.0, 0.88, 0.58],
        [1.44, 0.30, 0.44],
        [0.94, 0.72],
    );
    if !far {
        b.box_part(M_DARK, [0.0, 1.005, 0.50], [0.34, 0.16, 0.04]); // upper display
        b.box_part(M_DARK, [0.0, 0.86, 0.42], [0.30, 0.17, 0.04]); // lower touchscreen
        if hero {
            b.box_part(M_WOOD, [0.0, 0.765, 0.42], [0.34, 0.045, 0.04]); // wood strip
        }
        b.box_part(M_INTERIOR, [0.0, 0.62, 0.02], [0.30, 0.26, 1.05]); // console
        if hero {
            b.box_part(M_WOOD, [0.0, 0.76, 0.02], [0.26, 0.03, 0.95]); // console wood
        }
    }
    // Front leather buckets + rear bench.
    for sx in [-0.38f32, 0.38] {
        b.box_taper(
            M_LEATHER,
            [sx, 0.63, -0.10],
            [0.56, 0.17, 0.56],
            [0.86, 0.86],
        );
        b.box_rot(
            M_LEATHER,
            [sx, 0.94, -0.44],
            [0.56, 0.72, 0.16],
            [-0.28, 0.0, 0.0],
        );
        b.box_part(M_LEATHER, [sx, 1.27, -0.57], [0.29, 0.17, 0.12]); // headrest
        if hero {
            for side in [-1.0f32, 1.0] {
                b.box_rot(
                    M_LEATHER,
                    [sx + side * 0.27, 0.71, -0.10],
                    [0.09, 0.17, 0.52],
                    [0.0, 0.0, side * 0.35],
                ); // cushion bolster
                b.box_rot(
                    M_LEATHER,
                    [sx + side * 0.27, 0.97, -0.47],
                    [0.09, 0.60, 0.14],
                    [-0.28, 0.0, side * 0.30],
                ); // back bolster
                b.cylinder_y(
                    M_CHROME,
                    [sx + side * 0.09, 1.19, -0.55],
                    0.013,
                    0.013,
                    0.10,
                    8,
                ); // headrest post
            }
            // Cushion/back stitching seams.
            for i in 0..3 {
                b.box_part(
                    M_WOOD,
                    [sx, 0.725, -0.28 + i as f32 * 0.18],
                    [0.44, 0.010, 0.016],
                );
                b.box_rot(
                    M_WOOD,
                    [sx, 0.82 + i as f32 * 0.19, -0.375 - i as f32 * 0.055],
                    [0.44, 0.016, 0.010],
                    [-0.28, 0.0, 0.0],
                );
            }
        }
    }
    b.box_part(M_LEATHER, [0.0, 0.66, -0.98], [1.36, 0.20, 0.46]); // rear cushion
    b.box_rot(
        M_LEATHER,
        [0.0, 0.94, -1.22],
        [1.36, 0.52, 0.15],
        [-0.24, 0.0, 0.0],
    );
    if !far {
        for x in [-0.44f32, 0.0, 0.44] {
            b.box_part(M_LEATHER, [x, 1.20, -1.30], [0.29, 0.15, 0.11]);
        }
        if hero {
            b.box_taper(
                M_LEATHER,
                [0.0, 0.79, -0.98],
                [0.34, 0.09, 0.42],
                [0.9, 0.9],
            );
        }
    }
    if far {
        return;
    }
    // Steering wheel: rim ring + 3 spokes + hub, left-hand drive.
    let rim_segs = if hero { 16 } else { 8 };
    for i in 0..rim_segs {
        let a = i as f32 / rim_segs as f32 * std::f32::consts::TAU;
        b.box_rot(
            M_DARK,
            [-0.38 + a.cos() * 0.185, 0.97 + a.sin() * 0.185, 0.34],
            [0.042, 0.095, 0.042],
            [0.0, 0.0, a],
        );
    }
    b.box_part(M_DARK, [-0.38, 0.97, 0.355], [0.34, 0.045, 0.035]); // spoke bar
    b.box_rot(
        M_DARK,
        [-0.38, 0.875, 0.355],
        [0.05, 0.16, 0.035],
        [0.0, 0.0, 0.0],
    );
    b.cylinder_z(M_DARK, [-0.38, 0.97, 0.36], 0.062, 0.055, 14); // hub
    if hero {
        b.cylinder_z(M_DARK, [-0.38, 0.97, 0.45], 0.032, 0.20, 8); // column
    }
    if hero {
        for sx in [-1.0f32, 1.0] {
            b.box_part(
                M_CHROME,
                [-0.38 + sx * 0.125, 0.97, 0.345],
                [0.07, 0.035, 0.018],
            ); // wheel buttons
        }
        // Dash vents, cluster hood, glovebox seam, pedals.
        for vx in [-0.58f32, -0.21, 0.21, 0.58] {
            b.box_part(M_DARK, [vx, 0.965, 0.42], [0.19, 0.085, 0.035]);
            for i in 0..3 {
                b.box_part(
                    M_CHROME,
                    [vx, 0.945 + i as f32 * 0.02, 0.44],
                    [0.17, 0.007, 0.010],
                );
            }
        }
        b.box_taper(M_DARK, [-0.38, 1.03, 0.46], [0.42, 0.07, 0.22], [0.85, 0.8]);
        b.box_part(M_DARK, [0.40, 0.80, 0.40], [0.52, 0.018, 0.03]);
        for px in [-0.50f32, -0.38, -0.25] {
            b.box_rot(
                M_CHROME,
                [px, 0.58, 0.40],
                [0.085, 0.15, 0.022],
                [0.5, 0.0, 0.0],
            );
        }
        // Console buttons + shifter + cupholders.
        for i in 0..8 {
            let x = -0.075 + (i % 4) as f32 * 0.05;
            let z = 0.24 - (i / 4) as f32 * 0.08;
            b.box_part(M_CHROME, [x, 0.782, z], [0.034, 0.012, 0.042]);
        }
        b.cylinder_y(M_DARK, [0.0, 0.83, -0.02], 0.020, 0.020, 0.15, 10);
        b.box_part(M_LEATHER, [0.0, 0.925, -0.02], [0.065, 0.065, 0.105]);
        for cz in [-0.28f32, -0.44] {
            b.cylinder_y(M_DARK, [0.0, 0.778, cz], 0.042, 0.042, 0.012, 14);
        }
        // Door cards: leather panel, wood strip, armrest,
        // speaker, pull handle (front + rear doors).
        for sx in [-1.0f32, 1.0] {
            for (dz, len) in [(0.12f32, 0.92f32), (-0.78, 0.78)] {
                b.box_part(M_LEATHER, [sx * 0.71, 0.72, dz], [0.05, 0.42, len]);
                b.box_part(M_WOOD, [sx * 0.675, 0.90, dz], [0.03, 0.045, len * 0.9]);
                b.box_part(
                    M_LEATHER,
                    [sx * 0.665, 0.78, dz - 0.05],
                    [0.07, 0.06, len * 0.55],
                );
                b.box_part(
                    M_CHROME,
                    [sx * 0.67, 0.855, dz - len * 0.28],
                    [0.028, 0.028, 0.20],
                );
            }
            b.cylinder_x(M_DARK, [sx * 0.68, 0.56, 0.42], 0.105, 0.035, 16);
        }
        // Rear-view mirror + visors.
        b.box_part(M_DARK, [0.0, 1.30, 0.30], [0.30, 0.095, 0.028]);
        b.box_part(M_CHROME, [0.0, 1.30, 0.282], [0.28, 0.08, 0.010]);
        for sx in [-1.0f32, 1.0] {
            b.box_rot(
                M_LEATHER,
                [sx * 0.36, 1.320, 0.34],
                [0.42, 0.018, 0.17],
                [0.32, 0.0, 0.0],
            );
        }
    }
}

/// The Accord hero car at `lod` 0 (hero), 1 (traffic) or
/// 2 (far). Same budgets as the generic cars: hero 8-13k tris,
/// lod1 ~2.2k, lod2 ~1k, paint/neon slots on every LOD.
fn accord_glb(lod: u8) -> Vec<u8> {
    let hero = lod == 0;
    let far = lod == 2;
    // Round-detail segment count by LOD (lamp bowls, badges,
    // exhaust tips): hero smooth, traffic/far cheap.
    let cyl = if hero {
        18
    } else if far {
        8
    } else {
        10
    };
    let mut b = Builder::default();

    // Interior first (drawn before the glass prim).
    accord_interior(&mut b, lod);

    // --- Lofted lower body on the real stations ---
    let body_sections: Vec<(f32, Vec<(f32, f32)>)> = ACCORD_STATIONS
        .iter()
        .map(|st| (st[0], accord_profile(*st)))
        .collect();
    b.loft(
        M_PAINT,
        &accord_sections(
            body_sections,
            lod,
            &[0, 3, 5, 7, 9, 11],
            &[0, 3, 6, 9, 11],
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                25, 26, 27,
            ],
            &[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 27],
        ),
    );
    // Underbody + arch tubs (dark, behind the wheels).
    b.box_part(M_DARK, [0.0, 0.185, -0.05], [1.52, 0.20, 4.15]);
    for (x, z) in [
        (-0.71, ACCORD_FRONT_AXLE_Z),
        (0.71, ACCORD_FRONT_AXLE_Z),
        (-0.71, ACCORD_REAR_AXLE_Z),
        (0.71, ACCORD_REAR_AXLE_Z),
    ] {
        b.box_part(M_DARK, [x, 0.36, z], [0.20, 0.62, 0.80]);
    }
    // Body-colour arch lips following the arch circle; hero
    // adds a dark liner arc inside each lip.
    for sx in [-1.0f32, 1.0] {
        for az in [ACCORD_FRONT_AXLE_Z, ACCORD_REAR_AXLE_Z] {
            let steps = if hero {
                13
            } else if far {
                4
            } else {
                5
            };
            for i in 0..steps {
                let a = (i as f32 / (steps - 1) as f32) * std::f32::consts::PI;
                let (y, z) = (0.334 + a.sin() * 0.395, az + a.cos() * 0.395);
                if hero {
                    b.box_rot(
                        M_PAINT,
                        [sx * 0.905, y, z],
                        [0.045, 0.075, 0.20],
                        [a - std::f32::consts::FRAC_PI_2, 0.0, 0.0],
                    );
                    b.box_rot(
                        M_DARK,
                        [sx * 0.845, y - 0.015, z],
                        [0.05, 0.06, 0.18],
                        [a - std::f32::consts::FRAC_PI_2, 0.0, 0.0],
                    );
                } else {
                    b.flank_quad(M_PAINT, sx, 0.926, y - 0.035, y + 0.035, z - 0.09, z + 0.09);
                }
            }
        }
    }

    // --- Greenhouse: fastback-ish cabin loft + paint roof ---
    // (z, half width, base y, crown y); crown max 1.466 = the
    // real height (cabin_profile crowns +0.016 over `top`).
    let cabin_raw: [(f32, f32, f32, f32); 9] = [
        (-1.80, 0.655, 0.985, 1.045),
        (-1.56, 0.760, 0.968, 1.205),
        (-1.26, 0.795, 0.962, 1.340),
        (-0.90, 0.810, 0.958, 1.412),
        (-0.45, 0.815, 0.955, ACCORD_HEIGHT_M - 0.016),
        (0.00, 0.810, 0.955, 1.438),
        (0.38, 0.790, 0.958, 1.352),
        (0.68, 0.750, 0.965, 1.150),
        (0.88, 0.700, 0.975, 0.995),
    ];
    let cabin_sections: Vec<(f32, Vec<(f32, f32)>)> = cabin_raw
        .iter()
        .map(|(z, w, base, top)| (*z, cabin_profile(*w, *base, *top)))
        .collect();
    // Paint roof slab over the glass crown (sunroof inset on
    // hero/lod1), before glass so glass draws last.
    let roof_raw: [(f32, f32); 6] = [
        (-1.30, 1.352),
        (-0.90, 1.424),
        (-0.45, ACCORD_HEIGHT_M - 0.004),
        (0.00, 1.450),
        (0.34, 1.372),
        (0.52, 1.265),
    ];
    let roof_sections: Vec<(f32, Vec<(f32, f32)>)> = roof_raw
        .iter()
        .map(|(z, y)| {
            (
                *z,
                vec![
                    (0.0, *y - 0.065),
                    (0.46, *y - 0.065),
                    (0.58, *y - 0.040),
                    (0.63, *y - 0.004),
                    (0.58, *y + 0.002),
                    (0.36, *y + 0.004),
                    (0.0, *y + 0.004),
                ],
            )
        })
        .collect();
    b.loft(
        M_PAINT,
        &accord_sections(roof_sections, lod, &[0, 3, 6], &[0, 3, 6], &[], &[0, 2, 4, 5]),
    );
    if !far {
        // EX-L sunroof: dark glass panel lofted along the roof
        // crown (a flat slab would poke through the curved
        // roof), over a slightly wider dark frame.
        let sun_layers: &[(usize, f32, f32)] = if hero {
            &[(M_DARK, 0.43, -0.008), (M_GLASS, 0.39, -0.002)]
        } else {
            &[(M_GLASS, 0.40, -0.004)]
        };
        for (mat, half_w, lift) in sun_layers.iter().copied() {
            let sun_sections: Vec<(f32, Vec<(f32, f32)>)> =
                [(-0.34, 1.458), (-0.05, 1.452), (0.22, 1.408), (0.38, 1.360)]
                    .iter()
                    .map(|(z, y)| {
                        (
                            *z,
                            vec![
                                (0.0, *y - 0.012 + lift),
                                (half_w * 0.92, *y - 0.012 + lift),
                                (half_w, *y - 0.002 + lift),
                                (half_w * 0.88, *y + 0.004 + lift),
                                (0.0, *y + 0.006 + lift),
                            ],
                        )
                    })
                    .collect();
            b.loft(mat, &sun_sections);
        }
    }
    // Shark-fin antenna on the rear roof (top stays under the
    // 1.466 m roof crown).
    b.box_taper(
        M_PAINT,
        [0.0, 1.415, -1.18],
        [0.045, 0.095, 0.26],
        [0.35, 0.30],
    );

    // Pillars + chrome window surround.
    for sx in [-1.0f32, 1.0] {
        // A-pillar (paint) along the windshield edge.
        b.box_rot(
            M_PAINT,
            [sx * 0.735, 1.18, 0.55],
            [0.052, 0.58, 0.070],
            [-0.72, 0.0, sx * 0.10],
        );
        // C-pillar (paint, broad fastback sweep).
        b.box_rot(
            M_PAINT,
            [sx * 0.745, 1.16, -1.44],
            [0.062, 0.50, 0.17],
            [0.70, 0.0, sx * 0.07],
        );
        if !far {
            // B-pillar (black) + rear quarter divider.
            b.box_part(M_DARK, [sx * 0.812, 1.19, -0.30], [0.028, 0.44, 0.065]);
            if hero {
                b.box_rot(
                    M_DARK,
                    [sx * 0.798, 1.17, -1.08],
                    [0.026, 0.42, 0.05],
                    [0.25, 0.0, 0.0],
                );
            }
        }
        // Chrome surround: beltline strip + upper arc segments
        // following the glasshouse crown down the C-pillar.
        if far {
            b.flank_quad(M_CHROME, sx, 0.820, 0.956, 0.988, -1.51, 0.67);
        } else {
            b.box_part(M_CHROME, [sx * 0.818, 0.972, -0.42], [0.024, 0.032, 2.18]);
        }
        let arc_steps = if hero {
            14
        } else if far {
            4
        } else {
            6
        };
        // Crown edge points (z, y) traced over the glasshouse:
        // A-pillar top, roof rail, fastback C-pillar sweep
        // down to the beltline.
        let arc: [(f32, f32); 8] = [
            (0.52, 1.290),
            (0.30, 1.360),
            (0.00, 1.415),
            (-0.45, 1.440),
            (-0.90, 1.400),
            (-1.26, 1.325),
            (-1.50, 1.200),
            (-1.62, 1.050),
        ];
        for i in 0..arc_steps {
            let t = i as f32 / (arc_steps - 1) as f32;
            let z = 0.52 - t * 2.14;
            let mut y = arc[arc.len() - 1].1;
            for pair in arc.windows(2) {
                if z <= pair[0].0 && z >= pair[1].0 {
                    let k = (pair[0].0 - z) / (pair[0].0 - pair[1].0);
                    y = pair[0].1 + (pair[1].1 - pair[0].1) * k;
                    break;
                }
            }
            let x = 0.700
                + 0.080 * ((t - 0.78) / 0.22).clamp(0.0, 1.0).powi(2)
                + 0.040 * ((0.18 - t) / 0.18).clamp(0.0, 1.0).powi(2);
            b.flank_quad(M_CHROME, sx, x, y - 0.016, y + 0.016, z - 0.085, z + 0.085);
        }
    }
    // Cowl panel + wipers resting at the windshield base.
    if !far {
        b.box_part(M_DARK, [0.0, 0.995, 0.86], [1.34, 0.035, 0.20]);
    }
    if hero {
        for sx in [-0.34f32, 0.34] {
            b.box_rot(
                M_DARK,
                [sx, 1.025, 0.80],
                [0.032, 0.018, 0.50],
                [0.62, sx * 0.38, 0.0],
            );
        }
    }

    // --- Front fascia: chrome grille bar + mesh, projector
    // headlights with LED DRL, fog lamps, lower intake ---
    // Grille recess + mesh (flat strips read as mesh at any LOD).
    b.box_taper(
        M_PAINT,
        [0.0, 0.400, 2.285],
        [1.66, 0.34, 0.10],
        [0.96, 0.7],
    ); // bumper face
    if !far {
        b.box_taper(
            M_DARK,
            [0.0, 0.190, 2.270],
            [1.52, 0.13, 0.10],
            [0.94, 0.65],
        ); // lower valance
    }
    b.box_taper(M_DARK, [0.0, 0.655, 2.285], [1.08, 0.27, 0.07], [0.92, 0.6]);
    let mesh_v = if hero {
        27
    } else if far {
        7
    } else {
        11
    };
    for i in 0..mesh_v {
        let x = -0.50 + i as f32 * (1.0 / (mesh_v - 1) as f32);
        b.plane_z(M_CHROME, [x, 0.645, 2.322], 0.014, 0.22);
    }
    let mesh_h = if hero {
        6
    } else if far {
        2
    } else {
        3
    };
    for i in 0..mesh_h {
        let y = 0.555 + i as f32 * (0.19 / (mesh_h - 1).max(1) as f32);
        b.plane_z(M_DARK, [0.0, y, 2.324], 1.02, 0.014);
    }
    // The signature chrome grille bar: two angled wings
    // meeting at the generic roundel badge (no trademark).
    for sx in [-1.0f32, 1.0] {
        b.box_rot(
            M_CHROME,
            [sx * 0.30, 0.772, 2.288],
            [0.62, 0.055, 0.035],
            [0.0, sx * -0.10, sx * -0.045],
        );
    }
    b.cylinder_z(M_CHROME, [0.0, 0.745, 2.320], 0.058, 0.030, cyl);
    if hero {
        b.cylinder_z(M_DARK, [0.0, 0.745, 2.334], 0.044, 0.008, cyl);
    }
    b.box_part(M_CHROME, [0.0, 0.745, 2.335], [0.055, 0.016, 0.006]); // generic bar
                                                                      // Lower intake + fog lamps in chrome-bezelled pockets.
    b.box_taper(M_DARK, [0.0, 0.335, 2.285], [1.30, 0.17, 0.08], [0.94, 0.6]);
    if !far {
        let intake_v = if hero { 21 } else { 7 };
        for i in 0..intake_v {
            let x = -0.60 + i as f32 * (1.2 / (intake_v - 1) as f32);
            b.plane_z(M_TRIM, [x, 0.335, 2.328], 0.016, 0.13);
        }
    }
    for sx in [-1.0f32, 1.0] {
        b.box_taper(
            M_DARK,
            [sx * 0.715, 0.375, 2.285],
            [0.30, 0.16, 0.09],
            [0.9, 0.6],
        ); // fog pocket
        if hero {
            b.cylinder_z(M_CHROME, [sx * 0.715, 0.375, 2.318], 0.062, 0.032, cyl);
        }
        b.cylinder_z(M_HEAD, [sx * 0.715, 0.375, 2.322], 0.047, 0.030, cyl);
        // Headlight: swept housing wrapping onto the fender,
        // projector + reflector bowls, LED DRL strip along the
        // lower edge, amber corner marker.
        if !far {
            b.box_rot(
                M_DARK,
                [sx * 0.635, 0.725, 2.200],
                [0.50, 0.165, 0.14],
                [0.0, sx * -0.22, 0.0],
            );
        }
        b.box_rot(
            M_HEAD,
            [sx * 0.635, 0.730, 2.265],
            [0.47, 0.135, 0.040],
            [0.0, sx * -0.22, 0.0],
        );
        b.flank_quad(M_HEAD, sx, 0.870, 0.665, 0.785, 1.98, 2.20); // wrap lens
        if !far {
            b.flank_quad(M_AMBER, sx, 0.874, 0.685, 0.745, 1.99, 2.10); // side marker
        }
        if !far {
            // Projector (inboard) + high-beam reflector.
            if hero {
                b.cylinder_z(M_CHROME, [sx * 0.52, 0.735, 2.300], 0.056, 0.032, cyl);
            }
            b.cylinder_z(M_HEAD, [sx * 0.52, 0.735, 2.315], 0.042, 0.028, cyl);
            if hero {
                b.cylinder_z(M_CHROME, [sx * 0.70, 0.740, 2.272], 0.048, 0.030, cyl);
            }
            b.cylinder_z(M_HEAD, [sx * 0.70, 0.740, 2.288], 0.035, 0.026, cyl);
            // Segmented LED DRL strip under the projectors.
            let drl = if hero { 9 } else { 5 };
            for i in 0..drl {
                let x = sx * (0.42 + i as f32 * (0.42 / (drl - 1) as f32));
                if hero {
                    b.box_part(
                        M_HEAD,
                        [x, 0.652, 2.322 - (x.abs() - 0.42) * 0.18],
                        [0.040, 0.020, 0.016],
                    );
                } else {
                    b.plane_z(
                        M_HEAD,
                        [x, 0.652, 2.330 - (x.abs() - 0.42) * 0.18],
                        0.055,
                        0.020,
                    );
                }
            }
        }
    }
    // Front plate + bumper seam + parking sensors (hero).
    b.box_part(M_PLATE, [0.0, 0.475, 2.326], [0.44, 0.12, 0.020]);
    if hero {
        for sx in [-1.0f32, 1.0] {
            for dx in [0.34f32, 0.66] {
                b.cylinder_z(M_DARK, [sx * dx, 0.50, 2.328], 0.019, 0.016, 10);
                b.cylinder_z(M_DARK, [sx * dx, 0.52, -2.512], 0.019, 0.016, 10);
            }
        }
    }

    // --- Hood character lines: twin sculpted creases running
    // from the grille corners back to the A-pillars, plus the
    // fender-top crease over each front wheel. ---
    for sx in [-1.0f32, 1.0] {
        let steps = if hero {
            12
        } else if far {
            3
        } else {
            5
        };
        for i in 0..steps {
            let t0 = i as f32 / steps as f32;
            let t1 = (i + 1) as f32 / steps as f32;
            let (z0, z1) = (2.18 - t0 * 1.42, 2.18 - t1 * 1.42);
            let (x0, x1) = (sx * (0.30 + t0 * 0.30), sx * (0.30 + t1 * 0.30));
            let (y0, y1) = (
                accord_station_at(z0, 5) - 0.010,
                accord_station_at(z1, 5) - 0.010,
            );
            b.quad_auto(
                M_PAINT,
                [
                    [x0 - sx * 0.020, y0, z0],
                    [x0 + sx * 0.020, y0 + 0.012, z0],
                    [x1 + sx * 0.020, y1 + 0.012, z1],
                    [x1 - sx * 0.020, y1, z1],
                ],
            );
            // Fender-top crease (outer line over the wheel).
            let (fz0, fz1) = (2.05 - t0 * 1.55, 2.05 - t1 * 1.55);
            let fx = sx * (accord_station_at((fz0 + fz1) / 2.0, 1) - 0.055);
            b.quad_auto(
                M_PAINT,
                [
                    [fx - sx * 0.016, accord_station_at(fz0, 4) - 0.014, fz0],
                    [fx + sx * 0.016, accord_station_at(fz0, 4) - 0.004, fz0],
                    [fx + sx * 0.016, accord_station_at(fz1, 4) - 0.004, fz1],
                    [fx - sx * 0.016, accord_station_at(fz1, 4) - 0.014, fz1],
                ],
            );
        }
        // Hood side seams.
        if !far {
            let seam_steps = if hero { 12 } else { 4 };
            for i in 0..seam_steps {
                let z = 0.88 + i as f32 * (1.22 / seam_steps as f32);
                b.box_part(
                    M_DARK,
                    [sx * 0.655, accord_station_at(z, 5) - 0.012, z],
                    [0.020, 0.016, 0.105],
                );
            }
        }
    }

    // --- Rear: wrap taillights + chrome trunk bar, decklid
    // lip, plate recess, dual exhaust, reflectors ---
    b.box_taper(
        M_PAINT,
        [0.0, 0.430, -2.470],
        [1.68, 0.36, 0.10],
        [0.96, 0.7],
    ); // rear bumper
    if !far {
        b.box_taper(
            M_DARK,
            [0.0, 0.200, -2.455],
            [1.50, 0.12, 0.10],
            [0.94, 0.65],
        ); // lower valance
    }
    for sx in [-1.0f32, 1.0] {
        if !far {
            b.box_rot(
                M_DARK,
                [sx * 0.635, 0.905, -2.430],
                [0.52, 0.17, 0.10],
                [0.0, sx * 0.16, 0.0],
            ); // lamp housing
        }
        b.box_rot(
            M_TAIL,
            [sx * 0.635, 0.905, -2.462],
            [0.50, 0.145, 0.040],
            [0.0, sx * 0.16, 0.0],
        ); // red lens
        b.flank_quad(M_TAIL, sx, 0.905, 0.845, 0.960, -2.38, -2.08); // wrap lens
        if !far {
            // Segmented LED elements + reverse lamp inset.
            let segs = if hero { 6 } else { 3 };
            for i in 0..segs {
                let x = sx * (0.44 + i as f32 * (0.38 / (segs - 1) as f32));
                if hero {
                    b.box_part(
                        M_TAIL,
                        [x, 0.925, -2.512 + (x.abs() - 0.44) * 0.14],
                        [0.055, 0.045, 0.016],
                    );
                } else {
                    b.rear_quad(
                        M_TAIL,
                        x - 0.045,
                        x + 0.045,
                        0.902,
                        0.948,
                        -2.520 + (x.abs() - 0.44) * 0.14,
                    );
                }
            }
            b.box_part(M_PLATE, [sx * 0.50, 0.855, -2.505], [0.13, 0.045, 0.016]);
        }
        // Rear reflector + dual exhaust tip.
        if !far {
            b.box_part(M_TAIL, [sx * 0.68, 0.435, -2.500], [0.26, 0.045, 0.025]);
        }
        b.cylinder_z(M_CHROME, [sx * 0.615, 0.265, -2.462], 0.052, 0.11, cyl);
        if hero {
            b.cylinder_z(M_DARK, [sx * 0.615, 0.265, -2.518], 0.041, 0.012, cyl);
        }
    }
    // Chrome trunk bar joining the lamps + generic badge.
    b.box_part(M_CHROME, [0.0, 0.955, -2.505], [0.92, 0.042, 0.030]);
    b.cylinder_z(M_CHROME, [0.0, 0.895, -2.500], 0.050, 0.030, cyl);
    if hero {
        b.cylinder_z(M_DARK, [0.0, 0.895, -2.517], 0.038, 0.010, cyl);
    }
    b.box_part(M_CHROME, [0.0, 0.895, -2.521], [0.048, 0.014, 0.006]);
    // Decklid lip + plate + bumper crease.
    b.box_rot(
        M_PAINT,
        [0.0, 1.045, -2.420],
        [1.34, 0.045, 0.20],
        [-0.14, 0.0, 0.0],
    );
    if !far {
        b.box_part(M_DARK, [0.0, 0.650, -2.500], [0.56, 0.24, 0.030]); // plate recess
    }
    b.box_part(M_PLATE, [0.0, 0.650, -2.515], [0.44, 0.125, 0.016]);
    if hero {
        for i in 0..12 {
            let x = -0.66 + i as f32 * 0.12;
            b.box_part(M_DARK, [x, 0.475, -2.514], [0.125, 0.018, 0.020]); // bumper seam
            b.box_part(M_DARK, [x, 1.000, -2.495], [0.125, 0.016, 0.020]); // trunk seam
        }
        // Trunk side seams + plate lamps.
        for sx in [-1.0f32, 1.0] {
            for i in 0..7 {
                let z = -1.86 - i as f32 * 0.085;
                b.box_part(
                    M_DARK,
                    [sx * 0.685, accord_station_at(z, 5) - 0.014, z],
                    [0.020, 0.016, 0.09],
                );
            }
            b.box_part(M_HEAD, [sx * 0.16, 0.785, -2.510], [0.09, 0.022, 0.014]);
        }
    }

    // --- Sides: character crease, lower sculpt, panel gaps,
    // chrome handles, mirrors with signals, rocker, fuel door ---
    for sx in [-1.0f32, 1.0] {
        // Character crease through the handles, headlight to
        // taillight (segmented to follow width + crease height).
        let crease_steps = if hero {
            30
        } else if far {
            8
        } else {
            12
        };
        for i in 0..crease_steps {
            let z = 2.02 - (i as f32 + 0.5) * (4.14 / crease_steps as f32);
            let y = accord_station_at(z, 3) + 0.012;
            let x = accord_flank_x(z, y);
            b.flank_quad(
                M_PAINT,
                sx,
                x,
                y - 0.013,
                y + 0.013,
                z - 2.07 / crease_steps as f32,
                z + 2.07 / crease_steps as f32,
            );
            if hero {
                // Shadow line under the crease.
                b.flank_quad(
                    M_DARK,
                    sx,
                    x - 0.004,
                    y - 0.045,
                    y - 0.030,
                    z - 2.07 / crease_steps as f32,
                    z + 2.07 / crease_steps as f32,
                );
            }
        }
        // Lower door sculpt crease rising toward the rear haunch.
        if !far {
            let sculpt_steps = if hero { 16 } else { 6 };
            for i in 0..sculpt_steps {
                let t = i as f32 / sculpt_steps as f32;
                let z = 0.78 - t * 1.95;
                let y = 0.44 + t * 0.13;
                b.flank_quad(
                    M_PAINT,
                    sx,
                    accord_flank_x(z, y),
                    y - 0.015,
                    y + 0.015,
                    z - 0.065,
                    z + 0.065,
                );
            }
        }
        // Door panel gaps (front door z 0.64..-0.28, rear door
        // -0.32..-1.16) + sill seam, segmented down the flank.
        if !far {
            let gap_segs = if hero { 9 } else { 2 };
            for z in [0.64f32, -0.30, -1.16] {
                for i in 0..gap_segs {
                    let y = 0.36 + (i as f32 + 0.5) * (0.58 / gap_segs as f32);
                    b.flank_quad(
                        M_DARK,
                        sx,
                        accord_flank_x(z, y),
                        y - 0.29 / gap_segs as f32,
                        y + 0.29 / gap_segs as f32,
                        z - 0.009,
                        z + 0.009,
                    );
                }
            }
            let sill_steps = if hero { 14 } else { 4 };
            for i in 0..sill_steps {
                let z = 0.60 - (i as f32 + 0.5) * (1.72 / sill_steps as f32);
                b.flank_quad(
                    M_DARK,
                    sx,
                    accord_flank_x(z, 0.315),
                    0.305,
                    0.325,
                    z - 0.86 / sill_steps as f32,
                    z + 0.86 / sill_steps as f32,
                );
            }
        }
        // Chrome door handles with dark recesses.
        for hz in [-0.12f32, -0.98] {
            let hx = accord_flank_x(hz, 0.885);
            if hero {
                b.box_part(M_DARK, [sx * (hx - 0.006), 0.862, hz], [0.022, 0.055, 0.27]);
            }
            if far {
                b.flank_quad(
                    M_CHROME,
                    sx,
                    hx + 0.006,
                    0.876,
                    0.908,
                    hz - 0.115,
                    hz + 0.115,
                );
            } else {
                b.box_part(M_CHROME, [sx * hx, 0.892, hz], [0.030, 0.032, 0.23]);
            }
        }
        // Rocker panel (body colour over a dark sill).
        if !far {
            b.box_taper(
                M_PAINT,
                [sx * 0.875, 0.235, 0.0],
                [0.09, 0.17, 1.86],
                [0.85, 0.94],
            );
        }
        if hero {
            b.box_part(M_DARK, [sx * 0.855, 0.145, 0.0], [0.07, 0.05, 1.80]);
        }
        // Mirror: stalk, body-colour housing, glass, turn
        // signal strip on the outer face, dark lower cap.
        if !far {
            b.box_rot(
                M_DARK,
                [sx * 0.855, 0.995, 0.62],
                [0.15, 0.038, 0.05],
                [0.0, 0.0, sx * 0.22],
            );
        }
        b.box_taper(
            M_PAINT,
            [sx * 0.975, 1.045, 0.60],
            [0.165, 0.125, 0.23],
            [0.86, 0.86],
        );
        if !far {
            b.box_part(M_GLASS, [sx * 0.975, 1.045, 0.478], [0.145, 0.10, 0.014]);
        }
        if hero {
            b.box_part(M_DARK, [sx * 0.975, 0.975, 0.60], [0.15, 0.022, 0.21]);
        }
        b.flank_quad(M_AMBER, sx, 1.060, 1.015, 1.045, 0.515, 0.685);
        if hero {
            b.box_part(M_DARK, [sx * 0.975, 1.112, 0.60], [0.155, 0.014, 0.22]);
            // cap seam
        }
    }
    // Fuel door on the left rear fender (driver side, US car).
    if hero {
        b.cylinder_x(M_PAINT, [-0.918, 0.80, -1.86], 0.075, 0.018, 18);
        if hero {
            for i in 0..14 {
                let a = i as f32 / 14.0 * std::f32::consts::TAU;
                b.box_rot(
                    M_DARK,
                    [-0.922, 0.80 + a.sin() * 0.078, -1.86 + a.cos() * 0.078],
                    [0.014, 0.040, 0.018],
                    [-a, 0.0, 0.0],
                );
            }
        }
    }
    // Underglow neon sheet (slot colour, inside the footprint
    // so the authored bounds stay the real car's).
    b.box_part(M_NEON, [0.0, 0.018, -0.05], [1.70, 0.03, 4.30]);

    if hero {
        accord_hero_underbody(&mut b);
    }

    // Glass last (blend prim draws after interior/paint).
    b.loft(
        M_GLASS,
        &accord_sections(
            cabin_sections,
            lod,
            &[0, 3, 5, 7, 9],
            &[0, 3, 6, 9],
            &[],
            &[0, 2, 4, 6, 8],
        ),
    );

    let name = match lod {
        0 => "car-accord".to_string(),
        1 => "car-accord-lod1".to_string(),
        _ => "car-accord-lod2".to_string(),
    };
    b.finish(&name, accord_materials())
}

/// Hero underbody: floor panels, subframes, suspension arms +
/// dampers per corner, exhaust routing to twin mufflers, heat
/// shields — the stock car from below, no diffuser theatre.
fn accord_hero_underbody(b: &mut Builder) {
    for i in 0..7 {
        b.box_part(
            M_DARK,
            [0.0, 0.105, -1.80 + i as f32 * 0.60],
            [1.40, 0.032, 0.56],
        );
    }
    for sx in [-1.0f32, 1.0] {
        b.box_part(
            M_DARK,
            [sx * 0.50, 0.19, ACCORD_FRONT_AXLE_Z],
            [0.12, 0.13, 0.80],
        );
        b.box_part(
            M_DARK,
            [sx * 0.50, 0.19, ACCORD_REAR_AXLE_Z],
            [0.12, 0.13, 0.80],
        );
        for az in [ACCORD_FRONT_AXLE_Z, ACCORD_REAR_AXLE_Z] {
            b.box_rot(
                M_DARK,
                [sx * 0.60, 0.25, az],
                [0.52, 0.055, 0.11],
                [0.0, sx * 0.16, sx * 0.09],
            ); // lower arm
            b.cylinder_y(M_CHROME, [sx * 0.70, 0.47, az], 0.033, 0.043, 0.40, 12); // damper
            b.box_rot(
                M_DARK,
                [sx * 0.78, 0.33, az + 0.20],
                [0.032, 0.28, 0.032],
                [0.24, 0.0, sx * 0.18],
            ); // anti-roll link
        }
        // Twin mufflers feeding the dual tips.
        b.box_taper(
            M_CHROME,
            [sx * 0.42, 0.23, -2.08],
            [0.52, 0.20, 0.55],
            [0.9, 0.9],
        );
        b.cylinder_z(M_CHROME, [sx * 0.615, 0.26, -2.36], 0.040, 0.30, 12);
    }
    b.cylinder_z(M_CHROME, [0.0, 0.21, -0.55], 0.037, 1.70, 12); // mid pipe
    b.box_taper(M_DARK, [0.0, 0.23, 1.05], [0.42, 0.22, 0.55], [0.85, 0.85]); // resonator
    b.box_part(M_CHROME, [0.0, 0.145, -0.85], [0.52, 0.018, 1.05]); // heat shield
    b.box_part(M_DARK, [0.0, 0.16, 1.85], [1.30, 0.06, 0.70]); // front undertray
}

/// EX-L 17-inch split-spoke alloy wheel (wheel-4): P215/55R17
/// tire (0.668 m OD, 0.215 m wide), machined split-five-spoke
/// face (10 spokes in 5 pairs) over dark pockets, drilled
/// brake disc + stock caliper, lug nuts, generic centre cap.
/// Axis X like the other wheels; LODs match their budgets.
fn accord_wheel_glb(lod: u8) -> Vec<u8> {
    let hero = lod == 0;
    let far = lod == 2;
    let mut b = Builder::default();
    // 0 tread, 1 sidewall, 2 alloy, 3 chrome, 4 brake,
    // 5 caliper, 6 barrel (dark pockets)
    let tire_r = ACCORD_TIRE_OD_M / 2.0; // 0.334
    let rim_r = ACCORD_RIM_DIAMETER_M / 2.0; // 0.2159
    let tire_seg = if hero {
        64
    } else if far {
        24
    } else {
        36
    };
    let rim_seg = if hero {
        48
    } else if far {
        18
    } else {
        28
    };
    b.annulus_x(0, 1, [0.0, 0.0, 0.0], tire_r, rim_r - 0.004, 0.215, tire_seg, 12.0);
    b.annulus_x(6, 6, [0.0, 0.0, 0.0], rim_r, rim_r - 0.030, 0.185, rim_seg, 1.0); // barrel
    if !far {
        // 11.5-inch front brake disc + unpainted caliper.
        b.annulus_x(6, 4, [0.0, 0.0, 0.0], 0.146, 0.058, 0.032, rim_seg, 1.0);
        b.box_rot(
            5,
            [0.0, 0.085, -0.105],
            [0.075, 0.15, 0.085],
            [0.62, 0.0, 0.0],
        );
    }
    if hero {
        // Tread blocks + circumferential grooves + sidewall
        // shoulder rings, sized to the 215-section tire.
        for i in 0..40 {
            let a = i as f32 / 40.0 * std::f32::consts::TAU;
            for side in [-0.062f32, 0.062] {
                b.box_rot(
                    0,
                    [side, a.sin() * 0.317, a.cos() * 0.317],
                    [0.062, 0.036, 0.018],
                    [-a + side * 1.6, 0.0, 0.0],
                );
            }
        }
        for gx in [-0.035f32, 0.035] {
            b.annulus_x(6, 6, [gx, 0.0, 0.0], 0.332, 0.318, 0.014, 64, 1.0);
        }
        for sx in [-0.100f32, 0.100] {
            b.annulus_x(1, 1, [sx, 0.0, 0.0], 0.308, 0.272, 0.018, 48, 1.0);
            b.annulus_x(1, 1, [sx, 0.0, 0.0], 0.248, 0.220, 0.018, 48, 1.0);
        }
        // Disc ventilation vanes + valve stem.
        for i in 0..20 {
            let a = i as f32 / 20.0 * std::f32::consts::TAU;
            b.box_rot(
                4,
                [0.0, a.sin() * 0.128, a.cos() * 0.128],
                [0.040, 0.042, 0.014],
                [-a, 0.0, 0.0],
            );
        }
        b.cylinder_x(3, [0.085, 0.19, 0.075], 0.010, 0.06, 8);
    }
    if !hero && !far {
        for sx in [-0.100f32, 0.100] {
            b.annulus_x(1, 1, [sx, 0.0, 0.0], 0.305, 0.268, 0.018, 24, 1.0);
        }
    }
    // Split-five-spoke face: 5 pairs of slim spokes with a
    // machined face plate on each spoke (hero/lod1), plain
    // paired spokes at far LOD.
    for i in 0..5 {
        let a = i as f32 / 5.0 * std::f32::consts::TAU;
        for off in [-0.165f32, 0.165] {
            let ang = a + off;
            b.box_rot(
                2,
                [0.0, ang.sin() * 0.112, ang.cos() * 0.112],
                [0.200, 0.215, 0.030],
                [-ang, 0.0, 0.0],
            );
            if !far {
                for sx in [-0.103f32, 0.103] {
                    b.box_rot(
                        3,
                        [sx, ang.sin() * 0.122, ang.cos() * 0.122],
                        [0.014, 0.165, 0.022],
                        [-ang, 0.0, 0.0],
                    );
                }
            }
        }
    }
    if !far {
        // Machined rim lip rings both faces.
        for sx in [-0.094f32, 0.094] {
            b.annulus_x(
                3,
                3,
                [sx, 0.0, 0.0],
                rim_r + 0.004,
                rim_r - 0.026,
                0.016,
                if hero { rim_seg } else { 20 },
                1.0,
            );
        }
    }
    // Hub, 5 lug nuts, generic centre cap both faces.
    b.cylinder_x(2, [0.0, 0.0, 0.0], 0.055, 0.19, if hero { 24 } else { 14 });
    for i in 0..5 {
        let a = i as f32 / 5.0 * std::f32::consts::TAU + 0.3;
        b.cylinder_x(3, [0.0, a.sin() * 0.036, a.cos() * 0.036], 0.012, 0.20, 8);
    }
    if !far {
        for sx in [-0.092f32, 0.092] {
            b.cylinder_x(2, [sx, 0.0, 0.0], 0.040, 0.018, 20);
            b.box_part(
                3,
                [sx + sx.signum() * 0.011, 0.0, 0.0],
                [0.010, 0.016, 0.056],
            );
        }
    }
    let mut tread = mat("tire", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    apply_maps(&mut tread, tire_maps());
    tread.normal_scale = 1.4;
    let mut sidewall = mat("sidewall", [1.0, 1.0, 1.0, 1.0], 0.0, 0.9);
    sidewall.png_texture = Some(sidewall_texture());
    let mut brake = mat("brake", [1.0, 1.0, 1.0, 1.0], 0.9, 0.38);
    brake.png_texture = Some(brake_texture());
    let materials = vec![
        tread,
        sidewall,
        mat("alloy", [0.84, 0.86, 0.90, 1.0], 0.08, 0.36),
        mat("chrome", [0.88, 0.90, 0.94, 1.0], 0.55, 0.22),
        brake,
        mat("caliper", [0.50, 0.51, 0.53, 1.0], 0.45, 0.50),
        mat("barrel", [0.10, 0.10, 0.12, 1.0], 0.7, 0.5),
    ];
    let name = match lod {
        0 => "wheel-4".to_string(),
        1 => "wheel-4-lod1".to_string(),
        _ => "wheel-4-lod2".to_string(),
    };
    b.finish(&name, materials)
}
/// Traffic-LOD detail (leap B): the cues that read at 15-40 m
/// in night traffic — door shut lines, hood seams, B-pillar,
/// DRL/taillight segmentation, interior headrests + dash —
/// built from flank quads so lod1 stays inside its tri budget
/// (hero keeps the full box-geometry treatment).
fn car_traffic_detail(
    b: &mut Builder,
    style: u8,
    cabin_z0: f32,
    cabin_z1: f32,
    roof_y: f32,
    cabin_w: f32,
) {
    for sx in [-1.0f32, 1.0] {
        // Door shut lines + sill seam (2 tris each).
        let door_rear_z = if style == 2 || style == 3 { -1.28 } else { -0.62 };
        for z in [0.72f32, door_rear_z] {
            b.flank_quad(M_DARK, sx, 0.955, 0.34, 0.86, z - 0.011, z + 0.011);
        }
        if style == 2 || style == 3 {
            b.flank_quad(M_DARK, sx, 0.955, 0.34, 0.86, -0.311, -0.289);
        }
        b.flank_quad(M_DARK, sx, 0.955, 0.305, 0.325, door_rear_z, 0.70);
        // Character crease highlight strip.
        b.flank_quad(M_PAINT, sx, 0.958, 0.725, 0.75, -1.55, 1.55);
        // Hood side seam.
        b.flank_quad(M_DARK, sx, 0.72, 0.86, 0.885, 0.90, 1.95);
        // B-pillar + window base frame.
        b.flank_quad(M_DARK, sx, cabin_w + 0.012, 0.92, roof_y - 0.04, -0.215, -0.145);
        b.flank_quad(
            M_DARK,
            sx,
            cabin_w + 0.012,
            0.905,
            0.94,
            cabin_z0 + 0.18,
            cabin_z1 - 0.22,
        );
        // Headlight projector hint + taillight segment.
        b.cylinder_z(M_HEAD, [sx * 0.58, 0.68, 2.25], 0.055, 0.03, 8);
        b.box_part(M_TAIL, [sx * 0.52, 0.74, -2.21], [0.42, 0.075, 0.02]);
    }
    // Interior hint through tinted glass: rear headrests,
    // seat accent stripes, dash strip.
    for x in [-0.44f32, 0.44] {
        b.box_part(M_INTERIOR, [x, 1.20, -1.24], [0.30, 0.14, 0.11]);
    }
    for sx in [-0.38f32, 0.38] {
        b.box_part(M_CHROME, [sx, 0.755, -0.18], [0.44, 0.014, 0.05]);
    }
    b.box_part(M_NEON, [0.0, 0.90, 0.585], [1.24, 0.02, 0.018]);
    let _ = cabin_z0;
}

/// Hero-LOD detail geometry (slice D): panel gaps as recessed
/// dark geometry (not a texture trick), segmented character
/// crease, grille/intake slats, projector + DRL + LED light
/// geometry, mirror/handle/exhaust detail, full interior
/// (bolstered seats, vents, door cards, controls) and a real
/// underbody (floor panels, subframes, suspension, exhaust
/// routing). All original procedural design.
#[allow(clippy::too_many_arguments)]
fn car_hero_detail(
    b: &mut Builder,
    style: u8,
    cabin_z0: f32,
    cabin_z1: f32,
    roof_y: f32,
    cabin_w: f32,
) {
    // --- Panel gaps: door shut lines (segmented to follow the
    // body side), hood/trunk/bumper seams. Thin dark boxes sit
    // a hair proud of the paint; at night they read as gaps.
    for sx in [-1.0f32, 1.0] {
        // Front + rear door vertical shut lines.
        let door_rear_z = if style == 2 || style == 3 { -1.28 } else { -0.62 };
        for z in [0.72f32, door_rear_z] {
            for i in 0..8 {
                let y = 0.34 + i as f32 * 0.072;
                b.flank_quad(M_DARK, sx, 0.955, y - 0.037, y + 0.037, z - 0.011, z + 0.011);
            }
        }
        if style == 2 || style == 3 {
            for i in 0..8 {
                let y = 0.34 + i as f32 * 0.072;
                b.flank_quad(M_DARK, sx, 0.955, y - 0.037, y + 0.037, -0.311, -0.289);
            }
        }
        // Door bottom seam + sill crease, segmented along z.
        for i in 0..14 {
            let z = 0.68 - i as f32 * 0.135;
            b.flank_quad(M_DARK, sx, 0.955, 0.305, 0.325, z - 0.07, z + 0.07);
        }
        // Character crease through the door handles.
        for i in 0..26 {
            let z = 1.72 - i as f32 * 0.135;
            let y = 0.72 + (z.abs() * 0.012);
            b.flank_quad(M_PAINT, sx, 0.958, y - 0.014, y + 0.014, z - 0.07, z + 0.07);
        }
        // Hood side seams following the fender top.
        for i in 0..12 {
            let z = 0.86 + i as f32 * 0.105;
            let y = 0.905 - i as f32 * 0.016;
            b.box_part(M_DARK, [sx * 0.66, y, z], [0.022, 0.018, 0.11]);
        }
        // Trunk/hatch side seams.
        for i in 0..8 {
            let z = -1.30 - i as f32 * 0.105;
            let y = 0.97 - i as f32 * 0.02;
            b.box_part(M_DARK, [sx * 0.68, y, z], [0.022, 0.018, 0.11]);
        }
        // Handle recesses under the chrome levers.
        b.box_part(M_DARK, [sx * 0.948, 0.715, -0.28], [0.02, 0.07, 0.30]);
        if style == 2 || style == 3 {
            b.box_part(M_DARK, [sx * 0.948, 0.715, -1.02], [0.02, 0.07, 0.30]);
        }
        // Mirror detail: cap seam, indicator strip, glass inset,
        // two-segment stalk.
        b.box_part(M_DARK, [sx * 1.02, 1.105, 0.76], [0.19, 0.018, 0.23]);
        b.box_part(M_HEAD, [sx * 1.115, 1.02, 0.76], [0.015, 0.03, 0.18]);
        b.box_part(M_GLASS, [sx * 1.02, 1.04, 0.632], [0.15, 0.09, 0.012]);
        b.box_rot(
            M_DARK,
            [sx * 0.94, 0.94, 0.80],
            [0.10, 0.035, 0.045],
            [0.0, 0.0, sx * 0.5],
        );
        // B-pillar + window frame segments.
        b.box_part(
            M_DARK,
            [sx * (cabin_w + 0.01), (0.92 + roof_y) / 2.0, -0.18],
            [0.03, roof_y - 0.86, 0.07],
        );
        for i in 0..10 {
            let z = cabin_z0 + 0.25 + i as f32 * ((cabin_z1 - cabin_z0 - 0.5) / 9.0);
            b.flank_quad(M_DARK, sx, cabin_w + 0.012, 0.91, 0.94, z - 0.08, z + 0.08);
        }
    }
    // Hood front seam + trunk rear seam + bumper seams,
    // segmented across the width so they follow the crown.
    for i in 0..12 {
        let x = -0.66 + i as f32 * 0.12;
        let crown = 0.02 * (1.0 - (x / 0.72).powi(2));
        b.box_part(M_DARK, [x, 0.715 + crown, 2.06], [0.125, 0.018, 0.022]);
        b.box_part(M_DARK, [x, 0.865 + crown, -2.08], [0.125, 0.018, 0.022]);
        b.box_part(M_DARK, [x * 1.25, 0.40, 2.205], [0.15, 0.02, 0.02]);
        b.box_part(M_DARK, [x * 1.25, 0.42, -2.205], [0.15, 0.02, 0.02]);
    }
    // Fuel flap ring (segmented) on the right rear fender.
    for i in 0..12 {
        let a = i as f32 / 12.0 * std::f32::consts::TAU;
        b.box_rot(
            M_DARK,
            [0.952, 0.78 + a.sin() * 0.075, -1.72 + a.cos() * 0.075],
            [0.016, 0.045, 0.02],
            [-a, 0.0, 0.0],
        );
    }

    // --- Grille + intake slat geometry ---
    for i in 0..21 {
        let x = -0.50 + i as f32 * 0.05;
        b.box_part(M_CHROME, [x, 0.52, 2.235], [0.018, 0.24, 0.015]);
    }
    for i in 0..4 {
        b.box_part(
            M_DARK,
            [0.0, 0.43 + i as f32 * 0.06, 2.24],
            [1.04, 0.016, 0.015],
        );
    }
    for sx in [-1.0f32, 1.0] {
        for i in 0..9 {
            b.box_part(
                M_TRIM,
                [sx * 0.68 + (i as f32 - 4.0) * 0.045, 0.34, 2.235],
                [0.016, 0.18, 0.015],
            );
        }
        for i in 0..3 {
            b.box_part(
                M_DARK,
                [sx * 0.68, 0.28 + i as f32 * 0.06, 2.24],
                [0.42, 0.014, 0.015],
            );
        }
        // Brake duct + tow-eye cover + parking sensors.
        b.box_part(M_DARK, [sx * 0.86, 0.30, 2.20], [0.16, 0.14, 0.04]);
        for dx in [0.30f32, 0.62] {
            b.cylinder_z(M_DARK, [sx * dx, 0.46, 2.225], 0.021, 0.02, 10);
            b.cylinder_z(M_DARK, [sx * dx, 0.48, -2.225], 0.021, 0.02, 10);
        }
    }

    // --- Light geometry: triple projectors + segmented DRL
    // per headlight, segmented LED taillight bar, plate lamps.
    for sx in [-1.0f32, 1.0] {
        for (dx, r) in [(0.40f32, 0.052f32), (0.58, 0.062), (0.75, 0.045)] {
            b.cylinder_z(M_CHROME, [sx * dx, 0.68, 2.235], r + 0.014, 0.035, 20);
            b.cylinder_z(M_HEAD, [sx * dx, 0.68, 2.255], r, 0.03, 20);
        }
        for i in 0..8 {
            b.box_part(
                M_HEAD,
                [sx * (0.36 + i as f32 * 0.062), 0.775, 2.24],
                [0.055, 0.022, 0.02],
            );
        }
        b.box_part(M_HEAD, [sx * 0.30, 0.52, -2.225], [0.10, 0.025, 0.015]);
    }
    for i in 0..16 {
        let x = -0.72 + i as f32 * 0.096;
        b.box_part(M_TAIL, [x, 0.74, -2.215], [0.082, 0.075, 0.018]);
    }

    // --- Exhaust: muffler, routed pipes, twin-wall tips ---
    b.box_taper(M_CHROME, [0.0, 0.24, -1.92], [0.92, 0.24, 0.42], [0.9, 0.9]);
    b.cylinder_z(M_CHROME, [0.0, 0.24, -1.45], 0.045, 0.85, 14);
    for sx in [-1.0f32, 1.0] {
        b.cylinder_z(M_CHROME, [sx * 0.58, 0.28, -2.14], 0.042, 0.30, 14);
        b.cylinder_z(M_CHROME, [sx * 0.58, 0.30, -2.30], 0.062, 0.10, 20);
        b.cylinder_z(M_DARK, [sx * 0.58, 0.30, -2.345], 0.050, 0.025, 20);
    }

    // --- Interior detail ---
    for sx in [-0.38f32, 0.38] {
        // Seat cushion segments + bolsters (base and back).
        for i in 0..3 {
            b.box_taper(
                M_INTERIOR,
                [sx, 0.71, -0.36 + i as f32 * 0.19],
                [0.50, 0.07, 0.17],
                [0.92, 0.92],
            );
            b.box_rot(
                M_INTERIOR,
                [sx, 0.82 + i as f32 * 0.20, -0.50 - i as f32 * 0.062],
                [0.50, 0.18, 0.07],
                [-0.30, 0.0, 0.0],
            );
        }
        for side in [-1.0f32, 1.0] {
            b.box_rot(
                M_INTERIOR,
                [sx + side * 0.27, 0.70, -0.18],
                [0.09, 0.16, 0.55],
                [0.0, 0.0, side * 0.35],
            );
            b.box_rot(
                M_INTERIOR,
                [sx + side * 0.27, 0.96, -0.56],
                [0.09, 0.62, 0.14],
                [-0.30, 0.0, side * 0.30],
            );
            b.cylinder_y(
                M_CHROME,
                [sx + side * 0.09, 1.18, -0.64],
                0.014,
                0.014,
                0.10,
                8,
            );
        }
        // Door card: panel, armrest, speaker, pull handle.
        let dx = sx.signum() * 0.72;
        b.box_part(M_INTERIOR, [dx, 0.72, 0.05], [0.05, 0.42, 1.35]);
        b.box_part(
            M_DARK,
            [dx - sx.signum() * 0.05, 0.80, -0.05],
            [0.07, 0.06, 0.55],
        );
        b.cylinder_x(
            M_DARK,
            [dx - sx.signum() * 0.04, 0.58, 0.42],
            0.11,
            0.04,
            18,
        );
        b.box_part(
            M_CHROME,
            [dx - sx.signum() * 0.05, 0.90, -0.32],
            [0.03, 0.03, 0.24],
        );
    }
    // Rear bench cushions + backs.
    for i in 0..3 {
        let x = -0.44 + i as f32 * 0.44;
        b.box_taper(
            M_INTERIOR,
            [x, 0.72, -1.00],
            [0.42, 0.10, 0.40],
            [0.92, 0.92],
        );
        b.box_rot(
            M_INTERIOR,
            [x, 0.96, -1.20],
            [0.42, 0.42, 0.10],
            [-0.22, 0.0, 0.0],
        );
    }
    // Dash vents (slatted), cluster hood, glovebox seam,
    // console buttons + shifter, pedals, mirror, visors.
    for vx in [-0.58f32, -0.20, 0.20, 0.58] {
        b.box_part(M_DARK, [vx, 0.98, 0.60], [0.20, 0.09, 0.04]);
        for i in 0..4 {
            b.box_part(
                M_CHROME,
                [vx, 0.955 + i as f32 * 0.018, 0.625],
                [0.18, 0.008, 0.012],
            );
        }
    }
    b.box_taper(M_DARK, [-0.38, 1.02, 0.62], [0.42, 0.08, 0.24], [0.85, 0.8]);
    b.box_part(M_DARK, [0.40, 0.80, 0.60], [0.52, 0.02, 0.03]);
    for i in 0..12 {
        let x = -0.09 + (i % 4) as f32 * 0.06;
        let z = 0.28 - (i / 4) as f32 * 0.09;
        b.box_part(M_CHROME, [x, 0.755, z], [0.04, 0.015, 0.05]);
    }
    b.cylinder_y(M_DARK, [0.0, 0.80, 0.02], 0.022, 0.022, 0.16, 10);
    b.box_part(M_DARK, [0.0, 0.90, 0.02], [0.07, 0.07, 0.11]);
    for px in [-0.50f32, -0.38, -0.24] {
        b.box_rot(
            M_CHROME,
            [px, 0.60, 0.52],
            [0.09, 0.16, 0.025],
            [0.5, 0.0, 0.0],
        );
    }
    // Steering spokes, hub, buttons.
    b.box_part(M_DARK, [-0.38, 0.96, 0.50], [0.34, 0.045, 0.04]);
    b.cylinder_z(M_DARK, [-0.38, 0.96, 0.50], 0.065, 0.06, 16);
    for sx in [-1.0f32, 1.0] {
        b.box_part(
            M_CHROME,
            [-0.38 + sx * 0.13, 0.96, 0.485],
            [0.07, 0.035, 0.02],
        );
        b.box_rot(
            M_INTERIOR,
            [sx * 0.36, roof_y - 0.10, cabin_z1 - 0.42],
            [0.42, 0.02, 0.18],
            [0.35, 0.0, 0.0],
        );
    }
    b.box_part(
        M_DARK,
        [0.0, roof_y - 0.14, cabin_z1 - 0.34],
        [0.30, 0.10, 0.03],
    );
    b.box_part(
        M_CHROME,
        [0.0, roof_y - 0.14, cabin_z1 - 0.36],
        [0.28, 0.085, 0.012],
    );

    // --- Leap B hero extras: glasshouse framing, panoramic
    // roof, haunch/door sculpt, ambient interior, seat detail.
    for sx in [-1.0f32, 1.0] {
        // Roof-rail window frame following the glasshouse top
        // edge (segmented, dips at both ends like the loft).
        for i in 0..11 {
            let t = i as f32 / 10.0;
            let z = cabin_z0 + 0.30 + t * (cabin_z1 - cabin_z0 - 0.62);
            let y = roof_y - 0.055 - 0.10 * ((t - 0.5) * 2.0).powi(2);
            b.flank_quad(M_DARK, sx, cabin_w * 0.865, y - 0.022, y + 0.022, z - 0.10, z + 0.10);
        }
        // Quarter-window divider + C-pillar glass split.
        b.box_rot(
            M_DARK,
            [sx * (cabin_w + 0.006), (0.92 + roof_y) / 2.0, cabin_z0 + 0.52],
            [0.028, roof_y - 0.88, 0.055],
            [-0.28, 0.0, 0.0],
        );
        // Rear haunch ridge over the back wheel + door blade
        // crease rising toward the rear handle.
        for i in 0..9 {
            let a = (i as f32 / 8.0) * std::f32::consts::PI;
            let (hy, hz) = (0.36 + a.sin() * 0.50, -1.325 + a.cos() * 0.52);
            b.flank_quad(M_PAINT, sx, 0.965, hy - 0.025, hy + 0.025, hz - 0.11, hz + 0.11);
        }
        for i in 0..10 {
            let z = 0.62 - i as f32 * 0.14;
            let y = 0.46 + i as f32 * 0.018;
            b.flank_quad(M_PAINT, sx, 0.958, y - 0.017, y + 0.017, z - 0.075, z + 0.075);
        }
        // Ambient neon strip on each door card + dash ends
        // (neon slot colour, visible through the glass at night).
        b.box_part(M_NEON, [sx * 0.665, 0.86, 0.02], [0.018, 0.022, 1.15]);
        // Seatbelt: diagonal strap + buckle per front seat.
        b.box_rot(
            M_DARK,
            [sx * 0.38, 0.98, -0.50],
            [0.07, 0.62, 0.02],
            [-0.30, 0.0, sx * 0.42],
        );
        b.box_part(M_CHROME, [sx * 0.38 - sx * 0.16, 0.72, -0.34], [0.05, 0.07, 0.03]);
        // Seat stitching strips (chrome thread lines).
        for i in 0..3 {
            b.box_part(
                M_CHROME,
                [sx * 0.38, 0.755, -0.36 + i as f32 * 0.19],
                [0.44, 0.012, 0.018],
            );
        }
    }
    // Panoramic roof inset (dark glass slab in the paint roof;
    // hatch/SUV keep a smaller panel behind the header).
    let pano_w = if style == 1 || style == 2 { 0.44 } else { 0.37 };
    let pano_sections: Vec<(f32, Vec<(f32, f32)>)> = [
        (cabin_z0 + 0.55, roof_y + 0.028),
        ((cabin_z0 + cabin_z1) / 2.0, roof_y + 0.058),
        (cabin_z1 - 0.55, roof_y + 0.005),
    ]
    .iter()
    .map(|(z, y)| {
        (
            *z,
            vec![
                (0.0, *y - 0.025),
                (pano_w, *y - 0.025),
                (pano_w * 1.04, *y),
                (pano_w * 0.7, *y + 0.018),
                (0.0, *y + 0.022),
            ],
        )
    })
    .collect();
    b.loft(M_GLASS, &pano_sections);
    // Hood power dome centre ridge (segmented, follows crown).
    for i in 0..8 {
        let z = 0.98 + i as f32 * 0.13;
        let y = 0.935 - i as f32 * 0.021;
        b.box_part(M_PAINT, [0.0, y, z], [0.30 - i as f32 * 0.012, 0.022, 0.14]);
    }
    // Dash ambient strip + rear headrests + centre armrest.
    b.box_part(M_NEON, [0.0, 0.90, 0.585], [1.24, 0.02, 0.018]);
    for x in [-0.44f32, 0.0, 0.44] {
        b.box_part(M_INTERIOR, [x, 1.22, -1.26], [0.30, 0.15, 0.11]);
    }
    b.box_taper(M_INTERIOR, [0.0, 0.80, -1.02], [0.34, 0.09, 0.44], [0.9, 0.9]);

    // --- Underbody: floor panels, subframes, suspension,
    // driveshaft + diff, heat shields ---
    for i in 0..6 {
        b.box_part(
            M_DARK,
            [0.0, 0.115, -1.55 + i as f32 * 0.62],
            [1.42, 0.035, 0.58],
        );
    }
    for sx in [-1.0f32, 1.0] {
        b.box_part(M_DARK, [sx * 0.52, 0.20, 1.30], [0.12, 0.14, 0.85]);
        b.box_part(M_DARK, [sx * 0.52, 0.20, -1.30], [0.12, 0.14, 0.85]);
        for az in [1.325f32, -1.325] {
            // Lower arm + damper + anti-roll link per corner.
            b.box_rot(
                M_DARK,
                [sx * 0.62, 0.26, az],
                [0.55, 0.06, 0.12],
                [0.0, sx * 0.18, sx * 0.10],
            );
            b.cylinder_y(M_CHROME, [sx * 0.72, 0.48, az], 0.035, 0.045, 0.42, 12);
            b.box_rot(
                M_DARK,
                [sx * 0.80, 0.34, az + 0.22],
                [0.035, 0.30, 0.035],
                [0.25, 0.0, sx * 0.2],
            );
        }
    }
    b.cylinder_z(M_CHROME, [0.0, 0.22, -0.55], 0.038, 1.55, 12);
    b.box_taper(M_DARK, [0.0, 0.24, -1.325], [0.34, 0.26, 0.34], [0.8, 0.8]);
    b.box_part(M_CHROME, [0.0, 0.16, -0.9], [0.55, 0.02, 1.1]);
    // Wiper arms + blades segmented.
    for sx in [-0.34f32, 0.34] {
        for i in 0..4 {
            b.box_rot(
                M_DARK,
                [
                    sx + i as f32 * 0.03 * sx.signum(),
                    0.99 + i as f32 * 0.035,
                    cabin_z1 - 0.14 - i as f32 * 0.09,
                ],
                [0.028, 0.016, 0.13],
                [0.55, sx * 0.4, 0.0],
            );
        }
    }
    let _ = cabin_z0;
}

/// Wheel: treaded tire + sidewall, rim in the paint slot
/// (garage rim colour), drilled brake disc + caliper. Styles:
/// 0 twin-five-spoke, 1 fine mesh, 2 dish, 3 twisted turbine
/// (leap B). Axis X, radius 0.34 (vehicle::WHEEL_RADIUS),
/// width 0.27. `lod`: 0 hero (64-seg tire, tread blocks +
/// circumferential grooves, vented disc, caliper pistons,
/// polished lips, spoke face plates), 1 traffic (lips +
/// shoulder rings + face plates), 2 far silhouette.
fn wheel_glb(style: u8, lod: u8) -> Vec<u8> {
    let hero = lod == 0;
    let far = lod == 2;
    let mut b = Builder::default();
    // 0 tread, 1 sidewall, 2 paint rim, 3 chrome, 4 brake, 5 caliper, 6 barrel
    let tire_seg = if hero {
        64
    } else if far {
        24
    } else {
        36
    };
    let rim_seg = if hero {
        48
    } else if far {
        18
    } else {
        28
    };
    b.annulus_x(0, 1, [0.0, 0.0, 0.0], 0.34, 0.214, 0.27, tire_seg, 12.0);
    b.annulus_x(6, 6, [0.0, 0.0, 0.0], 0.218, 0.188, 0.23, rim_seg, 1.0); // rim barrel
    if !far {
        b.annulus_x(6, 4, [0.0, 0.0, 0.0], 0.185, 0.062, 0.035, rim_seg, 1.0); // brake disc
        b.box_rot(5, [0.0, 0.10, -0.13], [0.09, 0.17, 0.10], [0.65, 0.0, 0.0]); // caliper
    }
    if hero {
        // Tread blocks around the circumference (geometry, not
        // just the tread normal map), sidewall shoulder rings,
        // disc ventilation vanes, caliper pistons, valve stem.
        for i in 0..40 {
            let a = i as f32 / 40.0 * std::f32::consts::TAU;
            for side in [-0.085f32, 0.0, 0.085] {
                b.box_rot(
                    0,
                    [side, a.sin() * 0.333, a.cos() * 0.333],
                    [0.075, 0.045, 0.018],
                    [-a + side * 1.4, 0.0, 0.0],
                );
            }
        }
        for sx in [-0.125f32, 0.125] {
            b.annulus_x(1, 1, [sx, 0.0, 0.0], 0.315, 0.278, 0.02, 48, 1.0);
            b.annulus_x(1, 1, [sx, 0.0, 0.0], 0.255, 0.224, 0.02, 48, 1.0);
        }
        for i in 0..24 {
            let a = i as f32 / 24.0 * std::f32::consts::TAU;
            b.box_rot(
                4,
                [0.0, a.sin() * 0.165, a.cos() * 0.165],
                [0.045, 0.05, 0.016],
                [-a, 0.0, 0.0],
            );
        }
        for i in 0..3 {
            let a = 0.65 + (i as f32 - 1.0) * 0.32;
            b.cylinder_x(
                3,
                [0.055, a.sin() * 0.165, a.cos() * 0.165],
                0.026,
                0.03,
                12,
            );
        }
        b.cylinder_x(3, [0.10, 0.20, 0.08], 0.011, 0.07, 8); // valve
        // Circumferential tread grooves (dark rings seated in
        // the tread band, between the block rows).
        for gx in [-0.045f32, 0.045] {
            b.annulus_x(6, 6, [gx, 0.0, 0.0], 0.338, 0.324, 0.016, 64, 1.0);
        }
    }
    if !hero && !far {
        // Traffic: sidewall shoulder rings so the tyre reads
        // round-shouldered, not a plain cylinder, at distance.
        for sx in [-0.125f32, 0.125] {
            b.annulus_x(1, 1, [sx, 0.0, 0.0], 0.312, 0.274, 0.02, 24, 1.0);
        }
    }
    match if far { 9 } else { style } {
        0 => {
            // Twin five-spoke.
            for i in 0..5 {
                let a = i as f32 / 5.0 * std::f32::consts::TAU;
                for off in [-0.10f32, 0.10] {
                    let ang = a + off;
                    b.box_rot(
                        2,
                        [0.0, ang.sin() * 0.115, ang.cos() * 0.115],
                        [0.26, 0.23, 0.034],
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
        3 => {
            // Twisted turbine: seven swept blades (yawed boxes
            // read as aero vanes) over a recessed ring.
            b.annulus_x(6, 6, [0.0, 0.0, 0.0], 0.20, 0.170, 0.20, rim_seg, 1.0);
            for i in 0..7 {
                let a = i as f32 / 7.0 * std::f32::consts::TAU;
                b.box_rot(
                    2,
                    [0.0, a.sin() * 0.118, a.cos() * 0.118],
                    [0.25, 0.225, 0.055],
                    [-a, 0.40, 0.0],
                );
            }
        }
        9 => {
            // Far: plain five-spoke silhouette.
            for i in 0..5 {
                let a = i as f32 / 5.0 * std::f32::consts::TAU;
                b.box_rot(
                    2,
                    [0.0, a.sin() * 0.115, a.cos() * 0.115],
                    [0.24, 0.23, 0.07],
                    [-a, 0.0, 0.0],
                );
            }
        }
        _ => {
            // Dish with five real windows: outer dish ring +
            // five broad spokes; the gaps between spokes are
            // open to the brake (no fake dark window discs).
            b.annulus_x(2, 2, [0.0, 0.0, 0.0], 0.205, 0.168, 0.24, 28, 1.0);
            for i in 0..5 {
                let a = i as f32 / 5.0 * std::f32::consts::TAU;
                b.box_rot(
                    2,
                    [0.0, a.sin() * 0.112, a.cos() * 0.112],
                    [0.24, 0.20, 0.115],
                    [-a, 0.0, 0.0],
                );
            }
        }
    }
    if !far {
        // Polished rim lip rings both faces (hero + traffic).
        for sx in [-0.115f32, 0.115] {
            b.annulus_x(3, 3, [sx, 0.0, 0.0], 0.222, 0.192, 0.018, if hero { rim_seg } else { 20 }, 1.0);
        }
        // Centre cap + emblem bar both faces, lug recesses.
        for sx in [-0.135f32, 0.135] {
            b.cylinder_x(2, [sx, 0.0, 0.0], 0.042, 0.02, 20);
            b.box_part(3, [sx + sx.signum() * 0.012, 0.0, 0.0], [0.012, 0.018, 0.062]);
        }
    }
    if hero && style != 2 {
        // Spoke face plates: a slimmer polished overlay on each
        // spoke face so the rim reads machined, not extruded.
        let spokes: Vec<f32> = match style {
            0 => (0..5)
                .flat_map(|i| {
                    let a = i as f32 / 5.0 * std::f32::consts::TAU;
                    [a - 0.10, a + 0.10]
                })
                .collect(),
            1 => (0..14)
                .map(|i| i as f32 / 14.0 * std::f32::consts::TAU)
                .collect(),
            _ => (0..7)
                .map(|i| i as f32 / 7.0 * std::f32::consts::TAU)
                .collect(),
        };
        for a in spokes {
            for sx in [-0.128f32, 0.128] {
                b.box_rot(
                    3,
                    [sx, a.sin() * 0.128, a.cos() * 0.128],
                    [0.016, 0.17, 0.020],
                    [-a, 0.0, 0.0],
                );
            }
        }
    }
    b.cylinder_x(3, [0.0, 0.0, 0.0], 0.058, 0.28, if hero { 24 } else { 14 }); // hub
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
    let name = match lod {
        0 => format!("wheel-{style}"),
        1 => format!("wheel-{style}-lod1"),
        _ => format!("wheel-{style}-lod2"),
    };
    b.finish(&name, materials)
}

/// Spoilers (garage body kit): 0 GT wing, 1 lip. Paint slot.
/// Leap B: the wing is a segmented swept airfoil (taper +
/// dihedral + sweep across the span, Gurney flap, vented
/// endplates, swan-neck mounts) instead of two slabs; the lip
/// is segmented with end flicks.
fn spoiler_glb(style: u8) -> Vec<u8> {
    let mut b = Builder::default();
    if style == 0 {
        // Swan-neck mounts rising from behind the deck.
        for sx in [-0.55f32, 0.55] {
            b.box_rot(1, [sx, 0.16, 0.10], [0.055, 0.34, 0.10], [0.42, 0.0, 0.0]);
            b.box_rot(1, [sx, 0.33, -0.02], [0.055, 0.10, 0.30], [0.10, 0.0, 0.0]);
            b.box_part(1, [sx, 0.015, 0.16], [0.16, 0.03, 0.30]); // foot pad
        }
        // Segmented airfoil: centre section deepest, tips
        // sweep back, taper and rise (dihedral).
        for i in 0..9 {
            let t = (i as f32 - 4.0) / 4.0; // -1..1 across span
            let x = t * 0.80;
            let chord = 0.46 - t.abs() * 0.13;
            let y = 0.40 + t.abs() * 0.045;
            let z = -t.abs() * 0.07;
            b.box_rot(
                0,
                [x, y, z],
                [0.215, 0.055 - t.abs() * 0.018, chord],
                [0.20, -t * 0.10, t * 0.055],
            );
            // Gurney flap on the trailing edge.
            b.box_rot(
                1,
                [x, y + 0.035, z - chord * 0.46],
                [0.215, 0.045, 0.018],
                [0.20, -t * 0.10, t * 0.055],
            );
            // Lower element (double-deck centre only).
            if t.abs() < 0.55 {
                b.box_rot(0, [x, y - 0.075, z + 0.06], [0.215, 0.03, chord * 0.62], [0.14, 0.0, 0.0]);
            }
        }
        // Vented endplates.
        for sx in [-0.915f32, 0.915] {
            b.box_taper(1, [sx, 0.38, -0.05], [0.03, 0.30, 0.54], [1.0, 0.70]);
            for i in 0..3 {
                b.box_part(1, [sx + sx.signum() * 0.018, 0.32 + i as f32 * 0.07, -0.14], [0.012, 0.028, 0.20]);
            }
            b.box_part(0, [sx, 0.545, -0.10], [0.035, 0.035, 0.34]); // endplate cap
        }
    } else {
        // Segmented lip with rising end flicks.
        for i in 0..7 {
            let t = (i as f32 - 3.0) / 3.0;
            b.box_rot(
                0,
                [t * 0.74, 0.055 + t.abs() * t.abs() * 0.05, -t.abs() * 0.05],
                [0.26, 0.06, 0.34 - t.abs() * 0.06],
                [-0.16 - t.abs() * 0.10, -t * 0.08, t * 0.10],
            );
        }
        b.box_part(1, [0.0, 0.015, 0.10], [1.66, 0.03, 0.20]);
        for sx in [-0.86f32, 0.86] {
            b.box_taper(1, [sx, 0.09, -0.06], [0.03, 0.16, 0.30], [1.0, 0.6]);
        }
    }
    let mut paint = mat("paint", [1.0, 1.0, 1.0, 1.0], 0.5, 1.0);
    apply_maps(&mut paint, paint_maps());
    let mut trim = mat("trim", [0.5, 0.5, 0.55, 1.0], 0.3, 0.42);
    trim.png_texture = Some(carbon_texture());
    b.finish(&format!("spoiler-{style}"), vec![paint, trim])
}

// ---------------------------------------------------------------------
// City props.
// ---------------------------------------------------------------------

/// Building: 24 x 24 m footprint authored at the tier height
/// (instance scale3 to lot size; Y-scale stays near 1). PBR
/// facade with storefront ground floor, plus depth geometry:
/// cornices, floor-band ledges, pilasters/fins, shop columns,
/// striped awnings, protruding sign boxes, recessed entry
/// canopy, balconies / fire escapes by style, AC units aligned
/// to the window grid, corner pipes, setback upper floors with
/// terrace on taller tiers, rooftop props, sidewalk spill.
fn building_glb(style: u8, tier: usize) -> Vec<u8> {
    let st = facade_style(style);
    let style = style % BUILDING_STYLES;
    let tier = tier.min(3);
    let (floors, h) = BUILDING_TIERS[tier];
    let floors = floors as usize;
    let (maps, lit_tex) = building_maps(style, tier);
    let mut b = Builder::default();
    let (hw, hd) = (12.0f32, 12.0f32);
    let shop_top = 4.2f32;
    let floor_h = 3.2f32;
    // Setback: upper two floors inset on taller tiers for the
    // panel/glass/concrete styles (terraces read from street).
    let setback = tier >= 2 && matches!(style, 1 | 2 | 4);
    let main_top = if setback { h - 1.0 - 2.0 * floor_h } else { h };
    let inset = 2.3f32;

    // Facade faces with UV cropped at the setback line so the
    // texture's top floors land on the inset box.
    let v_main_top = if setback { (h - main_top) / h } else { 0.0 };
    let face =
        |b: &mut Builder, corners: [[f32; 3]; 4], normal: [f32; 3], v_top: f32, v_bottom: f32| {
            b.quad_uv(
                0,
                corners,
                normal,
                [[0.0, v_bottom], [1.0, v_bottom], [1.0, v_top], [0.0, v_top]],
            );
        };
    face(
        &mut b,
        [
            [-hw, 0.0, hd],
            [hw, 0.0, hd],
            [hw, main_top, hd],
            [-hw, main_top, hd],
        ],
        [0.0, 0.0, 1.0],
        v_main_top,
        1.0,
    );
    face(
        &mut b,
        [
            [hw, 0.0, -hd],
            [-hw, 0.0, -hd],
            [-hw, main_top, -hd],
            [hw, main_top, -hd],
        ],
        [0.0, 0.0, -1.0],
        v_main_top,
        1.0,
    );
    face(
        &mut b,
        [
            [hw, 0.0, hd],
            [hw, 0.0, -hd],
            [hw, main_top, -hd],
            [hw, main_top, hd],
        ],
        [1.0, 0.0, 0.0],
        v_main_top,
        1.0,
    );
    face(
        &mut b,
        [
            [-hw, 0.0, -hd],
            [-hw, 0.0, hd],
            [-hw, main_top, hd],
            [-hw, main_top, -hd],
        ],
        [-1.0, 0.0, 0.0],
        v_main_top,
        1.0,
    );
    if setback {
        let (iw, id) = (hw - inset, hd - inset);
        face(
            &mut b,
            [
                [-iw, main_top, id],
                [iw, main_top, id],
                [iw, h, id],
                [-iw, h, id],
            ],
            [0.0, 0.0, 1.0],
            0.0,
            v_main_top,
        );
        face(
            &mut b,
            [
                [iw, main_top, -id],
                [-iw, main_top, -id],
                [-iw, h, -id],
                [iw, h, -id],
            ],
            [0.0, 0.0, -1.0],
            0.0,
            v_main_top,
        );
        face(
            &mut b,
            [
                [iw, main_top, id],
                [iw, main_top, -id],
                [iw, h, -id],
                [iw, h, id],
            ],
            [1.0, 0.0, 0.0],
            0.0,
            v_main_top,
        );
        face(
            &mut b,
            [
                [-iw, main_top, -id],
                [-iw, main_top, id],
                [-iw, h, id],
                [-iw, h, -id],
            ],
            [-1.0, 0.0, 0.0],
            0.0,
            v_main_top,
        );
        // Terrace slab + parapet ring + railing posts.
        b.box_part(2, [0.0, main_top + 0.06, 0.0], [24.5, 0.14, 24.5]);
        for s in [-1.0f32, 1.0] {
            b.box_part(
                1,
                [0.0, main_top + 0.55, s * (hd - 0.12)],
                [24.2, 0.95, 0.24],
            );
            b.box_part(
                1,
                [s * (hw - 0.12), main_top + 0.55, 0.0],
                [0.24, 0.95, 24.2],
            );
        }
    }

    // Cornice: stacked ledges + parapet cap (on the top box).
    let (cw, cd) = if setback {
        (hw - inset, hd - inset)
    } else {
        (hw, hd)
    };
    b.box_part(
        1,
        [0.0, h - 0.55, 0.0],
        [cw * 2.0 + 0.55, 0.30, cd * 2.0 + 0.55],
    );
    b.box_part(
        1,
        [0.0, h - 0.18, 0.0],
        [cw * 2.0 + 0.85, 0.26, cd * 2.0 + 0.85],
    );
    b.box_part(
        2,
        [0.0, h + 0.10, 0.0],
        [cw * 2.0 + 0.35, 0.30, cd * 2.0 + 0.35],
    );
    // Dentils under the cornice, front + back.
    if matches!(style, 0 | 3 | 5) {
        for s in [-1.0f32, 1.0] {
            let mut x = -cw + 0.6;
            while x < cw - 0.4 {
                b.box_part(1, [x, h - 0.88, s * (cd + 0.10)], [0.34, 0.34, 0.22]);
                x += 1.35;
            }
        }
    }

    // Floor-band ledges (slab rings) + pilasters/fins.
    let band_mat = if style == 2 { 3 } else { 1 };
    for f in 1..floors {
        let y = shop_top + f as f32 * floor_h;
        if y > main_top - 0.4 {
            break;
        }
        b.box_part(
            band_mat,
            [0.0, y, 0.0],
            [24.34, if style == 2 { 0.16 } else { 0.22 }, 24.34],
        );
    }
    // Shop-to-tower band (stronger, carries the sign boxes).
    b.box_part(1, [0.0, shop_top + 0.05, 0.0], [24.5, 0.34, 24.5]);
    let pilaster_top = main_top - 1.0;
    let pilaster_h = pilaster_top - shop_top;
    if pilaster_h > 2.0 {
        let depth = if style == 2 { 0.42 } else { 0.20 };
        let pmat = if style == 2 { 3 } else { 1 };
        for i in 0..=st.cols {
            let x = -hw + i as f32 * (24.0 / st.cols as f32);
            for s in [-1.0f32, 1.0] {
                b.box_part(
                    pmat,
                    [
                        x,
                        shop_top + pilaster_h / 2.0,
                        s * (hd + depth / 2.0 - 0.02),
                    ],
                    [0.52, pilaster_h, depth],
                );
                b.box_part(
                    pmat,
                    [
                        s * (hw + depth / 2.0 - 0.02),
                        shop_top + pilaster_h / 2.0,
                        x,
                    ],
                    [depth, pilaster_h, 0.52],
                );
            }
        }
    }

    // Base plinth + shop columns on all faces.
    b.box_part(2, [0.0, 0.32, 0.0], [24.45, 0.64, 24.45]);
    for i in 0..=4 {
        let x = -hw + i as f32 * 6.0;
        for s in [-1.0f32, 1.0] {
            b.box_part(
                1,
                [x, shop_top / 2.0, s * (hd + 0.10)],
                [0.62, shop_top, 0.34],
            );
            b.box_part(
                1,
                [s * (hw + 0.10), shop_top / 2.0, x],
                [0.34, shop_top, 0.62],
            );
            // Capital blocks.
            b.box_part(1, [x, shop_top - 0.28, s * (hd + 0.13)], [0.85, 0.30, 0.40]);
        }
    }

    // Storefront dressing front + back: striped awnings per
    // bay (not the entry), protruding sign box, entry canopy
    // + step, sidewalk light spill.
    let door_bay = (style as usize + tier) % 4;
    for s in [-1.0f32, 1.0] {
        for bay in 0..4 {
            let cx = -9.0 + bay as f32 * 6.0;
            if bay == door_bay {
                // Entry canopy + step.
                b.box_part(3, [cx, 3.30, s * (hd + 0.85)], [3.4, 0.14, 1.9]);
                b.box_part(1, [cx, 0.09, s * (hd + 0.55)], [3.2, 0.18, 1.3]);
                for dx in [-1.45f32, 1.45] {
                    b.box_rot(
                        3,
                        [cx + dx, 2.95, s * (hd + 0.55)],
                        [0.07, 0.07, 1.25],
                        [s * 0.6, 0.0, 0.0],
                    );
                }
            } else {
                // Sloped striped awning + valance flap.
                b.box_rot(
                    4,
                    [cx, 3.18, s * (hd + 0.82)],
                    [5.3, 0.09, 1.85],
                    [s * 0.40, 0.0, 0.0],
                );
                b.box_part(4, [cx, 2.78, s * (hd + 1.62)], [5.3, 0.42, 0.07]);
            }
        }
        // Sign box with original neon text.
        let sign_x = if style % 2 == 0 { -3.5 } else { 3.5 };
        b.box_part(3, [sign_x, 4.02, s * (hd + 0.30)], [9.6, 1.05, 0.42]);
        let (z_face, flip) = (s * (hd + 0.52), s < 0.0);
        let (x0, x1) = (sign_x - 4.65, sign_x + 4.65);
        let corners = if flip {
            [
                [x1, 3.55, z_face],
                [x0, 3.55, z_face],
                [x0, 4.49, z_face],
                [x1, 4.49, z_face],
            ]
        } else {
            [
                [x0, 3.55, z_face],
                [x1, 3.55, z_face],
                [x1, 4.49, z_face],
                [x0, 4.49, z_face],
            ]
        };
        b.quad(5, corners, [0.0, 0.0, s]);
        // Sidewalk spill pool (blend gradient, facade edge bright).
        let (z0, z1) = (s * (hd + 0.25), s * (hd + 3.9));
        b.quad_uv(
            6,
            [
                [-10.5, 0.17, z1],
                [10.5, 0.17, z1],
                [10.5, 0.17, z0],
                [-10.5, 0.17, z0],
            ],
            [0.0, 1.0, 0.0],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        );
    }

    // Balconies (painted brick + concrete): slab, railing bars,
    // planter, seeded per floor/col on front + back.
    if matches!(style, 1 | 5) {
        let mut rng = Rng(0xba1c ^ (style as u32) * 97 ^ (tier as u32) * 13);
        for s in [-1.0f32, 1.0] {
            for f in 0..floors {
                let y = shop_top + f as f32 * floor_h;
                if y + 2.6 > main_top {
                    break;
                }
                for c in 0..st.cols {
                    if rng.next_f32() > 0.20 {
                        continue;
                    }
                    let cx = -hw + (c as f32 + 0.5) * (24.0 / st.cols as f32);
                    b.box_part(1, [cx, y + 0.55, s * (hd + 0.55)], [2.5, 0.16, 1.25]);
                    // Railing: top rail + balusters + side rails.
                    b.box_part(3, [cx, y + 1.55, s * (hd + 1.14)], [2.5, 0.07, 0.07]);
                    for i in 0..4 {
                        b.box_part(
                            3,
                            [cx - 1.05 + i as f32 * 0.7, y + 1.08, s * (hd + 1.14)],
                            [0.05, 0.92, 0.05],
                        );
                    }
                    for dx in [-1.22f32, 1.22] {
                        b.box_part(3, [cx + dx, y + 1.55, s * (hd + 0.58)], [0.07, 0.07, 1.2]);
                    }
                    if rng.next_f32() < 0.5 {
                        b.box_part(2, [cx + 0.7, y + 0.78, s * (hd + 0.95)], [0.8, 0.32, 0.4]);
                    }
                }
            }
        }
    }

    // Fire escape (brick styles): platforms, railings, diagonal
    // stairs, drop ladder — front face, offset by style/tier.
    if matches!(style, 0 | 5) && floors >= 3 {
        let fx = if (style as usize + tier) % 2 == 0 {
            -5.5
        } else {
            5.5
        };
        let levels = floors.min(9);
        for f in 0..levels {
            let y = shop_top + f as f32 * floor_h + 0.45;
            if y + 2.4 > main_top {
                break;
            }
            b.box_part(3, [fx, y, hd + 0.62], [4.4, 0.09, 1.25]);
            b.box_part(3, [fx, y + 1.02, hd + 1.22], [4.4, 0.07, 0.07]);
            b.box_part(3, [fx, y + 0.55, hd + 1.22], [4.4, 0.05, 0.05]);
            for i in 0..5 {
                b.box_part(
                    3,
                    [fx - 2.05 + i as f32 * 1.03, y + 0.52, hd + 1.22],
                    [0.055, 1.0, 0.055],
                );
            }
            for dx in [-2.18f32, 2.18] {
                b.box_part(3, [fx + dx, y + 1.02, hd + 0.62], [0.07, 0.07, 1.25]);
            }
            if f + 1 < levels {
                // Diagonal stair to the next platform.
                b.box_rot(
                    3,
                    [fx, y + floor_h / 2.0, hd + 0.85],
                    [3.9, 0.08, 0.85],
                    [0.0, 0.0, (floor_h / 3.9f32).atan()],
                );
            }
        }
        // Drop ladder from the lowest platform.
        for dx in [-0.28f32, 0.28] {
            b.box_part(3, [fx + 1.7 + dx, 2.35, hd + 0.85], [0.06, 4.7, 0.06]);
        }
        let mut ry = 0.45;
        while ry < 4.6 {
            b.box_part(3, [fx + 1.7, ry, hd + 0.85], [0.62, 0.05, 0.05]);
            ry += 0.42;
        }
    }

    // AC units aligned under windows, all faces, seeded.
    let mut rng = Rng(0xac00 ^ (style as u32) * 131 ^ (tier as u32) * 7);
    for f in 0..floors {
        let y = shop_top + f as f32 * floor_h + 0.42;
        if y > main_top - 0.6 {
            break;
        }
        for c in 0..st.cols {
            let cx = -hw + (c as f32 + 0.5) * (24.0 / st.cols as f32);
            for s in [-1.0f32, 1.0] {
                if rng.next_f32() < 0.14 {
                    b.box_part(3, [cx, y, s * (hd + 0.30)], [1.05, 0.72, 0.55]);
                    b.box_part(2, [cx, y, s * (hd + 0.59)], [0.88, 0.55, 0.04]);
                }
                if rng.next_f32() < 0.07 {
                    b.box_part(3, [s * (hw + 0.30), y, cx], [0.55, 0.72, 1.05]);
                }
            }
        }
    }

    // Corner downpipes + shop-level conduit.
    for (px, pz) in [(hw - 0.35, hd + 0.16), (-hw + 0.35, -hd - 0.16)] {
        b.cylinder_y(3, [px, main_top / 2.0, pz], 0.11, 0.11, main_top, 8);
        b.cylinder_y(3, [px, 0.5, pz + pz.signum() * 0.25], 0.11, 0.13, 1.0, 8);
    }

    // Rooftop props, varied by style/tier seed.
    let mut rng = Rng(0x200f ^ (style as u32) * 57 ^ (tier as u32) * 29);
    let roof_y = h + 0.25;
    // Stair bulkhead with door + small window glow (sign mat
    // would show text; use beacon-dim via metal + spill plane).
    b.box_part(2, [3.5, roof_y + 1.15, -2.5], [6.5, 2.3, 5.5]);
    b.box_part(3, [3.5, roof_y + 0.95, 0.28], [1.0, 1.9, 0.08]);
    // HVAC boxes with fan cylinders.
    for (hx, hz, hs) in [(-4.5, 3.5, 3.6f32), (-5.5, -4.0, 2.6)] {
        b.box_part(3, [hx, roof_y + 0.65, hz], [hs, 1.3, hs * 0.8]);
        b.cylinder_y(2, [hx, roof_y + 1.42, hz], hs * 0.30, hs * 0.30, 0.24, 14);
    }
    // Vent stacks.
    for i in 0..3 {
        let vx = -7.0 + i as f32 * 3.4 + rng.next_f32();
        let vz = 6.5 - rng.next_f32() * 2.0;
        b.cylinder_y(3, [vx, roof_y + 0.7, vz], 0.32, 0.32, 1.4, 10);
        b.cylinder_y(3, [vx, roof_y + 1.55, vz], 0.55, 0.18, 0.35, 10);
    }
    if matches!(style, 0 | 3 | 5) && tier >= 1 {
        // Water tower on legs with cone roof.
        let (tx, tz) = (6.8, 5.8);
        for (dx, dz) in [(-1.1, -1.1), (1.1, -1.1), (-1.1, 1.1), (1.1, 1.1)] {
            b.box_rot(
                3,
                [tx + dx * 0.85, roof_y + 1.1, tz + dz * 0.85],
                [0.14, 2.4, 0.14],
                [dz * 0.10, 0.0, -dx * 0.10],
            );
        }
        b.cylinder_y(2, [tx, roof_y + 3.6, tz], 1.75, 1.60, 2.9, 14);
        b.cylinder_y(3, [tx, roof_y + 5.45, tz], 0.16, 1.92, 0.85, 14);
        b.box_part(3, [tx, roof_y + 2.35, tz], [3.7, 0.18, 3.7]);
    }
    if tier >= 2 {
        // Antenna mast + beacon; rooftop sign on hotel/glass.
        b.box_part(3, [-7.5, roof_y + 3.2, -6.5], [0.16, 6.4, 0.16]);
        b.box_part(3, [-7.5, roof_y + 5.2, -6.5], [1.7, 0.09, 0.09]);
        b.box_part(7, [-7.5, roof_y + 6.6, -6.5], [0.42, 0.42, 0.42]);
        if matches!(style, 1 | 2) {
            for dx in [-3.6f32, 3.6] {
                b.box_part(3, [dx, roof_y + 0.8, cd - 0.4], [0.14, 1.6, 0.14]);
            }
            b.quad(
                5,
                [
                    [-5.4, roof_y + 0.9, cd - 0.32],
                    [5.4, roof_y + 0.9, cd - 0.32],
                    [5.4, roof_y + 2.5, cd - 0.32],
                    [-5.4, roof_y + 2.5, cd - 0.32],
                ],
                [0.0, 0.0, 1.0],
            );
        }
    }

    let mut facade = mat("facade", [1.0, 1.0, 1.0, 1.0], 1.0, 1.0);
    apply_maps(&mut facade, maps);
    facade.emissive = [1.12, 1.12, 1.12];
    facade.emissive_png_texture = Some(lit_tex);
    facade.normal_scale = 1.35;
    let trim_col = [
        st.trim[0] as f32 / 255.0,
        st.trim[1] as f32 / 255.0,
        st.trim[2] as f32 / 255.0,
        1.0,
    ];
    let mut awning = mat("awning", [1.0, 1.0, 1.0, 1.0], 0.0, 0.85);
    awning.png_texture = Some(awning_texture(scale_col(st.neon, 0.62)));
    let mut sign = emissive_mat("sign", [0.05, 0.05, 0.06, 1.0], [3.2, 3.2, 3.2]);
    sign.emissive_png_texture = Some(sign_texture(st.sign_text, st.neon));
    sign.double_sided = true;
    let mut spill = emissive_mat(
        "spill",
        [1.0, 0.82, 0.58, 1.0],
        [
            0.55 + st.neon[0] as f32 / 255.0 * 0.35,
            0.42 + st.neon[1] as f32 / 255.0 * 0.35,
            0.26 + st.neon[2] as f32 / 255.0 * 0.35,
        ],
    );
    spill.png_texture = Some(spill_texture());
    spill.emissive_png_texture = Some(spill_texture());
    spill.alpha_mode = crate::mesh::AlphaMode::Blend;
    spill.double_sided = true;
    let materials = vec![
        facade,
        mat("trim", trim_col, 0.05, 0.82),
        mat("roof", [0.10, 0.10, 0.12, 1.0], 0.0, 0.95),
        mat("metal", [0.34, 0.37, 0.42, 1.0], 0.72, 0.48),
        awning,
        sign,
        spill,
        emissive_mat("beacon", [0.3, 0.02, 0.02, 1.0], [2.8, 0.16, 0.16]),
    ];
    b.finish(&format!("building-{style}-{tier}"), materials)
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
    let (text, color) = SIGN_PALETTE[variant as usize % SIGN_VARIANTS as usize];
    let mut b = Builder::default();
    b.box_part(1, [0.0, 0.0, -0.10], [7.4, 2.25, 0.20]);
    b.box_part(1, [-2.6, -1.45, -0.10], [0.14, 0.7, 0.14]); // mounts
    b.box_part(1, [2.6, -1.45, -0.10], [0.14, 0.7, 0.14]);
    b.plane_z(0, [0.0, 0.0, 0.015], 7.15, 2.05);
    let mut sign = emissive_mat("sign", [0.05, 0.05, 0.06, 1.0], [3.2, 3.2, 3.2]);
    sign.emissive_png_texture = Some(sign_texture(text, color));
    sign.double_sided = true;
    let materials = vec![sign, mat("sign-back", [0.08, 0.09, 0.12, 1.0], 0.5, 0.6)];
    b.finish(&format!("sign-{}", variant % SIGN_VARIANTS), materials)
}

/// Original sign colours for real-name business signs. The
/// name comes from OSM (ODbL); the styling never does — no
/// logos, brand colours or trade dress are copied.
pub const BUSINESS_SIGN_COLORS: [[u8; 3]; 8] = [
    [255, 92, 168],  // pink neon (food / bars)
    [92, 225, 255],  // cyan neon (shops / hotels)
    [255, 176, 64],  // amber neon
    [52, 255, 170],  // green neon
    [167, 139, 250], // violet neon
    [255, 214, 110], // warm fascia (civic / worship / schools)
    [210, 230, 255], // cool white (banks / offices)
    [255, 110, 64],  // orange neon
];

/// Storefront/blade sign carrying a real business name (OSM
/// `name` tag) in original Sevyn neon styling. Panel width
/// follows the name so long names stay legible instead of
/// squeezing into the generic sign-*.glb cabinet. Origin at
/// panel centre, face toward +Z; rotate 90 degrees for a blade.
pub fn business_sign_glb(name: &str, color: [u8; 3]) -> Vec<u8> {
    let text = name.trim();
    let width = (text.chars().count() as f32 * 0.46).clamp(3.6, 11.0);
    let mut b = Builder::default();
    b.box_part(1, [0.0, 0.0, -0.10], [width + 0.25, 1.35, 0.20]);
    b.box_part(1, [-width / 2.0 + 0.4, -0.95, -0.10], [0.12, 0.6, 0.12]);
    b.box_part(1, [width / 2.0 - 0.4, -0.95, -0.10], [0.12, 0.6, 0.12]);
    b.plane_z(0, [0.0, 0.0, 0.015], width, 1.18);
    let mut sign = emissive_mat("sign", [0.05, 0.05, 0.06, 1.0], [3.2, 3.2, 3.2]);
    sign.emissive_png_texture = Some(sign_texture(text, color));
    sign.double_sided = true;
    let materials = vec![sign, mat("sign-back", [0.08, 0.09, 0.12, 1.0], 0.5, 0.6)];
    b.finish("business-sign", materials)
}

/// Highway guide sign from OSM destination tags: green panel,
/// white text, exit line first, then route ref, then up to
/// three destinations. Origin at ground between the posts,
/// face toward +Z (place facing oncoming traffic).
pub fn highway_guide_sign_glb(
    exit: Option<&str>,
    route: Option<&str>,
    destinations: &[&str],
) -> Vec<u8> {
    let mut lines: Vec<String> = Vec::new();
    if let Some(exit) = exit.filter(|e| !e.trim().is_empty()) {
        lines.push(format!("EXIT {}", exit.trim()));
    }
    if let Some(route) = route.filter(|r| !r.trim().is_empty()) {
        lines.push(route.trim().to_string());
    }
    for dest in destinations.iter().take(3) {
        if !dest.trim().is_empty() {
            lines.push(dest.trim().to_string());
        }
    }
    if lines.is_empty() {
        lines.push("EXIT".to_string());
    }
    let cols = lines.iter().map(|l| l.chars().count()).max().unwrap_or(4);
    let width = (cols as f32 * 0.52).clamp(4.2, 10.5);
    let panel_h = 0.85 + lines.len() as f32 * 0.72;
    let panel_y = 3.4 + panel_h / 2.0;
    let mut b = Builder::default();
    for sx in [-width / 2.0 + 0.7, width / 2.0 - 0.7] {
        b.cylinder_y(1, [sx, panel_y / 2.0, -0.18], 0.11, 0.09, panel_y, 10);
    }
    b.box_part(1, [0.0, panel_y, -0.14], [width + 0.2, panel_h + 0.2, 0.22]);
    b.plane_z(0, [0.0, panel_y, 0.015], width, panel_h);
    let line_refs: Vec<&str> = lines.iter().map(|l| l.as_str()).collect();
    let mut panel = emissive_mat("guide-sign", [0.02, 0.16, 0.09, 1.0], [1.9, 1.9, 1.9]);
    panel.emissive_png_texture =
        Some(sign_texture_lines(&line_refs, [245, 248, 245], [8, 74, 44]));
    panel.double_sided = true;
    let materials = vec![panel, mat("guide-frame", [0.16, 0.18, 0.20, 1.0], 0.65, 0.5)];
    b.finish("highway-guide-sign", materials)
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
    let mut panel = emissive_mat("billboard", [0.05, 0.05, 0.08, 1.0], [2.6, 2.6, 2.6]);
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
        emissive_mat("neon", [0.05, 0.05, 0.05, 1.0], [1.35, 1.35, 1.35]),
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
        [1.35, 1.35, 1.35],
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
        emissive_mat("neon", [0.05, 0.05, 0.05, 1.0], [1.35, 1.35, 1.35]),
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

/// Storefront module (14 m): recessed entry with glass doors,
/// display windows with soft interior glow behind mullions,
/// columns, striped awning with valance, protruding sign box
/// with original text, plinth + step, sidewalk spill pool.
fn storefront_glb() -> Vec<u8> {
    let mut b = Builder::default();
    // Shell + plinth + columns.
    b.box_part(0, [0.0, 2.35, -0.42], [14.0, 4.7, 0.55]);
    b.box_part(0, [0.0, 0.28, 0.02], [14.2, 0.56, 0.5]);
    for x in [-6.8f32, -2.3, 2.3, 6.8] {
        b.box_part(0, [x, 2.1, 0.02], [0.55, 4.2, 0.42]);
        b.box_part(0, [x, 4.02, 0.05], [0.8, 0.3, 0.5]);
    }
    // Interior glow panes (two display windows; entry centre).
    b.plane_z(1, [-4.55, 2.0, -0.10], 3.9, 3.0);
    b.plane_z(1, [4.55, 2.0, -0.10], 3.9, 3.0);
    // Mullions over the display glass.
    for cx in [-4.55f32, 4.55] {
        for i in 0..4 {
            b.box_part(
                0,
                [cx - 1.95 + i as f32 * 1.3, 2.0, -0.04],
                [0.11, 3.05, 0.09],
            );
        }
        b.box_part(0, [cx, 3.52, -0.04], [4.0, 0.12, 0.09]);
        b.box_part(0, [cx, 0.52, -0.04], [4.0, 0.12, 0.09]);
    }
    // Recessed entry: dark reveal, glass double doors, canopy,
    // step, transom glow.
    b.box_part(4, [0.0, 2.0, -0.30], [3.4, 4.0, 0.3]);
    b.plane_z(1, [0.0, 3.62, -0.13], 3.0, 0.55);
    for dx in [-0.78f32, 0.78] {
        b.box_part(0, [dx, 1.62, -0.16], [1.45, 3.1, 0.08]);
        b.plane_z(1, [dx, 1.95, -0.11], 1.15, 2.2);
        b.box_part(
            0,
            [dx + if dx < 0.0 { 0.55 } else { -0.55 }, 1.55, -0.08],
            [0.07, 0.9, 0.07],
        );
    }
    b.box_part(0, [0.0, 3.32, 0.75], [3.8, 0.14, 1.9]);
    b.box_part(0, [0.0, 0.09, 0.55], [3.4, 0.18, 1.3]);
    // Striped awnings over display windows + valances.
    for cx in [-4.55f32, 4.55] {
        b.box_rot(2, [cx, 3.85, 0.85], [4.3, 0.09, 1.9], [0.42, 0.0, 0.0]);
        b.box_part(2, [cx, 3.42, 1.68], [4.3, 0.44, 0.07]);
    }
    // Protruding sign box.
    b.box_part(0, [0.0, 4.62, 0.22], [9.8, 1.05, 0.45]);
    b.plane_z(3, [0.0, 4.62, 0.46], 9.5, 0.92);
    // Sidewalk spill pool.
    b.quad_uv(
        5,
        [
            [-6.8, 0.17, 4.1],
            [6.8, 0.17, 4.1],
            [6.8, 0.17, 0.3],
            [-6.8, 0.17, 0.3],
        ],
        [0.0, 1.0, 0.0],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    );
    let mut interior = emissive_mat(
        "storefront-interior",
        [0.2, 0.16, 0.1, 1.0],
        [1.35, 1.35, 1.35],
    );
    interior.emissive_png_texture = Some(storefront_texture());
    let mut awning = mat("awning", [1.0, 1.0, 1.0, 1.0], 0.0, 0.85);
    awning.png_texture = Some(awning_texture([158, 52, 74]));
    let mut sign = emissive_mat("sign", [0.05, 0.05, 0.06, 1.0], [3.0, 3.0, 3.0]);
    sign.emissive_png_texture = Some(sign_texture("OPEN LATE", [255, 196, 64]));
    let mut spill = emissive_mat("spill", [1.0, 0.82, 0.58, 1.0], [0.85, 0.62, 0.36]);
    spill.png_texture = Some(spill_texture());
    spill.emissive_png_texture = Some(spill_texture());
    spill.alpha_mode = crate::mesh::AlphaMode::Blend;
    spill.double_sided = true;
    let materials = vec![
        mat("storefront-frame", [0.13, 0.15, 0.19, 1.0], 0.5, 0.6),
        interior,
        awning,
        sign,
        mat("entry-recess", [0.05, 0.05, 0.07, 1.0], 0.1, 0.9),
        spill,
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
    let mut glass = mat("shelter-glass", [0.55, 0.68, 0.85, 0.38], 0.9, 0.05);
    glass.alpha_mode = crate::mesh::AlphaMode::Blend;
    glass.double_sided = true;
    let mut ad = emissive_mat("ad-panel", [0.06, 0.08, 0.12, 1.0], [2.4, 2.4, 2.4]);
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
    let mut glow = emissive_mat("neon", [1.0, 0.94, 0.82, 0.20], [1.0, 0.93, 0.78]);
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
    let mut sky = emissive_mat("skyline", [0.05, 0.06, 0.10, 1.0], [1.1, 1.1, 1.15]);
    sky.png_texture = Some(skyline_texture());
    sky.emissive_png_texture = Some(skyline_texture());
    sky.alpha_mode = crate::mesh::AlphaMode::Mask;
    sky.double_sided = true;
    b.finish("skyline", vec![sky])
}

/// Every Underground model: (file name, GLB bytes). The example
/// writes them; tests load them through the real glTF pipeline.
pub fn underground_models() -> Vec<(&'static str, Vec<u8>)> {
    // Cached: procedural generation (24 facade PBR sets) is
    // the expensive part; callers get a byte clone.
    static CACHE: std::sync::OnceLock<Vec<(&'static str, Vec<u8>)>> = std::sync::OnceLock::new();
    CACHE.get_or_init(underground_models_uncached).clone()
}

fn underground_models_uncached() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        // Cars/wheels: hero (existing names) + traffic lod1 +
        // far lod2. The game picks by distance; hero is the
        // player/garage car, lod1 traffic, lod2 distant.
        ("car-hatch.glb", car_glb(0, 0)),
        ("car-coupe.glb", car_glb(1, 0)),
        ("car-sedan.glb", car_glb(2, 0)),
        ("car-suv.glb", car_glb(3, 0)),
        ("car-accord.glb", accord_glb(0)),
        ("car-hatch-lod1.glb", car_glb(0, 1)),
        ("car-coupe-lod1.glb", car_glb(1, 1)),
        ("car-sedan-lod1.glb", car_glb(2, 1)),
        ("car-suv-lod1.glb", car_glb(3, 1)),
        ("car-accord-lod1.glb", accord_glb(1)),
        ("car-hatch-lod2.glb", car_glb(0, 2)),
        ("car-coupe-lod2.glb", car_glb(1, 2)),
        ("car-sedan-lod2.glb", car_glb(2, 2)),
        ("car-suv-lod2.glb", car_glb(3, 2)),
        ("car-accord-lod2.glb", accord_glb(2)),
        ("wheel-0.glb", wheel_glb(0, 0)),
        ("wheel-1.glb", wheel_glb(1, 0)),
        ("wheel-2.glb", wheel_glb(2, 0)),
        ("wheel-3.glb", wheel_glb(3, 0)),
        ("wheel-4.glb", accord_wheel_glb(0)),
        ("wheel-0-lod1.glb", wheel_glb(0, 1)),
        ("wheel-1-lod1.glb", wheel_glb(1, 1)),
        ("wheel-2-lod1.glb", wheel_glb(2, 1)),
        ("wheel-3-lod1.glb", wheel_glb(3, 1)),
        ("wheel-4-lod1.glb", accord_wheel_glb(1)),
        ("wheel-0-lod2.glb", wheel_glb(0, 2)),
        ("wheel-1-lod2.glb", wheel_glb(1, 2)),
        ("wheel-2-lod2.glb", wheel_glb(2, 2)),
        ("wheel-3-lod2.glb", wheel_glb(3, 2)),
        ("wheel-4-lod2.glb", accord_wheel_glb(2)),
        ("spoiler-0.glb", spoiler_glb(0)),
        ("spoiler-1.glb", spoiler_glb(1)),
        ("building-0-0.glb", building_glb(0, 0)),
        ("building-0-1.glb", building_glb(0, 1)),
        ("building-0-2.glb", building_glb(0, 2)),
        ("building-0-3.glb", building_glb(0, 3)),
        ("building-1-0.glb", building_glb(1, 0)),
        ("building-1-1.glb", building_glb(1, 1)),
        ("building-1-2.glb", building_glb(1, 2)),
        ("building-1-3.glb", building_glb(1, 3)),
        ("building-2-0.glb", building_glb(2, 0)),
        ("building-2-1.glb", building_glb(2, 1)),
        ("building-2-2.glb", building_glb(2, 2)),
        ("building-2-3.glb", building_glb(2, 3)),
        ("building-3-0.glb", building_glb(3, 0)),
        ("building-3-1.glb", building_glb(3, 1)),
        ("building-3-2.glb", building_glb(3, 2)),
        ("building-3-3.glb", building_glb(3, 3)),
        ("building-4-0.glb", building_glb(4, 0)),
        ("building-4-1.glb", building_glb(4, 1)),
        ("building-4-2.glb", building_glb(4, 2)),
        ("building-4-3.glb", building_glb(4, 3)),
        ("building-5-0.glb", building_glb(5, 0)),
        ("building-5-1.glb", building_glb(5, 1)),
        ("building-5-2.glb", building_glb(5, 2)),
        ("building-5-3.glb", building_glb(5, 3)),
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
        ("sign-4.glb", sign_glb(4)),
        ("sign-5.glb", sign_glb(5)),
        ("sign-6.glb", sign_glb(6)),
        ("sign-7.glb", sign_glb(7)),
        ("sign-8.glb", sign_glb(8)),
        ("sign-9.glb", sign_glb(9)),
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
        assert_eq!(
            models.len(),
            88,
            "82 models + 6 new sign variants (v0.27.0, sign-4..9)"
        );
        // Sign variants: exactly SIGN_VARIANTS, all present.
        let signs = models
            .iter()
            .filter(|(n, _)| n.starts_with("sign-"))
            .count();
        assert_eq!(signs, SIGN_VARIANTS as usize, "sign variant count");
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
        for name in ["car-hatch.glb", "car-coupe.glb", "car-sedan.glb", "car-accord.glb"] {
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
            .find(|(n, _)| *n == "building-0-2.glb")
            .unwrap()
            .1;
        let text = String::from_utf8_lossy(&bytes);
        for marker in [
            "facade-0-2.png",
            "facade-0-2-lit.png",
            "facade-0-2-normal.png",
            "facade-0-2-mr.png",
        ] {
            assert!(text.contains(marker), "facade embeds {marker}");
        }
        let model = crate::gltf::load_model_embedded("building-0-2.glb", &bytes).unwrap();
        let facade = model
            .meshes
            .iter()
            .find(|m| m.material_name == "facade")
            .expect("facade mesh");
        assert!((1.0..1.25).contains(&facade.emissive[0]), "wave6: window factor under bloom knee {}", facade.emissive[0]);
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
            // Wave 6 blow-out regression: near-white emissive
            // texels (all channels > 240) must be ~none; lit
            // windows keep colour instead of clipping.
            let blown = emissive
                .rgba
                .chunks_exact(4)
                .filter(|p| p[0] > 240 && p[1] > 240 && p[2] > 240)
                .count();
            assert!(blown < total / 200, "blown window texels {blown}/{total}");
        }
        // v0.27.0: signage emissive sits well above the 1.25
        // bloom threshold so signs actually bloom.
        for (name, min) in [
            ("sign-0.glb", 3.2f32),
            ("sign-9.glb", 3.2),
            ("billboard.glb", 2.6),
            ("storefront.glb", 3.0),
        ] {
            let bytes = underground_models()
                .into_iter()
                .find(|(n, _)| *n == name)
                .unwrap()
                .1;
            let model = crate::gltf::load_model_embedded(name, &bytes).unwrap();
            let peak = model
                .meshes
                .iter()
                .map(|m| m.emissive[0])
                .fold(0.0f32, f32::max);
            assert!(peak >= min, "{name} sign emissive {peak} >= {min}");
        }
    }

    #[test]
    fn real_name_business_and_guide_signs_render_text() {
        // OSM names with punctuation/lowercase must produce lit
        // glyph texels, not a blank cabinet (Dunkin', Barnes &
        // Noble are real downtown Hartford POIs).
        for name in ["Dunkin'", "Barnes & Noble", "M&M Bistro", "Bin 228"] {
            let bytes = business_sign_glb(name, BUSINESS_SIGN_COLORS[0]);
            let model =
                crate::gltf::load_model_embedded("business-sign.glb", &bytes).unwrap();
            assert!(model.triangle_count() > 0, "{name} has triangles");
            let (_w, _h, rgba) =
                sign_texture_rgba(&[name], BUSINESS_SIGN_COLORS[0], [5, 5, 9]);
            let lit = rgba
                .chunks_exact(4)
                .filter(|p| p[0] > 200 && p[1] > 60)
                .count();
            assert!(lit > 200, "{name} glyph texels lit: {lit}");
            assert!(
                model.bounds.max[0] - model.bounds.min[0] > 3.5,
                "{name} panel sized to the name"
            );
        }
        // Long names widen the panel instead of squeezing.
        let short = business_sign_glb("Bin 228", BUSINESS_SIGN_COLORS[1]);
        let long = business_sign_glb(
            "Bear's Smokehouse BBQ",
            BUSINESS_SIGN_COLORS[1],
        );
        let w = |b: &Vec<u8>| {
            let m = crate::gltf::load_model_embedded("s.glb", b).unwrap();
            m.bounds.max[0] - m.bounds.min[0]
        };
        assert!(w(&long) > w(&short) + 3.0, "long name, wider panel");
        // Deterministic: same name + colour, identical bytes.
        assert_eq!(long, business_sign_glb("Bear's Smokehouse BBQ", BUSINESS_SIGN_COLORS[1]));

        // Highway guide sign from OSM destination tags.
        let bytes = highway_guide_sign_glb(
            Some("30"),
            Some("I 84 East"),
            &["East Hartford", "Boston"],
        );
        let model =
            crate::gltf::load_model_embedded("highway-guide-sign.glb", &bytes).unwrap();
        assert!(model.triangle_count() > 0);
        assert!(model.bounds.max[1] > 5.0, "guide panel up on posts");
        let (_w, _h, rgba) = sign_texture_rgba(
            &["EXIT 30", "I 84 EAST", "EAST HARTFORD", "BOSTON"],
            [245, 248, 245],
            [8, 74, 44],
        );
        // Green panel background + near-white glyphs.
        let green = rgba
            .chunks_exact(4)
            .filter(|p| p[1] > 50 && p[1] as i32 > p[0] as i32 + 30)
            .count();
        let white = rgba
            .chunks_exact(4)
            .filter(|p| p[0] > 220 && p[1] > 220)
            .count();
        assert!(green > 1000, "green guide panel: {green}");
        assert!(white > 200, "white guide text: {white}");
        // No exit/route still renders destinations honestly.
        let bare = highway_guide_sign_glb(None, None, &["Downtown Hartford"]);
        crate::gltf::load_model_embedded("g.glb", &bare).unwrap();
    }

    #[test]
    fn building_styles_tiers_and_window_states_vary() {
        // Tier selection keeps instance Y-scale near 1 across
        // the whole city height range (the old single model
        // stretched 0.3x..1.9x and smeared every window).
        let mut h = 11.0f32;
        while h <= 68.0 {
            let tier = building_tier_for_height(h);
            let scale = h / building_authored_height(tier);
            assert!(
                (0.70..=1.32).contains(&scale),
                "height {h} tier {tier} scale {scale}"
            );
            h += 0.5;
        }
        // Every style/tier facade map is distinct bytes.
        let mut seen = std::collections::HashSet::new();
        for style in 0..BUILDING_STYLES {
            for tier in 0..4 {
                let (maps, lit) = building_maps(style, tier);
                assert!(seen.insert(maps.base.1), "facade {style}-{tier} unique");
                assert!(seen.insert(lit.1), "lit {style}-{tier} unique");
            }
        }
        // Window states: lit + dark + blinds/curtains + varied
        // colour temperatures on every style; no single-colour
        // uniform grid like the old facade.
        for style in 0..BUILDING_STYLES {
            let st = facade_style(style);
            let states = window_states(style, 2, st.cols, 10);
            let lit = states.iter().filter(|w| w.kind == 1).count();
            let dark = states.iter().filter(|w| w.kind == 0).count();
            let dressed = states
                .iter()
                .filter(|w| w.blind > 0.0 || w.curtain > 0.0)
                .count();
            let temps: std::collections::HashSet<_> = states
                .iter()
                .filter(|w| w.kind == 1)
                .map(|w| w.temp)
                .collect();
            assert!(lit > states.len() / 6, "style {style} lit {lit}");
            assert!(dark > states.len() / 4, "style {style} dark {dark}");
            assert!(
                dressed > states.len() / 5,
                "style {style} dressed {dressed}"
            );
            assert!(temps.len() >= 2, "style {style} temps {}", temps.len());
        }
    }

    #[test]
    fn buildings_carry_depth_geometry_and_storefronts() {
        for (style, tier) in [(0u8, 2usize), (2, 3), (5, 1), (1, 3)] {
            let name = building_model_name(style, tier);
            let bytes = underground_models()
                .into_iter()
                .find(|(n, _)| *n == name)
                .unwrap()
                .1;
            let model = crate::gltf::load_model_embedded(&name, &bytes).unwrap();
            // Depth geometry (cornice, bands, pilasters,
            // awnings, sign box, AC, roof props) is far denser
            // than the old 740-tri slab.
            assert!(
                model.triangle_count() > 1600,
                "{name} tris {}",
                model.triangle_count()
            );
            let size = model.bounds.size();
            let authored = building_authored_height(tier);
            assert!(
                size[1] > authored && size[1] < authored + 8.0,
                "{name} height {} vs authored {authored}",
                size[1]
            );
            assert!(size[0] > 24.0 && size[0] < 27.0, "{name} width {}", size[0]);
            for mat_name in ["facade", "trim", "awning", "sign", "spill"] {
                assert!(
                    model.meshes.iter().any(|m| m.material_name == mat_name),
                    "{name} has {mat_name}"
                );
            }
            let spill = model
                .meshes
                .iter()
                .find(|m| m.material_name == "spill")
                .unwrap();
            assert_eq!(spill.alpha_mode, crate::mesh::AlphaMode::Blend);
        }
        // Storefront module: interior + awning + sign + spill.
        let bytes = underground_models()
            .into_iter()
            .find(|(n, _)| *n == "storefront.glb")
            .unwrap()
            .1;
        let model = crate::gltf::load_model_embedded("storefront.glb", &bytes).unwrap();
        for mat_name in [
            "storefront-interior",
            "awning",
            "sign",
            "spill",
            "entry-recess",
        ] {
            assert!(
                model.meshes.iter().any(|m| m.material_name == mat_name),
                "storefront has {mat_name}"
            );
        }
        assert!(model.triangle_count() > 300, "storefront tris");
    }

    #[test]
    fn car_and_wheel_lods_hit_tri_budgets() {
        // Slice D: hero 8-12k tris, traffic mid ~2.2k, far ~1k,
        // strictly decreasing; wheels likewise. LOD files are
        // separate models the game picks by distance.
        let models = underground_models();
        let tris = |name: &str| {
            let bytes = &models.iter().find(|(n, _)| *n == name).unwrap().1;
            crate::gltf::load_model_embedded(name, bytes)
                .unwrap()
                .triangle_count()
        };
        for style in ["hatch", "coupe", "sedan", "suv", "accord"] {
            let hero = tris(&format!("car-{style}.glb"));
            let mid = tris(&format!("car-{style}-lod1.glb"));
            let far = tris(&format!("car-{style}-lod2.glb"));
            assert!(
                (8_000..=13_000).contains(&hero),
                "car-{style} hero {hero} tris (target 8-12k)"
            );
            assert!(
                (1_500..=3_000).contains(&mid),
                "car-{style} lod1 {mid} tris"
            );
            assert!(far < mid && far <= 1_600, "car-{style} lod2 {far}");
            // Every LOD keeps paint/neon slots + real size.
            for suffix in ["", "-lod1", "-lod2"] {
                let name = format!("car-{style}{suffix}.glb");
                let bytes = &models.iter().find(|(n, _)| *n == name).unwrap().1;
                let model = crate::gltf::load_model_embedded(&name, bytes).unwrap();
                assert!(
                    model.meshes.iter().any(|m| m.paint_slot == 1),
                    "{name} paint"
                );
                assert!(
                    model.meshes.iter().any(|m| m.paint_slot == 2),
                    "{name} neon"
                );
                let size = model.bounds.size();
                assert!(size[2] > 4.2 && size[2] < 4.9, "{name} length {}", size[2]);
            }
        }
        for style in 0..5 {
            let hero = tris(&format!("wheel-{style}.glb"));
            let mid = tris(&format!("wheel-{style}-lod1.glb"));
            let far = tris(&format!("wheel-{style}-lod2.glb"));
            assert!(hero >= 1_600, "wheel-{style} hero {hero}");
            assert!(mid < hero && far < mid, "wheel-{style} {hero}/{mid}/{far}");
            assert!(far <= 700, "wheel-{style} lod2 {far}");
        }
    }

    #[test]
    fn car_silhouettes_are_distinct() {
        // Leap B: coupe lowest, hatch/sedan mid, SUV clearly
        // tallest + widest; all keep the shared wheelbase
        // footprint (length) so traffic/vehicle code is shared.
        let models = underground_models();
        let size = |name: &str| {
            let bytes = &models.iter().find(|(n, _)| *n == name).unwrap().1;
            crate::gltf::load_model_embedded(name, bytes)
                .unwrap()
                .bounds
                .size()
        };
        let (hatch, coupe, sedan, suv) = (
            size("car-hatch.glb"),
            size("car-coupe.glb"),
            size("car-sedan.glb"),
            size("car-suv.glb"),
        );
        assert!(coupe[1] < hatch[1] - 0.05, "coupe lowest {coupe:?} vs {hatch:?}");
        assert!(sedan[1] > hatch[1], "sedan taller than hatch");
        assert!(suv[1] > sedan[1] + 0.25, "suv tallest {suv:?}");
        assert!(suv[0] > sedan[0], "suv widest {suv:?} vs {sedan:?}");
        for (name, sz) in [("hatch", hatch), ("coupe", coupe), ("sedan", sedan), ("suv", suv)] {
            assert!(sz[2] > 4.2 && sz[2] < 4.9, "{name} length {}", sz[2]);
        }
        // Spoiler wing is segmented geometry now, not two slabs.
        let bytes = &models.iter().find(|(n, _)| *n == "spoiler-0.glb").unwrap().1;
        let wing = crate::gltf::load_model_embedded("spoiler-0.glb", bytes).unwrap();
        assert!(wing.triangle_count() > 250, "wing tris {}", wing.triangle_count());
        assert!(wing.bounds.size()[0] > 1.8, "wing span {}", wing.bounds.size()[0]);
    }

    #[test]
    fn accord_matches_2013_exl_dimensions_and_cues() {
        // Kevon 2026-12-30: main car = 2013 Accord EX-L sedan.
        // Bounds carry the real length/height; width includes
        // mirrors (the 1.849 m spec width is body-only, authored
        // as the 0.9245 m max station half width).
        let models = underground_models();
        let load = |name: &str| {
            let bytes = &models.iter().find(|(n, _)| *n == name).unwrap().1;
            crate::gltf::load_model_embedded(name, bytes).unwrap()
        };
        for name in ["car-accord.glb", "car-accord-lod1.glb", "car-accord-lod2.glb"] {
            let model = load(name);
            let size = model.bounds.size();
            assert!(
                (size[2] - ACCORD_LENGTH_M).abs() < 0.02,
                "{name} length {} vs {ACCORD_LENGTH_M}",
                size[2]
            );
            assert!(
                (model.bounds.max[1] - ACCORD_HEIGHT_M).abs() < 0.01,
                "{name} height {} vs {ACCORD_HEIGHT_M}",
                model.bounds.max[1]
            );
            assert!(
                size[0] > ACCORD_WIDTH_M && size[0] < 2.16,
                "{name} width incl mirrors {}",
                size[0]
            );
            assert!(model.bounds.min[1] > -0.01, "{name} sits on ground");
            // Nose +Z on the real overhang split: front bumper
            // 0.950 m ahead of the front axle, tail 1.136 m
            // behind the rear axle (2.776 m wheelbase).
            assert!(
                (model.bounds.max[2] - (ACCORD_FRONT_AXLE_Z + 0.950)).abs() < 0.02,
                "{name} nose {}",
                model.bounds.max[2]
            );
            assert!(
                (model.bounds.min[2] - (ACCORD_REAR_AXLE_Z - 1.136)).abs() < 0.02,
                "{name} tail {}",
                model.bounds.min[2]
            );
            for mat_name in ["paint", "neon", "glass", "chrome", "leather", "amber"] {
                assert!(
                    model.meshes.iter().any(|m| m.material_name == mat_name),
                    "{name} has {mat_name}"
                );
            }
        }
        assert_eq!(ACCORD_WHEELBASE_M, 2.776);
        assert!(
            (ACCORD_STATIONS
                .iter()
                .map(|s| s[1])
                .fold(0.0f32, f32::max)
                * 2.0
                - ACCORD_WIDTH_M)
                .abs()
                < 0.001
        );
        // EX-L wheel: P215/55R17 tire, 17-inch rim, brake disc.
        for name in ["wheel-4.glb", "wheel-4-lod1.glb", "wheel-4-lod2.glb"] {
            let model = load(name);
            let size = model.bounds.size();
            assert!(
                (size[1] - ACCORD_TIRE_OD_M).abs() < 0.02,
                "{name} tire OD {} vs {ACCORD_TIRE_OD_M}",
                size[1]
            );
            assert!(
                (size[0] - 0.215).abs() < 0.03,
                "{name} tire width {}",
                size[0]
            );
            assert!(
                model.meshes.iter().any(|m| m.material_name == "alloy"),
                "{name} alloy spokes"
            );
        }
        let wheel = load("wheel-4.glb");
        assert!(
            wheel.meshes.iter().any(|m| m.material_name == "brake"),
            "wheel-4 brake disc"
        );
    }

    #[test]
    fn wheels_are_annuli_not_black_discs() {
        // 2026-12-30 GF65/assessment: capped cylinders made
        // every wheel an opaque black disc — the tire sidewall
        // cap sat in front of the spokes, the rim-barrel cap in
        // front of the brake. Tire/rim/brake are annuli now:
        // no sidewall/barrel/brake vertex may sit near the axis
        // (a disc cap fan has centre vertices), and spoke-face
        // geometry must exist outboard at spoke radii.
        let models = underground_models();
        for style in 0..5 {
            for suffix in ["", "-lod1", "-lod2"] {
                let name = format!("wheel-{style}{suffix}.glb");
                let bytes = &models.iter().find(|(n, _)| *n == name).unwrap().1;
                let model = crate::gltf::load_model_embedded(&name, bytes).unwrap();
                let radius = |v: &MeshVertex| (v.pos[1] * v.pos[1] + v.pos[2] * v.pos[2]).sqrt();
                for (mat_name, min_r) in [("sidewall", 0.20f32), ("barrel", 0.14), ("brake", 0.05)] {
                    for mesh in model.meshes.iter().filter(|m| m.material_name == mat_name) {
                        for v in &mesh.vertices {
                            assert!(
                                radius(v) >= min_r,
                                "{name} {mat_name} vertex at r={:.3} — disc cap covering spokes",
                                radius(v)
                            );
                        }
                    }
                }
                // Spoke face: alloy/paint/chrome vertices at
                // spoke radii on an outboard face.
                let face_verts = model
                    .meshes
                    .iter()
                    .filter(|m| ["alloy", "paint", "chrome"].contains(&m.material_name.as_str()))
                    .flat_map(|m| m.vertices.iter())
                    .filter(|v| {
                        let r = radius(v);
                        (0.09..=0.21).contains(&r) && v.pos[0].abs() > 0.085
                    })
                    .count();
                assert!(face_verts > 20, "{name} spoke face verts {face_verts}");
            }
        }
    }

    #[test]
    fn bayview_roughness_is_dry_bake_with_puddle_mask() {
        // Slice D spec: dry asphalt ~0.85, pavement ~0.90,
        // plaza ~0.80 baked in MR G; puddle mask ~0.05. The
        // shader lerps dry->wet by wetness (slice A), so a
        // wet-looking mean here would double-darken.
        let models = underground_models();
        for (file, material, dry_lo) in [
            ("road.glb", "road", 0.78f32),
            ("intersection.glb", "intersection", 0.78),
            ("block-base.glb", "sidewalk", 0.82),
            ("plaza.glb", "plaza", 0.72),
        ] {
            let bytes = &models.iter().find(|(n, _)| *n == file).unwrap().1;
            let model = crate::gltf::load_model_embedded(file, bytes).unwrap();
            let mesh = model
                .meshes
                .iter()
                .find(|m| m.material_name == material)
                .unwrap_or_else(|| panic!("{file} {material} mesh"));
            // Map presence is in the GLB bytes regardless of
            // build features; decoded-value asserts below run
            // when the texture decoder is compiled in (CI's
            // wgpu test run), like pbr_maps_ride_the_glb.
            let text = String::from_utf8_lossy(bytes);
            assert!(text.contains("-mr.png"), "{file} embeds MR map");
            assert!(text.contains("-normal.png"), "{file} embeds normal");
            if !cfg!(feature = "textures") {
                continue;
            }
            let mr = mesh
                .metallic_roughness_texture
                .as_ref()
                .unwrap_or_else(|| panic!("{file} MR map decoded"));
            assert!(mesh.normal_texture.is_some(), "{file} normal map");
            assert!(mesh.texture.is_some(), "{file} albedo map");
            let rough: Vec<f32> = mr
                .rgba
                .chunks_exact(4)
                .map(|p| p[1] as f32 / 255.0)
                .collect();
            let mean = rough.iter().sum::<f32>() / rough.len() as f32;
            let max = rough.iter().cloned().fold(0.0f32, f32::max);
            // Dry value is the upper quartile (puddles/paint/
            // oil legitimately drag the mean down).
            let mut sorted = rough.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p75 = sorted[sorted.len() * 3 / 4];
            let puddle = rough.iter().filter(|r| **r < 0.12).count();
            assert!(
                p75 > dry_lo,
                "{file} dry p75 roughness {p75:.3} (mean {mean:.3})"
            );
            assert!(max > 0.78, "{file} dry max roughness {max:.3}");
            assert!(
                puddle > rough.len() / 100 && puddle < rough.len() / 3,
                "{file} puddle mask {puddle}/{}",
                rough.len()
            );
            // Metallic stays 0 on ground surfaces.
            assert!(
                mr.rgba.chunks_exact(4).all(|p| p[2] < 16),
                "{file} non-metallic"
            );
        }
    }
}
