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

// ---------------------------------------------------------------------
// Rigged Runner character (engine completion)
// ---------------------------------------------------------------------
//
// A real skinned glTF character authored in-repo: box body
// parts rigidly weighted to a 13-joint skeleton (hips, spine,
// chest, head, shoulders/elbows, hips/knees/ankles), run /
// idle / jump / slide clips, and a "squash" morph target.
// examples/gen_runner.rs writes assets/runner.glb; the Runner
// bundle ships it and sevyn-gamed skins it per frame — the
// animation pipeline exercised in gameplay, not fixture-only.
// Facing -Z (direction of travel), height ~1.64 = PLAYER_H.

use crate::anim::{AnimationClip, Channel, ChannelPath, Interpolation, Sampler, Skin};
use crate::gltf::{GlbMaterial, GlbMesh, GlbNode, GlbPrim, GlbScene};
use crate::mesh::{mat_inverse, MorphTarget};

// Joint indices in the skin.
pub const JOINT_HIPS: usize = 0;
pub const JOINT_SPINE: usize = 1;
pub const JOINT_CHEST: usize = 2;
pub const JOINT_HEAD: usize = 3;
pub const JOINT_SHOULDER_L: usize = 4;
pub const JOINT_ELBOW_L: usize = 5;
pub const JOINT_SHOULDER_R: usize = 6;
pub const JOINT_ELBOW_R: usize = 7;
pub const JOINT_HIP_L: usize = 8;
pub const JOINT_KNEE_L: usize = 9;
pub const JOINT_ANKLE_L: usize = 10;
pub const JOINT_HIP_R: usize = 11;
pub const JOINT_KNEE_R: usize = 12;
pub const JOINT_ANKLE_R: usize = 13;

// Node indices: 0 = mesh node, 1.. = joints in skin order.
const NODE_MESH: usize = 0;
fn joint_node(joint: usize) -> usize {
    joint + 1
}

struct PartBuilder {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}

impl PartBuilder {
    fn new() -> Self {
        PartBuilder {
            vertices: Vec::new(),
            indices: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
        }
    }
    /// Axis-aligned box in bind/model space, rigidly weighted
    /// to one joint. Slight bevel illusion via per-face normals
    /// (flat shading) — crisp low-poly character.
    fn box_part(&mut self, center: [f32; 3], size: [f32; 3], joint: usize) {
        let h = [size[0] / 2.0, size[1] / 2.0, size[2] / 2.0];
        // (normal, four corners) per face, CCW from outside.
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [0.0, 0.0, -1.0],
                [
                    [-1.0, -1.0, -1.0],
                    [1.0, -1.0, -1.0],
                    [1.0, 1.0, -1.0],
                    [-1.0, 1.0, -1.0],
                ],
            ),
            (
                [0.0, 0.0, 1.0],
                [
                    [1.0, -1.0, 1.0],
                    [-1.0, -1.0, 1.0],
                    [-1.0, 1.0, 1.0],
                    [1.0, 1.0, 1.0],
                ],
            ),
            (
                [-1.0, 0.0, 0.0],
                [
                    [-1.0, -1.0, 1.0],
                    [-1.0, -1.0, -1.0],
                    [-1.0, 1.0, -1.0],
                    [-1.0, 1.0, 1.0],
                ],
            ),
            (
                [1.0, 0.0, 0.0],
                [
                    [1.0, -1.0, -1.0],
                    [1.0, -1.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [1.0, 1.0, -1.0],
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [
                    [-1.0, 1.0, -1.0],
                    [1.0, 1.0, -1.0],
                    [1.0, 1.0, 1.0],
                    [-1.0, 1.0, 1.0],
                ],
            ),
            (
                [0.0, -1.0, 0.0],
                [
                    [-1.0, -1.0, 1.0],
                    [1.0, -1.0, 1.0],
                    [1.0, -1.0, -1.0],
                    [-1.0, -1.0, -1.0],
                ],
            ),
        ];
        for (normal, corners) in faces {
            let base = self.vertices.len() as u32;
            for (ci, corner) in corners.iter().enumerate() {
                self.vertices.push(MeshVertex {
                    pos: [
                        center[0] + corner[0] * h[0],
                        center[1] + corner[1] * h[1],
                        center[2] + corner[2] * h[2],
                    ],
                    normal,
                    uv: [(ci % 2) as f32, (ci / 2) as f32],
                });
                self.joints.push([joint as u16, 0, 0, 0]);
                self.weights.push([1.0, 0.0, 0.0, 0.0]);
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    fn prim(self, material: usize, morph: bool) -> GlbPrim {
        let morph_targets = if morph {
            // "squash": compress toward the ground, widen X/Z —
            // landing squash driven by gameplay morph weight.
            let pos_deltas = self
                .vertices
                .iter()
                .map(|v| [v.pos[0] * 0.25, -v.pos[1] * 0.35, v.pos[2] * 0.25])
                .collect();
            vec![MorphTarget {
                name: "squash".to_string(),
                pos_deltas,
                normal_deltas: Vec::new(),
            }]
        } else {
            Vec::new()
        };
        GlbPrim {
            vertices: self.vertices,
            indices: self.indices,
            material: Some(material),
            joints: self.joints,
            joint_weights: self.weights,
            morph_targets,
        }
    }
}

fn quat_axis(axis: [f32; 3], radians: f32) -> [f32; 4] {
    let half = radians / 2.0;
    let s = half.sin();
    [axis[0] * s, axis[1] * s, axis[2] * s, half.cos()]
}

fn rot_channel(
    channels: &mut Vec<Channel>,
    samplers: &mut Vec<Sampler>,
    joint: usize,
    keys: &[(f32, [f32; 4])],
) {
    channels.push(Channel {
        node: joint_node(joint),
        path: ChannelPath::Rotation,
        sampler: samplers.len(),
    });
    samplers.push(Sampler {
        times: keys.iter().map(|k| k.0).collect(),
        values: keys.iter().flat_map(|k| k.1).collect(),
        interpolation: Interpolation::Linear,
    });
}

fn swing(
    joint: usize,
    phase: f32,
    amplitude: f32,
    duration: f32,
    channels: &mut Vec<Channel>,
    samplers: &mut Vec<Sampler>,
) {
    // Sinusoidal X-axis swing sampled at 9 keys per cycle.
    let keys: Vec<(f32, [f32; 4])> = (0..=8)
        .map(|i| {
            let f = i as f32 / 8.0;
            let angle = (f * std::f32::consts::TAU + phase).sin() * amplitude;
            (f * duration, quat_axis([1.0, 0.0, 0.0], angle))
        })
        .collect();
    rot_channel(channels, samplers, joint, &keys);
}

/// The complete runner.glb bytes (rigged, animated, morph).
pub fn runner_glb() -> Vec<u8> {
    // Bind-pose joint positions (model space, facing -Z).
    // (name, parent joint or None, local translation)
    let joint_defs: [(&str, Option<usize>, [f32; 3]); 14] = [
        ("hips", None, [0.0, 0.92, 0.0]),
        ("spine", Some(JOINT_HIPS), [0.0, 0.16, 0.0]),
        ("chest", Some(JOINT_SPINE), [0.0, 0.18, 0.0]),
        ("head", Some(JOINT_CHEST), [0.0, 0.24, 0.0]),
        ("shoulderL", Some(JOINT_CHEST), [0.24, 0.14, 0.0]),
        ("elbowL", Some(JOINT_SHOULDER_L), [0.04, -0.28, 0.0]),
        ("shoulderR", Some(JOINT_CHEST), [-0.24, 0.14, 0.0]),
        ("elbowR", Some(JOINT_SHOULDER_R), [-0.04, -0.28, 0.0]),
        ("hipL", Some(JOINT_HIPS), [0.11, -0.04, 0.0]),
        ("kneeL", Some(JOINT_HIP_L), [0.0, -0.42, 0.0]),
        ("ankleL", Some(JOINT_KNEE_L), [0.0, -0.42, 0.0]),
        ("hipR", Some(JOINT_HIPS), [-0.11, -0.04, 0.0]),
        ("kneeR", Some(JOINT_HIP_R), [0.0, -0.42, 0.0]),
        ("ankleR", Some(JOINT_KNEE_R), [0.0, -0.42, 0.0]),
    ];
    // World bind positions + inverse bind matrices.
    let mut world_pos: Vec<[f32; 3]> = Vec::new();
    for (_, parent, local) in &joint_defs {
        let base = parent.map(|p| world_pos[p]).unwrap_or([0.0, 0.0, 0.0]);
        world_pos.push([base[0] + local[0], base[1] + local[1], base[2] + local[2]]);
    }
    let inverse_bind: Vec<crate::mesh::Mat4> = world_pos
        .iter()
        .map(|p| mat_inverse(&crate::mesh::mat_translation(*p)))
        .collect();

    // Body parts by material: 0 kit (jersey), 1 skin, 2 shorts/shoes, 3 hair/cap.
    let mut kit = PartBuilder::new();
    kit.box_part([0.0, 1.16, 0.0], [0.44, 0.52, 0.26], JOINT_CHEST); // torso
    kit.box_part([0.29, 1.24, 0.0], [0.15, 0.30, 0.17], JOINT_SHOULDER_L); // upper arms (sleeves)
    kit.box_part([-0.29, 1.24, 0.0], [0.15, 0.30, 0.17], JOINT_SHOULDER_R);
    let mut skin_parts = PartBuilder::new();
    skin_parts.box_part([0.0, 1.56, 0.0], [0.27, 0.30, 0.27], JOINT_HEAD); // head
    skin_parts.box_part([0.33, 0.94, 0.0], [0.12, 0.30, 0.13], JOINT_ELBOW_L); // forearms
    skin_parts.box_part([-0.33, 0.94, 0.0], [0.12, 0.30, 0.13], JOINT_ELBOW_R);
    skin_parts.box_part([0.11, 0.25, 0.0], [0.15, 0.40, 0.16], JOINT_KNEE_L); // shins
    skin_parts.box_part([-0.11, 0.25, 0.0], [0.15, 0.40, 0.16], JOINT_KNEE_R);
    let mut dark = PartBuilder::new();
    dark.box_part([0.0, 0.88, 0.0], [0.42, 0.24, 0.27], JOINT_HIPS); // shorts
    dark.box_part([0.11, 0.66, 0.0], [0.17, 0.42, 0.19], JOINT_HIP_L); // thighs
    dark.box_part([-0.11, 0.66, 0.0], [0.17, 0.42, 0.19], JOINT_HIP_R);
    dark.box_part([0.11, 0.045, -0.05], [0.16, 0.09, 0.30], JOINT_ANKLE_L); // shoes
    dark.box_part([-0.11, 0.045, -0.05], [0.16, 0.09, 0.30], JOINT_ANKLE_R);
    let mut cap = PartBuilder::new();
    cap.box_part([0.0, 1.73, 0.01], [0.30, 0.10, 0.30], JOINT_HEAD); // cap
    cap.box_part([0.0, 1.68, -0.20], [0.28, 0.04, 0.16], JOINT_HEAD); // brim (front -Z)

    let materials = vec![
        GlbMaterial {
            name: "kit".into(),
            base_color: [0.15, 0.39, 0.92, 1.0],
            metallic: 0.0,
            roughness: 0.55,
            ..Default::default()
        },
        GlbMaterial {
            name: "skin".into(),
            base_color: [0.62, 0.42, 0.30, 1.0],
            metallic: 0.0,
            roughness: 0.7,
            ..Default::default()
        },
        GlbMaterial {
            name: "shorts-shoes".into(),
            base_color: [0.10, 0.11, 0.16, 1.0],
            metallic: 0.1,
            roughness: 0.45,
            ..Default::default()
        },
        GlbMaterial {
            name: "cap".into(),
            base_color: [0.96, 0.62, 0.04, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.05, 0.02, 0.0],
            ..Default::default()
        },
    ];

    // Nodes: mesh node + joint nodes.
    let mut nodes: Vec<GlbNode> = vec![GlbNode {
        name: "runner".into(),
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
        mesh: Some(0),
        skin: Some(0),
        weights: vec![0.0],
        ..Default::default()
    }];
    for (i, (name, _, local)) in joint_defs.iter().enumerate() {
        let children: Vec<usize> = joint_defs
            .iter()
            .enumerate()
            .filter(|(_, (_, parent, _))| *parent == Some(i))
            .map(|(child, _)| joint_node(child))
            .collect();
        nodes.push(GlbNode {
            name: name.to_string(),
            translation: *local,
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            children,
            ..Default::default()
        });
    }

    // --- Clips ---
    let pi = std::f32::consts::PI;
    // Run: 0.6s cycle, legs/arms counter-swing, hips bob+lean.
    let (mut ch, mut sa) = (Vec::new(), Vec::new());
    swing(JOINT_HIP_L, 0.0, 0.85, 0.6, &mut ch, &mut sa);
    swing(JOINT_HIP_R, pi, 0.85, 0.6, &mut ch, &mut sa);
    swing(JOINT_SHOULDER_L, pi, 0.75, 0.6, &mut ch, &mut sa);
    swing(JOINT_SHOULDER_R, 0.0, 0.75, 0.6, &mut ch, &mut sa);
    // Knees bend most while the leg swings forward.
    for (joint, phase) in [(JOINT_KNEE_L, 0.0f32), (JOINT_KNEE_R, pi)] {
        let keys: Vec<(f32, [f32; 4])> = (0..=8)
            .map(|i| {
                let f = i as f32 / 8.0;
                let bend = ((f * std::f32::consts::TAU + phase).sin() * 0.5 + 0.5) * 1.15 + 0.12;
                (f * 0.6, quat_axis([1.0, 0.0, 0.0], bend))
            })
            .collect();
        rot_channel(&mut ch, &mut sa, joint, &keys);
    }
    for joint in [JOINT_ELBOW_L, JOINT_ELBOW_R] {
        rot_channel(
            &mut ch,
            &mut sa,
            joint,
            &[
                (0.0, quat_axis([1.0, 0.0, 0.0], -1.05)),
                (0.6, quat_axis([1.0, 0.0, 0.0], -1.05)),
            ],
        );
    }
    // Hips bob (translation) + forward lean (chest).
    ch.push(Channel {
        node: joint_node(JOINT_HIPS),
        path: ChannelPath::Translation,
        sampler: sa.len(),
    });
    sa.push(Sampler {
        times: vec![0.0, 0.15, 0.3, 0.45, 0.6],
        values: vec![
            0.0, 0.92, 0.0, 0.0, 0.98, 0.0, 0.0, 0.92, 0.0, 0.0, 0.98, 0.0, 0.0, 0.92, 0.0,
        ],
        interpolation: Interpolation::Linear,
    });
    rot_channel(
        &mut ch,
        &mut sa,
        JOINT_CHEST,
        &[
            (0.0, quat_axis([1.0, 0.0, 0.0], -0.16)),
            (0.6, quat_axis([1.0, 0.0, 0.0], -0.16)),
        ],
    );
    let run = AnimationClip::new("run".into(), ch, sa);

    // Idle: breathing chest + slight arm sway, 2s.
    let (mut ch, mut sa) = (Vec::new(), Vec::new());
    swing(JOINT_CHEST, 0.0, 0.035, 2.0, &mut ch, &mut sa);
    swing(JOINT_SHOULDER_L, 0.4, 0.05, 2.0, &mut ch, &mut sa);
    swing(JOINT_SHOULDER_R, 0.4, 0.05, 2.0, &mut ch, &mut sa);
    swing(JOINT_HEAD, 1.2, 0.04, 2.0, &mut ch, &mut sa);
    let idle = AnimationClip::new("idle".into(), ch, sa);

    // Jump: tuck (hips/knees bent, arms up), held pose clip.
    let (mut ch, mut sa) = (Vec::new(), Vec::new());
    for (joint, angle) in [
        (JOINT_HIP_L, -0.9),
        (JOINT_HIP_R, -0.55),
        (JOINT_KNEE_L, 1.5),
        (JOINT_KNEE_R, 1.1),
        (JOINT_SHOULDER_L, -2.4),
        (JOINT_SHOULDER_R, -2.0),
        (JOINT_ELBOW_L, -0.5),
        (JOINT_ELBOW_R, -0.5),
        (JOINT_CHEST, -0.22),
    ] {
        rot_channel(
            &mut ch,
            &mut sa,
            joint,
            &[
                (0.0, quat_axis([1.0, 0.0, 0.0], angle * 0.4)),
                (0.25, quat_axis([1.0, 0.0, 0.0], angle)),
                (0.5, quat_axis([1.0, 0.0, 0.0], angle)),
            ],
        );
    }
    let jump = AnimationClip::new("jump".into(), ch, sa);

    // Slide: lean back, legs forward, hips dropped.
    let (mut ch, mut sa) = (Vec::new(), Vec::new());
    for (joint, angle) in [
        (JOINT_HIPS, 0.85),
        (JOINT_HIP_L, -1.35),
        (JOINT_HIP_R, -1.35),
        (JOINT_KNEE_L, 0.15),
        (JOINT_KNEE_R, 0.15),
        (JOINT_SHOULDER_L, 0.7),
        (JOINT_SHOULDER_R, 0.7),
        (JOINT_CHEST, 0.35),
        (JOINT_HEAD, -0.5),
    ] {
        rot_channel(
            &mut ch,
            &mut sa,
            joint,
            &[
                (0.0, quat_axis([1.0, 0.0, 0.0], angle * 0.3)),
                (0.18, quat_axis([1.0, 0.0, 0.0], angle)),
                (0.6, quat_axis([1.0, 0.0, 0.0], angle)),
            ],
        );
    }
    ch.push(Channel {
        node: joint_node(JOINT_HIPS),
        path: ChannelPath::Translation,
        sampler: sa.len(),
    });
    sa.push(Sampler {
        times: vec![0.0, 0.18, 0.6],
        values: vec![0.0, 0.92, 0.0, 0.0, 0.42, 0.0, 0.0, 0.42, 0.0],
        interpolation: Interpolation::Linear,
    });
    let slide = AnimationClip::new("slide".into(), ch, sa);

    let scene = GlbScene {
        nodes,
        roots: vec![NODE_MESH, joint_node(JOINT_HIPS)],
        meshes: vec![GlbMesh {
            name: "runner-body".into(),
            prims: vec![
                kit.prim(0, true),
                skin_parts.prim(1, true),
                dark.prim(2, true),
                cap.prim(3, true),
            ],
            weights: vec![0.0],
        }],
        materials,
        skins: vec![Skin {
            name: "runner-skin".into(),
            joints: (0..14).map(joint_node).collect(),
            inverse_bind,
            skeleton_root: Some(joint_node(JOINT_HIPS)),
        }],
        animations: vec![run, idle, jump, slide],
    };
    crate::gltf::write_glb_scene(&scene)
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
    fn runner_glb_is_rigged_animated_and_poses() {
        let model = crate::gltf::load_model_embedded("runner.glb", &runner_glb()).unwrap();
        assert_eq!(model.skins.len(), 1);
        assert_eq!(model.skins[0].joints.len(), 14);
        let clips: Vec<&str> = model.animations.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(clips, ["run", "idle", "jump", "slide"]);
        assert!(model.meshes.iter().all(|m| m.is_skinned()));
        assert!(model.meshes.iter().all(|m| m.morph_targets.len() == 1));
        assert!(
            (model.bounds.size()[1] - 1.78).abs() < 0.05,
            "height {:?}",
            model.bounds
        );
        // Pose at two run phases: leg vertices must move.
        let pose_at = |t: f32| {
            let mut mixer = crate::anim::AnimationMixer::new();
            let a = mixer.play(0, 0.0);
            mixer.actions[a].time = t;
            model.posed_meshes(&mixer, None)
        };
        let a = pose_at(0.15);
        let b = pose_at(0.45);
        // Left shoe = dark prim verts 72..96 (shorts+thighs first).
        let foot_z = |meshes: &[crate::mesh::DrawMesh]| {
            meshes[2].vertices[72..96]
                .iter()
                .map(|v| v.pos[2])
                .sum::<f32>()
                / 24.0
        };
        assert!(
            (foot_z(&a) - foot_z(&b)).abs() > 0.2,
            "run cycle moves feet: {} vs {}",
            foot_z(&a),
            foot_z(&b)
        );
        // Morph squash lowers the head.
        let mut mixer = crate::anim::AnimationMixer::new();
        mixer.play(1, 0.0);
        let squashed = model.posed_meshes(&mixer, Some(&[1.0]));
        let top = squashed
            .iter()
            .flat_map(|m| m.vertices.iter())
            .map(|v| v.pos[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(top < 1.25, "squash morph lowers top to {top}");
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
