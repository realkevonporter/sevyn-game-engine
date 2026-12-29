//! FBX/USD import fidelity (engine track D): real parsers
//! for the subsets games actually ship, with a fidelity
//! report that names everything mapped, approximated or
//! dropped — declared loss, never silent dropping, never
//! faked data.
//!
//! Ported and merged from `replacements/sevyn-fbx-import`
//! (binary FBX 7100-7700 with 32/64-bit node headers and
//! zlib-compressed arrays via the embedded DEFLATE decoder,
//! ASCII FBX, USDA text with skinning primvars and
//! timeSamples) and `gameplay-tools-net/src/assets.rs`
//! (feature-outcome reporting). Engine integration:
//! [`ImportedScene::to_draw_meshes`] produces `mesh::DrawMesh`
//! values, and [`compare_to_reference`] diffs an import
//! report against glTF reference counts
//! ([`ReferenceCounts::from_model`]) so a cook can gate on
//! "the FBX/USD import lost triangles vs the glTF export".
//!
//! Hierarchy + blend shapes (v0.14.0): FBX Connections
//! (OO/OP) are reconstructed into [`ImportedNode`] trees
//! with Lcl translation/rotation/scaling, geometry->
//! model attachment, and BlendShape -> BlendShapeChannel
//! -> Shape deformer chains extracted as position/normal
//! deltas against the base mesh; USDA prim trees become
//! the same node shape (xformOp translate/rotate/scale)
//! and BlendShape prims (offsets/normalOffsets/
//! pointIndices) extract likewise. `to_draw_meshes`
//! carries blend shapes as morph targets and the carrying
//! node index.
//!
//! Honest limits, named in every report: no NURBS/patch or
//! subdivision surfaces (base cage imported, scheme named),
//! materials are names only (no shader graph), binary
//! USDC/crate is rejected by name (the crate format needs
//! its spec + a real-file corpus to implement honestly —
//! not faked here), FBX animation channel-to-node binding
//! and USD composition (references/variants) are not
//! reconstructed, transforms are carried on nodes but not
//! baked into points. No Autodesk SDK, no Pixar USD
//! library, no licensed code — parsers written from the
//! format shapes.

use crate::mesh::{AlphaMode, DrawMesh, MeshVertex, Model};

pub const MAX_IMPORT_BYTES: usize = 64 * 1024 * 1024;
/// FBX key-time ticks per second.
pub const FBX_TICKS_PER_SECOND: f64 = 46_186_158_000.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImportOptions {
    /// Scale positions to metres using the file's declared
    /// unit (FBX UnitScaleFactor is centimetres, USDA
    /// metersPerUnit). Off by default: raw units preserved
    /// and the declared scale reported either way.
    pub apply_unit_scale: bool,
    /// Mirror Z and flip triangle winding (left-handed
    /// source into the engine's right-handed space).
    pub flip_z: bool,
}

// ---------------------------------------------------------------- report

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureOutcome {
    Mapped,
    /// Present and imported with a named approximation.
    Approximated,
    /// Present, not imported; reason named.
    Dropped,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FeatureEntry {
    pub feature: String,
    pub count: usize,
    pub outcome: FeatureOutcome,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct FidelityReport {
    pub format: String,
    pub version: Option<u32>,
    pub meshes: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub polygons: usize,
    pub skin_clusters: usize,
    pub skinned_vertex_refs: usize,
    pub joints: usize,
    pub anim_curves: usize,
    pub anim_keys: usize,
    pub anim_tracks: usize,
    pub models: usize,
    pub materials: Vec<String>,
    pub textures: Vec<String>,
    pub up_axis: Option<String>,
    pub unit_scale: Option<f64>,
    pub entries: Vec<FeatureEntry>,
    pub warnings: Vec<String>,
}

impl FidelityReport {
    fn entry(&mut self, feature: &str, count: usize, outcome: FeatureOutcome, note: &str) {
        if count == 0 {
            return;
        }
        if let Some(e) = self
            .entries
            .iter_mut()
            .find(|e| e.feature == feature && e.outcome == outcome)
        {
            e.count += count;
            return;
        }
        self.entries.push(FeatureEntry {
            feature: feature.to_string(),
            count,
            outcome,
            note: note.to_string(),
        });
    }
    pub fn dropped(&self) -> Vec<&FeatureEntry> {
        self.entries
            .iter()
            .filter(|e| e.outcome == FeatureOutcome::Dropped)
            .collect()
    }
    pub fn is_lossless(&self) -> bool {
        self.entries
            .iter()
            .all(|e| e.outcome == FeatureOutcome::Mapped)
    }
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("format: {}", self.format));
        if let Some(v) = self.version {
            s.push_str(&format!(" (version {v})"));
        }
        if let Some(axis) = &self.up_axis {
            s.push_str(&format!("  up-axis: {axis}"));
        }
        if let Some(scale) = self.unit_scale {
            s.push_str(&format!("  unit-scale: {scale}"));
        }
        s.push('\n');
        s.push_str(&format!(
            "meshes: {}  vertices: {}  polygons: {}  triangles: {}\n",
            self.meshes, self.vertices, self.polygons, self.triangles
        ));
        s.push_str(&format!(
            "skin clusters: {}  skinned refs: {}  joints: {}\n",
            self.skin_clusters, self.skinned_vertex_refs, self.joints
        ));
        s.push_str(&format!(
            "animation curves: {}  keys: {}  sample tracks: {}\n",
            self.anim_curves, self.anim_keys, self.anim_tracks
        ));
        s.push_str(&format!(
            "models/prims: {}  materials: {:?}  textures: {:?}\n",
            self.models, self.materials, self.textures
        ));
        for e in &self.entries {
            let tag = match e.outcome {
                FeatureOutcome::Mapped => "mapped",
                FeatureOutcome::Approximated => "approximated",
                FeatureOutcome::Dropped => "dropped",
            };
            s.push_str(&format!(
                "  [{tag}] {} x{} — {}\n",
                e.feature, e.count, e.note
            ));
        }
        for w in &self.warnings {
            s.push_str(&format!("warning: {w}\n"));
        }
        s
    }
}

/// Counts from a glTF reference load of the same asset, for
/// fidelity comparison. Counts only: matching counts do not
/// prove identical geometry, and the comparison says so.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReferenceCounts {
    pub meshes: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub materials: usize,
    pub textures: usize,
    pub animations: usize,
    pub joints: usize,
    pub nodes: usize,
}

impl ReferenceCounts {
    pub fn from_model(model: &Model) -> Self {
        Self {
            meshes: model.meshes.len(),
            vertices: model.vertex_count(),
            triangles: model.triangle_count(),
            materials: model.material_count,
            textures: model.texture_count,
            animations: model.animations.len(),
            joints: model.skins.iter().map(|s| s.joints.len()).sum(),
            nodes: model.node_count,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComparisonRow {
    pub feature: &'static str,
    pub imported: usize,
    pub reference: usize,
    /// imported - reference (signed).
    pub delta: i64,
    /// min/max ratio in [0,1]; 1.0 when both are 0.
    pub ratio: f32,
}

#[derive(Clone, Debug)]
pub struct FidelityComparison {
    pub rows: Vec<ComparisonRow>,
    /// Mean row ratio over features the reference has.
    /// A count-parity score, not a geometry proof.
    pub count_parity: f32,
    pub note: &'static str,
}

pub fn compare_to_reference(
    report: &FidelityReport,
    reference: &ReferenceCounts,
) -> FidelityComparison {
    let pairs: [(&'static str, usize, usize); 8] = [
        ("meshes", report.meshes, reference.meshes),
        ("vertices", report.vertices, reference.vertices),
        ("triangles", report.triangles, reference.triangles),
        ("materials", report.materials.len(), reference.materials),
        ("textures", report.textures.len(), reference.textures),
        (
            "animations",
            report.anim_curves + report.anim_tracks,
            reference.animations,
        ),
        ("joints", report.joints, reference.joints),
        ("nodes", report.models, reference.nodes),
    ];
    let mut rows = Vec::new();
    let mut ratio_sum = 0.0f32;
    let mut ratio_count = 0usize;
    for (feature, imported, reference) in pairs {
        let ratio = if imported == 0 && reference == 0 {
            1.0
        } else {
            imported.min(reference) as f32 / imported.max(reference) as f32
        };
        if reference > 0 {
            ratio_sum += ratio;
            ratio_count += 1;
        }
        rows.push(ComparisonRow {
            feature,
            imported,
            reference,
            delta: imported as i64 - reference as i64,
            ratio,
        });
    }
    FidelityComparison {
        rows,
        count_parity: if ratio_count == 0 {
            1.0
        } else {
            ratio_sum / ratio_count as f32
        },
        note:
            "count parity only — equal counts do not prove identical geometry, skinning or timing",
    }
}

// ---------------------------------------------------------------- scene

#[derive(Clone, Debug, Default)]
pub struct ImportedMesh {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    /// Triangulated (fan) indices into positions.
    pub triangles: Vec<[u32; 3]>,
    /// As authored; may be per-polygon-vertex rather than
    /// per-vertex (the report names the mismatch).
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub polygon_count: usize,
    /// Per-vertex (joint, weight) influences when the
    /// source carries them inline (USDA primvars).
    pub influences: Vec<Vec<(usize, f32)>>,
    /// Point animation samples: (time code, positions).
    pub point_samples: Vec<(f64, Vec<[f32; 3]>)>,
}

#[derive(Clone, Debug, Default)]
pub struct SkinCluster {
    pub bone_name: String,
    pub vertex_indices: Vec<i64>,
    pub weights: Vec<f64>,
    /// Column-major 4x4 bind matrix (FBX TransformLink).
    pub bind_matrix: Option<[f64; 16]>,
}

#[derive(Clone, Debug, Default)]
pub struct AnimCurve {
    pub name: String,
    /// Key times in FBX ticks.
    pub key_times: Vec<i64>,
    pub key_values: Vec<f64>,
}

impl AnimCurve {
    pub fn key_times_seconds(&self) -> Vec<f64> {
        self.key_times
            .iter()
            .map(|&t| t as f64 / FBX_TICKS_PER_SECOND)
            .collect()
    }
    /// Linear interpolation, clamped at the ends.
    pub fn sample(&self, t_seconds: f64) -> Option<f64> {
        if self.key_values.is_empty() || self.key_times.is_empty() {
            return None;
        }
        let times = self.key_times_seconds();
        let n = times.len().min(self.key_values.len());
        if t_seconds <= times[0] {
            return Some(self.key_values[0]);
        }
        if t_seconds >= times[n - 1] {
            return Some(self.key_values[n - 1]);
        }
        let idx = times[..n].partition_point(|&x| x < t_seconds);
        let (t0, t1) = (times[idx - 1], times[idx]);
        let (v0, v1) = (self.key_values[idx - 1], self.key_values[idx]);
        if (t1 - t0).abs() < 1e-12 {
            return Some(v1);
        }
        Some(v0 + (v1 - v0) * (t_seconds - t0) / (t1 - t0))
    }
    /// Catmull-Rom/Hermite sampling (finite-difference
    /// tangents); falls back to linear at the ends.
    pub fn sample_hermite(&self, t_seconds: f64) -> Option<f64> {
        let times = self.key_times_seconds();
        let values = &self.key_values;
        if values.len() < 3 || times.len() < 3 {
            return self.sample(t_seconds);
        }
        if t_seconds <= times[0] || t_seconds >= *times.last().unwrap() {
            return self.sample(t_seconds);
        }
        let idx = times.partition_point(|&x| x < t_seconds);
        let (t0, t1) = (times[idx - 1], times[idx]);
        let (v0, v1) = (values[idx - 1], values[idx]);
        let tangent = |i: usize| -> f64 {
            let (ta, va) = if i == 0 {
                (times[0], values[0])
            } else {
                (times[i - 1], values[i - 1])
            };
            let (tb, vb) = if i + 1 >= values.len() {
                (*times.last().unwrap(), *values.last().unwrap())
            } else {
                (times[i + 1], values[i + 1])
            };
            if (tb - ta).abs() < 1e-12 {
                0.0
            } else {
                (vb - va) / (tb - ta)
            }
        };
        let dt = t1 - t0;
        let u = (t_seconds - t0) / dt;
        let (m0, m1) = (tangent(idx - 1) * dt, tangent(idx) * dt);
        let (u2, u3) = (u * u, u * u * u);
        Some(
            (2.0 * u3 - 3.0 * u2 + 1.0) * v0
                + (u3 - 2.0 * u2 + u) * m0
                + (-2.0 * u3 + 3.0 * u2) * v1
                + (u3 - u2) * m1,
        )
    }
}

/// A USDA time-sampled attribute track (xformOp etc.).
#[derive(Clone, Debug, Default)]
pub struct SampleTrack {
    pub prim: String,
    pub attribute: String,
    pub times: Vec<f64>,
    /// Flat numeric values per sample.
    pub values: Vec<Vec<f64>>,
}

/// One node of the reconstructed scene hierarchy (FBX
/// Model / USD prim). Transforms are local (parent space);
/// rotation is Euler degrees XYZ as authored (FBX Lcl
/// Rotation / USD xformOp:rotateXYZ).
#[derive(Clone, Debug)]
pub struct ImportedNode {
    pub name: String,
    pub kind: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub translation: [f64; 3],
    pub rotation_deg: [f64; 3],
    pub scale: [f64; 3],
    /// Index into `ImportedScene::meshes` when this node
    /// carries geometry.
    pub mesh: Option<usize>,
}

impl Default for ImportedNode {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: String::new(),
            parent: None,
            children: Vec::new(),
            translation: [0.0; 3],
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
            mesh: None,
        }
    }
}

/// One blend-shape channel: sparse position/normal deltas
/// against the base mesh vertices named by `indices`.
#[derive(Clone, Debug, Default)]
pub struct BlendShape {
    pub name: String,
    /// Index into `ImportedScene::meshes` (None when the
    /// target mesh could not be resolved — named in the
    /// report, deltas still carried).
    pub mesh: Option<usize>,
    pub indices: Vec<u32>,
    pub position_deltas: Vec<[f32; 3]>,
    pub normal_deltas: Vec<[f32; 3]>,
    /// Authored channel weight in [0, 1] (FBX DeformPercent
    /// / 100; USD default 0).
    pub weight: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ImportedScene {
    pub meshes: Vec<ImportedMesh>,
    pub nodes: Vec<ImportedNode>,
    pub blend_shapes: Vec<BlendShape>,
    pub skin_clusters: Vec<SkinCluster>,
    pub anim_curves: Vec<AnimCurve>,
    pub sample_tracks: Vec<SampleTrack>,
    pub joints: Vec<String>,
    /// Column-major bind transforms, parallel to `joints`
    /// when the source provides them.
    pub bind_transforms: Vec<[f64; 16]>,
    pub report: FidelityReport,
}

impl ImportedScene {
    /// Convert to engine draw meshes. Normals that are
    /// absent or not per-vertex are recomputed smooth and
    /// named in the returned warnings; missing UVs become
    /// zeros (named); influences are pruned to 4 and
    /// normalized into JOINTS/WEIGHTS form, but `skin`
    /// stays `None` — building a `Model` skin needs the
    /// node hierarchy this import does not reconstruct,
    /// and that gap is named rather than faked.
    pub fn to_draw_meshes(&self) -> (Vec<DrawMesh>, Vec<String>) {
        let mut warnings = Vec::new();
        let mut out = Vec::new();
        for mesh in &self.meshes {
            let normals = if mesh.normals.len() == mesh.positions.len() && !mesh.normals.is_empty()
            {
                mesh.normals.clone()
            } else {
                if !mesh.normals.is_empty() {
                    warnings.push(format!(
                        "mesh {}: {} authored normals for {} vertices (per-polygon-vertex?) — smooth normals recomputed",
                        mesh.name,
                        mesh.normals.len(),
                        mesh.positions.len()
                    ));
                } else {
                    warnings.push(format!(
                        "mesh {}: no authored normals — smooth normals computed",
                        mesh.name
                    ));
                }
                compute_smooth_normals(&mesh.positions, &mesh.triangles)
            };
            let uvs = if mesh.uvs.len() == mesh.positions.len() {
                mesh.uvs.clone()
            } else {
                if !mesh.uvs.is_empty() {
                    warnings.push(format!(
                        "mesh {}: {} authored UVs for {} vertices — UVs zeroed",
                        mesh.name,
                        mesh.uvs.len(),
                        mesh.positions.len()
                    ));
                }
                vec![[0.0, 0.0]; mesh.positions.len()]
            };
            let vertices: Vec<MeshVertex> = mesh
                .positions
                .iter()
                .enumerate()
                .map(|(i, pos)| MeshVertex {
                    pos: *pos,
                    normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                })
                .collect();
            let indices: Vec<u32> = mesh.triangles.iter().flat_map(|t| *t).collect();
            let (mut joints, mut joint_weights) = (Vec::new(), Vec::new());
            if mesh.influences.len() == mesh.positions.len() && !mesh.influences.is_empty() {
                let (pruned, dropped_mass) = prune_influences(&mesh.influences, 4);
                if dropped_mass > 1e-6 {
                    warnings.push(format!(
                        "mesh {}: influences pruned to 4, max dropped weight {dropped_mass:.4}",
                        mesh.name
                    ));
                }
                for inf in &pruned {
                    let mut j = [0u16; 4];
                    let mut w = [0.0f32; 4];
                    for (k, (joint, weight)) in inf.iter().take(4).enumerate() {
                        j[k] = (*joint).min(u16::MAX as usize) as u16;
                        w[k] = *weight;
                    }
                    joints.push(j);
                    joint_weights.push(w);
                }
                warnings.push(format!(
                    "mesh {}: joint influences carried but no Model skin built (hierarchy not reconstructed)",
                    mesh.name
                ));
            }
            // Blend shapes targeting this mesh become morph
            // targets (full-length delta arrays).
            let mesh_index = out.len();
            let mut morph_targets = Vec::new();
            for shape in self.blend_shapes.iter().filter(|b| b.mesh == Some(mesh_index)) {
                let mut pos_deltas = vec![[0.0f32; 3]; mesh.positions.len()];
                let mut normal_deltas = vec![[0.0f32; 3]; mesh.positions.len()];
                for (k, &vi) in shape.indices.iter().enumerate() {
                    if let Some(slot) = pos_deltas.get_mut(vi as usize) {
                        *slot = shape.position_deltas.get(k).copied().unwrap_or([0.0; 3]);
                    }
                    if let Some(slot) = normal_deltas.get_mut(vi as usize) {
                        *slot = shape.normal_deltas.get(k).copied().unwrap_or([0.0; 3]);
                    }
                }
                morph_targets.push(crate::mesh::MorphTarget {
                    name: shape.name.clone(),
                    pos_deltas,
                    normal_deltas,
                });
            }
            let node = self
                .nodes
                .iter()
                .position(|n| n.mesh == Some(mesh_index))
                .unwrap_or(0);
            out.push(DrawMesh {
                name: mesh.name.clone(),
                vertices,
                indices,
                base_color: [1.0, 1.0, 1.0, 1.0],
                texture: None,
                double_sided: false,
                material_name: String::new(),
                metallic: 0.0,
                roughness: 0.5,
                metallic_roughness_texture: None,
                normal_texture: None,
                normal_scale: 1.0,
                emissive: [0.0, 0.0, 0.0],
                emissive_texture: None,
                paint_slot: 0,
                alpha_mode: AlphaMode::Opaque,
                alpha_cutoff: 0.5,
                joints,
                joint_weights,
                skin: None,
                morph_targets,
                node,
                dynamic: false,
            });
        }
        (out, warnings)
    }
}

pub fn compute_smooth_normals(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut normals = vec![[0.0f32; 3]; positions.len()];
    for tri in triangles {
        let (a, b, c) = (
            positions[tri[0] as usize],
            positions[tri[1] as usize],
            positions[tri[2] as usize],
        );
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        for &idx in tri {
            let acc = &mut normals[idx as usize];
            acc[0] += n[0];
            acc[1] += n[1];
            acc[2] += n[2];
        }
    }
    for n in normals.iter_mut() {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-12 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        } else {
            *n = [0.0, 1.0, 0.0];
        }
    }
    normals
}

/// Prune per-vertex influences to the top `limit`,
/// renormalize; returns the largest dropped weight mass.
pub fn prune_influences(
    influences: &[Vec<(usize, f32)>],
    limit: usize,
) -> (Vec<Vec<(usize, f32)>>, f32) {
    let mut max_dropped = 0.0f32;
    let out = influences
        .iter()
        .map(|inf| {
            let mut sorted = inf.clone();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let dropped: f32 = sorted.iter().skip(limit).map(|&(_, w)| w).sum();
            max_dropped = max_dropped.max(dropped);
            sorted.truncate(limit);
            let total: f32 = sorted.iter().map(|&(_, w)| w).sum();
            if total > 0.0 {
                for e in sorted.iter_mut() {
                    e.1 /= total;
                }
            }
            sorted
        })
        .collect();
    (out, max_dropped)
}

fn apply_options(scene: &mut ImportedScene, options: ImportOptions, unit_to_metres: Option<f64>) {
    let scale = if options.apply_unit_scale {
        unit_to_metres.unwrap_or(1.0) as f32
    } else {
        1.0
    };
    if scale == 1.0 && !options.flip_z {
        if unit_to_metres.is_some_and(|s| (s - 1.0).abs() > 1e-9) {
            scene.report.warnings.push(
                "declared unit scale not applied (apply_unit_scale off) — positions in source units"
                    .into(),
            );
        }
        return;
    }
    for mesh in scene.meshes.iter_mut() {
        for p in mesh.positions.iter_mut() {
            p[0] *= scale;
            p[1] *= scale;
            p[2] *= scale;
            if options.flip_z {
                p[2] = -p[2];
            }
        }
        for (_, points) in mesh.point_samples.iter_mut() {
            for p in points.iter_mut() {
                p[0] *= scale;
                p[1] *= scale;
                p[2] *= scale;
                if options.flip_z {
                    p[2] = -p[2];
                }
            }
        }
        if options.flip_z {
            for tri in mesh.triangles.iter_mut() {
                tri.swap(1, 2);
            }
            for n in mesh.normals.iter_mut() {
                n[2] = -n[2];
            }
        }
    }
    for shape in scene.blend_shapes.iter_mut() {
        for d in shape.position_deltas.iter_mut() {
            d[0] *= scale;
            d[1] *= scale;
            d[2] *= scale;
            if options.flip_z {
                d[2] = -d[2];
            }
        }
        if options.flip_z {
            for d in shape.normal_deltas.iter_mut() {
                d[2] = -d[2];
            }
        }
    }
    for node in scene.nodes.iter_mut() {
        for c in node.translation.iter_mut() {
            *c *= scale as f64;
        }
        if options.flip_z {
            node.translation[2] = -node.translation[2];
        }
    }
    scene.report.entry(
        "unit/axis conversion",
        1,
        FeatureOutcome::Approximated,
        "positions scaled/mirrored per ImportOptions",
    );
}

fn finalize_report(scene: &mut ImportedScene) {
    let report = &mut scene.report;
    report.meshes = scene.meshes.len();
    report.vertices = scene.meshes.iter().map(|m| m.positions.len()).sum();
    report.triangles = scene.meshes.iter().map(|m| m.triangles.len()).sum();
    report.polygons = scene.meshes.iter().map(|m| m.polygon_count).sum();
    report.skin_clusters = scene.skin_clusters.len();
    report.anim_curves = scene.anim_curves.len();
    report.anim_tracks = scene.sample_tracks.len();
    if report.joints == 0 {
        report.joints = scene.joints.len();
    }
    report.entries.sort_by(|a, b| {
        a.feature
            .cmp(&b.feature)
            .then(format!("{:?}", a.outcome).cmp(&format!("{:?}", b.outcome)))
    });
}

/// Sniff and import FBX (binary/ascii) or USDA by content.
pub fn import_asset(
    name: &str,
    bytes: &[u8],
    options: ImportOptions,
) -> Result<ImportedScene, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!(
            "import {name}: {} bytes exceeds {} cap",
            bytes.len(),
            MAX_IMPORT_BYTES
        ));
    }
    if bytes.starts_with(b"Kaydara FBX Binary") {
        return import_fbx(bytes, options);
    }
    if bytes.starts_with(b"PXR-USDC") {
        // Wave A: structural USDC reader (bootstrap/TOC/tokens/
        // strings/fields/fieldsets/paths/specs, own LZ4). Value-rep
        // decoding + composition remain the named blocker, so this
        // reports the parsed structure and refuses scene import
        // rather than faking a scene. Validated on synthetic
        // fixtures; real OpenUSD-written corpus still owed.
        return Err(usdc_structural_summary(name, bytes));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| format!("import {name}: not binary FBX and not UTF-8 text"))?;
    let trimmed = text.trim_start();
    if trimmed.starts_with("#usda") {
        import_usda(text, options)
    } else if text.contains("FBXHeaderExtension") || text.contains("Objects:") {
        import_fbx(bytes, options)
    } else {
        Err(format!(
            "import {name}: unrecognized format (want FBX binary/ascii or USDA)"
        ))
    }
}

// ---------------------------------------------------------------- inflate
// Minimal DEFLATE (RFC 1951) + zlib (RFC 1950) decoder for
// FBX compressed arrays; written from the RFCs, ported from
// replacements/sevyn-fbx-import/src/inflate.rs.

mod inflate {
    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
        bit: u32,
    }
    impl<'a> BitReader<'a> {
        fn bits(&mut self, n: u32) -> Result<u32, String> {
            let mut v = 0u32;
            for i in 0..n {
                if self.pos >= self.data.len() {
                    return Err("inflate: unexpected end of input".into());
                }
                let b = (self.data[self.pos] >> self.bit) & 1;
                v |= (b as u32) << i;
                self.bit += 1;
                if self.bit == 8 {
                    self.bit = 0;
                    self.pos += 1;
                }
            }
            Ok(v)
        }
        fn align_byte(&mut self) {
            if self.bit != 0 {
                self.bit = 0;
                self.pos += 1;
            }
        }
    }

    struct Huffman {
        counts: [u16; 16],
        symbols: Vec<u16>,
    }
    impl Huffman {
        fn new(lengths: &[u8]) -> Result<Huffman, String> {
            let mut counts = [0u16; 16];
            for &l in lengths {
                if l > 15 {
                    return Err("inflate: code length > 15".into());
                }
                counts[l as usize] += 1;
            }
            counts[0] = 0;
            let mut left: i32 = 1;
            for len in 1..16 {
                left <<= 1;
                left -= counts[len] as i32;
                if left < 0 {
                    return Err("inflate: over-subscribed Huffman code".into());
                }
            }
            let mut offsets = [0u16; 16];
            for len in 1..15 {
                offsets[len + 1] = offsets[len] + counts[len];
            }
            let total: usize = counts.iter().map(|&c| c as usize).sum();
            let mut symbols = vec![0u16; total];
            for (sym, &l) in lengths.iter().enumerate() {
                if l != 0 {
                    symbols[offsets[l as usize] as usize] = sym as u16;
                    offsets[l as usize] += 1;
                }
            }
            Ok(Huffman { counts, symbols })
        }
        fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
            let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
            for len in 1..16 {
                code |= br.bits(1)? as i32;
                let count = self.counts[len] as i32;
                if code - first < count {
                    return Ok(self.symbols[(index + (code - first)) as usize]);
                }
                index += count;
                first = (first + count) << 1;
                code <<= 1;
            }
            Err("inflate: invalid Huffman code".into())
        }
    }

    const LENGTH_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LENGTH_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    fn inflate_block(
        br: &mut BitReader,
        lit: &Huffman,
        dist: &Huffman,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        loop {
            let sym = lit.decode(br)?;
            match sym {
                0..=255 => out.push(sym as u8),
                256 => return Ok(()),
                257..=285 => {
                    let i = (sym - 257) as usize;
                    let len = LENGTH_BASE[i] + br.bits(LENGTH_EXTRA[i])? as usize;
                    let dsym = dist.decode(br)? as usize;
                    if dsym >= 30 {
                        return Err("inflate: invalid distance symbol".into());
                    }
                    let d = DIST_BASE[dsym] + br.bits(DIST_EXTRA[dsym])? as usize;
                    if d > out.len() {
                        return Err("inflate: distance too far back".into());
                    }
                    let start = out.len() - d;
                    for k in 0..len {
                        let b = out[start + k];
                        out.push(b);
                    }
                }
                _ => return Err("inflate: invalid literal/length symbol".into()),
            }
        }
    }

    pub fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
        let mut br = BitReader {
            data,
            pos: 0,
            bit: 0,
        };
        let mut out = Vec::new();
        loop {
            let bfinal = br.bits(1)?;
            match br.bits(2)? {
                0 => {
                    br.align_byte();
                    if br.pos + 4 > data.len() {
                        return Err("inflate: truncated stored block".into());
                    }
                    let len = u16::from_le_bytes([data[br.pos], data[br.pos + 1]]) as usize;
                    let nlen = u16::from_le_bytes([data[br.pos + 2], data[br.pos + 3]]) as usize;
                    if len != (!nlen & 0xffff) {
                        return Err("inflate: stored block LEN/NLEN mismatch".into());
                    }
                    br.pos += 4;
                    if br.pos + len > data.len() {
                        return Err("inflate: truncated stored data".into());
                    }
                    out.extend_from_slice(&data[br.pos..br.pos + len]);
                    br.pos += len;
                }
                1 => {
                    let mut lit_lengths = [0u8; 288];
                    for (i, l) in lit_lengths.iter_mut().enumerate() {
                        *l = match i {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    let lit = Huffman::new(&lit_lengths)?;
                    let dist = Huffman::new(&[5u8; 30])?;
                    inflate_block(&mut br, &lit, &dist, &mut out)?;
                }
                2 => {
                    let hlit = br.bits(5)? as usize + 257;
                    let hdist = br.bits(5)? as usize + 1;
                    let hclen = br.bits(4)? as usize + 4;
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut code_lengths = [0u8; 19];
                    for i in 0..hclen {
                        code_lengths[ORDER[i]] = br.bits(3)? as u8;
                    }
                    let code_huff = Huffman::new(&code_lengths)?;
                    let total = hlit + hdist;
                    let mut lengths = vec![0u8; total];
                    let mut i = 0;
                    while i < total {
                        match code_huff.decode(&mut br)? {
                            sym @ 0..=15 => {
                                lengths[i] = sym as u8;
                                i += 1;
                            }
                            16 => {
                                if i == 0 {
                                    return Err("inflate: repeat with no previous".into());
                                }
                                let prev = lengths[i - 1];
                                let repeat = 3 + br.bits(2)? as usize;
                                for _ in 0..repeat {
                                    if i >= total {
                                        return Err("inflate: repeat overflow".into());
                                    }
                                    lengths[i] = prev;
                                    i += 1;
                                }
                            }
                            17 => {
                                i += 3 + br.bits(3)? as usize;
                                if i > total {
                                    return Err("inflate: zero-repeat overflow".into());
                                }
                            }
                            18 => {
                                i += 11 + br.bits(7)? as usize;
                                if i > total {
                                    return Err("inflate: zero-repeat overflow".into());
                                }
                            }
                            _ => return Err("inflate: bad code-length symbol".into()),
                        }
                    }
                    if lengths[256] == 0 {
                        return Err("inflate: missing end-of-block code".into());
                    }
                    let lit = Huffman::new(&lengths[..hlit])?;
                    let dist = Huffman::new(&lengths[hlit..])?;
                    inflate_block(&mut br, &lit, &dist, &mut out)?;
                }
                _ => return Err("inflate: reserved block type".into()),
            }
            if bfinal == 1 {
                break;
            }
        }
        Ok(out)
    }

    /// zlib stream (header + DEFLATE + Adler-32, verified).
    pub fn zlib_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
        if data.len() < 6 {
            return Err("zlib: too short".into());
        }
        let (cmf, flg) = (data[0], data[1]);
        if (cmf as u16 * 256 + flg as u16) % 31 != 0 {
            return Err("zlib: bad header check".into());
        }
        if cmf & 0x0f != 8 {
            return Err("zlib: unknown compression method".into());
        }
        if flg & 0x20 != 0 {
            return Err("zlib: preset dictionary unsupported".into());
        }
        let out = inflate(&data[2..])?;
        let n = data.len();
        let expected = u32::from_be_bytes([data[n - 4], data[n - 3], data[n - 2], data[n - 1]]);
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in &out {
            a = (a + byte as u32) % 65521;
            b = (b + a) % 65521;
        }
        if ((b << 16) | a) != expected {
            return Err("zlib: Adler-32 mismatch".into());
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------- FBX

#[derive(Clone, Debug, PartialEq)]
pub enum FbxProperty {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Raw(Vec<u8>),
    FloatArray(Vec<f64>),
    IntArray(Vec<i64>),
    BoolArray(Vec<bool>),
}

impl FbxProperty {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn to_floats(&self) -> Option<Vec<f64>> {
        match self {
            Self::FloatArray(a) => Some(a.clone()),
            Self::IntArray(a) => Some(a.iter().map(|&i| i as f64).collect()),
            _ => None,
        }
    }
    pub fn to_ints(&self) -> Option<Vec<i64>> {
        match self {
            Self::IntArray(a) => Some(a.clone()),
            Self::FloatArray(a) => Some(a.iter().map(|&f| f as i64).collect()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct FbxNode {
    pub name: String,
    pub properties: Vec<FbxProperty>,
    pub children: Vec<FbxNode>,
}

impl FbxNode {
    pub fn child(&self, name: &str) -> Option<&FbxNode> {
        self.children.iter().find(|c| c.name == name)
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("fbx: offset overflow")?;
        if end > self.data.len() {
            return Err(format!("fbx: truncated at {} (wanted {n} bytes)", self.pos));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

fn read_array<T>(
    r: &mut Reader,
    elem_size: usize,
    mut parse: impl FnMut(&[u8]) -> T,
) -> Result<Vec<T>, String> {
    let count = r.u32()? as usize;
    let encoding = r.u32()?;
    let compressed_len = r.u32()? as usize;
    if count > 100_000_000 {
        return Err(format!("fbx: implausible array count {count}"));
    }
    let expected = count
        .checked_mul(elem_size)
        .ok_or("fbx: array size overflow")?;
    let raw: Vec<u8> = match encoding {
        0 => r.take(expected)?.to_vec(),
        1 => {
            let compressed = r.take(compressed_len)?;
            let out = inflate::zlib_decompress(compressed)?;
            if out.len() != expected {
                return Err(format!(
                    "fbx: decompressed array size {} != expected {expected}",
                    out.len()
                ));
            }
            out
        }
        other => return Err(format!("fbx: unknown array encoding {other}")),
    };
    Ok(raw.chunks_exact(elem_size).map(&mut parse).collect())
}

fn read_property(r: &mut Reader) -> Result<FbxProperty, String> {
    let ty = r.u8()? as char;
    Ok(match ty {
        'Y' => FbxProperty::Int(r.i16()? as i64),
        'C' => FbxProperty::Bool(r.u8()? != 0),
        'I' => FbxProperty::Int(r.i32()? as i64),
        'F' => FbxProperty::Float(r.f32()? as f64),
        'D' => FbxProperty::Float(r.f64()?),
        'L' => FbxProperty::Int(r.i64()?),
        'S' => {
            let len = r.u32()? as usize;
            let bytes = r.take(len)?;
            let s = String::from_utf8_lossy(bytes).replace("\u{0}\u{1}", "::");
            FbxProperty::Str(s.trim_end_matches('\u{0}').to_string())
        }
        'R' => {
            let len = r.u32()? as usize;
            FbxProperty::Raw(r.take(len)?.to_vec())
        }
        'f' => FbxProperty::FloatArray(read_array(r, 4, |b| {
            f32::from_le_bytes(b.try_into().unwrap()) as f64
        })?),
        'd' => FbxProperty::FloatArray(read_array(r, 8, |b| {
            f64::from_le_bytes(b.try_into().unwrap())
        })?),
        'l' => FbxProperty::IntArray(read_array(r, 8, |b| {
            i64::from_le_bytes(b.try_into().unwrap())
        })?),
        'i' => FbxProperty::IntArray(read_array(r, 4, |b| {
            i32::from_le_bytes(b.try_into().unwrap()) as i64
        })?),
        'b' => FbxProperty::BoolArray(read_array(r, 1, |b| b[0] != 0)?),
        other => return Err(format!("fbx: unknown property type '{other}'")),
    })
}

fn read_node(r: &mut Reader, version: u32, depth: usize) -> Result<Option<FbxNode>, String> {
    if depth > 64 {
        return Err("fbx: node nesting too deep".into());
    }
    let (end_offset, num_props, _prop_list_len) = if version >= 7500 {
        (r.u64()? as usize, r.u64()? as usize, r.u64()? as usize)
    } else {
        (r.u32()? as usize, r.u32()? as usize, r.u32()? as usize)
    };
    let name_len = r.u8()? as usize;
    if end_offset == 0 && num_props == 0 && name_len == 0 {
        return Ok(None);
    }
    if end_offset > r.data.len() {
        return Err(format!(
            "fbx: node end offset {end_offset} beyond file size {}",
            r.data.len()
        ));
    }
    if num_props > 1_000_000 {
        return Err(format!("fbx: implausible property count {num_props}"));
    }
    let name = String::from_utf8_lossy(r.take(name_len)?).to_string();
    let mut properties = Vec::with_capacity(num_props.min(1024));
    for _ in 0..num_props {
        properties.push(read_property(r)?);
    }
    let mut children = Vec::new();
    let sentinel_size = if version >= 7500 { 25 } else { 13 };
    while r.pos + sentinel_size <= end_offset {
        match read_node(r, version, depth + 1)? {
            Some(child) => children.push(child),
            None => break,
        }
    }
    r.pos = end_offset;
    Ok(Some(FbxNode {
        name,
        properties,
        children,
    }))
}

/// Parse binary FBX: (version, root whose children are the
/// top-level nodes). Versions 7100-7700.
pub fn parse_fbx_binary(data: &[u8]) -> Result<(u32, FbxNode), String> {
    const MAGIC: &[u8] = b"Kaydara FBX Binary  \x00";
    if data.len() < 27 || &data[..21] != MAGIC {
        return Err("fbx: not a binary FBX file (bad magic)".into());
    }
    let version = u32::from_le_bytes(data[23..27].try_into().unwrap());
    let mut r = Reader { data, pos: 27 };
    let mut root = FbxNode {
        name: "<root>".into(),
        ..Default::default()
    };
    while r.pos < data.len() {
        match read_node(&mut r, version, 0) {
            Ok(Some(node)) => root.children.push(node),
            Ok(None) => break,
            Err(e) => {
                if root.children.is_empty() {
                    return Err(e);
                }
                break; // footer bytes after real content
            }
        }
    }
    if root.children.is_empty() {
        return Err("fbx: no top-level nodes".into());
    }
    Ok((version, root))
}

/// Parse ASCII FBX (`NodeName: prop, prop { ... }`).
pub fn parse_fbx_ascii(text: &str) -> Result<FbxNode, String> {
    #[derive(Debug, Clone, PartialEq)]
    enum Tok {
        Ident(String),
        Str(String),
        Num(f64),
        Colon,
        Comma,
        LBrace,
        RBrace,
        Star,
    }
    let bytes = text.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        match c {
            c if c.is_whitespace() => i += 1,
            ';' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            ':' => {
                toks.push(Tok::Colon);
                i += 1;
            }
            ',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            '{' => {
                toks.push(Tok::LBrace);
                i += 1;
            }
            '}' => {
                toks.push(Tok::RBrace);
                i += 1;
            }
            '*' => {
                toks.push(Tok::Star);
                i += 1;
            }
            '"' => {
                let start = i + 1;
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += 1;
                }
                toks.push(Tok::Str(
                    String::from_utf8_lossy(&bytes[start..i]).to_string(),
                ));
                i += 1;
            }
            _ => {
                let start = i;
                while i < bytes.len() {
                    let ch = bytes[i] as char;
                    if ch.is_whitespace() || ":,{};\"".contains(ch) {
                        break;
                    }
                    i += 1;
                }
                let word = &text[start..i];
                if let Ok(n) = word.parse::<f64>() {
                    toks.push(Tok::Num(n));
                } else {
                    toks.push(Tok::Ident(word.to_string()));
                }
            }
        }
    }
    struct P {
        toks: Vec<Tok>,
        pos: usize,
    }
    impl P {
        fn peek(&self) -> Option<&Tok> {
            self.toks.get(self.pos)
        }
        fn next(&mut self) -> Option<Tok> {
            let t = self.toks.get(self.pos).cloned();
            if t.is_some() {
                self.pos += 1;
            }
            t
        }
        fn parse_nodes(&mut self, depth: usize) -> Result<Vec<FbxNode>, String> {
            if depth > 64 {
                return Err("fbx-ascii: nesting too deep".into());
            }
            let mut nodes = Vec::new();
            loop {
                match self.peek() {
                    None | Some(Tok::RBrace) => return Ok(nodes),
                    Some(Tok::Ident(_)) => nodes.push(self.parse_node(depth)?),
                    Some(other) => return Err(format!("fbx-ascii: unexpected token {other:?}")),
                }
            }
        }
        fn parse_node(&mut self, depth: usize) -> Result<FbxNode, String> {
            let name = match self.next() {
                Some(Tok::Ident(n)) => n,
                other => return Err(format!("fbx-ascii: expected node name, got {other:?}")),
            };
            if self.next() != Some(Tok::Colon) {
                return Err(format!("fbx-ascii: expected ':' after {name}"));
            }
            let mut properties = Vec::new();
            loop {
                match self.peek().cloned() {
                    Some(Tok::LBrace) => {
                        self.next();
                        let children = self.parse_nodes(depth + 1)?;
                        if self.next() != Some(Tok::RBrace) {
                            return Err(format!("fbx-ascii: missing '}}' for {name}"));
                        }
                        return Ok(FbxNode {
                            name,
                            properties,
                            children,
                        });
                    }
                    Some(Tok::Comma) => {
                        self.next();
                    }
                    Some(Tok::Star) => {
                        self.next();
                        let _count = self.next();
                        if self.next() != Some(Tok::LBrace) {
                            return Err("fbx-ascii: expected '{' after array count".into());
                        }
                        let children = self.parse_nodes(depth + 1)?;
                        if self.next() != Some(Tok::RBrace) {
                            return Err("fbx-ascii: missing '}' after array".into());
                        }
                        let mut nums = Vec::new();
                        for child in &children {
                            if child.name == "a" {
                                for p in &child.properties {
                                    if let Some(f) = p.as_f64() {
                                        nums.push(f);
                                    }
                                }
                            }
                        }
                        properties.push(FbxProperty::FloatArray(nums));
                        return Ok(FbxNode {
                            name,
                            properties,
                            children: Vec::new(),
                        });
                    }
                    Some(Tok::Str(s)) => {
                        self.next();
                        properties.push(FbxProperty::Str(s));
                    }
                    Some(Tok::Num(n)) => {
                        self.next();
                        if n.fract() == 0.0 && n.abs() < 9.0e15 {
                            properties.push(FbxProperty::Int(n as i64));
                        } else {
                            properties.push(FbxProperty::Float(n));
                        }
                    }
                    Some(Tok::Ident(_)) | Some(Tok::RBrace) | None => {
                        return Ok(FbxNode {
                            name,
                            properties,
                            children: Vec::new(),
                        });
                    }
                    Some(other) => {
                        return Err(format!("fbx-ascii: unexpected {other:?} in {name}"))
                    }
                }
            }
        }
    }
    let mut p = P { toks, pos: 0 };
    let children = p.parse_nodes(0)?;
    if children.is_empty() {
        return Err("fbx-ascii: no nodes".into());
    }
    Ok(FbxNode {
        name: "<root>".into(),
        properties: Vec::new(),
        children,
    })
}

fn chunks3_f32(a: &[f64]) -> Vec<[f32; 3]> {
    a.chunks_exact(3)
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect()
}

fn extract_fbx_geometry(node: &FbxNode, report: &mut FidelityReport) -> Option<ImportedMesh> {
    let name = node
        .properties
        .get(1)
        .and_then(|p| p.as_str())
        .unwrap_or("<unnamed>")
        .to_string();
    let vertices = node.child("Vertices")?.properties.first()?.to_floats()?;
    let positions = chunks3_f32(&vertices);
    let mut triangles = Vec::new();
    let mut polygon_count = 0usize;
    if let Some(pvi) = node
        .child("PolygonVertexIndex")
        .and_then(|n| n.properties.first())
        .and_then(|p| p.to_ints())
    {
        let mut poly: Vec<u32> = Vec::new();
        for &idx in &pvi {
            if idx < 0 {
                poly.push((!idx) as u32);
                polygon_count += 1;
                for k in 1..poly.len().saturating_sub(1) {
                    triangles.push([poly[0], poly[k], poly[k + 1]]);
                }
                poly.clear();
            } else {
                poly.push(idx as u32);
            }
        }
        if !poly.is_empty() {
            report.warnings.push(format!(
                "mesh {name}: unterminated polygon at end of index list"
            ));
        }
    }
    let normals = node
        .child("LayerElementNormal")
        .and_then(|n| n.child("Normals"))
        .and_then(|n| n.properties.first())
        .and_then(|p| p.to_floats())
        .map(|a| chunks3_f32(&a))
        .unwrap_or_default();
    if !normals.is_empty() && normals.len() != positions.len() {
        report.entry(
            "per-polygon-vertex normals",
            1,
            FeatureOutcome::Approximated,
            "authored normals kept raw; draw-mesh conversion recomputes smooth normals",
        );
    }
    let uvs = node
        .child("LayerElementUV")
        .and_then(|n| n.child("UV"))
        .and_then(|n| n.properties.first())
        .and_then(|p| p.to_floats())
        .map(|a| {
            a.chunks_exact(2)
                .map(|c| [c[0] as f32, c[1] as f32])
                .collect::<Vec<[f32; 2]>>()
        })
        .unwrap_or_default();
    for layer in [
        "LayerElementColor",
        "LayerElementTangent",
        "LayerElementBinormal",
    ] {
        if node.child(layer).is_some() {
            report.entry(
                layer,
                1,
                FeatureOutcome::Dropped,
                "vertex layer not carried into DrawMesh",
            );
        }
    }
    Some(ImportedMesh {
        name,
        positions,
        triangles,
        normals,
        uvs,
        polygon_count,
        influences: Vec::new(),
        point_samples: Vec::new(),
    })
}

/// Find a Properties70 `P: "Name", ..., value` number.
fn fbx_global_property(root: &FbxNode, wanted: &str) -> Option<f64> {
    fn walk(node: &FbxNode, wanted: &str) -> Option<f64> {
        if node.name == "P" && node.properties.first().and_then(|p| p.as_str()) == Some(wanted) {
            return node.properties.last().and_then(|p| p.as_f64());
        }
        node.children.iter().find_map(|c| walk(c, wanted))
    }
    root.children.iter().find_map(|c| walk(c, wanted))
}

fn fbx_obj_id(obj: &FbxNode) -> Option<i64> {
    obj.properties.first().and_then(|p| p.as_f64()).map(|v| v as i64)
}

/// Properties70 `P: "Name", type, label, flags, v...`
/// numeric values for `wanted` on one object.
fn fbx_property_values(obj: &FbxNode, wanted: &str) -> Option<Vec<f64>> {
    let props = obj.child("Properties70")?;
    for p in &props.children {
        if p.name == "P" && p.properties.first().and_then(|x| x.as_str()) == Some(wanted) {
            return Some(
                p.properties[4.min(p.properties.len())..]
                    .iter()
                    .filter_map(|x| x.as_f64())
                    .collect(),
            );
        }
    }
    None
}

fn fbx_property_vec3(obj: &FbxNode, wanted: &str, default: [f64; 3]) -> [f64; 3] {
    match fbx_property_values(obj, wanted) {
        Some(v) if v.len() >= 3 => [v[0], v[1], v[2]],
        _ => default,
    }
}

/// Raw FBX Shape geometry (blend-shape target): absolute
/// vertices for the indexed base-mesh vertices.
struct FbxShapeData {
    name: String,
    indices: Vec<u32>,
    vertices: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
}

fn import_fbx_scene(root: &FbxNode, format: &str, version: Option<u32>) -> ImportedScene {
    let mut scene = ImportedScene::default();
    scene.report.format = format.to_string();
    scene.report.version = version;
    if let Some(up) = fbx_global_property(root, "UpAxis") {
        scene.report.up_axis = Some(
            match up as i64 {
                0 => "X",
                1 => "Y",
                2 => "Z",
                _ => "?",
            }
            .to_string(),
        );
    }
    scene.report.unit_scale = fbx_global_property(root, "UnitScaleFactor");
    let Some(objects) = root.child("Objects") else {
        scene
            .report
            .warnings
            .push("no Objects section found".into());
        finalize_report(&mut scene);
        return scene;
    };
    use std::collections::HashMap;
    let mut id_to_node: HashMap<i64, usize> = HashMap::new();
    let mut id_to_mesh: HashMap<i64, usize> = HashMap::new();
    let mut id_to_shape: HashMap<i64, FbxShapeData> = HashMap::new();
    // BlendShape deformer ids and BlendShapeChannel
    // (id, name, weight) awaiting connection resolution.
    let mut blend_deformers: Vec<i64> = Vec::new();
    let mut blend_channels: Vec<(i64, String, f32)> = Vec::new();
    for obj in &objects.children {
        let obj_id = fbx_obj_id(obj);
        let class = obj
            .properties
            .get(2)
            .and_then(|p| p.as_str())
            .unwrap_or("")
            .to_string();
        let obj_name = obj
            .properties
            .get(1)
            .and_then(|p| p.as_str())
            .unwrap_or("<unnamed>")
            .to_string();
        match obj.name.as_str() {
            "Geometry" => {
                if class == "Shape" {
                    // Blend-shape target geometry: absolute
                    // vertices + indexes into the base mesh.
                    let vertices = obj
                        .child("Vertices")
                        .and_then(|n| n.properties.first())
                        .and_then(|p| p.to_floats())
                        .map(|a| chunks3_f32(&a))
                        .unwrap_or_default();
                    let indices = obj
                        .child("Indexes")
                        .and_then(|n| n.properties.first())
                        .and_then(|p| p.to_ints())
                        .map(|a| a.iter().map(|&i| i.max(0) as u32).collect())
                        .unwrap_or_default();
                    let normals = obj
                        .child("Normals")
                        .and_then(|n| n.properties.first())
                        .and_then(|p| p.to_floats())
                        .map(|a| chunks3_f32(&a))
                        .unwrap_or_default();
                    if let Some(id) = obj_id {
                        id_to_shape.insert(
                            id,
                            FbxShapeData {
                                name: obj_name.clone(),
                                indices,
                                vertices,
                                normals,
                            },
                        );
                    }
                    scene.report.entry(
                        "blend-shape geometry",
                        1,
                        FeatureOutcome::Mapped,
                        "shape vertices/indexes; deltas resolved via Connections",
                    );
                } else if class == "Mesh" || obj.child("Vertices").is_some() {
                    match extract_fbx_geometry(obj, &mut scene.report) {
                        Some(mesh) => {
                            scene.report.entry(
                                "mesh geometry",
                                1,
                                FeatureOutcome::Mapped,
                                "positions, fan-triangulated polygons, normals, UVs",
                            );
                            if let Some(id) = obj_id {
                                id_to_mesh.insert(id, scene.meshes.len());
                            }
                            scene.meshes.push(mesh);
                        }
                        None => scene
                            .report
                            .warnings
                            .push("Geometry without Vertices skipped".into()),
                    }
                } else {
                    scene.report.entry(
                        &format!("Geometry::{class}"),
                        1,
                        FeatureOutcome::Dropped,
                        "non-mesh geometry (NURBS/patch/shape) not imported",
                    );
                }
            }
            "Deformer" => match class.as_str() {
                "Cluster" => {
                    let vertex_indices = obj
                        .child("Indexes")
                        .and_then(|n| n.properties.first())
                        .and_then(|p| p.to_ints())
                        .unwrap_or_default();
                    let weights = obj
                        .child("Weights")
                        .and_then(|n| n.properties.first())
                        .and_then(|p| p.to_floats())
                        .unwrap_or_default();
                    if vertex_indices.len() != weights.len() {
                        scene.report.warnings.push(format!(
                            "cluster {obj_name}: {} indices vs {} weights",
                            vertex_indices.len(),
                            weights.len()
                        ));
                    }
                    let bind_matrix = obj
                        .child("TransformLink")
                        .and_then(|n| n.properties.first())
                        .and_then(|p| p.to_floats())
                        .and_then(|a| <[f64; 16]>::try_from(a.as_slice()).ok());
                    scene.report.skinned_vertex_refs += vertex_indices.len();
                    scene.report.entry(
                        "skin cluster",
                        1,
                        FeatureOutcome::Mapped,
                        "bone indices, weights, bind matrix",
                    );
                    scene.skin_clusters.push(SkinCluster {
                        bone_name: obj_name,
                        vertex_indices,
                        weights,
                        bind_matrix,
                    });
                }
                "Skin" => {}
                "BlendShape" => {
                    if let Some(id) = obj_id {
                        blend_deformers.push(id);
                    }
                }
                other => scene.report.entry(
                    &format!("Deformer::{other}"),
                    1,
                    FeatureOutcome::Dropped,
                    "deformer type outside the import subset",
                ),
            },
            "SubDeformer" => {
                if class == "BlendShapeChannel" {
                    let weight = fbx_property_values(obj, "DeformPercent")
                        .and_then(|v| v.first().copied())
                        .map(|v| (v / 100.0) as f32)
                        .unwrap_or(0.0);
                    if let Some(id) = obj_id {
                        blend_channels.push((id, obj_name.clone(), weight));
                    }
                } else {
                    scene.report.entry(
                        &format!("SubDeformer::{class}"),
                        1,
                        FeatureOutcome::Dropped,
                        "sub-deformer type outside the import subset",
                    );
                }
            }
            "AnimationCurve" => {
                let key_times = obj
                    .child("KeyTime")
                    .and_then(|n| n.properties.first())
                    .and_then(|p| p.to_ints())
                    .unwrap_or_default();
                let key_values = obj
                    .child("KeyValueFloat")
                    .and_then(|n| n.properties.first())
                    .and_then(|p| p.to_floats())
                    .unwrap_or_default();
                scene.report.anim_keys += key_values.len();
                scene.report.entry(
                    "animation curve",
                    1,
                    FeatureOutcome::Mapped,
                    "key times/values; channel-to-node binding via Connections not reconstructed",
                );
                scene.anim_curves.push(AnimCurve {
                    name: obj_name,
                    key_times,
                    key_values,
                });
            }
            "Model" => {
                scene.report.models += 1;
                if class == "LimbNode" || class == "Root" {
                    scene.joints.push(obj_name.clone());
                }
                let node = ImportedNode {
                    name: obj_name.clone(),
                    kind: class.clone(),
                    parent: None,
                    children: Vec::new(),
                    translation: fbx_property_vec3(obj, "Lcl Translation", [0.0; 3]),
                    rotation_deg: fbx_property_vec3(obj, "Lcl Rotation", [0.0; 3]),
                    scale: fbx_property_vec3(obj, "Lcl Scaling", [1.0; 3]),
                    mesh: None,
                };
                if let Some(id) = obj_id {
                    id_to_node.insert(id, scene.nodes.len());
                }
                scene.nodes.push(node);
            }
            "Material" => {
                scene.report.materials.push(obj_name);
                scene.report.entry(
                    "material",
                    1,
                    FeatureOutcome::Approximated,
                    "name only; shading properties not mapped to PBR factors",
                );
            }
            "Texture" => {
                scene.report.textures.push(obj_name);
                scene.report.entry(
                    "texture",
                    1,
                    FeatureOutcome::Approximated,
                    "name only; image content not decoded by this import",
                );
            }
            "AnimationStack" | "AnimationLayer" | "AnimationCurveNode" => {
                scene.report.entry(
                    &obj.name.clone(),
                    1,
                    FeatureOutcome::Dropped,
                    "animation timing/binding structure not reconstructed; curves extracted",
                );
            }
            other => {
                let feature = other.to_string();
                scene.report.entry(
                    &feature,
                    1,
                    FeatureOutcome::Dropped,
                    "object type outside the import subset",
                );
            }
        }
    }
    // ---- Connections: hierarchy + attachments + blend chain
    let mut oo_count = 0usize;
    let mut op_count = 0usize;
    // child id -> parent id (OO), for deformer chains.
    let mut parent_of: HashMap<i64, i64> = HashMap::new();
    if let Some(connections) = root.child("Connections") {
        for c in connections.children.iter().filter(|c| c.name == "C") {
            let kind = c.properties.first().and_then(|p| p.as_str()).unwrap_or("");
            let child_id = c.properties.get(1).and_then(|p| p.as_f64()).map(|v| v as i64);
            let parent_id = c.properties.get(2).and_then(|p| p.as_f64()).map(|v| v as i64);
            let (Some(child_id), Some(parent_id)) = (child_id, parent_id) else {
                continue;
            };
            match kind {
                "OO" => {
                    oo_count += 1;
                    parent_of.insert(child_id, parent_id);
                    if let (Some(&child_node), Some(&parent_node)) =
                        (id_to_node.get(&child_id), id_to_node.get(&parent_id))
                    {
                        scene.nodes[child_node].parent = Some(parent_node);
                        scene.nodes[parent_node].children.push(child_node);
                    } else if let (Some(&mesh_idx), Some(&parent_node)) =
                        (id_to_mesh.get(&child_id), id_to_node.get(&parent_id))
                    {
                        scene.nodes[parent_node].mesh = Some(mesh_idx);
                    }
                    // parent_id 0 = scene root: node stays root.
                }
                "OP" => {
                    op_count += 1;
                    parent_of.entry(child_id).or_insert(parent_id);
                }
                _ => {}
            }
        }
    }
    if oo_count > 0 {
        scene.report.entry(
            "Connections/hierarchy",
            oo_count,
            FeatureOutcome::Mapped,
            "OO connections reconstructed into node tree + geometry attachment",
        );
    }
    if op_count > 0 {
        scene.report.entry(
            "Connections/property",
            op_count,
            FeatureOutcome::Approximated,
            "OP property connections recorded for deformer chains; animation channel binding not reconstructed",
        );
    }
    // Blend-shape chain: Shape -> Channel -> BlendShape
    // deformer -> Geometry (target mesh).
    for (channel_id, channel_name, weight) in &blend_channels {
        let deformer_id = parent_of.get(channel_id).copied();
        let geometry_id = deformer_id.and_then(|d| parent_of.get(&d).copied());
        let mesh_idx = geometry_id.and_then(|g| id_to_mesh.get(&g).copied());
        // Shape geometry connected to this channel.
        let shape = id_to_shape
            .iter()
            .find(|(shape_id, _)| parent_of.get(shape_id) == Some(channel_id))
            .map(|(_, data)| data);
        match shape {
            Some(data) => {
                let base = mesh_idx.and_then(|mi| scene.meshes.get(mi));
                let mut position_deltas = Vec::with_capacity(data.indices.len());
                let mut normal_deltas = Vec::new();
                for (k, &vi) in data.indices.iter().enumerate() {
                    let target = data.vertices.get(k).copied().unwrap_or([0.0; 3]);
                    let origin = base
                        .and_then(|m| m.positions.get(vi as usize))
                        .copied()
                        .unwrap_or([0.0; 3]);
                    position_deltas.push([
                        target[0] - origin[0],
                        target[1] - origin[1],
                        target[2] - origin[2],
                    ]);
                    if !data.normals.is_empty() {
                        let tn = data.normals.get(k).copied().unwrap_or([0.0; 3]);
                        let on = base
                            .and_then(|m| m.normals.get(vi as usize))
                            .copied()
                            .unwrap_or([0.0; 3]);
                        normal_deltas.push([tn[0] - on[0], tn[1] - on[1], tn[2] - on[2]]);
                    }
                }
                if mesh_idx.is_none() {
                    scene.report.warnings.push(format!(
                        "blend shape {channel_name}: target mesh unresolved via Connections; deltas carried unattached"
                    ));
                }
                scene.report.entry(
                    "blend shape channel",
                    1,
                    FeatureOutcome::Mapped,
                    "position/normal deltas against base mesh, channel weight",
                );
                scene.blend_shapes.push(BlendShape {
                    name: if channel_name.is_empty() {
                        data.name.clone()
                    } else {
                        channel_name.clone()
                    },
                    mesh: mesh_idx,
                    indices: data.indices.clone(),
                    position_deltas,
                    normal_deltas,
                    weight: *weight,
                });
            }
            None => {
                scene.report.entry(
                    "blend shape channel",
                    1,
                    FeatureOutcome::Dropped,
                    "channel without connected Shape geometry",
                );
            }
        }
    }
    let _ = blend_deformers;
    scene.report.joints = scene.joints.len();
    finalize_report(&mut scene);
    scene
}

/// Import FBX bytes (binary or ASCII, auto-detected).
pub fn import_fbx(data: &[u8], options: ImportOptions) -> Result<ImportedScene, String> {
    if data.len() > MAX_IMPORT_BYTES {
        return Err(format!("fbx: {} bytes exceeds cap", data.len()));
    }
    let mut scene = if data.starts_with(b"Kaydara FBX Binary") {
        let (version, root) = parse_fbx_binary(data)?;
        import_fbx_scene(&root, "binary FBX", Some(version))
    } else {
        let text = String::from_utf8_lossy(data);
        if !text.contains("FBXHeaderExtension") && !text.contains("Objects") {
            return Err("fbx: neither binary FBX nor recognizable ASCII FBX".into());
        }
        let root = parse_fbx_ascii(&text)?;
        import_fbx_scene(&root, "ASCII FBX", None)
    };
    // UnitScaleFactor is in centimetres: metres = scale/100.
    let to_metres = scene.report.unit_scale.map(|s| s / 100.0);
    apply_options(&mut scene, options, to_metres);
    Ok(scene)
}

// ---------------------------------------------------------------- USDA

#[derive(Clone, Debug, PartialEq)]
enum UsdTok {
    Ident(String),
    Str(String),
    Num(f64),
    Punct(char),
}

fn usd_tokenize(text: &str) -> Result<Vec<UsdTok>, String> {
    let chars: Vec<char> = text.chars().collect();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '#' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '"' {
            let mut s = String::new();
            i += 1;
            while i < chars.len() && chars[i] != '"' {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                }
                s.push(chars[i]);
                i += 1;
            }
            if i >= chars.len() {
                return Err("usda: unterminated string".into());
            }
            i += 1;
            toks.push(UsdTok::Str(s));
        } else if "{}()[]=,.:".contains(c) {
            toks.push(UsdTok::Punct(c));
            i += 1;
        } else if c.is_ascii_digit()
            || (c == '-' && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit()))
        {
            let start = i;
            if chars[i] == '-' {
                i += 1;
            }
            while i < chars.len() && (chars[i].is_ascii_digit() || ".eE+-".contains(chars[i])) {
                if (chars[i] == '+' || chars[i] == '-') && !matches!(chars[i - 1], 'e' | 'E') {
                    break;
                }
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            toks.push(UsdTok::Num(
                s.parse().map_err(|_| format!("usda: bad number {s}"))?,
            ));
        } else if c.is_alphabetic() || c == '_' || c == '/' || c == '<' || c == '>' || c == '@' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || "_/<>@-".contains(chars[i])) {
                i += 1;
            }
            toks.push(UsdTok::Ident(chars[start..i].iter().collect()));
        } else {
            i += 1;
        }
    }
    Ok(toks)
}

#[derive(Default, Debug)]
struct UsdPrim {
    type_name: String,
    name: String,
    /// (attribute name, numeric values, string values)
    attrs: Vec<(String, Vec<f64>, Vec<String>)>,
    /// (attribute name, [(time, numeric values)])
    time_samples: Vec<(String, Vec<(f64, Vec<f64>)>)>,
    children: Vec<UsdPrim>,
}

struct UsdParser {
    toks: Vec<UsdTok>,
    pos: usize,
}

impl UsdParser {
    fn peek(&self) -> Option<&UsdTok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<UsdTok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn eat_punct(&mut self, c: char) -> bool {
        if self.peek() == Some(&UsdTok::Punct(c)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn collect_value(&mut self) -> (Vec<f64>, Vec<String>) {
        let mut nums = Vec::new();
        let mut strs = Vec::new();
        match self.next() {
            Some(UsdTok::Num(n)) => nums.push(n),
            Some(UsdTok::Str(s)) => strs.push(s),
            Some(UsdTok::Ident(s)) => strs.push(s),
            Some(UsdTok::Punct(open)) if open == '(' || open == '[' => {
                let close = if open == '(' { ')' } else { ']' };
                let mut depth = 1;
                while depth > 0 {
                    match self.next() {
                        None => break,
                        Some(UsdTok::Punct(p)) if p == open => depth += 1,
                        Some(UsdTok::Punct(p)) if p == close => depth -= 1,
                        Some(UsdTok::Num(n)) => nums.push(n),
                        Some(UsdTok::Str(s)) => strs.push(s),
                        Some(UsdTok::Ident(s)) => strs.push(s),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        (nums, strs)
    }
    fn parse_body(&mut self, prim: &mut UsdPrim) {
        loop {
            match self.peek().cloned() {
                None => return,
                Some(UsdTok::Punct('}')) => {
                    self.pos += 1;
                    return;
                }
                Some(UsdTok::Ident(kw)) if kw == "def" || kw == "over" || kw == "class" => {
                    self.pos += 1;
                    let mut child = UsdPrim::default();
                    if let Some(UsdTok::Ident(t)) = self.peek().cloned() {
                        child.type_name = t;
                        self.pos += 1;
                    }
                    if let Some(UsdTok::Str(n)) = self.next() {
                        child.name = n;
                    }
                    if self.peek() == Some(&UsdTok::Punct('(')) {
                        self.collect_value();
                    }
                    if self.eat_punct('{') {
                        self.parse_body(&mut child);
                    }
                    prim.children.push(child);
                }
                Some(UsdTok::Ident(_)) => {
                    let mut parts: Vec<String> = Vec::new();
                    while let Some(UsdTok::Ident(s)) = self.peek().cloned() {
                        parts.push(s);
                        self.pos += 1;
                        while self.eat_punct(':') {
                            if let Some(UsdTok::Ident(s)) = self.next() {
                                if let Some(last) = parts.last_mut() {
                                    last.push(':');
                                    last.push_str(&s);
                                }
                            }
                        }
                        if self.peek() == Some(&UsdTok::Punct('[')) {
                            self.pos += 1;
                            self.eat_punct(']');
                        }
                    }
                    let attr_name = parts.last().cloned().unwrap_or_default();
                    if self.eat_punct('.') {
                        let _ = self.next(); // timeSamples
                        if self.eat_punct('=') && self.eat_punct('{') {
                            let mut samples = Vec::new();
                            loop {
                                match self.next() {
                                    Some(UsdTok::Num(t)) => {
                                        self.eat_punct(':');
                                        let (nums, _) = self.collect_value();
                                        samples.push((t, nums));
                                        self.eat_punct(',');
                                    }
                                    Some(UsdTok::Punct('}')) => break,
                                    None => break,
                                    _ => {}
                                }
                            }
                            prim.time_samples.push((attr_name, samples));
                        }
                    } else if self.eat_punct('=') {
                        let (nums, strs) = self.collect_value();
                        prim.attrs.push((attr_name, nums, strs));
                    }
                    if self.peek() == Some(&UsdTok::Punct('(')) {
                        self.collect_value();
                    }
                }
                Some(_) => {
                    self.pos += 1;
                }
            }
        }
    }
}

fn usd_attr<'a>(prim: &'a UsdPrim, name: &str) -> Option<&'a (String, Vec<f64>, Vec<String>)> {
    prim.attrs.iter().find(|a| a.0 == name)
}

fn convert_usd_prim(
    prim: &UsdPrim,
    scene: &mut ImportedScene,
    parent: Option<usize>,
    ancestor_mesh: Option<usize>,
) {
    // Every prim becomes a hierarchy node (xformOp local
    // transform carried, not baked).
    let vec3_attr = |name: &str, default: [f64; 3]| -> [f64; 3] {
        match usd_attr(prim, name) {
            Some(a) if a.1.len() >= 3 => [a.1[0], a.1[1], a.1[2]],
            _ => default,
        }
    };
    let node_index = scene.nodes.len();
    scene.nodes.push(ImportedNode {
        name: prim.name.clone(),
        kind: prim.type_name.clone(),
        parent,
        children: Vec::new(),
        translation: vec3_attr("xformOp:translate", [0.0; 3]),
        rotation_deg: vec3_attr("xformOp:rotateXYZ", [0.0; 3]),
        scale: vec3_attr("xformOp:scale", [1.0; 3]),
        mesh: None,
    });
    if let Some(parent_idx) = parent {
        scene.nodes[parent_idx].children.push(node_index);
    }
    let mut child_ancestor_mesh = ancestor_mesh;
    scene.report.models += 1;
    // Sample tracks for every prim (xformOp animation etc.).
    for (attr_name, samples) in &prim.time_samples {
        if attr_name != "points" {
            scene.sample_tracks.push(SampleTrack {
                prim: prim.name.clone(),
                attribute: attr_name.clone(),
                times: samples.iter().map(|(t, _)| *t).collect(),
                values: samples.iter().map(|(_, v)| v.clone()).collect(),
            });
            scene.report.anim_keys += samples.len();
            scene.report.entry(
                "time-sample track",
                1,
                FeatureOutcome::Approximated,
                "samples extracted; not baked into points/transforms",
            );
        }
    }
    match prim.type_name.as_str() {
        "Mesh" => {
            let mut mesh = ImportedMesh {
                name: prim.name.clone(),
                ..Default::default()
            };
            if let Some(a) = usd_attr(prim, "points") {
                mesh.positions = chunks3_f32(&a.1);
            }
            if let Some(a) = usd_attr(prim, "normals") {
                mesh.normals = chunks3_f32(&a.1);
            }
            if let Some(a) = usd_attr(prim, "primvars:st") {
                mesh.uvs =
                    a.1.chunks_exact(2)
                        .map(|c| [c[0] as f32, c[1] as f32])
                        .collect();
            }
            if let Some(a) = usd_attr(prim, "subdivisionScheme") {
                if let Some(scheme) = a.2.first() {
                    if scheme != "none" {
                        scene.report.entry(
                            &format!("subdivisionScheme:{scheme}"),
                            1,
                            FeatureOutcome::Approximated,
                            "base cage imported; subdivision not evaluated",
                        );
                    }
                }
            }
            if usd_attr(prim, "primvars:displayColor").is_some() {
                scene.report.entry(
                    "primvars:displayColor",
                    1,
                    FeatureOutcome::Dropped,
                    "vertex colours not carried into DrawMesh",
                );
            }
            let counts: Vec<usize> = usd_attr(prim, "faceVertexCounts")
                .map(|a| a.1.iter().map(|&n| n as usize).collect())
                .unwrap_or_default();
            let indices: Vec<u32> = usd_attr(prim, "faceVertexIndices")
                .map(|a| a.1.iter().map(|&n| n as u32).collect())
                .unwrap_or_default();
            let mut cursor = 0usize;
            for &count in &counts {
                if cursor + count > indices.len() || count < 3 {
                    scene.report.warnings.push(format!(
                        "mesh {}: face with count {count} overruns indices",
                        mesh.name
                    ));
                    break;
                }
                mesh.polygon_count += 1;
                for k in 1..count - 1 {
                    mesh.triangles.push([
                        indices[cursor],
                        indices[cursor + k],
                        indices[cursor + k + 1],
                    ]);
                }
                cursor += count;
            }
            let joint_idx = usd_attr(prim, "primvars:skel:jointIndices").map(|a| &a.1);
            let joint_w = usd_attr(prim, "primvars:skel:jointWeights").map(|a| &a.1);
            if let (Some(ji), Some(jw)) = (joint_idx, joint_w) {
                if !mesh.positions.is_empty() && ji.len() % mesh.positions.len() == 0 {
                    let per = ji.len() / mesh.positions.len();
                    mesh.influences = (0..mesh.positions.len())
                        .map(|v| {
                            (0..per)
                                .map(|k| {
                                    (
                                        ji[v * per + k] as usize,
                                        jw.get(v * per + k).copied().unwrap_or(0.0) as f32,
                                    )
                                })
                                .filter(|&(_, w)| w > 0.0)
                                .collect()
                        })
                        .collect();
                    scene.report.skinned_vertex_refs +=
                        mesh.influences.iter().map(|i| i.len()).sum::<usize>();
                    scene.report.entry(
                        "skinning primvars",
                        1,
                        FeatureOutcome::Mapped,
                        "joint indices/weights per vertex",
                    );
                } else {
                    scene.report.warnings.push(format!(
                        "mesh {}: jointIndices length {} not divisible by vertex count {}",
                        mesh.name,
                        ji.len(),
                        mesh.positions.len()
                    ));
                }
            }
            for (attr_name, samples) in &prim.time_samples {
                if attr_name == "points" {
                    mesh.point_samples =
                        samples.iter().map(|(t, v)| (*t, chunks3_f32(v))).collect();
                    scene.report.anim_keys += samples.len();
                    scene.report.entry(
                        "point timeSamples",
                        1,
                        FeatureOutcome::Mapped,
                        "per-time point positions",
                    );
                }
            }
            scene.report.entry(
                "mesh geometry",
                1,
                FeatureOutcome::Mapped,
                "points, fan-triangulated faces, normals, primvars:st",
            );
            scene.nodes[node_index].mesh = Some(scene.meshes.len());
            child_ancestor_mesh = Some(scene.meshes.len());
            scene.meshes.push(mesh);
        }
        "BlendShape" => {
            let offsets = usd_attr(prim, "offsets")
                .map(|a| chunks3_f32(&a.1))
                .unwrap_or_default();
            let normal_offsets = usd_attr(prim, "normalOffsets")
                .map(|a| chunks3_f32(&a.1))
                .unwrap_or_default();
            let indices: Vec<u32> = usd_attr(prim, "pointIndices")
                .map(|a| a.1.iter().map(|&n| n.max(0.0) as u32).collect())
                .unwrap_or_else(|| (0..offsets.len() as u32).collect());
            let mesh_idx = ancestor_mesh.or_else(|| {
                if scene.meshes.is_empty() {
                    None
                } else {
                    Some(scene.meshes.len() - 1)
                }
            });
            if mesh_idx.is_none() {
                scene.report.warnings.push(format!(
                    "blend shape {}: no target mesh found; deltas carried unattached",
                    prim.name
                ));
            }
            scene.report.entry(
                "blend shape prim",
                1,
                FeatureOutcome::Mapped,
                "offsets/normalOffsets/pointIndices extracted as deltas",
            );
            scene.blend_shapes.push(BlendShape {
                name: prim.name.clone(),
                mesh: mesh_idx,
                indices,
                position_deltas: offsets,
                normal_deltas: normal_offsets,
                weight: 0.0,
            });
        }
        "SkelAnimation" => {
            if let Some(a) = usd_attr(prim, "blendShapeWeights") {
                for (shape, w) in scene.blend_shapes.iter_mut().zip(a.1.iter()) {
                    shape.weight = *w as f32;
                }
                scene.report.entry(
                    "blend shape weights",
                    a.1.len(),
                    FeatureOutcome::Approximated,
                    "weights applied to blend shapes in declaration order; joint animation not reconstructed",
                );
            }
        }
        "Skeleton" => {
            if let Some(a) = usd_attr(prim, "joints") {
                scene.joints = a.2.clone();
            }
            if let Some(a) = usd_attr(prim, "bindTransforms") {
                scene.bind_transforms =
                    a.1.chunks_exact(16)
                        .map(|c| {
                            let mut m = [0.0f64; 16];
                            m.copy_from_slice(c);
                            m
                        })
                        .collect();
            }
            scene.report.entry(
                "skeleton",
                1,
                FeatureOutcome::Mapped,
                "joint paths and bind transforms",
            );
        }
        "Material" => {
            scene.report.materials.push(prim.name.clone());
            scene.report.entry(
                "Material prim",
                1,
                FeatureOutcome::Approximated,
                "name only; shader network not mapped to PBR factors",
            );
        }
        "Xform" | "SkelRoot" | "Scope" | "" => {}
        other => {
            let feature = other.to_string();
            scene.report.entry(
                &feature,
                1,
                FeatureOutcome::Dropped,
                "prim type outside the import subset",
            );
        }
    }
    for child in &prim.children {
        convert_usd_prim(child, scene, Some(node_index), child_ancestor_mesh);
    }
}

/// Import USDA text. Binary USDC/crate is rejected by name.
pub fn import_usda(text: &str, options: ImportOptions) -> Result<ImportedScene, String> {
    if text.len() > MAX_IMPORT_BYTES {
        return Err("usda: input exceeds cap".into());
    }
    if !text.trim_start().starts_with("#usda") {
        return Err("usda: missing #usda header (binary USDC/crate not supported)".into());
    }
    let toks = usd_tokenize(text)?;
    let mut parser = UsdParser { toks, pos: 0 };
    let mut scene = ImportedScene::default();
    scene.report.format = "USDA".into();
    // Layer metadata: upAxis / metersPerUnit.
    if parser.peek() == Some(&UsdTok::Punct('(')) {
        let start = parser.pos;
        parser.collect_value();
        let meta = &parser.toks[start..parser.pos];
        for w in meta.windows(3) {
            if let (UsdTok::Ident(key), UsdTok::Punct('='), value) = (&w[0], &w[1], &w[2]) {
                match (key.as_str(), value) {
                    ("upAxis", UsdTok::Str(axis)) => scene.report.up_axis = Some(axis.clone()),
                    ("metersPerUnit", UsdTok::Num(n)) => scene.report.unit_scale = Some(*n),
                    _ => {}
                }
            }
        }
    }
    let mut root = UsdPrim::default();
    parser.parse_body(&mut root);
    for child in &root.children {
        convert_usd_prim(child, &mut scene, None, None);
    }
    if scene.meshes.is_empty() && scene.joints.is_empty() {
        scene
            .report
            .warnings
            .push("no meshes or skeletons found".into());
    }
    finalize_report(&mut scene);
    let to_metres = scene.report.unit_scale;
    apply_options(&mut scene, options, to_metres);
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASCII_FBX: &str = r#"
; FBX 7.4.0 project file
FBXHeaderExtension:  {
    FBXHeaderVersion: 1003
    FBXVersion: 7400
}
GlobalSettings:  {
    Properties70:  {
        P: "UpAxis", "int", "Integer", "",1
        P: "UnitScaleFactor", "double", "Number", "",1
    }
}
Objects:  {
    Geometry: 100, "Geometry::Cube", "Mesh" {
        Vertices: *24 {
            a: 0,0,0, 1,0,0, 1,1,0, 0,1,0, 0,0,1, 1,0,1, 1,1,1, 0,1,1
        }
        PolygonVertexIndex: *10 {
            a: 0,1,2,-4, 4,5,6,-8
        }
        LayerElementNormal: 0 {
            Normals: *24 {
                a: 0,0,-1, 0,0,-1, 0,0,-1, 0,0,-1, 0,0,1, 0,0,1, 0,0,1, 0,0,1
            }
        }
        LayerElementUV: 0 {
            UV: *16 {
                a: 0,0, 1,0, 1,1, 0,1, 0,0, 1,0, 1,1, 0,1
            }
        }
    }
    Model: 200, "Model::Cube", "Mesh" {
    }
    Model: 201, "Model::Hip", "LimbNode" {
    }
    Material: 300, "Material::Mat", "" {
    }
    Texture: 350, "Texture::Diffuse", "" {
    }
    Deformer: 400, "SubDeformer::Bone1", "Cluster" {
        Indexes: *3 {
            a: 0,1,2
        }
        Weights: *3 {
            a: 1,0.5,0.25
        }
    }
    AnimationCurve: 500, "AnimCurve::TX", "" {
        KeyTime: *3 {
            a: 0,46186158000,92372316000
        }
        KeyValueFloat: *3 {
            a: 0,10,20
        }
    }
    Camera: 600, "Camera::Cam", "" {
    }
}
Connections:  {
    C: "OO",200,0
    C: "OO",100,200
}
"#;

    #[test]
    fn ascii_fbx_import_and_report() {
        let scene = import_fbx(ASCII_FBX.as_bytes(), ImportOptions::default()).unwrap();
        assert_eq!(scene.meshes.len(), 1);
        let mesh = &scene.meshes[0];
        assert_eq!(mesh.positions.len(), 8);
        assert_eq!(mesh.polygon_count, 2);
        assert_eq!(mesh.triangles.len(), 4);
        assert_eq!(mesh.normals.len(), 8);
        assert_eq!(mesh.uvs.len(), 8);
        assert_eq!(scene.skin_clusters.len(), 1);
        assert_eq!(scene.skin_clusters[0].weights, vec![1.0, 0.5, 0.25]);
        assert_eq!(scene.anim_curves[0].sample(0.5), Some(5.0));
        assert_eq!(scene.anim_curves[0].sample(99.0), Some(20.0));
        assert_eq!(scene.report.up_axis.as_deref(), Some("Y"));
        assert_eq!(scene.report.unit_scale, Some(1.0));
        assert_eq!(scene.report.joints, 1);
        assert_eq!(scene.report.materials.len(), 1);
        assert_eq!(scene.report.textures.len(), 1);
        // Declared loss: Camera named as dropped; hierarchy
        // is reconstructed now (v0.14.0), not dropped.
        let dropped: Vec<&str> = scene
            .report
            .dropped()
            .iter()
            .map(|e| e.feature.as_str())
            .collect();
        assert!(dropped.contains(&"Camera"), "{dropped:?}");
        assert!(!dropped.contains(&"Connections"), "{dropped:?}");
        // Model::Cube node carries the mesh; Hip is a node too.
        assert_eq!(scene.nodes.len(), 2);
        let cube = scene.nodes.iter().find(|n| n.name.contains("Cube")).unwrap();
        assert_eq!(cube.mesh, Some(0));
        assert!(!scene.report.is_lossless());
        let text = scene.report.to_text();
        assert!(text.contains("dropped"));
    }

    #[test]
    fn fbx_unit_scale_option() {
        // UnitScaleFactor 1 = centimetres; applying converts to metres.
        let options = ImportOptions {
            apply_unit_scale: true,
            flip_z: false,
        };
        let scene = import_fbx(ASCII_FBX.as_bytes(), options).unwrap();
        assert!((scene.meshes[0].positions[6][0] - 0.01).abs() < 1e-6);
        // Without the option, positions stay raw and the
        // report warns the scale was not applied.
        let raw = import_fbx(ASCII_FBX.as_bytes(), ImportOptions::default()).unwrap();
        assert_eq!(raw.meshes[0].positions[6][0], 1.0);
        assert!(raw
            .report
            .warnings
            .iter()
            .any(|w| w.contains("unit scale not applied")));
    }

    /// Synthetic binary FBX builder (32-bit headers < 7500,
    /// 64-bit >= 7500), zlib-stored compressed vertex array.
    fn binary_fbx(version: u32) -> Vec<u8> {
        struct Spec {
            name: &'static str,
            props: Vec<u8>,
            num_props: u32,
            children: Vec<Spec>,
        }
        fn header_len(version: u32, name: &str) -> usize {
            (if version >= 7500 { 25 } else { 13 }) + name.len()
        }
        fn sentinel(version: u32) -> Vec<u8> {
            vec![0u8; if version >= 7500 { 25 } else { 13 }]
        }
        fn build(version: u32, spec: &Spec, base: usize) -> Vec<u8> {
            let children_base = base + header_len(version, spec.name) + spec.props.len();
            let mut children_bytes = Vec::new();
            let mut offset = children_base;
            for child in &spec.children {
                let bytes = build(version, child, offset);
                offset += bytes.len();
                children_bytes.extend_from_slice(&bytes);
            }
            if !spec.children.is_empty() {
                children_bytes.extend_from_slice(&sentinel(version));
            }
            let end = children_base + children_bytes.len();
            let mut out = Vec::new();
            if version >= 7500 {
                out.extend_from_slice(&(end as u64).to_le_bytes());
                out.extend_from_slice(&(spec.num_props as u64).to_le_bytes());
                out.extend_from_slice(&(spec.props.len() as u64).to_le_bytes());
            } else {
                out.extend_from_slice(&(end as u32).to_le_bytes());
                out.extend_from_slice(&spec.num_props.to_le_bytes());
                out.extend_from_slice(&(spec.props.len() as u32).to_le_bytes());
            }
            out.push(spec.name.len() as u8);
            out.extend_from_slice(spec.name.as_bytes());
            out.extend_from_slice(&spec.props);
            out.extend_from_slice(&children_bytes);
            out
        }
        fn prop_str(s: &str) -> Vec<u8> {
            let mut out = vec![b'S'];
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
            out
        }
        fn prop_i64(v: i64) -> Vec<u8> {
            let mut out = vec![b'L'];
            out.extend_from_slice(&v.to_le_bytes());
            out
        }
        fn zlib_stored(data: &[u8]) -> Vec<u8> {
            let mut out = vec![0x78, 0x01, 0x01];
            out.extend_from_slice(&(data.len() as u16).to_le_bytes());
            out.extend_from_slice(&(!(data.len() as u16)).to_le_bytes());
            out.extend_from_slice(data);
            let (mut a, mut b) = (1u32, 0u32);
            for &byte in data {
                a = (a + byte as u32) % 65521;
                b = (b + a) % 65521;
            }
            out.extend_from_slice(&((b << 16) | a).to_be_bytes());
            out
        }
        fn prop_f64_array_compressed(vals: &[f64]) -> Vec<u8> {
            let mut raw = Vec::new();
            for v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let comp = zlib_stored(&raw);
            let mut out = vec![b'd'];
            out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            out.extend_from_slice(&comp);
            out
        }
        fn prop_i32_array(vals: &[i32]) -> Vec<u8> {
            let mut out = vec![b'i'];
            out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&((vals.len() * 4) as u32).to_le_bytes());
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        let geometry = Spec {
            name: "Geometry",
            props: [
                prop_i64(100),
                prop_str("Geometry\x00\x01Quad"),
                prop_str("Mesh"),
            ]
            .concat(),
            num_props: 3,
            children: vec![
                Spec {
                    name: "Vertices",
                    props: prop_f64_array_compressed(&[
                        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
                    ]),
                    num_props: 1,
                    children: vec![],
                },
                Spec {
                    name: "PolygonVertexIndex",
                    props: prop_i32_array(&[0, 1, 2, -4]),
                    num_props: 1,
                    children: vec![],
                },
            ],
        };
        let objects = Spec {
            name: "Objects",
            props: vec![],
            num_props: 0,
            children: vec![geometry],
        };
        let mut out = Vec::new();
        out.extend_from_slice(b"Kaydara FBX Binary  \x00\x1a\x00");
        out.extend_from_slice(&version.to_le_bytes());
        assert_eq!(out.len(), 27);
        out.extend_from_slice(&build(version, &objects, 27));
        out.extend_from_slice(&sentinel(version));
        out
    }

    #[test]
    fn binary_fbx_7400_compressed_arrays() {
        let scene = import_fbx(&binary_fbx(7400), ImportOptions::default()).unwrap();
        assert_eq!(scene.report.version, Some(7400));
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].positions.len(), 4);
        assert_eq!(scene.meshes[0].triangles.len(), 2);
        assert_eq!(scene.meshes[0].name, "Geometry::Quad");
    }

    #[test]
    fn binary_fbx_7500_64bit_headers() {
        let scene = import_fbx(&binary_fbx(7500), ImportOptions::default()).unwrap();
        assert_eq!(scene.report.version, Some(7500));
        assert_eq!(scene.meshes[0].positions.len(), 4);
        assert_eq!(scene.meshes[0].triangles.len(), 2);
    }

    const USDA: &str = r#"#usda 1.0
(
    defaultPrim = "Root"
    upAxis = "Y"
    metersPerUnit = 0.01
)
def SkelRoot "Root"
{
    def Skeleton "Skel"
    {
        uniform token[] joints = ["Root", "Root/Hip", "Root/Hip/Knee"]
        uniform matrix4d[] bindTransforms = [(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1), (1,0,0,0, 0,1,0,0, 0,0,1,0, 0,1,0,1)]
    }
    def Mesh "Body"
    {
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0.5,0.5,1)]
        int[] faceVertexCounts = [4, 3]
        int[] faceVertexIndices = [0,1,2,3, 0,2,4]
        normal3f[] normals = [(0,0,1), (0,0,1), (0,0,1), (0,0,1), (0,0,1)]
        float2[] primvars:st = [(0,0), (1,0), (1,1), (0,1), (0.5,0.5)]
        int[] primvars:skel:jointIndices = [0,1, 1,2, 1,2, 0,1, 1,2]
        float[] primvars:skel:jointWeights = [0.75,0.25, 0.5,0.5, 0.25,0.75, 1,0, 0.6,0.4]
        uniform token subdivisionScheme = "catmullClark"
        point3f[] points.timeSamples = { 1: [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0.5,0.5,1)], 24: [(0,0,1),(1,0,1),(1,1,1),(0,1,1),(0.5,0.5,2)] }
        double3 xformOp:translate.timeSamples = { 1: (0,0,0), 24: (0,1,0) }
    }
    def Camera "Cam"
    {
        double focalLength = 35
    }
    def Material "Paint"
    {
    }
}
"#;

    #[test]
    fn usda_import_mesh_skin_skeleton_animation() {
        let scene = import_usda(USDA, ImportOptions::default()).unwrap();
        assert_eq!(scene.meshes.len(), 1);
        let mesh = &scene.meshes[0];
        assert_eq!(mesh.positions.len(), 5);
        assert_eq!(mesh.polygon_count, 2);
        assert_eq!(mesh.triangles.len(), 3);
        assert_eq!(mesh.uvs.len(), 5);
        assert_eq!(mesh.influences.len(), 5);
        assert_eq!(mesh.influences[0], vec![(0, 0.75), (1, 0.25)]);
        assert_eq!(mesh.point_samples.len(), 2);
        assert_eq!(scene.joints.len(), 3);
        assert_eq!(scene.bind_transforms.len(), 2);
        assert_eq!(scene.report.up_axis.as_deref(), Some("Y"));
        assert_eq!(scene.report.unit_scale, Some(0.01));
        assert_eq!(scene.sample_tracks.len(), 1);
        assert_eq!(scene.sample_tracks[0].attribute, "xformOp:translate");
        let dropped: Vec<&str> = scene
            .report
            .dropped()
            .iter()
            .map(|e| e.feature.as_str())
            .collect();
        assert!(dropped.contains(&"Camera"), "{dropped:?}");
        // Subdivision named as approximated, not silently ignored.
        assert!(scene.report.entries.iter().any(|e| {
            e.feature.contains("catmullClark") && e.outcome == FeatureOutcome::Approximated
        }));
    }

    #[test]
    fn usda_rejects_usdc_and_garbage() {
        assert!(import_usda("Kaydara FBX Binary", ImportOptions::default()).is_err());
        let err =
            import_asset("x.usdc", b"PXR-USDC\x00\x01\x02", ImportOptions::default()).unwrap_err();
        assert!(err.contains("USDC"), "{err}");
        assert!(import_asset("x.bin", b"hello", ImportOptions::default()).is_err());
        // Sniffing routes USDA and FBX correctly.
        assert!(import_asset("x.usda", USDA.as_bytes(), ImportOptions::default()).is_ok());
        assert!(import_asset("x.fbx", &binary_fbx(7400), ImportOptions::default()).is_ok());
    }

    #[test]
    fn draw_mesh_conversion_names_gaps() {
        let scene = import_usda(USDA, ImportOptions::default()).unwrap();
        let (meshes, warnings) = scene.to_draw_meshes();
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].vertices.len(), 5);
        assert_eq!(meshes[0].indices.len(), 9);
        assert_eq!(meshes[0].joints.len(), 5);
        assert!(meshes[0].skin.is_none());
        assert!(
            warnings.iter().any(|w| w.contains("no Model skin")),
            "{warnings:?}"
        );
        // FBX quad has no normals/UVs: computed + zeroed, named.
        let fbx = import_fbx(&binary_fbx(7400), ImportOptions::default()).unwrap();
        let (meshes, warnings) = fbx.to_draw_meshes();
        assert_eq!(meshes[0].vertices[0].normal, [0.0, 0.0, 1.0]);
        assert!(warnings.iter().any(|w| w.contains("no authored normals")));
    }

    #[test]
    fn comparison_against_gltf_reference_counts() {
        let scene = import_fbx(ASCII_FBX.as_bytes(), ImportOptions::default()).unwrap();
        let reference = ReferenceCounts {
            meshes: 1,
            vertices: 8,
            triangles: 4,
            materials: 1,
            textures: 1,
            animations: 1,
            joints: 1,
            nodes: 2,
        };
        let comparison = compare_to_reference(&scene.report, &reference);
        assert!(comparison.count_parity > 0.9, "{}", comparison.count_parity);
        let tri_row = comparison
            .rows
            .iter()
            .find(|r| r.feature == "triangles")
            .unwrap();
        assert_eq!(tri_row.delta, 0);
        assert_eq!(tri_row.ratio, 1.0);
        // A reference with twice the triangles halves that row.
        let bigger = ReferenceCounts {
            triangles: 8,
            ..reference
        };
        let comparison2 = compare_to_reference(&scene.report, &bigger);
        assert!(comparison2.count_parity < comparison.count_parity);
        assert!(comparison.note.contains("count parity only"));
    }

    #[test]
    fn hermite_beats_linear_on_smooth_curve() {
        let ticks = FBX_TICKS_PER_SECOND as i64;
        let curve = AnimCurve {
            name: "sine".into(),
            key_times: (0..=20).map(|i| i * ticks / 10).collect(),
            key_values: (0..=20)
                .map(|i| (i as f64 * 0.1 * std::f64::consts::TAU).sin())
                .collect(),
        };
        let (mut lin_err, mut her_err) = (0.0f64, 0.0f64);
        for i in 0..2000 {
            let t = i as f64 / 1000.0;
            let truth = (t * std::f64::consts::TAU).sin();
            lin_err = lin_err.max((curve.sample(t).unwrap() - truth).abs());
            her_err = her_err.max((curve.sample_hermite(t).unwrap() - truth).abs());
        }
        assert!(
            her_err < lin_err * 0.5,
            "hermite {her_err} linear {lin_err}"
        );
    }

    #[test]
    fn prune_influences_reports_dropped_mass() {
        let inf = vec![vec![(0, 0.4), (1, 0.3), (2, 0.2), (3, 0.05), (4, 0.05)]];
        let (pruned, dropped) = prune_influences(&inf, 4);
        assert_eq!(pruned[0].len(), 4);
        assert!((dropped - 0.05).abs() < 1e-6);
        let sum: f32 = pruned[0].iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn inflate_dynamic_huffman_fixture() {
        // Python zlib.compress(level 9) over 300 f64 (i*0.5) LE.
        let comp: &[u8] = &[
            120, 218, 77, 205, 57, 142, 21, 70, 20, 5, 208, 23, 16, 16, 56, 104, 33, 132, 16, 66,
            232, 51, 24, 176, 153, 62, 163, 109, 48, 80, 54, 243, 252, 1, 99, 38, 99, 23, 189, 130,
            94, 194, 91, 66, 47, 161, 150, 208, 75, 120, 75, 232, 37, 212, 18, 58, 116, 72, 240,
            79, 64, 37, 71, 183, 174, 174, 94, 196, 247, 111, 222, 93, 187, 199, 255, 25, 109, 205,
            62, 238, 231, 15, 220, 224, 1, 30, 228, 33, 30, 230, 17, 30, 229, 49, 46, 120, 156, 39,
            120, 146, 167, 248, 35, 79, 243, 12, 207, 242, 39, 254, 204, 115, 60, 207, 11, 188,
            200, 75, 92, 174, 77, 198, 101, 153, 113, 69, 102, 92, 149, 25, 215, 100, 198, 117,
            153, 113, 67, 102, 252, 34, 51, 126, 149, 25, 191, 201, 140, 155, 50, 227, 150, 204,
            248, 93, 102, 220, 150, 25, 119, 100, 198, 93, 153, 209, 26, 252, 179, 24, 127, 232,
            153, 44, 198, 159, 122, 38, 139, 113, 79, 207, 100, 49, 238, 235, 153, 44, 198, 3, 61,
            147, 197, 120, 168, 103, 178, 24, 143, 244, 76, 22, 227, 177, 158, 201, 98, 60, 209,
            51, 89, 140, 167, 122, 38, 139, 241, 76, 207, 100, 49, 158, 235, 153, 44, 198, 11, 61,
            147, 197, 120, 169, 103, 178, 24, 175, 244, 76, 22, 99, 181, 118, 193, 198, 206, 228,
            96, 113, 50, 94, 219, 179, 177, 51, 57, 88, 156, 140, 55, 246, 108, 236, 76, 14, 22,
            39, 227, 173, 61, 27, 59, 147, 131, 197, 201, 248, 203, 158, 141, 157, 201, 193, 226,
            100, 188, 179, 103, 99, 103, 114, 176, 56, 25, 127, 219, 179, 177, 51, 57, 88, 156,
            140, 247, 246, 108, 236, 76, 14, 22, 39, 227, 131, 61, 27, 59, 147, 131, 197, 201, 248,
            104, 207, 198, 206, 228, 96, 113, 50, 62, 217, 179, 177, 51, 57, 88, 156, 140, 207,
            246, 108, 236, 76, 14, 22, 39, 227, 31, 123, 54, 118, 38, 7, 139, 147, 241, 197, 158,
            141, 157, 201, 193, 226, 100, 252, 107, 207, 198, 206, 228, 96, 113, 50, 254, 179, 103,
            99, 103, 114, 176, 56, 25, 125, 237, 6, 23, 92, 178, 113, 197, 206, 45, 38, 183, 57,
            184, 195, 226, 46, 39, 247, 24, 95, 221, 231, 130, 75, 54, 174, 216, 185, 197, 228, 54,
            7, 119, 88, 220, 229, 228, 30, 99, 211, 125, 46, 184, 100, 227, 138, 157, 91, 76, 110,
            115, 112, 103, 179, 125, 3, 230, 18, 17, 53,
        ];
        let out = inflate::zlib_decompress(comp).unwrap();
        assert_eq!(out.len(), 2400);
        for i in 0..300usize {
            let v = f64::from_le_bytes(out[i * 8..i * 8 + 8].try_into().unwrap());
            assert_eq!(v, i as f64 * 0.5);
        }
    }

    #[test]
    fn malformed_input_never_panics() {
        let bin = binary_fbx(7400);
        for cut in 0..bin.len() {
            let _ = import_fbx(&bin[..cut], ImportOptions::default());
        }
        let mut state = 0x1234_5678u32;
        for _ in 0..500 {
            let mut mutated = bin.clone();
            for _ in 0..8 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let idx = (state as usize) % mutated.len();
                mutated[idx] = (state >> 16) as u8;
            }
            let _ = import_fbx(&mutated, ImportOptions::default());
        }
        for cut in 0..ASCII_FBX.len() {
            let _ = import_fbx(&ASCII_FBX.as_bytes()[..cut], ImportOptions::default());
        }
        for cut in 0..USDA.len() {
            let _ = import_usda(&USDA[..cut], ImportOptions::default());
        }
        assert!(import_fbx(b"not an fbx at all", ImportOptions::default()).is_err());
        assert!(import_fbx(b"", ImportOptions::default()).is_err());
    }

    const FBX_HIERARCHY_BLEND: &str = r#"
FBXHeaderExtension:  {
    FBXVersion: 7400
}
Objects:  {
    Geometry: 100, "Geometry::Face", "Mesh" {
        Vertices: *12 {
            a: 0,0,0, 1,0,0, 1,1,0, 0,1,0
        }
        PolygonVertexIndex: *5 {
            a: 0,1,2,-4
        }
    }
    Geometry: 110, "Geometry::SmileShape", "Shape" {
        Vertices: *6 {
            a: 0.1,0.2,0, 0.9,0.2,0
        }
        Indexes: *2 {
            a: 0,1
        }
        Normals: *6 {
            a: 0,0,1, 0,0,1
        }
    }
    Model: 200, "Model::Root", "Null" {
        Properties70:  {
            P: "Lcl Translation", "Lcl Translation", "", "A",10,20,30
        }
    }
    Model: 201, "Model::Face", "Mesh" {
        Properties70:  {
            P: "Lcl Translation", "Lcl Translation", "", "A",1,2,3
            P: "Lcl Rotation", "Lcl Rotation", "", "A",0,45,0
            P: "Lcl Scaling", "Lcl Scaling", "", "A",2,2,2
        }
    }
    Deformer: 300, "Deformer::Blend", "BlendShape" {
    }
    SubDeformer: 310, "SubDeformer::Smile", "BlendShapeChannel" {
        Properties70:  {
            P: "DeformPercent", "double", "Number", "",50
        }
    }
}
Connections:  {
    C: "OO",200,0
    C: "OO",201,200
    C: "OO",100,201
    C: "OO",300,100
    C: "OO",310,300
    C: "OO",110,310
}
"#;

    #[test]
    fn fbx_hierarchy_and_blend_shape_reconstructed() {
        let scene = import_fbx(FBX_HIERARCHY_BLEND.as_bytes(), ImportOptions::default()).unwrap();
        assert_eq!(scene.meshes.len(), 1, "shape geometry is not a mesh");
        assert_eq!(scene.nodes.len(), 2);
        let root = &scene.nodes[0];
        let face = &scene.nodes[1];
        assert_eq!(root.translation, [10.0, 20.0, 30.0]);
        assert_eq!(face.parent, Some(0));
        assert_eq!(root.children, vec![1]);
        assert_eq!(face.translation, [1.0, 2.0, 3.0]);
        assert_eq!(face.rotation_deg, [0.0, 45.0, 0.0]);
        assert_eq!(face.scale, [2.0, 2.0, 2.0]);
        assert_eq!(face.mesh, Some(0));
        // Blend shape: deltas vs base vertices 0 and 1.
        assert_eq!(scene.blend_shapes.len(), 1);
        let shape = &scene.blend_shapes[0];
        assert_eq!(shape.mesh, Some(0));
        assert_eq!(shape.indices, vec![0, 1]);
        assert!((shape.weight - 0.5).abs() < 1e-6);
        assert!((shape.position_deltas[0][0] - 0.1).abs() < 1e-6);
        assert!((shape.position_deltas[0][1] - 0.2).abs() < 1e-6);
        assert!((shape.position_deltas[1][0] + 0.1).abs() < 1e-6);
        // Draw meshes carry morph target + node index.
        let (draw, _warnings) = scene.to_draw_meshes();
        assert_eq!(draw[0].node, 1);
        assert_eq!(draw[0].morph_targets.len(), 1);
        assert_eq!(draw[0].morph_targets[0].pos_deltas.len(), 4);
        assert!((draw[0].morph_targets[0].pos_deltas[1][1] - 0.2).abs() < 1e-6);
        assert_eq!(draw[0].morph_targets[0].pos_deltas[2], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn usda_hierarchy_and_blend_shape_extracted() {
        let usda = r#"#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "Root"
{
    double3 xformOp:translate = (1, 2, 3)
    def Mesh "Face"
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        def BlendShape "Smile"
        {
            vector3f[] offsets = [(0.1, 0.2, 0), (-0.1, 0.2, 0)]
            int[] pointIndices = [0, 1]
        }
    }
    def SkelAnimation "Anim"
    {
        float[] blendShapeWeights = [0.75]
    }
}
"#;
        let scene = import_usda(usda, ImportOptions::default()).unwrap();
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.nodes.len(), 4);
        assert_eq!(scene.nodes[0].translation, [1.0, 2.0, 3.0]);
        let face = scene.nodes.iter().find(|n| n.name == "Face").unwrap();
        assert_eq!(face.parent, Some(0));
        assert_eq!(face.mesh, Some(0));
        assert_eq!(scene.blend_shapes.len(), 1);
        let shape = &scene.blend_shapes[0];
        assert_eq!(shape.mesh, Some(0));
        assert_eq!(shape.indices, vec![0, 1]);
        assert!((shape.position_deltas[0][1] - 0.2).abs() < 1e-6);
        assert!((shape.weight - 0.75).abs() < 1e-6);
        let (draw, _) = scene.to_draw_meshes();
        assert_eq!(draw[0].morph_targets.len(), 1);
    }
}

/// Structural summary of a binary USDC/crate file via the Wave A
/// reader, with the value-decoding blocker stated plainly.
pub fn usdc_structural_summary(name: &str, bytes: &[u8]) -> String {
    let config = crate::usdc::UsdcConfig::for_tier(crate::tier_cost::Tier::Medium);
    let mut cost = crate::tier_cost::FrameCost::new();
    match crate::usdc::parse_crate(bytes, &config, &mut cost) {
        Ok(layer) => format!(
            "import {name}: USDC {}.{}.{} structural parse ok ({} tokens, {} fields, {} specs)              but scene import blocked: value-rep decoding + composition not implemented —              re-export as .usda for scene import today",
            layer.version.0,
            layer.version.1,
            layer.version.2,
            layer.tokens.len(),
            layer.field_token_indices.len(),
            layer.specs.len()
        ),
        Err(e) => format!("import {name}: USDC structural parse failed: {e:?}"),
    }
}
