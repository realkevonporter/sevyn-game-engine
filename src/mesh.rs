//! 3D mesh/model types + transform math (slice 4).
//!
//! The glTF loader (gltf.rs) produces a `Model`: node hierarchy
//! already flattened into world-space `DrawMesh`es (positions and
//! normals transformed by each node's world matrix), each with a
//! PBR base-colour factor and an optional decoded texture. The
//! wgpu backend draws these with a depth buffer and a
//! directional+ambient lighting model; the TS API mirrors the
//! shapes (Model/MeshInstance/Scene3d in ts/engine.ts).
//!
//! Matrices are column-major [f32; 16] (glTF/WGSL convention):
//! m[col * 4 + row]. glTF is right-handed, +Y up, -Z forward;
//! the Runner world matches (camera at +Z looking down -Z).

/// One vertex: position, normal, uv. Colour comes from the
/// material factor * texture in the shader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// Decoded RGBA8 texture (row-major, top row first).
#[derive(Clone, Debug, PartialEq)]
pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Source label for inspectors ("coin.png", "embedded image 0").
    pub name: String,
}

impl TextureImage {
    pub fn solid(r: u8, g: u8, b: u8, a: u8, name: &str) -> Self {
        TextureImage {
            width: 1,
            height: 1,
            rgba: vec![r, g, b, a],
            name: name.to_string(),
        }
    }
}

/// glTF alphaMode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

/// One morph target: per-vertex position/normal deltas.
#[derive(Clone, Debug, PartialEq)]
pub struct MorphTarget {
    pub name: String,
    pub pos_deltas: Vec<[f32; 3]>,
    pub normal_deltas: Vec<[f32; 3]>,
}

/// One drawable primitive. For static meshes vertices are in
/// model space (node transforms baked, slice 4). For skinned
/// meshes vertices stay in bind/model space and `joints`/
/// `joint_weights` + `skin` drive CPU skinning in
/// Model::posed_meshes; morph targets blend on top.
#[derive(Clone, Debug)]
pub struct DrawMesh {
    pub name: String,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    /// PBR baseColorFactor (linear-ish sRGB values as authored).
    pub base_color: [f32; 4],
    pub texture: Option<TextureImage>,
    pub double_sided: bool,
    /// Material name from the asset, for the inspector.
    pub material_name: String,
    // --- PBR (engine completion) ---
    pub metallic: f32,
    pub roughness: f32,
    /// metallicRoughnessTexture (G=roughness, B=metallic).
    pub metallic_roughness_texture: Option<TextureImage>,
    pub normal_texture: Option<TextureImage>,
    pub normal_scale: f32,
    pub emissive: [f32; 3],
    pub emissive_texture: Option<TextureImage>,
    /// Per-instance colour slot (Underground slice): 0 = none,
    /// 1 = "paint" material (instance paint colour replaces
    /// albedo), 2 = "neon" material (instance neon colour is
    /// the emissive). Set by the glTF loader from material name.
    pub paint_slot: u8,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    // --- Skinning / morphs ---
    /// Per-vertex joint indices (JOINTS_0), empty when unskinned.
    pub joints: Vec<[u16; 4]>,
    /// Per-vertex joint weights (WEIGHTS_0).
    pub joint_weights: Vec<[f32; 4]>,
    /// Index into Model.skins, when skinned.
    pub skin: Option<usize>,
    pub morph_targets: Vec<MorphTarget>,
    /// Node carrying this mesh (morph weights live on the node).
    pub node: usize,
    /// True when vertices are bind-pose model space (skinned or
    /// morphed): posed_meshes must transform them, the static
    /// flatten did not bake the node transform.
    pub dynamic: bool,
}

impl DrawMesh {
    pub fn is_skinned(&self) -> bool {
        self.skin.is_some() && !self.joints.is_empty()
    }
}

impl DrawMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Bounds {
    pub fn empty() -> Self {
        Bounds {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }
    pub fn grow(&mut self, p: [f32; 3]) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(p[i]);
            self.max[i] = self.max[i].max(p[i]);
        }
    }
    pub fn is_empty(&self) -> bool {
        !self.min[0].is_finite()
    }
    pub fn center(&self) -> [f32; 3] {
        [
            (self.min[0] + self.max[0]) / 2.0,
            (self.min[1] + self.max[1]) / 2.0,
            (self.min[2] + self.max[2]) / 2.0,
        ]
    }
    pub fn size(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }
    /// Bounding-sphere radius around the centre (camera framing).
    pub fn radius(&self) -> f32 {
        let s = self.size();
        ((s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) / 4.0)
            .sqrt()
            .max(0.001)
    }
}

/// A loaded model: flattened meshes + honesty metadata. Anything
/// the loader could not honour (skinning, animation, morph
/// targets, unsupported extensions) is named in `warnings` —
/// never silently faked.
/// One scene node: rest pose + hierarchy + attachments.
#[derive(Clone, Debug)]
pub struct NodeDef {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub rest: crate::anim::NodePose,
    /// Default morph weights (node.weights or mesh.weights).
    pub morph_weights: Vec<f32>,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    pub meshes: Vec<DrawMesh>,
    pub bounds: Bounds,
    pub warnings: Vec<String>,
    /// glTF camera found in the scene, if any (name, fov degrees).
    pub camera: Option<(String, f32)>,
    pub node_count: usize,
    pub material_count: usize,
    pub texture_count: usize,
    // --- Animation / lights (engine completion) ---
    pub nodes: Vec<NodeDef>,
    pub skins: Vec<crate::anim::Skin>,
    pub animations: Vec<crate::anim::AnimationClip>,
    /// KHR_lights_punctual lights placed in model space.
    pub lights: crate::light::SceneLights,
    pub has_lights: bool,
}

impl Model {
    pub fn triangle_count(&self) -> usize {
        self.meshes.iter().map(|m| m.triangle_count()).sum()
    }
    pub fn vertex_count(&self) -> usize {
        self.meshes.iter().map(|m| m.vertices.len()).sum()
    }
    pub fn is_animated(&self) -> bool {
        !self.animations.is_empty() || !self.skins.is_empty()
    }
    pub fn clip_index(&self, name: &str) -> Option<usize> {
        self.animations.iter().position(|c| c.name == name)
    }
    pub fn rest_poses(&self) -> Vec<crate::anim::NodePose> {
        self.nodes.iter().map(|n| n.rest).collect()
    }
    pub fn rest_weights(&self) -> Vec<Vec<f32>> {
        self.nodes.iter().map(|n| n.morph_weights.clone()).collect()
    }
    pub fn parents(&self) -> Vec<Option<usize>> {
        self.nodes.iter().map(|n| n.parent).collect()
    }

    /// Evaluate a mixer pose into draw meshes: static meshes
    /// pass through (node transform already baked); dynamic
    /// (skinned/morphed) meshes get morph blending then CPU
    /// skinning, or the node's world transform when morphed
    /// but unskinned. `extra_morph` overrides morph weights on
    /// every dynamic mesh's node (editor sliders / gameplay).
    pub fn posed_meshes(
        &self,
        mixer: &crate::anim::AnimationMixer,
        extra_morph: Option<&[f32]>,
    ) -> Vec<DrawMesh> {
        let rest = self.rest_poses();
        let rest_w = self.rest_weights();
        let (poses, mut weights) = mixer.evaluate(&self.animations, &rest, &rest_w);
        if let Some(extra) = extra_morph {
            for w in weights.iter_mut() {
                for (i, v) in extra.iter().enumerate() {
                    if i < w.len() {
                        w[i] = *v;
                    }
                }
            }
        }
        let world = crate::anim::world_matrices(&poses, &self.parents());
        let joint_mats: Vec<Vec<Mat4>> = self
            .skins
            .iter()
            .map(|skin| crate::anim::joint_matrices(skin, &world))
            .collect();
        self.meshes
            .iter()
            .map(|mesh| {
                if !mesh.dynamic {
                    return mesh.clone();
                }
                let mut posed = mesh.clone();
                let node_weights: &[f32] =
                    weights.get(mesh.node).map(|w| w.as_slice()).unwrap_or(&[]);
                let skin_mats = mesh.skin.and_then(|s| joint_mats.get(s));
                let node_world = world.get(mesh.node).copied().unwrap_or_else(mat_identity);
                for (vi, vertex) in posed.vertices.iter_mut().enumerate() {
                    let mut pos = vertex.pos;
                    let mut normal = vertex.normal;
                    // Morph blend first (bind space), then skin.
                    for (ti, target) in mesh.morph_targets.iter().enumerate() {
                        let w = node_weights.get(ti).copied().unwrap_or(0.0);
                        if w == 0.0 {
                            continue;
                        }
                        if let Some(d) = target.pos_deltas.get(vi) {
                            pos = [pos[0] + d[0] * w, pos[1] + d[1] * w, pos[2] + d[2] * w];
                        }
                        if let Some(d) = target.normal_deltas.get(vi) {
                            normal = [
                                normal[0] + d[0] * w,
                                normal[1] + d[1] * w,
                                normal[2] + d[2] * w,
                            ];
                        }
                    }
                    normal = normalize(normal);
                    if let (Some(mats), Some(joints), Some(jw)) =
                        (skin_mats, mesh.joints.get(vi), mesh.joint_weights.get(vi))
                    {
                        let (p, n) = crate::anim::skin_vertex(pos, normal, *joints, *jw, mats);
                        vertex.pos = p;
                        vertex.normal = n;
                    } else {
                        vertex.pos = mat_transform_point(&node_world, pos);
                        vertex.normal = mat_transform_dir(&node_world, normal);
                    }
                }
                posed.dynamic = false;
                posed
            })
            .collect()
    }

    /// GPU-skinning pair (increment 2): bind-pose meshes
    /// (morph deltas applied CPU-side in bind space, node
    /// transform applied to unskinned dynamic meshes) plus
    /// per-skin joint palettes for MeshDraw.skin_palettes.
    /// Skinned vertices stay bind-space; the vertex shader
    /// skins them (wgpu_backend bone_palette). Poses come
    /// from the mixer; use evaluate_samples + a mixer built
    /// from graph samples for state-machine driven poses.
    pub fn gpu_skin_meshes(
        &self,
        mixer: &crate::anim::AnimationMixer,
        extra_morph: Option<&[f32]>,
    ) -> (Vec<DrawMesh>, Vec<Vec<Mat4>>) {
        let rest = self.rest_poses();
        let rest_w = self.rest_weights();
        let (poses, mut weights) = mixer.evaluate(&self.animations, &rest, &rest_w);
        if let Some(extra) = extra_morph {
            for w in weights.iter_mut() {
                for (i, v) in extra.iter().enumerate() {
                    if i < w.len() {
                        w[i] = *v;
                    }
                }
            }
        }
        let world = crate::anim::world_matrices(&poses, &self.parents());
        let palettes: Vec<Vec<Mat4>> = self
            .skins
            .iter()
            .map(|skin| crate::anim::joint_matrices(skin, &world))
            .collect();
        let meshes = self
            .meshes
            .iter()
            .map(|mesh| {
                if !mesh.dynamic {
                    return mesh.clone();
                }
                let mut posed = mesh.clone();
                let node_weights: &[f32] =
                    weights.get(mesh.node).map(|w| w.as_slice()).unwrap_or(&[]);
                let node_world = world.get(mesh.node).copied().unwrap_or_else(mat_identity);
                for (vi, vertex) in posed.vertices.iter_mut().enumerate() {
                    let mut pos = vertex.pos;
                    let mut normal = vertex.normal;
                    for (ti, target) in mesh.morph_targets.iter().enumerate() {
                        let w = node_weights.get(ti).copied().unwrap_or(0.0);
                        if w == 0.0 {
                            continue;
                        }
                        if let Some(d) = target.pos_deltas.get(vi) {
                            pos = [pos[0] + d[0] * w, pos[1] + d[1] * w, pos[2] + d[2] * w];
                        }
                        if let Some(d) = target.normal_deltas.get(vi) {
                            normal = [
                                normal[0] + d[0] * w,
                                normal[1] + d[1] * w,
                                normal[2] + d[2] * w,
                            ];
                        }
                    }
                    normal = normalize(normal);
                    if mesh.is_skinned() {
                        // Bind space; GPU palette does the rest.
                        vertex.pos = pos;
                        vertex.normal = normal;
                    } else {
                        vertex.pos = mat_transform_point(&node_world, pos);
                        vertex.normal = mat_transform_dir(&node_world, normal);
                    }
                }
                posed.dynamic = false;
                posed
            })
            .collect();
        (meshes, palettes)
    }
}

// ---------------------------------------------------------------------
// Mat4 — column-major
// ---------------------------------------------------------------------

pub type Mat4 = [f32; 16];

pub fn mat_identity() -> Mat4 {
    [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

/// a * b (apply b first, then a).
pub fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    out
}

pub fn mat_transform_point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

/// Direction transform (no translation), renormalized. Uses the
/// upper 3x3 directly — correct for rotation + uniform scale;
/// non-uniform scale skews normals slightly (documented limit,
/// same tradeoff many small engines make).
pub fn mat_transform_dir(m: &Mat4, d: [f32; 3]) -> [f32; 3] {
    let v = [
        m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
        m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
        m[2] * d[0] + m[6] * d[1] + m[10] * d[2],
    ];
    normalize(v)
}

pub fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1e-8 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// glTF node transform: T * R * S, quaternion [x, y, z, w].
pub fn mat_from_trs(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> Mat4 {
    let [x, y, z, w] = q;
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    // Rotation columns, each scaled by the matching scale axis.
    [
        (1.0 - (yy + zz)) * s[0],
        (xy + wz) * s[0],
        (xz - wy) * s[0],
        0.0,
        (xy - wz) * s[1],
        (1.0 - (xx + zz)) * s[1],
        (yz + wx) * s[1],
        0.0,
        (xz + wy) * s[2],
        (yz - wx) * s[2],
        (1.0 - (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

pub fn mat_translation(t: [f32; 3]) -> Mat4 {
    mat_from_trs(t, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
}

pub fn mat_rotation_y(radians: f32) -> Mat4 {
    let half = radians / 2.0;
    mat_from_trs(
        [0.0, 0.0, 0.0],
        [0.0, half.sin(), 0.0, half.cos()],
        [1.0, 1.0, 1.0],
    )
}

pub fn mat_rotation_x(radians: f32) -> Mat4 {
    let half = radians / 2.0;
    mat_from_trs(
        [0.0, 0.0, 0.0],
        [half.sin(), 0.0, 0.0, half.cos()],
        [1.0, 1.0, 1.0],
    )
}

pub fn mat_scale(s: f32) -> Mat4 {
    mat_from_trs([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [s, s, s])
}

/// Instance transform from the wire protocol / TS API:
/// translate * rotY * rotX * uniform scale.
pub fn mat_instance(pos: [f32; 3], rot_y: f32, rot_x: f32, scale: f32) -> Mat4 {
    mat_instance_full(pos, rot_y, rot_x, 0.0, scale)
}

/// Full instance transform with roll: translate * rotY (heading)
/// * rotX (pitch) * rotZ (roll, local) * uniform scale. A car
/// authored nose +Z pitches/rolls in its own frame under any
/// heading — suspension attitude rides this.
pub fn mat_instance_full(pos: [f32; 3], rot_y: f32, rot_x: f32, rot_z: f32, scale: f32) -> Mat4 {
    let m = mat_mul(&mat_translation(pos), &mat_rotation_y(rot_y));
    let m = mat_mul(&m, &mat_rotation_x(rot_x));
    let m = mat_mul(&m, &mat_rotation_z(rot_z));
    mat_mul(&m, &mat_scale(scale))
}

/// Instance transform with non-uniform scale (city buildings,
/// road tiles): translate * rotY * rotX * rotZ * scale3.
/// Normals skew slightly under non-uniform scale (documented
/// limit in mat_transform_dir).
pub fn mat_instance_scale3(
    pos: [f32; 3],
    rot_y: f32,
    rot_x: f32,
    rot_z: f32,
    scale: [f32; 3],
) -> Mat4 {
    let m = mat_mul(&mat_translation(pos), &mat_rotation_y(rot_y));
    let m = mat_mul(&m, &mat_rotation_x(rot_x));
    let m = mat_mul(&m, &mat_rotation_z(rot_z));
    mat_mul(
        &m,
        &mat_from_trs([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], scale),
    )
}

pub fn mat_rotation_z(radians: f32) -> Mat4 {
    let half = radians / 2.0;
    mat_from_trs(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, half.sin(), half.cos()],
        [1.0, 1.0, 1.0],
    )
}

/// Right-handed look-at view matrix.
pub fn mat_look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Mat4 {
    let f = normalize(sub(target, eye));
    let s = normalize(cross(f, up));
    let u = cross(s, f);
    [
        s[0],
        u[0],
        -f[0],
        0.0,
        s[1],
        u[1],
        -f[1],
        0.0,
        s[2],
        u[2],
        -f[2],
        0.0,
        -(s[0] * eye[0] + s[1] * eye[1] + s[2] * eye[2]),
        -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]),
        f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2],
        1.0,
    ]
}

/// Perspective projection, WebGPU clip space (z in [0, 1]).
pub fn mat_perspective(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y_radians / 2.0).tan();
    let mut m = [0f32; 16];
    m[0] = f / aspect.max(0.01);
    m[5] = f;
    m[10] = far / (near - far);
    m[11] = -1.0;
    m[14] = (near * far) / (near - far);
    m
}

/// Orbit camera for the model viewer / showcase: yaw/pitch around
/// a target at `distance`. Returns (eye, view matrix).
pub fn orbit_eye(target: [f32; 3], yaw: f32, pitch: f32, distance: f32) -> [f32; 3] {
    let pitch = pitch.clamp(-1.45, 1.45);
    [
        target[0] + distance * pitch.cos() * yaw.sin(),
        target[1] + distance * pitch.sin(),
        target[2] + distance * pitch.cos() * yaw.cos(),
    ]
}

/// Camera description carried on the wire for mesh rendering.
/// Matches the Runner follow camera by default so glTF coins sit
/// in the same world as the draw-list track.
/// Camera description carried on the wire for mesh rendering.
/// Matches the Runner follow camera by default so glTF coins sit
/// in the same world as the draw-list track.
///
/// Slice B decision (velocity buffer): previous-frame camera
/// lives ON Camera3d as `prev_eye`/`prev_target` (both None =
/// static camera, prev view-proj == current). FOV/near/far are
/// shared with the previous frame (a one-frame FOV kick smearing
/// is negligible and the wire format stays small). Old callers
/// keep compiling via `Camera3d::new(..)` / `..Default::default()`
/// / `with_prev(..)`; struct literals must name the new fields
/// or use one of those helpers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera3d {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_degrees: f32,
    pub near: f32,
    pub far: f32,
    /// Previous frame eye (velocity buffer); None = same as eye.
    pub prev_eye: Option<[f32; 3]>,
    /// Previous frame target; None = same as target.
    pub prev_target: Option<[f32; 3]>,
}

impl Default for Camera3d {
    fn default() -> Self {
        Camera3d {
            eye: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 62.0,
            near: 0.1,
            far: 400.0,
            prev_eye: None,
            prev_target: None,
        }
    }
}

impl Camera3d {
    pub fn new(eye: [f32; 3], target: [f32; 3], fov_degrees: f32) -> Self {
        Camera3d {
            eye,
            target,
            fov_degrees,
            ..Default::default()
        }
    }

    /// Same camera with previous-frame eye/target attached
    /// (motion-blur velocity). Pass last frame's eye/target.
    pub fn with_prev(mut self, prev_eye: [f32; 3], prev_target: [f32; 3]) -> Self {
        self.prev_eye = Some(prev_eye);
        self.prev_target = Some(prev_target);
        self
    }

    /// Runner follow camera: behind/above the player looking
    /// down -Z, FOV from the sim (speed kick included by caller).
    pub fn runner(player_x: f32, fov_degrees: f32) -> Self {
        Camera3d {
            eye: [player_x * 0.45, 5.4, 8.6],
            target: [player_x * 0.45, 0.9, -12.0],
            fov_degrees,
            near: 0.1,
            far: 220.0,
            prev_eye: None,
            prev_target: None,
        }
    }
    pub fn view_matrix(&self) -> Mat4 {
        mat_look_at(self.eye, self.target, [0.0, 1.0, 0.0])
    }
    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        mat_perspective(self.fov_degrees.to_radians(), aspect, self.near, self.far)
    }
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        mat_mul(&self.proj_matrix(aspect), &self.view_matrix())
    }
    /// Previous frame view-projection (prev eye/target, same
    /// projection). Equals view_proj when no prev was supplied,
    /// so static objects get exactly camera-motion velocity and
    /// a fully static scene gets exactly zero.
    pub fn prev_view_proj(&self, aspect: f32) -> Mat4 {
        let eye = self.prev_eye.unwrap_or(self.eye);
        let target = self.prev_target.unwrap_or(self.target);
        let view = mat_look_at(eye, target, [0.0, 1.0, 0.0]);
        mat_mul(&self.proj_matrix(aspect), &view)
    }
    pub fn has_prev(&self) -> bool {
        self.prev_eye.is_some() || self.prev_target.is_some()
    }
}

/// Homogeneous clip-space point: m * (p, 1), no w divide.
/// Velocity buffer math needs both clip positions raw.
pub fn mat_clip_point(m: &Mat4, p: [f32; 3]) -> [f32; 4] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
        m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15],
    ]
}

/// Screen-space velocity in NDC units: current NDC xy minus
/// previous NDC xy (SPEC velocity attachment, Rg16Float).
/// Exactly zero when current == previous (static object +
/// static camera); camera-motion-only when the object is static
/// but the camera moved. Previous position behind the camera
/// (w <= 0) yields zero rather than a mirrored smear. The
/// fs_mesh shader mirrors this formula exactly.
pub fn velocity_ndc(cur_clip: [f32; 4], prev_clip: [f32; 4]) -> [f32; 2] {
    if cur_clip[3] <= 1e-6 || prev_clip[3] <= 1e-6 {
        return [0.0, 0.0];
    }
    [
        cur_clip[0] / cur_clip[3] - prev_clip[0] / prev_clip[3],
        cur_clip[1] / cur_clip[3] - prev_clip[1] / prev_clip[3],
    ]
}

/// General 4x4 inverse (adjugate). Used for inverse bind
/// matrices when authoring rigged assets; returns identity for
/// singular matrices (caller-visible via det check in tests).
pub fn mat_inverse(m: &Mat4) -> Mat4 {
    // Row-major view for the cofactor math.
    let a = |r: usize, c: usize| m[c * 4 + r];
    let det3 = |m00: f32,
                m01: f32,
                m02: f32,
                m10: f32,
                m11: f32,
                m12: f32,
                m20: f32,
                m21: f32,
                m22: f32| {
        m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20)
            + m02 * (m10 * m21 - m11 * m20)
    };
    let mut cof = [[0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let rows: Vec<usize> = (0..4).filter(|&x| x != r).collect();
            let cols: Vec<usize> = (0..4).filter(|&x| x != c).collect();
            let minor = det3(
                a(rows[0], cols[0]),
                a(rows[0], cols[1]),
                a(rows[0], cols[2]),
                a(rows[1], cols[0]),
                a(rows[1], cols[1]),
                a(rows[1], cols[2]),
                a(rows[2], cols[0]),
                a(rows[2], cols[1]),
                a(rows[2], cols[2]),
            );
            cof[r][c] = if (r + c) % 2 == 0 { minor } else { -minor };
        }
    }
    let det = a(0, 0) * cof[0][0] + a(0, 1) * cof[0][1] + a(0, 2) * cof[0][2] + a(0, 3) * cof[0][3];
    if det.abs() < 1e-12 {
        return mat_identity();
    }
    let inv_det = 1.0 / det;
    let mut out = [0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            // Inverse = transpose of cofactor matrix / det.
            out[c * 4 + r] = cof[c][r] * inv_det;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-5)
    }

    #[test]
    fn trs_transforms_points() {
        // Translate + uniform scale.
        let m = mat_from_trs([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0], [2.0, 2.0, 2.0]);
        assert!(close(
            mat_transform_point(&m, [1.0, 0.0, 0.0]),
            [3.0, 2.0, 3.0]
        ));
        // 90-degree Y rotation: +X -> -Z (right-handed).
        let r = mat_rotation_y(std::f32::consts::FRAC_PI_2);
        assert!(close(
            mat_transform_point(&r, [1.0, 0.0, 0.0]),
            [0.0, 0.0, -1.0]
        ));
        assert!(close(
            mat_transform_dir(&r, [0.0, 0.0, 1.0]),
            [1.0, 0.0, 0.0]
        ));
        // Composition order: mat_mul(a, b) applies b first.
        let composed = mat_mul(&mat_translation([10.0, 0.0, 0.0]), &mat_scale(2.0));
        assert!(close(
            mat_transform_point(&composed, [1.0, 0.0, 0.0]),
            [12.0, 0.0, 0.0]
        ));
    }

    #[test]
    fn look_at_and_perspective_project_origin_centre() {
        let cam = Camera3d {
            eye: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            fov_degrees: 60.0,
            near: 0.1,
            far: 100.0,
            prev_eye: None,
            prev_target: None,
        };
        let vp = cam.view_proj(1.0);
        // Project origin manually with w divide.
        let p = [0.0, 0.0, 0.0];
        let clip = [
            vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12],
            vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13],
            vp[2] * p[0] + vp[6] * p[1] + vp[10] * p[2] + vp[14],
            vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15],
        ];
        assert!(
            clip[0].abs() < 1e-5 && clip[1].abs() < 1e-5,
            "centred: {clip:?}"
        );
        let z = clip[2] / clip[3];
        assert!(z > 0.0 && z < 1.0, "WebGPU z in [0,1]: {z}");
        // A point above centre projects to +Y in NDC.
        let up = mat_transform_point(&vp, [0.0, 1.0, 0.0]);
        assert!(up[1] > 0.0);
    }

    #[test]
    fn prev_view_proj_defaults_to_current() {
        let cam = Camera3d::new([0.0, 1.0, 6.0], [0.0, 0.0, 0.0], 60.0);
        assert!(!cam.has_prev());
        assert_eq!(cam.prev_view_proj(1.5), cam.view_proj(1.5));
        let moved = cam.with_prev([1.0, 1.0, 6.0], [1.0, 0.0, 0.0]);
        assert!(moved.has_prev());
        assert_ne!(moved.prev_view_proj(1.5), moved.view_proj(1.5));
        // A world point straight ahead of the prev camera sits
        // left of centre in the current (right-shifted) frame.
        let p = mat_transform_point(&moved.view_proj(1.0), [1.0, 0.0, 0.0]);
        assert!(p[0] > 0.0, "point right of new centre: {p:?}");
    }

    #[test]
    fn velocity_zero_static_nonzero_moving() {
        let cam = Camera3d::new([0.0, 1.0, 8.0], [0.0, 0.0, 0.0], 60.0);
        let vp = cam.view_proj(1.5);
        let at = |pos: [f32; 3]| {
            mat_clip_point(
                &mat_mul(&vp, &mat_instance(pos, 0.0, 0.0, 1.0)),
                [0.0, 0.0, 0.0],
            )
        };
        // Static object + static camera: exactly zero.
        assert_eq!(
            velocity_ndc(at([0.0, 0.0, 0.0]), at([0.0, 0.0, 0.0])),
            [0.0, 0.0]
        );
        // Object moved +X: positive NDC x velocity, ~no y.
        let v = velocity_ndc(at([0.5, 0.0, 0.0]), at([0.0, 0.0, 0.0]));
        assert!(v[0] > 0.02 && v[1].abs() < 0.01, "moving +X velocity {v:?}");
        // Static object, camera moved +X: world appears to move
        // -X on screen (camera-motion velocity, correct sign).
        let moved_cam = cam.with_prev([-0.5, 1.0, 8.0], [-0.5, 0.0, 0.0]);
        let cur = mat_clip_point(&moved_cam.view_proj(1.5), [0.0, 0.0, 0.0]);
        let prev = mat_clip_point(&moved_cam.prev_view_proj(1.5), [0.0, 0.0, 0.0]);
        let v = velocity_ndc(cur, prev);
        assert!(v[0] < -0.02, "camera-motion velocity {v:?}");
        // Object moving WITH the camera (player car): prev world
        // pos shifted by the same -0.5 the camera came from, so
        // screen velocity cancels to ~zero — car sharp, world
        // smears, from per-object velocity alone.
        let car_cur = mat_clip_point(&moved_cam.view_proj(1.5), [0.0, 0.0, 0.0]);
        let car_prev = mat_clip_point(&moved_cam.prev_view_proj(1.5), [-0.5, 0.0, 0.0]);
        let v = velocity_ndc(car_cur, car_prev);
        assert!(
            v[0].abs() < 0.005 && v[1].abs() < 0.005,
            "car-relative velocity {v:?}"
        );
    }

    #[test]
    fn bounds_and_orbit() {
        let mut b = Bounds::empty();
        b.grow([-1.0, 0.0, -2.0]);
        b.grow([3.0, 2.0, 2.0]);
        assert_eq!(b.center(), [1.0, 1.0, 0.0]);
        assert_eq!(b.size(), [4.0, 2.0, 4.0]);
        let eye = orbit_eye([0.0, 0.0, 0.0], 0.0, 0.0, 5.0);
        assert!(close(eye, [0.0, 0.0, 5.0]));
        let eye = orbit_eye([0.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2, 0.0, 5.0);
        assert!(close(eye, [5.0, 0.0, 0.0]));
    }
}
