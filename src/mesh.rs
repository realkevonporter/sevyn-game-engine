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

/// One drawable primitive in model space (node transforms baked).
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
}

impl Model {
    pub fn triangle_count(&self) -> usize {
        self.meshes.iter().map(|m| m.triangle_count()).sum()
    }
    pub fn vertex_count(&self) -> usize {
        self.meshes.iter().map(|m| m.vertices.len()).sum()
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
    let m = mat_mul(&mat_translation(pos), &mat_rotation_y(rot_y));
    let m = mat_mul(&m, &mat_rotation_x(rot_x));
    mat_mul(&m, &mat_scale(scale))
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera3d {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_degrees: f32,
    pub near: f32,
    pub far: f32,
}

impl Camera3d {
    /// Runner follow camera: behind/above the player looking
    /// down -Z, FOV from the sim (speed kick included by caller).
    pub fn runner(player_x: f32, fov_degrees: f32) -> Self {
        Camera3d {
            eye: [player_x * 0.45, 5.4, 8.6],
            target: [player_x * 0.45, 0.9, -12.0],
            fov_degrees,
            near: 0.1,
            far: 220.0,
        }
    }
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = mat_look_at(self.eye, self.target, [0.0, 1.0, 0.0]);
        let proj = mat_perspective(self.fov_degrees.to_radians(), aspect, self.near, self.far);
        mat_mul(&proj, &view)
    }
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
