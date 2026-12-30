//! Ray tracing (Wave 8, 2026-12-30): build now, prove on RTX later.
//!
//! Kevon's call: "Build ray tracing code now, prove it later when we
//! have RTX hardware." This module is the zero-dependency core; the
//! wgpu/Vulkan half lives in `raytrace_gpu.rs` (feature `wgpu`).
//!
//! What is real here:
//! - Capability detection + path selection ([`select_path`]): hardware
//!   ray query only when the adapter is a non-software Vulkan device
//!   exposing BOTH wgpu experimental features
//!   (`EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE` +
//!   `EXPERIMENTAL_RAY_QUERY`, present in pinned wgpu 24.0.5 /
//!   naga 24.0.0, Vulkan-only). Everything else selects the existing
//!   raster path (SSR + planar + probe GI + shadow maps) with a named
//!   reason. The GF65's GTX 1660 Ti (TU116, no RT cores) does not
//!   expose Vulkan ray-query extensions, so it lands in raster
//!   fallback by construction — and because RT is opt-in
//!   ([`RtMode::Off`] default, `SEVYN_RAYTRACING=auto|on` to enable)
//!   and no RT buffers/passes are created on the fallback path, the
//!   fallback costs exactly nothing per frame.
//! - A CPU acceleration-structure model mirroring the GPU one:
//!   one BLAS per [`DrawMesh`] (positions + indices + per-triangle
//!   material), a TLAS of instanced BLASes with affine transforms and
//!   masks, AABB BVHs at both levels, Möller–Trumbore traversal.
//!   This is both the software reference path (validation oracle for
//!   the GPU shader) and the single source of truth the GPU builder
//!   uploads from, so CPU and GPU trace the identical scene.
//! - Effect math: reflection trace, shadow-visibility (any-hit),
//!   and a single-bounce GI hemisphere sample. The WGSL compute
//!   shader ([`RT_WGSL`]) mirrors reflection + shadow exactly;
//!   GI in-shader is a 4-ray scaffold (no denoiser/temporal
//!   accumulation yet) and stays off by default.
//!
//! Honest limits (RT-unproven until RTX hardware):
//! - No frame-graph wiring yet: the GPU pass consumes per-pixel
//!   origin/normal/view buffers a coordinator must fill from the
//!   G-buffer (normal + linear-depth targets already exist) and
//!   composite over SSR. Until then nothing RT runs in
//!   `render_ops`, even on RTX hardware, unless a caller drives
//!   `raytrace_gpu::GpuRayTracer` explicitly.
//! - Opaque geometry only. wgpu/naga ray query has no candidate
//!   (any-hit) intersections, so non-opaque BLAS geometry never
//!   reports hits; alpha-blend meshes are excluded from the AS and
//!   alpha-mask meshes enter as fully opaque (alpha test not
//!   honoured). Both exclusions are counted in [`RtSceneStats`],
//!   never silent.
//! - Skinned/morphed meshes enter at bind pose (vertices as stored);
//!   per-frame BLAS refit for animation is a TODO, not faked.
//! - No denoiser, no neural anything, no cloud rental. One
//!   reflection ray / one shadow ray per pixel is the budget the
//!   shader is written for; quality scaling is the caller's
//!   resolution choice.

use crate::math3::{Mat4, Vec3};
use crate::mesh::{AlphaMode, DrawMesh};

/// Hard caps: exceeding them is a loud `Err` (caller falls back to
/// raster), never a silent truncation of the scene.
pub const MAX_RT_TRIANGLES: usize = 2_000_000;
pub const MAX_RT_INSTANCES: usize = 65_536;
/// TLAS custom indices are 24-bit in Vulkan/wgpu.
pub const MAX_RT_CUSTOM_INDEX: u32 = 0x00ff_ffff;

/// Instance mask bits (shader cull mask ANDs against these).
pub const RT_MASK_OPAQUE: u8 = 0x01;
pub const RT_MASK_SHADOW_CASTER: u8 = 0x02;
pub const RT_MASK_ALL: u8 = 0xff;

/// Ray epsilon: origins are offset along the shading normal by this
/// much and `tmin` matches, so a surface does not hit itself.
pub const RT_TMIN: f32 = 0.001;
pub const RT_NORMAL_OFFSET: f32 = 0.002;

// ---------------------------------------------------------------------
// Settings + capability + path selection
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtMode {
    /// Never trace; raster path only. The default until RTX proof.
    Off,
    /// Trace when the adapter proves capable; raster otherwise.
    Auto,
    /// Same selection as Auto today (hardware is never forced on an
    /// incapable adapter — that would be a validation error, not a
    /// feature). Kept distinct so a future "require RT" diagnostic
    /// has a name; selection treats it as Auto and reports why.
    On,
}

impl RtMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "no" => Some(RtMode::Off),
            "auto" => Some(RtMode::Auto),
            "on" | "1" | "true" | "yes" => Some(RtMode::On),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            RtMode::Off => "off",
            RtMode::Auto => "auto",
            RtMode::On => "on",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtSettings {
    pub mode: RtMode,
    pub reflections: bool,
    pub shadows: bool,
    /// Scaffold (4-ray single bounce, no denoiser): off by default.
    pub gi: bool,
    pub max_distance: f32,
    /// Reflection/shadow pass resolution scale vs the scene target.
    /// Caller-enforced; carried here so one struct is the contract.
    pub resolution_scale: f32,
}

impl Default for RtSettings {
    fn default() -> Self {
        RtSettings {
            mode: RtMode::Off,
            reflections: true,
            shadows: true,
            gi: false,
            max_distance: 300.0,
            resolution_scale: 0.5,
        }
    }
}

impl RtSettings {
    /// `SEVYN_RAYTRACING=off|auto|on` (unset/junk = Off, the safe
    /// default). Junk is not an error: a typo must never enable an
    /// unproven path or break startup.
    pub fn from_env() -> Self {
        let mut s = RtSettings::default();
        if let Ok(v) = std::env::var("SEVYN_RAYTRACING") {
            if let Some(m) = RtMode::parse(&v) {
                s.mode = m;
            }
        }
        s
    }
    pub fn any_effect(&self) -> bool {
        self.reflections || self.shadows || self.gi
    }
}

/// What the adapter actually offers, filled by `raytrace_gpu` from
/// `wgpu::Adapter::features()` + `get_info()`. Pure data here so
/// selection is unit-testable without a GPU (GF65/llvmpipe/RTX cases
/// are all just values).
#[derive(Clone, Debug, PartialEq)]
pub struct RtCapability {
    pub adapter_name: String,
    /// wgpu backend label: "Vulkan" | "Gl" | ...
    pub backend: String,
    pub software_adapter: bool,
    /// `EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE` present.
    pub accel_struct: bool,
    /// `EXPERIMENTAL_RAY_QUERY` present.
    pub ray_query: bool,
}

impl RtCapability {
    /// The GF65 as shipped: GTX 1660 Ti over Vulkan, no RT features
    /// (TU116 has no RT cores; the Vulkan driver exposes no
    /// ray-query extension for it). Used by tests + docs; the real
    /// value always comes from the live adapter.
    pub fn gf65_gtx1660ti() -> Self {
        RtCapability {
            adapter_name: "NVIDIA GeForce GTX 1660 Ti".into(),
            backend: "Vulkan".into(),
            software_adapter: false,
            accel_struct: false,
            ray_query: false,
        }
    }
    pub fn llvmpipe() -> Self {
        RtCapability {
            adapter_name: "llvmpipe".into(),
            backend: "Gl".into(),
            software_adapter: true,
            accel_struct: false,
            ray_query: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtFallbackReason {
    Disabled,
    NoEffectEnabled,
    SoftwareAdapter,
    NonVulkanBackend,
    MissingAccelStruct,
    MissingRayQuery,
}

impl RtFallbackReason {
    pub fn label(self) -> &'static str {
        match self {
            RtFallbackReason::Disabled => "ray tracing off (SEVYN_RAYTRACING unset/off)",
            RtFallbackReason::NoEffectEnabled => "no RT effect enabled",
            RtFallbackReason::SoftwareAdapter => "software adapter (llvmpipe/lavapipe)",
            RtFallbackReason::NonVulkanBackend => "non-Vulkan backend (wgpu RT is Vulkan-only)",
            RtFallbackReason::MissingAccelStruct => {
                "adapter lacks EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE"
            }
            RtFallbackReason::MissingRayQuery => "adapter lacks EXPERIMENTAL_RAY_QUERY",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtPath {
    /// Existing raster pipeline (SSR/planar/probe-GI/shadow maps).
    Raster { reason: RtFallbackReason },
    /// Vulkan ray query against BLAS/TLAS. RT-unproven until this
    /// has run on RTX hardware; selection only proves the adapter
    /// advertises the features.
    HardwareRayQuery,
}

impl RtPath {
    pub fn is_hardware(self) -> bool {
        matches!(self, RtPath::HardwareRayQuery)
    }
    /// Honest one-line status for logs/STATUS surfaces.
    pub fn label(self) -> String {
        match self {
            RtPath::Raster { reason } => {
                format!("ray-tracing: raster fallback ({})", reason.label())
            }
            RtPath::HardwareRayQuery => {
                "ray-tracing: hardware ray query selected (RT-unproven until RTX proof)".into()
            }
        }
    }
}

/// The whole selection policy in one place. Order matters: user
/// intent first, then adapter reality. Hardware is selected only
/// when every gate passes; there is no partial-RT state.
pub fn select_path(settings: &RtSettings, cap: &RtCapability) -> RtPath {
    if settings.mode == RtMode::Off {
        return RtPath::Raster {
            reason: RtFallbackReason::Disabled,
        };
    }
    if !settings.any_effect() {
        return RtPath::Raster {
            reason: RtFallbackReason::NoEffectEnabled,
        };
    }
    if cap.software_adapter {
        return RtPath::Raster {
            reason: RtFallbackReason::SoftwareAdapter,
        };
    }
    if cap.backend != "Vulkan" {
        return RtPath::Raster {
            reason: RtFallbackReason::NonVulkanBackend,
        };
    }
    if !cap.accel_struct {
        return RtPath::Raster {
            reason: RtFallbackReason::MissingAccelStruct,
        };
    }
    if !cap.ray_query {
        return RtPath::Raster {
            reason: RtFallbackReason::MissingRayQuery,
        };
    }
    RtPath::HardwareRayQuery
}

// ---------------------------------------------------------------------
// Scene model: BLAS / TLAS (CPU mirror of the GPU structures)
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtMaterial {
    pub base_color: [f32; 3],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

impl Default for RtMaterial {
    fn default() -> Self {
        RtMaterial {
            base_color: [0.8, 0.8, 0.8],
            emissive: [0.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 0.6,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Aabb {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }
    pub fn grow(&mut self, p: Vec3) {
        self.min = self.min.component_min(p);
        self.max = self.max.component_max(p);
    }
    pub fn grow_aabb(&mut self, o: Aabb) {
        if o.is_empty() {
            return;
        }
        self.grow(o.min);
        self.grow(o.max);
    }
    pub fn is_empty(&self) -> bool {
        !self.min.x.is_finite()
    }
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
    /// World bounds of this box under an affine transform (8 corners).
    pub fn transformed(&self, m: Mat4) -> Aabb {
        if self.is_empty() {
            return *self;
        }
        let mut out = Aabb::empty();
        for i in 0..8 {
            let c = Vec3::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            );
            out.grow(m.transform_point(c));
        }
        out
    }
    /// Slab test; returns entry t (may be < tmin when inside).
    pub fn ray_entry(&self, origin: Vec3, inv_dir: Vec3, tmin: f32, tmax: f32) -> Option<f32> {
        let t0 = self.min - origin;
        let t1 = self.max - origin;
        let lo = Vec3::new(
            (t0.x * inv_dir.x).min(t1.x * inv_dir.x),
            (t0.y * inv_dir.y).min(t1.y * inv_dir.y),
            (t0.z * inv_dir.z).min(t1.z * inv_dir.z),
        );
        let hi = Vec3::new(
            (t0.x * inv_dir.x).max(t1.x * inv_dir.x),
            (t0.y * inv_dir.y).max(t1.y * inv_dir.y),
            (t0.z * inv_dir.z).max(t1.z * inv_dir.z),
        );
        let enter = lo.x.max(lo.y).max(lo.z);
        let exit = hi.x.min(hi.y).min(hi.z);
        if exit < enter || exit < tmin || enter > tmax {
            None
        } else {
            Some(enter)
        }
    }
}

/// Median-split AABB BVH over items with bounds. Deterministic:
/// same input, same tree (ties broken by item index).
#[derive(Clone, Debug)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    /// Item indices in leaf order.
    order: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: Aabb,
    /// Leaf: left == u32::MAX, items are order[start..start+count].
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

const BVH_LEAF_MAX: usize = 8;

impl Bvh {
    pub fn build(bounds: &[Aabb]) -> Bvh {
        let mut order: Vec<u32> = (0..bounds.len() as u32).collect();
        let mut nodes = Vec::new();
        if !bounds.is_empty() {
            Self::build_rec(bounds, &mut order, 0, bounds.len(), &mut nodes);
        }
        Bvh { nodes, order }
    }

    fn build_rec(
        bounds: &[Aabb],
        order: &mut [u32],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> u32 {
        let mut node_bounds = Aabb::empty();
        let mut centroid_bounds = Aabb::empty();
        for &i in &order[start..end] {
            node_bounds.grow_aabb(bounds[i as usize]);
            centroid_bounds.grow(bounds[i as usize].center());
        }
        let node_idx = nodes.len() as u32;
        nodes.push(BvhNode {
            bounds: node_bounds,
            left: u32::MAX,
            right: 0,
            start: start as u32,
            count: (end - start) as u32,
        });
        let count = end - start;
        if count <= BVH_LEAF_MAX {
            return node_idx;
        }
        let extent = centroid_bounds.max - centroid_bounds.min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let axis_val = |v: Vec3| match axis {
            0 => v.x,
            1 => v.y,
            _ => v.z,
        };
        if axis_val(extent) < 1e-9 {
            return node_idx; // coincident centroids: leaf, no infinite split
        }
        let mid = start + count / 2;
        order[start..end].sort_by(|&a, &b| {
            let ca = axis_val(bounds[a as usize].center());
            let cb = axis_val(bounds[b as usize].center());
            ca.partial_cmp(&cb)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let left = Self::build_rec(bounds, order, start, mid, nodes);
        let right = Self::build_rec(bounds, order, mid, end, nodes);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        nodes[node_idx as usize].count = 0;
        node_idx
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Visit item indices whose bounds the ray may hit, nearest
    /// node first. `visit` returns false to stop early (any-hit).
    pub fn traverse<F: FnMut(u32) -> bool>(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmin: f32,
        tmax: f32,
        visit: &mut F,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let inv = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let mut stack: Vec<(u32, f32)> = vec![(0, tmin)];
        while let Some((ni, _)) = stack.pop() {
            let node = self.nodes[ni as usize];
            if node.bounds.ray_entry(origin, inv, tmin, tmax).is_none() {
                continue;
            }
            if node.left == u32::MAX {
                for k in 0..node.count {
                    if !visit(self.order[(node.start + k) as usize]) {
                        return;
                    }
                }
            } else {
                // Push farther child first so nearer pops first.
                let lt = self.nodes[node.left as usize]
                    .bounds
                    .ray_entry(origin, inv, tmin, tmax);
                let rt = self.nodes[node.right as usize]
                    .bounds
                    .ray_entry(origin, inv, tmin, tmax);
                match (lt, rt) {
                    (Some(a), Some(b)) => {
                        if a <= b {
                            stack.push((node.right, b));
                            stack.push((node.left, a));
                        } else {
                            stack.push((node.left, a));
                            stack.push((node.right, b));
                        }
                    }
                    (Some(a), None) => stack.push((node.left, a)),
                    (None, Some(b)) => stack.push((node.right, b)),
                    (None, None) => {}
                }
            }
        }
    }
}

/// One bottom-level AS: a single mesh's geometry + materials.
/// `vertices`/`indices` are exactly what the GPU BLAS build uploads
/// (Float32x3 positions, Uint32 indices, one geometry).
#[derive(Clone, Debug)]
pub struct RtBlas {
    pub vertices: Vec<[f32; 3]>,
    /// Triangle index triples into `vertices`.
    pub indices: Vec<u32>,
    /// Material index per triangle, into `materials`.
    pub tri_material: Vec<u32>,
    pub materials: Vec<RtMaterial>,
    pub bounds: Aabb,
    bvh: Bvh,
}

impl RtBlas {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
    pub fn bvh_nodes(&self) -> usize {
        self.bvh.node_count()
    }
    pub fn triangle(&self, prim: usize) -> [Vec3; 3] {
        let i = prim * 3;
        [
            Vec3::from_array(self.vertices[self.indices[i] as usize]),
            Vec3::from_array(self.vertices[self.indices[i + 1] as usize]),
            Vec3::from_array(self.vertices[self.indices[i + 2] as usize]),
        ]
    }
    pub fn material_of(&self, prim: usize) -> RtMaterial {
        self.materials[self.tri_material[prim] as usize]
    }

    /// Build from raw parts (tests, procedural scenes). Degenerate
    /// and non-finite triangles are dropped and counted by caller
    /// via the returned count difference — here they are simply
    /// excluded so a BLAS never contains unhittable geometry.
    pub fn from_parts(vertices: Vec<[f32; 3]>, indices: Vec<u32>, material: RtMaterial) -> RtBlas {
        let tri_count = indices.len() / 3;
        Self::from_parts_multi(vertices, indices, vec![0; tri_count], vec![material])
    }

    pub fn from_parts_multi(
        vertices: Vec<[f32; 3]>,
        indices: Vec<u32>,
        tri_material: Vec<u32>,
        materials: Vec<RtMaterial>,
    ) -> RtBlas {
        let mut keep_idx: Vec<u32> = Vec::new();
        let mut keep_mat: Vec<u32> = Vec::new();
        let mut tri_bounds: Vec<Aabb> = Vec::new();
        let mut bounds = Aabb::empty();
        for prim in 0..indices.len() / 3 {
            let ids = [
                indices[prim * 3],
                indices[prim * 3 + 1],
                indices[prim * 3 + 2],
            ];
            if ids.iter().any(|&i| i as usize >= vertices.len()) {
                continue;
            }
            let v: [Vec3; 3] = ids.map(|i| Vec3::from_array(vertices[i as usize]));
            if v.iter().any(|p| !p.is_finite()) {
                continue;
            }
            let area2 = (v[1] - v[0]).cross(v[2] - v[0]).length_sq();
            if area2 < 1e-14 {
                continue; // degenerate: can never be hit, only bloats AS
            }
            let mut tb = Aabb::empty();
            for p in v {
                tb.grow(p);
                bounds.grow(p);
            }
            keep_idx.extend_from_slice(&ids);
            keep_mat.push(
                tri_material
                    .get(prim)
                    .copied()
                    .unwrap_or(0)
                    .min(materials.len().saturating_sub(1) as u32),
            );
            tri_bounds.push(tb);
        }
        let bvh = Bvh::build(&tri_bounds);
        RtBlas {
            vertices,
            indices: keep_idx,
            tri_material: keep_mat,
            materials: if materials.is_empty() {
                vec![RtMaterial::default()]
            } else {
                materials
            },
            bounds,
            bvh,
        }
    }
}

/// Why a mesh did/didn't enter the AS — counted, never silent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtSceneStats {
    pub blas_count: usize,
    pub instance_count: usize,
    pub triangle_count: usize,
    /// Alpha-blend meshes excluded (no any-hit in wgpu ray query).
    pub excluded_blend_meshes: usize,
    /// Alpha-mask meshes included as opaque (alpha test ignored).
    pub mask_as_opaque_meshes: usize,
    /// Empty/degenerate meshes that produced no BLAS.
    pub empty_meshes: usize,
}

/// BLAS for one draw mesh, honouring Underground paint/neon slots
/// exactly as the raster shader does (paint replaces albedo, neon
/// is the emissive). Returns None for blend/empty meshes; the
/// caller counts the reason from `mesh.alpha_mode`.
pub fn blas_from_draw_mesh(mesh: &DrawMesh, paint: [f32; 3], neon: [f32; 3]) -> Option<RtBlas> {
    if mesh.alpha_mode == AlphaMode::Blend {
        return None;
    }
    let base = if mesh.paint_slot == 1 {
        paint
    } else {
        [mesh.base_color[0], mesh.base_color[1], mesh.base_color[2]]
    };
    let emissive = if mesh.paint_slot == 2 {
        neon
    } else {
        mesh.emissive
    };
    let material = RtMaterial {
        base_color: base,
        emissive,
        metallic: mesh.metallic.clamp(0.0, 1.0),
        roughness: mesh.roughness.clamp(0.0, 1.0),
    };
    let vertices: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.pos).collect();
    let blas = RtBlas::from_parts(vertices, mesh.indices.clone(), material);
    if blas.triangle_count() == 0 {
        None
    } else {
        Some(blas)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtInstance {
    pub blas: usize,
    /// Local -> world affine transform (column-major, math3::Mat4).
    pub transform: Mat4,
    pub mask: u8,
    /// Shader-visible id; assigned = instance index by scene build
    /// unless the caller sets it (must fit 24 bits).
    pub custom_index: u32,
}

impl RtInstance {
    pub fn new(blas: usize, transform: Mat4) -> Self {
        RtInstance {
            blas,
            transform,
            mask: RT_MASK_OPAQUE | RT_MASK_SHADOW_CASTER,
            custom_index: 0,
        }
    }
}

/// wgpu `TlasInstance.transform`: 3x4 row-major affine. Our Mat4 is
/// column-major `m[col*4+row]`, so rows are strided reads.
pub fn tlas_transform(m: Mat4) -> [f32; 12] {
    let a = m.0;
    [
        a[0], a[4], a[8], a[12], //
        a[1], a[5], a[9], a[13], //
        a[2], a[6], a[10], a[14],
    ]
}

/// Inverse of an affine Mat4 (bottom row 0,0,0,1). None when the
/// linear part is singular (zero-scale instance: unhittable, the
/// scene builder rejects it loudly instead of tracing garbage).
pub fn affine_inverse(m: Mat4) -> Option<Mat4> {
    let a = m.0;
    // Columns of the linear part.
    let c0 = Vec3::new(a[0], a[1], a[2]);
    let c1 = Vec3::new(a[4], a[5], a[6]);
    let c2 = Vec3::new(a[8], a[9], a[10]);
    let r0 = c1.cross(c2);
    let r1 = c2.cross(c0);
    let r2 = c0.cross(c1);
    let det = c0.dot(r0);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    // Rows of the inverse linear part are r0,r1,r2 scaled; store
    // column-major.
    let rows = [r0 * inv_det, r1 * inv_det, r2 * inv_det];
    let t = Vec3::new(a[12], a[13], a[14]);
    let inv_t = Vec3::new(-rows[0].dot(t), -rows[1].dot(t), -rows[2].dot(t));
    Some(Mat4([
        rows[0].x, rows[1].x, rows[2].x, 0.0, //
        rows[0].y, rows[1].y, rows[2].y, 0.0, //
        rows[0].z, rows[1].z, rows[2].z, 0.0, //
        inv_t.x, inv_t.y, inv_t.z, 1.0,
    ]))
}

/// The full AS: BLAS list + TLAS instances + TLAS BVH.
#[derive(Clone, Debug)]
pub struct RtScene {
    pub blas: Vec<RtBlas>,
    pub instances: Vec<RtInstance>,
    instance_world_bounds: Vec<Aabb>,
    instance_inverse: Vec<Mat4>,
    tlas_bvh: Bvh,
    pub stats: RtSceneStats,
}

impl RtScene {
    pub fn build(blas: Vec<RtBlas>, mut instances: Vec<RtInstance>) -> Result<RtScene, String> {
        if instances.len() > MAX_RT_INSTANCES {
            return Err(format!(
                "ray-tracing scene: {} instances exceeds cap {MAX_RT_INSTANCES}",
                instances.len()
            ));
        }
        let total_tris: usize = instances
            .iter()
            .map(|i| blas.get(i.blas).map(|b| b.triangle_count()).unwrap_or(0))
            .sum();
        if total_tris > MAX_RT_TRIANGLES {
            return Err(format!(
                "ray-tracing scene: {total_tris} instanced triangles exceeds cap {MAX_RT_TRIANGLES}"
            ));
        }
        let mut world_bounds = Vec::with_capacity(instances.len());
        let mut inverses = Vec::with_capacity(instances.len());
        for (idx, inst) in instances.iter_mut().enumerate() {
            let b = blas.get(inst.blas).ok_or_else(|| {
                format!(
                    "ray-tracing scene: instance {idx} references missing BLAS {}",
                    inst.blas
                )
            })?;
            if inst.custom_index > MAX_RT_CUSTOM_INDEX {
                return Err(format!(
                    "ray-tracing scene: instance {idx} custom_index exceeds 24 bits"
                ));
            }
            // Default custom_index 0 for every instance would make
            // shader material lookup ambiguous; assign the index
            // unless the caller set a distinct one. (Instance 0
            // legitimately keeps 0.)
            if inst.custom_index == 0 && idx != 0 {
                inst.custom_index = idx as u32;
            }
            let inv = affine_inverse(inst.transform).ok_or_else(|| {
                format!("ray-tracing scene: instance {idx} transform is singular")
            })?;
            inverses.push(inv);
            world_bounds.push(b.bounds.transformed(inst.transform));
        }
        let tlas_bvh = Bvh::build(&world_bounds);
        let stats = RtSceneStats {
            blas_count: blas.len(),
            instance_count: instances.len(),
            triangle_count: total_tris,
            ..Default::default()
        };
        Ok(RtScene {
            blas,
            instances,
            instance_world_bounds: world_bounds,
            instance_inverse: inverses,
            tlas_bvh,
            stats,
        })
    }

    /// Scene from (mesh, transform, paint, neon) items — the shape
    /// `wgpu_backend` MeshDraw flattens into. One BLAS + one
    /// instance per included mesh.
    pub fn from_meshes<'a, I>(items: I) -> Result<RtScene, String>
    where
        I: IntoIterator<Item = (&'a DrawMesh, Mat4, [f32; 3], [f32; 3])>,
    {
        let mut blas = Vec::new();
        let mut instances = Vec::new();
        let mut excluded_blend = 0usize;
        let mut mask_as_opaque = 0usize;
        let mut empty = 0usize;
        for (mesh, transform, paint, neon) in items {
            match blas_from_draw_mesh(mesh, paint, neon) {
                Some(b) => {
                    if mesh.alpha_mode == AlphaMode::Mask {
                        mask_as_opaque += 1;
                    }
                    instances.push(RtInstance::new(blas.len(), transform));
                    blas.push(b);
                }
                None => {
                    if mesh.alpha_mode == AlphaMode::Blend {
                        excluded_blend += 1;
                    } else {
                        empty += 1;
                    }
                }
            }
        }
        let mut scene = RtScene::build(blas, instances)?;
        scene.stats.excluded_blend_meshes = excluded_blend;
        scene.stats.mask_as_opaque_meshes = mask_as_opaque;
        scene.stats.empty_meshes = empty;
        Ok(scene)
    }

    pub fn world_bounds(&self) -> Aabb {
        let mut b = Aabb::empty();
        for wb in &self.instance_world_bounds {
            b.grow_aabb(*wb);
        }
        b
    }
}

// ---------------------------------------------------------------------
// Software reference tracing (validation oracle + CPU fallback math)
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtHit {
    pub t: f32,
    pub instance: usize,
    pub primitive: usize,
    pub barycentrics: [f32; 2],
    pub front_face: bool,
    pub position: Vec3,
    /// Geometric world normal, flipped to face the ray.
    pub normal: Vec3,
    pub material: RtMaterial,
}

/// Möller–Trumbore, double-sided (front_face reported). Returns
/// (t, u, v) with t in ray-parameter units of `dir` as given.
pub fn ray_triangle(
    origin: Vec3,
    dir: Vec3,
    tri: [Vec3; 3],
    tmin: f32,
    tmax: f32,
) -> Option<(f32, f32, f32, bool)> {
    let e1 = tri[1] - tri[0];
    let e2 = tri[2] - tri[0];
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = origin - tri[0];
    let u = s.dot(p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = dir.dot(q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv_det;
    if t < tmin || t > tmax {
        return None;
    }
    Some((t, u, v, det > 0.0))
}

impl RtScene {
    /// Closest hit. `mask` ANDs against instance masks, exactly
    /// like the shader cull mask.
    pub fn trace_closest(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmin: f32,
        tmax: f32,
        mask: u8,
    ) -> Option<RtHit> {
        let dir = dir.normalized();
        if dir == Vec3::ZERO {
            return None;
        }
        let mut best: Option<RtHit> = None;
        let mut best_t = tmax;
        self.tlas_bvh
            .traverse(origin, dir, tmin, tmax, &mut |inst_idx| {
                let inst = &self.instances[inst_idx as usize];
                if inst.mask & mask == 0 {
                    return true;
                }
                let inv = self.instance_inverse[inst_idx as usize];
                // Ray into instance space; t is preserved only for
                // rigid transforms, so intersect in local space and
                // re-derive world t from the hit position. Local dir
                // is deliberately NOT normalized: with the affine
                // inverse applied to origin+dir as a direction, the
                // local ray parameter equals world t exactly for any
                // affine transform. (origin' + t*dir' maps back to
                // origin + t*dir.)
                let lo = inv.transform_point(origin);
                let ld = inv.transform_dir(dir);
                let blas = &self.blas[inst.blas];
                blas.bvh.traverse(lo, ld, tmin, best_t, &mut |prim| {
                    let tri = blas.triangle(prim as usize);
                    if let Some((t, u, v, front)) = ray_triangle(lo, ld, tri, tmin, best_t) {
                        if t < best_t {
                            best_t = t;
                            let pos = origin + dir * t;
                            let gn = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalized();
                            // Normal matrix = inverse-transpose; for the
                            // geometric normal, transform by the inverse
                            // of the instance inverse's linear part
                            // transposed == rows of `inv`. Equivalent:
                            // apply inv-transpose via transform_dir on
                            // the transposed matrix.
                            let wn = normal_to_world(inst.transform, gn);
                            let wn = if wn.dot(dir) > 0.0 { -wn } else { wn };
                            best = Some(RtHit {
                                t,
                                instance: inst_idx as usize,
                                primitive: prim as usize,
                                barycentrics: [u, v],
                                front_face: front,
                                position: pos,
                                normal: wn,
                                material: blas.material_of(prim as usize),
                            });
                        }
                    }
                    true
                });
                true
            });
        best
    }

    /// Any hit before `tmax` (shadow occlusion). Early-outs on the
    /// first intersection, mirroring TERMINATE_ON_FIRST_HIT.
    pub fn trace_any(&self, origin: Vec3, dir: Vec3, tmin: f32, tmax: f32, mask: u8) -> bool {
        let dir = dir.normalized();
        if dir == Vec3::ZERO {
            return false;
        }
        let mut found = false;
        self.tlas_bvh
            .traverse(origin, dir, tmin, tmax, &mut |inst_idx| {
                let inst = &self.instances[inst_idx as usize];
                if inst.mask & mask == 0 {
                    return true;
                }
                let inv = self.instance_inverse[inst_idx as usize];
                let lo = inv.transform_point(origin);
                let ld = inv.transform_dir(dir);
                let blas = &self.blas[inst.blas];
                blas.bvh.traverse(lo, ld, tmin, tmax, &mut |prim| {
                    let tri = blas.triangle(prim as usize);
                    if ray_triangle(lo, ld, tri, tmin, tmax).is_some() {
                        found = true;
                        return false;
                    }
                    true
                });
                !found
            });
        found
    }
}

/// World normal from local geometric normal: inverse-transpose of
/// the instance linear part, normalized.
pub fn normal_to_world(transform: Mat4, local_normal: Vec3) -> Vec3 {
    match affine_inverse(transform) {
        Some(inv) => {
            let a = inv.0;
            // (inv)^T * n: row i of inv dotted with n.
            Vec3::new(
                a[0] * local_normal.x + a[1] * local_normal.y + a[2] * local_normal.z,
                a[4] * local_normal.x + a[5] * local_normal.y + a[6] * local_normal.z,
                a[8] * local_normal.x + a[9] * local_normal.y + a[10] * local_normal.z,
            )
            .normalized()
        }
        None => local_normal.normalized(),
    }
}

/// Reflect incident direction `d` about unit normal `n`.
pub fn reflect(d: Vec3, n: Vec3) -> Vec3 {
    d - n * (2.0 * d.dot(n))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtReflection {
    pub color: Vec3,
    /// 0 = pure fallback (env/SSR/probe), 1 = pure RT hit colour.
    pub confidence: f32,
    pub hit: Option<RtHit>,
}

/// One-bounce reflection: mirror ray from the shading point, hit
/// shaded as base*ambient + emissive (the same cheap secondary
/// shading the WGSL uses — no recursive lighting), miss = env.
/// Confidence fades with roughness so rough surfaces stay with
/// probes/SSR, mirroring `ssr::hit_confidence` policy.
pub fn trace_reflection(
    scene: &RtScene,
    origin: Vec3,
    normal: Vec3,
    view_dir: Vec3,
    roughness: f32,
    env_color: Vec3,
    ambient: Vec3,
    max_distance: f32,
) -> RtReflection {
    let n = normal.normalized();
    let v = view_dir.normalized();
    if n == Vec3::ZERO || v == Vec3::ZERO {
        return RtReflection {
            color: env_color,
            confidence: 0.0,
            hit: None,
        };
    }
    let dir = reflect(-v, n).normalized();
    let o = origin + n * RT_NORMAL_OFFSET;
    match scene.trace_closest(o, dir, RT_TMIN, max_distance, RT_MASK_OPAQUE) {
        Some(hit) => {
            let m = hit.material;
            let base = Vec3::from_array(m.base_color);
            let emis = Vec3::from_array(m.emissive);
            let color = Vec3::new(
                base.x * ambient.x + emis.x,
                base.y * ambient.y + emis.y,
                base.z * ambient.z + emis.z,
            );
            let rough_fade = 1.0 - crate::math3::smoothstep(0.35, 0.7, roughness);
            RtReflection {
                color,
                confidence: rough_fade.clamp(0.0, 1.0),
                hit: Some(hit),
            }
        }
        None => RtReflection {
            color: env_color,
            confidence: 0.0,
            hit: None,
        },
    }
}

/// Shadow visibility toward a directional light: 1 = lit, 0 =
/// occluded. `light_dir` points TOWARD the light.
pub fn shadow_visibility(
    scene: &RtScene,
    origin: Vec3,
    normal: Vec3,
    light_dir: Vec3,
    max_distance: f32,
) -> f32 {
    let n = normal.normalized();
    let o = origin + n * RT_NORMAL_OFFSET;
    if scene.trace_any(o, light_dir, RT_TMIN, max_distance, RT_MASK_SHADOW_CASTER) {
        0.0
    } else {
        1.0
    }
}

/// Single-bounce GI scaffold: deterministic 8-direction hemisphere
/// gather. Hit contributes emissive + base*ambient; miss
/// contributes sky. No denoiser/temporal filter — labelled
/// scaffold, off by default, CPU reference for the shader branch.
pub fn gi_sample(
    scene: &RtScene,
    origin: Vec3,
    normal: Vec3,
    sky_color: Vec3,
    ambient: Vec3,
    max_distance: f32,
) -> Vec3 {
    let n = normal.normalized();
    if n == Vec3::ZERO {
        return sky_color;
    }
    let tangent = if n.y.abs() < 0.9 {
        Vec3::UP.cross(n).normalized()
    } else {
        Vec3::new(1.0, 0.0, 0.0).cross(n).normalized()
    };
    let bitangent = n.cross(tangent);
    // Fixed low-discrepancy-ish hemisphere set (cosine weighted by
    // construction of the elevation angles).
    let dirs: [(f32, f32); 8] = [
        (0.0, 0.15),
        (0.785, 0.45),
        (1.571, 0.25),
        (2.356, 0.6),
        (3.142, 0.35),
        (3.927, 0.55),
        (4.712, 0.2),
        (5.498, 0.5),
    ];
    let o = origin + n * RT_NORMAL_OFFSET;
    let mut sum = Vec3::ZERO;
    for (az, polar) in dirs {
        let (saz, caz) = az.sin_cos();
        let (sp, cp) = polar.sin_cos();
        let dir = (tangent * (caz * sp) + bitangent * (saz * sp) + n * cp).normalized();
        let weight = cp; // cosine term
        let c = match scene.trace_closest(o, dir, RT_TMIN, max_distance, RT_MASK_OPAQUE) {
            Some(hit) => {
                let m = hit.material;
                Vec3::new(
                    m.base_color[0] * ambient.x + m.emissive[0],
                    m.base_color[1] * ambient.y + m.emissive[1],
                    m.base_color[2] * ambient.z + m.emissive[2],
                )
            }
            None => sky_color,
        };
        sum = sum + c * weight;
    }
    // Mean over the cosine-weighted set; 8 dirs, weights sum ~6.3.
    sum * (1.0 / 6.3)
}

// ---------------------------------------------------------------------
// WGSL compute shader (mirrors the CPU math above)
// ---------------------------------------------------------------------

/// Effect selector values shared Rust <-> WGSL.
pub const RT_MODE_REFLECTION: u32 = 0;
pub const RT_MODE_SHADOW: u32 = 1;
pub const RT_MODE_GI: u32 = 2;

/// Ray-query compute pass. One invocation per output pixel of the
/// (optionally half-res) RT target. Inputs are storage buffers the
/// frame graph fills from the G-buffer: origin+roughness source,
/// normal, view direction. Output vec4: rgb = effect colour,
/// a = confidence (reflection) / visibility (shadow) / 1 (GI).
///
/// Bindings (group 0):
/// 0 TLAS, 1 params uniform, 2 pixels in, 3 out,
/// 4 materials, 5 tri->material, 6 instance info.
///
/// Requires `EXPERIMENTAL_RAY_QUERY` on the device; creating this
/// module on a device without it is a validation error, so
/// `raytrace_gpu` only compiles it on the hardware path.
pub const RT_WGSL: &str = r#"
struct RtParams {
    mode: u32,
    count: u32,
    max_distance: f32,
    tmin: f32,
    light_dir: vec4<f32>,
    env_color: vec4<f32>,
    ambient: vec4<f32>,
}
struct RtPixel {
    origin: vec4<f32>,
    normal_rough: vec4<f32>,
    view_dir: vec4<f32>,
}
struct RtMaterialGpu {
    base_rough: vec4<f32>,
    emissive_metal: vec4<f32>,
}
struct RtInstanceInfo {
    tri_offset: u32,
    material_offset: u32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(0) var tlas: acceleration_structure;
@group(0) @binding(1) var<uniform> params: RtParams;
@group(0) @binding(2) var<storage, read> pixels: array<RtPixel>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> materials: array<RtMaterialGpu>;
@group(0) @binding(5) var<storage, read> tri_material: array<u32>;
@group(0) @binding(6) var<storage, read> instances: array<RtInstanceInfo>;

fn trace(origin: vec3<f32>, dir: vec3<f32>, flags: u32, mask: u32) -> RayIntersection {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(flags, mask, params.tmin, params.max_distance, origin, dir));
    while (rayQueryProceed(&rq)) {
    }
    return rayQueryGetCommittedIntersection(&rq);
}

fn shade_hit(hit: RayIntersection) -> vec3<f32> {
    let info = instances[hit.instance_custom_index];
    let mat_idx = info.material_offset + tri_material[info.tri_offset + hit.primitive_index];
    let m = materials[mat_idx];
    return m.base_rough.rgb * params.ambient.rgb + m.emissive_metal.rgb;
}

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    let px = pixels[i];
    let normal = normalize(px.normal_rough.xyz);
    let roughness = clamp(px.normal_rough.w, 0.0, 1.0);
    let origin = px.origin.xyz + normal * 0.002;
    if (params.mode == 1u) {
        // Shadow: any-hit toward the light (mask 0x02 = casters).
        let hit = trace(origin, normalize(params.light_dir.xyz),
            RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, 0x02u);
        let vis = select(1.0, 0.0, hit.kind != RAY_QUERY_INTERSECTION_NONE);
        out_buf[i] = vec4<f32>(vis, vis, vis, vis);
        return;
    }
    if (params.mode == 2u) {
        // GI scaffold: 4-ray hemisphere, no denoiser. Off by
        // default in RtSettings; CPU gi_sample is the reference.
        var tangent = vec3<f32>(1.0, 0.0, 0.0);
        if (abs(normal.y) < 0.9) {
            tangent = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), normal));
        } else {
            tangent = normalize(cross(tangent, normal));
        }
        let bitangent = cross(normal, tangent);
        var sum = vec3<f32>(0.0);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let az = f32(k) * 1.5707963 + 0.3926991;
            let dir = normalize(tangent * (cos(az) * 0.5773503)
                + bitangent * (sin(az) * 0.5773503) + normal * 0.8164966);
            let hit = trace(origin, dir, RAY_FLAG_FORCE_OPAQUE, 0x01u);
            if (hit.kind != RAY_QUERY_INTERSECTION_NONE) {
                sum = sum + shade_hit(hit);
            } else {
                sum = sum + params.env_color.rgb;
            }
        }
        out_buf[i] = vec4<f32>(sum * 0.25, 1.0);
        return;
    }
    // Reflection (mode 0): mirror ray, roughness confidence fade
    // mirroring ssr::hit_confidence / trace_reflection.
    let view_dir = normalize(px.view_dir.xyz);
    let dir = normalize(reflect(-view_dir, normal));
    let hit = trace(origin, dir, RAY_FLAG_FORCE_OPAQUE, 0x01u);
    if (hit.kind != RAY_QUERY_INTERSECTION_NONE) {
        let rough_fade = 1.0 - smoothstep(0.35, 0.7, roughness);
        out_buf[i] = vec4<f32>(shade_hit(hit), rough_fade);
    } else {
        out_buf[i] = vec4<f32>(params.env_color.rgb, 0.0);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::MeshVertex;

    fn quad_blas(material: RtMaterial) -> RtBlas {
        // 2x2 quad in XZ plane at y=0, normal +Y (CCW from above).
        RtBlas::from_parts(
            vec![
                [-1.0, 0.0, -1.0],
                [1.0, 0.0, -1.0],
                [1.0, 0.0, 1.0],
                [-1.0, 0.0, 1.0],
            ],
            vec![0, 2, 1, 0, 3, 2],
            material,
        )
    }

    fn box_scene() -> RtScene {
        // Ground quad + a red emissive wall quad at z=-5 facing +Z.
        let ground = quad_blas(RtMaterial {
            base_color: [0.2, 0.2, 0.2],
            roughness: 0.1,
            ..Default::default()
        });
        let wall = RtBlas::from_parts(
            vec![
                [-2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 3.0, 0.0],
                [-2.0, 3.0, 0.0],
            ],
            vec![0, 1, 2, 0, 2, 3],
            RtMaterial {
                base_color: [1.0, 0.0, 0.0],
                emissive: [0.5, 0.0, 0.0],
                roughness: 0.2,
                ..Default::default()
            },
        );
        RtScene::build(
            vec![ground, wall],
            vec![
                RtInstance::new(0, Mat4::IDENTITY),
                RtInstance::new(1, Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0))),
            ],
        )
        .unwrap()
    }

    #[test]
    fn fallback_selection_gf65_llvmpipe_rtx() {
        let auto = RtSettings {
            mode: RtMode::Auto,
            ..Default::default()
        };
        // GF65 GTX 1660 Ti: Vulkan but no RT features -> raster.
        assert_eq!(
            select_path(&auto, &RtCapability::gf65_gtx1660ti()),
            RtPath::Raster {
                reason: RtFallbackReason::MissingAccelStruct
            }
        );
        // llvmpipe: software wins before backend/feature checks.
        assert_eq!(
            select_path(&auto, &RtCapability::llvmpipe()),
            RtPath::Raster {
                reason: RtFallbackReason::SoftwareAdapter
            }
        );
        // GL hardware (GF65 on the GL backend): Vulkan-only gate.
        let gl = RtCapability {
            backend: "Gl".into(),
            ..RtCapability::gf65_gtx1660ti()
        };
        assert_eq!(
            select_path(&auto, &gl),
            RtPath::Raster {
                reason: RtFallbackReason::NonVulkanBackend
            }
        );
        // Half-capable adapter (AS but no ray query): still raster.
        let half = RtCapability {
            accel_struct: true,
            ray_query: false,
            ..RtCapability::gf65_gtx1660ti()
        };
        assert_eq!(
            select_path(&auto, &half),
            RtPath::Raster {
                reason: RtFallbackReason::MissingRayQuery
            }
        );
        // RTX-class: both features on Vulkan hardware -> hardware.
        let rtx = RtCapability {
            adapter_name: "NVIDIA GeForce RTX 4070".into(),
            backend: "Vulkan".into(),
            software_adapter: false,
            accel_struct: true,
            ray_query: true,
        };
        assert_eq!(select_path(&auto, &rtx), RtPath::HardwareRayQuery);
        // Default settings are Off even on RTX: opt-in until proven.
        assert_eq!(
            select_path(&RtSettings::default(), &rtx),
            RtPath::Raster {
                reason: RtFallbackReason::Disabled
            }
        );
        // On + no effects = raster, named.
        let no_fx = RtSettings {
            mode: RtMode::On,
            reflections: false,
            shadows: false,
            gi: false,
            ..Default::default()
        };
        assert_eq!(
            select_path(&no_fx, &rtx),
            RtPath::Raster {
                reason: RtFallbackReason::NoEffectEnabled
            }
        );
        assert!(RtPath::HardwareRayQuery.label().contains("unproven"));
        assert_eq!(RtMode::parse("AUTO"), Some(RtMode::Auto));
        assert_eq!(RtMode::parse("junk"), None);
    }

    #[test]
    fn blas_build_drops_degenerate_and_counts() {
        let blas = RtBlas::from_parts(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 2.0, 2.0],
            ],
            // tri0 good, tri1 degenerate (repeated vertex),
            // tri2 out-of-range index.
            vec![0, 1, 2, 0, 0, 1, 0, 1, 99],
            RtMaterial::default(),
        );
        assert_eq!(blas.triangle_count(), 1);
        assert_eq!(blas.tri_material.len(), 1);
        assert!(!blas.bounds.is_empty());
    }

    #[test]
    fn scene_build_assigns_custom_index_and_rejects_bad() {
        let scene = box_scene();
        assert_eq!(scene.stats.blas_count, 2);
        assert_eq!(scene.stats.instance_count, 2);
        assert_eq!(scene.stats.triangle_count, 4);
        assert_eq!(scene.instances[0].custom_index, 0);
        assert_eq!(scene.instances[1].custom_index, 1);
        // Missing BLAS reference is a loud error.
        assert!(RtScene::build(vec![], vec![RtInstance::new(3, Mat4::IDENTITY)]).is_err());
        // Singular transform (zero scale) is a loud error.
        let zero = Mat4([0.0; 16]);
        assert!(RtScene::build(
            vec![quad_blas(RtMaterial::default())],
            vec![RtInstance::new(0, zero)]
        )
        .is_err());
    }

    #[test]
    fn tlas_transform_row_major() {
        let m = Mat4::from_translation(Vec3::new(10.0, 20.0, 30.0));
        assert_eq!(
            tlas_transform(m),
            [1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 20.0, 0.0, 0.0, 1.0, 30.0]
        );
        // Rotation about Y by 90deg: x axis -> -z... check the
        // strided read against transform_point on basis vectors.
        let r = Mat4::from_axis_angle(Vec3::UP, std::f32::consts::FRAC_PI_2);
        let t = tlas_transform(r);
        let px = r.transform_point(Vec3::new(1.0, 0.0, 0.0));
        assert!(
            (t[0] - px.x).abs() < 1e-6 && (t[4] - px.y).abs() < 1e-6 && (t[8] - px.z).abs() < 1e-6
        );
    }

    #[test]
    fn affine_inverse_round_trip() {
        let m = Mat4::from_translation(Vec3::new(3.0, -2.0, 5.0))
            .mul_mat(Mat4::from_axis_angle(Vec3::new(0.3, 1.0, 0.2), 0.7));
        let inv = affine_inverse(m).unwrap();
        let p = Vec3::new(1.5, -0.5, 2.0);
        let back = inv.transform_point(m.transform_point(p));
        assert!(back.distance(p) < 1e-5, "{back:?} vs {p:?}");
        assert!(affine_inverse(Mat4([0.0; 16])).is_none());
    }

    #[test]
    fn closest_hit_and_mask() {
        let scene = box_scene();
        // Ray from origin toward -Z hits the wall at t=5.
        let hit = scene
            .trace_closest(
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::new(0.0, 0.0, -1.0),
                RT_TMIN,
                100.0,
                RT_MASK_ALL,
            )
            .expect("wall hit");
        assert!((hit.t - 5.0).abs() < 1e-5);
        assert_eq!(hit.instance, 1);
        assert_eq!(hit.material.base_color, [1.0, 0.0, 0.0]);
        assert!(hit.normal.z > 0.99, "normal faces ray: {:?}", hit.normal);
        // Mask that excludes everything: no hit.
        assert!(scene
            .trace_closest(
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::new(0.0, 0.0, -1.0),
                RT_TMIN,
                100.0,
                0x80,
            )
            .is_none());
        // Ray up: miss.
        assert!(scene
            .trace_closest(
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::UP,
                RT_TMIN,
                100.0,
                RT_MASK_ALL,
            )
            .is_none());
        // Scaled instance: t stays in world units (affine ray).
        let scaled = RtScene::build(
            vec![quad_blas(RtMaterial::default())],
            vec![RtInstance::new(
                0,
                Mat4([
                    2.0, 0.0, 0.0, 0.0, //
                    0.0, 2.0, 0.0, 0.0, //
                    0.0, 0.0, 2.0, 0.0, //
                    0.0, -4.0, 0.0, 1.0,
                ]),
            )],
        )
        .unwrap();
        let hit = scaled
            .trace_closest(
                Vec3::ZERO,
                Vec3::new(0.0, -1.0, 0.0),
                RT_TMIN,
                100.0,
                RT_MASK_ALL,
            )
            .expect("scaled ground hit");
        assert!((hit.t - 4.0).abs() < 1e-5, "world t under scale: {}", hit.t);
    }

    #[test]
    fn reflection_shadow_gi_reference() {
        let scene = box_scene();
        // Standing on the ground looking toward +Z/down-ish: the
        // mirror ray off the ground heads toward -Z and hits the
        // red wall. view_dir points from surface to camera.
        let refl = trace_reflection(
            &scene,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::UP,
            Vec3::new(0.0, 0.447, 0.894),
            0.1,
            Vec3::new(0.1, 0.1, 0.3),
            Vec3::splat(0.5),
            100.0,
        );
        assert!(refl.hit.is_some(), "reflection should hit wall");
        assert!(refl.color.x > 0.9, "red wall + emissive: {:?}", refl.color);
        assert!(refl.confidence > 0.9);
        // Rough surface: confidence fades to zero (probes own it).
        let rough = trace_reflection(
            &scene,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::UP,
            Vec3::new(0.0, 0.447, 0.894),
            0.9,
            Vec3::ZERO,
            Vec3::splat(0.5),
            100.0,
        );
        assert_eq!(rough.confidence, 0.0);
        // Shadow: point in front of wall, light behind wall = 0;
        // light overhead = 1.
        assert_eq!(
            shadow_visibility(
                &scene,
                Vec3::new(0.0, 1.5, -4.0),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, -1.0),
                100.0,
            ),
            0.0
        );
        assert_eq!(
            shadow_visibility(&scene, Vec3::new(0.0, 1.5, -4.0), Vec3::UP, Vec3::UP, 100.0,),
            1.0
        );
        // GI: finite, non-negative, sky-dominated overhead.
        let gi = gi_sample(
            &scene,
            Vec3::new(0.0, 0.1, 0.0),
            Vec3::UP,
            Vec3::new(0.2, 0.3, 0.5),
            Vec3::splat(0.5),
            100.0,
        );
        assert!(gi.is_finite() && gi.x >= 0.0 && gi.z > 0.0, "{gi:?}");
    }

    #[test]
    fn bvh_matches_brute_force() {
        // Random-ish triangle soup; BVH closest hit must equal a
        // brute-force scan (the structural AS-build proof).
        let mut rng = crate::Rng(42);
        let mut verts = Vec::new();
        let mut idx = Vec::new();
        for t in 0..200u32 {
            let cx = rng.next_f32() * 20.0 - 10.0;
            let cy = rng.next_f32() * 6.0;
            let cz = -rng.next_f32() * 30.0 - 2.0;
            for k in 0..3 {
                verts.push([
                    cx + rng.next_f32() - 0.5,
                    cy + rng.next_f32() - 0.5,
                    cz + rng.next_f32() - 0.5,
                ]);
                idx.push(t * 3 + k);
            }
        }
        let blas = RtBlas::from_parts(verts, idx, RtMaterial::default());
        assert!(blas.bvh_nodes() > 1, "BVH actually splits");
        let scene = RtScene::build(vec![blas], vec![RtInstance::new(0, Mat4::IDENTITY)]).unwrap();
        for i in 0..50 {
            let dir = Vec3::new(
                (i as f32 - 25.0) * 0.02,
                ((i * 7) % 11) as f32 * 0.03 - 0.15,
                -1.0,
            )
            .normalized();
            let origin = Vec3::new(0.0, 3.0, 0.0);
            let fast = scene.trace_closest(origin, dir, RT_TMIN, 200.0, RT_MASK_ALL);
            let mut brute: Option<f32> = None;
            for prim in 0..scene.blas[0].triangle_count() {
                let tri = scene.blas[0].triangle(prim);
                if let Some((t, _, _, _)) = ray_triangle(origin, dir, tri, RT_TMIN, 200.0) {
                    brute = Some(brute.map(|b: f32| b.min(t)).unwrap_or(t));
                }
            }
            match (fast, brute) {
                (Some(h), Some(b)) => assert!((h.t - b).abs() < 1e-5, "ray {i}: {} vs {b}", h.t),
                (None, None) => {}
                (f, b) => panic!("ray {i}: bvh {f:?} vs brute {b:?}"),
            }
        }
    }

    fn draw_mesh(alpha: AlphaMode, paint_slot: u8) -> DrawMesh {
        DrawMesh {
            name: "test".into(),
            vertices: vec![
                MeshVertex {
                    pos: [-1.0, 0.0, -1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                },
                MeshVertex {
                    pos: [1.0, 0.0, -1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 0.0],
                },
                MeshVertex {
                    pos: [1.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 1.0],
                },
                MeshVertex {
                    pos: [-1.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 2, 1, 0, 3, 2],
            base_color: [0.1, 0.2, 0.3, 1.0],
            texture: None,
            double_sided: false,
            material_name: "m".into(),
            metallic: 0.9,
            roughness: 0.15,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            emissive: [0.0, 0.0, 0.0],
            emissive_texture: None,
            paint_slot,
            alpha_mode: alpha,
            alpha_cutoff: 0.5,
            joints: Vec::new(),
            joint_weights: Vec::new(),
            skin: None,
            morph_targets: Vec::new(),
            node: 0,
            dynamic: false,
        }
    }

    #[test]
    fn scene_from_meshes_counts_exclusions_and_slots() {
        let opaque = draw_mesh(AlphaMode::Opaque, 1); // paint slot
        let blend = draw_mesh(AlphaMode::Blend, 0);
        let mask = draw_mesh(AlphaMode::Mask, 2); // neon slot
        let scene = RtScene::from_meshes([
            (&opaque, Mat4::IDENTITY, [1.0, 0.5, 0.0], [0.0, 0.0, 0.0]),
            (&blend, Mat4::IDENTITY, [0.0; 3], [0.0; 3]),
            (
                &mask,
                Mat4::from_translation(Vec3::new(0.0, 0.0, -3.0)),
                [0.0; 3],
                [0.0, 1.0, 1.0],
            ),
        ])
        .unwrap();
        assert_eq!(scene.stats.instance_count, 2);
        assert_eq!(scene.stats.excluded_blend_meshes, 1);
        assert_eq!(scene.stats.mask_as_opaque_meshes, 1);
        // Paint slot replaced albedo; neon slot is emissive.
        assert_eq!(scene.blas[0].materials[0].base_color, [1.0, 0.5, 0.0]);
        assert_eq!(scene.blas[1].materials[0].emissive, [0.0, 1.0, 1.0]);
    }

    #[test]
    fn wgsl_source_structure() {
        // Structural guard (real parse/validate/SPIR-V proof is the
        // naga dev-dependency test in tests/raytrace_wgsl.rs).
        for needle in [
            "acceleration_structure",
            "ray_query",
            "rayQueryInitialize",
            "rayQueryProceed",
            "rayQueryGetCommittedIntersection",
            "RAY_FLAG_TERMINATE_ON_FIRST_HIT",
            "instance_custom_index",
            "primitive_index",
        ] {
            assert!(RT_WGSL.contains(needle), "WGSL missing {needle}");
        }
    }
}
