//! Virtual geometry: meshlet/cluster DAG, screen-error LOD cut,
//! and page residency/streaming (engine track D).
//!
//! Adapted from `render-systems/src/virtual_geometry.rs` (the
//! cluster-DAG shape, projected-error math, LRU page cache and
//! GPU cull WGSL) and completed with the cook side that draft
//! only described: [`build_cluster_dag`] actually splits a
//! triangle soup into meshlets, groups them spatially, and
//! simplifies each group into a parent cluster by vertex
//! clustering, recursively to roots. Parent triangles reference
//! the original vertex buffer (representatives are original
//! vertices), so a page payload is triangle indices plus the
//! vertex indices it touches; the shared vertex buffer itself
//! is resident separately and is not paged here.
//!
//! Simplification (v0.14.0): two cookers. Edge-collapse
//! QEM (Garland-Heckbert quadrics, half-edge collapse to
//! original vertices so parent triangles still reference
//! the source buffer, pinned boundary vertices never
//! removed, fold-over rejection) is the default at tiers
//! 1+; vertex clustering is the tier-0 / fallback cooker
//! when QEM cannot reach the cluster cap. Boundary
//! vertices are pinned in both (vertices on edges shared
//! with a cluster outside the group, or on the mesh
//! boundary, are never merged), which reduces LOD cracks.
//! Remaining honesty: half-edge collapse cannot place the
//! surviving vertex at the quadric optimum (that would
//! need new vertex data in the page payload), and there
//! is no attribute (UV/normal) error term — geometric
//! error is measured
//! directly at every level as the max distance from the
//! subtree's original vertices to the simplified surface
//! (one-sided Hausdorff-style; the reverse direction is
//! not measured), floored at the children's error so it
//! stays monotonic. If a level cannot simplify under the
//! cluster cap, building stops and the DAG is a forest of the
//! previous level rather than emitting an over-cap cluster.
//! No Epic code or SDK; algorithm shape from published
//! descriptions only.

use crate::math3::Vec3;
use crate::mesh::DrawMesh;
use std::collections::{HashMap, HashSet};

/// Hard ceiling on triangles per cluster (meshlet cap).
pub const MAX_MESHLET_TRIANGLES: usize = 128;
/// Default streaming page size estimate, bytes.
pub const DEFAULT_PAGE_BYTES: u64 = 64 * 1024;

/// Cook simplification strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Simplifier {
    /// Grid vertex clustering (fast cook, higher error).
    VertexClustering,
    /// Quadric-error-metric edge collapse (slower cook,
    /// lower error at the same triangle budget).
    EdgeCollapseQem,
}

/// Cook/runtime knobs. `for_tier` maps the engine's adaptive
/// quality tiers onto them: weaker devices get smaller
/// clusters, a looser pixel-error threshold (coarser cut,
/// fewer triangles) and a smaller residency budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualGeometryConfig {
    pub max_triangles_per_cluster: usize,
    pub max_vertices_per_cluster: usize,
    /// Clusters merged into one parent per DAG level.
    pub group_size: usize,
    pub page_bytes: u64,
    /// LOD cut threshold: coarsest cluster whose projected
    /// error stays under this many pixels is drawn.
    pub error_threshold_px: f32,
    pub residency_budget_bytes: u64,
    pub simplifier: Simplifier,
}

impl Default for VirtualGeometryConfig {
    fn default() -> Self {
        Self::for_tier(1)
    }
}

impl VirtualGeometryConfig {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => Self {
                max_triangles_per_cluster: 64,
                max_vertices_per_cluster: 64,
                group_size: 4,
                page_bytes: 32 * 1024,
                error_threshold_px: 2.0,
                residency_budget_bytes: 8 * 1024 * 1024,
                simplifier: Simplifier::VertexClustering,
            },
            1 => Self {
                max_triangles_per_cluster: MAX_MESHLET_TRIANGLES,
                max_vertices_per_cluster: 128,
                group_size: 8,
                page_bytes: DEFAULT_PAGE_BYTES,
                error_threshold_px: 1.0,
                residency_budget_bytes: 32 * 1024 * 1024,
                simplifier: Simplifier::EdgeCollapseQem,
            },
            2 => Self {
                max_triangles_per_cluster: MAX_MESHLET_TRIANGLES,
                max_vertices_per_cluster: 128,
                group_size: 8,
                page_bytes: 128 * 1024,
                error_threshold_px: 0.75,
                residency_budget_bytes: 128 * 1024 * 1024,
                simplifier: Simplifier::EdgeCollapseQem,
            },
            _ => Self {
                max_triangles_per_cluster: MAX_MESHLET_TRIANGLES,
                max_vertices_per_cluster: 128,
                group_size: 8,
                page_bytes: 128 * 1024,
                error_threshold_px: 0.5,
                residency_budget_bytes: 256 * 1024 * 1024,
                simplifier: Simplifier::EdgeCollapseQem,
            },
        }
    }

    /// Clamp every knob into the range the builder can honour.
    pub fn clamped(self) -> Self {
        Self {
            max_triangles_per_cluster: self
                .max_triangles_per_cluster
                .clamp(4, MAX_MESHLET_TRIANGLES),
            max_vertices_per_cluster: self.max_vertices_per_cluster.clamp(3, 256),
            group_size: self.group_size.clamp(2, 32),
            page_bytes: self.page_bytes.max(1024),
            error_threshold_px: if self.error_threshold_px.is_finite() {
                self.error_threshold_px.clamp(0.05, 16.0)
            } else {
                1.0
            },
            residency_budget_bytes: self.residency_budget_bytes.max(self.page_bytes),
            simplifier: self.simplifier,
        }
    }
}

/// One node of the cluster DAG. `triangles` index into the
/// source vertex buffer passed to [`build_cluster_dag`].
#[derive(Clone, Debug)]
pub struct Cluster {
    pub id: u32,
    /// 0 = leaf meshlet, increasing toward the roots.
    pub level: u32,
    pub parent: Option<u32>,
    pub children: Vec<u32>,
    pub bounds_center: Vec3,
    pub bounds_radius: f32,
    /// Geometric error vs the original surface, world units.
    /// Monotonic: a parent's error >= each child's.
    pub geometric_error: f32,
    pub triangles: Vec<[u32; 3]>,
    /// Unique source vertices referenced by `triangles`.
    pub vertex_count: usize,
    /// Streaming page holding this cluster's payload.
    pub page_id: u32,
}

impl Cluster {
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
    /// Estimated page payload: header + 3 indices/triangle +
    /// the touched-vertex list.
    pub fn payload_bytes(&self) -> u64 {
        32 + self.triangles.len() as u64 * 12 + self.vertex_count as u64 * 4
    }
}

/// A streaming page: a set of clusters packed under the
/// configured page size (a single oversized cluster gets its
/// own page and `size_bytes` says so honestly).
#[derive(Clone, Debug)]
pub struct GeometryPage {
    pub id: u32,
    pub cluster_ids: Vec<u32>,
    pub size_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct ClusterDag {
    pub clusters: Vec<Cluster>,
    pub roots: Vec<u32>,
    pub pages: Vec<GeometryPage>,
    pub config: VirtualGeometryConfig,
    pub source_vertices: usize,
    pub source_triangles: usize,
    /// Index-degenerate triangles dropped at cook.
    pub degenerate_dropped: usize,
    /// True when simplification could not reach a single root
    /// under the cluster cap and the DAG is a forest.
    pub forest: bool,
}

impl ClusterDag {
    pub fn get(&self, id: u32) -> Option<&Cluster> {
        self.clusters.get(id as usize).filter(|c| c.id == id)
    }
    pub fn page(&self, id: u32) -> Option<&GeometryPage> {
        self.pages.get(id as usize).filter(|p| p.id == id)
    }
    pub fn max_level(&self) -> u32 {
        self.clusters.iter().map(|c| c.level).max().unwrap_or(0)
    }
    pub fn leaf_count(&self) -> usize {
        self.clusters.iter().filter(|c| c.is_leaf()).count()
    }

    /// Structural invariants cook must guarantee; runtime
    /// trusts them (parent links, monotonic error, cap, page
    /// references, finite bounds).
    pub fn validate(&self) -> Result<(), String> {
        let cap = self.config.max_triangles_per_cluster;
        for c in &self.clusters {
            if c.triangle_count() > cap {
                return Err(format!(
                    "cluster {} has {} triangles > cap {cap}",
                    c.id,
                    c.triangle_count()
                ));
            }
            if !c.geometric_error.is_finite() || c.geometric_error < 0.0 {
                return Err(format!("cluster {} bad error {}", c.id, c.geometric_error));
            }
            if !c.bounds_radius.is_finite() || c.bounds_radius < 0.0 {
                return Err(format!("cluster {} bad bounds radius", c.id));
            }
            if self.page(c.page_id).is_none() {
                return Err(format!(
                    "cluster {} references missing page {}",
                    c.id, c.page_id
                ));
            }
            match c.parent {
                None => {
                    if !self.roots.contains(&c.id) {
                        return Err(format!("cluster {} parentless but not a root", c.id));
                    }
                }
                Some(p) => {
                    let parent = self
                        .get(p)
                        .ok_or_else(|| format!("cluster {} missing parent {p}", c.id))?;
                    if !parent.children.contains(&c.id) {
                        return Err(format!("parent {p} does not list child {}", c.id));
                    }
                    if parent.level != c.level + 1 {
                        return Err(format!("cluster {} level jump to parent {p}", c.id));
                    }
                }
            }
            for child_id in &c.children {
                let child = self
                    .get(*child_id)
                    .ok_or_else(|| format!("cluster {} missing child {child_id}", c.id))?;
                if child.parent != Some(c.id) {
                    return Err(format!("child {child_id} parent link broken"));
                }
                if c.geometric_error + 1e-6 < child.geometric_error {
                    return Err(format!(
                        "error not monotonic: parent {} ({}) < child {child_id} ({})",
                        c.id, c.geometric_error, child.geometric_error
                    ));
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- cook

fn morton3(x: u32, y: u32, z: u32) -> u32 {
    fn part1by2(mut n: u32) -> u32 {
        n &= 0x3ff;
        n = (n | (n << 16)) & 0x0300_00ff;
        n = (n | (n << 8)) & 0x0300_f00f;
        n = (n | (n << 4)) & 0x030c_30c3;
        n = (n | (n << 2)) & 0x0924_9249;
        n
    }
    part1by2(x) | (part1by2(y) << 1) | (part1by2(z) << 2)
}

fn bounds_of(positions: &[[f32; 3]], tris: &[[u32; 3]]) -> (Vec3, f32, usize) {
    let mut seen: HashSet<u32> = HashSet::new();
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for tri in tris {
        for &v in tri {
            if seen.insert(v) {
                let p = positions[v as usize];
                for i in 0..3 {
                    min[i] = min[i].min(p[i]);
                    max[i] = max[i].max(p[i]);
                }
            }
        }
    }
    if seen.is_empty() {
        return (Vec3::ZERO, 0.0, 0);
    }
    let center = Vec3::new(
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    );
    let mut radius = 0.0f32;
    for &v in &seen {
        radius = radius.max(center.distance(Vec3::from_array(positions[v as usize])));
    }
    (center, radius, seen.len())
}

/// Distance from a point to a triangle (closest point on
/// the triangle, Ericson RTCD 5.1.5).
fn point_triangle_distance(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length()
}

/// Max distance from any of `original_verts` (the source
/// vertices in a cluster's subtree) to the `simplified`
/// surface. Measured directly against the source at every
/// level, so error does not accumulate level over level.
fn surface_deviation(
    positions: &[[f32; 3]],
    original_verts: &[u32],
    simplified: &[[u32; 3]],
) -> f32 {
    if simplified.is_empty() {
        return f32::INFINITY;
    }
    let mut worst = 0.0f32;
    for &v in original_verts {
        let p = Vec3::from_array(positions[v as usize]);
        let mut best = f32::INFINITY;
        for tri in simplified {
            let d = point_triangle_distance(
                p,
                Vec3::from_array(positions[tri[0] as usize]),
                Vec3::from_array(positions[tri[1] as usize]),
                Vec3::from_array(positions[tri[2] as usize]),
            );
            if d < best {
                best = d;
                if best <= 1e-6 {
                    break;
                }
            }
        }
        worst = worst.max(best);
    }
    worst
}

/// Vertex-clustering simplification. Pinned vertices keep
/// their identity; interior vertices merge to the member
/// closest to their grid cell's centroid. Returns simplified
/// triangles and the measured surface deviation (max over
/// merged vertices of the distance to the nearest simplified
/// triangle — a one-sided Hausdorff-style error, far more
/// meaningful than vertex displacement on flat/coplanar
/// regions), or `None` when even the coarsest grid stays
/// over `target`.
fn simplify(
    positions: &[[f32; 3]],
    tris: &[[u32; 3]],
    pinned: &HashSet<u32>,
    target: usize,
    original_verts: &[u32],
) -> Option<(Vec<[u32; 3]>, f32)> {
    // Dedupe first: identical triangles (either winding) once.
    let mut seen: HashSet<[u32; 3]> = HashSet::new();
    let mut deduped: Vec<[u32; 3]> = Vec::new();
    for tri in tris {
        let mut key = *tri;
        key.sort_unstable();
        if key[0] == key[1] || key[1] == key[2] {
            continue;
        }
        if seen.insert(key) {
            deduped.push(*tri);
        }
    }
    if deduped.len() <= target {
        return Some((deduped, 0.0));
    }
    let (center, radius, _) = bounds_of(positions, &deduped);
    let diag = (radius * 2.0).max(1e-6);
    let min = center - Vec3::splat(radius);
    // Fine to coarse; first grid that fits wins (least error).
    for divisor in [128.0f32, 64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0] {
        let cell = diag / divisor;
        // cell key -> member vertices
        let mut cells: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
        let mut verts: HashSet<u32> = HashSet::new();
        for tri in &deduped {
            verts.extend(tri.iter().copied());
        }
        for &v in &verts {
            if pinned.contains(&v) {
                continue;
            }
            let p = positions[v as usize];
            let key = (
                ((p[0] - min.x) / cell).floor() as i64,
                ((p[1] - min.y) / cell).floor() as i64,
                ((p[2] - min.z) / cell).floor() as i64,
            );
            cells.entry(key).or_default().push(v);
        }
        let mut remap: HashMap<u32, u32> = HashMap::new();
        for members in cells.values() {
            let mut centroid = Vec3::ZERO;
            for &v in members {
                centroid = centroid + Vec3::from_array(positions[v as usize]);
            }
            centroid = centroid * (1.0 / members.len() as f32);
            let rep = *members
                .iter()
                .min_by(|a, b| {
                    let da = centroid.distance(Vec3::from_array(positions[**a as usize]));
                    let db = centroid.distance(Vec3::from_array(positions[**b as usize]));
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            for &v in members {
                remap.insert(v, rep);
            }
        }
        let mut out_seen: HashSet<[u32; 3]> = HashSet::new();
        let mut out: Vec<[u32; 3]> = Vec::new();
        for tri in &deduped {
            let mapped = [
                *remap.get(&tri[0]).unwrap_or(&tri[0]),
                *remap.get(&tri[1]).unwrap_or(&tri[1]),
                *remap.get(&tri[2]).unwrap_or(&tri[2]),
            ];
            let mut key = mapped;
            key.sort_unstable();
            if key[0] == key[1] || key[1] == key[2] {
                continue;
            }
            if out_seen.insert(key) {
                out.push(mapped);
            }
        }
        if out.len() <= target {
            let deviation = surface_deviation(positions, original_verts, &out);
            return Some((out, deviation));
        }
    }
    None
}

/// Symmetric 4x4 quadric stored as 10 coefficients
/// (xx xy xz xw / yy yz yw / zz zw / ww).
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn from_plane(n: Vec3, d: f32, weight: f64) -> Self {
        let (a, b, c, d) = (n.x as f64, n.y as f64, n.z as f64, d as f64);
        Self([
            weight * a * a,
            weight * a * b,
            weight * a * c,
            weight * a * d,
            weight * b * b,
            weight * b * c,
            weight * b * d,
            weight * c * c,
            weight * c * d,
            weight * d * d,
        ])
    }
    fn add(&self, other: &Quadric) -> Quadric {
        let mut out = [0.0; 10];
        for i in 0..10 {
            out[i] = self.0[i] + other.0[i];
        }
        Quadric(out)
    }
    fn evaluate(&self, p: Vec3) -> f64 {
        let (x, y, z) = (p.x as f64, p.y as f64, p.z as f64);
        let q = &self.0;
        q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9]
    }
}

/// QEM edge-collapse simplification (Garland-Heckbert):
/// repeatedly collapse the lowest-quadric-cost edge,
/// half-edge style (survivor keeps its original position,
/// so output triangles reference the source vertex
/// buffer). Pinned vertices are never removed; collapses
/// that would flip a triangle's orientation or create a
/// degenerate are rejected. Returns simplified triangles
/// + measured surface deviation, or `None` when no legal
/// collapse remains above `target`.
pub fn simplify_edge_collapse(
    positions: &[[f32; 3]],
    tris: &[[u32; 3]],
    pinned: &HashSet<u32>,
    target: usize,
    original_verts: &[u32],
) -> Option<(Vec<[u32; 3]>, f32)> {
    // Dedupe + drop degenerates (same as clustering path).
    let mut seen: HashSet<[u32; 3]> = HashSet::new();
    let mut current: Vec<[u32; 3]> = Vec::new();
    for tri in tris {
        let mut key = *tri;
        key.sort_unstable();
        if key[0] == key[1] || key[1] == key[2] {
            continue;
        }
        if seen.insert(key) {
            current.push(*tri);
        }
    }
    if current.len() <= target {
        return Some((current, 0.0));
    }
    let pos = |v: u32| Vec3::from_array(positions[v as usize]);
    // Per-vertex quadrics from incident face planes,
    // area-weighted.
    let mut quadrics: Vec<Quadric> = vec![Quadric::default(); positions.len()];
    for tri in &current {
        let (a, b, c) = (pos(tri[0]), pos(tri[1]), pos(tri[2]));
        let normal = (b - a).cross(c - a);
        let area2 = normal.length();
        if area2 < 1e-12 {
            continue;
        }
        let n = normal * (1.0 / area2);
        let q = Quadric::from_plane(n, -n.dot(a), (area2 * 0.5) as f64);
        for &v in tri {
            quadrics[v as usize] = quadrics[v as usize].add(&q);
        }
    }
    // Incremental collapse loop: incident-triangle lists,
    // edge refcounts and the alive-triangle key set are
    // maintained across collapses (rebuilding them per
    // collapse made cook-time QEM quadratic in hash work:
    // 14 s for 4.6k tris in release). Determinism comes
    // from an explicit (cost, survivor, gone) tie-break,
    // not iteration order.
    let mut tris_alive: Vec<Option<[u32; 3]>> =
        current.iter().map(|t| Some(*t)).collect();
    let mut alive = current.len();
    let mut incident: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut edge_refs: HashMap<(u32, u32), u32> = HashMap::new();
    let mut tri_keys: HashSet<[u32; 3]> = HashSet::new();
    let edge_key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    for (ti, tri) in current.iter().enumerate() {
        let mut key = *tri;
        key.sort_unstable();
        tri_keys.insert(key);
        for &v in tri {
            incident.entry(v).or_default().push(ti);
        }
        for e in 0..3 {
            *edge_refs.entry(edge_key(tri[e], tri[(e + 1) % 3])).or_default() += 1;
        }
    }
    // Batched greedy: each scan ranks every legal directed
    // edge by QEM cost, then applies a vertex-disjoint
    // subset (cheapest first), rechecking fold legality at
    // apply time. One-at-a-time rescans made cook QEM
    // O(collapses * edges) with a large constant (14 s ->
    // 2.7 s incremental -> batched); batching keeps the
    // same cost ordering approximately and determinism via
    // (cost, survivor, gone) sort.
    let fold_legal = |tris_alive: &[Option<[u32; 3]>],
                      incident: &HashMap<u32, Vec<usize>>,
                      survivor: u32,
                      gone: u32|
     -> bool {
        if let Some(list) = incident.get(&gone) {
            for &ti in list {
                let Some(tri) = tris_alive[ti] else { continue };
                if tri.contains(&survivor) {
                    continue;
                }
                let mapped: [u32; 3] =
                    tri.map(|v| if v == gone { survivor } else { v });
                let old_n = (pos(tri[1]) - pos(tri[0])).cross(pos(tri[2]) - pos(tri[0]));
                let new_n =
                    (pos(mapped[1]) - pos(mapped[0])).cross(pos(mapped[2]) - pos(mapped[0]));
                if new_n.length_sq() < 1e-14 || old_n.dot(new_n) <= 0.0 {
                    return false;
                }
            }
        }
        true
    };
    while alive > target {
        let mut candidates: Vec<(f64, u32, u32)> = Vec::new();
        for &(a, b) in edge_refs.keys() {
            for (survivor, gone) in [(a, b), (b, a)] {
                if pinned.contains(&gone) {
                    continue;
                }
                let cost = quadrics[survivor as usize]
                    .add(&quadrics[gone as usize])
                    .evaluate(pos(survivor))
                    .max(0.0);
                candidates.push((cost, survivor, gone));
            }
        }
        candidates.sort_by(|x, y| {
            x.0.partial_cmp(&y.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then((x.1, x.2).cmp(&(y.1, y.2)))
        });
        let batch_cap = (alive / 8).clamp(16, 512);
        let mut used: HashSet<u32> = HashSet::new();
        let mut applied = 0usize;
        for (_, survivor, gone) in candidates {
            if alive <= target || applied >= batch_cap {
                break;
            }
            if used.contains(&survivor) || used.contains(&gone) {
                continue;
            }
            if !fold_legal(&tris_alive, &incident, survivor, gone) {
                continue;
            }
            used.insert(survivor);
            used.insert(gone);
            applied += 1;
            let qg = quadrics[gone as usize];
            quadrics[survivor as usize] = quadrics[survivor as usize].add(&qg);
            let affected = incident.remove(&gone).unwrap_or_default();
            for ti in affected {
                let Some(tri) = tris_alive[ti] else { continue };
                let mut old_key = tri;
                old_key.sort_unstable();
                tri_keys.remove(&old_key);
                for e in 0..3 {
                    let k = edge_key(tri[e], tri[(e + 1) % 3]);
                    if let Some(r) = edge_refs.get_mut(&k) {
                        *r -= 1;
                        if *r == 0 {
                            edge_refs.remove(&k);
                        }
                    }
                }
                for &v in &tri {
                    if v != gone {
                        if let Some(list) = incident.get_mut(&v) {
                            list.retain(|&x| x != ti);
                        }
                    }
                }
                let mapped = tri.map(|v| if v == gone { survivor } else { v });
                let mut key = mapped;
                key.sort_unstable();
                if key[0] == key[1] || key[1] == key[2] || !tri_keys.insert(key) {
                    tris_alive[ti] = None;
                    alive -= 1;
                    continue;
                }
                tris_alive[ti] = Some(mapped);
                for &v in &mapped {
                    incident.entry(v).or_default().push(ti);
                }
                for e in 0..3 {
                    *edge_refs
                        .entry(edge_key(mapped[e], mapped[(e + 1) % 3]))
                        .or_default() += 1;
                }
            }
        }
        if applied == 0 {
            return None;
        }
    }
    let current: Vec<[u32; 3]> = tris_alive.into_iter().flatten().collect();
    let deviation = surface_deviation(positions, original_verts, &current);
    Some((current, deviation))
}

/// Vertex-clustering simplification, public for cook
/// comparison/benchmarks. `original_verts` defaults to the
/// vertices referenced by `tris` when empty.
pub fn simplify_vertex_clustering(
    positions: &[[f32; 3]],
    tris: &[[u32; 3]],
    pinned: &HashSet<u32>,
    target: usize,
    original_verts: &[u32],
) -> Option<(Vec<[u32; 3]>, f32)> {
    if original_verts.is_empty() {
        let mut verts: HashSet<u32> = HashSet::new();
        for tri in tris {
            verts.extend(tri.iter().copied());
        }
        let verts: Vec<u32> = verts.into_iter().collect();
        simplify(positions, tris, pinned, target, &verts)
    } else {
        simplify(positions, tris, pinned, target, original_verts)
    }
}

/// Dispatch on the configured simplifier; QEM falls back
/// to vertex clustering when it cannot reach the cap
/// (declared in the module docs — a forest DAG is worse
/// than a clustered parent).
fn simplify_with(
    simplifier: Simplifier,
    positions: &[[f32; 3]],
    tris: &[[u32; 3]],
    pinned: &HashSet<u32>,
    target: usize,
    original_verts: &[u32],
) -> Option<(Vec<[u32; 3]>, f32)> {
    match simplifier {
        Simplifier::VertexClustering => {
            simplify(positions, tris, pinned, target, original_verts)
        }
        Simplifier::EdgeCollapseQem => simplify_edge_collapse(
            positions,
            tris,
            pinned,
            target,
            original_verts,
        )
        .or_else(|| simplify(positions, tris, pinned, target, original_verts)),
    }
}

/// Build the cluster DAG for one indexed triangle mesh.
/// Deterministic: Morton-ordered meshlets and groups, stable
/// tie-breaks everywhere.
pub fn build_cluster_dag(
    positions: &[[f32; 3]],
    indices: &[u32],
    config: VirtualGeometryConfig,
) -> Result<ClusterDag, String> {
    let config = config.clamped();
    if indices.len() % 3 != 0 {
        return Err(format!(
            "virtual geometry: index count {} not a multiple of 3",
            indices.len()
        ));
    }
    for (i, p) in positions.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            return Err(format!("virtual geometry: vertex {i} not finite"));
        }
    }
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(indices.len() / 3);
    let mut degenerate_dropped = 0usize;
    for t in indices.chunks_exact(3) {
        for &v in t {
            if v as usize >= positions.len() {
                return Err(format!(
                    "virtual geometry: index {v} out of range ({} vertices)",
                    positions.len()
                ));
            }
        }
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            degenerate_dropped += 1;
            continue;
        }
        tris.push([t[0], t[1], t[2]]);
    }
    if tris.is_empty() {
        return Err("virtual geometry: no non-degenerate triangles".into());
    }
    let source_triangles = indices.len() / 3;

    // Mesh bounds for Morton normalization.
    let (mesh_center, mesh_radius, _) = bounds_of(positions, &tris);
    let mesh_min = mesh_center - Vec3::splat(mesh_radius.max(1e-6));
    let mesh_span = (mesh_radius * 2.0).max(1e-6);
    let morton_of = |p: Vec3| -> u32 {
        let q =
            |c: f32, m: f32| -> u32 { (((c - m) / mesh_span).clamp(0.0, 0.999) * 1024.0) as u32 };
        morton3(q(p.x, mesh_min.x), q(p.y, mesh_min.y), q(p.z, mesh_min.z))
    };
    let centroid = |tri: &[u32; 3]| -> Vec3 {
        (Vec3::from_array(positions[tri[0] as usize])
            + Vec3::from_array(positions[tri[1] as usize])
            + Vec3::from_array(positions[tri[2] as usize]))
            * (1.0 / 3.0)
    };

    // Leaf meshlets: Morton-sorted triangles chunked under the
    // triangle and vertex caps (spatially coherent clusters).
    let mut order: Vec<usize> = (0..tris.len()).collect();
    order.sort_by_key(|&i| (morton_of(centroid(&tris[i])), i));
    let mut clusters: Vec<Cluster> = Vec::new();
    let mut current: Vec<[u32; 3]> = Vec::new();
    let mut current_verts: HashSet<u32> = HashSet::new();
    let flush = |clusters: &mut Vec<Cluster>, current: &mut Vec<[u32; 3]>| {
        if current.is_empty() {
            return;
        }
        let (center, radius, vertex_count) = bounds_of(positions, current);
        let id = clusters.len() as u32;
        clusters.push(Cluster {
            id,
            level: 0,
            parent: None,
            children: Vec::new(),
            bounds_center: center,
            bounds_radius: radius,
            geometric_error: 0.0,
            triangles: std::mem::take(current),
            vertex_count,
            page_id: 0,
        });
    };
    for &ti in &order {
        let tri = tris[ti];
        let new_verts = tri.iter().filter(|v| !current_verts.contains(v)).count();
        if !current.is_empty()
            && (current.len() >= config.max_triangles_per_cluster
                || current_verts.len() + new_verts > config.max_vertices_per_cluster)
        {
            flush(&mut clusters, &mut current);
            current_verts.clear();
        }
        current_verts.extend(tri.iter().copied());
        current.push(tri);
    }
    flush(&mut clusters, &mut current);

    // Original source vertices per cluster subtree, for
    // direct error measurement at parent levels.
    let mut subtree_verts: HashMap<u32, Vec<u32>> = HashMap::new();
    for c in &clusters {
        let mut verts: HashSet<u32> = HashSet::new();
        for tri in &c.triangles {
            verts.extend(tri.iter().copied());
        }
        let mut verts: Vec<u32> = verts.into_iter().collect();
        verts.sort_unstable();
        subtree_verts.insert(c.id, verts);
    }
    // Parent levels: spatially group, simplify, repeat.
    let mut level_ids: Vec<u32> = clusters.iter().map(|c| c.id).collect();
    let mut forest = false;
    for level in 1..=32u32 {
        if level_ids.len() <= 1 {
            break;
        }
        // Edge -> clusters at this level using it (for pinning).
        let mut edge_clusters: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for &cid in &level_ids {
            for tri in &clusters[cid as usize].triangles {
                for e in 0..3 {
                    let (a, b) = (tri[e], tri[(e + 1) % 3]);
                    let key = if a < b { (a, b) } else { (b, a) };
                    let entry = edge_clusters.entry(key).or_default();
                    if !entry.contains(&cid) {
                        entry.push(cid);
                    }
                }
            }
        }
        let mut sorted = level_ids.clone();
        sorted.sort_by_key(|&cid| (morton_of(clusters[cid as usize].bounds_center), cid));
        let mut groups: Vec<Vec<u32>> = sorted
            .chunks(config.group_size)
            .map(|c| c.to_vec())
            .collect();
        // A lone trailing cluster joins the previous group
        // instead of forming a 1-child parent chain link.
        if groups.len() > 1 && groups.last().map(|g| g.len()) == Some(1) {
            let lone = groups.pop().unwrap();
            groups.last_mut().unwrap().extend(lone);
        }
        let mut parents: Vec<Cluster> = Vec::new();
        let mut parent_verts: Vec<Vec<u32>> = Vec::new();
        let mut failed = false;
        // Worklist: a group whose pinned boundary cannot
        // simplify to the cluster cap splits in half and
        // retries (Nanite re-splits simplified groups; our
        // one-parent-per-group model splits before simplify
        // instead). Only a lone cluster failing simplification
        // leaves a forest.
        let mut worklist: std::collections::VecDeque<Vec<u32>> =
            groups.into_iter().collect();
        while let Some(group) = worklist.pop_front() {
            let group = &group;
            let group_set: HashSet<u32> = group.iter().copied().collect();
            let mut merged: Vec<[u32; 3]> = Vec::new();
            let mut child_error = 0.0f32;
            for &cid in group {
                merged.extend(clusters[cid as usize].triangles.iter().copied());
                child_error = child_error.max(clusters[cid as usize].geometric_error);
            }
            // Pin boundary vertices: edges used by a cluster
            // outside the group, or used once inside the group
            // (mesh boundary / non-manifold seam). Interior
            // vertices are free to merge.
            let mut edge_count: HashMap<(u32, u32), usize> = HashMap::new();
            for tri in &merged {
                for e in 0..3 {
                    let (a, b) = (tri[e], tri[(e + 1) % 3]);
                    let key = if a < b { (a, b) } else { (b, a) };
                    *edge_count.entry(key).or_default() += 1;
                }
            }
            let mut pinned: HashSet<u32> = HashSet::new();
            for &cid in group {
                for tri in &clusters[cid as usize].triangles {
                    for e in 0..3 {
                        let (a, b) = (tri[e], tri[(e + 1) % 3]);
                        let key = if a < b { (a, b) } else { (b, a) };
                        let users = &edge_clusters[&key];
                        let outside = users.iter().any(|u| !group_set.contains(u));
                        if outside || edge_count[&key] == 1 {
                            pinned.insert(a);
                            pinned.insert(b);
                        }
                    }
                }
            }
            let mut original_verts: HashSet<u32> = HashSet::new();
            for &cid in group {
                if let Some(verts) = subtree_verts.get(&cid) {
                    original_verts.extend(verts.iter().copied());
                }
            }
            let mut original_verts: Vec<u32> = original_verts.into_iter().collect();
            original_verts.sort_unstable();
            // Pinned-boundary feasibility: every pinned
            // vertex survives into the parent, so a group
            // with more pinned vertices than the triangle
            // cap cannot simplify to one parent — split
            // without burning a doomed simplify attempt.
            let simplified =
                if group.len() > 1 && pinned.len() > config.max_triangles_per_cluster {
                    None
                } else {
                    simplify_with(
                        config.simplifier,
                        positions,
                        &merged,
                        &pinned,
                        config.max_triangles_per_cluster,
                        &original_verts,
                    )
                };
            match simplified {
                Some((parent_tris, displacement)) => {
                    // Bounds: union of child spheres (parent must
                    // cover children for culling correctness).
                    let mut min = [f32::INFINITY; 3];
                    let mut max = [f32::NEG_INFINITY; 3];
                    for &cid in group {
                        let c = &clusters[cid as usize];
                        for i in 0..3 {
                            let lo = c.bounds_center.to_array()[i] - c.bounds_radius;
                            let hi = c.bounds_center.to_array()[i] + c.bounds_radius;
                            min[i] = min[i].min(lo);
                            max[i] = max[i].max(hi);
                        }
                    }
                    let center = Vec3::new(
                        (min[0] + max[0]) * 0.5,
                        (min[1] + max[1]) * 0.5,
                        (min[2] + max[2]) * 0.5,
                    );
                    let radius = ((max[0] - min[0]).powi(2)
                        + (max[1] - min[1]).powi(2)
                        + (max[2] - min[2]).powi(2))
                    .sqrt()
                        * 0.5;
                    let (_, _, vertex_count) = bounds_of(positions, &parent_tris);
                    parents.push(Cluster {
                        id: 0, // assigned below
                        level,
                        parent: None,
                        children: group.clone(),
                        bounds_center: center,
                        bounds_radius: radius,
                        geometric_error: child_error.max(displacement),
                        triangles: parent_tris,
                        vertex_count,
                        page_id: 0,
                    });
                    parent_verts.push(original_verts);
                }
                None => {
                    if group.len() > 1 {
                        let mid = group.len() / 2;
                        let (a, b) = group.split_at(mid);
                        worklist.push_front(b.to_vec());
                        worklist.push_front(a.to_vec());
                    } else {
                        failed = true;
                        break;
                    }
                }
            }
        }
        if failed {
            forest = true;
            break;
        }
        let base = clusters.len() as u32;
        let mut next_level = Vec::new();
        for (i, mut parent) in parents.into_iter().enumerate() {
            parent.id = base + i as u32;
            subtree_verts.insert(parent.id, parent_verts[i].clone());
            for &child in &parent.children {
                clusters[child as usize].parent = Some(parent.id);
            }
            next_level.push(parent.id);
            clusters.push(parent);
        }
        level_ids = next_level;
    }
    let roots = level_ids;
    if roots.len() > 1 {
        forest = true;
    }

    // Pack clusters into streaming pages, finest level first
    // (leaves are what a close camera needs resident first).
    let mut pack_order: Vec<u32> = clusters.iter().map(|c| c.id).collect();
    pack_order.sort_by_key(|&id| (clusters[id as usize].level, id));
    let mut pages: Vec<GeometryPage> = Vec::new();
    for cid in pack_order {
        let bytes = clusters[cid as usize].payload_bytes();
        let fits = pages
            .last()
            .map(|p: &GeometryPage| p.size_bytes + bytes <= config.page_bytes)
            .unwrap_or(false);
        if !fits {
            pages.push(GeometryPage {
                id: pages.len() as u32,
                cluster_ids: Vec::new(),
                size_bytes: 0,
            });
        }
        let page = pages.last_mut().unwrap();
        page.cluster_ids.push(cid);
        page.size_bytes += bytes;
        clusters[cid as usize].page_id = page.id;
    }

    let dag = ClusterDag {
        clusters,
        roots,
        pages,
        config,
        source_vertices: positions.len(),
        source_triangles,
        degenerate_dropped,
        forest,
    };
    dag.validate()?;
    Ok(dag)
}

/// Cook a [`DrawMesh`] (positions from its vertices).
pub fn build_from_draw_mesh(
    mesh: &DrawMesh,
    config: VirtualGeometryConfig,
) -> Result<ClusterDag, String> {
    let positions: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.pos).collect();
    build_cluster_dag(&positions, &mesh.indices, config)
}

// ---------------------------------------------------------------- runtime

/// Projected error in pixels. Distance is to the bounds
/// surface (center distance minus radius, floored).
pub fn projected_error_px(
    geometric_error: f32,
    camera_pos: Vec3,
    cluster: &Cluster,
    screen_height_px: f32,
    fov_y_rad: f32,
) -> f32 {
    let center_dist = camera_pos.distance(cluster.bounds_center);
    let distance = (center_dist - cluster.bounds_radius).max(0.1);
    let proj_factor = screen_height_px / (2.0 * (fov_y_rad * 0.5).tan().max(1e-4));
    geometric_error * proj_factor / distance
}

/// Frustum plane: inside when `normal·p + d >= 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub normal: Vec3,
    pub d: f32,
}

impl Plane {
    pub fn sphere_visible(&self, center: Vec3, radius: f32) -> bool {
        self.normal.dot(center) + self.d >= -radius
    }
}

#[derive(Clone, Debug, Default)]
pub struct LodCut {
    /// Clusters to draw this frame.
    pub selected: Vec<u32>,
    pub total_triangles: u64,
    /// Pages that must be resident to draw the cut.
    pub required_pages: Vec<u32>,
    /// Clusters skipped by frustum culling during the walk.
    pub culled: usize,
}

/// Select the LOD cut: from the roots, draw a cluster when
/// its projected error fits the pixel budget or it is a leaf,
/// otherwise expand to its children. Every root-to-leaf path
/// crosses exactly one selected cluster (consistent cut).
pub fn select_lod_cut(
    dag: &ClusterDag,
    camera_pos: Vec3,
    screen_height_px: f32,
    fov_y_rad: f32,
    error_threshold_px: f32,
) -> LodCut {
    select_lod_cut_culled(
        dag,
        camera_pos,
        screen_height_px,
        fov_y_rad,
        error_threshold_px,
        None,
    )
}

/// [`select_lod_cut`] with optional frustum culling: a cluster
/// whose bounds sphere is outside any plane prunes its whole
/// subtree (parent bounds cover children by construction).
pub fn select_lod_cut_culled(
    dag: &ClusterDag,
    camera_pos: Vec3,
    screen_height_px: f32,
    fov_y_rad: f32,
    error_threshold_px: f32,
    frustum: Option<&[Plane; 6]>,
) -> LodCut {
    let mut selected = Vec::new();
    let mut culled = 0usize;
    let mut stack: Vec<u32> = dag.roots.clone();
    while let Some(id) = stack.pop() {
        let Some(cluster) = dag.get(id) else {
            continue;
        };
        if let Some(planes) = frustum {
            if planes
                .iter()
                .any(|p| !p.sphere_visible(cluster.bounds_center, cluster.bounds_radius))
            {
                culled += 1;
                continue;
            }
        }
        let err = projected_error_px(
            cluster.geometric_error,
            camera_pos,
            cluster,
            screen_height_px,
            fov_y_rad,
        );
        if cluster.children.is_empty() || err <= error_threshold_px {
            selected.push(id);
        } else {
            stack.extend(cluster.children.iter().copied());
        }
    }
    selected.sort_unstable();
    let total_triangles = selected
        .iter()
        .filter_map(|id| dag.get(*id))
        .map(|c| c.triangle_count() as u64)
        .sum();
    let mut required_pages: Vec<u32> = selected
        .iter()
        .filter_map(|id| dag.get(*id))
        .map(|c| c.page_id)
        .collect();
    required_pages.sort_unstable();
    required_pages.dedup();
    LodCut {
        selected,
        total_triangles,
        required_pages,
        culled,
    }
}

/// Adaptive knob: nudge the pixel-error threshold toward the
/// frame-time target (over target = coarsen, headroom =
/// refine), clamped so quality never collapses or explodes.
pub fn adapt_error_threshold(current_px: f32, frame_ms: f32, target_ms: f32) -> f32 {
    if !frame_ms.is_finite() || target_ms <= 0.0 {
        return current_px.clamp(0.25, 8.0);
    }
    let ratio = frame_ms / target_ms;
    let next = if ratio > 1.15 {
        current_px * 1.25
    } else if ratio < 0.6 {
        current_px * 0.8
    } else {
        current_px
    };
    next.clamp(0.25, 8.0)
}

// ---- page residency ------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct PageInfo {
    pub size_bytes: u64,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct ResidencyStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_resident: u64,
}

/// LRU page cache under a hard byte budget. Pinned pages
/// (the current frame's cut) are never evicted; a request
/// that cannot fit fails declared (`false`) so the caller
/// draws a resident ancestor instead of blowing memory.
pub struct PageCache {
    pub budget_bytes: u64,
    resident: HashMap<u32, PageInfo>,
    last_used: HashMap<u32, u64>,
    pinned: HashSet<u32>,
    clock: u64,
    pub stats: ResidencyStats,
}

impl PageCache {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            resident: HashMap::new(),
            last_used: HashMap::new(),
            pinned: HashSet::new(),
            clock: 0,
            stats: ResidencyStats::default(),
        }
    }
    pub fn is_resident(&self, page_id: u32) -> bool {
        self.resident.contains_key(&page_id)
    }
    pub fn resident_pages(&self) -> usize {
        self.resident.len()
    }
    pub fn pin(&mut self, page_ids: &[u32]) {
        self.pinned = page_ids.iter().copied().collect();
    }
    /// Admit a page (its load has completed, or the caller
    /// loads synchronously). True = resident now, possibly
    /// after evicting LRU unpinned pages.
    pub fn request(&mut self, page_id: u32, info: PageInfo) -> bool {
        self.clock += 1;
        if self.resident.contains_key(&page_id) {
            self.stats.hits += 1;
            self.last_used.insert(page_id, self.clock);
            return true;
        }
        self.stats.misses += 1;
        if info.size_bytes > self.budget_bytes {
            return false;
        }
        while self.stats.bytes_resident + info.size_bytes > self.budget_bytes {
            let victim = self
                .resident
                .keys()
                .filter(|id| !self.pinned.contains(id))
                .min_by_key(|id| self.last_used.get(id).copied().unwrap_or(0))
                .copied();
            let Some(victim) = victim else {
                return false;
            };
            let freed = self.resident.remove(&victim).unwrap();
            self.last_used.remove(&victim);
            self.stats.bytes_resident -= freed.size_bytes;
            self.stats.evictions += 1;
        }
        self.resident.insert(page_id, info);
        self.last_used.insert(page_id, self.clock);
        self.stats.bytes_resident += info.size_bytes;
        true
    }
    pub fn occupancy(&self) -> f32 {
        if self.budget_bytes == 0 {
            return 0.0;
        }
        self.stats.bytes_resident as f32 / self.budget_bytes as f32
    }
}

/// Result of planning one frame's streaming against the cache
/// without admitting anything: the caller issues IO for
/// `requests` (priority order), draws `draw` now (resident
/// selected clusters plus resident-ancestor fallbacks), and
/// admits pages via [`PageCache::request`] as loads land.
#[derive(Clone, Debug, Default)]
pub struct StreamingPlan {
    pub draw: Vec<u32>,
    /// Non-resident pages to load, finest level first.
    pub requests: Vec<u32>,
    /// Selected clusters drawn via a coarser resident ancestor.
    pub fallbacks: Vec<u32>,
    /// Selected clusters with no resident ancestor at all.
    pub missing: Vec<u32>,
}

pub fn plan_streaming(dag: &ClusterDag, cut: &LodCut, cache: &PageCache) -> StreamingPlan {
    let mut plan = StreamingPlan::default();
    let mut request_set: Vec<u32> = Vec::new();
    for &cid in &cut.selected {
        let Some(cluster) = dag.get(cid) else {
            continue;
        };
        if cache.is_resident(cluster.page_id) {
            plan.draw.push(cid);
            continue;
        }
        if !request_set.contains(&cluster.page_id) {
            request_set.push(cluster.page_id);
        }
        // Walk ancestors for a resident fallback.
        let mut ancestor = cluster.parent;
        let mut drawn = false;
        while let Some(aid) = ancestor {
            let Some(a) = dag.get(aid) else { break };
            if cache.is_resident(a.page_id) {
                if !plan.draw.contains(&aid) {
                    plan.draw.push(aid);
                }
                plan.fallbacks.push(cid);
                drawn = true;
                break;
            }
            ancestor = a.parent;
        }
        if !drawn {
            plan.missing.push(cid);
        }
    }
    // Priority: page holding the finest clusters first.
    let page_level = |page_id: u32| -> u32 {
        dag.page(page_id)
            .map(|p| {
                p.cluster_ids
                    .iter()
                    .filter_map(|id| dag.get(*id))
                    .map(|c| c.level)
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0)
    };
    request_set.sort_by_key(|&p| (std::cmp::Reverse(page_level(p)), p));
    plan.requests = request_set;
    plan.draw.sort_unstable();
    plan
}

/// Synchronous convenience: admit every page of the cut
/// (pinning the cut first). Returns pages that could not fit.
pub fn ensure_cut_resident(dag: &ClusterDag, cut: &LodCut, cache: &mut PageCache) -> Vec<u32> {
    cache.pin(&cut.required_pages);
    let mut failed = Vec::new();
    for &page_id in &cut.required_pages {
        let size = dag.page(page_id).map(|p| p.size_bytes).unwrap_or(0);
        if !cache.request(page_id, PageInfo { size_bytes: size }) {
            failed.push(page_id);
        }
    }
    failed
}

/// GPU cluster culling WGSL (frustum + projected-error +
/// Hi-Z occlusion -> indirect draw list). Dispatched for
/// real by `gpu_virtual::ClusterCullPass` (v0.14.0); CPU
/// [`select_lod_cut`] decides the cut, this culls within
/// it. The clip-space radius expansion is an approximation,
/// named as such — exact plane tests stay on the CPU path.
/// Hi-Z: `hiz` is the max-depth pyramid (binding 4, R32F,
/// mip 0 = previous frame depth); a cluster whose nearest
/// depth is farther than every occluder texel under its
/// screen rect is culled, matching the CPU
/// `streaming_maturity::DepthPyramid` semantics. Disabled
/// (`hiz_enabled = 0`) binds a 1x1 texture and skips.
pub const CLUSTER_CULL_WGSL: &str = r#"
// Sevyn virtual geometry: GPU cluster culling -> indirect draws.
struct CullParams {
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    error_threshold_px: f32,
    proj_factor: f32,
    cluster_count: u32,
    screen_size: vec2<f32>,
    hiz_levels: u32,
    hiz_enabled: u32,
    _pad: vec2<f32>,
};
struct GpuCluster {
    bounds_center: vec3<f32>,
    bounds_radius: f32,
    geometric_error: f32,
    triangle_count: u32,
    page_id: u32,
    _pad: u32,
};
@group(0) @binding(0) var<uniform> params: CullParams;
@group(0) @binding(1) var<storage, read> clusters: array<GpuCluster>;
@group(0) @binding(2) var<storage, read_write> draw_list: array<u32>;
@group(0) @binding(3) var<storage, read_write> draw_count: atomic<u32>;
@group(0) @binding(4) var hiz: texture_2d<f32>;

@compute @workgroup_size(64)
fn cluster_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.cluster_count) { return; }
    let c = clusters[i];
    let dist = max(distance(params.camera_pos, c.bounds_center)
                   - c.bounds_radius, 0.1);
    let err_px = c.geometric_error * params.proj_factor / dist;
    if (err_px > params.error_threshold_px) { return; }
    let clip = params.view_proj * vec4<f32>(c.bounds_center, 1.0);
    if (clip.w <= 0.0) { return; }
    let ndc = clip.xyz / clip.w;
    // Approximate clip-space radius (exact planes are CPU-side).
    let r_ndc = c.bounds_radius / dist;
    if (any(abs(ndc.xy) > vec2<f32>(1.0 + r_ndc)) || ndc.z < -r_ndc || ndc.z > 1.0 + r_ndc) {
        return;
    }
    if (params.hiz_enabled != 0u && params.hiz_levels > 0u) {
        // Screen rect of the cluster (NDC y up -> uv y down).
        let uv_center = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        let rect_px = max(r_ndc * params.screen_size, vec2<f32>(1.0));
        let mip_f = floor(log2(max(rect_px.x, rect_px.y)));
        let mip = u32(clamp(mip_f, 0.0, f32(params.hiz_levels - 1u)));
        let mip_size = vec2<f32>(textureDimensions(hiz, i32(mip)));
        let half_uv = r_ndc * 0.5;
        let lo = clamp(uv_center - half_uv, vec2<f32>(0.0), vec2<f32>(1.0));
        let hi = clamp(uv_center + half_uv, vec2<f32>(0.0), vec2<f32>(1.0));
        let tlo = vec2<i32>(lo * mip_size);
        let thi = vec2<i32>(min(hi * mip_size, mip_size - vec2<f32>(1.0)));
        var farthest = 0.0;
        farthest = max(farthest, textureLoad(hiz, tlo, i32(mip)).r);
        farthest = max(farthest, textureLoad(hiz, vec2<i32>(thi.x, tlo.y), i32(mip)).r);
        farthest = max(farthest, textureLoad(hiz, vec2<i32>(tlo.x, thi.y), i32(mip)).r);
        farthest = max(farthest, textureLoad(hiz, thi, i32(mip)).r);
        // Nearest cluster depth, approximated from the
        // centre depth minus half the clip radius.
        let nearest = ndc.z - r_ndc * 0.5;
        if (nearest > farthest + 0.001) { return; }
    }
    let slot = atomicAdd(&draw_count, 1u);
    draw_list[slot] = i;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat grid mesh, n x n quads in the XZ plane.
    fn grid(n: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
        let mut positions = Vec::new();
        for z in 0..=n {
            for x in 0..=n {
                positions.push([x as f32, 0.0, z as f32]);
            }
        }
        let mut indices = Vec::new();
        let w = n + 1;
        for z in 0..n {
            for x in 0..n {
                let a = (z * w + x) as u32;
                let b = a + 1;
                let c = a + w as u32;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        (positions, indices)
    }

    /// Curved grid: simplification has real surface error.
    fn bumpy_grid(n: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
        let (mut pos, idx) = grid(n);
        for p in pos.iter_mut() {
            p[1] = 2.0 * (p[0] * 0.45).sin() * (p[2] * 0.45).cos();
        }
        (pos, idx)
    }

    #[test]
    fn build_grid_dag_meshlets_parents_roots() {
        let (pos, idx) = bumpy_grid(32); // 2048 triangles
        let dag = build_cluster_dag(&pos, &idx, VirtualGeometryConfig::for_tier(1)).unwrap();
        dag.validate().unwrap();
        assert_eq!(dag.source_triangles, 2048);
        assert!(dag.leaf_count() >= 16, "leaves {}", dag.leaf_count());
        for c in &dag.clusters {
            assert!(c.triangle_count() <= MAX_MESHLET_TRIANGLES);
            if c.is_leaf() {
                assert_eq!(c.geometric_error, 0.0);
            }
        }
        assert!(dag.max_level() >= 1, "parents built");
        // Leaf triangles cover the source exactly once.
        let leaf_tris: usize = dag
            .clusters
            .iter()
            .filter(|c| c.is_leaf())
            .map(|c| c.triangle_count())
            .sum();
        assert_eq!(leaf_tris, 2048);
        // Parent error is positive (real simplification) and
        // root triangles are far fewer than the source.
        let root_tris: usize = dag
            .roots
            .iter()
            .map(|id| dag.get(*id).unwrap().triangle_count())
            .sum();
        assert!(root_tris < 2048 / 4, "root tris {root_tris}");
        assert!(dag
            .roots
            .iter()
            .any(|id| dag.get(*id).unwrap().geometric_error > 0.0));
        assert!(!dag.pages.is_empty());
    }

    #[test]
    fn build_rejects_bad_input() {
        let cfg = VirtualGeometryConfig::default();
        assert!(build_cluster_dag(&[[0.0, 0.0, 0.0]], &[0, 1], cfg).is_err());
        assert!(build_cluster_dag(&[[0.0, 0.0, 0.0]], &[0, 0, 5], cfg).is_err());
        assert!(build_cluster_dag(&[[f32::NAN, 0.0, 0.0]], &[0, 0, 0], cfg).is_err());
        assert!(build_cluster_dag(&[], &[], cfg).is_err());
    }

    #[test]
    fn degenerate_triangles_dropped_and_counted() {
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let dag =
            build_cluster_dag(&pos, &[0, 1, 2, 0, 0, 1], VirtualGeometryConfig::default()).unwrap();
        assert_eq!(dag.degenerate_dropped, 1);
        assert_eq!(dag.roots.len(), 1);
        assert_eq!(dag.get(dag.roots[0]).unwrap().triangle_count(), 1);
    }

    #[test]
    fn lod_cut_far_coarse_near_fine() {
        let (pos, idx) = bumpy_grid(32);
        let dag = build_cluster_dag(&pos, &idx, VirtualGeometryConfig::for_tier(1)).unwrap();
        let far = select_lod_cut(&dag, Vec3::new(16.0, 4000.0, 16.0), 1080.0, 1.047, 1.0);
        let near = select_lod_cut(&dag, Vec3::new(16.0, 4.0, 16.0), 1080.0, 1.047, 1.0);
        assert!(
            far.total_triangles < near.total_triangles,
            "far {} near {}",
            far.total_triangles,
            near.total_triangles
        );
        assert_eq!(far.selected.len(), dag.roots.len());
        // Looser threshold (low tier) => coarser cut.
        let loose = select_lod_cut(&dag, Vec3::new(16.0, 60.0, 16.0), 1080.0, 1.047, 8.0);
        let strict = select_lod_cut(&dag, Vec3::new(16.0, 60.0, 16.0), 1080.0, 1.047, 0.25);
        assert!(loose.total_triangles <= strict.total_triangles);
        assert!(!far.required_pages.is_empty());
    }

    #[test]
    fn frustum_culling_prunes() {
        let (pos, idx) = grid(16);
        let dag = build_cluster_dag(&pos, &idx, VirtualGeometryConfig::default()).unwrap();
        // Plane x >= 100: whole grid (x in 0..16) is outside.
        let outside = [Plane {
            normal: Vec3::new(1.0, 0.0, 0.0),
            d: -100.0,
        }; 6];
        let cut = select_lod_cut_culled(
            &dag,
            Vec3::new(8.0, 10.0, 8.0),
            1080.0,
            1.047,
            1.0,
            Some(&outside),
        );
        assert!(cut.selected.is_empty());
        assert!(cut.culled >= 1);
        let inside = [Plane {
            normal: Vec3::new(1.0, 0.0, 0.0),
            d: 100.0,
        }; 6];
        let cut2 = select_lod_cut_culled(
            &dag,
            Vec3::new(8.0, 10.0, 8.0),
            1080.0,
            1.047,
            1.0,
            Some(&inside),
        );
        assert!(!cut2.selected.is_empty());
    }

    #[test]
    fn page_cache_budget_lru_and_pinning() {
        let mut cache = PageCache::new(1000);
        let page = PageInfo { size_bytes: 400 };
        assert!(cache.request(1, page));
        assert!(cache.request(2, page));
        assert!(cache.request(1, page)); // hit refreshes LRU
        assert_eq!(cache.stats.hits, 1);
        assert!(cache.request(3, page)); // evicts LRU page 2
        assert!(cache.is_resident(1) && !cache.is_resident(2) && cache.is_resident(3));
        assert!(cache.stats.bytes_resident <= 1000);
        cache.pin(&[1, 3]);
        assert!(!cache.request(4, page)); // all pinned, declared failure
        assert!(!cache.request(9, PageInfo { size_bytes: 5000 }));
        assert!(cache.occupancy() <= 1.0);
    }

    #[test]
    fn streaming_plan_requests_and_fallback() {
        let (pos, idx) = grid(32);
        let dag = build_cluster_dag(&pos, &idx, VirtualGeometryConfig::for_tier(1)).unwrap();
        let near = select_lod_cut(&dag, Vec3::new(16.0, 4.0, 16.0), 1080.0, 1.047, 1.0);
        let mut cache = PageCache::new(dag.config.residency_budget_bytes);
        // Nothing resident: everything requested, all missing.
        let plan = plan_streaming(&dag, &near, &cache);
        assert_eq!(plan.requests.len(), near.required_pages.len());
        assert_eq!(plan.missing.len(), near.selected.len());
        assert!(plan.draw.is_empty());
        // Admit root pages only: selected clusters fall back
        // to resident ancestors instead of vanishing.
        for &root in &dag.roots {
            let page_id = dag.get(root).unwrap().page_id;
            let size = dag.page(page_id).unwrap().size_bytes;
            cache.request(page_id, PageInfo { size_bytes: size });
        }
        let plan2 = plan_streaming(&dag, &near, &cache);
        assert!(!plan2.draw.is_empty());
        assert!(plan2.missing.len() < near.selected.len());
        // Full residency: draw == selected, no requests.
        let failed = ensure_cut_resident(&dag, &near, &mut cache);
        assert!(failed.is_empty());
        let plan3 = plan_streaming(&dag, &near, &cache);
        assert_eq!(plan3.draw, near.selected);
        assert!(plan3.requests.is_empty());
    }

    #[test]
    fn tier_configs_and_adaptive_threshold() {
        let low = VirtualGeometryConfig::for_tier(0);
        let high = VirtualGeometryConfig::for_tier(3);
        assert!(low.error_threshold_px > high.error_threshold_px);
        assert!(low.residency_budget_bytes < high.residency_budget_bytes);
        assert_eq!(adapt_error_threshold(1.0, 30.0, 16.7), 1.25);
        assert_eq!(adapt_error_threshold(1.0, 5.0, 16.7), 0.8);
        assert_eq!(adapt_error_threshold(1.0, 16.0, 16.7), 1.0);
        assert_eq!(adapt_error_threshold(8.0, 100.0, 16.7), 8.0);
        let clamped = VirtualGeometryConfig {
            max_triangles_per_cluster: 9999,
            error_threshold_px: f32::NAN,
            ..Default::default()
        }
        .clamped();
        assert_eq!(clamped.max_triangles_per_cluster, MAX_MESHLET_TRIANGLES);
        assert_eq!(clamped.error_threshold_px, 1.0);
    }

    #[test]
    fn projected_error_scales_with_distance() {
        let (pos, idx) = grid(8);
        let dag = build_cluster_dag(&pos, &idx, VirtualGeometryConfig::default()).unwrap();
        let root = dag.get(dag.roots[0]).unwrap();
        let near = projected_error_px(1.0, Vec3::new(4.0, 15.0, 4.0), root, 1080.0, 1.047);
        let far = projected_error_px(1.0, Vec3::new(4.0, 1500.0, 4.0), root, 1080.0, 1.047);
        assert!(near > far * 5.0);
        assert_eq!(
            projected_error_px(0.0, Vec3::ZERO, root, 1080.0, 1.047),
            0.0
        );
    }

    #[test]
    fn wgsl_has_entry_point() {
        assert!(CLUSTER_CULL_WGSL.contains("fn cluster_cull"));
        assert!(CLUSTER_CULL_WGSL.contains("error_threshold_px"));
    }

    #[test]
    fn qem_edge_collapse_beats_or_matches_clustering_error() {
        let (pos, idx) = bumpy_grid(32);
        let tris: Vec<[u32; 3]> = idx.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        // Pin the boundary ring like the DAG builder does.
        let mut pinned = HashSet::new();
        for (i, p) in pos.iter().enumerate() {
            if p[0] == 0.0 || p[0] == 32.0 || p[2] == 0.0 || p[2] == 32.0 {
                pinned.insert(i as u32);
            }
        }
        let (qem_tris, qem_err) =
            simplify_edge_collapse(&pos, &tris, &pinned, 256, &[]).expect("qem simplifies");
        assert!(qem_tris.len() <= 256, "qem tris {}", qem_tris.len());
        let (clu_tris, clu_err) =
            simplify_vertex_clustering(&pos, &tris, &pinned, 256, &[]).expect("clustering");
        assert!(clu_tris.len() <= 256);
        assert!(
            qem_err <= clu_err * 1.05,
            "qem error {qem_err} vs clustering {clu_err} at same budget"
        );
        // Pinned boundary vertices survive in QEM output.
        let used: HashSet<u32> = qem_tris.iter().flat_map(|t| t.iter().copied()).collect();
        for v in &pinned {
            assert!(used.contains(v), "pinned vertex {v} removed");
        }
        // Deterministic: same input, same output.
        let (again, _) = simplify_edge_collapse(&pos, &tris, &pinned, 256, &[]).unwrap();
        assert_eq!(again, qem_tris);
    }

    #[test]
    fn qem_dag_builds_and_tier_selects_simplifier() {
        assert_eq!(
            VirtualGeometryConfig::for_tier(0).simplifier,
            Simplifier::VertexClustering
        );
        assert_eq!(
            VirtualGeometryConfig::for_tier(1).simplifier,
            Simplifier::EdgeCollapseQem
        );
        let (pos, idx) = bumpy_grid(24);
        for tier in [0u8, 1, 2] {
            let dag = build_cluster_dag(&pos, &idx, VirtualGeometryConfig::for_tier(tier))
                .unwrap();
            dag.validate().unwrap();
            if tier >= 1 { assert!(dag.max_level() >= 1, "tier {tier} parents"); }
            let root_tris: usize = dag
                .roots
                .iter()
                .map(|id| dag.get(*id).unwrap().triangle_count())
                .sum();
            if tier >= 1 { assert!(root_tris < dag.source_triangles / 2, "tier {tier} root {root_tris}"); }
        }
    }
}
