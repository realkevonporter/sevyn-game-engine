//! Clustered forward lighting + shadow atlas (Roadmap Step 3).
//!
//! The view frustum is divided into a 3D grid of clusters (screen tiles
//! x logarithmic depth slices). Each point/spot light is assigned to
//! every cluster its influence sphere overlaps, so a pixel shades only
//! its cluster's light list — hundreds of lights at bounded per-pixel
//! cost, fitting the existing forward PBR shader (no deferred rewrite).
//! The CPU assignment here is the reference; `CLUSTER_ASSIGN_WGSL` is
//! the compute version. Shadow-casting lights get atlas rects from the
//! allocator, evicting by importance when the atlas is full.
//!
//! View-space convention: camera at origin, +Z forward (positive depth),
//! +X right, +Y up. The renderer converts from its own convention at
//! the boundary.

use crate::math3::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct ClusterGrid {
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub depth_slices: u32,
    pub near: f32,
    pub far: f32,
    /// Vertical field of view, radians.
    pub fov_y_rad: f32,
    pub aspect: f32,
}
impl Default for ClusterGrid {
    fn default() -> Self {
        Self {
            tiles_x: 16,
            tiles_y: 9,
            depth_slices: 24,
            near: 0.1,
            far: 500.0,
            fov_y_rad: 1.047, // 60 degrees
            aspect: 16.0 / 9.0,
        }
    }
}
impl ClusterGrid {
    pub fn cluster_count(&self) -> usize {
        (self.tiles_x * self.tiles_y * self.depth_slices) as usize
    }
    /// Logarithmic depth slicing: slices are thin near the camera where
    /// precision matters, thick far away.
    pub fn depth_slice(&self, depth: f32) -> u32 {
        if depth <= self.near {
            return 0;
        }
        if depth >= self.far {
            return self.depth_slices - 1;
        }
        let t = (depth / self.near).ln() / (self.far / self.near).ln();
        ((t * self.depth_slices as f32) as u32).min(self.depth_slices - 1)
    }
    pub fn slice_depth_range(&self, slice: u32) -> (f32, f32) {
        let ratio = self.far / self.near;
        let z0 = self.near * ratio.powf(slice as f32 / self.depth_slices as f32);
        let z1 = self.near * ratio.powf((slice + 1) as f32 / self.depth_slices as f32);
        (z0, z1)
    }
    pub fn index(&self, tile_x: u32, tile_y: u32, slice: u32) -> usize {
        ((slice * self.tiles_y + tile_y) * self.tiles_x + tile_x) as usize
    }
    /// View-space AABB of one cluster (8 frustum corners of the tile at
    /// the slice's near/far depths, bounded).
    pub fn cluster_aabb(&self, tile_x: u32, tile_y: u32, slice: u32) -> (Vec3, Vec3) {
        let (z0, z1) = self.slice_depth_range(slice);
        let tan_half = (self.fov_y_rad * 0.5).tan();
        // NDC tile bounds: x in [-1,1] left->right, y in [-1,1] bottom->top.
        let nx0 = (tile_x as f32 / self.tiles_x as f32) * 2.0 - 1.0;
        let nx1 = ((tile_x + 1) as f32 / self.tiles_x as f32) * 2.0 - 1.0;
        let ny0 = (tile_y as f32 / self.tiles_y as f32) * 2.0 - 1.0;
        let ny1 = ((tile_y + 1) as f32 / self.tiles_y as f32) * 2.0 - 1.0;
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for z in [z0, z1] {
            let half_h = tan_half * z;
            let half_w = half_h * self.aspect;
            for (nx, ny) in [(nx0, ny0), (nx0, ny1), (nx1, ny0), (nx1, ny1)] {
                let p = Vec3::new(nx * half_w, ny * half_h, z);
                min = min.component_min(p);
                max = max.component_max(p);
            }
        }
        (min, max)
    }
}

pub fn sphere_intersects_aabb(center: Vec3, radius: f32, min: Vec3, max: Vec3) -> bool {
    let closest = center.clamp(min, max);
    center.distance(closest) <= radius
}

#[derive(Clone, Copy, Debug)]
pub enum LightKind {
    Point,
    Spot {
        /// Normalized view-space direction.
        direction: Vec3,
        cos_outer: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct ClusterLight {
    /// View-space position.
    pub position: Vec3,
    /// Influence radius (beyond it contribution is culled to zero).
    pub radius: f32,
    pub intensity: f32,
    pub kind: LightKind,
    pub casts_shadow: bool,
}
impl ClusterLight {
    pub fn point(position: Vec3, radius: f32, intensity: f32) -> Self {
        Self {
            position,
            radius,
            intensity,
            kind: LightKind::Point,
            casts_shadow: false,
        }
    }
    /// Importance for capping/eviction: bright and near the camera wins.
    pub fn importance(&self) -> f32 {
        let d2 = self.position.dot(self.position).max(1.0);
        self.intensity / d2
    }
    /// Conservative bounding sphere. A spot cone is bounded by the
    /// sphere centered halfway down its axis. Review fix
    /// (increment 2): the draft radius (radius/2) did NOT contain
    /// the cone base rim for wide cones — rim distance from the
    /// midpoint is (radius/2)*sqrt(1+4 sin^2(outer)) — so wide
    /// spots silently missed clusters. Radius now covers apex
    /// and rim; still conservative, never misses a lit cluster.
    pub fn bounding_sphere(&self) -> (Vec3, f32) {
        match self.kind {
            LightKind::Point => (self.position, self.radius),
            LightKind::Spot {
                direction,
                cos_outer,
            } => {
                let center = self.position + direction.normalized() * (self.radius * 0.5);
                let sin_outer = (1.0 - cos_outer.clamp(-1.0, 1.0).powi(2)).max(0.0).sqrt();
                let r = self.radius * 0.5 * (1.0 + 4.0 * sin_outer * sin_outer).sqrt();
                (center, r)
            }
        }
    }
}

pub struct ClusterAssignment {
    /// Per-cluster light indices, importance-sorted, capped.
    pub lists: Vec<Vec<u32>>,
    /// Lights dropped by the per-cluster cap (declared, never silent).
    pub overflow_dropped: usize,
}

/// Assign lights to clusters. `max_per_cluster` is the tier budget;
/// overflow keeps the most important lights and counts the rest.
pub fn assign_lights(
    grid: &ClusterGrid,
    lights: &[ClusterLight],
    max_per_cluster: usize,
) -> ClusterAssignment {
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); grid.cluster_count()];
    // Precompute cluster AABBs once (review fix: the draft
    // recomputed 8-corner AABBs per light x cluster —
    // 256 lights x 3456 clusters of powf/tan per frame).
    let mut aabbs: Vec<(Vec3, Vec3)> = Vec::with_capacity(grid.cluster_count());
    for slice in 0..grid.depth_slices {
        for ty in 0..grid.tiles_y {
            for tx in 0..grid.tiles_x {
                aabbs.push(grid.cluster_aabb(tx, ty, slice));
            }
        }
    }
    for (li, light) in lights.iter().enumerate() {
        let (center, radius) = light.bounding_sphere();
        if center.z + radius < grid.near {
            continue; // entirely behind the near plane
        }
        let slice_lo = grid.depth_slice((center.z - radius).max(grid.near));
        let slice_hi = grid.depth_slice(center.z + radius);
        for slice in slice_lo..=slice_hi {
            for ty in 0..grid.tiles_y {
                for tx in 0..grid.tiles_x {
                    let (min, max) = aabbs[grid.index(tx, ty, slice)];
                    if sphere_intersects_aabb(center, radius, min, max) {
                        lists[grid.index(tx, ty, slice)].push(li as u32);
                    }
                }
            }
        }
    }
    let mut overflow_dropped = 0;
    for list in lists.iter_mut() {
        if list.len() > max_per_cluster {
            list.sort_by(|&a, &b| {
                lights[b as usize]
                    .importance()
                    .partial_cmp(&lights[a as usize].importance())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            overflow_dropped += list.len() - max_per_cluster;
            list.truncate(max_per_cluster);
        }
    }
    ClusterAssignment {
        lists,
        overflow_dropped,
    }
}

// ---- Shadow atlas allocator -------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

struct Shelf {
    y: u32,
    height: u32,
    next_x: u32,
}

struct Allocation {
    id: u32,
    rect: AtlasRect,
    importance: f32,
}

/// Shelf-packing shadow atlas. When full, the least-important existing
/// allocation can be evicted for a more important light — the evicted
/// light loses its shadow map (declared via the return value), it does
/// not silently keep a stale rect.
pub struct ShadowAtlas {
    pub size: u32,
    shelves: Vec<Shelf>,
    allocations: Vec<Allocation>,
}
impl ShadowAtlas {
    pub fn new(size: u32) -> Self {
        Self {
            size,
            shelves: Vec::new(),
            allocations: Vec::new(),
        }
    }
    pub fn rect_for(&self, id: u32) -> Option<AtlasRect> {
        self.allocations.iter().find(|a| a.id == id).map(|a| a.rect)
    }
    pub fn occupancy(&self) -> f32 {
        let used: u64 = self
            .allocations
            .iter()
            .map(|a| a.rect.w as u64 * a.rect.h as u64)
            .sum();
        used as f32 / (self.size as f32 * self.size as f32)
    }
    fn try_pack(&mut self, w: u32, h: u32) -> Option<AtlasRect> {
        if w > self.size || h > self.size {
            return None;
        }
        for shelf in self.shelves.iter_mut() {
            if h <= shelf.height && shelf.next_x + w <= self.size {
                let rect = AtlasRect {
                    x: shelf.next_x,
                    y: shelf.y,
                    w,
                    h,
                };
                shelf.next_x += w;
                return Some(rect);
            }
        }
        let y = self
            .shelves
            .iter()
            .map(|s| s.y + s.height)
            .max()
            .unwrap_or(0);
        if y + h > self.size {
            return None;
        }
        self.shelves.push(Shelf {
            y,
            height: h,
            next_x: w,
        });
        Some(AtlasRect { x: 0, y, w, h })
    }
    /// Allocate `w`x`h` for light `id`. Returns (rect, evicted_id).
    /// Eviction frees the victim's space logically; shelf space is only
    /// reclaimed on `reset` (per-frame atlases reset each frame anyway,
    /// persistent atlases should reset on scene change).
    pub fn allocate(
        &mut self,
        id: u32,
        w: u32,
        h: u32,
        importance: f32,
    ) -> Option<(AtlasRect, Option<u32>)> {
        if let Some(rect) = self.rect_for(id) {
            return Some((rect, None));
        }
        if let Some(rect) = self.try_pack(w, h) {
            self.allocations.push(Allocation {
                id,
                rect,
                importance,
            });
            return Some((rect, None));
        }
        // Full: evict the least important allocation if we outrank it.
        // Its rect is reused directly when it can hold the request.
        let victim = self
            .allocations
            .iter()
            .enumerate()
            .filter(|(_, a)| a.importance < importance && a.rect.w >= w && a.rect.h >= h)
            .min_by(|(_, a), (_, b)| {
                a.importance
                    .partial_cmp(&b.importance)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, a)| (i, a.id, a.rect));
        let (idx, victim_id, victim_rect) = victim?;
        self.allocations.remove(idx);
        let rect = AtlasRect {
            w,
            h,
            ..victim_rect
        };
        self.allocations.push(Allocation {
            id,
            rect,
            importance,
        });
        Some((rect, Some(victim_id)))
    }
    pub fn release(&mut self, id: u32) -> bool {
        let before = self.allocations.len();
        self.allocations.retain(|a| a.id != id);
        self.allocations.len() != before
    }
    pub fn reset(&mut self) {
        self.shelves.clear();
        self.allocations.clear();
    }
}

/// GPU cluster assignment. Integration: light.rs uploads lights to a
/// storage buffer; this compute pass builds per-cluster index lists the
/// forward PBR fragment shader reads. CPU `assign_lights` is the
/// reference/fallback for small light counts.
pub const CLUSTER_ASSIGN_WGSL: &str = r#"
// Sevyn clustered forward: assign lights to frustum clusters.
struct ClusterParams {
    tiles: vec3<u32>,        // x, y, depth slices
    near: f32,
    far: f32,
    tan_half_fov: f32,
    aspect: f32,
    light_count: u32,
    max_per_cluster: u32,
};
struct GpuLight {
    position: vec3<f32>,     // view space, +Z forward
    radius: f32,
    color: vec3<f32>,
    intensity: f32,
};
@group(0) @binding(0) var<uniform> params: ClusterParams;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read_write> cluster_counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cluster_indices: array<u32>;

fn slice_depth_range(slice: u32) -> vec2<f32> {
    let ratio = params.far / params.near;
    let n = f32(params.tiles.z);
    return vec2<f32>(
        params.near * pow(ratio, f32(slice) / n),
        params.near * pow(ratio, f32(slice + 1u) / n));
}

fn sphere_hits_aabb(center: vec3<f32>, radius: f32,
                    mn: vec3<f32>, mx: vec3<f32>) -> bool {
    let closest = clamp(center, mn, mx);
    return distance(center, closest) <= radius;
}

// One thread per cluster; loops lights (cluster count is small).
@compute @workgroup_size(64)
fn cluster_assign(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.tiles.x * params.tiles.y * params.tiles.z;
    let cluster = gid.x;
    if (cluster >= total) { return; }
    let tx = cluster % params.tiles.x;
    let ty = (cluster / params.tiles.x) % params.tiles.y;
    let slice = cluster / (params.tiles.x * params.tiles.y);
    let zr = slice_depth_range(slice);
    let nx0 = f32(tx) / f32(params.tiles.x) * 2.0 - 1.0;
    let nx1 = f32(tx + 1u) / f32(params.tiles.x) * 2.0 - 1.0;
    let ny0 = f32(ty) / f32(params.tiles.y) * 2.0 - 1.0;
    let ny1 = f32(ty + 1u) / f32(params.tiles.y) * 2.0 - 1.0;
    var mn = vec3<f32>(1e30);
    var mx = vec3<f32>(-1e30);
    for (var zi = 0; zi < 2; zi++) {
        let z = select(zr.x, zr.y, zi == 1);
        let half_h = params.tan_half_fov * z;
        let half_w = half_h * params.aspect;
        mn = min(mn, vec3<f32>(nx0 * half_w, ny0 * half_h, z));
        mx = max(mx, vec3<f32>(nx1 * half_w, ny1 * half_h, z));
    }
    var count = 0u;
    for (var i = 0u; i < params.light_count; i++) {
        let l = lights[i];
        if (sphere_hits_aabb(l.position, l.radius, mn, mx)) {
            if (count < params.max_per_cluster) {
                cluster_indices[cluster * params.max_per_cluster + count] = i;
                count += 1u;
            }
        }
    }
    atomicStore(&cluster_counts[cluster], count);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_depth_slices() {
        let g = ClusterGrid::default();
        assert_eq!(g.depth_slice(0.05), 0);
        assert_eq!(g.depth_slice(10_000.0), g.depth_slices - 1);
        // Slices grow with depth (log spacing).
        let (a0, a1) = g.slice_depth_range(0);
        let (b0, b1) = g.slice_depth_range(20);
        assert!(b1 - b0 > a1 - a0);
        // Ranges are contiguous.
        assert!((g.slice_depth_range(5).1 - g.slice_depth_range(6).0).abs() < 1e-4);
    }

    #[test]
    fn light_assigned_to_overlapping_clusters_only() {
        let g = ClusterGrid::default();
        // Small light dead ahead at 10m: some clusters, far from all.
        let lights = [ClusterLight::point(Vec3::new(0.0, 0.0, 10.0), 2.0, 10.0)];
        let a = assign_lights(&g, &lights, 32);
        let nonempty = a.lists.iter().filter(|l| !l.is_empty()).count();
        assert!(nonempty > 0 && nonempty < g.cluster_count() / 4);
        // Behind camera: assigned nowhere.
        let behind = [ClusterLight::point(Vec3::new(0.0, 0.0, -50.0), 2.0, 10.0)];
        let a2 = assign_lights(&g, &behind, 32);
        assert!(a2.lists.iter().all(|l| l.is_empty()));
    }

    #[test]
    fn spot_bounding_sphere_covers_cone() {
        let spot = ClusterLight {
            position: Vec3::ZERO,
            radius: 20.0,
            intensity: 5.0,
            kind: LightKind::Spot {
                direction: Vec3::new(0.0, 0.0, 1.0),
                cos_outer: 0.7,
            },
            casts_shadow: true,
        };
        let (center, r) = spot.bounding_sphere();
        assert!((center.z - 10.0).abs() < 1e-6);
        // Rim point at distance radius along the cone edge must
        // be inside the sphere (draft radius 10.0 missed it:
        // rim is ~17.1 from the midpoint for cos_outer 0.7).
        let sin_outer = (1.0f32 - 0.49).sqrt();
        let rim = Vec3::new(20.0 * sin_outer, 0.0, 20.0 * 0.7);
        assert!(center.distance(rim) <= r + 1e-4, "r={r} rim_dist={}", center.distance(rim));
        assert!(center.distance(Vec3::ZERO) <= r + 1e-4);
    }

    #[test]
    fn per_cluster_cap_keeps_most_important() {
        let g = ClusterGrid::default();
        // 10 lights at the same spot, increasing intensity.
        let lights: Vec<ClusterLight> = (0..10)
            .map(|i| ClusterLight::point(Vec3::new(0.0, 0.0, 10.0), 3.0, (i + 1) as f32))
            .collect();
        let a = assign_lights(&g, &lights, 4);
        assert!(a.overflow_dropped > 0);
        for list in a.lists.iter().filter(|l| !l.is_empty()) {
            assert!(list.len() <= 4);
            // Brightest light (index 9) always survives the cap.
            assert!(list.contains(&9));
            assert!(!list.contains(&0));
        }
    }

    #[test]
    fn shadow_atlas_packs_without_overlap() {
        let mut atlas = ShadowAtlas::new(1024);
        let mut rects = Vec::new();
        for id in 0..8 {
            let (rect, evicted) = atlas.allocate(id, 256, 256, 1.0).unwrap();
            assert!(evicted.is_none());
            rects.push(rect);
        }
        for i in 0..rects.len() {
            for j in i + 1..rects.len() {
                let (a, b) = (rects[i], rects[j]);
                let overlap =
                    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
                assert!(!overlap, "rects {a:?} {b:?} overlap");
            }
        }
        assert!((atlas.occupancy() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn shadow_atlas_evicts_least_important() {
        let mut atlas = ShadowAtlas::new(512);
        atlas.allocate(1, 512, 512, 0.1).unwrap(); // fills atlas, low importance
                                                   // A dimmer light cannot evict.
        assert!(atlas.allocate(2, 256, 256, 0.05).is_none());
        // A brighter/nearer light evicts and is told who lost its map.
        let (rect, evicted) = atlas.allocate(3, 256, 256, 10.0).unwrap();
        assert_eq!(evicted, Some(1));
        assert_eq!(atlas.rect_for(3), Some(rect));
        assert_eq!(atlas.rect_for(1), None);
        // Re-allocating the same id is idempotent.
        assert_eq!(atlas.allocate(3, 256, 256, 10.0).unwrap().0, rect);
        assert!(atlas.release(3));
        atlas.reset();
        assert_eq!(atlas.occupancy(), 0.0);
    }

    #[test]
    fn wgsl_has_entry_point() {
        assert!(CLUSTER_ASSIGN_WGSL.contains("fn cluster_assign"));
        assert!(CLUSTER_ASSIGN_WGSL.contains("sphere_hits_aabb"));
    }
}
