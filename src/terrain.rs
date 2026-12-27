//! Terrain (track A): heightmap sampling, normals, splat-map
//! material weights by height/slope, LOD selection with
//! geomorph factor, chunk mesh generation, and stitching
//! index logic for crack-free LOD transitions. Adapted from
//! the audio-world draft crate (tested logic), ported to
//! `crate::math3`, with the draft's non-square-texel normal
//! bug fixed (gradient form), a heightfield raycast, and
//! tier-scaled quality knobs + frame-cost counters.

use crate::math3::{clamp, clamp01, lerp, smoothstep, Vec2, Vec3};

// ------------------------------------------------------- quality + counters

/// Adaptive quality knobs for terrain, tier-scaled to match
/// `RenderQuality::for_tier` (0 low, 1 default, 2 high).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainQuality {
    pub tier: u8,
    /// Vertices per side of a full-detail chunk (2^n + 1 so
    /// LOD grids share edge vertices exactly).
    pub base_resolution: usize,
    /// Multiplier on LOD switch distances (<1 = coarser sooner).
    pub lod_distance_scale: f32,
    /// Fraction of each LOD band spent geomorphing.
    pub morph_fraction: f32,
    /// Skirt drop depth in metres (crack hiding fallback).
    pub skirt_depth_m: f32,
    /// Max splat layers evaluated per vertex (extra rules are
    /// dropped lowest-weight-first by the caller; 0 = all).
    pub max_splat_layers: usize,
}

impl TerrainQuality {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => Self {
                tier: 0,
                base_resolution: 33,
                lod_distance_scale: 0.6,
                morph_fraction: 0.2,
                skirt_depth_m: 4.0,
                max_splat_layers: 3,
            },
            1 => Self {
                tier: 1,
                base_resolution: 65,
                lod_distance_scale: 1.0,
                morph_fraction: 0.25,
                skirt_depth_m: 6.0,
                max_splat_layers: 4,
            },
            _ => Self {
                tier: 2,
                base_resolution: 129,
                lod_distance_scale: 1.5,
                morph_fraction: 0.3,
                skirt_depth_m: 8.0,
                max_splat_layers: 6,
            },
        }
    }

    /// LOD config seeded from these knobs.
    pub fn lod_config(&self) -> TerrainLodConfig {
        let base = TerrainLodConfig::default();
        TerrainLodConfig {
            switch_distances: base
                .switch_distances
                .iter()
                .map(|d| d * self.lod_distance_scale)
                .collect(),
            morph_fraction: self.morph_fraction,
            base_resolution: self.base_resolution,
        }
    }
}

impl Default for TerrainQuality {
    fn default() -> Self {
        Self::for_tier(1)
    }
}

/// Frame-cost instrumentation for terrain work. Cumulative
/// until `reset_frame`; snapshot into stats/STATUS per frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TerrainCounters {
    pub height_samples: u64,
    pub normal_samples: u64,
    pub splat_evals: u64,
    pub chunks_built: u64,
    pub vertices_generated: u64,
    pub indices_generated: u64,
    pub raycasts: u64,
    pub raycast_steps: u64,
}

impl TerrainCounters {
    pub fn reset_frame(&mut self) {
        *self = Self::default();
    }
    /// Relative CPU-cost proxy (not milliseconds).
    pub fn estimated_cost_units(&self) -> u64 {
        self.height_samples
            + self.normal_samples * 4
            + self.splat_evals * 6
            + self.vertices_generated * 2
            + self.raycast_steps * 2
    }
    /// Triangles generated this frame (indices / 3).
    pub fn triangles_generated(&self) -> u64 {
        self.indices_generated / 3
    }
}

// ---------------------------------------------------------------- heightmap

#[derive(Clone, Debug)]
pub struct Heightmap {
    pub width: usize,
    pub height: usize,
    /// Row-major heights in metres, `heights[z * width + x]`.
    pub heights: Vec<f32>,
    /// World-space size covered by the heightmap per axis.
    pub world_size_x: f32,
    pub world_size_z: f32,
    /// World position of the heightmap's (0,0) corner.
    pub origin_x: f32,
    pub origin_z: f32,
}

impl Heightmap {
    pub fn new(
        width: usize,
        height: usize,
        heights: Vec<f32>,
        world_size_x: f32,
        world_size_z: f32,
    ) -> Self {
        assert_eq!(
            heights.len(),
            width * height,
            "heightmap data size mismatch"
        );
        assert!(width >= 2 && height >= 2);
        Self {
            width,
            height,
            heights,
            world_size_x,
            world_size_z,
            origin_x: 0.0,
            origin_z: 0.0,
        }
    }

    /// Build from an analytic function over normalized (u, v) —
    /// test terrain and procedural outskirts without an asset
    /// pipeline.
    pub fn from_fn(
        width: usize,
        height: usize,
        world_size: f32,
        f: impl Fn(f32, f32) -> f32,
    ) -> Self {
        let mut heights = Vec::with_capacity(width * height);
        for z in 0..height {
            for x in 0..width {
                heights.push(f(
                    x as f32 / (width - 1) as f32,
                    z as f32 / (height - 1) as f32,
                ));
            }
        }
        Self::new(width, height, heights, world_size, world_size)
    }

    fn texel(&self, x: i64, z: i64) -> f32 {
        let x = x.clamp(0, self.width as i64 - 1) as usize;
        let z = z.clamp(0, self.height as i64 - 1) as usize;
        self.heights[z * self.width + x]
    }

    /// Bilinear height at normalized coordinates (clamped).
    pub fn sample_uv(&self, u: f32, v: f32) -> f32 {
        let fx = clamp01(u) * (self.width - 1) as f32;
        let fz = clamp01(v) * (self.height - 1) as f32;
        let x0 = fx.floor() as i64;
        let z0 = fz.floor() as i64;
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let h00 = self.texel(x0, z0);
        let h10 = self.texel(x0 + 1, z0);
        let h01 = self.texel(x0, z0 + 1);
        let h11 = self.texel(x0 + 1, z0 + 1);
        lerp(lerp(h00, h10, tx), lerp(h01, h11, tx), tz)
    }

    pub fn sample_world(&self, world_x: f32, world_z: f32) -> f32 {
        let u = (world_x - self.origin_x) / self.world_size_x;
        let v = (world_z - self.origin_z) / self.world_size_z;
        self.sample_uv(u, v)
    }

    /// Height gradient (dh/dx, dh/dz) in world space via
    /// central differences at texel spacing. Correct for
    /// non-square texels (the draft's normal assumed square).
    pub fn gradient_world(&self, world_x: f32, world_z: f32) -> Vec2 {
        let eps_x = self.world_size_x / (self.width - 1) as f32;
        let eps_z = self.world_size_z / (self.height - 1) as f32;
        let dhdx = (self.sample_world(world_x + eps_x, world_z)
            - self.sample_world(world_x - eps_x, world_z))
            / (2.0 * eps_x);
        let dhdz = (self.sample_world(world_x, world_z + eps_z)
            - self.sample_world(world_x, world_z - eps_z))
            / (2.0 * eps_z);
        Vec2::new(dhdx, dhdz)
    }

    /// Surface normal from the height gradient:
    /// `n = normalize(-dh/dx, 1, -dh/dz)`.
    pub fn normal_world(&self, world_x: f32, world_z: f32) -> Vec3 {
        let g = self.gradient_world(world_x, world_z);
        Vec3::new(-g.x, 1.0, -g.y).normalized()
    }

    /// Slope angle in radians from vertical-up: 0 = flat,
    /// pi/2 = cliff.
    pub fn slope_world(&self, world_x: f32, world_z: f32) -> f32 {
        clamp(self.normal_world(world_x, world_z).y, -1.0, 1.0).acos()
    }

    pub fn height_range(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for h in &self.heights {
            lo = lo.min(*h);
            hi = hi.max(*h);
        }
        (lo, hi)
    }

    /// Grid vertices for one terrain chunk (positions only).
    /// `resolution` = vertices per side; chunk covers
    /// [x0,x1] x [z0,z1] world.
    pub fn chunk_vertices(
        &self,
        x0: f32,
        z0: f32,
        x1: f32,
        z1: f32,
        resolution: usize,
    ) -> Vec<Vec3> {
        let resolution = resolution.max(2);
        let mut verts = Vec::with_capacity(resolution * resolution);
        for j in 0..resolution {
            for i in 0..resolution {
                let t_x = i as f32 / (resolution - 1) as f32;
                let t_z = j as f32 / (resolution - 1) as f32;
                let wx = lerp(x0, x1, t_x);
                let wz = lerp(z0, z1, t_z);
                verts.push(Vec3::new(wx, self.sample_world(wx, wz), wz));
            }
        }
        verts
    }

    /// Raycast against the heightfield: march the ray in
    /// `step_m` increments until it goes below terrain, then
    /// bisect-refine the crossing. Returns (distance, point)
    /// of first hit, or None within `max_distance_m`. For
    /// placement, line-of-sight, and projectile ground checks;
    /// step should be ~texel size for narrow ridges.
    pub fn raycast(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance_m: f32,
        step_m: f32,
        counters: &mut TerrainCounters,
    ) -> Option<(f32, Vec3)> {
        counters.raycasts += 1;
        let dir = direction.normalized();
        if dir == Vec3::ZERO || max_distance_m <= 0.0 {
            return None;
        }
        let step = step_m.max(0.01);
        let clearance = |t: f32, counters: &mut TerrainCounters| -> f32 {
            counters.height_samples += 1;
            let p = origin + dir * t;
            p.y - self.sample_world(p.x, p.z)
        };
        let mut t_prev = 0.0f32;
        let mut c_prev = clearance(0.0, counters);
        if c_prev <= 0.0 {
            return Some((0.0, origin)); // started underground
        }
        let mut t = step;
        while t <= max_distance_m {
            counters.raycast_steps += 1;
            let c = clearance(t, counters);
            if c <= 0.0 {
                // Bisect between t_prev (above) and t (below).
                let (mut lo, mut hi) = (t_prev, t);
                for _ in 0..24 {
                    let mid = 0.5 * (lo + hi);
                    if clearance(mid, counters) > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let hit_t = 0.5 * (lo + hi);
                return Some((hit_t, origin + dir * hit_t));
            }
            t_prev = t;
            c_prev = c;
            t += step;
        }
        let _ = c_prev;
        None
    }
}

// ------------------------------------------------------------- splat weights

#[derive(Clone, Debug, PartialEq)]
pub struct SplatRule {
    pub material: String,
    pub min_height: f32,
    pub max_height: f32,
    /// Slope band in radians (0 flat .. pi/2 cliff).
    pub min_slope: f32,
    pub max_slope: f32,
    /// Softness of band edges, in height/slope units.
    pub height_blend: f32,
    pub slope_blend: f32,
    pub strength: f32,
}

impl SplatRule {
    fn raw_weight(&self, height: f32, slope: f32) -> f32 {
        let hb = self.height_blend.max(1e-4);
        let sb = self.slope_blend.max(1e-4);
        let h = smoothstep(self.min_height - hb, self.min_height + hb, height)
            * (1.0 - smoothstep(self.max_height - hb, self.max_height + hb, height));
        let s = smoothstep(self.min_slope - sb, self.min_slope + sb, slope)
            * (1.0 - smoothstep(self.max_slope - sb, self.max_slope + sb, slope));
        h * s * self.strength.max(0.0)
    }
}

/// Normalized splat weights (sum = 1) for a point, written
/// into `out` (resized to rules.len()) to avoid per-vertex
/// allocation in chunk builds. If no rule matches, the first
/// material takes full weight — terrain is never untextured.
pub fn splat_weights_into(rules: &[SplatRule], height: f32, slope: f32, out: &mut Vec<f32>) {
    out.clear();
    if rules.is_empty() {
        return;
    }
    out.extend(rules.iter().map(|r| r.raw_weight(height, slope)));
    let total: f32 = out.iter().sum();
    if total < 1e-9 {
        for w in out.iter_mut() {
            *w = 0.0;
        }
        out[0] = 1.0;
        return;
    }
    for w in out.iter_mut() {
        *w /= total;
    }
}

/// Allocating form of `splat_weights_into`.
pub fn splat_weights(rules: &[SplatRule], height: f32, slope: f32) -> Vec<f32> {
    let mut out = Vec::new();
    splat_weights_into(rules, height, slope, &mut out);
    out
}

/// Index of the dominant (max-weight) material, for gameplay
/// queries ("what am I standing on" — footstep audio, grip).
pub fn dominant_material(rules: &[SplatRule], height: f32, slope: f32) -> Option<usize> {
    if rules.is_empty() {
        return None;
    }
    let weights = splat_weights(rules, height, slope);
    weights
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
}

/// Standard Hartford-outskirts palette: sand shore, grass,
/// forest floor, rock on steeps, snow caps.
pub fn default_splat_rules() -> Vec<SplatRule> {
    let rule = |name: &str, minh: f32, maxh: f32, mins: f32, maxs: f32, strength: f32| SplatRule {
        material: name.to_string(),
        min_height: minh,
        max_height: maxh,
        min_slope: mins,
        max_slope: maxs,
        height_blend: 4.0,
        slope_blend: 0.12,
        strength,
    };
    vec![
        rule("sand", -10.0, 3.0, 0.0, 0.6, 1.0),
        rule("grass", 1.0, 90.0, 0.0, 0.55, 1.0),
        rule("forest_floor", 40.0, 160.0, 0.0, 0.7, 0.8),
        rule("rock", -10.0, 1000.0, 0.45, 1.57, 1.4),
        rule("snow", 170.0, 1000.0, 0.0, 0.8, 1.2),
    ]
}

// --------------------------------------------------------------------- LOD

#[derive(Clone, Debug, PartialEq)]
pub struct TerrainLodConfig {
    /// Ascending switch distances: beyond thresholds[i] use
    /// LOD i+1.
    pub switch_distances: Vec<f32>,
    /// Fraction of each band (at its far end) spent morphing
    /// to the next LOD.
    pub morph_fraction: f32,
    /// Vertices per side at LOD 0 (2^n + 1).
    pub base_resolution: usize,
}

impl Default for TerrainLodConfig {
    fn default() -> Self {
        Self {
            switch_distances: vec![120.0, 300.0, 700.0, 1600.0],
            morph_fraction: 0.25,
            base_resolution: 65,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodSelection {
    pub level: usize,
    /// 0 = full detail of `level`, 1 = fully morphed to
    /// `level + 1` heights. Vertices blend toward their
    /// coarse-grid height by this factor so the switch itself
    /// is invisible (geomorphing, no pop).
    pub morph_factor: f32,
}

impl TerrainLodConfig {
    pub fn lod_count(&self) -> usize {
        self.switch_distances.len() + 1
    }
    /// Vertices per side for a chunk at `level` (halving per
    /// level, floor of 5). Power-of-two-plus-one grids share
    /// edge vertices, which is what makes stitching exact.
    pub fn resolution_for_level(&self, level: usize) -> usize {
        let mut res = self.base_resolution.max(5);
        for _ in 0..level {
            res = (res - 1) / 2 + 1;
            if res <= 5 {
                return 5;
            }
        }
        res
    }
    pub fn select(&self, distance_m: f32) -> LodSelection {
        let d = distance_m.max(0.0);
        let mut level = 0usize;
        let mut band_start = 0.0f32;
        for (i, &switch) in self.switch_distances.iter().enumerate() {
            if d < switch {
                let band_len = switch - band_start;
                let morph_start = switch - band_len * clamp01(self.morph_fraction);
                let morph = if d > morph_start {
                    clamp01((d - morph_start) / (switch - morph_start).max(1e-6))
                } else {
                    0.0
                };
                return LodSelection {
                    level: i,
                    morph_factor: morph,
                };
            }
            level = i + 1;
            band_start = switch;
        }
        LodSelection {
            level,
            morph_factor: 0.0,
        }
    }
}

/// Geomorph one vertex height toward the height the
/// next-coarser grid would give it. At morph=1 the fine chunk
/// is indistinguishable from coarse.
pub fn geomorph_height(fine_height: f32, coarse_height: f32, morph_factor: f32) -> f32 {
    lerp(fine_height, coarse_height, clamp01(morph_factor))
}

/// Coarse-grid height for a fine-grid vertex: vertices that
/// exist on the coarse grid keep their height; the in-between
/// vertices take the average of their coarse neighbours —
/// exactly what the coarse chunk renders there. `fine` is a
/// row-major resolution x resolution height grid.
pub fn coarse_height_at(fine: &[f32], resolution: usize, i: usize, j: usize) -> f32 {
    let at = |i: usize, j: usize| fine[j.min(resolution - 1) * resolution + i.min(resolution - 1)];
    let (i_even, j_even) = (i % 2 == 0, j % 2 == 0);
    match (i_even, j_even) {
        (true, true) => at(i, j),
        (false, true) => 0.5 * (at(i - 1, j) + at(i + 1, j)),
        (true, false) => 0.5 * (at(i, j - 1) + at(i, j + 1)),
        (false, false) => {
            0.25 * (at(i - 1, j - 1) + at(i + 1, j - 1) + at(i - 1, j + 1) + at(i + 1, j + 1))
        }
    }
}

// ----------------------------------------------------------- chunk stitching

/// Triangle indices for a regular `resolution x resolution`
/// grid chunk (row-major vertices), CCW viewed from above
/// (+Y) with x right, z toward viewer.
pub fn grid_indices(resolution: usize) -> Vec<u32> {
    if resolution < 2 {
        return Vec::new();
    }
    let mut idx = Vec::with_capacity((resolution - 1) * (resolution - 1) * 6);
    for j in 0..resolution - 1 {
        for i in 0..resolution - 1 {
            let a = (j * resolution + i) as u32;
            let b = a + 1;
            let c = a + resolution as u32;
            let d = c + 1;
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    idx
}

/// Which chunk edge (for stitching against a neighbour).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkEdge {
    North, // j = 0, i ascending
    South, // j = res-1, i ascending
    West,  // i = 0, j ascending
    East,  // i = res-1, j ascending
}

/// Vertex indices along one chunk edge, in order. Feed pairs
/// of these (fine edge, coarse neighbour edge with an index
/// offset added) to `stitch_strip_indices`.
pub fn chunk_edge_indices(resolution: usize, edge: ChunkEdge) -> Vec<u32> {
    if resolution < 2 {
        return Vec::new();
    }
    let r = resolution;
    (0..r)
        .map(|k| {
            let (i, j) = match edge {
                ChunkEdge::North => (k, 0),
                ChunkEdge::South => (k, r - 1),
                ChunkEdge::West => (0, k),
                ChunkEdge::East => (r - 1, k),
            };
            (j * r + i) as u32
        })
        .collect()
}

/// Stitch strip bridging a fine chunk edge to a coarser
/// neighbour edge. `fine_edge` lists vertex indices along the
/// fine edge in order; `coarse_edge` lists the neighbour's
/// edge vertices (every `step`-th fine vertex has a coarse
/// counterpart, endpoints included; add the neighbour's
/// vertex-buffer offset before calling). Emits a triangle fan
/// that fills the T-junction crack. Winding assumes the fine
/// chunk is on the left of the edge direction; reverse both
/// inputs to flip.
pub fn stitch_strip_indices(fine_edge: &[u32], coarse_edge: &[u32]) -> Vec<u32> {
    if fine_edge.len() < 2 || coarse_edge.len() < 2 {
        return Vec::new();
    }
    let segments = coarse_edge.len() - 1;
    let fine_segments = fine_edge.len() - 1;
    if fine_segments % segments != 0 {
        return Vec::new(); // not an exact LOD ratio; use skirts
    }
    let step = (fine_segments / segments).max(1);
    let mut idx = Vec::new();
    for s in 0..segments {
        let c0 = coarse_edge[s];
        let c1 = coarse_edge[s + 1];
        let f_start = s * step;
        let f_end = ((s + 1) * step).min(fine_segments);
        for f in f_start..f_end {
            idx.extend_from_slice(&[c0, fine_edge[f + 1], fine_edge[f]]);
        }
        if f_end > f_start {
            idx.extend_from_slice(&[c0, c1, fine_edge[f_end]]);
        }
    }
    idx
}

/// Skirt indices: drop each boundary vertex down by `depth`
/// (caller appends the lowered copies after the grid
/// vertices) and stitch quads around the perimeter. Skirts
/// hide cracks against *any* neighbour LOD and are the
/// fallback where exact stitching is impractical.
pub fn skirt_indices(resolution: usize) -> Vec<u32> {
    if resolution < 2 {
        return Vec::new();
    }
    let r = resolution;
    let base = (r * r) as u32; // skirt copies live after grid vertices
    let mut perimeter: Vec<u32> = Vec::new();
    for i in 0..r {
        perimeter.push(i as u32); // top row L->R
    }
    for j in 1..r {
        perimeter.push((j * r + (r - 1)) as u32); // right col T->B
    }
    for i in (0..r - 1).rev() {
        perimeter.push(((r - 1) * r + i) as u32); // bottom row R->L
    }
    for j in (1..r - 1).rev() {
        perimeter.push((j * r) as u32); // left col B->T
    }
    let mut idx = Vec::new();
    let n = perimeter.len();
    for k in 0..n {
        let a = perimeter[k];
        let b = perimeter[(k + 1) % n];
        let a2 = base + a;
        let b2 = base + b;
        idx.extend_from_slice(&[a, b, a2, b, b2, a2]);
    }
    idx
}

/// Which LOD each neighbour of a chunk is at, clamped so
/// adjacent chunks differ by at most one level (the
/// constraint stitching/skirts assume). Returns corrected
/// levels; raises finer chunks toward coarser neighbours.
pub fn enforce_max_lod_delta(
    levels: &[usize],
    neighbours: &[(usize, usize)],
    max_delta: usize,
) -> Vec<usize> {
    let mut out = levels.to_vec();
    loop {
        let mut changed = false;
        for &(a, b) in neighbours {
            if a >= out.len() || b >= out.len() {
                continue;
            }
            if out[a] > out[b] + max_delta {
                out[b] = out[a] - max_delta;
                changed = true;
            } else if out[b] > out[a] + max_delta {
                out[a] = out[b] - max_delta;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    out
}

// ------------------------------------------------------------ chunk mesh

/// A built terrain chunk ready for upload: grid vertices with
/// normals/uvs/splat weights, skirt vertices appended after
/// the grid (same attribute layout, lowered by skirt depth),
/// and grid+skirt indices.
#[derive(Clone, Debug)]
pub struct TerrainChunkMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    /// Per-vertex splat weights, `rules.len()` per vertex
    /// (empty when no rules were passed).
    pub splat: Vec<f32>,
    pub splat_layers: usize,
    pub indices: Vec<u32>,
    pub resolution: usize,
    pub lod_level: usize,
}

/// Build one chunk mesh at a LOD selection: heights sampled
/// from the heightmap, geomorphed toward the coarse grid by
/// the selection's morph factor, normals/splat from the
/// heightfield, skirt appended for crack hiding.
#[allow(clippy::too_many_arguments)]
pub fn build_chunk_mesh(
    heightmap: &Heightmap,
    x0: f32,
    z0: f32,
    x1: f32,
    z1: f32,
    lod: LodSelection,
    lod_config: &TerrainLodConfig,
    quality: &TerrainQuality,
    splat_rules: &[SplatRule],
    counters: &mut TerrainCounters,
) -> TerrainChunkMesh {
    let resolution = lod_config.resolution_for_level(lod.level);
    let mut positions = heightmap.chunk_vertices(x0, z0, x1, z1, resolution);
    counters.height_samples += (resolution * resolution) as u64;
    if lod.morph_factor > 0.0 {
        let heights: Vec<f32> = positions.iter().map(|p| p.y).collect();
        for j in 0..resolution {
            for i in 0..resolution {
                let idx = j * resolution + i;
                let coarse = coarse_height_at(&heights, resolution, i, j);
                positions[idx].y = geomorph_height(heights[idx], coarse, lod.morph_factor);
            }
        }
    }
    let mut normals = Vec::with_capacity(positions.len());
    let mut uvs = Vec::with_capacity(positions.len());
    let mut splat = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    for (idx, p) in positions.iter().enumerate() {
        normals.push(heightmap.normal_world(p.x, p.z));
        counters.normal_samples += 1;
        let i = idx % resolution;
        let j = idx / resolution;
        uvs.push(Vec2::new(
            i as f32 / (resolution - 1) as f32,
            j as f32 / (resolution - 1) as f32,
        ));
        if !splat_rules.is_empty() {
            counters.splat_evals += 1;
            splat_weights_into(
                splat_rules,
                p.y,
                heightmap.slope_world(p.x, p.z),
                &mut weights,
            );
            splat.extend_from_slice(&weights);
        }
    }
    // Skirt: lowered copies of every grid vertex (only the
    // perimeter copies are indexed; full copies keep the
    // attribute layout trivially parallel).
    let grid_count = positions.len();
    for k in 0..grid_count {
        let mut p = positions[k];
        p.y -= quality.skirt_depth_m;
        positions.push(p);
        normals.push(normals[k]);
        uvs.push(uvs[k]);
        if !splat_rules.is_empty() {
            let start = k * splat_rules.len();
            let row: Vec<f32> = splat[start..start + splat_rules.len()].to_vec();
            splat.extend_from_slice(&row);
        }
    }
    let mut indices = grid_indices(resolution);
    indices.extend(skirt_indices(resolution));
    counters.chunks_built += 1;
    counters.vertices_generated += positions.len() as u64;
    counters.indices_generated += indices.len() as u64;
    TerrainChunkMesh {
        positions,
        normals,
        uvs,
        splat,
        splat_layers: splat_rules.len(),
        indices,
        resolution,
        lod_level: lod.level,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp() -> Heightmap {
        Heightmap::from_fn(11, 11, 1000.0, |u, v| 100.0 * u + 50.0 * v)
    }

    #[test]
    fn quality_tiers_scale_terrain() {
        let low = TerrainQuality::for_tier(0);
        let high = TerrainQuality::for_tier(2);
        assert!(low.base_resolution < high.base_resolution);
        assert!(low.lod_distance_scale < high.lod_distance_scale);
        let cfg = high.lod_config();
        assert_eq!(cfg.base_resolution, 129);
        assert!((cfg.switch_distances[0] - 180.0).abs() < 1e-4);
        assert_eq!(cfg.resolution_for_level(0), 129);
        assert_eq!(cfg.resolution_for_level(1), 65);
    }

    #[test]
    fn bilinear_sampling_exact_on_plane() {
        let hm = ramp();
        assert!((hm.sample_uv(0.0, 0.0)).abs() < 1e-5);
        assert!((hm.sample_uv(1.0, 1.0) - 150.0).abs() < 1e-4);
        assert!((hm.sample_uv(0.5, 0.5) - 75.0).abs() < 1e-4);
        assert!((hm.sample_world(250.0, 500.0) - 50.0).abs() < 1e-4);
        assert!((hm.sample_uv(-1.0, 2.0) - 50.0).abs() < 1e-4);
    }

    #[test]
    fn bilinear_interpolates_between_texels() {
        let hm = Heightmap::new(2, 2, vec![0.0, 10.0, 20.0, 30.0], 100.0, 100.0);
        assert!((hm.sample_uv(0.5, 0.5) - 15.0).abs() < 1e-6);
        assert!((hm.sample_uv(0.25, 0.0) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn normals_and_slope() {
        let flat = Heightmap::from_fn(5, 5, 100.0, |_, _| 7.0);
        let n = flat.normal_world(50.0, 50.0);
        assert!((n.y - 1.0).abs() < 1e-6);
        assert!(flat.slope_world(50.0, 50.0) < 1e-6);

        let steep = Heightmap::from_fn(101, 3, 100.0, |u, _| 100.0 * u);
        let slope = steep.slope_world(50.0, 50.0);
        assert!(
            (slope - std::f32::consts::FRAC_PI_4).abs() < 0.02,
            "slope {slope}"
        );
        let n = steep.normal_world(50.0, 50.0);
        assert!(n.x < -0.6 && n.y > 0.6);
    }

    #[test]
    fn normal_correct_for_non_square_texels() {
        // 200 m wide, 100 m deep; height rises 1 m per metre
        // in BOTH axes. Gradient must read (1, 1) even though
        // texels are 2x wider than deep (draft bug case).
        let mut heights = Vec::new();
        for j in 0..11 {
            for i in 0..11 {
                heights.push(i as f32 * 20.0 + j as f32 * 10.0);
            }
        }
        let hm = Heightmap::new(11, 11, heights, 200.0, 100.0);
        let g = hm.gradient_world(100.0, 50.0);
        assert!((g.x - 1.0).abs() < 1e-4, "dhdx {}", g.x);
        assert!((g.y - 1.0).abs() < 1e-4, "dhdz {}", g.y);
        let n = hm.normal_world(100.0, 50.0);
        assert!((n.x - n.z).abs() < 1e-5);
        assert!((n.length() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn splat_weights_sum_and_dominance() {
        let rules = default_splat_rules();
        let shore = splat_weights(&rules, 1.0, 0.05);
        assert!((shore.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(shore[0] > 0.3, "sand at shore: {shore:?}");
        let cliff = splat_weights(&rules, 60.0, 1.2);
        assert!(cliff[3] > 0.9, "rock on cliff: {cliff:?}");
        let peak = splat_weights(&rules, 220.0, 0.1);
        assert!(peak[4] > 0.7, "snow on peak: {peak:?}");
        let meadow = splat_weights(&rules, 30.0, 0.1);
        assert!(meadow[1] > 0.6, "grass meadow: {meadow:?}");
        assert_eq!(dominant_material(&rules, 60.0, 1.2), Some(3));
        assert_eq!(dominant_material(&[], 0.0, 0.0), None);
        // Buffer-reuse form agrees.
        let mut buf = vec![9.0; 99];
        splat_weights_into(&rules, 30.0, 0.1, &mut buf);
        assert_eq!(buf, meadow);
    }

    #[test]
    fn splat_fallback_never_untextured() {
        let rules = vec![SplatRule {
            material: "only".into(),
            min_height: 1000.0,
            max_height: 2000.0,
            min_slope: 0.0,
            max_slope: 1.0,
            height_blend: 1.0,
            slope_blend: 0.1,
            strength: 1.0,
        }];
        assert_eq!(splat_weights(&rules, 0.0, 0.0), vec![1.0]);
        assert!(splat_weights(&[], 0.0, 0.0).is_empty());
    }

    #[test]
    fn lod_selection_and_morph() {
        let cfg = TerrainLodConfig::default();
        assert_eq!(
            cfg.select(0.0),
            LodSelection {
                level: 0,
                morph_factor: 0.0
            }
        );
        assert_eq!(cfg.select(50.0).level, 0);
        assert_eq!(cfg.select(50.0).morph_factor, 0.0);
        let m = cfg.select(110.0);
        assert_eq!(m.level, 0);
        assert!((m.morph_factor - 20.0 / 30.0).abs() < 1e-5);
        assert_eq!(cfg.select(120.0).level, 1);
        assert_eq!(cfg.select(5000.0).level, cfg.lod_count() - 1);
        assert_eq!(cfg.select(5000.0).morph_factor, 0.0);
        let res: Vec<usize> = (0..5).map(|l| cfg.resolution_for_level(l)).collect();
        assert_eq!(res, vec![65, 33, 17, 9, 5]);
    }

    #[test]
    fn geomorph_and_coarse_height() {
        assert_eq!(geomorph_height(10.0, 4.0, 0.0), 10.0);
        assert_eq!(geomorph_height(10.0, 4.0, 1.0), 4.0);
        assert_eq!(geomorph_height(10.0, 4.0, 0.5), 7.0);
        // 3x3 fine grid, centre spike: coarse height at centre
        // is the corner average (0), edge-midpoints average
        // their coarse neighbours, corners keep height.
        let fine = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 8.0];
        assert_eq!(coarse_height_at(&fine, 3, 1, 1), 2.0); // (0+0+0+8)/4
        assert_eq!(coarse_height_at(&fine, 3, 2, 2), 8.0);
        assert_eq!(coarse_height_at(&fine, 3, 1, 0), 0.0);
    }

    #[test]
    fn grid_and_edge_indices_valid() {
        let idx = grid_indices(5);
        assert_eq!(idx.len(), 4 * 4 * 6);
        assert!(idx.iter().all(|&i| (i as usize) < 25));
        for tri in idx.chunks(3) {
            assert!(tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2]);
        }
        assert!(grid_indices(1).is_empty());
        assert_eq!(chunk_edge_indices(5, ChunkEdge::North), vec![0, 1, 2, 3, 4]);
        assert_eq!(
            chunk_edge_indices(5, ChunkEdge::East),
            vec![4, 9, 14, 19, 24]
        );
        assert_eq!(
            chunk_edge_indices(5, ChunkEdge::South),
            vec![20, 21, 22, 23, 24]
        );
        assert_eq!(
            chunk_edge_indices(5, ChunkEdge::West),
            vec![0, 5, 10, 15, 20]
        );
    }

    #[test]
    fn stitch_strip_bridges_t_junctions() {
        let fine: Vec<u32> = (0..9).collect();
        let coarse: Vec<u32> = vec![100, 101, 102, 103, 104];
        let idx = stitch_strip_indices(&fine, &coarse);
        assert!(!idx.is_empty());
        assert_eq!(idx.len() % 3, 0);
        for tri in idx.chunks(3) {
            assert!(tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2]);
            assert!(tri.iter().all(|&i| i < 9 || (100..105).contains(&i)));
        }
        for f in 0..9u32 {
            assert!(idx.contains(&f), "fine vertex {f} unstitched");
        }
        assert!(stitch_strip_indices(&[1], &[2, 3]).is_empty());
        // Non-exact ratio refuses (caller falls back to skirt).
        assert!(stitch_strip_indices(&[0, 1, 2, 3, 4, 5], &[10, 11, 12, 13]).is_empty());
    }

    #[test]
    fn skirt_indices_cover_perimeter() {
        let idx = skirt_indices(5);
        assert_eq!(idx.len(), 16 * 6);
        assert!(idx.iter().all(|&i| (i as usize) < 50));
        assert!(skirt_indices(1).is_empty());
    }

    #[test]
    fn lod_delta_enforcement() {
        let levels = vec![0, 4, 0];
        let neighbours = vec![(0, 1), (1, 2)];
        assert_eq!(
            enforce_max_lod_delta(&levels, &neighbours, 1),
            vec![3, 4, 3]
        );
        assert_eq!(
            enforce_max_lod_delta(&[1, 2, 1], &neighbours, 1),
            vec![1, 2, 1]
        );
    }

    #[test]
    fn chunk_vertices_follow_heightmap() {
        let hm = ramp();
        let verts = hm.chunk_vertices(0.0, 0.0, 1000.0, 1000.0, 3);
        assert_eq!(verts.len(), 9);
        assert!((verts[8].y - 150.0).abs() < 1e-3);
        assert!((verts[4].y - 75.0).abs() < 1e-3);
        assert_eq!(hm.height_range(), (0.0, 150.0));
    }

    #[test]
    fn build_chunk_mesh_with_skirt_splat_and_counters() {
        let hm = ramp();
        let quality = TerrainQuality::for_tier(0); // base 33
        let cfg = quality.lod_config();
        let rules = default_splat_rules();
        let mut counters = TerrainCounters::default();
        let mesh = build_chunk_mesh(
            &hm,
            0.0,
            0.0,
            1000.0,
            1000.0,
            LodSelection {
                level: 2,
                morph_factor: 0.0,
            },
            &cfg,
            &quality,
            &rules,
            &mut counters,
        );
        assert_eq!(mesh.resolution, 9); // 33 -> 17 -> 9
        assert_eq!(mesh.positions.len(), 9 * 9 * 2); // grid + skirt copies
        assert_eq!(mesh.normals.len(), mesh.positions.len());
        assert_eq!(mesh.splat.len(), mesh.positions.len() * rules.len());
        assert!(mesh
            .indices
            .iter()
            .all(|&i| (i as usize) < mesh.positions.len()));
        // Skirt copies are exactly skirt_depth below grid.
        assert!((mesh.positions[0].y - mesh.positions[81].y - quality.skirt_depth_m).abs() < 1e-6);
        // Splat rows sum to 1.
        let row_sum: f32 = mesh.splat[0..rules.len()].iter().sum();
        assert!((row_sum - 1.0).abs() < 1e-6);
        assert_eq!(counters.chunks_built, 1);
        assert_eq!(counters.vertices_generated, mesh.positions.len() as u64);
        assert_eq!(
            counters.triangles_generated(),
            (mesh.indices.len() / 3) as u64
        );
        assert!(counters.estimated_cost_units() > 0);
        counters.reset_frame();
        assert_eq!(counters, TerrainCounters::default());
        // Morph=1 moves fine-only vertices to their coarse
        // height; coarse-grid vertices keep theirs.
        // Quadratic ramp: coarse interpolation overshoots the
        // fine height between coarse vertices.
        let spike = Heightmap::from_fn(101, 3, 100.0, |u, _v| 100.0 * u * u);
        let cfg3 = TerrainLodConfig {
            base_resolution: 5,
            ..Default::default()
        };
        let mut c2 = TerrainCounters::default();
        let plain = build_chunk_mesh(
            &spike,
            0.0,
            0.0,
            100.0,
            100.0,
            LodSelection {
                level: 0,
                morph_factor: 0.0,
            },
            &cfg3,
            &quality,
            &[],
            &mut c2,
        );
        let morphed = build_chunk_mesh(
            &spike,
            0.0,
            0.0,
            100.0,
            100.0,
            LodSelection {
                level: 0,
                morph_factor: 1.0,
            },
            &cfg3,
            &quality,
            &[],
            &mut c2,
        );
        // Centre (2,2) is a coarse vertex: height kept.
        assert!((morphed.positions[12].y - plain.positions[12].y).abs() < 1e-6);
        // Fine-only vertex (1,2): plain 6.25, morphed to the
        // coarse average (0 + 25) / 2 = 12.5.
        assert!((plain.positions[11].y - 6.25).abs() < 0.1);
        assert!((morphed.positions[11].y - 12.5).abs() < 0.1);
        assert!(morphed.splat.is_empty());
    }

    #[test]
    fn raycast_hits_terrain() {
        let flat = Heightmap::from_fn(9, 9, 200.0, |_, _| 10.0);
        let mut counters = TerrainCounters::default();
        // Straight down from 30 m: hit at distance 20.
        let (dist, point) = flat
            .raycast(
                Vec3::new(100.0, 30.0, 100.0),
                Vec3::new(0.0, -1.0, 0.0),
                100.0,
                1.0,
                &mut counters,
            )
            .unwrap();
        assert!((dist - 20.0).abs() < 0.01, "dist {dist}");
        assert!((point.y - 10.0).abs() < 0.01);
        // Horizontal ray above terrain: no hit.
        assert!(flat
            .raycast(
                Vec3::new(0.0, 30.0, 100.0),
                Vec3::new(1.0, 0.0, 0.0),
                500.0,
                5.0,
                &mut counters
            )
            .is_none());
        // Angled ray into a ramp.
        let hm = ramp();
        let hit = hm.raycast(
            Vec3::new(0.0, 200.0, 0.0),
            Vec3::new(1.0, -0.1, 0.0),
            2000.0,
            2.0,
            &mut counters,
        );
        assert!(hit.is_some());
        let (_, p) = hit.unwrap();
        assert!((p.y - hm.sample_world(p.x, p.z)).abs() < 0.5);
        assert_eq!(counters.raycasts, 3);
        assert!(counters.raycast_steps > 0);
    }
}
