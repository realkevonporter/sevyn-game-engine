//! Streaming maturity (track A): HLOD planning/generation data,
//! texture mip residency, Hi-Z occlusion, floating origin, and
//! predictive prefetch — the policy/logic layer above
//! `crate::streaming` (cell residency). GPU execution (Hi-Z in
//! compute, page-table updates, async IO) consumes these
//! decisions; keeping the logic CPU-testable is what makes
//! streaming behaviour deterministic and verifiable in CI
//! without a GPU. Adapted from the audio-world draft crate
//! (tested logic), ported to `crate::math3` types and extended
//! with multi-level HLOD/impostor plans, screen-coverage
//! residency priority, an upload queue, AABB Hi-Z tests, and
//! floating-origin precision guards. No shims: every function
//! computes the real decision its name claims.

use crate::math3::{clamp, clamp01, Vec2, Vec3};
use std::collections::HashMap;

// ------------------------------------------------------- quality + counters

/// Adaptive quality knobs for streaming, tier-scaled to match
/// `RenderQuality::for_tier` (0 low, 1 default, 2 high). The
/// adaptive controller picks a tier; these are the streaming
/// budgets that tier implies. Explicit caller values always win
/// over the preset — this struct is a seed, not a lock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamingQuality {
    pub tier: u8,
    /// Hard cap on resident texture mip pages.
    pub texture_budget_bytes: usize,
    /// Max texture bytes uploaded to GPU per frame.
    pub upload_bytes_per_frame: usize,
    /// Screen-space error (px) tolerated before HLOD -> full.
    pub hlod_error_threshold_px: f32,
    /// Cap on baked HLOD atlas edge length.
    pub hlod_atlas_cap_px: u32,
    /// Bias added to desired mip (positive = blurrier/cheaper).
    pub mip_bias: f32,
    /// Velocity lookahead for predictive prefetch.
    pub prefetch_lookahead_s: f32,
    /// Max prefetch requests issued per update.
    pub max_prefetch_requests: usize,
    /// Hi-Z occlusion enabled at this tier (CPU cost per test
    /// is small; tier 0 still gets it — culling saves more
    /// than it costs on weak hardware).
    pub hiz_enabled: bool,
}

impl StreamingQuality {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => Self {
                tier: 0,
                texture_budget_bytes: 128 * 1024 * 1024,
                upload_bytes_per_frame: 2 * 1024 * 1024,
                hlod_error_threshold_px: 4.0,
                hlod_atlas_cap_px: 1024,
                mip_bias: 1.0,
                prefetch_lookahead_s: 3.0,
                max_prefetch_requests: 8,
                hiz_enabled: true,
            },
            1 => Self {
                tier: 1,
                texture_budget_bytes: 384 * 1024 * 1024,
                upload_bytes_per_frame: 8 * 1024 * 1024,
                hlod_error_threshold_px: 2.0,
                hlod_atlas_cap_px: 2048,
                mip_bias: 0.0,
                prefetch_lookahead_s: 5.0,
                max_prefetch_requests: 24,
                hiz_enabled: true,
            },
            _ => Self {
                tier: 2,
                texture_budget_bytes: 1024 * 1024 * 1024,
                upload_bytes_per_frame: 24 * 1024 * 1024,
                hlod_error_threshold_px: 1.0,
                hlod_atlas_cap_px: 4096,
                mip_bias: -0.5,
                prefetch_lookahead_s: 8.0,
                max_prefetch_requests: 64,
                hiz_enabled: true,
            },
        }
    }

    /// HLOD config seeded from these knobs.
    pub fn hlod_config(&self, screen_height_px: f32, fov_y_rad: f32) -> HlodConfig {
        HlodConfig {
            error_threshold_px: self.hlod_error_threshold_px,
            atlas_cap_px: self.hlod_atlas_cap_px,
            screen_height_px,
            fov_y_rad,
            ..HlodConfig::default()
        }
    }
}

impl Default for StreamingQuality {
    fn default() -> Self {
        Self::for_tier(1)
    }
}

/// Frame-cost instrumentation for the streaming policy layer.
/// Counters are cumulative until `reset_frame`; the renderer
/// snapshots them into stats/STATUS and resets per frame.
/// `estimated_cost_units` is a relative CPU-cost proxy (not
/// milliseconds) for comparing frames/tiers honestly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamingCounters {
    pub hlod_plans_built: u64,
    pub residency_requests: u64,
    pub residency_evictions: u64,
    pub residency_rejections: u64,
    pub upload_bytes_queued: u64,
    pub upload_bytes_drained: u64,
    pub hiz_tests: u64,
    pub hiz_occluded: u64,
    pub origin_rebases: u64,
    pub prefetch_requests: u64,
}

impl StreamingCounters {
    pub fn reset_frame(&mut self) {
        *self = Self::default();
    }
    /// Weighted relative cost: Hi-Z tests and residency scans
    /// dominate; uploads are bandwidth, weighted by MiB.
    pub fn estimated_cost_units(&self) -> u64 {
        self.hlod_plans_built * 40
            + self.residency_requests * 8
            + self.residency_evictions * 4
            + self.hiz_tests * 2
            + self.prefetch_requests * 6
            + self.upload_bytes_drained / (1024 * 1024) * 16
    }
    /// Fraction of Hi-Z tests that culled (0 when untested).
    pub fn hiz_cull_ratio(&self) -> f32 {
        if self.hiz_tests == 0 {
            0.0
        } else {
            self.hiz_occluded as f32 / self.hiz_tests as f32
        }
    }
}

// --------------------------------------------------------------------- HLOD

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellObjectStats {
    pub triangles: u32,
    pub material_id: u32,
    /// Bounding sphere radius, metres.
    pub radius_m: f32,
}

/// A world object before clustering into HLOD cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterObject {
    pub position: Vec3,
    pub stats: CellObjectStats,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HlodCell {
    pub cell_x: i64,
    pub cell_z: i64,
    pub cell_size_m: f32,
    pub objects: Vec<CellObjectStats>,
}

impl HlodCell {
    /// World-space centre of the cell (y = 0; cells are XZ).
    pub fn centre(&self) -> Vec3 {
        Vec3::new(
            (self.cell_x as f32 + 0.5) * self.cell_size_m,
            0.0,
            (self.cell_z as f32 + 0.5) * self.cell_size_m,
        )
    }
    pub fn source_triangles(&self) -> u64 {
        self.objects.iter().map(|o| o.triangles as u64).sum()
    }
}

/// Cluster world objects into square XZ cells of `cell_size_m`.
/// Output is sorted by (cell_x, cell_z) and objects keep input
/// order within a cell, so generation is deterministic and
/// diffable. Negative coordinates floor correctly (cell -1
/// covers [-size, 0)).
pub fn cluster_into_cells(objects: &[ClusterObject], cell_size_m: f32) -> Vec<HlodCell> {
    let size = cell_size_m.max(1.0);
    let mut cells: Vec<HlodCell> = Vec::new();
    for obj in objects {
        let cx = (obj.position.x / size).floor() as i64;
        let cz = (obj.position.z / size).floor() as i64;
        match cells.iter_mut().find(|c| c.cell_x == cx && c.cell_z == cz) {
            Some(cell) => cell.objects.push(obj.stats),
            None => cells.push(HlodCell {
                cell_x: cx,
                cell_z: cz,
                cell_size_m: size,
                objects: vec![obj.stats],
            }),
        }
    }
    cells.sort_by_key(|c| (c.cell_x, c.cell_z));
    cells
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HlodConfig {
    /// Fraction of triangles kept in the merged proxy (0.05 = 5%).
    pub simplification_ratio: f32,
    /// Minimum proxy triangles per object so small props don't vanish.
    pub min_triangles_per_object: u32,
    /// Baked texture texels per metre of cell size.
    pub texel_density: f32,
    /// Screen-space error (pixels) tolerated before swapping to full detail.
    pub error_threshold_px: f32,
    /// Vertical FOV for switch-distance math.
    pub fov_y_rad: f32,
    pub screen_height_px: f32,
    /// Cap on baked atlas edge length.
    pub atlas_cap_px: u32,
    /// Proxy triangle count below which a billboard impostor
    /// beats a merged mesh.
    pub impostor_max_triangles: u64,
}

impl Default for HlodConfig {
    fn default() -> Self {
        Self {
            simplification_ratio: 0.06,
            min_triangles_per_object: 24,
            texel_density: 4.0,
            error_threshold_px: 2.0,
            fov_y_rad: 1.05,
            screen_height_px: 1080.0,
            atlas_cap_px: 2048,
            impostor_max_triangles: 200,
        }
    }
}

/// How a far cell is drawn. Levels escalate with distance:
/// merged mesh keeps real silhouette/parallax, billboard is a
/// camera-facing quad, octahedral impostor bakes N view
/// directions for the farthest band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpostorKind {
    MergedMesh,
    Billboard,
    Octahedral,
}

/// One rung of a cell's HLOD chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HlodLevelPlan {
    pub level: u32,
    pub kind: ImpostorKind,
    pub proxy_triangles: u64,
    pub proxy_draw_calls: usize,
    pub atlas_size_px: u32,
    pub estimated_bytes: u64,
    /// Geometric simplification error estimate, metres.
    pub geometric_error_m: f32,
    /// Beyond this distance this level replaces the finer one.
    pub switch_distance_m: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HlodPlan {
    pub source_triangles: u64,
    pub proxy_triangles: u64,
    pub source_draw_calls: usize,
    /// Merged proxy draws once per material.
    pub proxy_draw_calls: usize,
    /// Baked atlas size (square, power of two, capped).
    pub atlas_size_px: u32,
    /// Estimated proxy memory: vertices (32 B) + indices
    /// (4 B/tri corner) + BC7-ish atlas at 1 byte/texel.
    pub estimated_bytes: u64,
    /// Beyond this distance the proxy replaces full geometry.
    pub switch_distance_m: f32,
    /// True when the cell is small/far enough that a billboard
    /// impostor beats a merged mesh.
    pub use_impostor: bool,
    /// Full level chain, finest first. `levels[0]` mirrors the
    /// flat fields above; deeper levels simplify further and
    /// switch later.
    pub levels: Vec<HlodLevelPlan>,
}

/// Screen-space error (pixels) of a geometric error at a
/// distance: `px = error * screen_h / (2 * tan(fov/2) * dist)`.
/// The metric every HLOD switch decision is derived from.
pub fn screen_space_error_px(
    geometric_error_m: f32,
    distance_m: f32,
    fov_y_rad: f32,
    screen_height_px: f32,
) -> f32 {
    let d = distance_m.max(0.01);
    geometric_error_m.max(0.0) * screen_height_px / (2.0 * (fov_y_rad * 0.5).tan().max(1e-4) * d)
}

/// Distance at which `geometric_error_m` projects to exactly
/// `error_threshold_px` — the inverse of `screen_space_error_px`.
pub fn switch_distance_for_error(
    geometric_error_m: f32,
    error_threshold_px: f32,
    fov_y_rad: f32,
    screen_height_px: f32,
) -> f32 {
    geometric_error_m.max(0.0) * screen_height_px
        / (2.0 * (fov_y_rad * 0.5).tan().max(1e-4) * error_threshold_px.max(0.1))
}

fn plan_level(
    cell: &HlodCell,
    cfg: &HlodConfig,
    level: u32,
    material_count: usize,
) -> HlodLevelPlan {
    // Each deeper level simplifies by the ratio again.
    let ratio = cfg
        .simplification_ratio
        .clamp(0.001, 1.0)
        .powi(level as i32 + 1);
    let proxy_triangles: u64 = cell
        .objects
        .iter()
        .map(|o| {
            let simplified = (o.triangles as f32 * ratio).ceil() as u32;
            simplified.max(cfg.min_triangles_per_object.min(o.triangles)) as u64
        })
        .sum();
    // Atlas halves per level from the level-0 size.
    let want = (cell.cell_size_m * cfg.texel_density).ceil().max(1.0) as u32;
    let base_atlas = want.next_power_of_two().clamp(64, cfg.atlas_cap_px.max(64));
    let atlas = (base_atlas >> level).max(64);
    let kind = if cell.objects.is_empty() || proxy_triangles >= cfg.impostor_max_triangles {
        ImpostorKind::MergedMesh
    } else if level == 0 {
        ImpostorKind::Billboard
    } else {
        ImpostorKind::Octahedral
    };
    // Impostors draw as one quad (2 tris) regardless of source.
    let draw_triangles = match kind {
        ImpostorKind::MergedMesh => proxy_triangles,
        _ => 2,
    };
    let draw_calls = match kind {
        ImpostorKind::MergedMesh => material_count.max(usize::from(!cell.objects.is_empty())),
        _ => usize::from(!cell.objects.is_empty()),
    };
    let vertex_bytes = draw_triangles * 3 / 2 * 32; // ~1.5 verts/tri welded
    let index_bytes = draw_triangles * 3 * 4;
    let atlas_bytes = atlas as u64 * atlas as u64; // BC7 = 1 B/texel
                                                   // Geometric error heuristic: simplification error scales
                                                   // with cell size and sqrt(ratio); deeper levels err more.
    let geometric_error_m = (cell.cell_size_m * ratio.sqrt() * 0.05).max(0.01);
    HlodLevelPlan {
        level,
        kind,
        proxy_triangles: draw_triangles,
        proxy_draw_calls: draw_calls,
        atlas_size_px: atlas,
        estimated_bytes: vertex_bytes + index_bytes + atlas_bytes,
        geometric_error_m,
        switch_distance_m: switch_distance_for_error(
            geometric_error_m,
            cfg.error_threshold_px,
            cfg.fov_y_rad,
            cfg.screen_height_px,
        ),
    }
}

/// Plan a cell's HLOD chain (`level_count` rungs, min 1).
/// Switch distances are enforced monotonic: a deeper level
/// never switches in before a finer one.
pub fn plan_hlod_cell_levels(cell: &HlodCell, cfg: &HlodConfig, level_count: u32) -> HlodPlan {
    let source_triangles = cell.source_triangles();
    let mut materials: Vec<u32> = cell.objects.iter().map(|o| o.material_id).collect();
    materials.sort_unstable();
    materials.dedup();
    let mut levels: Vec<HlodLevelPlan> = (0..level_count.max(1))
        .map(|l| plan_level(cell, cfg, l, materials.len()))
        .collect();
    for i in 1..levels.len() {
        if levels[i].switch_distance_m < levels[i - 1].switch_distance_m {
            levels[i].switch_distance_m = levels[i - 1].switch_distance_m;
        }
    }
    let first = levels[0];
    HlodPlan {
        source_triangles,
        proxy_triangles: first.proxy_triangles,
        source_draw_calls: cell.objects.len(),
        proxy_draw_calls: first.proxy_draw_calls,
        atlas_size_px: first.atlas_size_px,
        estimated_bytes: first.estimated_bytes,
        switch_distance_m: first.switch_distance_m,
        use_impostor: first.kind != ImpostorKind::MergedMesh,
        levels,
    }
}

/// Single-level plan (the common case; level chain of one).
pub fn plan_hlod_cell(cell: &HlodCell, cfg: &HlodConfig) -> HlodPlan {
    plan_hlod_cell_levels(cell, cfg, 1)
}

/// Pick the HLOD level for a camera distance: `None` = full
/// detail (inside every switch distance), else the deepest
/// level whose switch distance has been passed.
pub fn hlod_level_at_distance(plan: &HlodPlan, distance_m: f32) -> Option<u32> {
    let mut chosen = None;
    for level in &plan.levels {
        if distance_m > level.switch_distance_m {
            chosen = Some(level.level);
        }
    }
    chosen
}

/// Crossfade factor for a representation transition: 0 = fully
/// finer representation, 1 = fully coarser, smoothstepped over
/// `band_fraction` of the switch distance centred on it. The
/// renderer alpha-hash/dither-blends by this so swaps don't pop.
pub fn transition_factor(distance_m: f32, switch_distance_m: f32, band_fraction: f32) -> f32 {
    let band = (switch_distance_m * band_fraction.clamp(0.01, 1.0)).max(0.01);
    crate::math3::smoothstep(
        switch_distance_m - band * 0.5,
        switch_distance_m + band * 0.5,
        distance_m,
    )
}

/// Decide per-cell representation for a camera distance.
/// Hysteresis band prevents flip-flopping at the switch
/// distance when the camera hovers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellRepresentation {
    Full,
    HlodProxy,
    Impostor,
    Culled,
}

pub fn cell_representation(
    distance_m: f32,
    plan: &HlodPlan,
    previous: CellRepresentation,
    cull_distance_m: f32,
) -> CellRepresentation {
    if distance_m > cull_distance_m {
        return CellRepresentation::Culled;
    }
    let hysteresis = 0.08; // 8% band
    let switch = plan.switch_distance_m;
    let proxy = if plan.use_impostor {
        CellRepresentation::Impostor
    } else {
        CellRepresentation::HlodProxy
    };
    match previous {
        CellRepresentation::Full => {
            if distance_m > switch * (1.0 + hysteresis) {
                proxy
            } else {
                CellRepresentation::Full
            }
        }
        _ => {
            if distance_m < switch * (1.0 - hysteresis) {
                CellRepresentation::Full
            } else {
                proxy
            }
        }
    }
}

/// One unit of offline/cook-time HLOD generation work.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HlodGenerationJob {
    pub cell_x: i64,
    pub cell_z: i64,
    pub level: u32,
    pub kind: ImpostorKind,
    pub proxy_triangles: u64,
    pub atlas_size_px: u32,
    pub estimated_bytes: u64,
    /// Higher = generate sooner: screen error the level removes
    /// at the camera, per byte it costs.
    pub priority: f32,
}

/// Plan generation jobs for cells around a camera, best
/// error-removed-per-byte first, capped by a total byte budget
/// (cook-time disk or runtime generation budget). Cells whose
/// every level already fits the error threshold at the camera
/// (i.e. full detail is being drawn) still get their finest
/// level queued at low priority — the camera may move away.
pub fn plan_generation_queue(
    cells: &[HlodCell],
    cfg: &HlodConfig,
    camera_pos: Vec3,
    level_count: u32,
    byte_budget: u64,
    counters: &mut StreamingCounters,
) -> Vec<HlodGenerationJob> {
    let mut jobs: Vec<HlodGenerationJob> = Vec::new();
    for cell in cells {
        if cell.objects.is_empty() {
            continue;
        }
        counters.hlod_plans_built += 1;
        let plan = plan_hlod_cell_levels(cell, cfg, level_count);
        let dist = cell.centre().distance(camera_pos).max(1.0);
        for level in &plan.levels {
            let error_px = screen_space_error_px(
                level.geometric_error_m,
                dist,
                cfg.fov_y_rad,
                cfg.screen_height_px,
            );
            // Benefit: error above threshold is urgent; below
            // it, still worth having before the camera retreats.
            let benefit = (error_px / cfg.error_threshold_px.max(0.1)).min(8.0);
            let priority = benefit / (level.estimated_bytes.max(1) as f32).sqrt();
            jobs.push(HlodGenerationJob {
                cell_x: cell.cell_x,
                cell_z: cell.cell_z,
                level: level.level,
                kind: level.kind,
                proxy_triangles: level.proxy_triangles,
                atlas_size_px: level.atlas_size_px,
                estimated_bytes: level.estimated_bytes,
                priority,
            });
        }
    }
    jobs.sort_by(|a, b| {
        b.priority
            .partial_cmp(&a.priority)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cell_x.cmp(&b.cell_x))
            .then(a.cell_z.cmp(&b.cell_z))
            .then(a.level.cmp(&b.level))
    });
    let mut spent = 0u64;
    jobs.retain(|job| {
        if spent + job.estimated_bytes <= byte_budget {
            spent += job.estimated_bytes;
            true
        } else {
            false
        }
    });
    jobs
}

// ------------------------------------------------------- texture mip residency

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TexturePage {
    pub id: u64,
    pub bytes: usize,
    pub last_used_tick: u64,
    /// Pinned pages (UI, hero character) are never evicted.
    pub pinned: bool,
    /// Fraction of screen pixels this page covers (0..1),
    /// last reported by the renderer. Eviction priority is
    /// coverage-first: a page covering half the screen is
    /// worth more than a recently-touched sliver.
    pub screen_coverage: f32,
}

impl TexturePage {
    /// Eviction score: lower evicts sooner. Coverage dominates;
    /// among equal coverage the LRU tie-break applies (handled
    /// by the caller comparing ticks).
    pub fn priority(&self) -> f32 {
        clamp01(self.screen_coverage)
    }
}

/// Hard memory budget for streamed texture mip pages with
/// coverage-priority eviction (LRU among equal coverage).
/// Requests that cannot fit even after evicting everything
/// evictable are rejected (caller falls back to a coarser mip).
#[derive(Clone, Debug)]
pub struct ResidencyManager {
    budget_bytes: usize,
    pages: HashMap<u64, TexturePage>,
    resident_bytes: usize,
    tick: u64,
    pub evictions: u64,
    pub rejections: u64,
    pub requests: u64,
}

impl ResidencyManager {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            pages: HashMap::new(),
            resident_bytes: 0,
            tick: 0,
            evictions: 0,
            rejections: 0,
            requests: 0,
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }
    pub fn is_resident(&self, id: u64) -> bool {
        self.pages.contains_key(&id)
    }
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }
    pub fn page(&self, id: u64) -> Option<TexturePage> {
        self.pages.get(&id).copied()
    }
    /// Resident fraction of budget (0..1) for stats/adaptive.
    pub fn occupancy(&self) -> f32 {
        if self.budget_bytes == 0 {
            0.0
        } else {
            self.resident_bytes as f32 / self.budget_bytes as f32
        }
    }

    /// Mark a resident page as used this frame (updates LRU).
    pub fn touch(&mut self, id: u64) -> bool {
        self.touch_with_coverage(id, None)
    }

    /// Touch and optionally refresh the page's screen coverage.
    pub fn touch_with_coverage(&mut self, id: u64, coverage: Option<f32>) -> bool {
        self.tick += 1;
        match self.pages.get_mut(&id) {
            Some(p) => {
                p.last_used_tick = self.tick;
                if let Some(c) = coverage {
                    p.screen_coverage = clamp01(c);
                }
                true
            }
            None => false,
        }
    }

    /// Make `id` resident (coverage unknown = 0, pure LRU
    /// behaviour). See `request_with_coverage`.
    pub fn request(&mut self, id: u64, bytes: usize, pinned: bool) -> Result<Vec<u64>, ()> {
        self.request_with_coverage(id, bytes, pinned, 0.0)
    }

    /// Make `id` resident, evicting lowest-priority unpinned
    /// pages (least screen coverage, then least recently used)
    /// until it fits. Returns evicted page ids (caller frees
    /// GPU allocations). Err(()) if the page alone exceeds
    /// budget or pinned pages block it — on Err nothing was
    /// evicted, so the caller can fall back to a coarser mip
    /// without having thrashed the cache.
    pub fn request_with_coverage(
        &mut self,
        id: u64,
        bytes: usize,
        pinned: bool,
        coverage: f32,
    ) -> Result<Vec<u64>, ()> {
        self.tick += 1;
        self.requests += 1;
        if let Some(p) = self.pages.get_mut(&id) {
            p.last_used_tick = self.tick;
            p.screen_coverage = clamp01(coverage).max(p.screen_coverage);
            if pinned {
                p.pinned = true;
            }
            return Ok(Vec::new());
        }
        if bytes > self.budget_bytes {
            self.rejections += 1;
            return Err(());
        }
        // Pre-check feasibility before evicting anything:
        // evictable bytes must cover the shortfall.
        let shortfall = (self.resident_bytes + bytes).saturating_sub(self.budget_bytes);
        if shortfall > 0 {
            let evictable: usize = self
                .pages
                .values()
                .filter(|p| !p.pinned)
                .map(|p| p.bytes)
                .sum();
            if evictable < shortfall {
                self.rejections += 1;
                return Err(());
            }
        }
        let mut evicted = Vec::new();
        while self.resident_bytes + bytes > self.budget_bytes {
            let victim = self
                .pages
                .values()
                .filter(|p| !p.pinned)
                .min_by(|a, b| {
                    a.priority()
                        .partial_cmp(&b.priority())
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.last_used_tick.cmp(&b.last_used_tick))
                })
                .map(|p| p.id);
            match victim {
                Some(vid) => {
                    let page = self.pages.remove(&vid).unwrap();
                    self.resident_bytes -= page.bytes;
                    self.evictions += 1;
                    evicted.push(vid);
                }
                None => {
                    self.rejections += 1;
                    return Err(());
                }
            }
        }
        self.pages.insert(
            id,
            TexturePage {
                id,
                bytes,
                last_used_tick: self.tick,
                pinned,
                screen_coverage: clamp01(coverage),
            },
        );
        self.resident_bytes += bytes;
        Ok(evicted)
    }

    pub fn release(&mut self, id: u64) -> bool {
        match self.pages.remove(&id) {
            Some(p) => {
                self.resident_bytes -= p.bytes;
                true
            }
            None => false,
        }
    }

    pub fn set_pinned(&mut self, id: u64, pinned: bool) -> bool {
        match self.pages.get_mut(&id) {
            Some(p) => {
                p.pinned = pinned;
                true
            }
            None => false,
        }
    }

    /// Fold this manager's totals into frame counters.
    pub fn report_counters(&self, counters: &mut StreamingCounters) {
        counters.residency_requests += self.requests;
        counters.residency_evictions += self.evictions;
        counters.residency_rejections += self.rejections;
    }
}

/// Desired mip level for a texture given its projected
/// on-screen size. mip 0 = full res. Rule: pick the mip whose
/// texel density matches screen pixels (1 texel ≈ 1 pixel),
/// biased by quality tier.
pub fn desired_mip(texture_size_px: u32, projected_size_px: f32, bias: f32, max_mip: u32) -> u32 {
    if texture_size_px == 0 || projected_size_px <= 0.0 {
        return max_mip;
    }
    let ratio = texture_size_px as f32 / projected_size_px;
    let mip = ratio.log2() + bias;
    clamp(mip, 0.0, max_mip as f32).round() as u32
}

/// Screen coverage fraction of a projected rect (for residency
/// priority): rect area in pixels over screen area, clamped.
pub fn screen_coverage(
    projected_w_px: f32,
    projected_h_px: f32,
    screen_w: f32,
    screen_h: f32,
) -> f32 {
    if screen_w <= 0.0 || screen_h <= 0.0 {
        return 0.0;
    }
    clamp01((projected_w_px.max(0.0) * projected_h_px.max(0.0)) / (screen_w * screen_h))
}

/// Bytes for one mip level of a BC7/ASTC 4x4-block texture
/// (16 B per block).
pub fn mip_level_bytes(width: u32, height: u32, mip: u32) -> usize {
    let w = (width >> mip.min(31)).max(1);
    let h = (height >> mip.min(31)).max(1);
    let blocks_x = w.div_ceil(4);
    let blocks_y = h.div_ceil(4);
    (blocks_x * blocks_y * 16) as usize
}

/// Total bytes of a mip chain from `first_mip` to the 1x1 tail
/// (what residency must budget to stream a texture in fully).
pub fn mip_chain_bytes(width: u32, height: u32, first_mip: u32) -> usize {
    let mut total = 0usize;
    let mut mip = first_mip;
    loop {
        total += mip_level_bytes(width, height, mip);
        if (width >> mip.min(31)) <= 1 && (height >> mip.min(31)) <= 1 {
            break;
        }
        mip += 1;
    }
    total
}

// ------------------------------------------------------------ upload queue

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UploadRequest {
    pub page_id: u64,
    pub bytes: usize,
    /// Higher uploads sooner (screen coverage is the natural
    /// priority; pinned/hero pages pass 1.0+).
    pub priority: f32,
}

/// Per-frame GPU upload budget queue. Pages are admitted to
/// residency only when their upload drains, so a streaming
/// burst spreads over frames instead of hitching one frame.
/// Drain order: priority desc, then FIFO. A single request
/// larger than the whole frame budget still drains (alone) —
/// starving it forever would be worse than one big upload.
#[derive(Clone, Debug)]
pub struct UploadQueue {
    bytes_per_frame: usize,
    queue: Vec<UploadRequest>,
    sequence: u64,
    order: HashMap<u64, u64>,
    pub queued_bytes_total: u64,
    pub drained_bytes_total: u64,
    pub drained_count: u64,
}

impl UploadQueue {
    pub fn new(bytes_per_frame: usize) -> Self {
        Self {
            bytes_per_frame: bytes_per_frame.max(1),
            queue: Vec::new(),
            sequence: 0,
            order: HashMap::new(),
            queued_bytes_total: 0,
            drained_bytes_total: 0,
            drained_count: 0,
        }
    }
    pub fn pending_count(&self) -> usize {
        self.queue.len()
    }
    pub fn pending_bytes(&self) -> usize {
        self.queue.iter().map(|r| r.bytes).sum()
    }
    pub fn is_queued(&self, page_id: u64) -> bool {
        self.queue.iter().any(|r| r.page_id == page_id)
    }

    /// Enqueue (or raise the priority of an already-queued
    /// page — a texture that grew on screen jumps the queue).
    pub fn enqueue(&mut self, page_id: u64, bytes: usize, priority: f32) {
        if let Some(existing) = self.queue.iter_mut().find(|r| r.page_id == page_id) {
            existing.priority = existing.priority.max(priority);
            existing.bytes = bytes;
            return;
        }
        self.sequence += 1;
        self.order.insert(page_id, self.sequence);
        self.queue.push(UploadRequest {
            page_id,
            bytes,
            priority,
        });
        self.queued_bytes_total += bytes as u64;
    }

    pub fn cancel(&mut self, page_id: u64) -> bool {
        let before = self.queue.len();
        self.queue.retain(|r| r.page_id != page_id);
        self.order.remove(&page_id);
        self.queue.len() != before
    }

    /// Drain up to the frame byte budget, highest priority
    /// first. Returns the requests to upload this frame.
    pub fn drain_frame(&mut self) -> Vec<UploadRequest> {
        self.queue.sort_by(|a, b| {
            b.priority
                .partial_cmp(&a.priority)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(self.order.get(&a.page_id).cmp(&self.order.get(&b.page_id)))
        });
        let mut drained = Vec::new();
        let mut spent = 0usize;
        while let Some(next) = self.queue.first() {
            if !drained.is_empty() && spent + next.bytes > self.bytes_per_frame {
                break;
            }
            let req = self.queue.remove(0);
            self.order.remove(&req.page_id);
            spent += req.bytes;
            self.drained_bytes_total += req.bytes as u64;
            self.drained_count += 1;
            drained.push(req);
        }
        drained
    }
}

// ------------------------------------------------------------------- Hi-Z

/// Screen-space AABB in normalized 0..1 coordinates with the
/// object's nearest depth (0 = near, 1 = far, standard depth;
/// reverse-Z flips comparisons at the GPU port).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenAabb {
    pub min: Vec2,
    pub max: Vec2,
    pub nearest_depth: f32,
}

impl ScreenAabb {
    pub fn new(min_x: f32, min_y: f32, max_x: f32, max_y: f32, nearest_depth: f32) -> Self {
        Self {
            min: Vec2::new(min_x.min(max_x), min_y.min(max_y)),
            max: Vec2::new(min_x.max(max_x), min_y.max(max_y)),
            nearest_depth,
        }
    }
    /// Fully off-screen rects are culled by frustum logic, not
    /// Hi-Z; this tells the caller which test applies.
    pub fn is_offscreen(&self) -> bool {
        self.max.x < 0.0 || self.max.y < 0.0 || self.min.x > 1.0 || self.min.y > 1.0
    }
}

/// CPU model of a Hi-Z depth pyramid. Each pyramid texel
/// stores the *maximum* (farthest) depth of its 2x2 footprint:
/// an object whose nearest depth is farther than every
/// occluder depth in its screen rect is provably hidden.
/// Conservative by construction — never culls visible geometry.
#[derive(Clone, Debug)]
pub struct DepthPyramid {
    /// levels[0] is the source depth buffer; each next halves
    /// resolution (ceil), down to 1x1.
    pub levels: Vec<(usize, usize, Vec<f32>)>,
}

impl DepthPyramid {
    pub fn build(width: usize, height: usize, depth: &[f32]) -> Self {
        assert!(width >= 1 && height >= 1, "depth pyramid needs a buffer");
        assert_eq!(depth.len(), width * height);
        let mut levels = vec![(width, height, depth.to_vec())];
        loop {
            let (w, h, data) = levels.last().unwrap();
            if *w == 1 && *h == 1 {
                break;
            }
            let nw = (*w).div_ceil(2);
            let nh = (*h).div_ceil(2);
            let mut next = vec![0.0f32; nw * nh];
            for y in 0..nh {
                for x in 0..nw {
                    let mut m = 0.0f32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sx = (x * 2 + dx).min(w - 1);
                            let sy = (y * 2 + dy).min(h - 1);
                            m = m.max(data[sy * w + sx]);
                        }
                    }
                    next[y * nw + x] = m;
                }
            }
            levels.push((nw, nh, next));
        }
        Self { levels }
    }

    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Mip level where a rect of this pixel size covers ~1-2
    /// texels — the level the AABB test samples.
    pub fn level_for_rect(&self, rect_w_px: f32, rect_h_px: f32) -> usize {
        let size = rect_w_px.max(rect_h_px).max(1.0);
        (size.log2().floor() as usize).min(self.levels.len().saturating_sub(1))
    }

    /// Farthest occluder depth under a normalized rect at an
    /// explicit mip level (clamped to the pyramid).
    pub fn sample_max_depth(&self, level: usize, min: Vec2, max: Vec2) -> f32 {
        if self.levels.is_empty() {
            return 1.0;
        }
        let (w, h, data) = &self.levels[level.min(self.levels.len() - 1)];
        let x0 = ((min.x.clamp(0.0, 1.0) * *w as f32).floor() as usize).min(w - 1);
        let x1 = ((max.x.clamp(0.0, 1.0) * *w as f32).floor() as usize).min(w - 1);
        let y0 = ((min.y.clamp(0.0, 1.0) * *h as f32).floor() as usize).min(h - 1);
        let y1 = ((max.y.clamp(0.0, 1.0) * *h as f32).floor() as usize).min(h - 1);
        let mut farthest = 0.0f32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                farthest = farthest.max(data[y * w + x]);
            }
        }
        farthest
    }

    /// Conservative occlusion test for a screen AABB: picks the
    /// mip where the rect covers ~1 texel, then occluded only
    /// if even the farthest occluder texel is nearer than the
    /// object's nearest point.
    pub fn is_occluded_aabb(&self, aabb: &ScreenAabb) -> bool {
        if self.levels.is_empty() || aabb.is_offscreen() {
            return false;
        }
        let (base_w, base_h, _) = self.levels[0];
        let rect_w_px = ((aabb.max.x - aabb.min.x).abs() * base_w as f32).max(1.0);
        let rect_h_px = ((aabb.max.y - aabb.min.y).abs() * base_h as f32).max(1.0);
        let level = self.level_for_rect(rect_w_px, rect_h_px);
        aabb.nearest_depth > self.sample_max_depth(level, aabb.min, aabb.max)
    }

    /// Rect form of the AABB test (normalized coordinates).
    pub fn is_occluded(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        nearest_depth: f32,
    ) -> bool {
        self.is_occluded_aabb(&ScreenAabb::new(min_x, min_y, max_x, max_y, nearest_depth))
    }

    /// Batch test with instrumentation: returns one verdict per
    /// AABB and folds counts into `counters`.
    pub fn test_batch(&self, aabbs: &[ScreenAabb], counters: &mut StreamingCounters) -> Vec<bool> {
        aabbs
            .iter()
            .map(|a| {
                counters.hiz_tests += 1;
                let occluded = self.is_occluded_aabb(a);
                if occluded {
                    counters.hiz_occluded += 1;
                }
                occluded
            })
            .collect()
    }
}

// ----------------------------------------------------------- floating origin

/// Large-world coordinates: gameplay keeps f64 world
/// positions; rendering uses f32 positions relative to a
/// floating origin that rebases (snapped to a grid) when the
/// camera strays past `threshold_m`. Prevents f32 jitter
/// kilometres from origin — required before multi-km city
/// streaming.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatingOrigin {
    /// Current origin in world (f64) coordinates.
    pub origin: [f64; 3],
    pub threshold_m: f64,
    /// Rebase targets snap to multiples of this (cell size),
    /// so cell streaming coordinates stay stable across rebases.
    pub snap_m: f64,
    pub rebase_count: u64,
}

impl FloatingOrigin {
    pub fn new(threshold_m: f64, snap_m: f64) -> Self {
        Self {
            origin: [0.0; 3],
            threshold_m: threshold_m.max(1.0),
            snap_m: snap_m.max(1.0),
            rebase_count: 0,
        }
    }

    /// True when the camera has strayed past the threshold on
    /// any axis and a rebase is due.
    pub fn needs_rebase(&self, camera_world: [f64; 3]) -> bool {
        (0..3).any(|i| (camera_world[i] - self.origin[i]).abs() > self.threshold_m)
    }

    /// Check camera world position; if beyond threshold on any
    /// axis, rebase and return the shift applied (subtract
    /// from all f32 render positions via `apply_shift`, or
    /// re-derive them from f64 world positions).
    pub fn update(&mut self, camera_world: [f64; 3]) -> Option<[f64; 3]> {
        if !self.needs_rebase(camera_world) {
            return None;
        }
        let new_origin = [
            (camera_world[0] / self.snap_m).round() * self.snap_m,
            (camera_world[1] / self.snap_m).round() * self.snap_m,
            (camera_world[2] / self.snap_m).round() * self.snap_m,
        ];
        let shift = [
            new_origin[0] - self.origin[0],
            new_origin[1] - self.origin[1],
            new_origin[2] - self.origin[2],
        ];
        self.origin = new_origin;
        self.rebase_count += 1;
        Some(shift)
    }

    /// World (f64) -> render-local (f32).
    pub fn to_local(&self, world: [f64; 3]) -> Vec3 {
        Vec3::new(
            (world[0] - self.origin[0]) as f32,
            (world[1] - self.origin[1]) as f32,
            (world[2] - self.origin[2]) as f32,
        )
    }
    /// Render-local (f32) -> world (f64).
    pub fn to_world(&self, local: Vec3) -> [f64; 3] {
        [
            local.x as f64 + self.origin[0],
            local.y as f64 + self.origin[1],
            local.z as f64 + self.origin[2],
        ]
    }

    /// Apply a rebase shift to a batch of render-local
    /// positions in place (the cheap path when re-deriving
    /// from f64 world positions is not available).
    pub fn apply_shift(positions: &mut [Vec3], shift: [f64; 3]) {
        let s = Vec3::new(shift[0] as f32, shift[1] as f32, shift[2] as f32);
        for p in positions.iter_mut() {
            *p = *p - s;
        }
    }

    /// f32 spacing (1 ULP) at a magnitude — the precision
    /// floor of render-local coordinates that far from origin.
    /// At 8 km spacing is ~0.5 mm (fine); at 128 km ~1 cm
    /// (visible jitter); at 1024 km ~6 cm (broken).
    pub fn f32_spacing_at(magnitude_m: f64) -> f64 {
        let m = magnitude_m.abs();
        if m < 1.0 {
            return f32::EPSILON as f64;
        }
        // ULP = 2^(exponent - 23) for f32.
        let exponent = m.log2().floor();
        2f64.powf(exponent - 23.0)
    }

    /// Precision guard: true when render-local coordinates for
    /// this world position keep sub-`tolerance_m` spacing.
    /// False means rebase before rendering it (or accept jitter
    /// knowingly — the guard makes it a decision, not a bug).
    pub fn precision_ok(&self, world: [f64; 3], tolerance_m: f64) -> bool {
        let local = self.to_local(world);
        let magnitude = local.x.abs().max(local.y.abs()).max(local.z.abs()) as f64;
        Self::f32_spacing_at(magnitude) <= tolerance_m
    }

    /// Largest local magnitude the threshold allows; spacing
    /// there is the worst case between rebases.
    pub fn worst_case_spacing(&self) -> f64 {
        Self::f32_spacing_at(self.threshold_m + self.snap_m)
    }
}

// ------------------------------------------------------- predictive prefetch

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefetchRequest {
    pub cell_x: i64,
    pub cell_z: i64,
    /// Lower = load sooner. Seconds until the camera is
    /// predicted to enter the cell's streaming radius
    /// (negative = already inside).
    pub eta_seconds: f32,
    pub distance_m: f32,
}

/// Predict which cells to prefetch: project the camera along
/// its velocity, score every cell in the streaming radius
/// around the *predicted* path by time-to-enter, exclude
/// already-loaded cells, sort soonest-first, and cap by a
/// per-frame load budget. Driving fast toward a district
/// loads it before arrival; standing still prefetches only
/// the immediate radius.
pub fn predictive_prefetch(
    camera_pos: Vec3,
    camera_velocity: Vec3,
    cell_size_m: f32,
    streaming_radius_m: f32,
    lookahead_s: f32,
    loaded: &[(i64, i64)],
    max_requests: usize,
) -> Vec<PrefetchRequest> {
    let mut counters = StreamingCounters::default();
    predictive_prefetch_counted(
        camera_pos,
        camera_velocity,
        cell_size_m,
        streaming_radius_m,
        lookahead_s,
        loaded,
        max_requests,
        &mut counters,
    )
}

/// `predictive_prefetch` with frame-cost instrumentation.
#[allow(clippy::too_many_arguments)]
pub fn predictive_prefetch_counted(
    camera_pos: Vec3,
    camera_velocity: Vec3,
    cell_size_m: f32,
    streaming_radius_m: f32,
    lookahead_s: f32,
    loaded: &[(i64, i64)],
    max_requests: usize,
    counters: &mut StreamingCounters,
) -> Vec<PrefetchRequest> {
    let cell_size_m = cell_size_m.max(1.0);
    let speed = camera_velocity.length();
    let predicted = camera_pos + camera_velocity * lookahead_s.max(0.0);
    // Search bounds cover both current and predicted positions.
    let min_x = camera_pos.x.min(predicted.x) - streaming_radius_m;
    let max_x = camera_pos.x.max(predicted.x) + streaming_radius_m;
    let min_z = camera_pos.z.min(predicted.z) - streaming_radius_m;
    let max_z = camera_pos.z.max(predicted.z) + streaming_radius_m;
    let cx0 = (min_x / cell_size_m).floor() as i64;
    let cx1 = (max_x / cell_size_m).floor() as i64;
    let cz0 = (min_z / cell_size_m).floor() as i64;
    let cz1 = (max_z / cell_size_m).floor() as i64;

    let mut requests = Vec::new();
    for cz in cz0..=cz1 {
        for cx in cx0..=cx1 {
            if loaded.contains(&(cx, cz)) {
                continue;
            }
            let center = Vec3::new(
                (cx as f32 + 0.5) * cell_size_m,
                camera_pos.y,
                (cz as f32 + 0.5) * cell_size_m,
            );
            let dist_now = center.distance(camera_pos);
            let dist_predicted = center.distance(predicted);
            if dist_now > streaming_radius_m && dist_predicted > streaming_radius_m {
                continue;
            }
            // ETA: time for camera to close to streaming radius.
            let eta = if dist_now <= streaming_radius_m {
                -1.0 // already in radius: load immediately
            } else if speed > 0.1 {
                (dist_now - streaming_radius_m) / speed
            } else {
                f32::INFINITY
            };
            requests.push(PrefetchRequest {
                cell_x: cx,
                cell_z: cz,
                eta_seconds: eta,
                distance_m: dist_now,
            });
        }
    }
    requests.sort_by(|a, b| {
        a.eta_seconds
            .partial_cmp(&b.eta_seconds)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(
                a.distance_m
                    .partial_cmp(&b.distance_m)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
            .then(a.cell_x.cmp(&b.cell_x))
            .then(a.cell_z.cmp(&b.cell_z))
    });
    requests.truncate(max_requests);
    counters.prefetch_requests += requests.len() as u64;
    requests
}

/// Cells that can be unloaded: loaded cells beyond
/// `unload_radius_m` (larger than load radius — hysteresis so
/// border cells don't thrash).
pub fn cells_to_unload(
    camera_pos: Vec3,
    cell_size_m: f32,
    unload_radius_m: f32,
    loaded: &[(i64, i64)],
) -> Vec<(i64, i64)> {
    let cell_size_m = cell_size_m.max(1.0);
    loaded
        .iter()
        .filter(|&&(cx, cz)| {
            let center = Vec3::new(
                (cx as f32 + 0.5) * cell_size_m,
                camera_pos.y,
                (cz as f32 + 0.5) * cell_size_m,
            );
            center.distance(camera_pos) > unload_radius_m
        })
        .copied()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cell() -> HlodCell {
        HlodCell {
            cell_x: 3,
            cell_z: -2,
            cell_size_m: 128.0,
            objects: (0..50)
                .map(|i| CellObjectStats {
                    triangles: 2000,
                    material_id: (i % 5) as u32,
                    radius_m: 8.0,
                })
                .collect(),
        }
    }

    #[test]
    fn quality_tiers_scale_budgets() {
        let low = StreamingQuality::for_tier(0);
        let mid = StreamingQuality::for_tier(1);
        let high = StreamingQuality::for_tier(2);
        assert!(low.texture_budget_bytes < mid.texture_budget_bytes);
        assert!(mid.texture_budget_bytes < high.texture_budget_bytes);
        assert!(low.upload_bytes_per_frame < high.upload_bytes_per_frame);
        assert!(low.hlod_error_threshold_px > high.hlod_error_threshold_px);
        assert!(low.mip_bias > high.mip_bias);
        assert_eq!(StreamingQuality::default().tier, 1);
        let cfg = high.hlod_config(2160.0, 1.05);
        assert_eq!(cfg.atlas_cap_px, 4096);
        assert_eq!(cfg.error_threshold_px, 1.0);
    }

    #[test]
    fn counters_cost_and_reset() {
        let mut c = StreamingCounters::default();
        c.hiz_tests = 100;
        c.hiz_occluded = 25;
        assert!((c.hiz_cull_ratio() - 0.25).abs() < 1e-6);
        assert!(c.estimated_cost_units() > 0);
        c.reset_frame();
        assert_eq!(c, StreamingCounters::default());
        assert_eq!(c.hiz_cull_ratio(), 0.0);
    }

    #[test]
    fn cluster_into_cells_groups_and_sorts() {
        let obj = |x: f32, z: f32| ClusterObject {
            position: Vec3::new(x, 0.0, z),
            stats: CellObjectStats {
                triangles: 100,
                material_id: 1,
                radius_m: 2.0,
            },
        };
        let cells = cluster_into_cells(
            &[
                obj(10.0, 10.0),
                obj(20.0, 30.0),
                obj(-5.0, 10.0),
                obj(200.0, 10.0),
            ],
            128.0,
        );
        assert_eq!(cells.len(), 3);
        assert_eq!((cells[0].cell_x, cells[0].cell_z), (-1, 0)); // sorted
        assert_eq!(cells[1].objects.len(), 2);
        assert_eq!(cells[1].source_triangles(), 200);
        assert_eq!(cells[2].cell_x, 1);
        assert!(cluster_into_cells(&[], 128.0).is_empty());
    }

    #[test]
    fn hlod_plan_reduces_draws_and_triangles() {
        let plan = plan_hlod_cell(&sample_cell(), &HlodConfig::default());
        assert_eq!(plan.source_triangles, 100_000);
        assert_eq!(plan.source_draw_calls, 50);
        assert_eq!(plan.proxy_draw_calls, 5); // one per material
        assert!(plan.proxy_triangles < plan.source_triangles / 5);
        assert!(plan.proxy_triangles >= 50 * 24); // min per object honoured
        assert_eq!(plan.atlas_size_px, 512); // 128 m * 4 texels/m
        assert!(plan.estimated_bytes > 0);
        assert!(plan.switch_distance_m > 10.0 && plan.switch_distance_m < 5000.0);
        assert!(!plan.use_impostor);
    }

    #[test]
    fn hlod_levels_chain_and_error_metric() {
        let cfg = HlodConfig::default();
        let plan = plan_hlod_cell_levels(&sample_cell(), &cfg, 3);
        assert_eq!(plan.levels.len(), 3);
        // Deeper levels: fewer/equal tris, smaller atlas,
        // later-or-equal switch, larger geometric error.
        for w in plan.levels.windows(2) {
            assert!(w[1].proxy_triangles <= w[0].proxy_triangles);
            assert!(w[1].atlas_size_px <= w[0].atlas_size_px);
            assert!(w[1].switch_distance_m >= w[0].switch_distance_m);
        }
        // Error metric inverts: at switch distance, error ==
        // threshold.
        let l0 = plan.levels[0];
        let err = screen_space_error_px(
            l0.geometric_error_m,
            l0.switch_distance_m,
            cfg.fov_y_rad,
            cfg.screen_height_px,
        );
        assert!((err - cfg.error_threshold_px).abs() < 0.01, "err {err}");
        // Error halves when distance doubles.
        let e1 = screen_space_error_px(1.0, 100.0, 1.05, 1080.0);
        let e2 = screen_space_error_px(1.0, 200.0, 1.05, 1080.0);
        assert!((e1 - 2.0 * e2).abs() < 1e-4);
        // Level selection.
        assert_eq!(hlod_level_at_distance(&plan, 1.0), None);
        assert_eq!(
            hlod_level_at_distance(&plan, plan.levels[2].switch_distance_m + 1.0),
            Some(2)
        );
    }

    #[test]
    fn hlod_empty_and_tiny_cells() {
        let empty = HlodCell {
            cell_x: 0,
            cell_z: 0,
            cell_size_m: 64.0,
            objects: vec![],
        };
        let plan = plan_hlod_cell(&empty, &HlodConfig::default());
        assert_eq!(plan.proxy_triangles, 0);
        assert_eq!(plan.proxy_draw_calls, 0);
        assert!(!plan.use_impostor);

        let tiny = HlodCell {
            cell_x: 0,
            cell_z: 0,
            cell_size_m: 32.0,
            objects: vec![CellObjectStats {
                triangles: 100,
                material_id: 1,
                radius_m: 2.0,
            }],
        };
        let plan = plan_hlod_cell_levels(&tiny, &HlodConfig::default(), 2);
        assert!(plan.use_impostor);
        assert_eq!(plan.levels[0].kind, ImpostorKind::Billboard);
        assert_eq!(plan.levels[0].proxy_triangles, 2); // one quad
        assert_eq!(plan.levels[1].kind, ImpostorKind::Octahedral);
        assert_eq!(plan.proxy_draw_calls, 1);
    }

    #[test]
    fn cell_representation_hysteresis_and_transition() {
        let plan = plan_hlod_cell(&sample_cell(), &HlodConfig::default());
        let switch = plan.switch_distance_m;
        assert_eq!(
            cell_representation(
                switch * 0.95,
                &plan,
                CellRepresentation::HlodProxy,
                10_000.0
            ),
            CellRepresentation::HlodProxy
        );
        assert_eq!(
            cell_representation(switch * 0.8, &plan, CellRepresentation::HlodProxy, 10_000.0),
            CellRepresentation::Full
        );
        assert_eq!(
            cell_representation(switch * 1.05, &plan, CellRepresentation::Full, 10_000.0),
            CellRepresentation::Full
        );
        assert_eq!(
            cell_representation(switch * 1.2, &plan, CellRepresentation::Full, 10_000.0),
            CellRepresentation::HlodProxy
        );
        assert_eq!(
            cell_representation(20_000.0, &plan, CellRepresentation::Full, 10_000.0),
            CellRepresentation::Culled
        );
        // Crossfade: 0 well inside, 1 well outside, 0.5 at switch.
        assert_eq!(transition_factor(switch * 0.5, switch, 0.2), 0.0);
        assert_eq!(transition_factor(switch * 1.5, switch, 0.2), 1.0);
        assert!((transition_factor(switch, switch, 0.2) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn generation_queue_budget_and_priority() {
        let near = sample_cell(); // centre ~(448, -192)
        let mut far = sample_cell();
        far.cell_x = 40;
        far.cell_z = 40;
        let mut counters = StreamingCounters::default();
        let jobs = plan_generation_queue(
            &[near, far],
            &HlodConfig::default(),
            Vec3::new(448.0, 0.0, -192.0),
            2,
            u64::MAX,
            &mut counters,
        );
        assert_eq!(jobs.len(), 4); // 2 cells x 2 levels
        assert_eq!(counters.hlod_plans_built, 2);
        for w in jobs.windows(2) {
            assert!(w[0].priority >= w[1].priority);
        }
        // Tight budget keeps only what fits.
        let budget = jobs[0].estimated_bytes;
        let mut c2 = StreamingCounters::default();
        let capped = plan_generation_queue(
            &[sample_cell()],
            &HlodConfig::default(),
            Vec3::ZERO,
            2,
            budget,
            &mut c2,
        );
        let spent: u64 = capped.iter().map(|j| j.estimated_bytes).sum();
        assert!(spent <= budget);
        assert!(!capped.is_empty());
    }

    #[test]
    fn residency_lru_eviction_and_budget() {
        let mut rm = ResidencyManager::new(1000);
        assert!(rm.request(1, 400, false).unwrap().is_empty());
        assert!(rm.request(2, 400, false).unwrap().is_empty());
        assert_eq!(rm.resident_bytes(), 800);
        assert!(rm.touch(1));
        let evicted = rm.request(3, 400, false).unwrap();
        assert_eq!(evicted, vec![2]);
        assert!(rm.is_resident(1) && rm.is_resident(3) && !rm.is_resident(2));
        assert!(rm.resident_bytes() <= rm.budget_bytes());
        assert_eq!(rm.evictions, 1);
        assert!(rm.request(1, 400, false).unwrap().is_empty());
        assert_eq!(rm.page_count(), 2);
        assert!((rm.occupancy() - 0.8).abs() < 1e-6);
    }

    #[test]
    fn residency_coverage_priority_beats_recency() {
        let mut rm = ResidencyManager::new(1000);
        // Page 1 covers half the screen but is old; page 2 is a
        // recent sliver. Eviction must take the sliver.
        rm.request_with_coverage(1, 400, false, 0.5).unwrap();
        rm.request_with_coverage(2, 400, false, 0.001).unwrap();
        assert!(rm.touch(2));
        let evicted = rm.request_with_coverage(3, 400, false, 0.1).unwrap();
        assert_eq!(evicted, vec![2]);
        assert!(rm.is_resident(1));
        // Coverage refresh via touch protects a page.
        assert!(rm.touch_with_coverage(3, Some(0.9)));
        let evicted = rm.request_with_coverage(4, 400, false, 0.0).unwrap();
        assert_eq!(evicted, vec![1]); // 0.5 < 0.9 now
    }

    #[test]
    fn residency_pinned_oversize_and_no_thrash_on_reject() {
        let mut rm = ResidencyManager::new(1000);
        rm.request(1, 900, true).unwrap();
        assert!(rm.request(2, 200, false).is_err());
        assert_eq!(rm.rejections, 1);
        assert!(rm.is_resident(1));
        assert!(rm.request(3, 5000, false).is_err());
        // Rejection evicted nothing.
        assert_eq!(rm.evictions, 0);
        assert_eq!(rm.resident_bytes(), 900);
        assert!(rm.set_pinned(1, false));
        let evicted = rm.request(2, 200, false).unwrap();
        assert_eq!(evicted, vec![1]);
        assert!(rm.release(2));
        assert_eq!(rm.resident_bytes(), 0);
        let mut counters = StreamingCounters::default();
        rm.report_counters(&mut counters);
        assert_eq!(counters.residency_rejections, 2);
        assert!(counters.residency_requests >= 4);
    }

    #[test]
    fn mip_selection_coverage_and_bytes() {
        assert_eq!(desired_mip(1024, 1024.0, 0.0, 10), 0);
        assert_eq!(desired_mip(1024, 256.0, 0.0, 10), 2);
        assert_eq!(desired_mip(1024, 64.0, 0.0, 10), 4);
        assert_eq!(desired_mip(1024, 1024.0, 1.0, 10), 1);
        assert_eq!(desired_mip(1024, 1.0, 0.0, 6), 6);
        assert_eq!(desired_mip(256, 2048.0, 0.0, 10), 0);
        assert_eq!(mip_level_bytes(1024, 1024, 0), 1024 * 1024);
        assert_eq!(mip_level_bytes(1024, 1024, 1), 256 * 1024);
        assert_eq!(mip_level_bytes(1024, 1024, 10), 16);
        // Full chain is ~4/3 of mip 0.
        let chain = mip_chain_bytes(1024, 1024, 0);
        assert!(chain > 1024 * 1024 && chain < 1024 * 1024 * 4 / 3 + 1024);
        assert_eq!(mip_chain_bytes(1024, 1024, 10), 16);
        assert!((screen_coverage(960.0, 540.0, 1920.0, 1080.0) - 0.25).abs() < 1e-6);
        assert_eq!(screen_coverage(100.0, 100.0, 0.0, 1080.0), 0.0);
    }

    #[test]
    fn upload_queue_priority_budget_and_dedupe() {
        let mut q = UploadQueue::new(1000);
        q.enqueue(1, 600, 0.1);
        q.enqueue(2, 600, 0.9);
        q.enqueue(3, 500, 0.5);
        assert_eq!(q.pending_bytes(), 1700);
        // Re-enqueue raises priority, no duplicate.
        q.enqueue(1, 600, 0.95);
        assert_eq!(q.pending_count(), 3);
        let drained = q.drain_frame();
        // Page 1 first (0.95), then budget blocks page 2 (600)
        // but the queue is strict priority order: 1 alone.
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].page_id, 1);
        let drained = q.drain_frame();
        assert_eq!(drained[0].page_id, 2);
        assert_eq!(q.drained_count, 2);
        assert!(q.cancel(3));
        assert!(!q.cancel(3));
        assert_eq!(q.pending_count(), 0);
        // Oversize single request still drains alone.
        q.enqueue(9, 5000, 0.1);
        assert_eq!(q.drain_frame().len(), 1);
    }

    #[test]
    fn hiz_occlusion_behind_wall() {
        let mut depth = vec![1.0f32; 64];
        for y in 0..8 {
            for x in 0..4 {
                depth[y * 8 + x] = 0.2;
            }
        }
        let pyr = DepthPyramid::build(8, 8, &depth);
        assert_eq!(pyr.level_count(), 4); // 8,4,2,1
        assert!(pyr.is_occluded(0.05, 0.3, 0.4, 0.7, 0.5));
        assert!(!pyr.is_occluded(0.05, 0.3, 0.4, 0.7, 0.1));
        assert!(!pyr.is_occluded(0.6, 0.3, 0.95, 0.7, 0.9));
        // Spanning the wall edge: conservative, not occluded.
        assert!(!pyr.is_occluded(0.3, 0.3, 0.7, 0.7, 0.5));
        // AABB form + batch counters agree.
        let aabbs = [
            ScreenAabb::new(0.05, 0.3, 0.4, 0.7, 0.5),
            ScreenAabb::new(0.6, 0.3, 0.95, 0.7, 0.9),
            ScreenAabb::new(2.0, 2.0, 3.0, 3.0, 0.9), // offscreen
        ];
        let mut counters = StreamingCounters::default();
        let verdicts = pyr.test_batch(&aabbs, &mut counters);
        assert_eq!(verdicts, vec![true, false, false]);
        assert_eq!(counters.hiz_tests, 3);
        assert_eq!(counters.hiz_occluded, 1);
        assert!(aabbs[2].is_offscreen());
    }

    #[test]
    fn hiz_pyramid_max_propagation_and_mip_choice() {
        let depth = vec![0.1, 0.9, 0.3, 0.4];
        let pyr = DepthPyramid::build(2, 2, &depth);
        assert_eq!(pyr.levels[1].2, vec![0.9]);
        assert!(pyr.is_occluded(0.0, 0.0, 1.0, 1.0, 0.95));
        assert!(!pyr.is_occluded(0.0, 0.0, 1.0, 1.0, 0.85));
        // Mip choice: 1px rect -> level 0, 64px -> level 6
        // (clamped to pyramid depth).
        let big = DepthPyramid::build(64, 64, &vec![0.5; 64 * 64]);
        assert_eq!(big.level_for_rect(1.0, 1.0), 0);
        assert_eq!(big.level_for_rect(64.0, 8.0), 6);
        assert_eq!(big.level_for_rect(4096.0, 4096.0), big.level_count() - 1);
        // Non-power-of-two sizes halve with ceil.
        let odd = DepthPyramid::build(5, 3, &vec![0.5; 15]);
        assert_eq!(odd.levels[1].0, 3);
        assert_eq!(odd.levels[1].1, 2);
    }

    #[test]
    fn floating_origin_rebase_roundtrip_and_precision() {
        let mut fo = FloatingOrigin::new(1000.0, 256.0);
        assert!(!fo.needs_rebase([500.0, 0.0, -500.0]));
        assert!(fo.update([500.0, 0.0, -500.0]).is_none());
        let shift = fo.update([5000.0, 0.0, 0.0]).unwrap();
        assert_eq!(shift[0], 5120.0); // round(5000/256)=20 -> 5120
        assert_eq!(fo.rebase_count, 1);
        let local = fo.to_local([5000.0, 10.0, 0.0]);
        assert!((local.x + 120.0).abs() < 0.01);
        let world = fo.to_world(local);
        assert!((world[0] - 5000.0).abs() < 0.01 && (world[1] - 10.0).abs() < 0.01);
        // apply_shift matches re-deriving from world.
        let mut positions = vec![Vec3::new(5000.0, 0.0, 0.0), Vec3::new(5100.0, 5.0, 0.0)];
        FloatingOrigin::apply_shift(&mut positions, shift);
        assert!((positions[0].x + 120.0).abs() < 0.01);
        assert!((positions[1].x - (-20.0)).abs() < 0.01);
        // Precision guard: near origin fine, 500 km without
        // rebase is not sub-millimetre.
        assert!(fo.precision_ok([5120.0, 0.0, 0.0], 0.001));
        assert!(!fo.precision_ok([500_000.0, 0.0, 0.0], 0.001));
        assert!(FloatingOrigin::f32_spacing_at(8192.0) < 0.001);
        assert!(FloatingOrigin::f32_spacing_at(131072.0) > 0.005);
        assert!(fo.worst_case_spacing() < 0.001);
        // After rebase at 100 km, local coords stay small/exact.
        fo.update([100_000.0, 0.0, 0.0]);
        let local = fo.to_local([100_000.5, 0.0, 0.0]);
        assert!(local.x.abs() < 200.0);
        assert!((fo.to_world(local)[0] - 100_000.5).abs() < 0.01);
    }

    #[test]
    fn predictive_prefetch_by_velocity() {
        let mut counters = StreamingCounters::default();
        let reqs = predictive_prefetch_counted(
            Vec3::ZERO,
            Vec3::new(30.0, 0.0, 0.0),
            128.0,
            256.0,
            5.0,
            &[(0, 0), (-1, 0), (0, -1), (-1, -1)],
            64,
            &mut counters,
        );
        assert!(!reqs.is_empty());
        assert_eq!(counters.prefetch_requests, reqs.len() as u64);
        assert!(reqs
            .iter()
            .all(|r| ![(0, 0), (-1, 0), (0, -1), (-1, -1)].contains(&(r.cell_x, r.cell_z))));
        assert_eq!(reqs[0].eta_seconds, -1.0);
        for w in reqs.windows(2) {
            assert!(w[0].eta_seconds <= w[1].eta_seconds);
        }
        assert!(reqs.iter().any(|r| r.cell_x >= 2 && r.distance_m > 256.0));
        let capped = predictive_prefetch(
            Vec3::ZERO,
            Vec3::new(30.0, 0.0, 0.0),
            128.0,
            256.0,
            5.0,
            &[],
            3,
        );
        assert_eq!(capped.len(), 3);
        let still = predictive_prefetch(Vec3::ZERO, Vec3::ZERO, 128.0, 256.0, 5.0, &[], 64);
        assert!(still.iter().all(|r| r.distance_m <= 256.0));
    }

    #[test]
    fn unload_hysteresis() {
        let loaded = vec![(0, 0), (1, 0), (10, 0)];
        let unload = cells_to_unload(Vec3::ZERO, 128.0, 384.0, &loaded);
        assert_eq!(unload, vec![(10, 0)]);
    }
}

// ------------------------------------------------- async prefetch executor
// Wave A integration: predictive_prefetch (policy, above) now has a
// production executor — async_streaming::JobPool runs the actual
// cell loads off-thread, HandoffQueue meters main-thread admission
// per frame, ResidencyStore holds loaded cell bytes under the tier
// budget with pinning for the visible set. The loader closure is
// the game's cell source (file/decode); GPU upload stays with the
// renderer, fed from `resident_cell` bytes after admission.

pub struct PrefetchExecutor {
    pool: crate::async_streaming::JobPool,
    handoff: crate::async_streaming::HandoffQueue,
    pub residency: crate::async_streaming::ResidencyStore,
    pub cost: crate::tier_cost::FrameCost,
}

pub fn cell_key(cell_x: i64, cell_z: i64) -> String {
    format!("cell:{cell_x}:{cell_z}")
}

impl PrefetchExecutor {
    pub fn for_engine_tier(tier: u8) -> Self {
        let config = crate::async_streaming::StreamConfig::for_tier(
            crate::tier_cost::Tier::from_engine_tier(tier),
        );
        Self {
            pool: crate::async_streaming::JobPool::new(config),
            handoff: crate::async_streaming::HandoffQueue::new(config),
            residency: crate::async_streaming::ResidencyStore::new(
                config.residency_budget_bytes,
            ),
            cost: crate::tier_cost::FrameCost::new(),
        }
    }

    /// Queue loads for prefetch requests not already resident.
    /// ETA <= 0 (already in radius) is Critical, < 2s High, else
    /// Normal. Returns how many jobs were accepted.
    pub fn submit_prefetch<F>(&self, requests: &[PrefetchRequest], mut loader: F) -> usize
    where
        F: FnMut(i64, i64) -> Box<
            dyn FnOnce(&crate::async_streaming::CancelToken) -> Result<Vec<u8>, String>
                + Send
                + 'static,
        >,
    {
        use crate::async_streaming::Priority;
        let mut accepted = 0;
        for req in requests {
            if self.residency.contains(&cell_key(req.cell_x, req.cell_z)) {
                continue;
            }
            let priority = if req.eta_seconds <= 0.0 {
                Priority::Critical
            } else if req.eta_seconds < 2.0 {
                Priority::High
            } else {
                Priority::Normal
            };
            let work = loader(req.cell_x, req.cell_z);
            if self
                .pool
                .submit(cell_key(req.cell_x, req.cell_z), priority, work)
                .is_ok()
            {
                accepted += 1;
            }
        }
        accepted
    }

    /// Main-thread per-frame step: drain completions, admit a
    /// metered slice into residency. Returns (admitted cells,
    /// failures) with cell coordinates parsed back out.
    pub fn poll_frame(&mut self) -> (Vec<(i64, i64)>, Vec<(String, String)>) {
        self.handoff.push(self.pool.drain_completions());
        let (admitted, failures) = self.handoff.poll_frame(&mut self.residency, &mut self.cost);
        let cells = admitted
            .iter()
            .filter_map(|k| {
                let mut parts = k.split(':');
                if parts.next()? != "cell" {
                    return None;
                }
                Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
            })
            .collect();
        (cells, failures)
    }

    pub fn resident_cell(&mut self, cell_x: i64, cell_z: i64) -> Option<&[u8]> {
        self.residency.get(&cell_key(cell_x, cell_z))
    }

    /// Pin the visible set so LRU eviction cannot drop cells the
    /// camera is looking at.
    pub fn pin_visible(&mut self, cells: &[(i64, i64)]) {
        for &(x, z) in cells {
            self.residency.pin(&cell_key(x, z), true);
        }
    }
}

#[cfg(test)]
mod wave_a_prefetch_tests {
    use super::*;

    #[test]
    fn prefetch_executor_loads_cells_off_thread_into_residency() {
        let mut exec = PrefetchExecutor::for_engine_tier(1);
        let requests = vec![
            PrefetchRequest { cell_x: 1, cell_z: 2, eta_seconds: -1.0, distance_m: 10.0 },
            PrefetchRequest { cell_x: 3, cell_z: 4, eta_seconds: 5.0, distance_m: 90.0 },
        ];
        let accepted = exec.submit_prefetch(&requests, |x, z| {
            Box::new(move |_token| Ok(format!("cell-bytes-{x}-{z}").into_bytes()))
        });
        assert_eq!(accepted, 2);
        let mut admitted = Vec::new();
        for _ in 0..200 {
            let (cells, failures) = exec.poll_frame();
            assert!(failures.is_empty(), "{failures:?}");
            admitted.extend(cells);
            if admitted.len() == 2 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(admitted.len(), 2);
        assert_eq!(exec.resident_cell(1, 2), Some(&b"cell-bytes-1-2"[..]));
        // Already-resident cells are not resubmitted.
        assert_eq!(exec.submit_prefetch(&requests, |_, _| {
            Box::new(|_| Ok(vec![]))
        }), 0);
    }
}
