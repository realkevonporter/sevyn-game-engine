//! World streaming + scale (2026-12-26): the residency layer
//! that lets a city be bigger than memory.
//!
//! - The world is a grid of cells (x/z). Each registered cell
//!   declares its resident cost in bytes (per LOD when known).
//! - `StreamingWorld::update(viewer, velocity, frustum)` runs
//!   the policy once per frame/tick and returns honest work:
//!   cells to start loading, cells to unload, what is resident,
//!   what is queued and why (budget-deferred cells are counted,
//!   never silently dropped). Loading is async-shaped: a cell
//!   is `Loading` until the caller finishes the real asset work
//!   and calls `mark_loaded` (or `auto_complete` for tools /
//!   tests, which completes loads on the next update).
//! - Priority: effective distance is the nearer of the viewer
//!   position and the velocity-lookahead position (prefetch
//!   along travel), frustum-visible cells sort ahead of
//!   off-screen ones at similar distance, pinned cells first.
//! - Hysteresis: cells load inside `load_radius`, unload only
//!   beyond the larger `unload_radius`, so straddling a boundary
//!   does not thrash. Reloading a cell shortly after unloading
//!   it is counted as thrash in stats — the number that proves
//!   hysteresis works.
//! - Budget: resident + loading bytes and cell count are hard
//!   caps. When a wanted cell does not fit, the farthest
//!   unwanted resident cells are evicted to make room; if it
//!   still does not fit it stays queued. Pinned cells load even
//!   over budget and `over_budget` says so honestly.
//! - Frustum culling (cell-level visibility first — the cheap
//!   occlusion pass), distance LOD selection with hysteresis,
//!   and an instancing batcher that groups repeated props into
//!   one draw per (model, LOD).
//!
//! Deterministic: BTreeMap storage, explicit sort keys, no
//! wall-clock reads. GPU skinning is NOT in this slice (CPU
//! skinning in anim.rs stands; labeled follow-up, not faked).

use std::collections::BTreeMap;

use crate::physics::Aabb;
use crate::rigid::{v_add, v_cross, v_dot, v_len, v_norm, v_scale, v_sub, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellCoord {
    pub x: i32,
    pub z: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellState {
    Unloaded,
    /// Wanted but not started (concurrency or budget).
    Queued,
    /// Load requested; caller is doing the asset work.
    Loading,
    Resident,
    /// Unload requested; caller is releasing assets.
    Unloading,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    pub coord: CellCoord,
    /// Resident cost at full detail.
    pub bytes: u64,
    /// Per-LOD resident cost when known (index = LOD level);
    /// empty means `bytes` for every LOD.
    pub lod_bytes: Vec<u64>,
    pub item_count: u32,
    pub state: CellState,
    /// Pinned cells (spawn area, quest target) never evict.
    pub pinned: bool,
    /// LOD selected at the last update.
    pub lod: usize,
    /// Priority score at the last update (lower = sooner).
    pub priority: f32,
    last_unloaded_tick: Option<u64>,
}

impl Cell {
    pub fn new(coord: CellCoord, bytes: u64) -> Self {
        Cell {
            coord,
            bytes,
            lod_bytes: Vec::new(),
            item_count: 0,
            state: CellState::Unloaded,
            pinned: false,
            lod: 0,
            priority: f32::INFINITY,
            last_unloaded_tick: None,
        }
    }
    pub fn with_lod_bytes(mut self, lod_bytes: Vec<u64>) -> Self {
        if let Some(first) = lod_bytes.first() {
            self.bytes = *first;
        }
        self.lod_bytes = lod_bytes;
        self
    }
    pub fn pinned(mut self) -> Self {
        self.pinned = true;
        self
    }
    pub fn cost_at_lod(&self, lod: usize) -> u64 {
        if self.lod_bytes.is_empty() {
            self.bytes
        } else {
            self.lod_bytes[lod.min(self.lod_bytes.len() - 1)]
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamingConfig {
    pub cell_size: f32,
    pub budget_bytes: u64,
    pub max_resident_cells: usize,
    pub load_radius: f32,
    /// Must exceed load_radius for hysteresis; clamped if not.
    pub unload_radius: f32,
    /// Seconds of velocity lookahead for prefetch priority.
    pub prefetch_time: f32,
    /// Extra radius around the lookahead position that counts
    /// as wanted (the prefetch ring).
    pub prefetch_radius: f32,
    pub max_concurrent_loads: usize,
    pub max_loads_per_update: usize,
    pub max_unloads_per_update: usize,
    /// Complete Loading/Unloading automatically on the next
    /// update (tools/tests; real games call mark_loaded).
    pub auto_complete: bool,
    /// LOD distance thresholds: lod i applies below
    /// thresholds[i]; beyond the last is the coarsest LOD.
    pub lod_distances: Vec<f32>,
    /// Hysteresis margin (fraction) on LOD switches.
    pub lod_hysteresis: f32,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        StreamingConfig {
            cell_size: 64.0,
            budget_bytes: 256 * 1024 * 1024,
            max_resident_cells: 128,
            load_radius: 256.0,
            unload_radius: 320.0,
            prefetch_time: 2.0,
            prefetch_radius: 128.0,
            max_concurrent_loads: 4,
            max_loads_per_update: 4,
            max_unloads_per_update: 8,
            auto_complete: false,
            lod_distances: vec![80.0, 160.0, 320.0],
            lod_hysteresis: 0.1,
        }
    }
}

/// What one `update` decided. `to_load`/`to_unload` are the
/// caller's work orders for this tick.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StreamingUpdate {
    pub to_load: Vec<CellCoord>,
    pub to_unload: Vec<CellCoord>,
    pub resident: Vec<CellCoord>,
    pub queued: Vec<CellCoord>,
    pub resident_bytes: u64,
    /// Wanted cells that could not start because of the budget.
    pub budget_deferred: usize,
    /// True when pinned cells alone exceed the budget.
    pub over_budget: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StreamingStats {
    pub registered_cells: usize,
    pub resident_cells: usize,
    pub resident_bytes: u64,
    pub loading_cells: usize,
    pub queued_cells: usize,
    pub loads_started: u64,
    pub loads_completed: u64,
    pub unloads_started: u64,
    pub evictions: u64,
    /// Reloads within 120 updates of an unload (thrash proof).
    pub thrash_reloads: u64,
    pub updates: u64,
}

pub struct StreamingWorld {
    pub config: StreamingConfig,
    cells: BTreeMap<CellCoord, Cell>,
    tick: u64,
    loads_started: u64,
    loads_completed: u64,
    unloads_started: u64,
    evictions: u64,
    thrash_reloads: u64,
}

impl StreamingWorld {
    pub fn new(config: StreamingConfig) -> Self {
        let mut config = config;
        if config.unload_radius <= config.load_radius {
            config.unload_radius = config.load_radius * 1.25;
        }
        StreamingWorld {
            config,
            cells: BTreeMap::new(),
            tick: 0,
            loads_started: 0,
            loads_completed: 0,
            unloads_started: 0,
            evictions: 0,
            thrash_reloads: 0,
        }
    }

    pub fn register(&mut self, cell: Cell) {
        self.cells.insert(cell.coord, cell);
    }
    pub fn unregister(&mut self, coord: CellCoord) -> Option<Cell> {
        self.cells.remove(&coord)
    }
    pub fn cell(&self, coord: CellCoord) -> Option<&Cell> {
        self.cells.get(&coord)
    }
    pub fn set_pinned(&mut self, coord: CellCoord, pinned: bool) {
        if let Some(cell) = self.cells.get_mut(&coord) {
            cell.pinned = pinned;
        }
    }

    pub fn coord_for_position(&self, pos: Vec3) -> CellCoord {
        CellCoord {
            x: (pos[0] / self.config.cell_size).floor() as i32,
            z: (pos[2] / self.config.cell_size).floor() as i32,
        }
    }
    pub fn cell_center(&self, coord: CellCoord) -> Vec3 {
        let s = self.config.cell_size;
        [(coord.x as f32 + 0.5) * s, 0.0, (coord.z as f32 + 0.5) * s]
    }
    pub fn cell_bounds(&self, coord: CellCoord, height: f32) -> Aabb {
        let s = self.config.cell_size;
        Aabb {
            min: [coord.x as f32 * s, 0.0, coord.z as f32 * s],
            max: [
                (coord.x as f32 + 1.0) * s,
                height,
                (coord.z as f32 + 1.0) * s,
            ],
        }
    }

    /// Distance from a point to the cell's XZ square (0 inside).
    fn distance_to_cell(&self, pos: Vec3, coord: CellCoord) -> f32 {
        let s = self.config.cell_size;
        let min_x = coord.x as f32 * s;
        let min_z = coord.z as f32 * s;
        let dx = (min_x - pos[0]).max(pos[0] - (min_x + s)).max(0.0);
        let dz = (min_z - pos[2]).max(pos[2] - (min_z + s)).max(0.0);
        (dx * dx + dz * dz).sqrt()
    }

    pub fn mark_loaded(&mut self, coord: CellCoord) {
        if let Some(cell) = self.cells.get_mut(&coord) {
            if cell.state == CellState::Loading {
                cell.state = CellState::Resident;
                self.loads_completed += 1;
            }
        }
    }
    pub fn mark_unloaded(&mut self, coord: CellCoord) {
        if let Some(cell) = self.cells.get_mut(&coord) {
            if cell.state == CellState::Unloading {
                cell.state = CellState::Unloaded;
                cell.last_unloaded_tick = Some(self.tick);
            }
        }
    }

    fn resident_bytes(&self) -> u64 {
        self.cells
            .values()
            .filter(|c| matches!(c.state, CellState::Resident | CellState::Loading))
            .map(|c| c.cost_at_lod(c.lod))
            .sum()
    }
    fn resident_count(&self) -> usize {
        self.cells
            .values()
            .filter(|c| matches!(c.state, CellState::Resident | CellState::Loading))
            .count()
    }

    /// Run the streaming policy for one tick.
    pub fn update(
        &mut self,
        viewer: Vec3,
        viewer_velocity: Vec3,
        frustum: Option<&Frustum>,
    ) -> StreamingUpdate {
        self.tick += 1;
        if self.config.auto_complete {
            let coords: Vec<CellCoord> = self.cells.keys().copied().collect();
            for coord in coords {
                self.mark_loaded(coord);
                self.mark_unloaded(coord);
            }
        }
        let lookahead = v_add(viewer, v_scale(viewer_velocity, self.config.prefetch_time));
        // Score every cell; decide wanted / retained.
        #[derive(Clone, Copy)]
        struct Scored {
            coord: CellCoord,
            priority: f32,
            distance: f32,
            wanted: bool,
            retained: bool,
        }
        let mut scored: Vec<Scored> = Vec::with_capacity(self.cells.len());
        for cell in self.cells.values() {
            let dist = self.distance_to_cell(viewer, cell.coord);
            let dist_look = self.distance_to_cell(lookahead, cell.coord);
            let in_frustum = frustum.map_or(true, |f| {
                f.intersects_aabb(&self.cell_bounds(cell.coord, 64.0))
            });
            let wanted = cell.pinned
                || dist <= self.config.load_radius
                || dist_look <= self.config.prefetch_radius;
            let retained = cell.pinned || dist <= self.config.unload_radius || wanted;
            // Priority: effective distance, off-screen penalty,
            // pinned first. Deterministic tie-break by coord.
            let mut priority = dist.min(dist_look + self.config.cell_size * 0.5);
            if !in_frustum {
                priority += self.config.cell_size;
            }
            if cell.pinned {
                priority -= 1.0e6;
            }
            scored.push(Scored {
                coord: cell.coord,
                priority,
                distance: dist,
                wanted,
                retained,
            });
        }
        for s in &scored {
            if let Some(cell) = self.cells.get_mut(&s.coord) {
                cell.priority = s.priority;
                cell.lod = select_lod_with_hysteresis(
                    &self.config.lod_distances,
                    cell.lod,
                    s.distance,
                    self.config.lod_hysteresis,
                );
            }
        }
        let mut result = StreamingUpdate::default();
        // Unload pass: resident/loading cells no longer retained.
        let mut unload_candidates: Vec<&Scored> = scored
            .iter()
            .filter(|s| {
                !s.retained
                    && matches!(
                        self.cells[&s.coord].state,
                        CellState::Resident | CellState::Loading
                    )
            })
            .collect();
        unload_candidates.sort_by(|a, b| {
            b.distance
                .partial_cmp(&a.distance)
                .unwrap()
                .then(a.coord.cmp(&b.coord))
        });
        for s in unload_candidates
            .into_iter()
            .take(self.config.max_unloads_per_update)
        {
            let cell = self.cells.get_mut(&s.coord).unwrap();
            cell.state = CellState::Unloading;
            self.unloads_started += 1;
            result.to_unload.push(s.coord);
        }
        // Load pass: wanted cells in priority order, budget-checked.
        let mut load_candidates: Vec<&Scored> = scored
            .iter()
            .filter(|s| {
                s.wanted
                    && matches!(
                        self.cells[&s.coord].state,
                        CellState::Unloaded | CellState::Queued
                    )
            })
            .collect();
        load_candidates.sort_by(|a, b| {
            a.priority
                .partial_cmp(&b.priority)
                .unwrap()
                .then(a.coord.cmp(&b.coord))
        });
        let mut loading_now = self
            .cells
            .values()
            .filter(|c| c.state == CellState::Loading)
            .count();
        for s in load_candidates {
            let cell = &self.cells[&s.coord];
            let cost = cell.cost_at_lod(cell.lod);
            let pinned = cell.pinned;
            let fits = self.resident_bytes() + cost <= self.config.budget_bytes
                && self.resident_count() + 1 <= self.config.max_resident_cells;
            if !fits && !pinned {
                // Evict farthest unwanted residents to make room.
                let mut evictable: Vec<&Scored> = scored
                    .iter()
                    .filter(|e| {
                        !e.wanted
                            && !self.cells[&e.coord].pinned
                            && self.cells[&e.coord].state == CellState::Resident
                    })
                    .collect();
                evictable.sort_by(|a, b| {
                    b.distance
                        .partial_cmp(&a.distance)
                        .unwrap()
                        .then(a.coord.cmp(&b.coord))
                });
                let mut freed_enough = false;
                for e in evictable {
                    if result.to_unload.len() >= self.config.max_unloads_per_update {
                        break;
                    }
                    let evict_cell = self.cells.get_mut(&e.coord).unwrap();
                    evict_cell.state = CellState::Unloading;
                    self.unloads_started += 1;
                    self.evictions += 1;
                    result.to_unload.push(e.coord);
                    // Unloading cells no longer count as resident
                    // in resident_bytes (state changed), so the
                    // budget check below sees the freed room. The
                    // caller releases the real assets async; the
                    // incoming load may briefly overlap in memory
                    // — max_concurrent_loads bounds that overlap.
                    if self.resident_bytes() + cost <= self.config.budget_bytes
                        && self.resident_count() + 1 <= self.config.max_resident_cells
                    {
                        freed_enough = true;
                        break;
                    }
                }
                if !freed_enough {
                    self.cells.get_mut(&s.coord).unwrap().state = CellState::Queued;
                    result.budget_deferred += 1;
                    continue;
                }
            }
            if loading_now >= self.config.max_concurrent_loads
                || result.to_load.len() >= self.config.max_loads_per_update
            {
                self.cells.get_mut(&s.coord).unwrap().state = CellState::Queued;
                continue;
            }
            let tick = self.tick;
            let cell = self.cells.get_mut(&s.coord).unwrap();
            if let Some(unloaded_at) = cell.last_unloaded_tick {
                if tick.saturating_sub(unloaded_at) <= 120 {
                    self.thrash_reloads += 1;
                }
            }
            cell.state = CellState::Loading;
            loading_now += 1;
            self.loads_started += 1;
            result.to_load.push(s.coord);
        }
        // Cells that stopped being wanted leave the queue.
        for s in &scored {
            if !s.wanted {
                if let Some(cell) = self.cells.get_mut(&s.coord) {
                    if cell.state == CellState::Queued {
                        cell.state = CellState::Unloaded;
                    }
                }
            }
        }
        result.resident = self
            .cells
            .values()
            .filter(|c| c.state == CellState::Resident)
            .map(|c| c.coord)
            .collect();
        result.queued = self
            .cells
            .values()
            .filter(|c| c.state == CellState::Queued)
            .map(|c| c.coord)
            .collect();
        result.resident_bytes = self.resident_bytes();
        result.over_budget = result.resident_bytes > self.config.budget_bytes;
        result
    }

    /// Resident cells intersecting the frustum — the cell-level
    /// visibility (occlusion-first) pass renderers cull against.
    pub fn visible_cells(&self, frustum: &Frustum) -> Vec<CellCoord> {
        self.cells
            .values()
            .filter(|c| c.state == CellState::Resident)
            .filter(|c| frustum.intersects_aabb(&self.cell_bounds(c.coord, 64.0)))
            .map(|c| c.coord)
            .collect()
    }

    pub fn stats(&self) -> StreamingStats {
        let mut stats = StreamingStats {
            registered_cells: self.cells.len(),
            loads_started: self.loads_started,
            loads_completed: self.loads_completed,
            unloads_started: self.unloads_started,
            evictions: self.evictions,
            thrash_reloads: self.thrash_reloads,
            updates: self.tick,
            ..Default::default()
        };
        for cell in self.cells.values() {
            match cell.state {
                CellState::Resident => {
                    stats.resident_cells += 1;
                    stats.resident_bytes += cell.cost_at_lod(cell.lod);
                }
                CellState::Loading => stats.loading_cells += 1,
                CellState::Queued => stats.queued_cells += 1,
                _ => {}
            }
        }
        stats
    }
}

// ---------------------------------------------------------------- frustum / LOD

/// Six-plane view frustum. Plane: [nx, ny, nz, d], inside is
/// n·p + d >= 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frustum {
    pub planes: [[f32; 4]; 6],
}

impl Frustum {
    /// From a camera: position, forward (any length), world up,
    /// vertical FOV radians, aspect w/h, near/far distances.
    pub fn from_camera(
        position: Vec3,
        forward: Vec3,
        up: Vec3,
        fov_y: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Frustum {
        let f = v_norm(forward);
        let right = v_norm(v_cross(f, up));
        let true_up = v_cross(right, f);
        let tan_y = (fov_y * 0.5).tan();
        let tan_x = tan_y * aspect;
        let plane = |normal: Vec3, point: Vec3| -> [f32; 4] {
            let n = v_norm(normal);
            [n[0], n[1], n[2], -v_dot(n, point)]
        };
        // Side plane normals tilt from the view axes.
        let left_n = v_norm(v_add(v_scale(right, 1.0), v_scale(f, tan_x)));
        let right_n = v_norm(v_add(v_scale(right, -1.0), v_scale(f, tan_x)));
        let bottom_n = v_norm(v_add(v_scale(true_up, 1.0), v_scale(f, tan_y)));
        let top_n = v_norm(v_add(v_scale(true_up, -1.0), v_scale(f, tan_y)));
        Frustum {
            planes: [
                plane(f, v_add(position, v_scale(f, near))),
                plane(v_scale(f, -1.0), v_add(position, v_scale(f, far))),
                plane(left_n, position),
                plane(right_n, position),
                plane(bottom_n, position),
                plane(top_n, position),
            ],
        }
    }

    pub fn contains_point(&self, p: Vec3) -> bool {
        self.planes
            .iter()
            .all(|pl| pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3] >= 0.0)
    }

    /// P-vertex test: false only when the box is fully outside
    /// some plane (conservative — never culls visible geometry).
    pub fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        for pl in &self.planes {
            let p = [
                if pl[0] >= 0.0 {
                    aabb.max[0]
                } else {
                    aabb.min[0]
                },
                if pl[1] >= 0.0 {
                    aabb.max[1]
                } else {
                    aabb.min[1]
                },
                if pl[2] >= 0.0 {
                    aabb.max[2]
                } else {
                    aabb.min[2]
                },
            ];
            if pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3] < 0.0 {
                return false;
            }
        }
        true
    }

    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        self.planes
            .iter()
            .all(|pl| pl[0] * center[0] + pl[1] * center[1] + pl[2] * center[2] + pl[3] >= -radius)
    }
}

/// One cullable item (prop, building, actor).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CullItem {
    pub id: u32,
    pub center: Vec3,
    pub radius: f32,
}

/// Frustum-cull items; returns visible ids in input order.
pub fn cull_items(frustum: &Frustum, items: &[CullItem]) -> Vec<u32> {
    items
        .iter()
        .filter(|item| frustum.intersects_sphere(item.center, item.radius))
        .map(|item| item.id)
        .collect()
}

/// LOD for a distance: first threshold the distance is below,
/// else the coarsest level (thresholds.len()).
pub fn select_lod(lod_distances: &[f32], distance: f32) -> usize {
    for (i, threshold) in lod_distances.iter().enumerate() {
        if distance < *threshold {
            return i;
        }
    }
    lod_distances.len()
}

/// LOD with hysteresis: switching to a coarser LOD needs the
/// distance past threshold*(1+h), switching finer needs it
/// below threshold*(1-h) — no popping at the boundary.
pub fn select_lod_with_hysteresis(
    lod_distances: &[f32],
    current: usize,
    distance: f32,
    hysteresis: f32,
) -> usize {
    let raw = select_lod(lod_distances, distance);
    if raw == current {
        return current;
    }
    if raw > current {
        // Going coarser: must clear the current level's far edge.
        if current < lod_distances.len() && distance < lod_distances[current] * (1.0 + hysteresis) {
            return current;
        }
    } else {
        // Going finer: must come inside the finer level's edge.
        if raw < lod_distances.len() && distance > lod_distances[raw] * (1.0 - hysteresis) {
            return current;
        }
    }
    raw
}

// ---------------------------------------------------------------- instancing

/// One placed copy of a repeated model (streetlight, cone,
/// building facade...).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstancedProp {
    pub model: u32,
    pub lod: u8,
    pub position: Vec3,
    pub rotation_y: f32,
    pub scale: f32,
}

/// All copies of one (model, LOD): one instanced draw.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceBatch {
    pub model: u32,
    pub lod: u8,
    /// [x, y, z, rotation_y, scale] per instance.
    pub transforms: Vec<[f32; 5]>,
}

impl InstanceBatch {
    pub fn count(&self) -> usize {
        self.transforms.len()
    }
}

/// Group props into instanced batches, sorted by (model, LOD)
/// with input order preserved inside a batch (deterministic).
pub fn batch_instances(props: &[InstancedProp]) -> Vec<InstanceBatch> {
    let mut groups: BTreeMap<(u32, u8), Vec<[f32; 5]>> = BTreeMap::new();
    for prop in props {
        groups.entry((prop.model, prop.lod)).or_default().push([
            prop.position[0],
            prop.position[1],
            prop.position[2],
            prop.rotation_y,
            prop.scale,
        ]);
    }
    groups
        .into_iter()
        .map(|((model, lod), transforms)| InstanceBatch {
            model,
            lod,
            transforms,
        })
        .collect()
}

/// Draw calls saved by batching vs one draw per prop.
pub fn instancing_savings(props: &[InstancedProp], batches: &[InstanceBatch]) -> usize {
    props.len().saturating_sub(batches.len())
}

/// Keep only props inside the frustum and within `max_distance`
/// of the viewer, assigning each its distance LOD. The full
/// scale pipeline in one call: cull -> LOD -> batch.
pub fn visible_batches(
    props: &[InstancedProp],
    viewer: Vec3,
    frustum: &Frustum,
    lod_distances: &[f32],
    max_distance: f32,
) -> Vec<InstanceBatch> {
    let kept: Vec<InstancedProp> = props
        .iter()
        .filter_map(|prop| {
            let dist = v_len(v_sub(prop.position, viewer));
            if dist > max_distance {
                return None;
            }
            if !frustum.intersects_sphere(prop.position, prop.scale.max(1.0)) {
                return None;
            }
            let mut p = *prop;
            p.lod = select_lod(lod_distances, dist) as u8;
            Some(p)
        })
        .collect();
    batch_instances(&kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_world(config: StreamingConfig, range: i32, bytes: u64) -> StreamingWorld {
        let mut world = StreamingWorld::new(config);
        for x in -range..=range {
            for z in -range..=range {
                world.register(Cell::new(CellCoord { x, z }, bytes));
            }
        }
        world
    }
    fn test_config() -> StreamingConfig {
        StreamingConfig {
            cell_size: 64.0,
            budget_bytes: 100_000_000,
            max_resident_cells: 1000,
            load_radius: 128.0,
            unload_radius: 192.0,
            prefetch_time: 2.0,
            prefetch_radius: 64.0,
            max_concurrent_loads: 100,
            max_loads_per_update: 100,
            max_unloads_per_update: 100,
            auto_complete: true,
            lod_distances: vec![80.0, 160.0, 320.0],
            lod_hysteresis: 0.1,
        }
    }

    #[test]
    fn loads_near_cells_only_and_unloads_far() {
        let mut world = grid_world(test_config(), 10, 1000);
        let update = world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        // Resident after auto-complete on the NEXT update.
        let update2 = world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        assert!(!update.to_load.is_empty());
        assert!(
            update2.resident.len() >= 9,
            "near cells resident: {}",
            update2.resident.len()
        );
        assert!(
            update2
                .resident
                .iter()
                .all(|c| c.x.abs() <= 3 && c.z.abs() <= 3),
            "only near cells: {:?}",
            update2.resident
        );
        assert_eq!(
            world.stats().resident_bytes,
            update2.resident.len() as u64 * 1000
        );
        // Teleport far away: old cells unload, new ones load.
        let moved = world.update([32.0 + 64.0 * 8.0, 0.0, 32.0], [0.0; 3], None);
        assert!(!moved.to_unload.is_empty(), "far cells unload");
        assert!(!moved.to_load.is_empty(), "new cells load");
    }

    #[test]
    fn budget_is_a_hard_cap_with_deferral() {
        let mut config = test_config();
        config.budget_bytes = 10_000; // 10 cells of 1000
        config.load_radius = 1000.0;
        config.unload_radius = 1200.0;
        let mut world = grid_world(config, 5, 1000);
        for _ in 0..5 {
            let update = world.update([32.0, 0.0, 32.0], [0.0; 3], None);
            assert!(
                update.resident_bytes <= 10_000,
                "budget held: {}",
                update.resident_bytes
            );
            assert!(!update.over_budget);
        }
        let stats = world.stats();
        assert_eq!(stats.resident_cells, 10, "exactly budget-many cells");
        assert!(stats.queued_cells > 0, "the rest queue, not vanish");
        let update = world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        assert!(update.budget_deferred > 0, "deferral is reported");
    }

    #[test]
    fn cell_count_budget_also_caps() {
        let mut config = test_config();
        config.max_resident_cells = 5;
        config.load_radius = 1000.0;
        config.unload_radius = 1200.0;
        let mut world = grid_world(config, 5, 10);
        for _ in 0..4 {
            world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        }
        assert_eq!(world.stats().resident_cells, 5);
    }

    #[test]
    fn hysteresis_prevents_boundary_thrash() {
        let mut world = grid_world(test_config(), 10, 1000);
        // Settle east, where cell x=3 is inside load radius.
        for _ in 0..3 {
            world.update([100.0, 0.0, 32.0], [0.0; 3], None);
        }
        let resident_before = world.stats().resident_cells;
        // Oscillate west: cell x=3 leaves load radius (dist
        // 160 > 128) but stays inside unload radius (192), so
        // hysteresis must keep it resident with zero thrash.
        for i in 0..40 {
            let x = if i % 2 == 0 { 32.0 } else { 100.0 };
            world.update([x, 0.0, 32.0], [0.0; 3], None);
        }
        let stats = world.stats();
        assert_eq!(stats.thrash_reloads, 0, "no thrash: {stats:?}");
        assert!(stats.resident_cells >= resident_before);
    }

    #[test]
    fn velocity_prefetch_loads_ahead() {
        let mut world = grid_world(test_config(), 10, 1000);
        // Stationary: cell 4 east (256m+) is outside load radius.
        let still = world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        assert!(
            !still.to_load.contains(&CellCoord { x: 5, z: 0 }),
            "far cell not loaded when still"
        );
        // Driving east at 60 m/s: lookahead pulls eastern cells in.
        let mut world2 = grid_world(test_config(), 10, 1000);
        let driving = world2.update([32.0, 0.0, 32.0], [60.0, 0.0, 0.0], None);
        let eastmost = driving.to_load.iter().map(|c| c.x).max().unwrap();
        let westmost = driving.to_load.iter().map(|c| c.x).min().unwrap();
        assert!(eastmost > 2, "prefetch reaches east: {eastmost}");
        assert!(
            eastmost > -westmost,
            "asymmetric toward travel: e{eastmost} w{westmost}"
        );
        // Priority: nearest cell loads first.
        assert_eq!(driving.to_load[0], CellCoord { x: 0, z: 0 });
    }

    #[test]
    fn eviction_makes_room_under_budget() {
        let mut config = test_config();
        config.budget_bytes = 9_000; // 9 cells
        let mut world = grid_world(config, 10, 1000);
        for _ in 0..3 {
            world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        }
        assert_eq!(world.stats().resident_cells, 9);
        // Move east two cells: new wanted cells must evict the
        // far western residents, budget still held.
        for _ in 0..4 {
            let update = world.update([32.0 + 128.0, 0.0, 32.0], [0.0; 3], None);
            assert!(update.resident_bytes <= 9_000, "{}", update.resident_bytes);
        }
        let stats = world.stats();
        assert_eq!(stats.resident_cells, 9);
        assert!(
            stats.evictions > 0 || stats.unloads_started > 0,
            "{stats:?}"
        );
        // The viewer's own cell is resident.
        let own = world.coord_for_position([160.0, 0.0, 32.0]);
        assert_eq!(world.cell(own).unwrap().state, CellState::Resident);
    }

    #[test]
    fn pinned_cell_loads_over_budget_honestly() {
        let mut config = test_config();
        config.budget_bytes = 500; // less than one cell
        let mut world = StreamingWorld::new(config);
        world.register(Cell::new(CellCoord { x: 9, z: 9 }, 1000).pinned());
        world.register(Cell::new(CellCoord { x: 0, z: 0 }, 1000));
        let update = world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        assert!(
            update.to_load.contains(&CellCoord { x: 9, z: 9 }),
            "pinned loads"
        );
        assert!(
            !update.to_load.contains(&CellCoord { x: 0, z: 0 }),
            "unpinned deferred"
        );
        assert!(update.over_budget, "over-budget is reported, not hidden");
    }

    #[test]
    fn async_load_lifecycle() {
        let mut config = test_config();
        config.auto_complete = false;
        config.max_concurrent_loads = 2;
        config.max_loads_per_update = 2;
        let mut world = grid_world(config, 3, 100);
        let first = world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        assert_eq!(first.to_load.len(), 2, "concurrency cap");
        assert_eq!(world.stats().loading_cells, 2);
        assert_eq!(world.stats().resident_cells, 0, "not resident until marked");
        // Completing one frees a slot for the next update.
        world.mark_loaded(first.to_load[0]);
        assert_eq!(world.stats().resident_cells, 1);
        let second = world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        assert_eq!(second.to_load.len(), 1, "one slot freed");
    }

    #[test]
    fn frustum_culling_counts() {
        // Camera at origin looking down -Z, 90 degree FOV.
        let frustum = Frustum::from_camera(
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            std::f32::consts::FRAC_PI_2,
            1.0,
            0.1,
            500.0,
        );
        assert!(frustum.contains_point([0.0, 1.0, -50.0]));
        assert!(!frustum.contains_point([0.0, 1.0, 50.0]), "behind camera");
        assert!(
            !frustum.contains_point([100.0, 1.0, -10.0]),
            "off to the side"
        );
        let items: Vec<CullItem> = (0..10)
            .map(|i| CullItem {
                id: i,
                center: [0.0, 1.0, -10.0 - i as f32 * 10.0],
                radius: 1.0,
            })
            .chain((10..20).map(|i| CullItem {
                id: i,
                center: [0.0, 1.0, 10.0 + i as f32 * 10.0],
                radius: 1.0,
            }))
            .collect();
        let visible = cull_items(&frustum, &items);
        assert_eq!(visible.len(), 10, "front half visible: {visible:?}");
        // AABB straddling the near plane still intersects.
        assert!(frustum.intersects_aabb(&Aabb::new([0.0, 1.0, -1.0], [5.0, 5.0, 5.0])));
        assert!(!frustum.intersects_aabb(&Aabb::new([0.0, 1.0, 100.0], [5.0, 5.0, 5.0])));
    }

    #[test]
    fn visible_cells_are_resident_and_in_frustum() {
        let mut world = grid_world(test_config(), 6, 100);
        for _ in 0..3 {
            world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        }
        let frustum = Frustum::from_camera(
            [32.0, 10.0, 32.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            std::f32::consts::FRAC_PI_3,
            1.5,
            0.1,
            1000.0,
        );
        let visible = world.visible_cells(&frustum);
        let resident = world.stats().resident_cells;
        assert!(!visible.is_empty());
        assert!(
            visible.len() < resident,
            "culled some: {} of {resident}",
            visible.len()
        );
        assert!(
            visible.iter().all(|c| c.z <= 1),
            "only north cells: {visible:?}"
        );
    }

    #[test]
    fn lod_selection_and_hysteresis() {
        let thresholds = [80.0, 160.0, 320.0];
        assert_eq!(select_lod(&thresholds, 10.0), 0);
        assert_eq!(select_lod(&thresholds, 100.0), 1);
        assert_eq!(select_lod(&thresholds, 200.0), 2);
        assert_eq!(select_lod(&thresholds, 900.0), 3);
        // At 84m raw LOD is 1, but hysteresis keeps LOD 0 until 88.
        assert_eq!(select_lod_with_hysteresis(&thresholds, 0, 84.0, 0.1), 0);
        assert_eq!(select_lod_with_hysteresis(&thresholds, 0, 90.0, 0.1), 1);
        // Coming back: LOD 1 holds until inside 72.
        assert_eq!(select_lod_with_hysteresis(&thresholds, 1, 76.0, 0.1), 1);
        assert_eq!(select_lod_with_hysteresis(&thresholds, 1, 70.0, 0.1), 0);
    }

    #[test]
    fn instancing_batches_group_and_cull() {
        let mut props = Vec::new();
        for i in 0..50 {
            props.push(InstancedProp {
                model: 7, // streetlight
                lod: 0,
                position: [i as f32 * 2.0 - 50.0, 0.0, -30.0],
                rotation_y: 0.0,
                scale: 1.0,
            });
        }
        for i in 0..20 {
            props.push(InstancedProp {
                model: 9, // cone
                lod: 0,
                position: [i as f32 - 10.0, 0.0, -20.0],
                rotation_y: 0.5,
                scale: 1.0,
            });
        }
        let batches = batch_instances(&props);
        assert_eq!(batches.len(), 2, "one draw per model");
        assert_eq!(batches[0].count(), 50);
        assert_eq!(instancing_savings(&props, &batches), 68);
        // Full pipeline: cull behind-camera + far, assign LODs.
        let frustum = Frustum::from_camera(
            [0.0, 2.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            std::f32::consts::FRAC_PI_2,
            1.5,
            0.1,
            500.0,
        );
        let visible = visible_batches(&props, [0.0, 0.0, 0.0], &frustum, &[25.0, 60.0], 200.0);
        let total: usize = visible.iter().map(|b| b.count()).sum();
        assert!(total > 0 && total <= 70);
        assert!(visible.iter().all(|b| b.lod <= 2));
        // Behind-camera props are culled entirely.
        let behind = vec![InstancedProp {
            model: 7,
            lod: 0,
            position: [0.0, 0.0, 50.0],
            rotation_y: 0.0,
            scale: 1.0,
        }];
        assert!(visible_batches(&behind, [0.0; 3], &frustum, &[25.0], 200.0).is_empty());
    }

    #[test]
    fn lod_bytes_drive_budget_cost() {
        let mut config = test_config();
        config.lod_distances = vec![10.0]; // viewer cell LOD0, rest LOD1
        let mut world = StreamingWorld::new(config);
        world.register(Cell::new(CellCoord { x: 0, z: 0 }, 4000).with_lod_bytes(vec![4000, 1000]));
        world.register(Cell::new(CellCoord { x: 2, z: 0 }, 4000).with_lod_bytes(vec![4000, 1000]));
        for _ in 0..3 {
            world.update([32.0, 0.0, 32.0], [0.0; 3], None);
        }
        // Near cell at LOD0 (4000) + far cell at LOD1 (1000).
        assert_eq!(world.stats().resident_bytes, 5000);
    }

    #[test]
    fn coord_and_bounds_math() {
        let world = StreamingWorld::new(test_config());
        assert_eq!(
            world.coord_for_position([0.0, 0.0, 0.0]),
            CellCoord { x: 0, z: 0 }
        );
        assert_eq!(
            world.coord_for_position([-1.0, 0.0, 65.0]),
            CellCoord { x: -1, z: 1 }
        );
        let bounds = world.cell_bounds(CellCoord { x: 1, z: -1 }, 30.0);
        assert_eq!(bounds.min, [64.0, 0.0, -64.0]);
        assert_eq!(bounds.max, [128.0, 30.0, 0.0]);
    }
}
