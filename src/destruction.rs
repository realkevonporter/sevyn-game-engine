//! Pre-fractured destruction: bonded chunk graph, impulse
//! bond-breaking, debris lifecycle, persistence
//! (track B, 2026-12-27).
//!
//! Merges the two draft sources:
//! - the gameplay draft (`gameplay-tools-net/src/
//!   destruction.rs`): a chunk is supported iff a path
//!   through intact chunks reaches an anchored chunk
//!   (foundation / unbreakable frame); unsupported chunks
//!   detach as connected clusters; a debris budget demotes
//!   overflow to sleeping rubble instead of dropping it.
//! - the replacement crate (`sevyn-physics-animation`):
//!   bonds between fracture cells carry a strength in
//!   joules; impact energy propagates cell-to-cell through
//!   bonds with per-hop attenuation and breaks bonds it
//!   overwhelms; fragments are connected components with
//!   mass / velocity / kinetic energy for debris spawning.
//!
//! On top: chunks have a lifecycle (intact -> detached ->
//! active debris -> sleeping debris -> destroyed), debris
//! bodies integrate under gravity with ground bounce /
//! friction and sleep, admitted clusters export as
//! `rigid::BodyDesc` boxes for the full solver, and the
//! whole graph state serializes to a compact versioned
//! binary blob (`serialize_state` / `restore_state`) so a
//! half-collapsed building survives save/load exactly.
//!
//! Fracture *generation* (Voronoi clipping in cook) is not
//! here; `seeded_box` and `grid` build deterministic
//! pre-fractured bodies for authoring/tests, and hosts can
//! add their own chunks + bonds directly.
//!
//! Honest limits: debris bodies are point masses with box
//! extents (no debris-vs-debris collision; export to
//! `rigid.rs` for that), bond breaking is energy-threshold
//! based rather than a stress solve, and support is graph
//! reachability, not load-path analysis — a cantilever held
//! by one weak bond stays up until that bond breaks.

use crate::math3::{clamp01, Vec3};
use crate::rigid::{BodyDesc, Shape};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub type ChunkId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkState {
    /// Part of the structure.
    Intact,
    /// Detached as part of a cluster, not yet admitted as debris.
    Detached,
    /// Live debris body (simulated here or by the rigid solver).
    DebrisActive,
    /// Debris at rest / demoted by budget: static rubble.
    DebrisSleeping,
    /// Removed outright (explosion core, cleaned up).
    Destroyed,
}

#[derive(Clone, Debug)]
pub struct Chunk {
    pub id: ChunkId,
    pub position: Vec3,
    pub half_extents: Vec3,
    pub mass: f32,
    /// Anchored chunks (foundation, bedrock, unbreakable
    /// frame) never detach and cannot be destroyed by damage.
    pub anchored: bool,
    /// Damage (joules-equivalent) needed to destroy this
    /// chunk. `f32::INFINITY` = unbreakable.
    pub strength: f32,
    pub damage: f32,
    pub state: ChunkState,
}

impl Chunk {
    pub fn new(id: ChunkId, position: Vec3, half_extents: Vec3, mass: f32) -> Self {
        Self {
            id,
            position,
            half_extents,
            mass: mass.max(0.01),
            anchored: false,
            strength: 500.0,
            damage: 0.0,
            state: ChunkState::Intact,
        }
    }
    pub fn anchored(mut self) -> Self {
        self.anchored = true;
        self
    }
    pub fn with_strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }
    pub fn intact(&self) -> bool {
        self.state == ChunkState::Intact
    }
}

/// A bond between two chunks. Breaks when impact energy
/// arriving through it (plus accumulated `damage`) exceeds
/// `strength_j`.
#[derive(Clone, Copy, Debug)]
pub struct Bond {
    pub a: ChunkId,
    pub b: ChunkId,
    pub strength_j: f32,
    pub damage_j: f32,
    pub broken: bool,
}

/// A detached connected component, ready to become one
/// debris body.
#[derive(Clone, Debug, PartialEq)]
pub struct Cluster {
    pub chunks: Vec<ChunkId>,
    pub total_mass: f32,
    pub centroid: Vec3,
    /// Half extents of the cluster's bounding box.
    pub half_extents: Vec3,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub kinetic_energy_j: f32,
}

/// Live debris body owned by the graph (point-mass
/// integration; see module limits).
#[derive(Clone, Debug)]
pub struct DebrisBody {
    pub cluster: Cluster,
    pub position: Vec3,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub sleeping: bool,
    pub age: f32,
    still_time: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ImpactReport {
    pub broken_bonds: usize,
    pub broken_chunks: Vec<ChunkId>,
    pub detached: Vec<Cluster>,
    /// Energy that reached the structure (after falloff).
    pub energy_delivered_j: f32,
}

/// Caps live debris bodies + mass. Clusters that do not fit
/// become sleeping rubble — the caller is told exactly
/// which, so nothing vanishes silently.
#[derive(Clone, Copy, Debug)]
pub struct DebrisBudget {
    pub max_bodies: usize,
    pub max_mass: f32,
    pub active_bodies: usize,
    pub active_mass: f32,
}

impl DebrisBudget {
    pub fn new(max_bodies: usize, max_mass: f32) -> Self {
        Self {
            max_bodies,
            max_mass,
            active_bodies: 0,
            active_mass: 0.0,
        }
    }
    pub fn remaining_bodies(&self) -> usize {
        self.max_bodies.saturating_sub(self.active_bodies)
    }
    /// Admit clusters (already heaviest-first) until the
    /// budget fills. Returns (admitted, demoted to rubble).
    pub fn admit(&mut self, clusters: Vec<Cluster>) -> (Vec<Cluster>, Vec<Cluster>) {
        let mut admitted = Vec::new();
        let mut demoted = Vec::new();
        for cluster in clusters {
            if self.active_bodies < self.max_bodies
                && self.active_mass + cluster.total_mass <= self.max_mass
            {
                self.active_bodies += 1;
                self.active_mass += cluster.total_mass;
                admitted.push(cluster);
            } else {
                demoted.push(cluster);
            }
        }
        (admitted, demoted)
    }
    /// A debris body slept / was cleaned up: return its budget.
    pub fn release(&mut self, mass: f32) {
        self.active_bodies = self.active_bodies.saturating_sub(1);
        self.active_mass = (self.active_mass - mass).max(0.0);
    }
}

// ---------------------------------------------------------------- knobs / cost

/// Per-tier budget (tier numbering as in
/// `temporal::assign_tier`: 0 weakest, 2 full). Lower tiers
/// keep fewer debris bodies live (overflow sleeps as
/// rubble) and propagate impact energy fewer hops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestructionKnobs {
    pub max_active_debris: usize,
    pub max_propagation_hops: usize,
}

pub fn knobs_for_tier(tier: u8) -> DestructionKnobs {
    match tier {
        0 => DestructionKnobs {
            max_active_debris: 16,
            max_propagation_hops: 4,
        },
        1 => DestructionKnobs {
            max_active_debris: 64,
            max_propagation_hops: 8,
        },
        _ => DestructionKnobs {
            max_active_debris: 256,
            max_propagation_hops: 64,
        },
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DestructionCost {
    pub impacts: u64,
    pub bonds_tested: u64,
    pub bonds_broken: u64,
    pub chunks_broken: u64,
    pub clusters_detached: u64,
    pub propagation_passes: u64,
    pub debris_steps: u64,
    pub debris_demoted: u64,
}

// ---------------------------------------------------------------- graph

#[derive(Clone, Debug)]
pub struct DestructionGraph {
    chunks: BTreeMap<ChunkId, Chunk>,
    bonds: Vec<Bond>,
    pub debris: Vec<DebrisBody>,
    pub budget: DebrisBudget,
    pub knobs: DestructionKnobs,
    pub cost: DestructionCost,
    /// Debris sleep tuning: speed below which a body counts
    /// as still, and seconds still before it sleeps.
    pub sleep_speed: f32,
    pub sleep_time: f32,
    pub restitution: f32,
    pub ground_friction: f32,
}

impl Default for DestructionGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl DestructionGraph {
    pub fn new() -> Self {
        Self {
            chunks: BTreeMap::new(),
            bonds: Vec::new(),
            debris: Vec::new(),
            budget: DebrisBudget::new(knobs_for_tier(2).max_active_debris, f32::INFINITY),
            knobs: knobs_for_tier(2),
            cost: DestructionCost::default(),
            sleep_speed: 0.15,
            sleep_time: 0.5,
            restitution: 0.25,
            ground_friction: 0.6,
        }
    }

    pub fn set_tier(&mut self, tier: u8) {
        self.knobs = knobs_for_tier(tier);
        self.budget.max_bodies = self.knobs.max_active_debris;
    }

    pub fn add_chunk(&mut self, chunk: Chunk) {
        self.chunks.insert(chunk.id, chunk);
    }
    /// Bond two chunks. Duplicate / self bonds are ignored.
    pub fn connect(&mut self, a: ChunkId, b: ChunkId, strength_j: f32) {
        if a == b
            || self
                .bonds
                .iter()
                .any(|bond| (bond.a == a && bond.b == b) || (bond.a == b && bond.b == a))
        {
            return;
        }
        self.bonds.push(Bond {
            a,
            b,
            strength_j: strength_j.max(0.0),
            damage_j: 0.0,
            broken: false,
        });
    }
    pub fn chunk(&self, id: ChunkId) -> Option<&Chunk> {
        self.chunks.get(&id)
    }
    pub fn chunks(&self) -> impl Iterator<Item = &Chunk> {
        self.chunks.values()
    }
    pub fn bonds(&self) -> &[Bond] {
        &self.bonds
    }
    pub fn intact_count(&self) -> usize {
        self.chunks.values().filter(|c| c.intact()).count()
    }
    pub fn broken_bond_count(&self) -> usize {
        self.bonds.iter().filter(|b| b.broken).count()
    }
    pub fn active_debris_count(&self) -> usize {
        self.debris.iter().filter(|d| !d.sleeping).count()
    }

    /// Grid of pre-fractured cells (wall / panel / block)
    /// bonded to face neighbours. Bottom row anchored when
    /// `anchor_bottom` (a wall standing on its foundation).
    pub fn grid(
        nx: usize,
        ny: usize,
        nz: usize,
        spacing: f32,
        origin: Vec3,
        density: f32,
        bond_strength_j: f32,
        anchor_bottom: bool,
    ) -> Self {
        let mut graph = Self::new();
        let idx = |x: usize, y: usize, z: usize| ((z * ny + y) * nx + x) as ChunkId;
        let mass = density * spacing.powi(3);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let mut chunk = Chunk::new(
                        idx(x, y, z),
                        origin
                            + Vec3::new(
                                (x as f32 + 0.5) * spacing,
                                (y as f32 + 0.5) * spacing,
                                (z as f32 + 0.5) * spacing,
                            ),
                        Vec3::splat(spacing * 0.5),
                        mass,
                    );
                    if anchor_bottom && y == 0 {
                        chunk.anchored = true;
                    }
                    graph.add_chunk(chunk);
                }
            }
        }
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if x + 1 < nx {
                        graph.connect(idx(x, y, z), idx(x + 1, y, z), bond_strength_j);
                    }
                    if y + 1 < ny {
                        graph.connect(idx(x, y, z), idx(x, y + 1, z), bond_strength_j);
                    }
                    if z + 1 < nz {
                        graph.connect(idx(x, y, z), idx(x, y, z + 1), bond_strength_j);
                    }
                }
            }
        }
        graph
    }

    /// Deterministic seeded fracture of a box: LCG seed
    /// points (Voronoi-cell centres, as in the replacement
    /// crate), each bonded to its `neighbours` nearest cells.
    /// Chunks touching the box floor are anchored.
    pub fn seeded_box(
        seed: u64,
        cell_count: usize,
        box_min: Vec3,
        box_size: Vec3,
        neighbours: usize,
        density: f32,
        bond_strength_j: f32,
    ) -> Self {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut rand = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32) / (1u64 << 31) as f32
        };
        let centres: Vec<Vec3> = (0..cell_count)
            .map(|_| {
                Vec3::new(
                    box_min.x + rand() * box_size.x,
                    box_min.y + rand() * box_size.y,
                    box_min.z + rand() * box_size.z,
                )
            })
            .collect();
        let volume = (box_size.x * box_size.y * box_size.z).max(1e-6);
        let mass = density * volume / cell_count.max(1) as f32;
        let half = Vec3::splat((volume / cell_count.max(1) as f32).cbrt() * 0.5);
        let mut graph = Self::new();
        for (i, centre) in centres.iter().enumerate() {
            let mut chunk = Chunk::new(i as ChunkId, *centre, half, mass);
            if centre.y - box_min.y < half.y * 1.5 {
                chunk.anchored = true;
            }
            graph.add_chunk(chunk);
        }
        for i in 0..cell_count {
            let mut dists: Vec<(f32, usize)> = (0..cell_count)
                .filter(|&j| j != i)
                .map(|j| (centres[i].distance(centres[j]), j))
                .collect();
            dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for &(_, j) in dists.iter().take(neighbours) {
                if i < j {
                    graph.connect(i as ChunkId, j as ChunkId, bond_strength_j);
                }
            }
        }
        graph
    }

    fn adjacency(&self) -> BTreeMap<ChunkId, Vec<ChunkId>> {
        let mut adj: BTreeMap<ChunkId, Vec<ChunkId>> = BTreeMap::new();
        for bond in &self.bonds {
            if bond.broken {
                continue;
            }
            adj.entry(bond.a).or_default().push(bond.b);
            adj.entry(bond.b).or_default().push(bond.a);
        }
        adj
    }

    /// Intact chunks reachable from any intact anchored
    /// chunk through intact chunks and unbroken bonds.
    pub fn supported(&self) -> BTreeSet<ChunkId> {
        let adj = self.adjacency();
        let mut seen = BTreeSet::new();
        let mut queue = VecDeque::new();
        for c in self.chunks.values() {
            if c.intact() && c.anchored {
                seen.insert(c.id);
                queue.push_back(c.id);
            }
        }
        while let Some(id) = queue.pop_front() {
            if let Some(neighbours) = adj.get(&id) {
                for &n in neighbours {
                    if self.chunks.get(&n).map_or(false, |c| c.intact()) && seen.insert(n) {
                        queue.push_back(n);
                    }
                }
            }
        }
        seen
    }

    fn make_cluster(&self, ids: Vec<ChunkId>, velocity: Vec3, angular: Vec3) -> Cluster {
        let total_mass: f32 = ids
            .iter()
            .filter_map(|id| self.chunks.get(id))
            .map(|c| c.mass)
            .sum();
        let centroid = if total_mass > 0.0 {
            ids.iter()
                .filter_map(|id| self.chunks.get(id))
                .fold(Vec3::ZERO, |acc, c| acc + c.position * c.mass)
                * (1.0 / total_mass)
        } else {
            Vec3::ZERO
        };
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for id in &ids {
            if let Some(c) = self.chunks.get(id) {
                lo = lo.component_min(c.position - c.half_extents);
                hi = hi.component_max(c.position + c.half_extents);
            }
        }
        let half_extents = if ids.is_empty() {
            Vec3::ZERO
        } else {
            (hi - lo) * 0.5
        };
        Cluster {
            chunks: ids,
            total_mass,
            centroid,
            half_extents,
            velocity,
            angular_velocity: angular,
            kinetic_energy_j: 0.5 * total_mass * velocity.length_sq(),
        }
    }

    /// Connected components of intact-but-unsupported
    /// chunks, heaviest first (budget admission prioritises
    /// what the player sees). Pure query; `take_detached`
    /// is the mutating version used internally.
    pub fn detached_clusters(&self) -> Vec<Cluster> {
        self.detached_clusters_with_velocity(Vec3::ZERO, Vec3::ZERO)
    }

    fn detached_clusters_with_velocity(&self, velocity: Vec3, angular: Vec3) -> Vec<Cluster> {
        let supported = self.supported();
        let adj = self.adjacency();
        let mut remaining: BTreeSet<ChunkId> = self
            .chunks
            .values()
            .filter(|c| c.intact() && !supported.contains(&c.id))
            .map(|c| c.id)
            .collect();
        let mut clusters = Vec::new();
        while let Some(&start) = remaining.iter().next() {
            let mut component = Vec::new();
            let mut queue = VecDeque::from([start]);
            remaining.remove(&start);
            while let Some(id) = queue.pop_front() {
                component.push(id);
                if let Some(neighbours) = adj.get(&id) {
                    for &n in neighbours {
                        if remaining.remove(&n) {
                            queue.push_back(n);
                        }
                    }
                }
            }
            component.sort_unstable();
            clusters.push(self.make_cluster(component, velocity, angular));
        }
        clusters.sort_by(|a, b| {
            b.total_mass
                .partial_cmp(&a.total_mass)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        clusters
    }

    /// Detach every unsupported cluster: chunks leave the
    /// structure (state Detached) and clusters are returned
    /// for debris admission.
    fn take_detached(&mut self, velocity: Vec3, angular: Vec3) -> Vec<Cluster> {
        let clusters = self.detached_clusters_with_velocity(velocity, angular);
        for cluster in &clusters {
            for id in &cluster.chunks {
                if let Some(c) = self.chunks.get_mut(id) {
                    c.state = ChunkState::Detached;
                }
            }
        }
        self.cost.clusters_detached += clusters.len() as u64;
        clusters
    }

    /// Remove chunks outright (explosion core, vehicle
    /// ploughing through). Anchored chunks refuse. Returns
    /// clusters that consequently lose support.
    pub fn remove_chunks(&mut self, ids: &[ChunkId]) -> Vec<Cluster> {
        for id in ids {
            if let Some(c) = self.chunks.get_mut(id) {
                if !c.anchored && c.intact() {
                    c.state = ChunkState::Destroyed;
                    self.cost.chunks_broken += 1;
                }
            }
        }
        self.take_detached(Vec3::ZERO, Vec3::ZERO)
    }

    /// Apply damage to one chunk; if it breaks, support is
    /// recomputed and newly unsupported clusters detach.
    /// Returns (broke, detached).
    pub fn apply_damage(&mut self, id: ChunkId, amount: f32) -> (bool, Vec<Cluster>) {
        let broke = match self.chunks.get_mut(&id) {
            Some(c) if c.intact() && !c.anchored => {
                c.damage += amount.max(0.0);
                if c.damage >= c.strength {
                    c.state = ChunkState::Destroyed;
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        if broke {
            self.cost.chunks_broken += 1;
            (true, self.take_detached(Vec3::ZERO, Vec3::ZERO))
        } else {
            (false, Vec::new())
        }
    }

    /// Impact: an impulse delivered at `point` within
    /// `radius`. Energy `|J|^2 / (2 * m_struck)` is injected
    /// into chunks in radius (linear falloff), propagates
    /// through unbroken bonds attenuating by
    /// `attenuation_per_hop` each hop (bounded by the tier
    /// hop cap), and breaks bonds whose strength the
    /// arriving energy overwhelms. Chunks also accumulate
    /// damage from the energy that reaches them. Detached
    /// clusters leave with velocity along the impulse,
    /// scaled by cluster mass.
    pub fn apply_impulse_at(
        &mut self,
        point: Vec3,
        impulse: Vec3,
        radius: f32,
        attenuation_per_hop: f32,
    ) -> ImpactReport {
        self.cost.impacts += 1;
        let mut report = ImpactReport::default();
        let intact_ids: Vec<ChunkId> = self
            .chunks
            .values()
            .filter(|c| c.intact())
            .map(|c| c.id)
            .collect();
        if intact_ids.is_empty() {
            return report;
        }
        // Struck mass: chunks inside the radius (nearest if none).
        let radius = radius.max(0.01);
        let mut struck: Vec<(ChunkId, f32)> = intact_ids
            .iter()
            .filter_map(|id| {
                let c = &self.chunks[id];
                let d = c.position.distance(point);
                if d <= radius {
                    Some((*id, 1.0 - d / radius))
                } else {
                    None
                }
            })
            .collect();
        if struck.is_empty() {
            let nearest = intact_ids
                .iter()
                .min_by(|a, b| {
                    self.chunks[a]
                        .position
                        .distance(point)
                        .partial_cmp(&self.chunks[b].position.distance(point))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .copied()
                .unwrap();
            struck.push((nearest, 1.0));
        }
        let struck_mass: f32 = struck.iter().map(|(id, _)| self.chunks[id].mass).sum();
        let energy = impulse.length_sq() / (2.0 * struck_mass.max(0.01));
        report.energy_delivered_j = energy;

        // Inject + propagate (bounded relaxation, deterministic
        // bond order; hop cap from the tier knobs).
        let mut cell_energy: BTreeMap<ChunkId, f32> = BTreeMap::new();
        for (id, falloff) in &struck {
            let e = energy * (0.25 + 0.75 * falloff);
            let entry = cell_energy.entry(*id).or_insert(0.0);
            *entry = entry.max(e);
        }
        let attenuation = clamp01(attenuation_per_hop);
        for _ in 0..self.knobs.max_propagation_hops {
            self.cost.propagation_passes += 1;
            let mut changed = false;
            for bond in &self.bonds {
                if bond.broken {
                    continue;
                }
                self.cost.bonds_tested += 1;
                for (from, to) in [(bond.a, bond.b), (bond.b, bond.a)] {
                    let arriving = cell_energy.get(&from).copied().unwrap_or(0.0) * attenuation;
                    let entry = cell_energy.entry(to).or_insert(0.0);
                    if arriving > *entry {
                        *entry = arriving;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Break bonds the energy overwhelms; damage chunks.
        for bond in &mut self.bonds {
            if bond.broken {
                continue;
            }
            let arriving = cell_energy
                .get(&bond.a)
                .copied()
                .unwrap_or(0.0)
                .min(cell_energy.get(&bond.b).copied().unwrap_or(0.0));
            if arriving > 0.0 {
                bond.damage_j += arriving;
                if bond.damage_j > bond.strength_j {
                    bond.broken = true;
                    report.broken_bonds += 1;
                }
            }
        }
        self.cost.bonds_broken += report.broken_bonds as u64;
        for (id, e) in &cell_energy {
            if let Some(c) = self.chunks.get_mut(id) {
                if c.intact() && !c.anchored {
                    // Most impact energy goes into bonds and
                    // debris kinetic energy; only a small
                    // fraction damages chunk material itself,
                    // so cores pulverize but walls detach.
                    c.damage += e * 0.005;
                    if c.damage >= c.strength {
                        c.state = ChunkState::Destroyed;
                        report.broken_chunks.push(*id);
                    }
                }
            }
        }
        self.cost.chunks_broken += report.broken_chunks.len() as u64;

        // Detached clusters fly along the impulse; heavier
        // clusters get proportionally less velocity. The
        // per-cluster velocity is set after detachment since
        // it depends on cluster mass.
        let mut clusters = self.take_detached(Vec3::ZERO, Vec3::ZERO);
        for cluster in &mut clusters {
            cluster.velocity = impulse * (1.0 / cluster.total_mass.max(0.01));
            // Tumble from the offset between impact and centroid.
            let offset = cluster.centroid - point;
            let inertia = (0.4 * cluster.total_mass * cluster.half_extents.length_sq()).max(1e-3);
            cluster.angular_velocity = offset.cross(impulse) * (1.0 / inertia);
            cluster.kinetic_energy_j = 0.5 * cluster.total_mass * cluster.velocity.length_sq();
        }
        report.detached = clusters;
        report
    }

    /// Blast convenience: radial impulse from an explosion
    /// centre. `energy_j` is converted to an equivalent
    /// impulse against the struck mass inside `radius`.
    pub fn apply_blast(&mut self, centre: Vec3, energy_j: f32, radius: f32) -> ImpactReport {
        // Direction is per-cluster (away from centre) via the
        // tumble/velocity of apply_impulse_at with a nominal
        // upward-outward impulse; magnitude from energy.
        let struck_mass: f32 = self
            .chunks
            .values()
            .filter(|c| c.intact() && c.position.distance(centre) <= radius)
            .map(|c| c.mass)
            .sum();
        let impulse_mag = (2.0 * energy_j.max(0.0) * struck_mass.max(0.01)).sqrt();
        let mut report =
            self.apply_impulse_at(centre, Vec3::new(0.0, impulse_mag, 0.0), radius, 0.65);
        for cluster in &mut report.detached {
            let dir = (cluster.centroid - centre).normalized();
            let dir = if dir.length_sq() < 0.5 { Vec3::UP } else { dir };
            let speed = cluster.velocity.length();
            cluster.velocity = dir * speed;
        }
        report
    }

    // ------------------------------------------------------------ debris

    /// Admit detached clusters as debris under the budget +
    /// tier cap. Admitted clusters become live `DebrisBody`s;
    /// demoted clusters become sleeping rubble bodies (still
    /// tracked, still rendered, never silently dropped).
    /// Returns (admitted, demoted) counts.
    pub fn spawn_debris(&mut self, clusters: Vec<Cluster>) -> (usize, usize) {
        let (admitted, demoted) = self.budget.admit(clusters);
        let (na, nd) = (admitted.len(), demoted.len());
        for cluster in admitted {
            for id in &cluster.chunks {
                if let Some(c) = self.chunks.get_mut(id) {
                    c.state = ChunkState::DebrisActive;
                }
            }
            self.debris.push(DebrisBody {
                position: cluster.centroid,
                velocity: cluster.velocity,
                angular_velocity: cluster.angular_velocity,
                cluster,
                sleeping: false,
                age: 0.0,
                still_time: 0.0,
            });
        }
        for cluster in demoted {
            self.cost.debris_demoted += 1;
            for id in &cluster.chunks {
                if let Some(c) = self.chunks.get_mut(id) {
                    c.state = ChunkState::DebrisSleeping;
                }
            }
            self.debris.push(DebrisBody {
                position: cluster.centroid,
                velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
                cluster,
                sleeping: true,
                age: 0.0,
                still_time: 0.0,
            });
        }
        (na, nd)
    }

    /// Integrate live debris: gravity, ground-plane bounce
    /// with restitution + friction, sleep when still.
    /// Sleeping bodies cost nothing. Returns bodies that
    /// fell asleep this step (budget returned for each).
    pub fn step_debris(&mut self, dt: f32, gravity: Vec3, ground_y: f32) -> usize {
        let dt = dt.max(0.0);
        self.cost.debris_steps += 1;
        let mut slept = 0;
        let mut released_mass = Vec::new();
        for body in &mut self.debris {
            if body.sleeping {
                continue;
            }
            body.age += dt;
            body.velocity = body.velocity + gravity * dt;
            body.position = body.position + body.velocity * dt;
            let floor = ground_y + body.cluster.half_extents.y;
            if body.position.y < floor {
                body.position.y = floor;
                if body.velocity.y < 0.0 {
                    body.velocity.y = -body.velocity.y * self.restitution;
                    if body.velocity.y.abs() < 0.2 {
                        body.velocity.y = 0.0;
                    }
                }
                let keep = 1.0 - clamp01(self.ground_friction);
                body.velocity.x *= keep;
                body.velocity.z *= keep;
                body.angular_velocity = body.angular_velocity * keep;
            }
            if body.velocity.length() < self.sleep_speed && body.position.y <= floor + 0.01 {
                body.still_time += dt;
                if body.still_time >= self.sleep_time {
                    body.sleeping = true;
                    body.velocity = Vec3::ZERO;
                    body.angular_velocity = Vec3::ZERO;
                    slept += 1;
                    released_mass.push(body.cluster.total_mass);
                    for id in &body.cluster.chunks {
                        if let Some(c) = self.chunks.get_mut(id) {
                            c.state = ChunkState::DebrisSleeping;
                        }
                    }
                }
            } else {
                body.still_time = 0.0;
            }
        }
        for mass in released_mass {
            self.budget.release(mass);
        }
        slept
    }

    /// Wake sleeping debris near a point (a later collapse
    /// landing on rubble, a nearby blast). Returns woken
    /// count; woken bodies re-enter the budget if it allows,
    /// otherwise they stay asleep (declared, not dropped).
    pub fn wake_debris_near(&mut self, point: Vec3, radius: f32, impulse: Vec3) -> usize {
        let mut woken = 0;
        for i in 0..self.debris.len() {
            if !self.debris[i].sleeping || self.debris[i].position.distance(point) > radius {
                continue;
            }
            if self.budget.remaining_bodies() == 0 {
                break;
            }
            self.budget.active_bodies += 1;
            self.budget.active_mass += self.debris[i].cluster.total_mass;
            let body = &mut self.debris[i];
            body.sleeping = false;
            body.still_time = 0.0;
            body.velocity = body.velocity + impulse * (1.0 / body.cluster.total_mass.max(0.01));
            for id in &body.cluster.chunks.clone() {
                if let Some(c) = self.chunks.get_mut(id) {
                    c.state = ChunkState::DebrisActive;
                }
            }
            woken += 1;
        }
        woken
    }

    /// Rigid-solver descriptors for the live debris bodies
    /// (box per cluster). Host spawns these instead of (or
    /// in addition to) `step_debris` point-mass integration.
    pub fn debris_body_descs(&self) -> Vec<BodyDesc> {
        self.debris
            .iter()
            .filter(|d| !d.sleeping)
            .map(|d| {
                let mut desc = BodyDesc::dynamic(
                    Shape::box_half(d.cluster.half_extents.to_array()),
                    d.position.to_array(),
                )
                .with_mass(d.cluster.total_mass)
                .with_velocity(d.velocity.to_array());
                desc.angular_velocity = d.angular_velocity.to_array();
                desc
            })
            .collect()
    }

    /// Deterministic state hash (replay / network checksum).
    pub fn state_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for c in self.chunks.values() {
            mix(c.id as u64);
            mix(c.state as u64);
            mix((c.damage * 1000.0) as i64 as u64);
        }
        for b in &self.bonds {
            mix(if b.broken { 1 } else { 0 });
            mix((b.damage_j * 1000.0) as i64 as u64);
        }
        mix(self.debris.len() as u64);
        h
    }

    // ------------------------------------------------------------ persistence

    /// Serialize the mutable state (chunk damage/state, bond
    /// damage/broken, debris bodies) to a compact versioned
    /// blob. Structure (chunk positions, bonds topology) is
    /// authored content and is not stored: restore into a
    /// graph built from the same content.
    pub fn serialize_state(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"SVND");
        out.push(1); // version
        let put_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        let put_f32 = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&v.to_le_bytes());
        put_u32(&mut out, self.chunks.len() as u32);
        for c in self.chunks.values() {
            put_u32(&mut out, c.id);
            out.push(c.state as u8);
            put_f32(&mut out, c.damage);
        }
        put_u32(&mut out, self.bonds.len() as u32);
        for b in &self.bonds {
            out.push(if b.broken { 1 } else { 0 });
            put_f32(&mut out, b.damage_j);
        }
        put_u32(&mut out, self.debris.len() as u32);
        for d in &self.debris {
            put_u32(&mut out, d.cluster.chunks.len() as u32);
            for id in &d.cluster.chunks {
                put_u32(&mut out, *id);
            }
            for v in [
                d.position.x,
                d.position.y,
                d.position.z,
                d.velocity.x,
                d.velocity.y,
                d.velocity.z,
                d.angular_velocity.x,
                d.angular_velocity.y,
                d.angular_velocity.z,
                d.age,
            ] {
                put_f32(&mut out, v);
            }
            out.push(if d.sleeping { 1 } else { 0 });
        }
        // Checksum over everything before it.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for byte in &out {
            h ^= *byte as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        out.extend_from_slice(&h.to_le_bytes());
        out
    }

    /// Restore a blob from `serialize_state`. The graph must
    /// have been built from the same authored content (same
    /// chunk ids / bond count); mismatches are errors, never
    /// partial application.
    pub fn restore_state(&mut self, data: &[u8]) -> Result<(), PersistError> {
        if data.len() < 5 + 8 || &data[0..4] != b"SVND" {
            return Err(PersistError::BadMagic);
        }
        if data[4] != 1 {
            return Err(PersistError::BadVersion(data[4]));
        }
        let (body, checksum) = data.split_at(data.len() - 8);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for byte in body {
            h ^= *byte as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        if h.to_le_bytes() != checksum {
            return Err(PersistError::BadChecksum);
        }
        let mut reader = Reader { data: body, pos: 5 };
        let chunk_count = reader.u32()? as usize;
        if chunk_count != self.chunks.len() {
            return Err(PersistError::ShapeMismatch);
        }
        let mut chunk_state = Vec::with_capacity(chunk_count);
        for _ in 0..chunk_count {
            let id = reader.u32()?;
            let state = reader.u8()?;
            let damage = reader.f32()?;
            if !self.chunks.contains_key(&id) || state > ChunkState::Destroyed as u8 {
                return Err(PersistError::ShapeMismatch);
            }
            chunk_state.push((id, state, damage));
        }
        let bond_count = reader.u32()? as usize;
        if bond_count != self.bonds.len() {
            return Err(PersistError::ShapeMismatch);
        }
        let mut bond_state = Vec::with_capacity(bond_count);
        for _ in 0..bond_count {
            bond_state.push((reader.u8()? != 0, reader.f32()?));
        }
        let debris_count = reader.u32()? as usize;
        let mut debris = Vec::with_capacity(debris_count);
        for _ in 0..debris_count {
            let n = reader.u32()? as usize;
            let mut ids = Vec::with_capacity(n);
            for _ in 0..n {
                ids.push(reader.u32()?);
            }
            let mut vals = [0.0f32; 10];
            for v in &mut vals {
                *v = reader.f32()?;
            }
            let sleeping = reader.u8()? != 0;
            debris.push((ids, vals, sleeping));
        }
        if reader.pos != body.len() {
            return Err(PersistError::TrailingBytes);
        }
        // All validation passed: apply.
        for (id, state, damage) in chunk_state {
            if let Some(c) = self.chunks.get_mut(&id) {
                c.state = match state {
                    0 => ChunkState::Intact,
                    1 => ChunkState::Detached,
                    2 => ChunkState::DebrisActive,
                    3 => ChunkState::DebrisSleeping,
                    _ => ChunkState::Destroyed,
                };
                c.damage = damage;
            }
        }
        for (bond, (broken, damage_j)) in self.bonds.iter_mut().zip(bond_state) {
            bond.broken = broken;
            bond.damage_j = damage_j;
        }
        self.debris = debris
            .into_iter()
            .map(|(ids, vals, sleeping)| {
                let cluster = self.make_cluster(
                    ids,
                    Vec3::new(vals[3], vals[4], vals[5]),
                    Vec3::new(vals[6], vals[7], vals[8]),
                );
                DebrisBody {
                    position: Vec3::new(vals[0], vals[1], vals[2]),
                    velocity: Vec3::new(vals[3], vals[4], vals[5]),
                    angular_velocity: Vec3::new(vals[6], vals[7], vals[8]),
                    cluster,
                    sleeping,
                    age: vals[9],
                    still_time: 0.0,
                }
            })
            .collect();
        // Rebuild budget accounting from live debris.
        self.budget.active_bodies = self.debris.iter().filter(|d| !d.sleeping).count();
        self.budget.active_mass = self
            .debris
            .iter()
            .filter(|d| !d.sleeping)
            .map(|d| d.cluster.total_mass)
            .sum();
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersistError {
    BadMagic,
    BadVersion(u8),
    BadChecksum,
    ShapeMismatch,
    TrailingBytes,
    Truncated,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], PersistError> {
        if self.pos + n > self.data.len() {
            return Err(PersistError::Truncated);
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, PersistError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, PersistError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32(&mut self) -> Result<f32, PersistError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(id: u32, x: f32, anchored: bool) -> Chunk {
        let mut c = Chunk::new(id, Vec3::new(x, 0.0, 0.0), Vec3::splat(0.25), 10.0);
        c.anchored = anchored;
        c.strength = 100.0;
        c
    }
    /// Wall: foundation 0 - pillar 1 - beam 2 - roof 3, side chunk 4 on beam.
    fn wall() -> DestructionGraph {
        let mut g = DestructionGraph::new();
        g.add_chunk(chunk(0, 0.0, true));
        for i in 1..5 {
            g.add_chunk(chunk(i, i as f32, false));
        }
        g.connect(0, 1, 100.0);
        g.connect(1, 2, 100.0);
        g.connect(2, 3, 100.0);
        g.connect(2, 4, 100.0);
        g
    }

    #[test]
    fn supported_structure_detaches_nothing() {
        let g = wall();
        assert_eq!(g.supported().len(), 5);
        assert!(g.detached_clusters().is_empty());
    }

    #[test]
    fn removing_pillar_detaches_everything_above_as_one_cluster() {
        let mut g = wall();
        let detached = g.remove_chunks(&[1]);
        assert_eq!(detached.len(), 1);
        assert_eq!(detached[0].chunks, vec![2, 3, 4]);
        assert_eq!(detached[0].total_mass, 30.0);
        assert_eq!(g.intact_count(), 1);
        assert_eq!(g.chunk(2).unwrap().state, ChunkState::Detached);
    }

    #[test]
    fn anchored_chunks_cannot_be_removed_or_damaged() {
        let mut g = wall();
        assert!(g.remove_chunks(&[0]).is_empty());
        let (broke, _) = g.apply_damage(0, 10_000.0);
        assert!(!broke);
        assert_eq!(g.intact_count(), 5);
    }

    #[test]
    fn two_supports_keep_beam_up_until_both_go() {
        let mut g = DestructionGraph::new();
        g.add_chunk(chunk(0, 0.0, true));
        g.add_chunk(chunk(1, 1.0, false));
        g.add_chunk(chunk(2, 2.0, false));
        g.add_chunk(chunk(3, 1.5, false));
        g.connect(0, 1, 100.0);
        g.connect(0, 2, 100.0);
        g.connect(1, 3, 100.0);
        g.connect(2, 3, 100.0);
        assert!(g.remove_chunks(&[1]).is_empty(), "right pillar holds");
        let detached = g.remove_chunks(&[2]);
        assert_eq!(detached.len(), 1);
        assert_eq!(detached[0].chunks, vec![3]);
    }

    #[test]
    fn damage_accumulates_until_strength_breaks() {
        let mut g = wall();
        let (broke, _) = g.apply_damage(1, 60.0);
        assert!(!broke);
        let (broke, detached) = g.apply_damage(1, 40.0);
        assert!(broke);
        assert_eq!(detached[0].chunks, vec![2, 3, 4]);
    }

    #[test]
    fn weak_impulse_breaks_nothing_strong_impulse_shatters() {
        let mut g = DestructionGraph::grid(6, 4, 1, 0.25, Vec3::ZERO, 800.0, 50.0, true);
        // Small tap: energy far below bond strength.
        let report = g.apply_impulse_at(
            Vec3::new(0.75, 0.5, 0.125),
            Vec3::new(0.0, 0.0, 5.0),
            0.3,
            0.6,
        );
        assert_eq!(report.broken_bonds, 0, "tap breaks nothing: {report:?}");
        assert!(report.detached.is_empty());
        // Heavy hit: bonds break, chunks detach with velocity.
        let report = g.apply_impulse_at(
            Vec3::new(0.75, 0.5, 0.125),
            Vec3::new(0.0, 0.0, 4000.0),
            0.4,
            0.6,
        );
        assert!(report.broken_bonds > 0, "heavy hit breaks bonds");
        assert!(!report.detached.is_empty(), "something came off the wall");
        for cluster in &report.detached {
            assert!(cluster.velocity.z > 0.0, "debris flies along impulse");
            assert!(cluster.kinetic_energy_j > 0.0);
        }
        assert!(g.cost.bonds_broken > 0 && g.cost.impacts == 2);
    }

    #[test]
    fn blast_detaches_radially() {
        let mut g = DestructionGraph::grid(5, 5, 1, 0.3, Vec3::ZERO, 600.0, 40.0, true);
        let report = g.apply_blast(Vec3::new(0.75, 0.75, 0.15), 20_000.0, 0.8);
        assert!(report.broken_bonds > 0);
        assert!(!report.detached.is_empty());
        // Anchored bottom row survives intact.
        assert!(g.chunks().filter(|c| c.anchored).all(|c| c.intact()));
    }

    #[test]
    fn debris_budget_admits_heaviest_and_demotes_rest() {
        let mk = |id: u32, mass: f32| Cluster {
            chunks: vec![id],
            total_mass: mass,
            centroid: Vec3::ZERO,
            half_extents: Vec3::splat(0.25),
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            kinetic_energy_j: 0.0,
        };
        let mut budget = DebrisBudget::new(2, 100.0);
        let (admitted, demoted) = budget.admit(vec![mk(1, 60.0), mk(2, 30.0), mk(3, 30.0)]);
        assert_eq!(admitted.len(), 2);
        assert_eq!(demoted.len(), 1);
        assert_eq!(budget.remaining_bodies(), 0);
        budget.release(60.0);
        assert_eq!(budget.remaining_bodies(), 1);
        let (admitted2, _) = budget.admit(demoted);
        assert_eq!(admitted2.len(), 1);
    }

    #[test]
    fn debris_falls_bounces_sleeps_and_returns_budget() {
        let mut g = wall();
        let detached = g.remove_chunks(&[1]);
        let (admitted, demoted) = g.spawn_debris(detached);
        assert_eq!((admitted, demoted), (1, 0));
        assert_eq!(g.budget.active_bodies, 1);
        assert_eq!(g.chunk(2).unwrap().state, ChunkState::DebrisActive);
        // Give it height + sideways velocity, let it settle.
        g.debris[0].position.y = 3.0;
        g.debris[0].velocity = Vec3::new(2.0, 0.0, 0.0);
        let mut slept = 0;
        for _ in 0..600 {
            slept += g.step_debris(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0), 0.0);
        }
        assert_eq!(slept, 1);
        assert!(g.debris[0].sleeping);
        assert!(g.debris[0].position.y <= g.debris[0].cluster.half_extents.y + 0.01);
        assert_eq!(g.budget.active_bodies, 0, "budget returned on sleep");
        assert_eq!(g.chunk(2).unwrap().state, ChunkState::DebrisSleeping);
        // Wake it with a nearby impulse.
        let woken = g.wake_debris_near(g.debris[0].position, 1.0, Vec3::new(0.0, 300.0, 0.0));
        assert_eq!(woken, 1);
        assert!(!g.debris[0].sleeping && g.debris[0].velocity.y > 1.0);
        assert_eq!(g.debris_body_descs().len(), 1);
    }

    #[test]
    fn tier_cap_demotes_overflow_debris() {
        let (t0, t2) = (knobs_for_tier(0), knobs_for_tier(2));
        assert!(t0.max_active_debris < t2.max_active_debris);
        assert!(t0.max_propagation_hops < t2.max_propagation_hops);
        let mut g = DestructionGraph::grid(8, 6, 1, 0.25, Vec3::ZERO, 800.0, 10.0, true);
        g.set_tier(0);
        g.budget.max_bodies = 2; // tighter than tier for the test
        let report = g.apply_blast(Vec3::new(1.0, 0.75, 0.125), 50_000.0, 1.2);
        assert!(
            report.detached.len() > 2,
            "many clusters: {}",
            report.detached.len()
        );
        let (admitted, demoted) = g.spawn_debris(report.detached);
        assert_eq!(admitted, 2);
        assert!(demoted > 0);
        assert_eq!(g.active_debris_count(), 2);
        assert!(g.cost.debris_demoted > 0);
        // Demoted rubble is tracked, not dropped.
        assert_eq!(g.debris.len(), admitted + demoted);
    }

    #[test]
    fn persistence_roundtrip_and_corruption_rejected() {
        let mut g = DestructionGraph::grid(5, 4, 1, 0.25, Vec3::ZERO, 800.0, 50.0, true);
        let report = g.apply_impulse_at(
            Vec3::new(0.6, 0.5, 0.125),
            Vec3::new(0.0, 0.0, 3000.0),
            0.4,
            0.6,
        );
        g.spawn_debris(report.detached);
        for _ in 0..30 {
            g.step_debris(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0), 0.0);
        }
        let blob = g.serialize_state();
        let hash = g.state_hash();

        let mut restored = DestructionGraph::grid(5, 4, 1, 0.25, Vec3::ZERO, 800.0, 50.0, true);
        restored.restore_state(&blob).expect("roundtrip");
        assert_eq!(restored.state_hash(), hash);
        assert_eq!(restored.debris.len(), g.debris.len());
        assert_eq!(restored.broken_bond_count(), g.broken_bond_count());
        assert_eq!(restored.intact_count(), g.intact_count());
        if !g.debris.is_empty() {
            assert!(restored.debris[0].position.distance(g.debris[0].position) < 1e-6);
        }
        // Corruption and shape mismatch are errors, not partial state.
        let mut bad = blob.clone();
        bad[10] ^= 0xff;
        assert_eq!(restored.restore_state(&bad), Err(PersistError::BadChecksum));
        let mut other = DestructionGraph::grid(3, 3, 1, 0.25, Vec3::ZERO, 800.0, 50.0, true);
        assert_eq!(other.restore_state(&blob), Err(PersistError::ShapeMismatch));
        assert_eq!(restored.restore_state(b"nope"), Err(PersistError::BadMagic));
    }

    #[test]
    fn seeded_box_is_deterministic_and_supported() {
        let build = || {
            DestructionGraph::seeded_box(
                42,
                60,
                Vec3::ZERO,
                Vec3::new(2.0, 2.0, 0.5),
                4,
                800.0,
                80.0,
            )
        };
        let a = build();
        let b = build();
        assert_eq!(a.state_hash(), b.state_hash());
        assert_eq!(a.intact_count(), 60);
        assert!(a.chunks().any(|c| c.anchored), "floor cells anchored");
        assert!(!a.bonds().is_empty());
        // Massive blast breaks it apart; mass is conserved
        // across intact + detached + destroyed accounting.
        let mut g = build();
        let total_mass: f32 = g.chunks().map(|c| c.mass).sum();
        let report = g.apply_blast(Vec3::new(1.0, 1.0, 0.25), 200_000.0, 1.5);
        let detached_mass: f32 = report.detached.iter().map(|c| c.total_mass).sum();
        assert!(detached_mass > 0.0 && detached_mass <= total_mass);
    }

    #[test]
    fn separate_components_heaviest_first() {
        let mut g = DestructionGraph::new();
        g.add_chunk(chunk(0, 0.0, true));
        g.add_chunk(chunk(1, 1.0, false));
        let mut heavy = chunk(2, 5.0, false);
        heavy.mass = 90.0;
        g.add_chunk(heavy);
        g.add_chunk(chunk(3, 6.0, false));
        g.connect(0, 1, 100.0);
        g.connect(2, 3, 100.0); // never anchored
        let clusters = g.detached_clusters();
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].chunks, vec![2, 3]);
        assert_eq!(clusters[0].total_mass, 100.0);
        assert!(clusters[0].centroid.x > 5.0 && clusters[0].centroid.x < 5.2);
    }
}
