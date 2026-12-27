//! XPBD cloth and hair (track B, 2026-12-27).
//!
//! Cloth merges the gameplay draft's XPBD solver
//! (`gameplay-tools-net/src/cloth.rs`: compliance-based
//! distance constraints, structural + shear + bend, pinned
//! particles) with the replacement crate's tearing
//! (`sevyn-physics-animation`: constraints break past a
//! strain threshold so a rip propagates) and adds what
//! neither had: aerodynamic wind (per-triangle normal force,
//! so a flag responds to wind direction, not just a uniform
//! push), collision against spheres / planes / capsules
//! with thickness and friction, arbitrary triangle-mesh
//! cloth (edge + bend constraints derived from topology),
//! and moving attachment points (cape pinned to shoulders).
//!
//! Hair is guide strands as XPBD chains (distance + bend
//! constraints with compliance = stiffness), roots pinned
//! to scalp anchors that move with the head, sphere/plane
//! collision (head/shoulders proxy), wind, and a shape
//! stiffness pull toward the styled rest shape. Render
//! strands interpolate between guides (`interpolated_strand`).
//!
//! XPBD (extended position-based dynamics): compliance
//! `alpha` gives material stiffness independent of iteration
//! count and timestep, unlike classic PBD. Per substep:
//! predict from velocity + gravity + wind, solve constraints
//! with Lagrange multipliers, collide, derive velocities
//! from the position change. More substeps beat more
//! iterations; the tier knobs trade both.
//!
//! Self-collision (v0.14.0): cloth particles repel
//! non-neighbour particles through a spatial hash
//! (constraint-connected pairs excluded, so the sheet does
//! not fight itself at rest), and hair strands repel each
//! other the same way, giving volume/friction between
//! strands. Tier 0 disables both as a declared adaptive
//! trade; pair budgets cap the work on weak devices.
//!
//! Honest limits: self-collision is particle-vs-particle
//! (a fast fold can still pass between particles —
//! continuous triangle-vs-triangle is not solved),
//! collision is particle-vs-primitive, tearing removes
//! constraints but does not re-triangulate the render
//! mesh (torn triangles are reported for the host to
//! drop), and hair volume is repulsion distance, not a
//! pressure solve.

use crate::math3::{clamp, clamp01, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};

// ---------------------------------------------------------------- shared

#[derive(Clone, Copy, Debug)]
pub enum ClothCollider {
    Sphere {
        centre: Vec3,
        radius: f32,
        friction: f32,
    },
    /// Solid behind `normal · x = d`.
    Plane { normal: Vec3, d: f32, friction: f32 },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
        friction: f32,
    },
}

impl ClothCollider {
    pub fn sphere(centre: Vec3, radius: f32) -> Self {
        ClothCollider::Sphere {
            centre,
            radius,
            friction: 0.4,
        }
    }
    pub fn ground(y: f32) -> Self {
        ClothCollider::Plane {
            normal: Vec3::UP,
            d: y,
            friction: 0.6,
        }
    }
    pub fn capsule(a: Vec3, b: Vec3, radius: f32) -> Self {
        ClothCollider::Capsule {
            a,
            b,
            radius,
            friction: 0.4,
        }
    }
    /// (normal, penetration, friction) for a particle with
    /// `thickness`, if colliding.
    fn contact(&self, p: Vec3, thickness: f32) -> Option<(Vec3, f32, f32)> {
        match *self {
            ClothCollider::Sphere {
                centre,
                radius,
                friction,
            } => {
                let delta = p - centre;
                let dist = delta.length();
                let target = radius + thickness;
                if dist >= target {
                    None
                } else if dist < 1e-8 {
                    Some((Vec3::UP, target, friction))
                } else {
                    Some((delta * (1.0 / dist), target - dist, friction))
                }
            }
            ClothCollider::Plane {
                normal,
                d,
                friction,
            } => {
                let n = normal.normalized();
                if n.length_sq() < 0.5 {
                    return None;
                }
                let dist = n.dot(p) - d;
                if dist >= thickness {
                    None
                } else {
                    Some((n, thickness - dist, friction))
                }
            }
            ClothCollider::Capsule {
                a,
                b,
                radius,
                friction,
            } => {
                let ab = b - a;
                let t = if ab.length_sq() < 1e-12 {
                    0.0
                } else {
                    clamp((p - a).dot(ab) / ab.length_sq(), 0.0, 1.0)
                };
                let closest = a + ab * t;
                let delta = p - closest;
                let dist = delta.length();
                let target = radius + thickness;
                if dist >= target {
                    None
                } else if dist < 1e-8 {
                    Some((Vec3::UP, target, friction))
                } else {
                    Some((delta * (1.0 / dist), target - dist, friction))
                }
            }
        }
    }
}

/// Environment forces for one step.
#[derive(Clone, Copy, Debug)]
pub struct ClothEnv {
    pub gravity: Vec3,
    /// Wind velocity (m/s). Cloth feels it aerodynamically
    /// per triangle; hair as drag toward the wind velocity.
    pub wind: Vec3,
    /// Air density scale for aerodynamic force.
    pub air_density: f32,
}

impl Default for ClothEnv {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            wind: Vec3::ZERO,
            air_density: 1.2,
        }
    }
}

/// Per-tier solver budget (tier numbering as in
/// `temporal::assign_tier`: 0 weakest, 2 full). Lower tiers
/// run fewer substeps / iterations and simulate fewer hair
/// guide strands (the rest follow their roots rigidly).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClothKnobs {
    pub substeps: usize,
    pub iterations: usize,
    pub max_active_strands: usize,
    /// Particle self-collision (cloth + hair). Off at
    /// tier 0 as a declared trade.
    pub self_collision: bool,
    /// Cap on self-collision pairs resolved per substep
    /// (deterministic order; excess pairs wait a substep).
    pub max_self_pairs: usize,
}

pub fn knobs_for_tier(tier: u8) -> ClothKnobs {
    match tier {
        0 => ClothKnobs {
            substeps: 4,
            iterations: 1,
            max_active_strands: 32,
            self_collision: false,
            max_self_pairs: 0,
        },
        1 => ClothKnobs {
            substeps: 8,
            iterations: 2,
            max_active_strands: 128,
            self_collision: true,
            max_self_pairs: 4096,
        },
        _ => ClothKnobs {
            substeps: 16,
            iterations: 4,
            max_active_strands: 1024,
            self_collision: true,
            max_self_pairs: 65536,
        },
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClothCost {
    pub steps: u64,
    pub substeps: u64,
    pub constraint_solves: u64,
    pub collisions: u64,
    pub torn_constraints: u64,
    pub active_particles: u64,
    pub active_strands: u64,
    pub kinematic_strands: u64,
    pub self_collision_pairs: u64,
    pub self_collisions: u64,
    pub self_pairs_capped: u64,
}

/// FNV-style hasher for spatial-hash cell keys (std
/// SipHash is the bottleneck at 16 substeps/frame).
#[derive(Default)]
struct FastHasher(u64);
impl std::hash::Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 { 0xcbf2_9ce4_8422_2325 } else { self.0 };
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }
    fn write_i64(&mut self, n: i64) {
        let mut h = if self.0 == 0 { 0xcbf2_9ce4_8422_2325 } else { self.0 };
        h ^= n as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        self.0 = h;
    }
}
type FastBuildHasher = std::hash::BuildHasherDefault<FastHasher>;

/// Spatial-hash neighbour pairs within `distance`:
/// deterministic (sorted) pair list `(i, j)`, `i < j`.
/// Cell size = distance, 27-cell neighbourhood.
fn spatial_hash_pairs(positions: &[Vec3], distance: f32) -> Vec<(usize, usize)> {
    if distance <= 0.0 || positions.len() < 2 {
        return Vec::new();
    }
    let cell = |p: Vec3| {
        (
            (p.x / distance).floor() as i64,
            (p.y / distance).floor() as i64,
            (p.z / distance).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(positions.len(), FastBuildHasher::default());
    for (i, p) in positions.iter().enumerate() {
        grid.entry(cell(*p)).or_default().push(i);
    }
    let mut pairs = Vec::new();
    for (i, p) in positions.iter().enumerate() {
        let (cx, cy, cz) = cell(*p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &j in bucket {
                            if j > i && p.distance(positions[j]) < distance {
                                pairs.push((i, j));
                            }
                        }
                    }
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

// ---------------------------------------------------------------- cloth

#[derive(Clone, Copy, Debug)]
pub struct Particle {
    pub position: Vec3,
    pub previous: Vec3,
    pub velocity: Vec3,
    /// 0 = pinned / attached.
    pub inverse_mass: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintKind {
    Structural,
    Shear,
    Bend,
}

#[derive(Clone, Copy, Debug)]
pub struct DistanceConstraint {
    pub a: usize,
    pub b: usize,
    pub rest_length: f32,
    /// XPBD compliance: 0 = rigid, larger = stretchier.
    pub compliance: f32,
    pub kind: ConstraintKind,
    /// Strain (dist/rest - 1) past which the constraint
    /// tears. `None` = untearable.
    pub tear_strain: Option<f32>,
    pub broken: bool,
    lambda: f32,
}

#[derive(Clone, Debug)]
pub struct Cloth {
    pub particles: Vec<Particle>,
    pub constraints: Vec<DistanceConstraint>,
    /// Render / wind triangles (indices into particles).
    pub triangles: Vec<[usize; 3]>,
    pub width: usize,
    pub height: usize,
    pub colliders: Vec<ClothCollider>,
    /// Collision thickness kept off collider surfaces.
    pub thickness: f32,
    /// Velocity damping rate (1/s, exponential).
    pub damping: f32,
    /// Aerodynamic drag coefficient for wind force.
    pub drag: f32,
    /// Fabric areal density (kg/m^2): wind force becomes
    /// acceleration through particle mass = density * area.
    pub areal_density: f32,
    /// Mean area per particle (m^2), from mesh topology.
    particle_area: f32,
    /// Minimum separation kept between non-neighbour
    /// particles (self-collision). Derived from mean edge
    /// length at construction (half an edge); host may
    /// override. 0 disables.
    pub self_collision_distance: f32,
    pub knobs: ClothKnobs,
    pub cost: ClothCost,
    /// Attachment targets for pinned particles that move
    /// (index -> world position); updated by the host each
    /// frame (shoulders, flag pole top, ...).
    attachments: BTreeMap<usize, Vec3>,
    /// Constraint-connected particle pairs excluded from
    /// self-collision (rebuilt when constraints are added).
    self_excluded: HashSet<(usize, usize)>,
}

impl Cloth {
    /// Grid in the XY plane facing +Z: x right, y down from
    /// `origin` (top-left), `spacing` metres. Top row pinned
    /// by default (curtain / cape hanging from shoulders).
    pub fn grid(
        width: usize,
        height: usize,
        spacing: f32,
        origin: Vec3,
        pin_top_row: bool,
    ) -> Self {
        let mut positions = Vec::with_capacity(width * height);
        for row in 0..height {
            for col in 0..width {
                positions
                    .push(origin + Vec3::new(col as f32 * spacing, -(row as f32) * spacing, 0.0));
            }
        }
        let idx = |col: usize, row: usize| row * width + col;
        let mut triangles = Vec::new();
        for row in 0..height.saturating_sub(1) {
            for col in 0..width.saturating_sub(1) {
                triangles.push([idx(col, row), idx(col + 1, row), idx(col, row + 1)]);
                triangles.push([idx(col + 1, row), idx(col + 1, row + 1), idx(col, row + 1)]);
            }
        }
        let mut cloth = Self::from_mesh(positions, triangles, 0.0);
        cloth.width = width;
        cloth.height = height;
        // Grid-specific shear + bend constraints (from_mesh
        // already added structural edges + bend across shared
        // edges; add the second diagonal and skip-one bends
        // the draft grid used, which drape better).
        let mut extra: Vec<(usize, usize, f32, ConstraintKind)> = Vec::new();
        for row in 0..height {
            for col in 0..width {
                if col + 1 < width && row + 1 < height {
                    extra.push((
                        idx(col + 1, row),
                        idx(col, row + 1),
                        1e-6,
                        ConstraintKind::Shear,
                    ));
                }
                if col + 2 < width {
                    extra.push((idx(col, row), idx(col + 2, row), 1e-4, ConstraintKind::Bend));
                }
                if row + 2 < height {
                    extra.push((idx(col, row), idx(col, row + 2), 1e-4, ConstraintKind::Bend));
                }
            }
        }
        cloth.add_constraints(extra);
        if pin_top_row {
            for col in 0..width {
                cloth.pin(idx(col, 0));
            }
        }
        cloth
    }

    /// Cloth from an arbitrary triangle mesh: structural
    /// constraints on every unique edge, bend constraints
    /// between the opposite vertices of edge-adjacent
    /// triangles. `compliance` applies to structural edges.
    pub fn from_mesh(positions: Vec<Vec3>, triangles: Vec<[usize; 3]>, compliance: f32) -> Self {
        let particles = positions
            .iter()
            .map(|p| Particle {
                position: *p,
                previous: *p,
                velocity: Vec3::ZERO,
                inverse_mass: 1.0,
            })
            .collect();
        let mut cloth = Self {
            particles,
            constraints: Vec::new(),
            triangles,
            width: 0,
            height: 0,
            colliders: Vec::new(),
            thickness: 0.01,
            damping: 0.1,
            drag: 1.0,
            areal_density: 0.25,
            particle_area: 0.0,
            self_collision_distance: 0.0,
            knobs: knobs_for_tier(2),
            cost: ClothCost::default(),
            attachments: BTreeMap::new(),
            self_excluded: HashSet::new(),
        };
        // Unique edges + opposite-vertex map for bend.
        let mut edges: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for tri in &cloth.triangles {
            for e in 0..3 {
                let (a, b, opp) = (tri[e], tri[(e + 1) % 3], tri[(e + 2) % 3]);
                let key = if a < b { (a, b) } else { (b, a) };
                edges.entry(key).or_default().push(opp);
            }
        }
        let mut structural = Vec::new();
        let mut bend = Vec::new();
        for ((a, b), opposites) in &edges {
            structural.push((*a, *b, compliance, ConstraintKind::Structural));
            if opposites.len() == 2 && opposites[0] != opposites[1] {
                bend.push((
                    opposites[0],
                    opposites[1],
                    compliance + 1e-4,
                    ConstraintKind::Bend,
                ));
            }
        }
        cloth.add_constraints(structural);
        cloth.add_constraints(bend);
        let total_area: f32 = cloth
            .triangles
            .iter()
            .map(|tri| {
                let (a, b, c) = (
                    cloth.particles[tri[0]].position,
                    cloth.particles[tri[1]].position,
                    cloth.particles[tri[2]].position,
                );
                (b - a).cross(c - a).length() * 0.5
            })
            .sum();
        cloth.particle_area = if cloth.particles.is_empty() {
            0.0
        } else {
            total_area / cloth.particles.len() as f32
        };
        // Self-collision distance: half the mean structural
        // edge length — folds keep one particle-radius of
        // separation without the rest sheet repelling itself
        // (neighbours are excluded by constraint anyway).
        let structural: Vec<f32> = cloth
            .constraints
            .iter()
            .filter(|c| c.kind == ConstraintKind::Structural)
            .map(|c| c.rest_length)
            .collect();
        cloth.self_collision_distance = if structural.is_empty() {
            0.0
        } else {
            structural.iter().sum::<f32>() / structural.len() as f32 * 0.5
        };
        cloth
    }

    fn add_constraints(&mut self, list: Vec<(usize, usize, f32, ConstraintKind)>) {
        for (a, b, compliance, kind) in list {
            if a >= self.particles.len() || b >= self.particles.len() || a == b {
                continue;
            }
            if self
                .constraints
                .iter()
                .any(|c| (c.a == a && c.b == b) || (c.a == b && c.b == a))
            {
                continue;
            }
            let rest = self.particles[a]
                .position
                .distance(self.particles[b].position);
            self.constraints.push(DistanceConstraint {
                a,
                b,
                rest_length: rest,
                compliance,
                kind,
                tear_strain: None,
                broken: false,
                lambda: 0.0,
            });
            self.self_excluded
                .insert(if a < b { (a, b) } else { (b, a) });
        }
    }

    pub fn set_tier(&mut self, tier: u8) {
        self.knobs = knobs_for_tier(tier);
    }
    pub fn pin(&mut self, index: usize) {
        if let Some(p) = self.particles.get_mut(index) {
            p.inverse_mass = 0.0;
            p.velocity = Vec3::ZERO;
        }
    }
    pub fn unpin(&mut self, index: usize, inverse_mass: f32) {
        if let Some(p) = self.particles.get_mut(index) {
            p.inverse_mass = inverse_mass;
        }
        self.attachments.remove(&index);
    }
    /// Pin a particle to a moving attachment point; call
    /// `move_attachment` each frame with the anchor's world
    /// position (the particle follows exactly, dragging the
    /// cloth through constraints — cape-on-shoulders).
    pub fn attach(&mut self, index: usize, position: Vec3) {
        self.pin(index);
        if let Some(p) = self.particles.get_mut(index) {
            p.position = position;
            p.previous = position;
        }
        self.attachments.insert(index, position);
    }
    pub fn move_attachment(&mut self, index: usize, position: Vec3) {
        if self.attachments.contains_key(&index) {
            self.attachments.insert(index, position);
        }
    }
    pub fn set_all_compliance(&mut self, compliance: f32) {
        for c in &mut self.constraints {
            c.compliance = compliance;
        }
    }
    /// Make constraints tearable past `strain` (structural
    /// and shear; bend constraints stay untearable so a rip
    /// does not also delete drape resistance everywhere).
    pub fn set_tear_strain(&mut self, strain: Option<f32>) {
        for c in &mut self.constraints {
            if c.kind != ConstraintKind::Bend {
                c.tear_strain = strain;
            }
        }
    }
    pub fn torn_count(&self) -> usize {
        self.constraints.iter().filter(|c| c.broken).count()
    }
    /// Triangles with at least one torn edge (host drops /
    /// splits these in the render mesh).
    pub fn torn_triangles(&self) -> Vec<usize> {
        let broken: std::collections::BTreeSet<(usize, usize)> = self
            .constraints
            .iter()
            .filter(|c| c.broken)
            .map(|c| if c.a < c.b { (c.a, c.b) } else { (c.b, c.a) })
            .collect();
        self.triangles
            .iter()
            .enumerate()
            .filter(|(_, tri)| {
                (0..3).any(|e| {
                    let (a, b) = (tri[e], tri[(e + 1) % 3]);
                    broken.contains(&if a < b { (a, b) } else { (b, a) })
                })
            })
            .map(|(i, _)| i)
            .collect()
    }
    /// Pull a particle (grabbing / ripping force as displacement).
    pub fn displace(&mut self, index: usize, delta: Vec3) {
        if let Some(p) = self.particles.get_mut(index) {
            p.position = p.position + delta;
        }
    }
    pub fn positions(&self) -> Vec<Vec3> {
        self.particles.iter().map(|p| p.position).collect()
    }

    /// One XPBD step under `env`.
    pub fn step(&mut self, dt: f32, env: &ClothEnv) {
        if dt <= 0.0 {
            return;
        }
        self.cost.steps += 1;
        let substeps = self.knobs.substeps.max(1);
        let h = dt / substeps as f32;
        self.cost.substeps += substeps as u64;
        for _ in 0..substeps {
            self.substep(h, env);
        }
    }

    fn substep(&mut self, h: f32, env: &ClothEnv) {
        // Attachments move first; their velocity is implicit
        // in previous -> position for constraint solving.
        for (index, target) in self.attachments.clone() {
            if let Some(p) = self.particles.get_mut(index) {
                p.previous = p.position;
                p.position = target;
                p.velocity = Vec3::ZERO;
            }
        }
        // Aerodynamic wind: per-triangle force along the
        // normal, proportional to relative wind through the
        // triangle. Accumulated as acceleration per particle.
        let mut wind_accel = vec![Vec3::ZERO; self.particles.len()];
        if env.wind.length_sq() > 1e-8 {
            for tri in &self.triangles {
                let (a, b, c) = (
                    self.particles[tri[0]],
                    self.particles[tri[1]],
                    self.particles[tri[2]],
                );
                let normal = (b.position - a.position).cross(c.position - a.position);
                let area2 = normal.length();
                if area2 < 1e-10 {
                    continue;
                }
                let n = normal * (1.0 / area2);
                let tri_velocity = (a.velocity + b.velocity + c.velocity) * (1.0 / 3.0);
                let relative = env.wind - tri_velocity;
                let through = relative.dot(n);
                // F = 0.5 * rho * |v_rel| * (v_rel . n) * n * area * drag,
                // shared by the triangle's particles.
                let force = n
                    * (0.5
                        * env.air_density
                        * self.drag
                        * area2
                        * 0.5
                        * through
                        * relative.length());
                // Acceleration through particle mass (areal
                // density x mean particle area): light fabric
                // responds to wind, a heavy tarp barely does.
                let particle_mass = (self.areal_density * self.particle_area).max(1e-6);
                for &i in tri {
                    if self.particles[i].inverse_mass > 0.0 {
                        wind_accel[i] = wind_accel[i] + force * (1.0 / (3.0 * particle_mass));
                    }
                }
            }
        }
        // Predict.
        for (i, p) in self.particles.iter_mut().enumerate() {
            if p.inverse_mass == 0.0 {
                if !self.attachments.contains_key(&i) {
                    p.previous = p.position;
                }
                continue;
            }
            self.cost.active_particles += 1;
            p.velocity = p.velocity + (env.gravity + wind_accel[i]) * h;
            p.velocity = p.velocity * (-self.damping * h).exp();
            p.previous = p.position;
            p.position = p.position + p.velocity * h;
        }
        // Solve constraints.
        for c in &mut self.constraints {
            c.lambda = 0.0;
        }
        let alpha_scale = 1.0 / (h * h);
        for _ in 0..self.knobs.iterations.max(1) {
            for ci in 0..self.constraints.len() {
                self.solve_constraint(ci, alpha_scale);
            }
            self.collide();
        }
        if self.knobs.self_collision {
            self.self_collide();
            // Repair pass: self-collision projection can
            // stretch edges / push into colliders; one last
            // constraint + collider solve restores those
            // invariants (residual self-penetration is
            // bounded by one substep of motion).
            for ci in 0..self.constraints.len() {
                self.solve_constraint(ci, alpha_scale);
            }
            self.collide();
        }
        // Velocity update from positions.
        for p in &mut self.particles {
            if p.inverse_mass == 0.0 {
                p.velocity = Vec3::ZERO;
                continue;
            }
            p.velocity = (p.position - p.previous) * (1.0 / h);
        }
    }

    fn solve_constraint(&mut self, ci: usize, alpha_scale: f32) {
        let c = self.constraints[ci];
        if c.broken {
            return;
        }
        let (pa, pb) = (self.particles[c.a], self.particles[c.b]);
        let delta = pa.position - pb.position;
        let dist = delta.length();
        if dist < 1e-8 {
            return;
        }
        // Tearing: strain past threshold breaks the
        // constraint instead of solving it, so the rip
        // propagates to neighbours on later substeps.
        if let Some(tear) = c.tear_strain {
            if dist / c.rest_length.max(1e-8) - 1.0 > tear {
                self.constraints[ci].broken = true;
                self.cost.torn_constraints += 1;
                return;
            }
        }
        let w_sum = pa.inverse_mass + pb.inverse_mass;
        if w_sum == 0.0 {
            return;
        }
        self.cost.constraint_solves += 1;
        let n = delta * (1.0 / dist);
        let constraint_value = dist - c.rest_length;
        let alpha_tilde = c.compliance * alpha_scale;
        let d_lambda = (-constraint_value - alpha_tilde * c.lambda) / (w_sum + alpha_tilde);
        self.constraints[ci].lambda += d_lambda;
        let correction = n * d_lambda;
        self.particles[c.a].position = self.particles[c.a].position + correction * pa.inverse_mass;
        self.particles[c.b].position = self.particles[c.b].position - correction * pb.inverse_mass;
    }

    fn collide(&mut self) {
        if self.colliders.is_empty() {
            return;
        }
        for i in 0..self.particles.len() {
            if self.particles[i].inverse_mass == 0.0 {
                continue;
            }
            for collider in self.colliders.clone() {
                if let Some((normal, penetration, friction)) =
                    collider.contact(self.particles[i].position, self.thickness)
                {
                    self.cost.collisions += 1;
                    self.particles[i].position = self.particles[i].position + normal * penetration;
                    // Friction: bleed tangential motion since
                    // the previous position.
                    let velocity = self.particles[i].position - self.particles[i].previous;
                    let tangential = velocity - normal * velocity.dot(normal);
                    self.particles[i].previous =
                        self.particles[i].previous + tangential * clamp01(friction);
                }
            }
        }
    }

    /// Particle self-collision: non-neighbour particles
    /// (not joined by any constraint) closer than
    /// `self_collision_distance` are pushed apart,
    /// inverse-mass weighted, with tangential friction.
    /// This is what stops a draped cape folding through
    /// itself.
    fn self_collide(&mut self) {
        let distance = self.self_collision_distance;
        if distance <= 0.0 {
            return;
        }
        let positions = self.positions();
        let pairs = spatial_hash_pairs(&positions, distance);
        let mut resolved = 0usize;
        for (i, j) in pairs {
            if self.self_excluded.contains(&(i, j)) {
                continue;
            }
            self.cost.self_collision_pairs += 1;
            if resolved >= self.knobs.max_self_pairs {
                self.cost.self_pairs_capped += 1;
                continue;
            }
            let (pi, pj) = (self.particles[i], self.particles[j]);
            let w_sum = pi.inverse_mass + pj.inverse_mass;
            if w_sum <= 0.0 {
                continue;
            }
            let delta = pi.position - pj.position;
            let dist = delta.length();
            if dist >= distance {
                continue;
            }
            let normal = if dist > 1e-8 {
                delta * (1.0 / dist)
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };
            let penetration = distance - dist;
            self.cost.self_collisions += 1;
            resolved += 1;
            let corr_i = normal * (penetration * pi.inverse_mass / w_sum);
            let corr_j = normal * (penetration * pj.inverse_mass / w_sum);
            self.particles[i].position = pi.position + corr_i;
            self.particles[j].position = pj.position - corr_j;
            // Shift previous by the same correction: the
            // projection must not become velocity.
            self.particles[i].previous = self.particles[i].previous + corr_i;
            self.particles[j].previous = self.particles[j].previous - corr_j;
            // Friction: bleed relative tangential motion.
            let rel = (self.particles[i].position - self.particles[i].previous)
                - (self.particles[j].position - self.particles[j].previous);
            let tangential = rel - normal * rel.dot(normal);
            self.particles[i].previous =
                self.particles[i].previous + tangential * (0.3 * pi.inverse_mass / w_sum);
            self.particles[j].previous =
                self.particles[j].previous - tangential * (0.3 * pj.inverse_mass / w_sum);
        }
    }

    /// Minimum distance between any two non-neighbour
    /// particles (self-collision quality metric; INF when
    /// fewer than 2 particles). O(n^2) — diagnostics/tests.
    pub fn min_self_distance(&self) -> f32 {
        let mut best = f32::INFINITY;
        for i in 0..self.particles.len() {
            for j in (i + 1)..self.particles.len() {
                if self.self_excluded.contains(&(i, j)) {
                    continue;
                }
                best = best.min(
                    self.particles[i]
                        .position
                        .distance(self.particles[j].position),
                );
            }
        }
        best
    }

    /// Mean absolute stretch of unbroken structural
    /// constraints (0 = rest lengths; bend/shear excluded,
    /// they legitimately change length when draping).
    /// Quality metric for tests/tuning.
    pub fn mean_stretch(&self) -> f32 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for c in &self.constraints {
            if c.broken || c.kind != ConstraintKind::Structural {
                continue;
            }
            let d = self.particles[c.a]
                .position
                .distance(self.particles[c.b].position);
            sum += (d - c.rest_length).abs() / c.rest_length.max(1e-6);
            count += 1;
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f32
        }
    }
    pub fn centre_of_mass(&self) -> Vec3 {
        let (mut sum, mut mass) = (Vec3::ZERO, 0.0f32);
        for p in &self.particles {
            if p.inverse_mass > 0.0 {
                let m = 1.0 / p.inverse_mass;
                sum = sum + p.position * m;
                mass += m;
            }
        }
        if mass > 0.0 {
            sum * (1.0 / mass)
        } else {
            Vec3::ZERO
        }
    }
    pub fn any_nan(&self) -> bool {
        self.particles.iter().any(|p| {
            !(p.position.x.is_finite() && p.position.y.is_finite() && p.position.z.is_finite())
        })
    }
    pub fn state_hash(&self) -> u64 {
        hash_positions(&self.positions())
    }
}

fn hash_positions(positions: &[Vec3]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for p in positions {
        for v in [p.x, p.y, p.z] {
            h ^= (v * 10_000.0) as i64 as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

// ---------------------------------------------------------------- hair

#[derive(Clone, Debug)]
pub struct HairStrand {
    pub particles: Vec<Vec3>,
    previous: Vec<Vec3>,
    velocities: Vec<Vec3>,
    pub segment_length: f32,
    /// Scalp anchor (particle 0 is pinned here).
    pub root: Vec3,
    /// Styled rest shape: offset of each particle from the
    /// root in root space, for shape-stiffness pull.
    rest_offsets: Vec<Vec3>,
}

#[derive(Clone, Debug)]
pub struct Hair {
    pub strands: Vec<HairStrand>,
    pub colliders: Vec<ClothCollider>,
    pub thickness: f32,
    pub damping: f32,
    /// XPBD compliance of segment distance constraints:
    /// 0 = inextensible, larger = stretchier.
    pub stretch_compliance: f32,
    /// XPBD compliance of bend (skip-one) constraints:
    /// 0 = stiff rod, larger = supple. This is the
    /// stiffness knob: curly/stiff styles use small values.
    pub bend_compliance: f32,
    /// Shape stiffness in [0, 1]: pull toward the styled
    /// rest shape each substep (holds a hairstyle against
    /// gravity/wind; 0 = fully free strands).
    pub shape_stiffness: f32,
    /// Drag toward wind velocity (1/s).
    pub wind_drag: f32,
    /// Minimum separation between strand particles
    /// (strand-strand self-collision / volume). Default
    /// 1.2 cm; 0 disables.
    pub self_collision_distance: f32,
    pub knobs: ClothKnobs,
    pub cost: ClothCost,
}

impl Hair {
    /// Guide strands rooted on a disc (scalp patch) hanging
    /// down -Y, distributed by golden-angle sunflower so
    /// coverage is even at any strand count.
    pub fn new(
        strand_count: usize,
        segments: usize,
        segment_length: f32,
        root_centre: Vec3,
        patch_radius: f32,
    ) -> Self {
        let mut strands = Vec::with_capacity(strand_count);
        for i in 0..strand_count {
            let t = (i as f32 + 0.5) / strand_count.max(1) as f32;
            let r = patch_radius * t.sqrt();
            let a = i as f32 * 2.399_963; // golden angle
            let root = Vec3::new(
                root_centre.x + r * a.cos(),
                root_centre.y,
                root_centre.z + r * a.sin(),
            );
            let particles: Vec<Vec3> = (0..=segments)
                .map(|s| Vec3::new(root.x, root.y - s as f32 * segment_length, root.z))
                .collect();
            let rest_offsets = particles.iter().map(|p| *p - root).collect();
            strands.push(HairStrand {
                previous: particles.clone(),
                velocities: vec![Vec3::ZERO; particles.len()],
                particles,
                segment_length,
                root,
                rest_offsets,
            });
        }
        Self {
            strands,
            colliders: Vec::new(),
            thickness: 0.005,
            damping: 2.0, // 1/s exponential rate
            stretch_compliance: 0.0,
            bend_compliance: 1e-5,
            shape_stiffness: 0.0,
            wind_drag: 1.5,
            self_collision_distance: 0.012,
            knobs: knobs_for_tier(2),
            cost: ClothCost::default(),
        }
    }

    pub fn set_tier(&mut self, tier: u8) {
        self.knobs = knobs_for_tier(tier);
    }

    /// Move every root by `delta` (head motion); particles
    /// follow through constraints, producing tip lag/swing.
    /// Colliders move with the head too.
    pub fn move_roots(&mut self, delta: Vec3) {
        for strand in &mut self.strands {
            strand.root = strand.root + delta;
        }
        for collider in &mut self.colliders {
            match collider {
                ClothCollider::Sphere { centre, .. } => *centre = *centre + delta,
                ClothCollider::Capsule { a, b, .. } => {
                    *a = *a + delta;
                    *b = *b + delta;
                }
                ClothCollider::Plane { .. } => {}
            }
        }
    }

    /// Set roots directly (scalp anchors from the head bone
    /// transform each frame).
    pub fn set_roots(&mut self, roots: &[Vec3]) {
        for (strand, root) in self.strands.iter_mut().zip(roots) {
            strand.root = *root;
        }
    }

    pub fn step(&mut self, dt: f32, env: &ClothEnv) {
        if dt <= 0.0 {
            return;
        }
        self.cost.steps += 1;
        let substeps = self.knobs.substeps.max(1);
        let h = dt / substeps as f32;
        self.cost.substeps += substeps as u64;
        for _ in 0..substeps {
            self.substep(h, env);
        }
    }

    fn substep(&mut self, h: f32, env: &ClothEnv) {
        let active = self.knobs.max_active_strands;
        for (si, strand) in self.strands.iter_mut().enumerate() {
            if si >= active {
                // Kinematic follow: rigid rest shape at root.
                self.cost.kinematic_strands += 1;
                for i in 0..strand.particles.len() {
                    strand.previous[i] = strand.particles[i];
                    strand.particles[i] = strand.root + strand.rest_offsets[i];
                    strand.velocities[i] = Vec3::ZERO;
                }
                continue;
            }
            self.cost.active_strands += 1;
            // Predict.
            for i in 1..strand.particles.len() {
                let wind_pull = (env.wind - strand.velocities[i]) * self.wind_drag;
                strand.velocities[i] = strand.velocities[i] + (env.gravity + wind_pull) * h;
                strand.velocities[i] = strand.velocities[i] * (-self.damping * h).exp();
                strand.previous[i] = strand.particles[i];
                strand.particles[i] = strand.particles[i] + strand.velocities[i] * h;
            }
            strand.previous[0] = strand.particles[0];
            strand.particles[0] = strand.root;
            strand.velocities[0] = Vec3::ZERO;

            // Shape stiffness pull toward styled rest shape.
            if self.shape_stiffness > 0.0 {
                let k = clamp01(self.shape_stiffness) * (1.0 - (-30.0 * h).exp());
                for i in 1..strand.particles.len() {
                    let target = strand.root + strand.rest_offsets[i];
                    strand.particles[i] = strand.particles[i].lerp(target, k);
                }
            }

            // XPBD distance + bend constraints.
            let alpha_scale = 1.0 / (h * h);
            for _ in 0..self.knobs.iterations.max(1) {
                for i in 0..strand.particles.len().saturating_sub(1) {
                    self.cost.constraint_solves += 1;
                    solve_chain_constraint(
                        strand,
                        i,
                        i + 1,
                        strand.segment_length,
                        self.stretch_compliance * alpha_scale,
                    );
                }
                // Bend: skip-one distance at 2 segment lengths
                // (slightly under, so strands can curve).
                let bend_rest = 2.0 * strand.segment_length * 0.98;
                for i in 0..strand.particles.len().saturating_sub(2) {
                    self.cost.constraint_solves += 1;
                    solve_chain_constraint(
                        strand,
                        i,
                        i + 2,
                        bend_rest,
                        self.bend_compliance * alpha_scale,
                    );
                }
                strand.particles[0] = strand.root;
                // Collision.
                for collider in self.colliders.clone() {
                    for i in 1..strand.particles.len() {
                        if let Some((normal, penetration, friction)) =
                            collider.contact(strand.particles[i], self.thickness)
                        {
                            self.cost.collisions += 1;
                            strand.particles[i] = strand.particles[i] + normal * penetration;
                            let velocity = strand.particles[i] - strand.previous[i];
                            let tangential = velocity - normal * velocity.dot(normal);
                            strand.previous[i] =
                                strand.previous[i] + tangential * clamp01(friction);
                        }
                    }
                }
            }
            // Velocities from positions.
            for i in 1..strand.particles.len() {
                strand.velocities[i] = (strand.particles[i] - strand.previous[i]) * (1.0 / h);
            }
        }
        if self.knobs.self_collision {
            self.self_collide();
            // Repair pass: repulsion can stretch segments;
            // re-solve chain constraints and velocities so
            // segment-length invariants hold at substep end.
            let alpha_scale = 1.0 / (h * h);
            for _ in 0..self.knobs.iterations.max(1) {
                for si in 0..active.min(self.strands.len()) {
                    let colliders = self.colliders.clone();
                    let thickness = self.thickness;
                    let strand = &mut self.strands[si];
                    for i in 0..strand.particles.len().saturating_sub(1) {
                        solve_chain_constraint(
                            strand,
                            i,
                            i + 1,
                            strand.segment_length,
                            self.stretch_compliance * alpha_scale,
                        );
                    }
                    strand.particles[0] = strand.root;
                    for collider in &colliders {
                        for i in 1..strand.particles.len() {
                            if let Some((normal, penetration, _)) =
                                collider.contact(strand.particles[i], thickness)
                            {
                                strand.particles[i] =
                                    strand.particles[i] + normal * penetration;
                            }
                        }
                    }
                }
            }
            for si in 0..active.min(self.strands.len()) {
                let strand = &mut self.strands[si];
                for i in 1..strand.particles.len() {
                    strand.velocities[i] =
                        (strand.particles[i] - strand.previous[i]) * (1.0 / h);
                }
            }
        }
    }

    /// Strand-strand self-collision: particles from
    /// different strands (or far apart on the same strand)
    /// closer than `self_collision_distance` repel, roots
    /// pinned. Gives hair volume instead of strands
    /// collapsing into one sheet.
    fn self_collide(&mut self) {
        let distance = self.self_collision_distance;
        if distance <= 0.0 {
            return;
        }
        let active = self.knobs.max_active_strands.min(self.strands.len());
        // Flatten active strand particles with (strand, index).
        let mut flat: Vec<(usize, usize, Vec3)> = Vec::new();
        for (si, strand) in self.strands.iter().enumerate().take(active) {
            for (pi, p) in strand.particles.iter().enumerate() {
                flat.push((si, pi, *p));
            }
        }
        let positions: Vec<Vec3> = flat.iter().map(|f| f.2).collect();
        let pairs = spatial_hash_pairs(&positions, distance);
        let mut resolved = 0usize;
        for (a, b) in pairs {
            let (sa, pa, _) = flat[a];
            let (sb, pb, _) = flat[b];
            if sa == sb && pa.abs_diff(pb) <= 2 {
                continue; // same-strand neighbours
            }
            if pa == 0 || pb == 0 {
                continue; // scalp anchors do not repel strands
            }
            self.cost.self_collision_pairs += 1;
            if resolved >= self.knobs.max_self_pairs {
                self.cost.self_pairs_capped += 1;
                continue;
            }
            let pos_a = self.strands[sa].particles[pa];
            let pos_b = self.strands[sb].particles[pb];
            let delta = pos_a - pos_b;
            let dist = delta.length();
            if dist >= distance {
                continue;
            }
            let wa = if pa == 0 { 0.0 } else { 1.0 };
            let wb = if pb == 0 { 0.0 } else { 1.0 };
            let w_sum = wa + wb;
            if w_sum <= 0.0 {
                continue;
            }
            let normal = if dist > 1e-8 {
                delta * (1.0 / dist)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            // Half-correction per substep: full projection
            // between dense strands flips segments upward.
            let penetration = (distance - dist) * 0.5;
            self.cost.self_collisions += 1;
            resolved += 1;
            let corr_a = normal * (penetration * wa / w_sum);
            let corr_b = normal * (penetration * wb / w_sum);
            self.strands[sa].particles[pa] = pos_a + corr_a;
            self.strands[sb].particles[pb] = pos_b - corr_b;
            self.strands[sa].previous[pa] = self.strands[sa].previous[pa] + corr_a;
            self.strands[sb].previous[pb] = self.strands[sb].previous[pb] - corr_b;
        }
    }

    /// Worst segment stretch ratio error across strands
    /// (0 = exact segment lengths).
    pub fn max_stretch(&self) -> f32 {
        let mut worst = 0.0f32;
        for strand in &self.strands {
            for w in strand.particles.windows(2) {
                let ratio = w[1].distance(w[0]) / strand.segment_length.max(1e-8);
                worst = worst.max((ratio - 1.0).abs());
            }
        }
        worst
    }
    pub fn tip_positions(&self) -> Vec<Vec3> {
        self.strands
            .iter()
            .filter_map(|s| s.particles.last().copied())
            .collect()
    }
    /// Render-strand interpolation between two guide strands
    /// (`t` in [0, 1]): how guide hair becomes dense hair.
    pub fn interpolated_strand(&self, guide_a: usize, guide_b: usize, t: f32) -> Vec<Vec3> {
        let (Some(a), Some(b)) = (self.strands.get(guide_a), self.strands.get(guide_b)) else {
            return Vec::new();
        };
        a.particles
            .iter()
            .zip(&b.particles)
            .map(|(pa, pb)| pa.lerp(*pb, clamp01(t)))
            .collect()
    }
    pub fn state_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for strand in &self.strands {
            h ^= hash_positions(&strand.particles);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}

/// XPBD distance constraint on a hair chain; particle 0 is
/// pinned (inverse mass 0), the rest unit mass. Lambda is
/// not accumulated across iterations within a substep for
/// chains (Gauss-Seidel projection with compliance scaling
/// is the standard hair approximation; segment lengths are
/// verified by `max_stretch`).
fn solve_chain_constraint(
    strand: &mut HairStrand,
    a: usize,
    b: usize,
    rest: f32,
    alpha_tilde: f32,
) {
    let wa = if a == 0 { 0.0 } else { 1.0 };
    let wb = 1.0;
    let delta = strand.particles[a] - strand.particles[b];
    let dist = delta.length();
    if dist < 1e-8 {
        return;
    }
    let n = delta * (1.0 / dist);
    let constraint_value = dist - rest;
    let d_lambda = -constraint_value / (wa + wb + alpha_tilde);
    let correction = n * d_lambda;
    strand.particles[a] = strand.particles[a] + correction * wa;
    strand.particles[b] = strand.particles[b] - correction * wb;
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    fn hanging() -> Cloth {
        Cloth::grid(8, 8, 0.1, Vec3::new(0.0, 2.0, 0.0), true)
    }
    fn run(cloth: &mut Cloth, env: &ClothEnv, frames: usize) {
        for _ in 0..frames {
            cloth.step(DT, env);
        }
    }

    #[test]
    fn pinned_row_never_moves() {
        let mut cloth = hanging();
        let top: Vec<Vec3> = cloth.particles[..8].iter().map(|p| p.position).collect();
        let env = ClothEnv {
            wind: Vec3::new(3.0, 0.0, 2.0),
            ..Default::default()
        };
        run(&mut cloth, &env, 60);
        for (i, p) in cloth.particles[..8].iter().enumerate() {
            assert_eq!(p.position, top[i]);
        }
        assert!(!cloth.any_nan());
    }

    #[test]
    fn unpinned_cloth_falls_and_lands_on_plane() {
        let mut cloth = Cloth::grid(4, 4, 0.1, Vec3::new(0.0, 0.5, 0.0), false);
        cloth.colliders.push(ClothCollider::ground(0.0));
        run(&mut cloth, &ClothEnv::default(), 180);
        assert!(cloth.particles.iter().all(|p| p.position.y >= -1e-6));
        assert!(cloth.centre_of_mass().y < 0.2);
        assert!(cloth.cost.collisions > 0);
    }

    #[test]
    fn hanging_cloth_holds_shape_with_small_stretch() {
        let mut cloth = hanging();
        run(&mut cloth, &ClothEnv::default(), 180);
        let bottom_y = cloth
            .particles
            .iter()
            .map(|p| p.position.y)
            .fold(f32::INFINITY, f32::min);
        assert!(bottom_y > 1.1 && bottom_y < 1.45, "bottom_y={bottom_y}");
        assert!(
            cloth.mean_stretch() < 0.08,
            "stretch={}",
            cloth.mean_stretch()
        );
    }

    #[test]
    fn aerodynamic_wind_deflects_normal_not_parallel() {
        // Cloth faces +Z: wind along +Z (through the cloth)
        // deflects it far more than wind along +X (parallel,
        // edge-on) — the signature of normal-force aero.
        let deflect = |wind: Vec3| {
            let mut cloth = hanging();
            let env = ClothEnv {
                wind,
                ..Default::default()
            };
            run(&mut cloth, &env, 120);
            cloth.centre_of_mass()
        };
        let calm = deflect(Vec3::ZERO);
        let through = deflect(Vec3::new(0.0, 0.0, 6.0));
        let parallel = deflect(Vec3::new(6.0, 0.0, 0.0));
        assert!(through.z > calm.z + 0.1, "through z={}", through.z);
        assert!(
            (parallel.z - calm.z).abs() < through.z - calm.z,
            "parallel wind deflects less in z"
        );
    }

    #[test]
    fn sphere_and_capsule_collision_keep_cloth_out() {
        let mut cloth = Cloth::grid(10, 10, 0.1, Vec3::new(-0.45, 1.6, 0.0), false);
        cloth
            .colliders
            .push(ClothCollider::sphere(Vec3::new(0.0, 0.9, 0.0), 0.35));
        cloth.colliders.push(ClothCollider::capsule(
            Vec3::new(-0.8, 0.3, 0.0),
            Vec3::new(0.8, 0.3, 0.0),
            0.12,
        ));
        cloth.colliders.push(ClothCollider::ground(0.0));
        run(&mut cloth, &ClothEnv::default(), 240);
        for p in &cloth.particles {
            assert!(
                p.position.distance(Vec3::new(0.0, 0.9, 0.0)) >= 0.35 - 0.02,
                "particle inside sphere: {:?}",
                p.position
            );
            assert!(p.position.y >= -1e-6);
        }
        assert!(!cloth.any_nan());
        assert!(
            cloth.mean_stretch() < 0.15,
            "drape stretch {}",
            cloth.mean_stretch()
        );
    }

    #[test]
    fn higher_compliance_stretches_more() {
        let measure = |compliance: f32| {
            let mut cloth = Cloth::grid(2, 10, 0.1, Vec3::new(0.0, 2.0, 0.0), true);
            cloth.set_all_compliance(compliance);
            run(&mut cloth, &ClothEnv::default(), 180);
            cloth
                .particles
                .iter()
                .map(|p| p.position.y)
                .fold(f32::INFINITY, f32::min)
        };
        let rigid_bottom = measure(0.0);
        let stretchy_bottom = measure(0.001);
        assert!(
            stretchy_bottom < rigid_bottom - 0.02,
            "stretchy {stretchy_bottom} vs rigid {rigid_bottom}"
        );
    }

    #[test]
    fn cloth_tears_under_extreme_strain_only() {
        let mut cloth = Cloth::grid(10, 10, 0.1, Vec3::new(0.0, 1.0, 0.0), false);
        cloth.pin(0);
        cloth.pin(9);
        cloth.set_tear_strain(Some(0.6));
        run(&mut cloth, &ClothEnv::default(), 120);
        assert_eq!(cloth.torn_count(), 0, "gravity alone must not tear");
        // Yank the bottom centre hard, repeatedly: a rip opens.
        let bottom = 9 * 10 + 5;
        for _ in 0..40 {
            cloth.displace(bottom, Vec3::new(0.0, -0.08, 0.0));
            cloth.step(DT, &ClothEnv::default());
        }
        assert!(cloth.torn_count() > 0, "expected tearing");
        assert!(!cloth.torn_triangles().is_empty());
        assert_eq!(cloth.cost.torn_constraints, cloth.torn_count() as u64);
    }

    #[test]
    fn mesh_cloth_and_attachment_follow() {
        // Two-triangle quad as an arbitrary mesh.
        let positions = vec![
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.5, 1.0, 0.0),
            Vec3::new(0.5, 0.5, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
        ];
        let mut cloth = Cloth::from_mesh(positions, vec![[0, 1, 2], [0, 2, 3]], 0.0);
        assert!(cloth.constraints.len() >= 5, "edges + bend");
        cloth.attach(0, Vec3::new(0.0, 1.0, 0.0));
        cloth.attach(1, Vec3::new(0.5, 1.0, 0.0));
        // Shoulder anchors move sideways; cloth follows.
        for i in 0..60 {
            let x = i as f32 * 0.01;
            cloth.move_attachment(0, Vec3::new(x, 1.0, 0.0));
            cloth.move_attachment(1, Vec3::new(0.5 + x, 1.0, 0.0));
            cloth.step(DT, &ClothEnv::default());
        }
        assert!((cloth.particles[0].position.x - 0.59).abs() < 1e-6);
        assert!(cloth.centre_of_mass().x > 0.6, "cloth dragged along");
        assert!(!cloth.any_nan());
    }

    #[test]
    fn grid_constraint_counts() {
        let cloth = Cloth::grid(3, 3, 0.1, Vec3::ZERO, false);
        // Structural edges from triangles: 12 grid edges + 4
        // diagonals; shear: 4 second diagonals; bend: shared-
        // edge opposites + skip-one (deduplicated).
        let structural = cloth
            .constraints
            .iter()
            .filter(|c| c.kind == ConstraintKind::Structural)
            .count();
        assert_eq!(structural, 16);
        assert_eq!(cloth.particles.len(), 9);
        assert_eq!(cloth.triangles.len(), 8);
    }

    #[test]
    fn hair_hangs_collides_and_is_deterministic() {
        let build = || {
            let mut hair = Hair::new(64, 12, 0.03, Vec3::new(0.0, 1.7, 0.0), 0.09);
            hair.colliders
                .push(ClothCollider::sphere(Vec3::new(0.0, 1.6, 0.0), 0.11));
            hair
        };
        let mut hair = build();
        for _ in 0..120 {
            hair.step(DT, &ClothEnv::default());
        }
        assert!(hair.max_stretch() < 0.05, "stretch {}", hair.max_stretch());
        for strand in &hair.strands {
            for p in strand.particles.iter().skip(1) {
                assert!(
                    p.distance(Vec3::new(0.0, 1.6, 0.0)) >= 0.109,
                    "hair inside head sphere"
                );
            }
        }
        let mut again = build();
        for _ in 0..120 {
            again.step(DT, &ClothEnv::default());
        }
        assert_eq!(hair.state_hash(), again.state_hash());
    }

    #[test]
    fn hair_tip_lags_head_motion_and_wind_deflects() {
        let mut hair = Hair::new(16, 10, 0.04, Vec3::new(0.0, 1.7, 0.0), 0.05);
        for _ in 0..60 {
            hair.step(DT, &ClothEnv::default());
        }
        for _ in 0..10 {
            hair.move_roots(Vec3::new(0.02, 0.0, 0.0));
            hair.step(DT, &ClothEnv::default());
        }
        let root_x = hair.strands[0].root.x;
        let tip_x = hair.tip_positions()[0].x;
        assert!(tip_x < root_x - 0.05, "tip lags: root {root_x} tip {tip_x}");

        let mut windy = Hair::new(8, 10, 0.04, Vec3::new(0.0, 1.7, 0.0), 0.03);
        let env = ClothEnv {
            wind: Vec3::new(6.0, 0.0, 0.0),
            ..Default::default()
        };
        for _ in 0..240 {
            windy.step(DT, &env);
        }
        assert!(
            windy.tip_positions()[0].x > 0.05,
            "wind tip {}",
            windy.tip_positions()[0].x
        );
    }

    #[test]
    fn hair_stiffness_holds_style() {
        // Shape stiffness + stiff bend: strands stay near
        // their styled (hanging) shape under sideways wind,
        // vs free strands blowing out.
        let run_hair = |shape: f32, bend: f32| {
            let mut hair = Hair::new(8, 10, 0.04, Vec3::new(0.0, 1.7, 0.0), 0.03);
            hair.shape_stiffness = shape;
            hair.bend_compliance = bend;
            let env = ClothEnv {
                wind: Vec3::new(8.0, 0.0, 0.0),
                ..Default::default()
            };
            for _ in 0..240 {
                hair.step(DT, &env);
            }
            hair.tip_positions()[0].x
        };
        let free = run_hair(0.0, 1e-3);
        let styled = run_hair(1.0, 0.0);
        assert!(
            styled < free - 0.05,
            "styled tip {styled} should resist wind vs free {free}"
        );
        // Guide interpolation midpoint.
        let hair = Hair::new(4, 6, 0.04, Vec3::new(0.0, 1.7, 0.0), 0.05);
        let mid = hair.interpolated_strand(0, 1, 0.5);
        assert_eq!(mid.len(), 7);
        let expect = hair.strands[0].particles[6].lerp(hair.strands[1].particles[6], 0.5);
        assert!(mid[6].distance(expect) < 1e-6);
    }

    #[test]
    fn tier_knobs_and_cost_counters() {
        let (t0, t1, t2) = (knobs_for_tier(0), knobs_for_tier(1), knobs_for_tier(2));
        assert!(t0.substeps < t1.substeps && t1.substeps < t2.substeps);
        assert!(t0.max_active_strands < t2.max_active_strands);

        // Tier 0 caps active hair strands; the rest follow roots.
        let mut hair = Hair::new(64, 8, 0.04, Vec3::new(0.0, 1.7, 0.0), 0.09);
        hair.set_tier(0);
        hair.knobs.max_active_strands = 8;
        for _ in 0..30 {
            hair.step(DT, &ClothEnv::default());
        }
        assert!(hair.cost.kinematic_strands > 0);
        assert!(hair.cost.active_strands > 0);
        // Kinematic strands sit exactly at their rest shape.
        let strand = &hair.strands[63];
        assert!(strand.particles[8].distance(strand.root + Vec3::new(0.0, -0.32, 0.0)) < 1e-6);

        let mut cloth = hanging();
        run(&mut cloth, &ClothEnv::default(), 10);
        assert_eq!(cloth.cost.steps, 10);
        assert!(cloth.cost.constraint_solves > 0);
        assert!(cloth.cost.active_particles > 0);
    }

    #[test]
    fn cloth_self_collision_keeps_folded_sheet_apart() {
        // Fold a sheet onto itself: displace the bottom half
        // up through the top half, then let it settle under
        // no gravity. Self-collision must keep non-neighbour
        // particles separated instead of interpenetrating.
        let mut cloth = Cloth::grid(10, 10, 0.1, Vec3::new(0.0, 1.0, 0.0), true);
        assert!(cloth.self_collision_distance > 0.04);
        for row in 5..10 {
            for col in 0..10 {
                let i = row * 10 + col;
                // Fold upward: bottom rows land on top rows.
                cloth.particles[i].position.y = 1.0 - (9 - row) as f32 * 0.1;
                cloth.particles[i].position.z = 0.001;
                cloth.particles[i].previous = cloth.particles[i].position;
            }
        }
        let env = ClothEnv {
            gravity: Vec3::ZERO,
            wind: Vec3::ZERO,
            air_density: 1.2,
        };
        for _ in 0..240 {
            cloth.step(DT, &env);
        }
        assert!(!cloth.any_nan());
        assert!(cloth.cost.self_collisions > 0, "self-collision ran");
        let min_d = cloth.min_self_distance();
        assert!(
            min_d > cloth.self_collision_distance * 0.5,
            "fold separation {min_d} vs distance {}",
            cloth.self_collision_distance
        );
        // Tier 0 declares it off.
        assert!(!knobs_for_tier(0).self_collision);
        assert!(knobs_for_tier(1).self_collision);
    }

    #[test]
    fn cloth_rest_sheet_does_not_self_repel() {
        // Hanging sheet at rest: neighbours excluded, no
        // explosion, stretch stays small.
        let mut cloth = hanging();
        let env = ClothEnv::default();
        run(&mut cloth, &env, 240);
        assert!(!cloth.any_nan());
        assert!(cloth.mean_stretch() < 0.05, "stretch {}", cloth.mean_stretch());
    }

    #[test]
    fn hair_strands_repel_and_keep_volume() {
        // Dense patch: roots closer than the self-collision
        // distance; strands must spread instead of merging.
        let mut hair = Hair::new(24, 8, 0.05, Vec3::new(0.0, 1.7, 0.0), 0.05);
        hair.self_collision_distance = 0.03;
        let env = ClothEnv::default();
        for _ in 0..240 {
            hair.step(DT, &env);
        }
        assert!(hair.cost.self_collisions > 0, "strand repulsion ran");
        assert!(hair.max_stretch() < 0.1, "stretch {}", hair.max_stretch());
        // Tips spread wider than the root patch.
        let tips = hair.tip_positions();
        let spread = tips
            .iter()
            .map(|t| (t.x * t.x + t.z * t.z).sqrt())
            .fold(0.0f32, f32::max);
        assert!(spread > 0.05, "tip spread {spread}");
        assert!(tips.iter().all(|t| t.y.is_finite() && t.y < 1.7));
    }
}
