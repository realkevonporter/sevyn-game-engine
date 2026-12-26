//! Rigid-body physics (2026-12-26): the real dynamics layer
//! next to physics.rs (Runner physics-lite, unchanged).
//!
//! - Static / dynamic / kinematic bodies with mass, diagonal
//!   local inertia (derived from the shape), gravity, linear +
//!   angular velocity, damping, sleeping/wake.
//! - Shapes: sphere, box (OBB), capsule, compound of primitives.
//! - Broadphase: spatial hash over world AABBs (oversized bodies
//!   pair against everything), deterministic pair order.
//! - Narrowphase manifolds for every primitive pair (box-box is
//!   SAT with inside-vertex contact points, so stacks get a
//!   stable multi-point manifold).
//! - Sequential-impulse solver: normal impulse with restitution
//!   + Baumgarte bias, Coulomb friction (accumulated, clamped),
//!   positional correction, substeps inside a deterministic
//!   fixed step.
//! - Joints: distance (rigid or min/max range), ball-socket,
//!   hinge with angle limits + motor.
//! - CCD: swept-AABB time-of-impact clamp for fast bodies, so a
//!   projectile cannot tunnel through a thin wall in one step.
//! - Raycast + overlap queries, trigger volumes, contact /
//!   trigger begin-end events, collision groups/masks.
//!
//! Zero dependencies, no hash-map iteration order anywhere in
//! the step (BTreeMap/BTreeSet + id order), so the same inputs
//! replay bit-identically — `checksum()` proves it in tests.
//! Honest limits: CCD is swept-AABB (conservative for rotated
//! boxes/capsules), capsule-box narrowphase is an alternating-
//! projection closest point (accurate, not analytic), inertia
//! is diagonal in local space (no full tensor for compounds),
//! and there is no warm-starting across steps (substeps +
//! iterations carry stack stability instead).

use std::collections::{BTreeMap, BTreeSet};

use crate::physics::Aabb;

pub type Vec3 = [f32; 3];
/// Quaternion [x, y, z, w].
pub type Quat = [f32; 4];
pub const QUAT_IDENTITY: Quat = [0.0, 0.0, 0.0, 1.0];

pub fn v_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn v_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn v_scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn v_dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn v_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn v_len(a: Vec3) -> f32 {
    v_dot(a, a).sqrt()
}
pub fn v_norm(a: Vec3) -> Vec3 {
    let l = v_len(a);
    if l < 1e-12 {
        [0.0; 3]
    } else {
        v_scale(a, 1.0 / l)
    }
}

pub fn quat_from_axis_angle(axis: Vec3, angle: f32) -> Quat {
    let a = v_norm(axis);
    let s = (angle * 0.5).sin();
    [a[0] * s, a[1] * s, a[2] * s, (angle * 0.5).cos()]
}
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}
pub fn quat_conj(q: Quat) -> Quat {
    [-q[0], -q[1], -q[2], q[3]]
}
pub fn quat_norm(q: Quat) -> Quat {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l < 1e-12 {
        QUAT_IDENTITY
    } else {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    }
}
pub fn quat_rotate(q: Quat, v: Vec3) -> Vec3 {
    let u = [q[0], q[1], q[2]];
    let t = v_scale(v_cross(u, v), 2.0);
    v_add(v_add(v, v_scale(t, q[3])), v_cross(u, t))
}
/// Local axes (columns) of an orientation, world space.
pub fn quat_axes(q: Quat) -> [Vec3; 3] {
    [
        quat_rotate(q, [1.0, 0.0, 0.0]),
        quat_rotate(q, [0.0, 1.0, 0.0]),
        quat_rotate(q, [0.0, 0.0, 1.0]),
    ]
}

// ---------------------------------------------------------------- shapes

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShapePrimitive {
    Sphere {
        radius: f32,
    },
    /// Half extents.
    Box {
        half: Vec3,
    },
    /// Axis is local +Y; `half_height` is the cylindrical
    /// half-length (total height = 2*(half_height+radius)).
    Capsule {
        radius: f32,
        half_height: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompoundChild {
    pub primitive: ShapePrimitive,
    pub offset: Vec3,
    pub rotation: Quat,
}

impl CompoundChild {
    pub fn new(primitive: ShapePrimitive, offset: Vec3) -> Self {
        CompoundChild {
            primitive,
            offset,
            rotation: QUAT_IDENTITY,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Sphere { radius: f32 },
    Box { half: Vec3 },
    Capsule { radius: f32, half_height: f32 },
    Compound(Vec<CompoundChild>),
}

impl Shape {
    pub fn sphere(radius: f32) -> Shape {
        Shape::Sphere { radius }
    }
    pub fn box_half(half: Vec3) -> Shape {
        Shape::Box { half }
    }
    pub fn box_size(size: Vec3) -> Shape {
        Shape::Box {
            half: v_scale(size, 0.5),
        }
    }
    pub fn capsule(radius: f32, half_height: f32) -> Shape {
        Shape::Capsule {
            radius,
            half_height,
        }
    }
    fn primitives(&self) -> Vec<CompoundChild> {
        match self {
            Shape::Sphere { radius } => vec![CompoundChild::new(
                ShapePrimitive::Sphere { radius: *radius },
                [0.0; 3],
            )],
            Shape::Box { half } => vec![CompoundChild::new(
                ShapePrimitive::Box { half: *half },
                [0.0; 3],
            )],
            Shape::Capsule {
                radius,
                half_height,
            } => vec![CompoundChild::new(
                ShapePrimitive::Capsule {
                    radius: *radius,
                    half_height: *half_height,
                },
                [0.0; 3],
            )],
            Shape::Compound(children) => children.clone(),
        }
    }
    pub fn bounding_radius(&self) -> f32 {
        self.primitives()
            .iter()
            .map(|c| v_len(c.offset) + primitive_radius(&c.primitive))
            .fold(0.0f32, f32::max)
    }
    /// Diagonal local inertia for `mass` (compound children share
    /// mass by volume, parallel-axis term included).
    pub fn inertia(&self, mass: f32) -> Vec3 {
        let children = self.primitives();
        let total_vol: f32 = children
            .iter()
            .map(|c| primitive_volume(&c.primitive))
            .sum();
        let mut inertia = [0.0f32; 3];
        for c in &children {
            let m = if total_vol > 0.0 {
                mass * primitive_volume(&c.primitive) / total_vol
            } else {
                mass / children.len().max(1) as f32
            };
            let local = primitive_inertia(&c.primitive, m);
            // Rotate the diagonal approximately: exact for axis
            // permutations, a blend otherwise (documented limit).
            let axes = quat_axes(c.rotation);
            for i in 0..3 {
                let mut v = 0.0;
                for j in 0..3 {
                    v += local[j] * axes[j][i] * axes[j][i];
                }
                let d2 = v_dot(c.offset, c.offset) - c.offset[i] * c.offset[i];
                inertia[i] += v + m * d2.max(0.0);
            }
        }
        [
            inertia[0].max(1e-6),
            inertia[1].max(1e-6),
            inertia[2].max(1e-6),
        ]
    }
}

fn primitive_radius(p: &ShapePrimitive) -> f32 {
    match *p {
        ShapePrimitive::Sphere { radius } => radius,
        ShapePrimitive::Box { half } => v_len(half),
        ShapePrimitive::Capsule {
            radius,
            half_height,
        } => radius + half_height,
    }
}
fn primitive_volume(p: &ShapePrimitive) -> f32 {
    match *p {
        ShapePrimitive::Sphere { radius } => 4.188_79 * radius * radius * radius,
        ShapePrimitive::Box { half } => 8.0 * half[0] * half[1] * half[2],
        ShapePrimitive::Capsule {
            radius,
            half_height,
        } => {
            std::f32::consts::PI * radius * radius * 2.0 * half_height
                + 4.188_79 * radius * radius * radius
        }
    }
}
fn primitive_inertia(p: &ShapePrimitive, m: f32) -> Vec3 {
    match *p {
        ShapePrimitive::Sphere { radius } => {
            let i = 0.4 * m * radius * radius;
            [i, i, i]
        }
        ShapePrimitive::Box { half } => {
            let (x, y, z) = (2.0 * half[0], 2.0 * half[1], 2.0 * half[2]);
            [
                m * (y * y + z * z) / 12.0,
                m * (x * x + z * z) / 12.0,
                m * (x * x + y * y) / 12.0,
            ]
        }
        ShapePrimitive::Capsule {
            radius,
            half_height,
        } => {
            // Cylinder + sphere blend about the Y axis.
            let iy = 0.5 * m * radius * radius;
            let ixz = m * (3.0 * radius * radius + 4.0 * half_height * half_height) / 12.0
                + 0.4 * m * radius * radius;
            [ixz, iy.max(1e-6), ixz]
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Collider {
    pub shape: Shape,
    pub friction: f32,
    pub restitution: f32,
    /// Triggers generate events, never solver response.
    pub is_trigger: bool,
    /// Collision filtering: a pair collides when
    /// (a.groups & b.mask) != 0 && (b.groups & a.mask) != 0.
    pub groups: u32,
    pub mask: u32,
}

impl Collider {
    pub fn new(shape: Shape) -> Self {
        Collider {
            shape,
            friction: 0.5,
            restitution: 0.0,
            is_trigger: false,
            groups: u32::MAX,
            mask: u32::MAX,
        }
    }
    pub fn with_material(mut self, friction: f32, restitution: f32) -> Self {
        self.friction = friction.max(0.0);
        self.restitution = restitution.clamp(0.0, 1.0);
        self
    }
    pub fn trigger(mut self) -> Self {
        self.is_trigger = true;
        self
    }
}

// ---------------------------------------------------------------- bodies

pub type BodyId = u32;
pub type JointId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Static,
    Dynamic,
    /// Moves by its velocity, infinite mass: pushes dynamics,
    /// is never pushed (moving platforms, doors, traffic on rails).
    Kinematic,
}

#[derive(Clone, Debug)]
pub struct BodyDesc {
    pub kind: BodyKind,
    pub position: Vec3,
    pub orientation: Quat,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub collider: Collider,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    /// Swept-AABB CCD (also auto-enabled when a step's travel
    /// exceeds the bounding radius).
    pub ccd: bool,
    pub can_sleep: bool,
    pub user_data: u64,
}

impl BodyDesc {
    fn base(kind: BodyKind, shape: Shape, position: Vec3) -> Self {
        BodyDesc {
            kind,
            position,
            orientation: QUAT_IDENTITY,
            velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            mass: 1.0,
            collider: Collider::new(shape),
            linear_damping: 0.0,
            angular_damping: 0.05,
            gravity_scale: 1.0,
            ccd: false,
            can_sleep: true,
            user_data: 0,
        }
    }
    pub fn dynamic(shape: Shape, position: Vec3) -> Self {
        Self::base(BodyKind::Dynamic, shape, position)
    }
    pub fn static_body(shape: Shape, position: Vec3) -> Self {
        Self::base(BodyKind::Static, shape, position)
    }
    pub fn kinematic(shape: Shape, position: Vec3) -> Self {
        Self::base(BodyKind::Kinematic, shape, position)
    }
    pub fn with_mass(mut self, mass: f32) -> Self {
        self.mass = mass.max(1e-4);
        self
    }
    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        self.velocity = velocity;
        self
    }
    pub fn with_material(mut self, friction: f32, restitution: f32) -> Self {
        self.collider = self.collider.with_material(friction, restitution);
        self
    }
    pub fn with_ccd(mut self) -> Self {
        self.ccd = true;
        self
    }
}

#[derive(Clone, Debug)]
pub struct Body {
    pub id: BodyId,
    pub kind: BodyKind,
    pub position: Vec3,
    pub orientation: Quat,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub collider: Collider,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub ccd: bool,
    pub can_sleep: bool,
    pub sleeping: bool,
    pub user_data: u64,
    inv_mass: f32,
    inv_inertia: Vec3,
    force: Vec3,
    torque: Vec3,
    sleep_timer: f32,
}

impl Body {
    pub fn is_dynamic(&self) -> bool {
        self.kind == BodyKind::Dynamic
    }
    /// World AABB of every primitive.
    pub fn aabb(&self) -> Aabb {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for prim in self.world_primitives() {
            let b = prim.aabb();
            for i in 0..3 {
                min[i] = min[i].min(b.min[i]);
                max[i] = max[i].max(b.max[i]);
            }
        }
        Aabb { min, max }
    }
    pub fn bounding_radius(&self) -> f32 {
        self.collider.shape.bounding_radius()
    }
    pub fn local_to_world(&self, local: Vec3) -> Vec3 {
        v_add(self.position, quat_rotate(self.orientation, local))
    }
    pub fn world_to_local(&self, world: Vec3) -> Vec3 {
        quat_rotate(quat_conj(self.orientation), v_sub(world, self.position))
    }
    pub fn velocity_at(&self, world_point: Vec3) -> Vec3 {
        let r = v_sub(world_point, self.position);
        v_add(self.velocity, v_cross(self.angular_velocity, r))
    }
    pub fn wake(&mut self) {
        self.sleeping = false;
        self.sleep_timer = 0.0;
    }
    fn eff_inv_mass(&self) -> f32 {
        if self.is_dynamic() && !self.sleeping {
            self.inv_mass
        } else {
            0.0
        }
    }
    /// World-space inverse inertia applied to a vector.
    fn inv_inertia_world(&self, v: Vec3) -> Vec3 {
        if !self.is_dynamic() || self.sleeping {
            return [0.0; 3];
        }
        let local = quat_rotate(quat_conj(self.orientation), v);
        let scaled = [
            local[0] * self.inv_inertia[0],
            local[1] * self.inv_inertia[1],
            local[2] * self.inv_inertia[2],
        ];
        quat_rotate(self.orientation, scaled)
    }
    fn world_primitives(&self) -> Vec<Prim> {
        self.collider
            .shape
            .primitives()
            .iter()
            .map(|child| {
                let center = self.local_to_world(child.offset);
                let rot = quat_norm(quat_mul(self.orientation, child.rotation));
                match child.primitive {
                    ShapePrimitive::Sphere { radius } => Prim::Sphere {
                        c: center,
                        r: radius,
                    },
                    ShapePrimitive::Box { half } => Prim::Box {
                        c: center,
                        half,
                        axes: quat_axes(rot),
                    },
                    ShapePrimitive::Capsule {
                        radius,
                        half_height,
                    } => {
                        let axis = quat_rotate(rot, [0.0, 1.0, 0.0]);
                        Prim::Capsule {
                            a: v_sub(center, v_scale(axis, half_height)),
                            b: v_add(center, v_scale(axis, half_height)),
                            r: radius,
                        }
                    }
                }
            })
            .collect()
    }
}

// ---------------------------------------------------------------- joints

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointKind {
    /// Keep anchor distance at `rest` (or inside [min, max]
    /// when max > min: a rope/chain link).
    Distance {
        anchor_a: Vec3,
        anchor_b: Vec3,
        rest: f32,
        min: f32,
        max: f32,
    },
    /// Anchors coincide; rotation free (pendulum, ragdoll hip).
    Ball { anchor_a: Vec3, anchor_b: Vec3 },
    /// Anchors coincide and rotation is about `axis_a`/`axis_b`
    /// (local) only, with optional angle limits (radians,
    /// measured from the pose at creation) and a motor.
    Hinge {
        anchor_a: Vec3,
        anchor_b: Vec3,
        axis_a: Vec3,
        axis_b: Vec3,
        min_angle: Option<f32>,
        max_angle: Option<f32>,
        motor_speed: Option<f32>,
        motor_max_impulse: f32,
    },
}

#[derive(Clone, Debug)]
pub struct Joint {
    pub id: JointId,
    pub a: BodyId,
    pub b: BodyId,
    pub kind: JointKind,
    pub enabled: bool,
    /// Hinge angle reference directions (local), captured at
    /// creation so angle 0 is the creation pose.
    hinge_ref_a: Vec3,
    hinge_ref_b: Vec3,
}

// ---------------------------------------------------------------- events

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    ContactBegin,
    ContactEnd,
    TriggerBegin,
    TriggerEnd,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsEvent {
    pub kind: EventKind,
    pub a: BodyId,
    pub b: BodyId,
    pub point: Vec3,
    /// Contact normal, a -> b (zero for End events).
    pub normal: Vec3,
    /// Total normal impulse this step (Begin events).
    pub impulse: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub body: BodyId,
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhysicsStats {
    pub bodies: usize,
    pub awake_dynamic: usize,
    pub sleeping: usize,
    pub joints: usize,
    pub broadphase_pairs: usize,
    pub contacts: usize,
    pub steps: u64,
}

// ---------------------------------------------------------------- narrowphase

#[derive(Clone, Copy, Debug)]
enum Prim {
    Sphere {
        c: Vec3,
        r: f32,
    },
    Box {
        c: Vec3,
        half: Vec3,
        axes: [Vec3; 3],
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        r: f32,
    },
}

impl Prim {
    fn aabb(&self) -> Aabb {
        match *self {
            Prim::Sphere { c, r } => Aabb::new(c, [r, r, r]),
            Prim::Box { c, half, axes } => {
                let mut ext = [0.0f32; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        ext[i] += axes[j][i].abs() * half[j];
                    }
                }
                Aabb::new(c, ext)
            }
            Prim::Capsule { a, b, r } => Aabb {
                min: [a[0].min(b[0]) - r, a[1].min(b[1]) - r, a[2].min(b[2]) - r],
                max: [a[0].max(b[0]) + r, a[1].max(b[1]) + r, a[2].max(b[2]) + r],
            },
        }
    }
}

/// Contacts with penetration >= -SPECULATIVE still generate, so
/// a body resting exactly on a surface (or stopped by CCD just
/// short of it) gets a solver contact instead of sinking first.
const SPECULATIVE: f32 = 0.002;

struct RawContact {
    point: Vec3,
    /// From first body toward second.
    normal: Vec3,
    penetration: f32,
}

fn closest_segment_point(a: Vec3, b: Vec3, p: Vec3) -> (Vec3, f32) {
    let ab = v_sub(b, a);
    let denom = v_dot(ab, ab);
    let t = if denom < 1e-12 {
        0.0
    } else {
        (v_dot(v_sub(p, a), ab) / denom).clamp(0.0, 1.0)
    };
    (v_add(a, v_scale(ab, t)), t)
}

/// Closest points between two segments (Ericson 5.1.9).
fn segment_segment_closest(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = v_sub(q1, p1);
    let d2 = v_sub(q2, p2);
    let r = v_sub(p1, p2);
    let a = v_dot(d1, d1);
    let e = v_dot(d2, d2);
    let f = v_dot(d2, r);
    let (mut s, mut t);
    if a < 1e-12 && e < 1e-12 {
        return (p1, p2);
    } else if a < 1e-12 {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = v_dot(d1, r);
        if e < 1e-12 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = v_dot(d1, d2);
            let denom = a * e - b * b;
            s = if denom > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    (v_add(p1, v_scale(d1, s)), v_add(p2, v_scale(d2, t)))
}

fn sphere_sphere(c1: Vec3, r1: f32, c2: Vec3, r2: f32) -> Option<RawContact> {
    let d = v_sub(c2, c1);
    let dist = v_len(d);
    let pen = r1 + r2 - dist;
    if pen < -SPECULATIVE {
        return None;
    }
    let normal = if dist < 1e-9 {
        [0.0, 1.0, 0.0]
    } else {
        v_scale(d, 1.0 / dist)
    };
    Some(RawContact {
        point: v_add(c1, v_scale(normal, r1 - pen * 0.5)),
        normal,
        penetration: pen,
    })
}

/// Sphere (first) vs box (second): normal points sphere -> box.
fn sphere_box(c: Vec3, r: f32, bc: Vec3, half: Vec3, axes: [Vec3; 3]) -> Option<RawContact> {
    let rel = v_sub(c, bc);
    let local = [
        v_dot(rel, axes[0]),
        v_dot(rel, axes[1]),
        v_dot(rel, axes[2]),
    ];
    let clamped = [
        local[0].clamp(-half[0], half[0]),
        local[1].clamp(-half[1], half[1]),
        local[2].clamp(-half[2], half[2]),
    ];
    if clamped == local {
        // Centre inside the box: exit along the shallowest axis.
        let mut axis = 0;
        let mut depth = f32::INFINITY;
        for i in 0..3 {
            let d = half[i] - local[i].abs();
            if d < depth {
                depth = d;
                axis = i;
            }
        }
        let sign = if local[axis] >= 0.0 { 1.0 } else { -1.0 };
        // Normal sphere->box is into the box, opposite the exit.
        let normal = v_scale(axes[axis], -sign);
        let surface_local = {
            let mut s = local;
            s[axis] = sign * half[axis];
            s
        };
        let point = v_add(
            bc,
            v_add(
                v_scale(axes[0], surface_local[0]),
                v_add(
                    v_scale(axes[1], surface_local[1]),
                    v_scale(axes[2], surface_local[2]),
                ),
            ),
        );
        return Some(RawContact {
            point,
            normal,
            penetration: r + depth,
        });
    }
    let closest = v_add(
        bc,
        v_add(
            v_scale(axes[0], clamped[0]),
            v_add(v_scale(axes[1], clamped[1]), v_scale(axes[2], clamped[2])),
        ),
    );
    let d = v_sub(closest, c);
    let dist = v_len(d);
    let pen = r - dist;
    if pen < -SPECULATIVE {
        return None;
    }
    let normal = if dist < 1e-9 {
        v_scale(axes[1], -1.0)
    } else {
        v_scale(d, 1.0 / dist)
    };
    Some(RawContact {
        point: closest,
        normal,
        penetration: pen,
    })
}

fn flip(mut c: RawContact) -> RawContact {
    c.normal = v_scale(c.normal, -1.0);
    c
}

fn box_box(
    ca: Vec3,
    half_a: Vec3,
    axes_a: [Vec3; 3],
    cb: Vec3,
    half_b: Vec3,
    axes_b: [Vec3; 3],
) -> Vec<RawContact> {
    let d = v_sub(cb, ca);
    let mut candidates: Vec<Vec3> = Vec::new();
    for i in 0..3 {
        candidates.push(axes_a[i]);
        candidates.push(axes_b[i]);
    }
    for i in 0..3 {
        for j in 0..3 {
            let axis = v_cross(axes_a[i], axes_b[j]);
            if v_len(axis) > 1e-4 {
                candidates.push(v_norm(axis));
            }
        }
    }
    let project = |half: Vec3, axes: [Vec3; 3], axis: Vec3| -> f32 {
        half[0] * v_dot(axis, axes[0]).abs()
            + half[1] * v_dot(axis, axes[1]).abs()
            + half[2] * v_dot(axis, axes[2]).abs()
    };
    let mut min_overlap = f32::INFINITY;
    let mut best_axis = [0.0, 1.0, 0.0];
    for axis in candidates {
        let overlap =
            project(half_a, axes_a, axis) + project(half_b, axes_b, axis) - v_dot(d, axis).abs();
        if overlap < -SPECULATIVE {
            return Vec::new();
        }
        if overlap < min_overlap {
            min_overlap = overlap;
            best_axis = axis;
        }
    }
    let normal = if v_dot(best_axis, d) < 0.0 {
        v_scale(best_axis, -1.0)
    } else {
        best_axis
    };
    // Contact points: vertices of each box inside the other
    // (expanded by the speculative slop). Face-face stacks get
    // the full footprint; edge/corner hits get their vertex.
    let inside = |p: Vec3, c: Vec3, half: Vec3, axes: [Vec3; 3]| -> bool {
        let rel = v_sub(p, c);
        (0..3).all(|i| v_dot(rel, axes[i]).abs() <= half[i] + SPECULATIVE)
    };
    let vertices = |c: Vec3, half: Vec3, axes: [Vec3; 3]| -> Vec<Vec3> {
        let mut out = Vec::with_capacity(8);
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                for sz in [-1.0f32, 1.0] {
                    out.push(v_add(
                        c,
                        v_add(
                            v_scale(axes[0], sx * half[0]),
                            v_add(
                                v_scale(axes[1], sy * half[1]),
                                v_scale(axes[2], sz * half[2]),
                            ),
                        ),
                    ));
                }
            }
        }
        out
    };
    let mut points: Vec<Vec3> = Vec::new();
    for p in vertices(ca, half_a, axes_a) {
        if inside(p, cb, half_b, axes_b) {
            points.push(p);
        }
    }
    for p in vertices(cb, half_b, axes_b) {
        if inside(p, ca, half_a, axes_a) {
            points.push(p);
        }
    }
    // Dedup near-identical points (the two faces of a stack).
    let mut deduped: Vec<Vec3> = Vec::new();
    for p in points {
        if !deduped.iter().any(|q| v_len(v_sub(p, *q)) < 0.05) {
            deduped.push(p);
        }
    }
    if deduped.is_empty() {
        // Edge-edge crossing with no vertex inside: midpoint of
        // the support points along the normal.
        let support = |c: Vec3, half: Vec3, axes: [Vec3; 3], dir: Vec3| -> Vec3 {
            let mut p = c;
            for i in 0..3 {
                let s = if v_dot(dir, axes[i]) >= 0.0 {
                    half[i]
                } else {
                    -half[i]
                };
                p = v_add(p, v_scale(axes[i], s));
            }
            p
        };
        let pa = support(ca, half_a, axes_a, normal);
        let pb = support(cb, half_b, axes_b, v_scale(normal, -1.0));
        deduped.push(v_scale(v_add(pa, pb), 0.5));
    }
    deduped
        .into_iter()
        .map(|point| RawContact {
            point,
            normal,
            penetration: min_overlap,
        })
        .collect()
}

fn prim_contacts(a: &Prim, b: &Prim) -> Vec<RawContact> {
    match (*a, *b) {
        (Prim::Sphere { c: c1, r: r1 }, Prim::Sphere { c: c2, r: r2 }) => {
            sphere_sphere(c1, r1, c2, r2).into_iter().collect()
        }
        (Prim::Sphere { c, r }, Prim::Box { c: bc, half, axes }) => {
            sphere_box(c, r, bc, half, axes).into_iter().collect()
        }
        (Prim::Box { c: bc, half, axes }, Prim::Sphere { c, r }) => {
            sphere_box(c, r, bc, half, axes)
                .into_iter()
                .map(flip)
                .collect()
        }
        (
            Prim::Sphere { c, r },
            Prim::Capsule {
                a: ca,
                b: cb,
                r: cr,
            },
        ) => {
            let (closest, _) = closest_segment_point(ca, cb, c);
            sphere_sphere(c, r, closest, cr).into_iter().collect()
        }
        (
            Prim::Capsule {
                a: ca,
                b: cb,
                r: cr,
            },
            Prim::Sphere { c, r },
        ) => {
            let (closest, _) = closest_segment_point(ca, cb, c);
            sphere_sphere(closest, cr, c, r).into_iter().collect()
        }
        (
            Prim::Capsule {
                a: a1,
                b: b1,
                r: r1,
            },
            Prim::Capsule {
                a: a2,
                b: b2,
                r: r2,
            },
        ) => {
            let (p1, p2) = segment_segment_closest(a1, b1, a2, b2);
            sphere_sphere(p1, r1, p2, r2).into_iter().collect()
        }
        (Prim::Capsule { a: ca, b: cb, r }, Prim::Box { c: bc, half, axes }) => {
            capsule_box(ca, cb, r, bc, half, axes).into_iter().collect()
        }
        (Prim::Box { c: bc, half, axes }, Prim::Capsule { a: ca, b: cb, r }) => {
            capsule_box(ca, cb, r, bc, half, axes)
                .into_iter()
                .map(flip)
                .collect()
        }
        (
            Prim::Box {
                c: ca,
                half: ha,
                axes: aa,
            },
            Prim::Box {
                c: cb,
                half: hb,
                axes: ab,
            },
        ) => box_box(ca, ha, aa, cb, hb, ab),
    }
}

/// Capsule (first) vs box (second) via alternating projection
/// between the capsule segment and the box, then a sphere test
/// at the closest segment point.
fn capsule_box(
    ca: Vec3,
    cb: Vec3,
    r: f32,
    bc: Vec3,
    half: Vec3,
    axes: [Vec3; 3],
) -> Option<RawContact> {
    let mut t = 0.5f32;
    for _ in 0..10 {
        let p = v_add(ca, v_scale(v_sub(cb, ca), t));
        let rel = v_sub(p, bc);
        let local = [
            v_dot(rel, axes[0]),
            v_dot(rel, axes[1]),
            v_dot(rel, axes[2]),
        ];
        let clamped = [
            local[0].clamp(-half[0], half[0]),
            local[1].clamp(-half[1], half[1]),
            local[2].clamp(-half[2], half[2]),
        ];
        let q = v_add(
            bc,
            v_add(
                v_scale(axes[0], clamped[0]),
                v_add(v_scale(axes[1], clamped[1]), v_scale(axes[2], clamped[2])),
            ),
        );
        let (_, nt) = closest_segment_point(ca, cb, q);
        if (nt - t).abs() < 1e-5 {
            t = nt;
            break;
        }
        t = nt;
    }
    let p = v_add(ca, v_scale(v_sub(cb, ca), t));
    sphere_box(p, r, bc, half, axes)
}

/// Distance from a point to a primitive surface (negative
/// inside). Used by overlap queries.
fn prim_point_distance(p: &Prim, point: Vec3) -> f32 {
    match *p {
        Prim::Sphere { c, r } => v_len(v_sub(point, c)) - r,
        Prim::Capsule { a, b, r } => {
            let (closest, _) = closest_segment_point(a, b, point);
            v_len(v_sub(point, closest)) - r
        }
        Prim::Box { c, half, axes } => {
            let rel = v_sub(point, c);
            let local = [
                v_dot(rel, axes[0]),
                v_dot(rel, axes[1]),
                v_dot(rel, axes[2]),
            ];
            let outside = [
                (local[0].abs() - half[0]).max(0.0),
                (local[1].abs() - half[1]).max(0.0),
                (local[2].abs() - half[2]).max(0.0),
            ];
            let d_out = v_len(outside);
            if d_out > 0.0 {
                d_out
            } else {
                -((half[0] - local[0].abs())
                    .min(half[1] - local[1].abs())
                    .min(half[2] - local[2].abs()))
            }
        }
    }
}

/// Ray vs primitive: (distance, normal) of the first hit.
fn prim_raycast(p: &Prim, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
    match *p {
        Prim::Sphere { c, r } => ray_sphere(origin, dir, c, r, max_dist),
        Prim::Box { c, half, axes } => {
            let rel = v_sub(origin, c);
            let o = [
                v_dot(rel, axes[0]),
                v_dot(rel, axes[1]),
                v_dot(rel, axes[2]),
            ];
            let d = [
                v_dot(dir, axes[0]),
                v_dot(dir, axes[1]),
                v_dot(dir, axes[2]),
            ];
            let mut t_enter = 0.0f32;
            let mut t_exit = max_dist;
            let mut hit_axis = 0usize;
            let mut hit_sign = -1.0f32;
            for i in 0..3 {
                if d[i].abs() < 1e-12 {
                    if o[i].abs() > half[i] {
                        return None;
                    }
                    continue;
                }
                let mut t1 = (-half[i] - o[i]) / d[i];
                let mut t2 = (half[i] - o[i]) / d[i];
                let mut sign = -1.0f32;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                    sign = 1.0;
                }
                if t1 > t_enter {
                    t_enter = t1;
                    hit_axis = i;
                    hit_sign = sign;
                }
                t_exit = t_exit.min(t2);
                if t_enter > t_exit {
                    return None;
                }
            }
            if t_enter > max_dist {
                return None;
            }
            Some((t_enter, v_scale(axes[hit_axis], hit_sign)))
        }
        Prim::Capsule { a, b, r } => {
            // Caps (spheres) + cylindrical body.
            let mut best: Option<(f32, Vec3)> = None;
            for cap in [a, b] {
                if let Some(hit) = ray_sphere(origin, dir, cap, r, max_dist) {
                    if best.map_or(true, |(bt, _)| hit.0 < bt) {
                        best = Some(hit);
                    }
                }
            }
            let axis = v_sub(b, a);
            let axis_len = v_len(axis);
            if axis_len > 1e-9 {
                let u = v_scale(axis, 1.0 / axis_len);
                let oc = v_sub(origin, a);
                let d_perp = v_sub(dir, v_scale(u, v_dot(dir, u)));
                let o_perp = v_sub(oc, v_scale(u, v_dot(oc, u)));
                let qa = v_dot(d_perp, d_perp);
                if qa > 1e-12 {
                    let qb = 2.0 * v_dot(o_perp, d_perp);
                    let qc = v_dot(o_perp, o_perp) - r * r;
                    let disc = qb * qb - 4.0 * qa * qc;
                    if disc >= 0.0 {
                        let t = (-qb - disc.sqrt()) / (2.0 * qa);
                        if t >= 0.0 && t <= max_dist {
                            let hit_point = v_add(origin, v_scale(dir, t));
                            let along = v_dot(v_sub(hit_point, a), u);
                            if (0.0..=axis_len).contains(&along) {
                                let radial = v_sub(hit_point, v_add(a, v_scale(u, along)));
                                let hit = (t, v_norm(radial));
                                if best.map_or(true, |(bt, _)| hit.0 < bt) {
                                    best = Some(hit);
                                }
                            }
                        }
                    }
                }
            }
            best
        }
    }
}

fn ray_sphere(origin: Vec3, dir: Vec3, c: Vec3, r: f32, max_dist: f32) -> Option<(f32, Vec3)> {
    let oc = v_sub(origin, c);
    let b = v_dot(oc, dir);
    let cc = v_dot(oc, oc) - r * r;
    let disc = b * b - cc;
    if disc < 0.0 {
        return None;
    }
    let sqrt_disc = disc.sqrt();
    let mut t = -b - sqrt_disc;
    if t < 0.0 {
        t = -b + sqrt_disc;
        if t < 0.0 {
            return None;
        }
    }
    if t > max_dist {
        return None;
    }
    let point = v_add(origin, v_scale(dir, t));
    Some((t, v_norm(v_sub(point, c))))
}

// ---------------------------------------------------------------- world

struct SolverContact {
    a: BodyId,
    b: BodyId,
    point: Vec3,
    normal: Vec3,
    penetration: f32,
    friction: f32,
    /// Target separating velocity along the normal.
    velocity_target: f32,
    normal_mass: f32,
    normal_impulse: f32,
    tangent_impulse: Vec3,
}

pub struct PhysicsWorld {
    pub gravity: Vec3,
    pub fixed_dt: f32,
    pub substeps: u32,
    pub solver_iterations: u32,
    bodies: Vec<Option<Body>>,
    joints: Vec<Option<Joint>>,
    accumulator: f32,
    events: Vec<PhysicsEvent>,
    prev_solid: BTreeSet<(BodyId, BodyId)>,
    prev_trigger: BTreeSet<(BodyId, BodyId)>,
    step_count: u64,
    last_broadphase_pairs: usize,
    last_contacts: usize,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    pub fn new() -> Self {
        PhysicsWorld {
            gravity: [0.0, -9.81, 0.0],
            fixed_dt: 1.0 / 60.0,
            substeps: 4,
            solver_iterations: 10,
            bodies: Vec::new(),
            joints: Vec::new(),
            accumulator: 0.0,
            events: Vec::new(),
            prev_solid: BTreeSet::new(),
            prev_trigger: BTreeSet::new(),
            step_count: 0,
            last_broadphase_pairs: 0,
            last_contacts: 0,
        }
    }

    pub fn add_body(&mut self, desc: BodyDesc) -> BodyId {
        let id = match self.bodies.iter().position(|b| b.is_none()) {
            Some(i) => i as BodyId,
            None => {
                self.bodies.push(None);
                (self.bodies.len() - 1) as BodyId
            }
        };
        let mass = desc.mass.max(1e-4);
        let inertia = desc.collider.shape.inertia(mass);
        self.bodies[id as usize] = Some(Body {
            id,
            kind: desc.kind,
            position: desc.position,
            orientation: quat_norm(desc.orientation),
            velocity: desc.velocity,
            angular_velocity: desc.angular_velocity,
            mass,
            collider: desc.collider,
            linear_damping: desc.linear_damping,
            angular_damping: desc.angular_damping,
            gravity_scale: desc.gravity_scale,
            ccd: desc.ccd,
            can_sleep: desc.can_sleep,
            sleeping: false,
            user_data: desc.user_data,
            inv_mass: 1.0 / mass,
            inv_inertia: [1.0 / inertia[0], 1.0 / inertia[1], 1.0 / inertia[2]],
            force: [0.0; 3],
            torque: [0.0; 3],
            sleep_timer: 0.0,
        });
        id
    }

    pub fn remove_body(&mut self, id: BodyId) {
        if let Some(slot) = self.bodies.get_mut(id as usize) {
            *slot = None;
        }
        for joint in self.joints.iter_mut() {
            if let Some(j) = joint {
                if j.a == id || j.b == id {
                    *joint = None;
                }
            }
        }
        self.prev_solid.retain(|(a, b)| *a != id && *b != id);
        self.prev_trigger.retain(|(a, b)| *a != id && *b != id);
    }

    pub fn body(&self, id: BodyId) -> Option<&Body> {
        self.bodies.get(id as usize).and_then(|b| b.as_ref())
    }
    pub fn body_mut(&mut self, id: BodyId) -> Option<&mut Body> {
        self.bodies.get_mut(id as usize).and_then(|b| b.as_mut())
    }
    pub fn body_ids(&self) -> Vec<BodyId> {
        self.bodies
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.as_ref().map(|_| i as BodyId))
            .collect()
    }

    pub fn add_joint(&mut self, a: BodyId, b: BodyId, kind: JointKind) -> JointId {
        let id = match self.joints.iter().position(|j| j.is_none()) {
            Some(i) => i as JointId,
            None => {
                self.joints.push(None);
                (self.joints.len() - 1) as JointId
            }
        };
        // Hinge angle reference: a world direction perpendicular
        // to the axis at creation, stored in each body's frame.
        let (mut ref_a, mut ref_b) = ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        if let JointKind::Hinge { axis_a, .. } = kind {
            if let (Some(ba), Some(bb)) = (self.body(a), self.body(b)) {
                let axis_world = v_norm(quat_rotate(ba.orientation, axis_a));
                let seed = if axis_world[1].abs() < 0.9 {
                    [0.0, 1.0, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let ref_world = v_norm(v_sub(seed, v_scale(axis_world, v_dot(seed, axis_world))));
                ref_a = quat_rotate(quat_conj(ba.orientation), ref_world);
                ref_b = quat_rotate(quat_conj(bb.orientation), ref_world);
            }
        }
        self.joints[id as usize] = Some(Joint {
            id,
            a,
            b,
            kind,
            enabled: true,
            hinge_ref_a: ref_a,
            hinge_ref_b: ref_b,
        });
        id
    }

    pub fn remove_joint(&mut self, id: JointId) {
        if let Some(slot) = self.joints.get_mut(id as usize) {
            *slot = None;
        }
    }
    pub fn joint(&self, id: JointId) -> Option<&Joint> {
        self.joints.get(id as usize).and_then(|j| j.as_ref())
    }

    /// Current hinge angle (radians from creation pose), if the
    /// joint is a hinge.
    pub fn hinge_angle(&self, id: JointId) -> Option<f32> {
        let joint = self.joint(id)?;
        let (axis_a, ..) = match joint.kind {
            JointKind::Hinge { axis_a, .. } => (axis_a,),
            _ => return None,
        };
        let ba = self.body(joint.a)?;
        let bb = self.body(joint.b)?;
        let axis = v_norm(quat_rotate(ba.orientation, axis_a));
        let ra = quat_rotate(ba.orientation, joint.hinge_ref_a);
        let rb = quat_rotate(bb.orientation, joint.hinge_ref_b);
        let ra = v_norm(v_sub(ra, v_scale(axis, v_dot(ra, axis))));
        let rb = v_norm(v_sub(rb, v_scale(axis, v_dot(rb, axis))));
        Some(v_dot(axis, v_cross(ra, rb)).atan2(v_dot(ra, rb)))
    }

    pub fn apply_force(&mut self, id: BodyId, force: Vec3) {
        if let Some(b) = self.body_mut(id) {
            b.wake();
            b.force = v_add(b.force, force);
        }
    }
    pub fn apply_torque(&mut self, id: BodyId, torque: Vec3) {
        if let Some(b) = self.body_mut(id) {
            b.wake();
            b.torque = v_add(b.torque, torque);
        }
    }
    /// Impulse at a world point (centre when None).
    pub fn apply_impulse(&mut self, id: BodyId, impulse: Vec3, at: Option<Vec3>) {
        if let Some(b) = self.body_mut(id) {
            if !b.is_dynamic() {
                return;
            }
            b.wake();
            b.velocity = v_add(b.velocity, v_scale(impulse, b.inv_mass));
            if let Some(point) = at {
                let r = v_sub(point, b.position);
                let angular = b.inv_inertia_world(v_cross(r, impulse));
                b.angular_velocity = v_add(b.angular_velocity, angular);
            }
        }
    }
    pub fn set_velocity(&mut self, id: BodyId, velocity: Vec3) {
        if let Some(b) = self.body_mut(id) {
            b.wake();
            b.velocity = velocity;
        }
    }

    /// Advance by a frame delta in deterministic fixed steps.
    /// Returns how many fixed steps ran. Excess time beyond 8
    /// steps is dropped (spiral-of-death guard, documented).
    pub fn step(&mut self, frame_dt: f32) -> u32 {
        if frame_dt <= 0.0 || !frame_dt.is_finite() {
            return 0;
        }
        self.accumulator += frame_dt;
        let mut steps = 0;
        while self.accumulator >= self.fixed_dt && steps < 8 {
            self.step_fixed();
            self.accumulator -= self.fixed_dt;
            steps += 1;
        }
        if steps == 8 {
            self.accumulator = 0.0;
        }
        steps
    }

    /// One fixed step (substeps inside). Events accumulate;
    /// drain with `take_events`.
    pub fn step_fixed(&mut self) {
        let dt = self.fixed_dt / self.substeps.max(1) as f32;
        let mut solid_now: BTreeSet<(BodyId, BodyId)> = BTreeSet::new();
        let mut trigger_now: BTreeSet<(BodyId, BodyId)> = BTreeSet::new();
        let mut begin_info: BTreeMap<(BodyId, BodyId), (Vec3, Vec3, f32)> = BTreeMap::new();
        for _ in 0..self.substeps.max(1) {
            self.substep(dt, &mut solid_now, &mut trigger_now, &mut begin_info);
        }
        self.step_count += 1;
        for pair in solid_now.difference(&self.prev_solid) {
            let (point, normal, impulse) =
                begin_info
                    .get(pair)
                    .copied()
                    .unwrap_or(([0.0; 3], [0.0, 1.0, 0.0], 0.0));
            self.events.push(PhysicsEvent {
                kind: EventKind::ContactBegin,
                a: pair.0,
                b: pair.1,
                point,
                normal,
                impulse,
            });
        }
        for pair in self.prev_solid.difference(&solid_now) {
            self.events.push(PhysicsEvent {
                kind: EventKind::ContactEnd,
                a: pair.0,
                b: pair.1,
                point: [0.0; 3],
                normal: [0.0; 3],
                impulse: 0.0,
            });
        }
        for pair in trigger_now.difference(&self.prev_trigger) {
            self.events.push(PhysicsEvent {
                kind: EventKind::TriggerBegin,
                a: pair.0,
                b: pair.1,
                point: [0.0; 3],
                normal: [0.0; 3],
                impulse: 0.0,
            });
        }
        for pair in self.prev_trigger.difference(&trigger_now) {
            self.events.push(PhysicsEvent {
                kind: EventKind::TriggerEnd,
                a: pair.0,
                b: pair.1,
                point: [0.0; 3],
                normal: [0.0; 3],
                impulse: 0.0,
            });
        }
        self.prev_solid = solid_now;
        self.prev_trigger = trigger_now;
    }

    pub fn take_events(&mut self) -> Vec<PhysicsEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn stats(&self) -> PhysicsStats {
        let mut stats = PhysicsStats {
            broadphase_pairs: self.last_broadphase_pairs,
            contacts: self.last_contacts,
            steps: self.step_count,
            ..Default::default()
        };
        for body in self.bodies.iter().flatten() {
            stats.bodies += 1;
            if body.sleeping {
                stats.sleeping += 1;
            } else if body.is_dynamic() {
                stats.awake_dynamic += 1;
            }
        }
        stats.joints = self.joints.iter().flatten().count();
        stats
    }

    /// FNV-1a over every body's pose/velocity bits: equal
    /// worlds (same inputs) hash equal, any divergence shows.
    pub fn checksum(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u32| {
            hash ^= v as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for body in self.bodies.iter().flatten() {
            mix(body.id);
            for v in body.position {
                mix(v.to_bits());
            }
            for v in body.orientation {
                mix(v.to_bits());
            }
            for v in body.velocity {
                mix(v.to_bits());
            }
            for v in body.angular_velocity {
                mix(v.to_bits());
            }
        }
        hash
    }

    /// Broadphase candidate pairs at current poses (spatial
    /// hash, AABB-overlap filtered, deterministic order).
    pub fn broadphase_pairs(&self) -> Vec<(BodyId, BodyId)> {
        const CELL: f32 = 4.0;
        let mut grid: BTreeMap<(i32, i32, i32), Vec<BodyId>> = BTreeMap::new();
        let mut big: Vec<BodyId> = Vec::new();
        let mut aabbs: BTreeMap<BodyId, Aabb> = BTreeMap::new();
        for body in self.bodies.iter().flatten() {
            let aabb = body.aabb();
            aabbs.insert(body.id, aabb);
            let lo = [
                (aabb.min[0] / CELL).floor() as i32,
                (aabb.min[1] / CELL).floor() as i32,
                (aabb.min[2] / CELL).floor() as i32,
            ];
            let hi = [
                (aabb.max[0] / CELL).floor() as i32,
                (aabb.max[1] / CELL).floor() as i32,
                (aabb.max[2] / CELL).floor() as i32,
            ];
            let cells = (hi[0] - lo[0] + 1) as i64
                * (hi[1] - lo[1] + 1) as i64
                * (hi[2] - lo[2] + 1) as i64;
            if cells > 512 {
                big.push(body.id);
                continue;
            }
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        grid.entry((x, y, z)).or_default().push(body.id);
                    }
                }
            }
        }
        let mut pairs: BTreeSet<(BodyId, BodyId)> = BTreeSet::new();
        for ids in grid.values() {
            for i in 0..ids.len() {
                for j in (i + 1)..ids.len() {
                    let (a, b) = if ids[i] < ids[j] {
                        (ids[i], ids[j])
                    } else {
                        (ids[j], ids[i])
                    };
                    pairs.insert((a, b));
                }
            }
        }
        for &big_id in &big {
            for &other in aabbs.keys() {
                if other != big_id {
                    pairs.insert((big_id.min(other), big_id.max(other)));
                }
            }
        }
        pairs
            .into_iter()
            .filter(|(a, b)| {
                let (ba, bb) = match (self.body(*a), self.body(*b)) {
                    (Some(ba), Some(bb)) => (ba, bb),
                    _ => return false,
                };
                if ba.kind == BodyKind::Static && bb.kind == BodyKind::Static {
                    return false;
                }
                if (ba.collider.groups & bb.collider.mask) == 0
                    || (bb.collider.groups & ba.collider.mask) == 0
                {
                    return false;
                }
                let ea = Aabb {
                    min: v_sub(aabbs[a].min, [0.01; 3]),
                    max: v_add(aabbs[a].max, [0.01; 3]),
                };
                ea.overlaps(&aabbs[b])
            })
            .collect()
    }

    /// Closest hit along a ray (dir need not be normalized).
    pub fn raycast(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        include_triggers: bool,
        ignore: Option<BodyId>,
    ) -> Option<RayHit> {
        let dir = v_norm(dir);
        if v_len(dir) < 0.5 {
            return None;
        }
        let mut best: Option<RayHit> = None;
        for body in self.bodies.iter().flatten() {
            if Some(body.id) == ignore {
                continue;
            }
            if body.collider.is_trigger && !include_triggers {
                continue;
            }
            for prim in body.world_primitives() {
                if let Some((dist, normal)) = prim_raycast(&prim, origin, dir, max_dist) {
                    if best.map_or(true, |h| dist < h.distance) {
                        best = Some(RayHit {
                            body: body.id,
                            distance: dist,
                            point: v_add(origin, v_scale(dir, dist)),
                            normal,
                        });
                    }
                }
            }
        }
        best
    }

    /// All hits along a ray, nearest first.
    pub fn raycast_all(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        include_triggers: bool,
    ) -> Vec<RayHit> {
        let dir = v_norm(dir);
        let mut hits = Vec::new();
        if v_len(dir) < 0.5 {
            return hits;
        }
        for body in self.bodies.iter().flatten() {
            if body.collider.is_trigger && !include_triggers {
                continue;
            }
            let mut body_best: Option<RayHit> = None;
            for prim in body.world_primitives() {
                if let Some((dist, normal)) = prim_raycast(&prim, origin, dir, max_dist) {
                    if body_best.map_or(true, |h| dist < h.distance) {
                        body_best = Some(RayHit {
                            body: body.id,
                            distance: dist,
                            point: v_add(origin, v_scale(dir, dist)),
                            normal,
                        });
                    }
                }
            }
            if let Some(hit) = body_best {
                hits.push(hit);
            }
        }
        hits.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        hits
    }

    /// Bodies overlapping a sphere (triggers included).
    pub fn overlap_sphere(&self, center: Vec3, radius: f32) -> Vec<BodyId> {
        let mut out = Vec::new();
        for body in self.bodies.iter().flatten() {
            let hit = body
                .world_primitives()
                .iter()
                .any(|prim| prim_point_distance(prim, center) <= radius);
            if hit {
                out.push(body.id);
            }
        }
        out
    }

    /// Bodies whose AABB overlaps the query box.
    pub fn overlap_aabb(&self, query: &Aabb) -> Vec<BodyId> {
        self.bodies
            .iter()
            .flatten()
            .filter(|body| body.aabb().overlaps(query))
            .map(|body| body.id)
            .collect()
    }

    // ------------------------------------------------------------ internals

    fn substep(
        &mut self,
        dt: f32,
        solid_now: &mut BTreeSet<(BodyId, BodyId)>,
        trigger_now: &mut BTreeSet<(BodyId, BodyId)>,
        begin_info: &mut BTreeMap<(BodyId, BodyId), (Vec3, Vec3, f32)>,
    ) {
        // Integrate forces.
        let gravity = self.gravity;
        for slot in self.bodies.iter_mut() {
            if let Some(b) = slot {
                if b.is_dynamic() && !b.sleeping {
                    let accel = v_add(
                        v_scale(gravity, b.gravity_scale),
                        v_scale(b.force, b.inv_mass),
                    );
                    b.velocity = v_add(b.velocity, v_scale(accel, dt));
                    let lin = 1.0 / (1.0 + b.linear_damping * dt);
                    b.velocity = v_scale(b.velocity, lin);
                    let ang_accel = b.inv_inertia_world(b.torque);
                    b.angular_velocity = v_add(b.angular_velocity, v_scale(ang_accel, dt));
                    let ang = 1.0 / (1.0 + b.angular_damping * dt);
                    b.angular_velocity = v_scale(b.angular_velocity, ang);
                }
                b.force = [0.0; 3];
                b.torque = [0.0; 3];
            }
        }
        // Integrate positions (CCD-clamped for fast dynamics).
        let ids = self.body_ids();
        for id in ids {
            let (kind, sleeping, velocity, ccd, radius) = match self.body(id) {
                Some(b) => (b.kind, b.sleeping, b.velocity, b.ccd, b.bounding_radius()),
                None => continue,
            };
            let moves = kind == BodyKind::Kinematic || (kind == BodyKind::Dynamic && !sleeping);
            if !moves {
                continue;
            }
            let travel = v_len(velocity) * dt;
            let mut allowed_dt = dt;
            if kind == BodyKind::Dynamic && (ccd || travel > radius.max(0.05)) && travel > 1e-6 {
                if let Some(toi) = self.ccd_toi(id, velocity, dt) {
                    allowed_dt = (toi - 0.001 / v_len(velocity).max(1e-6)).max(0.0);
                }
            }
            if let Some(b) = self.body_mut(id) {
                b.position = v_add(b.position, v_scale(b.velocity, allowed_dt));
                // Orientation: q += 0.5 * omega_quat * q.
                let w = b.angular_velocity;
                if v_len(w) > 1e-9 {
                    let omega_q: Quat = [w[0], w[1], w[2], 0.0];
                    let dq = quat_mul(omega_q, b.orientation);
                    b.orientation = quat_norm([
                        b.orientation[0] + 0.5 * dt * dq[0],
                        b.orientation[1] + 0.5 * dt * dq[1],
                        b.orientation[2] + 0.5 * dt * dq[2],
                        b.orientation[3] + 0.5 * dt * dq[3],
                    ]);
                }
            }
        }
        // Broadphase + narrowphase.
        let pairs = self.broadphase_pairs();
        self.last_broadphase_pairs = pairs.len();
        let mut contacts: Vec<SolverContact> = Vec::new();
        for (a_id, b_id) in pairs {
            let (a_prims, b_prims, a_trigger, b_trigger) = match (self.body(a_id), self.body(b_id))
            {
                (Some(a), Some(b)) => (
                    a.world_primitives(),
                    b.world_primitives(),
                    a.collider.is_trigger,
                    b.collider.is_trigger,
                ),
                _ => continue,
            };
            let mut raw: Vec<RawContact> = Vec::new();
            for pa in &a_prims {
                for pb in &b_prims {
                    raw.extend(prim_contacts(pa, pb));
                }
            }
            if raw.is_empty() {
                continue;
            }
            if a_trigger || b_trigger {
                trigger_now.insert((a_id, b_id));
                continue;
            }
            solid_now.insert((a_id, b_id));
            // Wake a sleeping body struck by a moving one.
            let (a_speed, b_speed, a_sleeping, b_sleeping) = {
                let a = self.body(a_id).unwrap();
                let b = self.body(b_id).unwrap();
                (v_len(a.velocity), v_len(b.velocity), a.sleeping, b.sleeping)
            };
            if a_sleeping && b_speed > 0.5 {
                self.body_mut(a_id).unwrap().wake();
            }
            if b_sleeping && a_speed > 0.5 {
                self.body_mut(b_id).unwrap().wake();
            }
            let (friction, restitution) = {
                let a = self.body(a_id).unwrap();
                let b = self.body(b_id).unwrap();
                (
                    (a.collider.friction * b.collider.friction).sqrt(),
                    a.collider.restitution.max(b.collider.restitution),
                )
            };
            for rc in raw {
                let (normal_mass, vn0) = {
                    let a = self.body(a_id).unwrap();
                    let b = self.body(b_id).unwrap();
                    let ra = v_sub(rc.point, a.position);
                    let rb = v_sub(rc.point, b.position);
                    let k = a.eff_inv_mass()
                        + b.eff_inv_mass()
                        + v_dot(
                            rc.normal,
                            v_cross(a.inv_inertia_world(v_cross(ra, rc.normal)), ra),
                        )
                        + v_dot(
                            rc.normal,
                            v_cross(b.inv_inertia_world(v_cross(rb, rc.normal)), rb),
                        );
                    let vn = v_dot(
                        v_sub(b.velocity_at(rc.point), a.velocity_at(rc.point)),
                        rc.normal,
                    );
                    (if k > 1e-12 { 1.0 / k } else { 0.0 }, vn)
                };
                if normal_mass <= 0.0 {
                    continue;
                }
                // Small beta: positional correction below does the
                // heavy lifting; a large velocity bias at substep
                // dt injects energy into stacks.
                let baumgarte = ((rc.penetration - 0.001).max(0.0) * 0.05 / dt).min(0.5);
                let restitution_target = if vn0 < -1.0 { -restitution * vn0 } else { 0.0 };
                contacts.push(SolverContact {
                    a: a_id,
                    b: b_id,
                    point: rc.point,
                    normal: rc.normal,
                    penetration: rc.penetration,
                    friction,
                    velocity_target: baumgarte.max(restitution_target),
                    normal_mass,
                    normal_impulse: 0.0,
                    tangent_impulse: [0.0; 3],
                });
            }
        }
        self.last_contacts = contacts.len();
        // Velocity solver: joints + contacts, sequential impulses.
        for iteration in 0..self.solver_iterations.max(1) {
            self.solve_joints_velocity(dt, iteration == 0);
            for contact in contacts.iter_mut() {
                self.solve_contact(contact);
            }
        }
        for contact in &contacts {
            let entry = begin_info.entry((contact.a, contact.b)).or_insert((
                contact.point,
                contact.normal,
                0.0,
            ));
            entry.2 += contact.normal_impulse;
        }
        // Positional correction, shared across each pair's
        // contact points (a 4-point manifold must not correct
        // the same penetration four times).
        let mut pair_counts: BTreeMap<(BodyId, BodyId), usize> = BTreeMap::new();
        for contact in &contacts {
            *pair_counts.entry((contact.a, contact.b)).or_insert(0) += 1;
        }
        for contact in &contacts {
            if contact.penetration <= 0.001 {
                continue;
            }
            let (ima, imb) = (
                self.body(contact.a).map_or(0.0, |b| b.eff_inv_mass()),
                self.body(contact.b).map_or(0.0, |b| b.eff_inv_mass()),
            );
            let total = ima + imb;
            if total < 1e-12 {
                continue;
            }
            let share = pair_counts[&(contact.a, contact.b)] as f32;
            let correction = v_scale(
                contact.normal,
                0.8 * (contact.penetration - 0.001) / total / share,
            );
            if let Some(a) = self.body_mut(contact.a) {
                a.position = v_sub(a.position, v_scale(correction, ima));
            }
            if let Some(b) = self.body_mut(contact.b) {
                b.position = v_add(b.position, v_scale(correction, imb));
            }
        }
        self.solve_joints_position();
        // Sleeping.
        for slot in self.bodies.iter_mut() {
            if let Some(b) = slot {
                if b.is_dynamic() && b.can_sleep && !b.sleeping {
                    if v_len(b.velocity) < 0.08 && v_len(b.angular_velocity) < 0.08 {
                        b.sleep_timer += dt;
                        if b.sleep_timer > 0.5 {
                            b.sleeping = true;
                            b.velocity = [0.0; 3];
                            b.angular_velocity = [0.0; 3];
                        }
                    } else {
                        b.sleep_timer = 0.0;
                    }
                }
            }
        }
    }

    /// Swept-AABB time of impact for a fast dynamic body against
    /// every non-trigger body it is not already overlapping.
    fn ccd_toi(&self, id: BodyId, velocity: Vec3, dt: f32) -> Option<f32> {
        let body = self.body(id)?;
        let aabb = body.aabb();
        let mut earliest: Option<f32> = None;
        for other in self.bodies.iter().flatten() {
            if other.id == id || other.collider.is_trigger {
                continue;
            }
            if (body.collider.groups & other.collider.mask) == 0
                || (other.collider.groups & body.collider.mask) == 0
            {
                continue;
            }
            let other_aabb = other.aabb();
            if aabb.overlaps(&other_aabb) {
                continue; // contact solver owns this pair already
            }
            // Relative motion: other bodies are treated at their
            // current pose (they integrate separately); the sweep
            // uses relative velocity for the entry test.
            if let Some(toi) =
                crate::physics::swept_toi(&aabb, velocity, &other_aabb, other.velocity, dt)
            {
                if toi > 0.0 && earliest.map_or(true, |e| toi < e) {
                    earliest = Some(toi);
                }
            }
        }
        earliest
    }

    fn solve_contact(&mut self, contact: &mut SolverContact) {
        // Normal impulse (accumulated, never pulling).
        let vn = {
            let a = self.body(contact.a).unwrap();
            let b = self.body(contact.b).unwrap();
            v_dot(
                v_sub(b.velocity_at(contact.point), a.velocity_at(contact.point)),
                contact.normal,
            )
        };
        let lambda = (contact.velocity_target - vn) * contact.normal_mass;
        let new_impulse = (contact.normal_impulse + lambda).max(0.0);
        let delta = new_impulse - contact.normal_impulse;
        contact.normal_impulse = new_impulse;
        self.apply_pair_impulse(
            contact.a,
            contact.b,
            v_scale(contact.normal, delta),
            contact.point,
        );
        // Coulomb friction (vector accumulated, clamped by mu*N).
        let vt = {
            let a = self.body(contact.a).unwrap();
            let b = self.body(contact.b).unwrap();
            let rel = v_sub(b.velocity_at(contact.point), a.velocity_at(contact.point));
            v_sub(rel, v_scale(contact.normal, v_dot(rel, contact.normal)))
        };
        let lambda_t = v_scale(vt, -contact.normal_mass);
        let max_friction = contact.friction * contact.normal_impulse;
        let mut new_tangent = v_add(contact.tangent_impulse, lambda_t);
        let len = v_len(new_tangent);
        if len > max_friction && len > 1e-12 {
            new_tangent = v_scale(new_tangent, max_friction / len);
        }
        let delta_t = v_sub(new_tangent, contact.tangent_impulse);
        contact.tangent_impulse = new_tangent;
        self.apply_pair_impulse(contact.a, contact.b, delta_t, contact.point);
    }

    /// Impulse J to b, -J to a, at a world point.
    fn apply_pair_impulse(&mut self, a_id: BodyId, b_id: BodyId, impulse: Vec3, point: Vec3) {
        if let Some(a) = self.body_mut(a_id) {
            let ima = a.eff_inv_mass();
            if ima > 0.0 {
                a.velocity = v_sub(a.velocity, v_scale(impulse, ima));
                let r = v_sub(point, a.position);
                let angular = a.inv_inertia_world(v_cross(r, v_scale(impulse, -1.0)));
                a.angular_velocity = v_add(a.angular_velocity, angular);
            }
        }
        if let Some(b) = self.body_mut(b_id) {
            let imb = b.eff_inv_mass();
            if imb > 0.0 {
                b.velocity = v_add(b.velocity, v_scale(impulse, imb));
                let r = v_sub(point, b.position);
                let angular = b.inv_inertia_world(v_cross(r, impulse));
                b.angular_velocity = v_add(b.angular_velocity, angular);
            }
        }
    }

    fn apply_pair_angular_impulse(&mut self, a_id: BodyId, b_id: BodyId, impulse: Vec3) {
        if let Some(a) = self.body_mut(a_id) {
            if a.eff_inv_mass() > 0.0 {
                let angular = a.inv_inertia_world(v_scale(impulse, -1.0));
                a.angular_velocity = v_add(a.angular_velocity, angular);
            }
        }
        if let Some(b) = self.body_mut(b_id) {
            if b.eff_inv_mass() > 0.0 {
                let angular = b.inv_inertia_world(impulse);
                b.angular_velocity = v_add(b.angular_velocity, angular);
            }
        }
    }

    /// Effective-mass denominator for a point constraint along e.
    fn point_constraint_k(&self, a_id: BodyId, b_id: BodyId, point: Vec3, e: Vec3) -> f32 {
        let a = self.body(a_id).unwrap();
        let b = self.body(b_id).unwrap();
        let ra = v_sub(point, a.position);
        let rb = v_sub(point, b.position);
        a.eff_inv_mass()
            + b.eff_inv_mass()
            + v_dot(e, v_cross(a.inv_inertia_world(v_cross(ra, e)), ra))
            + v_dot(e, v_cross(b.inv_inertia_world(v_cross(rb, e)), rb))
    }

    fn solve_joints_velocity(&mut self, dt: f32, first_iteration: bool) {
        let joint_ids: Vec<JointId> = self
            .joints
            .iter()
            .flatten()
            .filter(|j| j.enabled)
            .map(|j| j.id)
            .collect();
        for jid in joint_ids {
            let joint = match self.joint(jid) {
                Some(j) => j.clone(),
                None => continue,
            };
            if self.body(joint.a).is_none() || self.body(joint.b).is_none() {
                continue;
            }
            // A moving joint partner wakes a sleeping body.
            let (a_speed, b_speed, a_sleeping, b_sleeping) = {
                let a = self.body(joint.a).unwrap();
                let b = self.body(joint.b).unwrap();
                (v_len(a.velocity), v_len(b.velocity), a.sleeping, b.sleeping)
            };
            if a_sleeping && b_speed > 0.5 {
                self.body_mut(joint.a).unwrap().wake();
            }
            if b_sleeping && a_speed > 0.5 {
                self.body_mut(joint.b).unwrap().wake();
            }
            match joint.kind {
                JointKind::Distance {
                    anchor_a,
                    anchor_b,
                    rest,
                    min,
                    max,
                } => {
                    let pa = self.body(joint.a).unwrap().local_to_world(anchor_a);
                    let pb = self.body(joint.b).unwrap().local_to_world(anchor_b);
                    let d = v_sub(pb, pa);
                    let dist = v_len(d);
                    if dist < 1e-9 {
                        continue;
                    }
                    let target_dist = if max > min {
                        dist.clamp(min, max)
                    } else {
                        rest
                    };
                    let error = dist - target_dist;
                    if error.abs() < 1e-6 && max > min {
                        continue;
                    }
                    let n = v_scale(d, 1.0 / dist);
                    let point = v_scale(v_add(pa, pb), 0.5);
                    let k = self.point_constraint_k(joint.a, joint.b, point, n);
                    if k < 1e-12 {
                        continue;
                    }
                    let vn = {
                        let a = self.body(joint.a).unwrap();
                        let b = self.body(joint.b).unwrap();
                        v_dot(v_sub(b.velocity_at(pb), a.velocity_at(pa)), n)
                    };
                    let target_vn = -0.2 * error / dt;
                    let lambda = (target_vn - vn) / k;
                    self.apply_pair_impulse(joint.a, joint.b, v_scale(n, lambda), point);
                }
                JointKind::Ball { anchor_a, anchor_b } => {
                    self.solve_anchor_velocity(joint.a, joint.b, anchor_a, anchor_b, dt);
                }
                JointKind::Hinge {
                    anchor_a,
                    anchor_b,
                    axis_a,
                    min_angle,
                    max_angle,
                    motor_speed,
                    motor_max_impulse,
                    ..
                } => {
                    self.solve_anchor_velocity(joint.a, joint.b, anchor_a, anchor_b, dt);
                    let axis = v_norm(quat_rotate(self.body(joint.a).unwrap().orientation, axis_a));
                    // Remove relative angular velocity off-axis.
                    let perp_seed = if axis[1].abs() < 0.9 {
                        [0.0, 1.0, 0.0]
                    } else {
                        [1.0, 0.0, 0.0]
                    };
                    let e1 = v_norm(v_sub(perp_seed, v_scale(axis, v_dot(perp_seed, axis))));
                    let e2 = v_cross(axis, e1);
                    for e in [e1, e2] {
                        let k = {
                            let a = self.body(joint.a).unwrap();
                            let b = self.body(joint.b).unwrap();
                            v_dot(e, a.inv_inertia_world(e)) + v_dot(e, b.inv_inertia_world(e))
                        };
                        if k < 1e-12 {
                            continue;
                        }
                        let w_rel = v_sub(
                            self.body(joint.b).unwrap().angular_velocity,
                            self.body(joint.a).unwrap().angular_velocity,
                        );
                        let lambda = -v_dot(w_rel, e) / k;
                        self.apply_pair_angular_impulse(joint.a, joint.b, v_scale(e, lambda));
                    }
                    // Motor + limits along the axis.
                    let angle = self.hinge_angle(jid).unwrap_or(0.0);
                    let k_axis = {
                        let a = self.body(joint.a).unwrap();
                        let b = self.body(joint.b).unwrap();
                        v_dot(axis, a.inv_inertia_world(axis))
                            + v_dot(axis, b.inv_inertia_world(axis))
                    };
                    if k_axis > 1e-12 {
                        let w_axis = v_dot(
                            v_sub(
                                self.body(joint.b).unwrap().angular_velocity,
                                self.body(joint.a).unwrap().angular_velocity,
                            ),
                            axis,
                        );
                        if let Some(max_a) = max_angle {
                            if angle > max_a {
                                let target = (-0.2 * (angle - max_a) / dt).min(0.0);
                                if w_axis > target {
                                    let lambda = (target - w_axis) / k_axis;
                                    self.apply_pair_angular_impulse(
                                        joint.a,
                                        joint.b,
                                        v_scale(axis, lambda),
                                    );
                                }
                            }
                        }
                        if let Some(min_a) = min_angle {
                            if angle < min_a {
                                let target = (-0.2 * (angle - min_a) / dt).max(0.0);
                                let w_axis = v_dot(
                                    v_sub(
                                        self.body(joint.b).unwrap().angular_velocity,
                                        self.body(joint.a).unwrap().angular_velocity,
                                    ),
                                    axis,
                                );
                                if w_axis < target {
                                    let lambda = (target - w_axis) / k_axis;
                                    self.apply_pair_angular_impulse(
                                        joint.a,
                                        joint.b,
                                        v_scale(axis, lambda),
                                    );
                                }
                            }
                        }
                        if first_iteration {
                            if let Some(speed) = motor_speed {
                                let w_axis = v_dot(
                                    v_sub(
                                        self.body(joint.b).unwrap().angular_velocity,
                                        self.body(joint.a).unwrap().angular_velocity,
                                    ),
                                    axis,
                                );
                                let lambda = ((speed - w_axis) / k_axis)
                                    .clamp(-motor_max_impulse, motor_max_impulse);
                                self.apply_pair_angular_impulse(
                                    joint.a,
                                    joint.b,
                                    v_scale(axis, lambda),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn solve_anchor_velocity(
        &mut self,
        a_id: BodyId,
        b_id: BodyId,
        anchor_a: Vec3,
        anchor_b: Vec3,
        dt: f32,
    ) {
        for axis in 0..3 {
            let mut e = [0.0f32; 3];
            e[axis] = 1.0;
            let pa = self.body(a_id).unwrap().local_to_world(anchor_a);
            let pb = self.body(b_id).unwrap().local_to_world(anchor_b);
            let error = pb[axis] - pa[axis];
            let point = v_scale(v_add(pa, pb), 0.5);
            let k = self.point_constraint_k(a_id, b_id, point, e);
            if k < 1e-12 {
                continue;
            }
            let v_rel = {
                let a = self.body(a_id).unwrap();
                let b = self.body(b_id).unwrap();
                v_sub(b.velocity_at(pb), a.velocity_at(pa))[axis]
            };
            let target = -0.2 * error / dt;
            let lambda = (target - v_rel) / k;
            self.apply_pair_impulse(a_id, b_id, v_scale(e, lambda), point);
        }
    }

    fn solve_joints_position(&mut self) {
        let joint_ids: Vec<JointId> = self
            .joints
            .iter()
            .flatten()
            .filter(|j| j.enabled)
            .map(|j| j.id)
            .collect();
        for jid in joint_ids {
            let joint = match self.joint(jid) {
                Some(j) => j.clone(),
                None => continue,
            };
            if self.body(joint.a).is_none() || self.body(joint.b).is_none() {
                continue;
            }
            let (anchor_a, anchor_b, range) = match joint.kind {
                JointKind::Distance {
                    anchor_a,
                    anchor_b,
                    rest,
                    min,
                    max,
                } => (anchor_a, anchor_b, Some((rest, min, max))),
                JointKind::Ball { anchor_a, anchor_b } => (anchor_a, anchor_b, None),
                JointKind::Hinge {
                    anchor_a, anchor_b, ..
                } => (anchor_a, anchor_b, None),
            };
            let pa = self.body(joint.a).unwrap().local_to_world(anchor_a);
            let pb = self.body(joint.b).unwrap().local_to_world(anchor_b);
            let (ima, imb) = (
                self.body(joint.a).unwrap().eff_inv_mass(),
                self.body(joint.b).unwrap().eff_inv_mass(),
            );
            let total = ima + imb;
            if total < 1e-12 {
                continue;
            }
            let correction = match range {
                None => v_scale(v_sub(pb, pa), 0.8 / total),
                Some((rest, min, max)) => {
                    let d = v_sub(pb, pa);
                    let dist = v_len(d);
                    if dist < 1e-9 {
                        continue;
                    }
                    let target = if max > min {
                        dist.clamp(min, max)
                    } else {
                        rest
                    };
                    v_scale(d, 0.8 * (dist - target) / dist / total)
                }
            };
            if let Some(a) = self.body_mut(joint.a) {
                a.position = v_add(a.position, v_scale(correction, ima));
            }
            if let Some(b) = self.body_mut(joint.b) {
                b.position = v_sub(b.position, v_scale(correction, imb));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ground(world: &mut PhysicsWorld) -> BodyId {
        world.add_body(
            BodyDesc::static_body(Shape::box_half([50.0, 0.5, 50.0]), [0.0, -0.5, 0.0])
                .with_material(0.8, 0.0),
        )
    }
    fn run(world: &mut PhysicsWorld, seconds: f32) {
        let steps = (seconds * 60.0) as u32;
        for _ in 0..steps {
            world.step_fixed();
        }
    }

    #[test]
    fn box_stack_settles_and_sleeps() {
        let mut world = PhysicsWorld::new();
        ground(&mut world);
        let mut ids = Vec::new();
        for i in 0..4 {
            let id = world.add_body(
                BodyDesc::dynamic(
                    Shape::box_half([0.5, 0.5, 0.5]),
                    [0.02 * i as f32, 0.51 + i as f32 * 1.01, 0.0],
                )
                .with_material(0.8, 0.0),
            );
            ids.push(id);
        }
        run(&mut world, 4.0);
        for (i, id) in ids.iter().enumerate() {
            let b = world.body(*id).unwrap();
            let expected_y = 0.5 + i as f32;
            assert!(
                (b.position[1] - expected_y).abs() < 0.06,
                "box {i} y={} expected ~{expected_y}",
                b.position[1]
            );
            assert!(
                b.position[0].abs() < 0.35,
                "box {i} drifted x={}",
                b.position[0]
            );
            assert!(
                v_len(b.velocity) < 0.1,
                "box {i} still moving {:?}",
                b.velocity
            );
        }
        assert!(
            world.stats().sleeping >= 3,
            "stack sleeps: {:?}",
            world.stats()
        );
    }

    #[test]
    fn restitution_bounces() {
        let mut world = PhysicsWorld::new();
        ground(&mut world);
        let ball = world.add_body(
            BodyDesc::dynamic(Shape::sphere(0.5), [0.0, 3.0, 0.0]).with_material(0.0, 0.8),
        );
        let mut max_rebound_vy = 0.0f32;
        let mut bounced = false;
        for _ in 0..180 {
            world.step_fixed();
            let b = world.body(ball).unwrap();
            if b.velocity[1] > 0.5 && b.position[1] < 1.0 {
                bounced = true;
            }
            if bounced {
                max_rebound_vy = max_rebound_vy.max(b.velocity[1]);
            }
        }
        // Impact speed from 2.5 m fall ~7 m/s; e=0.8 -> ~5.6.
        assert!(bounced, "ball bounced");
        assert!(max_rebound_vy > 3.5, "rebound vy {max_rebound_vy}");
    }

    #[test]
    fn friction_stops_a_slide() {
        let mut world = PhysicsWorld::new();
        ground(&mut world);
        let block = world.add_body(
            BodyDesc::dynamic(Shape::box_half([0.5, 0.5, 0.5]), [0.0, 0.5, 0.0])
                .with_material(0.8, 0.0)
                .with_velocity([5.0, 0.0, 0.0]),
        );
        run(&mut world, 2.5);
        let b = world.body(block).unwrap();
        assert!(b.velocity[0].abs() < 0.2, "stopped: {:?}", b.velocity);
        assert!(
            b.position[0] > 0.8 && b.position[0] < 3.5,
            "slide distance {}",
            b.position[0]
        );
        assert!((b.position[1] - 0.5).abs() < 0.05);
    }

    #[test]
    fn hinge_pendulum_respects_limits() {
        let mut world = PhysicsWorld::new();
        let anchor = world.add_body(BodyDesc::static_body(Shape::sphere(0.1), [0.0, 3.0, 0.0]));
        // Rod hanging below the anchor, hinged at its top.
        let rod = world.add_body(
            BodyDesc::dynamic(Shape::box_half([0.08, 1.0, 0.08]), [0.0, 2.0, 0.0])
                .with_velocity([4.0, 0.0, 0.0]),
        );
        let hinge = world.add_joint(
            anchor,
            rod,
            JointKind::Hinge {
                anchor_a: [0.0; 3],
                anchor_b: [0.0, 1.0, 0.0],
                axis_a: [0.0, 0.0, 1.0],
                axis_b: [0.0, 0.0, 1.0],
                min_angle: Some(-0.6),
                max_angle: Some(0.6),
                motor_speed: None,
                motor_max_impulse: 0.0,
            },
        );
        let mut max_angle = 0.0f32;
        for _ in 0..240 {
            world.step_fixed();
            max_angle = max_angle.max(world.hinge_angle(hinge).unwrap().abs());
            let top = world.body(rod).unwrap().local_to_world([0.0, 1.0, 0.0]);
            assert!(
                v_len(v_sub(top, [0.0, 3.0, 0.0])) < 0.15,
                "anchor holds: {top:?}"
            );
        }
        assert!(max_angle > 0.35, "pendulum swung: {max_angle}");
        assert!(max_angle < 0.85, "limit held (soft): {max_angle}");
    }

    #[test]
    fn hinge_motor_spins() {
        let mut world = PhysicsWorld::new();
        world.gravity = [0.0; 3];
        let anchor = world.add_body(BodyDesc::static_body(Shape::sphere(0.1), [0.0; 3]));
        let arm = world.add_body(BodyDesc::dynamic(
            Shape::box_half([0.08, 0.8, 0.08]),
            [0.0, -0.8, 0.0],
        ));
        let hinge = world.add_joint(
            anchor,
            arm,
            JointKind::Hinge {
                anchor_a: [0.0; 3],
                anchor_b: [0.0, 0.8, 0.0],
                axis_a: [0.0, 0.0, 1.0],
                axis_b: [0.0, 0.0, 1.0],
                min_angle: None,
                max_angle: None,
                motor_speed: Some(2.0),
                motor_max_impulse: 10.0,
            },
        );
        run(&mut world, 1.0);
        let angle = world.hinge_angle(hinge).unwrap();
        assert!(angle.abs() > 0.8, "motor turned the arm: {angle}");
    }

    #[test]
    fn ball_and_distance_joints_hold() {
        let mut world = PhysicsWorld::new();
        let anchor = world.add_body(BodyDesc::static_body(Shape::sphere(0.1), [0.0, 4.0, 0.0]));
        let bob = world.add_body(
            BodyDesc::dynamic(Shape::sphere(0.25), [1.5, 4.0, 0.0]).with_velocity([0.0, 0.0, 2.0]),
        );
        world.add_joint(
            anchor,
            bob,
            JointKind::Ball {
                anchor_a: [0.0; 3],
                anchor_b: [-1.5, 0.0, 0.0],
            },
        );
        // Distance joint: weight hanging from a second anchor.
        let anchor2 = world.add_body(BodyDesc::static_body(Shape::sphere(0.1), [5.0, 4.0, 0.0]));
        let weight = world.add_body(BodyDesc::dynamic(Shape::sphere(0.3), [5.0, 2.0, 0.0]));
        world.add_joint(
            anchor2,
            weight,
            JointKind::Distance {
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
                rest: 2.0,
                min: 0.0,
                max: 0.0,
            },
        );
        for _ in 0..240 {
            world.step_fixed();
            let bob_anchor = world.body(bob).unwrap().local_to_world([-1.5, 0.0, 0.0]);
            assert!(
                v_len(v_sub(bob_anchor, [0.0, 4.0, 0.0])) < 0.2,
                "ball anchor holds {bob_anchor:?}"
            );
        }
        let w = world.body(weight).unwrap();
        let dist = v_len(v_sub(w.position, [5.0, 4.0, 0.0]));
        assert!((dist - 2.0).abs() < 0.15, "distance held: {dist}");
    }

    #[test]
    fn ccd_stops_tunneling() {
        let mut world = PhysicsWorld::new();
        world.gravity = [0.0; 3];
        // Thin wall at x=5.
        world.add_body(BodyDesc::static_body(
            Shape::box_half([0.1, 3.0, 3.0]),
            [5.0, 0.0, 0.0],
        ));
        let bullet = world.add_body(
            BodyDesc::dynamic(Shape::sphere(0.1), [0.0, 0.0, 0.0])
                .with_velocity([120.0, 0.0, 0.0])
                .with_ccd(),
        );
        run(&mut world, 0.5);
        let b = world.body(bullet).unwrap();
        assert!(b.position[0] < 5.0, "did not tunnel: x={}", b.position[0]);
        assert!(b.position[0] > 3.5, "reached the wall: x={}", b.position[0]);
    }

    #[test]
    fn raycast_hits_shapes_and_misses() {
        let mut world = PhysicsWorld::new();
        let sphere = world.add_body(BodyDesc::static_body(Shape::sphere(1.0), [0.0, 1.0, -10.0]));
        let block = world.add_body(BodyDesc::static_body(
            Shape::box_half([1.0, 1.0, 1.0]),
            [5.0, 1.0, -10.0],
        ));
        let capsule = world.add_body(BodyDesc::static_body(
            Shape::capsule(0.5, 1.0),
            [-5.0, 1.5, -10.0],
        ));
        let compound = world.add_body(BodyDesc::static_body(
            Shape::Compound(vec![
                CompoundChild::new(ShapePrimitive::Sphere { radius: 0.5 }, [0.0, 2.0, 0.0]),
                CompoundChild::new(ShapePrimitive::Box { half: [0.5; 3] }, [0.0, 0.5, 0.0]),
            ]),
            [10.0, 0.0, -10.0],
        ));
        let hit = world
            .raycast([0.0, 1.0, 0.0], [0.0, 0.0, -1.0], 100.0, false, None)
            .unwrap();
        assert_eq!(hit.body, sphere);
        assert!((hit.distance - 9.0).abs() < 0.01, "{}", hit.distance);
        assert!(hit.normal[2] > 0.99);
        let hit = world
            .raycast([5.0, 1.0, 0.0], [0.0, 0.0, -1.0], 100.0, false, None)
            .unwrap();
        assert_eq!(hit.body, block);
        assert!((hit.distance - 9.0).abs() < 0.01);
        let hit = world
            .raycast([-5.0, 1.5, 0.0], [0.0, 0.0, -1.0], 100.0, false, None)
            .unwrap();
        assert_eq!(hit.body, capsule);
        assert!((hit.distance - 9.5).abs() < 0.01, "{}", hit.distance);
        let hit = world
            .raycast([10.0, 2.0, 0.0], [0.0, 0.0, -1.0], 100.0, false, None)
            .unwrap();
        assert_eq!(hit.body, compound);
        assert!((hit.distance - 9.5).abs() < 0.01);
        assert!(world
            .raycast([0.0, 10.0, 0.0], [0.0, 0.0, -1.0], 100.0, false, None)
            .is_none());
        // max_dist and ignore are honoured.
        assert!(world
            .raycast([0.0, 1.0, 0.0], [0.0, 0.0, -1.0], 5.0, false, None)
            .is_none());
        assert!(world
            .raycast(
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                100.0,
                false,
                Some(sphere)
            )
            .is_none());
    }

    #[test]
    fn trigger_events_and_passthrough() {
        let mut world = PhysicsWorld::new();
        ground(&mut world);
        let mut desc = BodyDesc::static_body(Shape::box_half([2.0, 1.0, 2.0]), [0.0, 2.0, 0.0]);
        desc.collider = desc.collider.trigger();
        let trigger = world.add_body(desc);
        let ball = world.add_body(BodyDesc::dynamic(Shape::sphere(0.3), [0.0, 5.0, 0.0]));
        run(&mut world, 2.0);
        let events = world.take_events();
        let begins = events
            .iter()
            .filter(|e| e.kind == EventKind::TriggerBegin && (e.a == trigger || e.b == trigger))
            .count();
        let ends = events
            .iter()
            .filter(|e| e.kind == EventKind::TriggerEnd && (e.a == trigger || e.b == trigger))
            .count();
        assert_eq!(begins, 1, "trigger begin once: {events:?}");
        assert_eq!(ends, 1, "trigger end once");
        // Fell through to the ground.
        let b = world.body(ball).unwrap();
        assert!(
            (b.position[1] - 0.3).abs() < 0.05,
            "resting y={}",
            b.position[1]
        );
        // Contact begin fired for the ground landing.
        assert!(events.iter().any(|e| e.kind == EventKind::ContactBegin));
    }

    #[test]
    fn capsule_and_compound_rest() {
        let mut world = PhysicsWorld::new();
        ground(&mut world);
        let capsule = world.add_body(BodyDesc::dynamic(
            Shape::capsule(0.35, 0.55),
            [-2.0, 2.0, 0.0],
        ));
        let compound = world.add_body(BodyDesc::dynamic(
            Shape::Compound(vec![
                CompoundChild::new(
                    ShapePrimitive::Box {
                        half: [0.6, 0.25, 0.4],
                    },
                    [0.0, 0.0, 0.0],
                ),
                CompoundChild::new(ShapePrimitive::Sphere { radius: 0.3 }, [0.0, 0.55, 0.0]),
            ]),
            [2.0, 1.5, 0.0],
        ));
        run(&mut world, 3.0);
        let c = world.body(capsule).unwrap();
        // Upright capsule rests at half_height + radius, or tips
        // onto its side at radius; either is a stable rest.
        assert!(
            c.position[1] > 0.25 && c.position[1] < 1.0,
            "capsule rest y={}",
            c.position[1]
        );
        assert!(v_len(c.velocity) < 0.3);
        let k = world.body(compound).unwrap();
        assert!(
            (k.position[1] - 0.25).abs() < 0.1,
            "compound rest y={}",
            k.position[1]
        );
    }

    #[test]
    fn kinematic_platform_pushes_dynamic() {
        let mut world = PhysicsWorld::new();
        ground(&mut world);
        let platform = world.add_body(
            BodyDesc::kinematic(Shape::box_half([0.5, 1.0, 1.0]), [-3.0, 1.0, 0.0])
                .with_velocity([1.5, 0.0, 0.0]),
        );
        let crate_id = world.add_body(
            BodyDesc::dynamic(Shape::box_half([0.5, 0.5, 0.5]), [0.0, 0.5, 0.0])
                .with_material(0.3, 0.0),
        );
        run(&mut world, 3.0);
        let c = world.body(crate_id).unwrap();
        assert!(c.position[0] > 0.8, "crate pushed: x={}", c.position[0]);
        let p = world.body(platform).unwrap();
        assert!(
            (p.position[0] - 1.5).abs() < 0.1,
            "platform unimpeded x={}",
            p.position[0]
        );
    }

    #[test]
    fn sleeping_body_wakes_on_impulse_and_impact() {
        let mut world = PhysicsWorld::new();
        ground(&mut world);
        let block = world.add_body(BodyDesc::dynamic(
            Shape::box_half([0.5, 0.5, 0.5]),
            [0.0, 0.5, 0.0],
        ));
        run(&mut world, 2.0);
        assert!(world.body(block).unwrap().sleeping, "settled block sleeps");
        world.apply_impulse(block, [0.0, 5.0, 0.0], None);
        assert!(!world.body(block).unwrap().sleeping, "impulse wakes");
        run(&mut world, 2.0);
        assert!(world.body(block).unwrap().sleeping, "sleeps again");
        // A dropped ball wakes it by impact.
        world.add_body(
            BodyDesc::dynamic(Shape::sphere(0.4), [0.0, 4.0, 0.0]).with_material(0.5, 0.2),
        );
        let mut woke = false;
        for _ in 0..120 {
            world.step_fixed();
            if !world.body(block).unwrap().sleeping {
                woke = true;
            }
        }
        assert!(woke, "impact woke the block");
    }

    #[test]
    fn deterministic_replay_checksum() {
        let build = || {
            let mut world = PhysicsWorld::new();
            ground(&mut world);
            for i in 0..6 {
                world.add_body(
                    BodyDesc::dynamic(
                        Shape::box_half([0.4, 0.4, 0.4]),
                        [i as f32 * 0.3 - 0.7, 1.0 + i as f32 * 0.85, 0.1 * i as f32],
                    )
                    .with_material(0.6, 0.1),
                );
            }
            world.add_body(
                BodyDesc::dynamic(Shape::sphere(0.5), [-3.0, 2.0, 0.0])
                    .with_velocity([4.0, 1.0, 0.5])
                    .with_material(0.4, 0.6),
            );
            world
        };
        let mut a = build();
        let mut b = build();
        for _ in 0..300 {
            a.step_fixed();
            b.step_fixed();
        }
        assert_eq!(a.checksum(), b.checksum(), "identical replay");
        // Frame-delta stepping lands on the same fixed steps.
        let mut c = build();
        for _ in 0..300 {
            assert_eq!(c.step(1.0 / 60.0), 1);
        }
        assert_eq!(a.checksum(), c.checksum());
        // A different input diverges.
        b.apply_impulse(1, [1.0, 0.0, 0.0], None);
        b.step_fixed();
        a.step_fixed();
        assert_ne!(a.checksum(), b.checksum());
    }

    #[test]
    fn broadphase_prunes_and_overlap_queries() {
        let mut world = PhysicsWorld::new();
        // 100 bodies on a 10 m grid: almost no candidate pairs.
        for i in 0..100 {
            world.add_body(BodyDesc::dynamic(
                Shape::sphere(0.5),
                [(i % 10) as f32 * 10.0, 0.0, (i / 10) as f32 * 10.0],
            ));
        }
        let pairs = world.broadphase_pairs();
        assert!(
            pairs.len() < 20,
            "pruned: {} pairs for 100 bodies",
            pairs.len()
        );
        let near = world.overlap_sphere([0.0, 0.0, 0.0], 1.0);
        assert_eq!(near.len(), 1);
        let boxed = world.overlap_aabb(&Aabb::new([0.0, 0.0, 0.0], [15.0, 2.0, 2.0]));
        assert_eq!(boxed.len(), 2);
        // Overlapping pair is reported.
        world.add_body(BodyDesc::dynamic(Shape::sphere(0.5), [0.4, 0.0, 0.0]));
        assert!(!world.broadphase_pairs().is_empty());
    }

    #[test]
    fn collision_groups_filter_pairs() {
        let mut world = PhysicsWorld::new();
        let mut ground_desc =
            BodyDesc::static_body(Shape::box_half([50.0, 0.5, 50.0]), [0.0, -0.5, 0.0]);
        ground_desc.collider.groups = 0b01;
        world.add_body(ground_desc);
        let mut desc = BodyDesc::dynamic(Shape::sphere(0.5), [0.0, 3.0, 0.0]);
        desc.collider.groups = 0b10;
        desc.collider.mask = 0b10; // only collides with group 2
        let ghost = world.add_body(desc);
        run(&mut world, 1.0);
        let b = world.body(ghost).unwrap();
        assert!(
            b.position[1] < 0.0,
            "fell through ground: y={}",
            b.position[1]
        );
    }

    #[test]
    fn mass_and_inertia_sane() {
        let shape = Shape::box_half([0.5, 0.5, 0.5]);
        let i = shape.inertia(6.0);
        // Unit cube, m=6: I = m/6 = 1 per axis.
        for v in i {
            assert!((v - 1.0).abs() < 1e-5, "{i:?}");
        }
        let sphere_i = Shape::sphere(1.0).inertia(2.5);
        assert!((sphere_i[0] - 1.0).abs() < 1e-5);
        // Heavier body pushes lighter body further in a collision.
        let mut world = PhysicsWorld::new();
        world.gravity = [0.0; 3];
        let heavy = world.add_body(
            BodyDesc::dynamic(Shape::sphere(0.5), [-2.0, 0.0, 0.0])
                .with_mass(10.0)
                .with_velocity([3.0, 0.0, 0.0])
                .with_material(0.0, 0.5),
        );
        let light = world.add_body(
            BodyDesc::dynamic(Shape::sphere(0.5), [0.0, 0.0, 0.0])
                .with_mass(1.0)
                .with_material(0.0, 0.5),
        );
        run(&mut world, 1.0);
        let hv = world.body(heavy).unwrap().velocity[0];
        let lv = world.body(light).unwrap().velocity[0];
        assert!(lv > hv, "light body leaves faster: heavy {hv} light {lv}");
        assert!(lv > 2.0, "momentum transferred: {lv}");
    }
}
