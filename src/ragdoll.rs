//! Ragdoll: jointed bone bodies with animation blending
//! (track B, 2026-12-27).
//!
//! Merges the two draft sources into one real system:
//! - the gameplay draft's blend policy (`gameplay-tools-net/
//!   src/ragdoll.rs`): per-bone physics weights, extremities
//!   hand over first on a hit, the root recovers first when
//!   getting up, settle detection by mean kinetic energy;
//! - the replacement crate's simulated body
//!   (`replacements/sevyn-physics-animation`): verlet bone
//!   particles, distance-constraint bones, joint angle
//!   limits, ground collision, seeded from the animated pose.
//!
//! Here the bones are simulated in-module (verlet + XPBD-style
//! constraint projection, plane/sphere colliders) so a
//! ragdoll works with no other system wired, and
//! `body_descs` / `joint_specs` export the same skeleton as
//! capsule bodies + ball/hinge joints for `rigid::PhysicsWorld`
//! when the host wants the full impulse solver (stacking,
//! friction manifolds, CCD) to own the corpse instead.
//! `sync_from_bodies` adopts solver state back for blending.
//!
//! Pose convention: world-space bone origins + orientations,
//! quaternion layout `[x, y, z, w]` exactly as `rigid::Quat`
//! and `anim::quat_slerp`, so poses move between animation,
//! ragdoll, and rigid bodies without conversion. Positions
//! are `math3::Vec3` like `anim_graph` / `ik`.
//!
//! Self-collision (v0.14.0): non-adjacent bone segments are
//! capsules that push each other apart (inverse-mass
//! projection + tangential friction), so limbs no longer
//! pass through the torso or each other; tier 0 disables
//! it as a declared adaptive trade. Rotational inertia
//! (v0.14.0): each bone carries the principal moments of a
//! solid capsule ([`Bone::inertia_principal`]); offset
//! impulses produce anisotropic angular velocity through
//! the inverse inertia in the segment frame, and rotational
//! kinetic energy counts toward settle detection.
//!
//! Twist (v0.18.0): each bone carries a
//! `ragdoll_twist::TwistBoneState` (anatomical swing/twist
//! budget by joint class, capsule inertia). The axial
//! component of angular velocity integrates into the
//! bone orientation in `derive_rotations`, clamped to
//! the anatomical twist range, so a forearm pronates and
//! a shin cannot spin without bound. Segment direction
//! still owns swing; full rigid orientation remains what
//! the rigid-world export is for.
//!
//! Honest limits: bone bodies are still particles with a
//! radius; joint limits on segment directions are cone /
//! hinge clamps, with anatomical limits on twist.

use crate::math3::{clamp, clamp01, Vec3};
use crate::ragdoll_twist::{
    decompose_swing_twist, JointClass, SwingTwistLimits, TwistBoneState,
};
use crate::rigid::{
    quat_from_axis_angle, quat_mul, quat_norm, quat_rotate, BodyDesc, JointKind, Quat, Shape,
    QUAT_IDENTITY,
};

/// Anatomical swing/twist budget for a bone, by name class
/// with the authored joint as fallback. The joint on a bone
/// limits the segment into it (see `humanoid`): the hand
/// bone's segment is the forearm (pronation lives there),
/// the foot bone's segment is the shin (knee twist budget).
fn twist_limits_for(bone: &Bone) -> SwingTwistLimits {
    let name = bone.name.as_str();
    let class = if name.starts_with("head") || name.starts_with("neck") {
        Some(JointClass::Neck)
    } else if name.starts_with("chest") || name.starts_with("spine") || name.starts_with("pelvis") {
        Some(JointClass::Spine)
    } else if name.starts_with("shoulder") {
        Some(JointClass::Shoulder)
    } else if name.starts_with("elbow") {
        Some(JointClass::Elbow)
    } else if name.starts_with("hand") || name.starts_with("forearm") || name.starts_with("wrist") {
        Some(JointClass::Forearm)
    } else if name.starts_with("knee") || name.starts_with("thigh") || name.starts_with("hip") {
        Some(JointClass::Hip)
    } else if name.starts_with("foot") || name.starts_with("shin") || name.starts_with("ankle") {
        Some(JointClass::Knee)
    } else {
        None
    };
    match class {
        Some(c) => c.limits(),
        None => match bone.joint {
            BoneJoint::Ball { cone_deg } => SwingTwistLimits::new(cone_deg, -45.0, 45.0),
            BoneJoint::Hinge { min_deg, max_deg, .. } => {
                SwingTwistLimits::new(min_deg.abs().max(max_deg.abs()), -10.0, 10.0)
            }
        },
    }
}

/// Fresh per-bone twist states: identity rest (twist is
/// relative to the segment-derived orientation), bone axis
/// = rest segment direction (child offset for roots),
/// inertia from the capsule principal moments.
fn fresh_twist_states(bones: &[Bone]) -> Vec<TwistBoneState> {
    bones
        .iter()
        .enumerate()
        .map(|(i, bone)| {
            let axis = if bone.rest_offset.length_sq() > 1e-8 {
                bone.rest_offset.normalized()
            } else {
                bones
                    .iter()
                    .find(|b| b.parent == Some(i))
                    .map(|c| c.rest_offset.normalized())
                    .filter(|a| a.length_sq() > 0.5)
                    .unwrap_or(Vec3::UP)
            };
            let (axial, transverse) = bone.inertia_principal();
            TwistBoneState::new(
                QUAT_IDENTITY,
                axis,
                twist_limits_for(bone),
                axial,
                transverse,
            )
        })
        .collect()
}

// ---------------------------------------------------------------- quat helpers
// Same [x, y, z, w] layout as rigid::Quat / anim quaternions.

pub fn quat_dot(a: Quat, b: Quat) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Shortest-arc spherical interpolation (mirrors
/// `anim::quat_slerp`; kept local so this module does not
/// pull the mesh/animation-mixer dependency chain).
pub fn quat_slerp(a: Quat, b: Quat, t: f32) -> Quat {
    let a = quat_norm(a);
    let mut b = quat_norm(b);
    let mut dot = quat_dot(a, b);
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    let t = clamp01(t);
    if dot > 0.9995 {
        return quat_norm([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]);
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    let sin_theta = theta.sin();
    let wa = ((1.0 - t) * theta).sin() / sin_theta;
    let wb = (t * theta).sin() / sin_theta;
    [
        a[0] * wa + b[0] * wb,
        a[1] * wa + b[1] * wb,
        a[2] * wa + b[2] * wb,
        a[3] * wa + b[3] * wb,
    ]
}

/// Angle between orientations, radians in [0, pi].
pub fn quat_angle_to(a: Quat, b: Quat) -> f32 {
    (2.0 * quat_dot(quat_norm(a), quat_norm(b))
        .abs()
        .clamp(0.0, 1.0)
        .acos())
    .min(std::f32::consts::PI)
}

/// Shortest-arc rotation taking unit `from` to unit `to`.
pub fn quat_from_unit_vectors(from: Vec3, to: Vec3) -> Quat {
    let f = from.normalized();
    let t = to.normalized();
    let dot = f.dot(t);
    if dot > 0.99999 {
        return QUAT_IDENTITY;
    }
    if dot < -0.99999 {
        // Opposite: any perpendicular axis.
        let axis = if f.x.abs() < 0.9 {
            f.cross(Vec3::new(1.0, 0.0, 0.0))
        } else {
            f.cross(Vec3::UP)
        };
        return quat_from_axis_angle(axis.to_array(), std::f32::consts::PI);
    }
    let axis = f.cross(t);
    quat_norm([axis.x, axis.y, axis.z, 1.0 + dot])
}

fn rotate(q: Quat, v: Vec3) -> Vec3 {
    Vec3::from_array(quat_rotate(q, v.to_array()))
}

/// Clamp a bone's rotation to its joint cone around the rest
/// orientation (gameplay draft, kept as a public helper for
/// hosts driving bones from the rigid solver).
pub fn clamp_joint(rest: Quat, desired: Quat, limit_deg: f32) -> Quat {
    let angle = quat_angle_to(rest, desired);
    let limit = limit_deg.to_radians();
    if angle <= limit || angle < 1e-6 {
        desired
    } else {
        quat_slerp(rest, desired, limit / angle)
    }
}

// ---------------------------------------------------------------- skeleton

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoneJoint {
    /// Ball joint: child segment may deviate from its rest
    /// direction (relative to the parent segment) by at most
    /// `cone_deg`.
    Ball { cone_deg: f32 },
    /// Hinge: child segment rotates about `axis` (parent-bone
    /// space at seed time) between `min_deg` and `max_deg`
    /// relative to its rest direction. Elbows and knees.
    Hinge {
        axis: Vec3,
        min_deg: f32,
        max_deg: f32,
    },
}

impl Default for BoneJoint {
    fn default() -> Self {
        BoneJoint::Ball { cone_deg: 90.0 }
    }
}

#[derive(Clone, Debug)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    /// Offset from parent bone origin in parent space (rest pose).
    pub rest_offset: Vec3,
    pub mass: f32,
    /// Capsule radius of the bone body (collision + export).
    pub radius: f32,
    pub joint: BoneJoint,
}

impl Bone {
    pub fn new(name: &str, parent: Option<usize>, rest_offset: Vec3, mass: f32) -> Self {
        Self {
            name: name.to_string(),
            parent,
            rest_offset,
            mass: mass.max(0.01),
            radius: 0.08,
            joint: BoneJoint::default(),
        }
    }
    pub fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius.max(0.01);
        self
    }
    pub fn with_joint(mut self, joint: BoneJoint) -> Self {
        self.joint = joint;
        self
    }
    /// Depth in the chain (0 = root). Staggers blend rates.
    pub fn depth(&self, bones: &[Bone]) -> usize {
        let mut d = 0;
        let mut cur = self.parent;
        while let Some(p) = cur {
            d += 1;
            cur = bones.get(p).and_then(|b| b.parent);
            if d > bones.len() {
                break; // malformed cycle guard
            }
        }
        d
    }
    /// Rest length of the segment parent -> this bone.
    pub fn segment_length(&self) -> f32 {
        self.rest_offset.length()
    }
    /// Principal moments of inertia of the bone body as a
    /// solid capsule (cylinder + hemispherical caps,
    /// length = segment length, radius = bone radius):
    /// `(axial, transverse)` — about the segment axis and
    /// about any axis perpendicular to it through the
    /// centre. Axial << transverse for a limb, which is
    /// why a limb spins easily about its own axis and
    /// resists tumbling.
    pub fn inertia_principal(&self) -> (f32, f32) {
        let m = self.mass;
        let r = self.radius;
        let l = self.segment_length().max(r);
        let axial = 0.5 * m * r * r;
        // Rod term m L^2 / 12 + radial term 3 m r^2 / 12
        // (solid cylinder transverse moment).
        let transverse = m * (l * l + 3.0 * r * r) / 12.0;
        (axial.max(1e-9), transverse.max(1e-9))
    }
    /// Apply the inverse inertia tensor in the segment
    /// frame: `axis` is the current world segment
    /// direction, `torque` a world torque (or angular
    /// impulse). Returns angular acceleration (or delta
    /// angular velocity). Exact for an axisymmetric
    /// capsule at any twist.
    pub fn apply_inverse_inertia(&self, axis: Vec3, torque: Vec3) -> Vec3 {
        let (axial, transverse) = self.inertia_principal();
        let a = axis.normalized();
        if a.length_sq() < 0.5 {
            return torque * (1.0 / transverse);
        }
        let parallel = a * torque.dot(a);
        let perp = torque - parallel;
        parallel * (1.0 / axial) + perp * (1.0 / transverse)
    }
    /// Rotational kinetic energy for angular velocity
    /// `omega` about segment `axis`: 1/2 omega . (I omega).
    pub fn rotational_kinetic_energy(&self, axis: Vec3, omega: Vec3) -> f32 {
        let (axial, transverse) = self.inertia_principal();
        let a = axis.normalized();
        let parallel = if a.length_sq() > 0.5 {
            omega.dot(a)
        } else {
            0.0
        };
        let perp_sq = (omega.length_sq() - parallel * parallel).max(0.0);
        0.5 * (axial * parallel * parallel + transverse * perp_sq)
    }
}

/// World-space bone pose: origins + orientations per bone.
#[derive(Clone, Debug, Default)]
pub struct Pose {
    pub positions: Vec<Vec3>,
    pub rotations: Vec<Quat>,
}

impl Pose {
    pub fn identity(bone_count: usize) -> Self {
        Self {
            positions: vec![Vec3::ZERO; bone_count],
            rotations: vec![QUAT_IDENTITY; bone_count],
        }
    }
    /// Per-bone weighted blend: weight 0 = `a` (animation),
    /// 1 = `b` (physics). Exact endpoints reproduce the
    /// source pose bit-for-bit, not lerp round-off.
    pub fn blend(a: &Pose, b: &Pose, weights: &[f32]) -> Pose {
        let n = a.positions.len().min(b.positions.len()).min(weights.len());
        let mut out = Pose::identity(n);
        for i in 0..n {
            let w = clamp01(weights[i]);
            if w <= 0.0 {
                out.positions[i] = a.positions[i];
                out.rotations[i] = a.rotations[i];
            } else if w >= 1.0 {
                out.positions[i] = b.positions[i];
                out.rotations[i] = b.rotations[i];
            } else {
                out.positions[i] = a.positions[i].lerp(b.positions[i], w);
                out.rotations[i] = quat_slerp(a.rotations[i], b.rotations[i], w);
            }
        }
        out
    }
    /// World pose from root position + per-bone rotations
    /// down the chain (rest offsets rotated by the parent).
    pub fn from_chain(bones: &[Bone], root: Vec3, rotations: &[Quat]) -> Pose {
        let mut pose = Pose::identity(bones.len());
        for (i, bone) in bones.iter().enumerate() {
            pose.rotations[i] = rotations.get(i).copied().unwrap_or(QUAT_IDENTITY);
            pose.positions[i] = match bone.parent {
                None => root,
                Some(p) => {
                    let parent_rot = pose.rotations.get(p).copied().unwrap_or(QUAT_IDENTITY);
                    pose.positions[p] + rotate(parent_rot, bone.rest_offset)
                }
            };
        }
        pose
    }
    /// Rest pose standing at `root` (identity rotations).
    pub fn rest(bones: &[Bone], root: Vec3) -> Pose {
        Self::from_chain(bones, root, &vec![QUAT_IDENTITY; bones.len()])
    }
}

/// Closest points between segments p1-q1 and p2-q2
/// (Ericson RTCD 5.1.9).
fn closest_segment_segment(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (mut s, mut t);
    if a <= 1e-12 && e <= 1e-12 {
        return (p1, p2);
    } else if a <= 1e-12 {
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            s = if denom > 1e-12 {
                clamp((b * f - c * e) / denom, 0.0, 1.0)
            } else {
                0.0
            };
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    (p1 + d1 * s, p2 + d2 * t)
}

// ---------------------------------------------------------------- colliders / knobs

#[derive(Clone, Copy, Debug)]
pub enum RagdollCollider {
    Plane {
        normal: Vec3,
        d: f32,
        friction: f32,
    },
    Sphere {
        centre: Vec3,
        radius: f32,
        friction: f32,
    },
}

impl RagdollCollider {
    pub fn ground(y: f32) -> Self {
        RagdollCollider::Plane {
            normal: Vec3::UP,
            d: y,
            friction: 0.6,
        }
    }
}

/// Per-tier solver budget (tier numbering as in
/// `temporal::assign_tier`: 0 weakest, 2 full). Lower tiers
/// simulate fewer bones — bones past the cap follow their
/// parent rigidly, so a tier-0 ragdoll still reads correctly
/// at distance — with fewer substeps / iterations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RagdollKnobs {
    pub substeps: usize,
    pub iterations: usize,
    pub max_simulated_bones: usize,
    /// Bone-vs-bone capsule self-collision. Off at tier 0
    /// (declared trade: distant ragdolls may interpenetrate
    /// limbs), on at tiers 1-2.
    pub self_collision: bool,
}

pub fn knobs_for_tier(tier: u8) -> RagdollKnobs {
    match tier {
        0 => RagdollKnobs {
            substeps: 2,
            iterations: 4,
            max_simulated_bones: 8,
            self_collision: false,
        },
        1 => RagdollKnobs {
            substeps: 4,
            iterations: 8,
            max_simulated_bones: 16,
            self_collision: true,
        },
        _ => RagdollKnobs {
            substeps: 8,
            iterations: 16,
            max_simulated_bones: 64,
            self_collision: true,
        },
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RagdollCost {
    pub steps: u64,
    pub substeps: u64,
    pub constraint_solves: u64,
    pub collisions: u64,
    pub simulated_bones: u64,
    pub kinematic_bones: u64,
    pub self_collision_pairs: u64,
    pub self_collisions: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RagdollState {
    Animated,
    BlendingIn,
    Active,
    BlendingOut,
    Settled,
}

// ---------------------------------------------------------------- ragdoll

#[derive(Clone, Debug)]
pub struct Ragdoll {
    pub bones: Vec<Bone>,
    /// Per-bone physics weight in [0, 1].
    pub weights: Vec<f32>,
    /// Per-bone weight ceiling (partial ragdoll: 1 = full,
    /// 0 = stays animated, e.g. hit-react arm only).
    pub weight_caps: Vec<f32>,
    pub state: RagdollState,
    /// Base blend rate (weight/sec); extremities scale up on
    /// blend-in, the root leads on blend-out.
    pub blend_rate: f32,
    /// Mean kinetic energy per kg below which the body is still.
    pub settle_energy_threshold: f32,
    pub settle_time_required: f32,
    pub gravity: Vec3,
    pub damping: f32,
    /// Joint-limit correction fraction per substep (see
    /// `apply_joint_limit`): 1 = hard snap (unstable in
    /// verlet), lower = softer anatomical limit.
    pub joint_limit_stiffness: f32,
    /// Stability cap on bone speed (m/s): verlet constraint
    /// fighting in pathological folded poses cannot
    /// accelerate a bone past this, so the body always
    /// recovers and settles instead of exploding.
    pub max_bone_speed: f32,
    pub colliders: Vec<RagdollCollider>,
    pub knobs: RagdollKnobs,
    pub cost: RagdollCost,
    // Simulated bone bodies (verlet).
    positions: Vec<Vec3>,
    previous: Vec<Vec3>,
    velocities: Vec<Vec3>,
    rotations: Vec<Quat>,
    angular_velocities: Vec<Vec3>,
    /// Per-bone anatomical twist state (v0.18.0), integrated
    /// into `rotations` in `derive_rotations`.
    twist_states: Vec<TwistBoneState>,
    /// Seed pose the segment rest directions are measured from.
    seed_positions: Vec<Vec3>,
    seed_rotations: Vec<Quat>,
    still_time: f32,
    last_dt: f32,
}

impl Ragdoll {
    pub fn new(bones: Vec<Bone>) -> Self {
        let n = bones.len();
        let rest = Pose::rest(&bones, Vec3::ZERO);
        let twist_states = fresh_twist_states(&bones);
        Self {
            bones,
            weights: vec![0.0; n],
            weight_caps: vec![1.0; n],
            state: RagdollState::Animated,
            blend_rate: 4.0,
            settle_energy_threshold: 0.02,
            settle_time_required: 0.6,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            damping: 0.3, // 1/s exponential rate
            joint_limit_stiffness: 0.15,
            max_bone_speed: 50.0,
            colliders: vec![RagdollCollider::ground(0.0)],
            knobs: knobs_for_tier(2),
            cost: RagdollCost::default(),
            positions: rest.positions.clone(),
            previous: rest.positions.clone(),
            velocities: vec![Vec3::ZERO; n],
            rotations: rest.rotations.clone(),
            angular_velocities: vec![Vec3::ZERO; n],
            twist_states,
            seed_positions: rest.positions,
            seed_rotations: rest.rotations,
            still_time: 0.0,
            last_dt: 1.0 / 60.0,
        }
    }

    /// 13-bone humanoid (pelvis, chest, head, arms, legs)
    /// standing at `root` = pelvis position, facing +Z.
    /// Elbows/knees are hinges; shoulders/hips are ball joints.
    pub fn humanoid(root: Vec3) -> Self {
        // Elbow segments run along +-X (flex about Y, hand
        // swings forward); knee segments run along -Y
        // (flex about X, shin swings backward).
        let elbow = |min_deg: f32, max_deg: f32| BoneJoint::Hinge {
            axis: Vec3::new(0.0, 1.0, 0.0),
            min_deg,
            max_deg,
        };
        let knee = |min_deg: f32, max_deg: f32| BoneJoint::Hinge {
            axis: Vec3::new(1.0, 0.0, 0.0),
            min_deg,
            max_deg,
        };
        let bones = vec![
            Bone::new("pelvis", None, Vec3::ZERO, 12.0).with_radius(0.16),
            Bone::new("chest", Some(0), Vec3::new(0.0, 0.4, 0.0), 14.0).with_radius(0.17),
            Bone::new("head", Some(1), Vec3::new(0.0, 0.35, 0.0), 5.0).with_radius(0.12),
            Bone::new("shoulder_l", Some(1), Vec3::new(-0.22, 0.12, 0.0), 2.0),
            Bone::new("elbow_l", Some(3), Vec3::new(-0.28, 0.0, 0.0), 1.5),
            // The joint on a bone limits the segment into it,
            // so the elbow hinge lives on the hand bone
            // (forearm segment), the knee hinge on the foot.
            Bone::new("hand_l", Some(4), Vec3::new(-0.26, 0.0, 0.0), 0.6)
                .with_joint(elbow(-5.0, 145.0)),
            Bone::new("shoulder_r", Some(1), Vec3::new(0.22, 0.12, 0.0), 2.0),
            Bone::new("elbow_r", Some(6), Vec3::new(0.28, 0.0, 0.0), 1.5),
            Bone::new("hand_r", Some(7), Vec3::new(0.26, 0.0, 0.0), 0.6)
                .with_joint(elbow(-5.0, 145.0)),
            Bone::new("knee_l", Some(0), Vec3::new(-0.13, -0.435, 0.0), 6.0),
            Bone::new("foot_l", Some(9), Vec3::new(0.0, -0.435, 0.0), 2.0)
                .with_joint(knee(-5.0, 145.0)),
            Bone::new("knee_r", Some(0), Vec3::new(0.13, -0.435, 0.0), 6.0),
            Bone::new("foot_r", Some(11), Vec3::new(0.0, -0.435, 0.0), 2.0)
                .with_joint(knee(-5.0, 145.0)),
        ];
        let mut ragdoll = Self::new(bones);
        ragdoll.seed(&Pose::rest(&ragdoll.bones.clone(), root), Vec3::ZERO);
        ragdoll
    }

    pub fn set_tier(&mut self, tier: u8) {
        self.knobs = knobs_for_tier(tier);
    }

    /// Seed the bone bodies from an animation pose (the
    /// standard ragdoll entry point: physics starts exactly
    /// where animation left the body, with its velocity).
    pub fn seed(&mut self, pose: &Pose, root_velocity: Vec3) {
        self.twist_states = fresh_twist_states(&self.bones);
        for i in 0..self.bones.len() {
            let p = pose.positions.get(i).copied().unwrap_or(Vec3::ZERO);
            self.positions[i] = p;
            self.previous[i] = p - root_velocity * self.last_dt;
            self.velocities[i] = root_velocity;
            self.rotations[i] = pose.rotations.get(i).copied().unwrap_or(QUAT_IDENTITY);
            self.angular_velocities[i] = Vec3::ZERO;
            self.seed_positions[i] = p;
            self.seed_rotations[i] = self.rotations[i];
        }
        // Depenetrate the seed pose: a bone seeded inside a
        // collider would otherwise convert the projection
        // into launch velocity (penetration / substep_h) on
        // the first step. Previous is reset after, so the
        // correction adds no velocity.
        for i in 0..self.bones.len() {
            self.previous[i] = self.positions[i];
            self.collide_bone(i);
            self.previous[i] = self.positions[i] - root_velocity * self.last_dt;
        }
    }

    /// Hit reaction: seed from the animated pose, apply the
    /// impulse to the struck bone (neighbours share it by
    /// falloff), and start handing bones to physics.
    pub fn activate(
        &mut self,
        anim: &Pose,
        root_velocity: Vec3,
        struck_bone: usize,
        impulse: Vec3,
    ) {
        self.seed(anim, root_velocity);
        self.state = RagdollState::BlendingIn;
        self.still_time = 0.0;
        self.apply_impulse(struck_bone, impulse, Vec3::ZERO);
        if let Some(bone) = self.bones.get(struck_bone) {
            let dv = impulse * (1.0 / bone.mass);
            if let Some(p) = bone.parent {
                self.add_velocity(p, dv * 0.35);
            }
            for i in 0..self.bones.len() {
                if self.bones[i].parent == Some(struck_bone) {
                    self.add_velocity(i, dv * 0.5);
                }
            }
        }
    }

    /// Recover: blend back to animation, root first, so the
    /// character stands up from the pelvis.
    pub fn recover(&mut self) {
        if matches!(
            self.state,
            RagdollState::Active | RagdollState::Settled | RagdollState::BlendingIn
        ) {
            self.state = RagdollState::BlendingOut;
        }
    }

    fn add_velocity(&mut self, bone: usize, dv: Vec3) {
        if bone < self.velocities.len() {
            self.velocities[bone] = self.velocities[bone] + dv;
            self.previous[bone] = self.previous[bone] - dv * self.last_dt;
        }
    }

    /// Impulse at a bone, optionally offset from its origin
    /// (offset produces angular velocity via the bone's
    /// approximate capsule inertia). Wakes a settled ragdoll.
    pub fn apply_impulse(&mut self, bone: usize, impulse: Vec3, offset: Vec3) {
        let Some(b) = self.bones.get(bone) else {
            return;
        };
        let mass = b.mass;
        let radius = b.radius;
        let dv = impulse * (1.0 / mass);
        self.add_velocity(bone, dv);
        if offset.length_sq() > 1e-12 {
            // Anisotropic capsule inertia in the segment
            // frame (axial vs transverse moments differ by
            // an order of magnitude on a limb).
            let _ = (mass, radius);
            let axis = self.segment_axis(bone);
            let delta_omega = self.bones[bone].apply_inverse_inertia(axis, offset.cross(impulse));
            self.angular_velocities[bone] = self.angular_velocities[bone] + delta_omega;
        }
        if self.state == RagdollState::Settled {
            self.state = RagdollState::Active;
            self.still_time = 0.0;
        }
    }

    pub fn bone_velocity(&self, bone: usize) -> Vec3 {
        self.velocities.get(bone).copied().unwrap_or(Vec3::ZERO)
    }
    /// Current world direction of bone `bone`'s segment
    /// (parent -> bone, or bone -> first child for roots).
    pub fn segment_axis(&self, bone: usize) -> Vec3 {
        let Some(b) = self.bones.get(bone) else {
            return Vec3::UP;
        };
        let dir = match b.parent {
            Some(p) => self.positions[bone] - self.positions[p],
            None => {
                let child = (0..self.bones.len()).find(|&j| self.bones[j].parent == Some(bone));
                match child {
                    Some(c) => self.positions[c] - self.positions[bone],
                    None => Vec3::UP,
                }
            }
        };
        let n = dir.normalized();
        if n.length_sq() > 0.5 {
            n
        } else {
            Vec3::UP
        }
    }
    /// Angular momentum I * omega in the segment frame.
    pub fn angular_momentum(&self, bone: usize) -> Vec3 {
        let Some(b) = self.bones.get(bone) else {
            return Vec3::ZERO;
        };
        let (axial, transverse) = b.inertia_principal();
        let axis = self.segment_axis(bone);
        let omega = self.angular_velocities[bone];
        let parallel = axis * omega.dot(axis);
        parallel * axial + (omega - parallel) * transverse
    }
    pub fn bone_angular_velocity(&self, bone: usize) -> Vec3 {
        self.angular_velocities
            .get(bone)
            .copied()
            .unwrap_or(Vec3::ZERO)
    }
    /// Current anatomical twist of a bone about its segment
    /// axis, radians relative to the segment-derived
    /// orientation (v0.18.0). Bounded by the joint class
    /// budget; zero before any axial angular velocity.
    pub fn bone_twist_angle(&self, bone: usize) -> f32 {
        match self.twist_states.get(bone) {
            Some(state) => {
                decompose_swing_twist(state.orientation, state.bone_axis).twist_angle_rad
            }
            None => 0.0,
        }
    }
    pub fn bone_twist_state(&self, bone: usize) -> Option<&TwistBoneState> {
        self.twist_states.get(bone)
    }
    pub fn physics_pose(&self) -> Pose {
        Pose {
            positions: self.positions.clone(),
            rotations: self.rotations.clone(),
        }
    }
    pub fn mean_kinetic_energy(&self) -> f32 {
        let total_mass: f32 = self.bones.iter().map(|b| b.mass).sum();
        if total_mass <= 0.0 {
            return 0.0;
        }
        let linear: f32 = self
            .bones
            .iter()
            .zip(&self.velocities)
            .map(|(b, v)| 0.5 * b.mass * v.length_sq())
            .sum();
        let rotational: f32 = (0..self.bones.len())
            .map(|i| {
                self.bones[i].rotational_kinetic_energy(
                    self.segment_axis(i),
                    self.angular_velocities[i],
                )
            })
            .sum();
        (linear + rotational) / total_mass
    }
    pub fn is_settled(&self) -> bool {
        self.state == RagdollState::Settled
    }
    pub fn fully_physics(&self) -> bool {
        self.weights
            .iter()
            .zip(&self.weight_caps)
            .all(|(w, cap)| *w >= cap - 0.001)
    }
    pub fn fully_animated(&self) -> bool {
        self.weights.iter().all(|w| *w <= 0.001)
    }
    /// Largest bone-length error vs rest (constraint quality).
    pub fn max_bone_error(&self) -> f32 {
        let mut worst = 0.0f32;
        for bone in &self.bones {
            if let Some(p) = bone.parent {
                let idx = self
                    .bones
                    .iter()
                    .position(|b| std::ptr::eq(b, bone))
                    .unwrap();
                let err =
                    (self.positions[idx].distance(self.positions[p]) - bone.segment_length()).abs();
                worst = worst.max(err);
            }
        }
        worst
    }
    /// Deterministic state hash (replay / network checksum).
    pub fn state_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for p in &self.positions {
            for v in [p.x, p.y, p.z] {
                h ^= (v * 10_000.0) as i64 as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    fn simulated(&self, bone: usize) -> bool {
        bone < self.knobs.max_simulated_bones
    }

    /// One verlet substep: integrate, then project distance /
    /// joint-limit / collision constraints. `anim` + `pull`
    /// blend the bodies toward the animation pose while
    /// handing over (pull 1 = fully kinematic follow).
    fn simulate(&mut self, dt: f32, anim: &Pose) {
        let substeps = self.knobs.substeps.max(1);
        let h = dt / substeps as f32;
        self.cost.substeps += substeps as u64;
        for _ in 0..substeps {
            // Integrate.
            for i in 0..self.bones.len() {
                if !self.simulated(i) {
                    // Kinematic follow: rigid offset from parent.
                    if let Some(p) = self.bones[i].parent {
                        let target = self.positions[p]
                            + rotate(self.rotations[p], self.bones[i].rest_offset);
                        self.previous[i] = self.positions[i];
                        self.positions[i] = target;
                    }
                    self.cost.kinematic_bones += 1;
                    continue;
                }
                self.cost.simulated_bones += 1;
                let velocity = (self.positions[i] - self.previous[i]) * (-self.damping * h).exp();
                self.previous[i] = self.positions[i];
                self.positions[i] = self.positions[i] + velocity + self.gravity * (h * h);
                // Blend pull: while weight < cap the body is
                // still partly animation-driven.
                let cap = self.weight_caps[i];
                let pull = if cap > 1e-6 {
                    clamp01(1.0 - self.weights[i] / cap)
                } else {
                    1.0
                };
                if pull > 0.0 {
                    if let Some(target) = anim.positions.get(i) {
                        // Rate-based pull (per second, not per
                        // substep — a per-substep fraction is a
                        // kinematic snap that slingshots the
                        // body when the weight reaches 1).
                        let k = pull * pull * (1.0 - (-12.0 * h).exp());
                        self.positions[i] = self.positions[i].lerp(*target, k);
                    }
                }
            }
            // Project constraints, then collide once (friction
            // applied per iteration would compound to a full
            // stop and fight the distance constraints).
            for _ in 0..self.knobs.iterations.max(1) {
                self.project_constraints();
            }
            for i in 0..self.bones.len() {
                if self.simulated(i) {
                    self.apply_joint_limit(i);
                }
            }
            if self.knobs.self_collision {
                self.self_collide();
            }
            for i in 0..self.bones.len() {
                self.collide_bone(i);
            }
            // Derive velocities + orientations.
            for i in 0..self.bones.len() {
                self.velocities[i] = (self.positions[i] - self.previous[i]) * (1.0 / h);
            }
            self.derive_rotations(h);
        }
    }

    fn project_constraints(&mut self) {
        // Distance constraints parent -> child.
        for i in 0..self.bones.len() {
            let Some(p) = self.bones[i].parent else {
                continue;
            };
            self.cost.constraint_solves += 1;
            let rest = self.bones[i].segment_length();
            if rest < 1e-8 {
                continue;
            }
            let delta = self.positions[i] - self.positions[p];
            let dist = delta.length().max(1e-9);
            let diff = (dist - rest) / dist;
            let (wp, wi) = (
                if self.simulated(p) {
                    1.0 / self.bones[p].mass
                } else {
                    0.0
                },
                if self.simulated(i) {
                    1.0 / self.bones[i].mass
                } else {
                    0.0
                },
            );
            let sum = wp + wi;
            if sum <= 0.0 {
                continue;
            }
            self.positions[p] = self.positions[p] + delta * (diff * wp / sum);
            self.positions[i] = self.positions[i] - delta * (diff * wi / sum);
        }
    }

    /// Clamp bone `i`'s segment direction to its joint limit,
    /// measured against the seed pose relative to the parent
    /// segment (so limits travel with the body).
    fn apply_joint_limit(&mut self, i: usize) {
        let Some(p) = self.bones[i].parent else {
            return;
        };
        let before = self.positions[i];
        let mut target: Option<Vec3> = None;
        let seg = self.positions[i] - self.positions[p];
        let seg_len = seg.length();
        if seg_len < 1e-8 {
            return;
        }
        let seg_dir = seg * (1.0 / seg_len);
        // Reference direction: seed segment direction rotated
        // by however the parent segment has turned since seed.
        let seed_seg = (self.seed_positions[i] - self.seed_positions[p]).normalized();
        // Parent-frame turn since seed: how the segment into
        // the parent has rotated (for a root parent, how its
        // segment to its first child has rotated). Both the
        // reference direction and the hinge axis are carried
        // by this turn — never by a rotation derived from
        // this bone's own segment, which would make the
        // hinge axis chase the segment it constrains and
        // pump energy into the body.
        let turn = match self.bones[p].parent {
            Some(gp) => {
                let seed_parent = (self.seed_positions[p] - self.seed_positions[gp]).normalized();
                let now_parent = (self.positions[p] - self.positions[gp]).normalized();
                if seed_parent.length_sq() < 0.5 || now_parent.length_sq() < 0.5 {
                    QUAT_IDENTITY
                } else {
                    quat_from_unit_vectors(seed_parent, now_parent)
                }
            }
            None => {
                let first_child = (0..self.bones.len()).find(|&j| self.bones[j].parent == Some(p));
                match first_child {
                    Some(c) => {
                        let seed_dir =
                            (self.seed_positions[c] - self.seed_positions[p]).normalized();
                        let now_dir = (self.positions[c] - self.positions[p]).normalized();
                        if seed_dir.length_sq() < 0.5 || now_dir.length_sq() < 0.5 {
                            QUAT_IDENTITY
                        } else {
                            quat_from_unit_vectors(seed_dir, now_dir)
                        }
                    }
                    None => QUAT_IDENTITY,
                }
            }
        };
        let reference = rotate(turn, seed_seg);
        if reference.length_sq() < 0.5 {
            return;
        }
        match self.bones[i].joint {
            BoneJoint::Ball { cone_deg } => {
                let cos = clamp(seg_dir.dot(reference), -1.0, 1.0);
                let angle = cos.acos();
                let limit = cone_deg.to_radians();
                if angle > limit && angle > 1e-6 {
                    let axis = reference.cross(seg_dir);
                    if axis.length() > 1e-8 {
                        let corrected = reference.rotate_axis(axis.normalized(), limit);
                        target = Some(self.positions[p] + corrected * seg_len);
                    }
                }
            }
            BoneJoint::Hinge {
                axis,
                min_deg,
                max_deg,
            } => {
                // Hinge axis in world: authored axis in parent
                // space, carried by the parent-frame turn.
                let axis_world = rotate(turn, rotate(self.seed_rotations[p], axis)).normalized();
                if axis_world.length_sq() < 0.5 {
                    return;
                }
                // Signed angle from reference to segment about the axis.
                let proj = |v: Vec3| (v - axis_world * v.dot(axis_world)).normalized();
                let (r, s) = (proj(reference), proj(seg_dir));
                if r.length_sq() < 0.5 || s.length_sq() < 0.5 {
                    return;
                }
                let signed = r.cross(s).dot(axis_world).atan2(clamp(r.dot(s), -1.0, 1.0));
                let clamped = clamp(signed, min_deg.to_radians(), max_deg.to_radians());
                // A hinge segment also stays in the plane
                // perpendicular to its axis (when the rest
                // segment does): project out-of-plane drift
                // back, then apply the angle clamp.
                let out_of_plane = seg_dir.dot(axis_world);
                if reference.dot(axis_world).abs() < 0.1
                    && out_of_plane.abs() > 1e-6
                    && out_of_plane.abs() < 0.7
                {
                    let in_plane = (seg_dir - axis_world * out_of_plane).normalized();
                    if in_plane.length_sq() > 0.5 {
                        target = Some(self.positions[p] + in_plane * seg_len);
                    }
                }
                if (clamped - signed).abs() > 1e-6 {
                    // Minimum correction: rotate the current
                    // segment by only the excess angle, never
                    // reset it to the reference direction
                    // (that teleports the bone every iteration
                    // and pumps energy into the verlet state).
                    let corrected = seg_dir.rotate_axis(axis_world, clamped - signed);
                    target = Some(self.positions[p] + corrected * seg_len);
                }
            }
        }
        // Soft limit: move only partway to the clamped
        // position. A hard snap every substep feeds the
        // verlet velocity derivation (snap / h) and the
        // violation grows without bound; a stiff-but-soft
        // correction applied once per substep is bounded
        // by the incoming drift.
        if let Some(target) = target {
            // Split the correction between child and parent
            // by inverse mass, like the distance constraint:
            // moving only the child does not conserve
            // momentum and pumps energy through the chain.
            let correction = (target - before) * self.joint_limit_stiffness;
            let wp = if self.simulated(p) {
                1.0 / self.bones[p].mass
            } else {
                0.0
            };
            let wi = if self.simulated(i) {
                1.0 / self.bones[i].mass
            } else {
                0.0
            };
            let sum = wp + wi;
            if sum > 0.0 {
                self.positions[i] = self.positions[i] + correction * (wi / sum);
                self.positions[p] = self.positions[p] - correction * (wp / sum);
            }
        }
    }

    /// Bone-vs-bone capsule self-collision. Segments are
    /// parent -> bone; pairs sharing an endpoint bone
    /// (parent/child, siblings) are skipped — they are
    /// joined, not colliding. Radius scale 0.85 models
    /// soft-tissue compression so a resting pose whose
    /// capsules merely touch does not jitter apart.
    /// Projection is inverse-mass weighted; tangential
    /// relative verlet velocity is bled as friction.
    fn self_collide(&mut self) {
        const RADIUS_SCALE: f32 = 0.85;
        const FRICTION: f32 = 0.4;
        let n = self.bones.len();
        // Segment endpoints per bone (root: to first child,
        // else a stub along +Y).
        let mut segments: Vec<Option<(Vec3, Vec3, usize, usize)>> = Vec::with_capacity(n);
        for i in 0..n {
            match self.bones[i].parent {
                Some(p) => segments.push(Some((self.positions[p], self.positions[i], p, i))),
                None => {
                    let child =
                        (0..n).find(|&j| self.bones[j].parent == Some(i));
                    match child {
                        Some(c) => {
                            segments.push(Some((self.positions[i], self.positions[c], i, c)))
                        }
                        None => segments.push(None),
                    }
                }
            }
        }
        for i in 0..n {
            let Some((a1, b1, ea1, eb1)) = segments[i] else {
                continue;
            };
            for j in (i + 1)..n {
                let Some((a2, b2, ea2, eb2)) = segments[j] else {
                    continue;
                };
                if ea1 == ea2 || ea1 == eb2 || eb1 == ea2 || eb1 == eb2 {
                    continue; // joined segments
                }
                self.cost.self_collision_pairs += 1;
                let (p1, p2) = closest_segment_segment(a1, b1, a2, b2);
                let delta = p1 - p2;
                let dist = delta.length();
                let min_dist =
                    (self.bones[i].radius + self.bones[j].radius) * RADIUS_SCALE;
                if dist >= min_dist {
                    continue;
                }
                let normal = if dist > 1e-8 {
                    delta * (1.0 / dist)
                } else {
                    // Coincident segments: separate sideways.
                    let axis = (b1 - a1).normalized();
                    let side = axis.cross(Vec3::UP).normalized();
                    if side.length_sq() > 0.5 {
                        side
                    } else {
                        Vec3::new(1.0, 0.0, 0.0)
                    }
                };
                let penetration = min_dist - dist;
                // Move the segment endpoint bones (the child
                // end carries the segment; parents are shared
                // structure and move only if simulated and
                // not the other segment's endpoint).
                let wi = if self.simulated(eb1) {
                    1.0 / self.bones[eb1].mass
                } else {
                    0.0
                };
                let wj = if self.simulated(eb2) {
                    1.0 / self.bones[eb2].mass
                } else {
                    0.0
                };
                let sum = wi + wj;
                if sum <= 0.0 {
                    continue;
                }
                self.cost.self_collisions += 1;
                self.positions[eb1] =
                    self.positions[eb1] + normal * (penetration * wi / sum);
                self.positions[eb2] =
                    self.positions[eb2] - normal * (penetration * wj / sum);
                // Friction: bleed relative tangential motion.
                let vi = self.positions[eb1] - self.previous[eb1];
                let vj = self.positions[eb2] - self.previous[eb2];
                let rel = vi - vj;
                let tangential = rel - normal * rel.dot(normal);
                self.previous[eb1] =
                    self.previous[eb1] + tangential * (FRICTION * wi / sum);
                self.previous[eb2] =
                    self.previous[eb2] - tangential * (FRICTION * wj / sum);
                // Refresh cached segments for later pairs.
                if let Some(seg) = &mut segments[i] {
                    seg.1 = self.positions[eb1];
                }
                if let Some(seg) = &mut segments[j] {
                    seg.1 = self.positions[eb2];
                }
            }
        }
    }

    fn collide_bone(&mut self, i: usize) {
        let radius = self.bones[i].radius;
        for collider in self.colliders.clone() {
            let (normal, penetration, friction) = match collider {
                RagdollCollider::Plane {
                    normal,
                    d,
                    friction,
                } => {
                    let n = normal.normalized();
                    let dist = n.dot(self.positions[i]) - d;
                    (n, radius - dist, friction)
                }
                RagdollCollider::Sphere {
                    centre,
                    radius: sr,
                    friction,
                } => {
                    let delta = self.positions[i] - centre;
                    let dist = delta.length();
                    if dist < 1e-8 {
                        (Vec3::UP, radius + sr, friction)
                    } else {
                        (delta * (1.0 / dist), radius + sr - dist, friction)
                    }
                }
            };
            if penetration > 0.0 {
                self.cost.collisions += 1;
                self.positions[i] = self.positions[i] + normal * penetration;
                // Friction: bleed tangential verlet velocity.
                let velocity = self.positions[i] - self.previous[i];
                let tangential = velocity - normal * velocity.dot(normal);
                self.previous[i] = self.previous[i] + tangential * clamp01(friction);
            }
        }
    }

    /// Bone orientation from its segment direction (toward
    /// first child, else from parent), composed with the seed
    /// orientation so twist is preserved from animation.
    fn derive_rotations(&mut self, h: f32) {
        for i in 0..self.bones.len() {
            let child = (0..self.bones.len()).find(|&j| self.bones[j].parent == Some(i));
            let (seed_dir, now_dir) = match child {
                Some(c) => (
                    (self.seed_positions[c] - self.seed_positions[i]).normalized(),
                    (self.positions[c] - self.positions[i]).normalized(),
                ),
                None => match self.bones[i].parent {
                    Some(p) => (
                        (self.seed_positions[i] - self.seed_positions[p]).normalized(),
                        (self.positions[i] - self.positions[p]).normalized(),
                    ),
                    None => (Vec3::UP, Vec3::UP),
                },
            };
            let segment_rotation = if seed_dir.length_sq() > 0.5 && now_dir.length_sq() > 0.5 {
                let turn = quat_from_unit_vectors(seed_dir, now_dir);
                let seed = self.seed_rotations[i];
                // turn * seed (apply seed first, then world turn).
                quat_norm(quat_mul(turn, seed))
            } else {
                self.rotations[i]
            };
            // Twist (v0.18.0): the axial component of angular
            // velocity integrates into orientation through
            // the anatomical budget. Swing stays owned by
            // the segment direction above, so only the
            // component along the current segment axis feeds
            // the twist state; its orientation is relative
            // (identity rest) and composes on the right,
            // rotating about the local bone axis.
            let axis_world = self.segment_axis(i);
            let axial_omega = axis_world * self.angular_velocities[i].dot(axis_world);
            let state = &mut self.twist_states[i];
            // Twist state integrates in its rest frame; map
            // the world axial spin into that frame via the
            // segment rotation's inverse axis alignment:
            // axial spin about the segment is the same
            // scalar about the local bone axis.
            let local_axis = state.bone_axis;
            state.angular_velocity = local_axis * axial_omega.dot(axis_world);
            let twist = state.integrate(h, Vec3::ZERO, 2.0);
            self.rotations[i] = quat_norm(quat_mul(segment_rotation, twist));
            // Angular velocity decays as an impulse-response
            // record; the twist it produced persists in the
            // orientation above.
            self.angular_velocities[i] = self.angular_velocities[i] * (1.0 - clamp01(2.0 * h));
        }
    }

    /// Advance blend weights, simulation, and settle
    /// detection. Returns the blended pose to skin with.
    /// `anim` is the current animation pose (the get-up pose
    /// while blending out).
    pub fn update(&mut self, dt: f32, anim: &Pose) -> Pose {
        let dt = dt.max(1e-6);
        self.last_dt = dt;
        self.cost.steps += 1;
        match self.state {
            RagdollState::BlendingIn => {
                for i in 0..self.bones.len() {
                    let depth = self.bones[i].depth(&self.bones) as f32;
                    let rate = self.blend_rate * (0.6 + 0.25 * depth);
                    self.weights[i] = clamp01(self.weights[i] + rate * dt).min(self.weight_caps[i]);
                }
                self.simulate(dt, anim);
                if self.fully_physics() {
                    self.state = RagdollState::Active;
                }
            }
            RagdollState::BlendingOut => {
                for i in 0..self.bones.len() {
                    let depth = self.bones[i].depth(&self.bones) as f32;
                    let rate = self.blend_rate / (1.0 + 0.35 * depth);
                    self.weights[i] = clamp01(self.weights[i] - rate * dt);
                }
                self.simulate(dt, anim);
                if self.fully_animated() {
                    self.weights.iter_mut().for_each(|w| *w = 0.0);
                    self.state = RagdollState::Animated;
                }
            }
            RagdollState::Active => {
                self.simulate(dt, anim);
                if self.mean_kinetic_energy() < self.settle_energy_threshold {
                    self.still_time += dt;
                    if self.still_time >= self.settle_time_required {
                        self.state = RagdollState::Settled;
                    }
                } else {
                    self.still_time = 0.0;
                }
            }
            RagdollState::Settled => {
                // No simulation cost while settled; a fresh
                // impulse (apply_impulse) wakes it.
                if self.mean_kinetic_energy() > self.settle_energy_threshold * 8.0 {
                    self.state = RagdollState::Active;
                    self.still_time = 0.0;
                }
            }
            RagdollState::Animated => {
                // Track animation so a later activate() with a
                // stale pose still starts near the body.
                self.seed(anim, self.velocities.first().copied().unwrap_or(Vec3::ZERO));
            }
        }
        Pose::blend(anim, &self.physics_pose(), &self.weights)
    }

    // ------------------------------------------------------------ rigid export

    /// Capsule body descriptors for `rigid::PhysicsWorld`, one
    /// per bone, centred on the bone segment (origin -> first
    /// child, or a short stub for leaves), oriented along it.
    /// Spawn in bone order; `joint_specs` indices match.
    pub fn body_descs(&self, pose: &Pose) -> Vec<BodyDesc> {
        let mut descs = Vec::with_capacity(self.bones.len());
        for (i, bone) in self.bones.iter().enumerate() {
            let origin = pose.positions.get(i).copied().unwrap_or(Vec3::ZERO);
            let child = (0..self.bones.len()).find(|&j| self.bones[j].parent == Some(i));
            let (centre, dir, length) = match child {
                Some(c) => {
                    let end = pose.positions.get(c).copied().unwrap_or(origin);
                    let seg = end - origin;
                    let length = seg.length().max(0.05);
                    (origin + seg * 0.5, seg.normalized(), length)
                }
                None => (origin, Vec3::UP, bone.radius * 2.0),
            };
            let half_height = (length * 0.5 - bone.radius).max(0.01);
            let orientation = if dir.length_sq() > 0.5 {
                quat_from_unit_vectors(Vec3::UP, dir)
            } else {
                QUAT_IDENTITY
            };
            let mut desc =
                BodyDesc::dynamic(Shape::capsule(bone.radius, half_height), centre.to_array())
                    .with_mass(bone.mass);
            desc.orientation = orientation;
            desc.velocity = self.velocities[i].to_array();
            desc.angular_velocity = self.angular_velocities[i].to_array();
            desc.user_data = i as u64;
            descs.push(desc);
        }
        descs
    }

    /// Joint specs `(parent_bone, child_bone, kind)` for
    /// `PhysicsWorld::add_joint`. Anchors are the shared bone
    /// origin expressed in each capsule body's local frame
    /// (capsule axis is local +Y, centre at segment midpoint,
    /// so the parent's anchor is its +Y end and the child's
    /// is its -Y end, scaled by the actual segment lengths).
    pub fn joint_specs(&self, pose: &Pose) -> Vec<(usize, usize, JointKind)> {
        let mut specs = Vec::new();
        for (i, bone) in self.bones.iter().enumerate() {
            let Some(p) = bone.parent else { continue };
            let seg_len = |from: usize| -> f32 {
                let origin = pose.positions.get(from).copied().unwrap_or(Vec3::ZERO);
                match (0..self.bones.len()).find(|&j| self.bones[j].parent == Some(from)) {
                    Some(c) => origin
                        .distance(pose.positions.get(c).copied().unwrap_or(origin))
                        .max(0.05),
                    None => self.bones[from].radius * 2.0,
                }
            };
            let anchor_a = [0.0, seg_len(p) * 0.5, 0.0];
            let anchor_b = [0.0, -seg_len(i) * 0.5, 0.0];
            let kind = match bone.joint {
                BoneJoint::Ball { .. } => JointKind::Ball { anchor_a, anchor_b },
                BoneJoint::Hinge {
                    axis,
                    min_deg,
                    max_deg,
                } => JointKind::Hinge {
                    anchor_a,
                    anchor_b,
                    axis_a: axis.to_array(),
                    axis_b: axis.to_array(),
                    min_angle: Some(min_deg.to_radians()),
                    max_angle: Some(max_deg.to_radians()),
                    motor_speed: None,
                    motor_max_impulse: 0.0,
                },
            };
            specs.push((p, i, kind));
        }
        specs
    }

    /// Adopt rigid-solver state (per bone: position,
    /// orientation, velocity) back into the ragdoll, e.g.
    /// each frame while the host solver owns the body, so
    /// blending / settle / recover keep working.
    pub fn sync_from_bodies(&mut self, bodies: &[(Vec3, Quat, Vec3)]) {
        for (i, (pos, rot, vel)) in bodies.iter().enumerate().take(self.bones.len()) {
            self.positions[i] = *pos;
            self.previous[i] = *pos - *vel * self.last_dt;
            self.velocities[i] = *vel;
            self.rotations[i] = *rot;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    fn standing() -> (Ragdoll, Pose) {
        let ragdoll = Ragdoll::humanoid(Vec3::new(0.0, 0.95, 0.0));
        let pose = Pose::rest(&ragdoll.bones, Vec3::new(0.0, 0.95, 0.0));
        (ragdoll, pose)
    }

    #[test]
    fn blend_endpoints_are_exact() {
        let (ragdoll, anim) = standing();
        let mut phys = anim.clone();
        for p in &mut phys.positions {
            *p = *p + Vec3::new(1.0, -0.5, 0.0);
        }
        let n = ragdoll.bones.len();
        assert_eq!(
            Pose::blend(&anim, &phys, &vec![0.0; n]).positions,
            anim.positions
        );
        assert_eq!(
            Pose::blend(&anim, &phys, &vec![1.0; n]).positions,
            phys.positions
        );
        let half = Pose::blend(&anim, &phys, &vec![0.5; n]);
        assert!((half.positions[0].x - 0.5).abs() < 1e-6);
    }

    #[test]
    fn blend_in_extremities_lead_torso() {
        let (mut ragdoll, anim) = standing();
        ragdoll.activate(&anim, Vec3::ZERO, 1, Vec3::new(30.0, 0.0, 0.0));
        ragdoll.update(DT, &anim);
        assert!(
            ragdoll.weights[5] > ragdoll.weights[0],
            "hand {} vs pelvis {}",
            ragdoll.weights[5],
            ragdoll.weights[0]
        );
        assert_eq!(ragdoll.state, RagdollState::BlendingIn);
        for _ in 0..120 {
            ragdoll.update(DT, &anim);
        }
        assert!(ragdoll.fully_physics());
        assert!(matches!(
            ragdoll.state,
            RagdollState::Active | RagdollState::Settled
        ));
    }

    #[test]
    fn impulse_propagates_to_neighbours_by_mass() {
        let (mut ragdoll, anim) = standing();
        // Upper arm chain: shoulder_l (mass 2) struck with 10 N·s.
        ragdoll.activate(&anim, Vec3::ZERO, 3, Vec3::new(10.0, 0.0, 0.0));
        assert!((ragdoll.bone_velocity(3).x - 5.0).abs() < 1e-6);
        assert!(ragdoll.bone_velocity(1).x > 0.0 && ragdoll.bone_velocity(1).x < 5.0);
        assert!(ragdoll.bone_velocity(4).x > 0.0);
        assert_eq!(ragdoll.bone_velocity(2), Vec3::ZERO); // head not a neighbour
    }

    #[test]
    fn falls_settles_on_ground_with_bone_lengths() {
        let (mut ragdoll, anim) = standing();
        ragdoll.activate(&anim, Vec3::ZERO, 1, Vec3::new(60.0, 20.0, 0.0));
        for _ in 0..600 {
            ragdoll.update(DT, &anim);
        }
        let pose = ragdoll.physics_pose();
        for (i, p) in pose.positions.iter().enumerate() {
            assert!(
                p.y >= ragdoll.bones[i].radius - 0.02,
                "bone {i} below ground: {p:?}"
            );
            assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
        }
        assert!(
            ragdoll.max_bone_error() < 0.03,
            "bone error {}",
            ragdoll.max_bone_error()
        );
        assert!(ragdoll.is_settled(), "state {:?}", ragdoll.state);
        // Settled costs no simulation; an impulse wakes it.
        let substeps = ragdoll.cost.substeps;
        ragdoll.update(DT, &anim);
        assert_eq!(ragdoll.cost.substeps, substeps);
        ragdoll.apply_impulse(1, Vec3::new(200.0, 100.0, 0.0), Vec3::ZERO);
        assert_eq!(ragdoll.state, RagdollState::Active);
    }

    #[test]
    fn recover_blends_back_root_first() {
        let (mut ragdoll, anim) = standing();
        ragdoll.activate(&anim, Vec3::ZERO, 1, Vec3::new(40.0, 0.0, 0.0));
        for _ in 0..300 {
            ragdoll.update(DT, &anim);
        }
        ragdoll.recover();
        assert_eq!(ragdoll.state, RagdollState::BlendingOut);
        ragdoll.update(DT, &anim);
        assert!(
            ragdoll.weights[0] < ragdoll.weights[5],
            "pelvis recovers before hand"
        );
        let mut pose = anim.clone();
        for _ in 0..300 {
            pose = ragdoll.update(DT, &anim);
        }
        assert_eq!(ragdoll.state, RagdollState::Animated);
        assert!(ragdoll.fully_animated());
        assert_eq!(pose.positions, anim.positions, "back on the animation pose");
    }

    #[test]
    fn partial_ragdoll_respects_weight_caps() {
        let (mut ragdoll, anim) = standing();
        // Only the left arm goes physical (hit reaction).
        for cap in &mut ragdoll.weight_caps {
            *cap = 0.0;
        }
        for i in [3, 4, 5] {
            ragdoll.weight_caps[i] = 1.0;
        }
        ragdoll.activate(&anim, Vec3::ZERO, 4, Vec3::new(0.0, 0.0, 30.0));
        for _ in 0..180 {
            ragdoll.update(DT, &anim);
        }
        assert!(ragdoll.weights[5] > 0.99);
        assert_eq!(ragdoll.weights[0], 0.0);
        assert!(ragdoll.fully_physics(), "caps reached counts as full");
    }

    #[test]
    fn joint_cone_and_hinge_limits_hold() {
        // Cone clamp helper.
        let bent = quat_from_axis_angle([1.0, 0.0, 0.0], 170f32.to_radians());
        let clamped = clamp_joint(QUAT_IDENTITY, bent, 90.0);
        assert!((quat_angle_to(clamped, QUAT_IDENTITY).to_degrees() - 90.0).abs() < 0.5);

        // Simulated hinge on a controlled 3-bone arm:
        // signed angle about the hinge axis (Y) distinguishes
        // legal forward fold (+145) from hyperextension (-5),
        // which angle magnitude cannot.
        let arm = |impulse_z: f32| {
            let bones = vec![
                Bone::new("shoulder", None, Vec3::ZERO, 100.0),
                Bone::new("elbow", Some(0), Vec3::new(-0.28, 0.0, 0.0), 10.0),
                Bone::new("hand", Some(1), Vec3::new(-0.26, 0.0, 0.0), 1.0).with_joint(
                    BoneJoint::Hinge {
                        axis: Vec3::new(0.0, 1.0, 0.0),
                        min_deg: -5.0,
                        max_deg: 145.0,
                    },
                ),
            ];
            let mut ragdoll = Ragdoll::new(bones);
            ragdoll.gravity = Vec3::ZERO;
            ragdoll.colliders.clear();
            let anim = Pose::rest(&ragdoll.bones, Vec3::new(0.0, 1.0, 0.0));
            ragdoll.activate(&anim, Vec3::ZERO, 2, Vec3::new(0.0, 0.0, impulse_z));
            ragdoll.weights = vec![1.0; 3];
            ragdoll.state = RagdollState::Active;
            let mut min_signed = 0.0f32;
            let mut max_signed = 0.0f32;
            for _ in 0..240 {
                ragdoll.update(DT, &anim);
                let pose = ragdoll.physics_pose();
                let upper = (pose.positions[1] - pose.positions[0]).normalized();
                let fore = (pose.positions[2] - pose.positions[1]).normalized();
                let signed = upper
                    .cross(fore)
                    .y
                    .atan2(clamp(upper.dot(fore), -1.0, 1.0))
                    .to_degrees();
                // Forward fold (+Z) is positive about +Y for
                // a -X arm; hyperextension is negative.
                min_signed = min_signed.min(signed);
                max_signed = max_signed.max(signed);
            }
            assert!(ragdoll.max_bone_error() < 0.03);
            (min_signed, max_signed)
        };
        // Yanked backward: hyperextension stays bounded
        // (limit -5 plus soft-limit slack), never folds back.
        let (min_back, _) = arm(-3.0);
        assert!(
            min_back > -45.0,
            "elbow hyperextended to {min_back}deg (limit -5 + slack)"
        );
        // Yanked forward: the elbow folds legally.
        let (_, max_fwd) = arm(3.0);
        assert!(
            max_fwd > 30.0,
            "elbow should fold forward, reached {max_fwd}deg"
        );
    }

    #[test]
    fn sphere_collider_keeps_bones_out() {
        let (mut ragdoll, anim) = standing();
        ragdoll.colliders.push(RagdollCollider::Sphere {
            centre: Vec3::new(0.0, 0.5, 0.0),
            radius: 0.45,
            friction: 0.5,
        });
        ragdoll.activate(&anim, Vec3::ZERO, 0, Vec3::ZERO);
        for _ in 0..300 {
            ragdoll.update(DT, &anim);
        }
        for (i, p) in ragdoll.physics_pose().positions.iter().enumerate() {
            let d = p.distance(Vec3::new(0.0, 0.5, 0.0));
            assert!(
                d >= 0.45 + ragdoll.bones[i].radius - 0.03,
                "bone {i} inside sphere: d={d}"
            );
        }
    }

    #[test]
    fn rigid_export_matches_skeleton() {
        let (mut ragdoll, anim) = standing();
        ragdoll.activate(&anim, Vec3::new(1.0, 0.0, 0.0), 1, Vec3::ZERO);
        let descs = ragdoll.body_descs(&anim);
        assert_eq!(descs.len(), ragdoll.bones.len());
        let total_mass: f32 = descs.iter().map(|d| d.mass).sum();
        let bone_mass: f32 = ragdoll.bones.iter().map(|b| b.mass).sum();
        assert!((total_mass - bone_mass).abs() < 1e-4);
        assert!(descs
            .iter()
            .all(|d| matches!(d.collider.shape, Shape::Capsule { .. })));
        let specs = ragdoll.joint_specs(&anim);
        assert_eq!(specs.len(), ragdoll.bones.len() - 1);
        assert!(specs
            .iter()
            .any(|(_, _, k)| matches!(k, JointKind::Hinge { .. })));
        assert!(specs
            .iter()
            .any(|(_, _, k)| matches!(k, JointKind::Ball { .. })));
        // Sync back from solver state.
        let bodies: Vec<(Vec3, Quat, Vec3)> = descs
            .iter()
            .map(|d| (Vec3::from_array(d.position), d.orientation, Vec3::ZERO))
            .collect();
        ragdoll.sync_from_bodies(&bodies);
        assert!(ragdoll.physics_pose().positions[0].distance(bodies[0].0) < 1e-6);
    }

    #[test]
    fn offset_impulse_spins_bone() {
        let (mut ragdoll, anim) = standing();
        ragdoll.activate(&anim, Vec3::ZERO, 1, Vec3::ZERO);
        ragdoll.apply_impulse(1, Vec3::new(0.0, 0.0, 50.0), Vec3::new(0.0, 0.3, 0.0));
        assert!(ragdoll.bone_angular_velocity(1).length() > 0.1);
        assert!(ragdoll.bone_velocity(1).z > 0.0);
    }

    #[test]
    fn tier_knobs_cost_and_determinism() {
        let (t0, t1, t2) = (knobs_for_tier(0), knobs_for_tier(1), knobs_for_tier(2));
        assert!(t0.substeps < t1.substeps && t1.substeps < t2.substeps);
        assert!(t0.max_simulated_bones < t2.max_simulated_bones);

        let run = |tier: u8| {
            let (mut ragdoll, anim) = standing();
            ragdoll.set_tier(tier);
            ragdoll.activate(&anim, Vec3::ZERO, 1, Vec3::new(50.0, 10.0, 0.0));
            for _ in 0..240 {
                ragdoll.update(DT, &anim);
            }
            ragdoll
        };
        let a = run(2);
        let b = run(2);
        assert_eq!(a.state_hash(), b.state_hash(), "same input, same hash");
        assert!(a.cost.constraint_solves > 0 && a.cost.collisions > 0);
        let cheap = run(0);
        assert!(
            cheap.cost.kinematic_bones > 0,
            "tier 0 caps simulated bones"
        );
        assert!(cheap.cost.substeps < a.cost.substeps);
        // Even tier 0 stays finite and above ground.
        for p in &cheap.physics_pose().positions {
            assert!(p.y > -0.05 && p.x.is_finite());
        }
    }

    #[test]
    fn chain_pose_and_quat_helpers() {
        let (ragdoll, anim) = standing();
        // Head above pelvis by chest+head offsets.
        assert!((anim.positions[2].y - (0.95 + 0.75)).abs() < 1e-6);
        assert_eq!(ragdoll.bones[5].depth(&ragdoll.bones), 4); // pelvis>chest>shoulder>elbow>hand
        let q = quat_from_unit_vectors(Vec3::UP, Vec3::new(1.0, 0.0, 0.0));
        let rotated = rotate(q, Vec3::UP);
        assert!(rotated.distance(Vec3::new(1.0, 0.0, 0.0)) < 1e-5);
        let half = quat_slerp(
            QUAT_IDENTITY,
            quat_from_axis_angle([0.0, 1.0, 0.0], std::f32::consts::FRAC_PI_2),
            0.5,
        );
        assert!((quat_angle_to(half, QUAT_IDENTITY) - std::f32::consts::FRAC_PI_4).abs() < 1e-4);
    }

    #[test]
    fn inertia_tensor_is_anisotropic_for_limbs() {
        let bone = Bone::new("forearm", Some(0), Vec3::new(0.3, 0.0, 0.0), 1.5)
            .with_radius(0.05);
        let (axial, transverse) = bone.inertia_principal();
        // Solid capsule: axial = m r^2 / 2.
        assert!((axial - 0.5 * 1.5 * 0.0025).abs() < 1e-9);
        assert!(transverse > axial * 5.0, "axial {axial} transverse {transverse}");
        // Torque about the segment axis spins far more than
        // the same torque tumbling the limb.
        let axis = Vec3::new(1.0, 0.0, 0.0);
        let spin = bone.apply_inverse_inertia(axis, Vec3::new(1.0, 0.0, 0.0));
        let tumble = bone.apply_inverse_inertia(axis, Vec3::new(0.0, 1.0, 0.0));
        assert!(spin.x > tumble.y * 5.0);
        // Rotational KE matches 1/2 I omega^2 per component.
        let ke = bone.rotational_kinetic_energy(axis, Vec3::new(2.0, 3.0, 0.0));
        let expect = 0.5 * (axial * 4.0 + transverse * 9.0);
        assert!((ke - expect).abs() < 1e-9);
    }

    #[test]
    fn offset_impulse_uses_inertia_and_counts_rotational_energy() {
        let (mut ragdoll, anim) = standing();
        ragdoll.activate(&anim, Vec3::ZERO, 1, Vec3::ZERO);
        let before = ragdoll.mean_kinetic_energy();
        // Offset impulse on the chest: torque about Z.
        ragdoll.apply_impulse(1, Vec3::new(10.0, 0.0, 0.0), Vec3::new(0.0, 0.2, 0.0));
        let omega = ragdoll.bone_angular_velocity(1);
        assert!(omega.z.abs() > 0.1, "angular velocity {omega:?}");
        let momentum = ragdoll.angular_momentum(1);
        // Angular impulse was offset x impulse = (0,.2,0)x(10,0,0) = (0,0,-2).
        assert!((momentum.z + 2.0).abs() < 0.01, "momentum {momentum:?}");
        assert!(ragdoll.mean_kinetic_energy() > before);
    }

    #[test]
    fn self_collision_separates_crossed_limbs() {
        // Two free chains crossing through each other with no
        // gravity: self-collision must push the segments
        // apart to capsule distance.
        let bones = vec![
            Bone::new("root_a", None, Vec3::ZERO, 5.0).with_radius(0.1),
            Bone::new("tip_a", Some(0), Vec3::new(1.0, 0.0, 0.0), 1.0).with_radius(0.1),
            Bone::new("root_b", None, Vec3::ZERO, 5.0).with_radius(0.1),
            Bone::new("tip_b", Some(2), Vec3::new(0.0, 0.0, 1.0), 1.0).with_radius(0.1),
        ];
        let mut ragdoll = Ragdoll::new(bones);
        ragdoll.gravity = Vec3::ZERO;
        ragdoll.colliders.clear();
        // Chain A along X at origin; chain B along Z crossing
        // it at (0.5, 0, -0.5..0.5): segments intersect.
        let mut pose = Pose::identity(4);
        pose.positions = vec![
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.5, 1.0, -0.5),
            Vec3::new(0.5, 1.0, 0.5),
        ];
        ragdoll.seed(&pose, Vec3::ZERO);
        ragdoll.state = RagdollState::Active;
        ragdoll.weights = vec![1.0; 4];
        for _ in 0..120 {
            ragdoll.update(1.0 / 60.0, &pose);
        }
        let after = ragdoll.physics_pose();
        let (p1, p2) = closest_segment_segment(
            after.positions[0],
            after.positions[1],
            after.positions[2],
            after.positions[3],
        );
        let dist = p1.distance(p2);
        assert!(
            dist > 0.12,
            "segments separated to {dist} (capsule min 0.17 soft)"
        );
        assert!(ragdoll.cost.self_collisions > 0);
        assert!(ragdoll.cost.self_collision_pairs > 0);
        // Tier 0 declares self-collision off.
        assert!(!knobs_for_tier(0).self_collision);
        assert!(knobs_for_tier(2).self_collision);
    }

    #[test]
    fn self_collision_resting_humanoid_does_not_explode() {
        let (mut ragdoll, anim) = standing();
        ragdoll.activate(&anim, Vec3::ZERO, 1, Vec3::new(30.0, 10.0, 0.0));
        for _ in 0..600 {
            ragdoll.update(1.0 / 60.0, &anim);
        }
        let pose = ragdoll.physics_pose();
        assert!(pose.positions.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
        assert!(ragdoll.max_bone_error() < 0.05, "bone error {}", ragdoll.max_bone_error());
        // Settled on the ground, not launched by self-collision.
        assert!(pose.positions[0].y < 0.6, "pelvis y {}", pose.positions[0].y);
    }

    #[test]
    fn axial_impulse_twists_orientation_within_anatomical_budget() {
        // v0.18.0: twist about the segment axis integrates
        // into orientation (previously tracked, never
        // integrated), bounded by the joint-class budget.
        let (mut ragdoll, anim) = standing();
        ragdoll.activate(&anim, Vec3::ZERO, 1, Vec3::ZERO);
        ragdoll.weights = vec![1.0; ragdoll.bones.len()];
        ragdoll.state = RagdollState::Active;
        // Hand bone (5): forearm segment along -X. Offset
        // impulse producing torque about that axis:
        // offset x impulse = (0,0.1,0) x (0,0,-10) = (-1,0,0).
        ragdoll.apply_impulse(5, Vec3::new(0.0, 0.0, -10.0), Vec3::new(0.0, 0.1, 0.0));
        assert!(ragdoll.bone_angular_velocity(5).x.abs() > 1.0);
        for _ in 0..120 {
            ragdoll.update(DT, &anim);
        }
        let twist = ragdoll.bone_twist_angle(5);
        assert!(twist.abs() > 0.2, "forearm twist integrated: {twist}");
        // Forearm budget is +-85 degrees.
        assert!(twist.abs() <= 85f32.to_radians() + 1e-3, "twist {twist} over budget");
        // Orientation really carries it: physics rotation
        // differs from a twist-free segment rotation.
        let pose = ragdoll.physics_pose();
        assert!(quat_angle_to(pose.rotations[5], QUAT_IDENTITY) > 0.1);
        // Shin (foot bone 10) budget is the knee's +-8 deg:
        // even a huge axial spin rests on the stop.
        let (mut ragdoll2, anim2) = standing();
        ragdoll2.activate(&anim2, Vec3::ZERO, 1, Vec3::ZERO);
        ragdoll2.weights = vec![1.0; ragdoll2.bones.len()];
        ragdoll2.state = RagdollState::Active;
        // Shin segment along -Y; offset x impulse about Y:
        // (0.1,0,0) x (0,0,50) = (0,-5,0).
        ragdoll2.apply_impulse(10, Vec3::new(0.0, 0.0, 50.0), Vec3::new(0.1, 0.0, 0.0));
        for _ in 0..240 {
            ragdoll2.update(DT, &anim2);
        }
        let shin = ragdoll2.bone_twist_angle(10);
        assert!(shin.abs() > 0.05, "shin twist integrated: {shin}");
        assert!(shin.abs() <= 8f32.to_radians() + 1e-3, "shin twist {shin} over knee budget");
    }
}
