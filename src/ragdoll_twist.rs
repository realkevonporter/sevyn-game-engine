//! Ragdoll swing/twist: anatomical joint limits and real
//! orientation integration (twist included).
//!
//! The gap this closes, in the engine's own words
//! (`ragdoll.rs` header): bone orientation is derived from
//! the segment direction, "twist about the segment axis is
//! tracked as angular velocity/momentum but not integrated
//! into orientation", and "joint limits are cone / hinge
//! clamps on segment directions, not anatomical twist
//! limits." A forearm therefore cannot pronate, a shin can
//! spin about its own axis without bound, and a shoulder
//! has no separate swing vs twist budget.
//!
//! This module provides the missing pieces as pure,
//! allocation-free functions plus a small per-bone state:
//!
//! * [`decompose_swing_twist`] — split a rotation into the
//!   swing (axis perpendicular to the bone axis) and twist
//!   (about the bone axis) parts, `q = swing * twist`.
//! * [`clamp_swing_twist`] — clamp swing to a cone and twist
//!   to an asymmetric `[min, max]` range relative to rest,
//!   with optional soft-limit easing near the stops.
//! * [`TwistBoneState`] — orientation + angular velocity
//!   integrated with the exponential map under anisotropic
//!   capsule inertia (axial << transverse, matching
//!   `Bone::inertia_principal`), a PD drive toward an
//!   animated target (powered-ragdoll muscle), and limit
//!   projection that also removes the into-the-stop
//!   component of angular velocity so bones rest on their
//!   stops instead of jittering through them.
//! * [`distribute_twist`] — spread a total twist (e.g.
//!   forearm pronation) across a chain of bones by weight,
//!   the way real forearm rigs share radius rotation.
//! * Anatomical presets per joint class
//!   ([`JointClass::limits`]).
//!
//! Conventions: quaternions `[x, y, z, w]`, bone axis is the
//! segment direction in the bone's rest/local frame (the
//! caller passes it; humanoid limbs in the engine run along
//! the rest offset). All angles radians unless suffixed
//! `_deg` in preset construction.
//!
//! Honest limits: this is the orientation/limit layer, not
//! a contact solver. It does not replace the verlet/XPBD
//! position solve or the rigid-world export; it gives those
//! a twist state to carry. Limit projection is positional
//! (kinematic), so a very stiff PD drive can still fight a
//! stop — the velocity removal keeps that bounded, and
//! `softness` trades exactness for calm.

use crate::math3::{clamp, clamp01, Vec3};
use crate::ragdoll::quat_angle_to;
use crate::rigid::{
    quat_conj, quat_from_axis_angle, quat_mul, quat_norm, quat_rotate, Quat, QUAT_IDENTITY,
};

/// Inverse of a (near-)unit quaternion (engine rigid::quat_conj
/// of the normalised quaternion).
fn quat_inverse(q: Quat) -> Quat {
    quat_conj(quat_norm(q))
}

/// Rotation vector (axis * angle, shortest arc) of `q`.
fn quat_to_rotvec(q: Quat) -> Vec3 {
    let mut q = quat_norm(q);
    if q[3] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    let v = Vec3::new(q[0], q[1], q[2]);
    let s = v.length();
    if s < 1e-8 {
        return v * 2.0;
    }
    let angle = 2.0 * s.atan2(q[3]);
    v * (angle / s)
}

/// Quaternion from a rotation vector (axis * angle).
fn quat_from_rotvec(rv: Vec3) -> Quat {
    let angle = rv.length();
    if angle < 1e-8 || !angle.is_finite() {
        return QUAT_IDENTITY;
    }
    quat_from_axis_angle(rv.to_array(), angle)
}

/// Swing/twist budget for one joint, relative to rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwingTwistLimits {
    /// Max swing angle from rest direction (cone half-angle).
    pub swing_cone_rad: f32,
    /// Twist range about the bone axis, `[min, max]`,
    /// asymmetric because anatomy is (a knee twists a little
    /// one way, almost none the other).
    pub twist_min_rad: f32,
    pub twist_max_rad: f32,
    /// 0 = hard stops; >0 eases the last `softness` fraction
    /// of each range (asymptotic compression) in
    /// `clamp_swing_twist` pose/target clamping.
    /// `TwistBoneState::integrate` always projects onto the
    /// hard stops (see there for why).
    pub softness: f32,
}

impl SwingTwistLimits {
    pub fn new(swing_cone_deg: f32, twist_min_deg: f32, twist_max_deg: f32) -> Self {
        let d = std::f32::consts::PI / 180.0;
        Self {
            swing_cone_rad: (swing_cone_deg * d).clamp(0.0, std::f32::consts::PI),
            twist_min_rad: twist_min_deg * d,
            twist_max_rad: twist_max_deg * d,
            softness: 0.15,
        }
    }
    pub fn with_softness(mut self, softness: f32) -> Self {
        self.softness = clamp01(softness);
        self
    }
    fn sanitized(self) -> Self {
        let (lo, hi) = if self.twist_min_rad <= self.twist_max_rad {
            (self.twist_min_rad, self.twist_max_rad)
        } else {
            (self.twist_max_rad, self.twist_min_rad)
        };
        Self {
            swing_cone_rad: if self.swing_cone_rad.is_finite() {
                self.swing_cone_rad.clamp(0.0, std::f32::consts::PI)
            } else {
                std::f32::consts::PI
            },
            twist_min_rad: lo.clamp(-std::f32::consts::PI, std::f32::consts::PI),
            twist_max_rad: hi.clamp(-std::f32::consts::PI, std::f32::consts::PI),
            softness: clamp01(self.softness),
        }
    }
}

/// Anatomical joint classes with sane default budgets.
/// Numbers are conservative game-rig values, not clinical
/// range-of-motion data; hosts override per bone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointClass {
    Neck,
    Spine,
    Shoulder,
    Elbow,
    Forearm,
    Wrist,
    Hip,
    Knee,
    Ankle,
    /// Unrestricted ball (props, tails, tentacles).
    Free,
}

impl JointClass {
    pub fn limits(self) -> SwingTwistLimits {
        match self {
            //            swing  twist-  twist+
            JointClass::Neck => SwingTwistLimits::new(55.0, -70.0, 70.0),
            JointClass::Spine => SwingTwistLimits::new(35.0, -30.0, 30.0),
            JointClass::Shoulder => SwingTwistLimits::new(120.0, -90.0, 90.0),
            // Elbow flexion is swing (hinge in the engine);
            // twist here is the small carrying-angle play.
            JointClass::Elbow => SwingTwistLimits::new(145.0, -10.0, 10.0),
            // Pronation/supination lives here: big twist,
            // almost no swing of its own.
            JointClass::Forearm => SwingTwistLimits::new(12.0, -85.0, 85.0),
            JointClass::Wrist => SwingTwistLimits::new(70.0, -20.0, 20.0),
            JointClass::Hip => SwingTwistLimits::new(110.0, -45.0, 45.0),
            JointClass::Knee => SwingTwistLimits::new(135.0, -8.0, 8.0),
            JointClass::Ankle => SwingTwistLimits::new(50.0, -25.0, 25.0),
            JointClass::Free => SwingTwistLimits::new(180.0, -180.0, 180.0),
        }
    }
}

/// Result of [`decompose_swing_twist`]: `q = swing * twist`.
#[derive(Clone, Copy, Debug)]
pub struct SwingTwist {
    pub swing: Quat,
    pub twist: Quat,
    /// Signed twist angle about the bone axis, (-pi, pi].
    pub twist_angle_rad: f32,
    /// Swing angle from rest direction, [0, pi].
    pub swing_angle_rad: f32,
}

/// Split `q` into swing (about an axis perpendicular to
/// `bone_axis`) and twist (about `bone_axis`), such that
/// `q = swing * twist`. Standard projection decomposition:
/// the twist quaternion is the bone-axis component of `q`
/// renormalised; swing is what remains.
///
/// Degenerate case: a pure 180-degree swing makes the twist
/// component vanish; twist is then identity and all of `q`
/// is swing (the only continuous choice).
pub fn decompose_swing_twist(q: Quat, bone_axis: Vec3) -> SwingTwist {
    let axis = bone_axis.normalized();
    let q = quat_norm(q);
    if axis.length_sq() < 0.5 {
        return SwingTwist {
            swing: q,
            twist: QUAT_IDENTITY,
            twist_angle_rad: 0.0,
            swing_angle_rad: quat_angle_to(QUAT_IDENTITY, q),
        };
    }
    let v = Vec3::new(q[0], q[1], q[2]);
    let proj = axis * v.dot(axis);
    let twist_raw = [proj.x, proj.y, proj.z, q[3]];
    let len = (twist_raw[0] * twist_raw[0]
        + twist_raw[1] * twist_raw[1]
        + twist_raw[2] * twist_raw[2]
        + twist_raw[3] * twist_raw[3])
        .sqrt();
    if len < 1e-6 {
        return SwingTwist {
            swing: q,
            twist: QUAT_IDENTITY,
            twist_angle_rad: 0.0,
            swing_angle_rad: quat_angle_to(QUAT_IDENTITY, q),
        };
    }
    let twist = quat_norm(twist_raw);
    let swing = quat_mul(q, quat_inverse(twist));
    // Signed twist angle: 2*atan2(axis . vec, w).
    let twist_angle = 2.0 * (axis.dot(Vec3::new(twist[0], twist[1], twist[2]))).atan2(twist[3]);
    SwingTwist {
        swing,
        twist,
        twist_angle_rad: twist_angle,
        swing_angle_rad: quat_angle_to(QUAT_IDENTITY, swing),
    }
}

/// Soft-clamp `x` toward `[lo, hi]`: identity outside the
/// soft bands, exponentially compressed inside them,
/// approaching (never exceeding) the stop. Asymptotic on
/// purpose: a positional clamp that both compresses and
/// reaches the stop exactly must expand somewhere in the
/// band. `softness` is a fraction of the range width.
fn soft_clamp(x: f32, lo: f32, hi: f32, softness: f32) -> f32 {
    if !x.is_finite() {
        return clamp(0.0, lo, hi);
    }
    let width = hi - lo;
    if width <= 0.0 {
        return lo;
    }
    let band = (width * softness).min(width * 0.5);
    if band < 1e-6 {
        return clamp(x, lo, hi);
    }
    if x < lo + band {
        lo + band * (-(lo + band - x) / band).exp()
    } else if x > hi - band {
        hi - band * (-(x - (hi - band)) / band).exp()
    } else {
        x
    }
}

/// Clamp `desired` orientation to the swing/twist budget
/// around `rest`. `bone_axis` is in rest/local space.
/// Returns the clamped orientation; if `desired` is already
/// inside the budget (and outside the soft band) it is
/// returned unchanged up to float noise.
pub fn clamp_swing_twist(
    rest: Quat,
    desired: Quat,
    bone_axis: Vec3,
    limits: SwingTwistLimits,
) -> Quat {
    let limits = limits.sanitized();
    let axis = bone_axis.normalized();
    if axis.length_sq() < 0.5 {
        return quat_norm(desired);
    }
    // Relative rotation in rest space.
    let rel = quat_mul(quat_inverse(rest), desired);
    let st = decompose_swing_twist(rel, axis);

    // Twist: soft-clamp the signed angle, rebuild.
    let twist_angle = soft_clamp(
        st.twist_angle_rad,
        limits.twist_min_rad,
        limits.twist_max_rad,
        limits.softness,
    );
    let twist = quat_from_axis_angle(axis.to_array(), twist_angle);

    // Swing: soft-clamp its angle along its own axis.
    let swing = if st.swing_angle_rad < 1e-6 {
        QUAT_IDENTITY
    } else {
        let allowed = soft_clamp(
            st.swing_angle_rad,
            0.0,
            limits.swing_cone_rad,
            // Soft band measured against the cone, not a
            // two-sided range: reuse soft_clamp with lo=0
            // would also ease near 0, which we do not want.
            0.0,
        );
        let allowed = if limits.softness > 0.0 && limits.swing_cone_rad > 1e-6 {
            // Same asymptotic soft clamp as twist, one-sided.
            let band = limits.swing_cone_rad * limits.softness;
            let band_start = limits.swing_cone_rad - band;
            if st.swing_angle_rad > band_start {
                limits.swing_cone_rad - band * (-(st.swing_angle_rad - band_start) / band).exp()
            } else {
                allowed
            }
        } else {
            allowed
        };
        let rv = quat_to_rotvec(st.swing);
        let dir = rv.normalized();
        quat_from_axis_angle(dir.to_array(), allowed.min(limits.swing_cone_rad))
    };

    quat_mul(rest, quat_mul(swing, twist))
}

/// How far outside its budget a pose is: `(swing_excess_rad,
/// twist_excess_rad)`, both >= 0, zero when legal. For
/// diagnostics, damage/pain systems, and tests.
pub fn limit_excess(
    rest: Quat,
    pose: Quat,
    bone_axis: Vec3,
    limits: SwingTwistLimits,
) -> (f32, f32) {
    let limits = limits.sanitized();
    let rel = quat_mul(quat_inverse(rest), pose);
    let st = decompose_swing_twist(rel, bone_axis);
    let swing_excess = (st.swing_angle_rad - limits.swing_cone_rad).max(0.0);
    let twist_excess = (limits.twist_min_rad - st.twist_angle_rad)
        .max(st.twist_angle_rad - limits.twist_max_rad)
        .max(0.0);
    (swing_excess, twist_excess)
}

/// Spread `total_twist_rad` across a chain (forearm
/// pronation across radius bones, spine twist across
/// vertebrae). Weights need not sum to 1; zero/negative
/// weights get nothing. The parts sum to the total
/// (exactly, up to float addition) whenever any weight is
/// positive.
pub fn distribute_twist(total_twist_rad: f32, weights: &[f32]) -> Vec<f32> {
    let sum: f32 = weights.iter().map(|w| w.max(0.0)).sum();
    if sum < 1e-8 || !total_twist_rad.is_finite() {
        return vec![0.0; weights.len()];
    }
    weights
        .iter()
        .map(|w| total_twist_rad * w.max(0.0) / sum)
        .collect()
}

/// Per-bone orientation state with twist actually
/// integrated. One per ragdoll bone; the host's position
/// solve (verlet/XPBD or rigid world) owns translation.
#[derive(Clone, Copy, Debug)]
pub struct TwistBoneState {
    pub orientation: Quat,
    /// World-space angular velocity, rad/s.
    pub angular_velocity: Vec3,
    pub rest_orientation: Quat,
    /// Bone axis in rest/local space.
    pub bone_axis: Vec3,
    pub limits: SwingTwistLimits,
    /// Principal moments (axial, transverse), kg m^2 — feed
    /// from `Bone::inertia_principal` on integration.
    pub inertia_axial: f32,
    pub inertia_transverse: f32,
}

impl TwistBoneState {
    pub fn new(
        rest_orientation: Quat,
        bone_axis: Vec3,
        limits: SwingTwistLimits,
        inertia_axial: f32,
        inertia_transverse: f32,
    ) -> Self {
        Self {
            orientation: quat_norm(rest_orientation),
            angular_velocity: Vec3::ZERO,
            rest_orientation: quat_norm(rest_orientation),
            bone_axis: bone_axis.normalized(),
            limits,
            inertia_axial: inertia_axial.max(1e-9),
            inertia_transverse: inertia_transverse.max(1e-9),
        }
    }

    /// Current world-space bone axis.
    pub fn world_axis(&self) -> Vec3 {
        Vec3::from_array(quat_rotate(self.orientation, self.bone_axis.to_array())).normalized()
    }

    /// Apply an angular impulse (torque * dt) through the
    /// anisotropic inverse inertia: a limb spins up easily
    /// about its own axis, resists tumbling.
    pub fn apply_angular_impulse(&mut self, impulse: Vec3) {
        if !impulse.is_finite() {
            return;
        }
        let axis = self.world_axis();
        let parallel = axis * impulse.dot(axis);
        let perp = impulse - parallel;
        self.angular_velocity = self.angular_velocity
            + parallel * (1.0 / self.inertia_axial)
            + perp * (1.0 / self.inertia_transverse);
    }

    /// PD muscle torque driving orientation toward `target`
    /// (powered ragdoll / animation following). `strength`
    /// scales stiffness; damping is derived for near-critical
    /// response at the transverse inertia.
    pub fn drive_torque(&self, target: Quat, strength: f32) -> Vec3 {
        let err = quat_mul(target, quat_inverse(self.orientation));
        let rv = quat_to_rotvec(err);
        let kp = strength.max(0.0) * self.inertia_transverse * 60.0;
        let kd = 2.0 * (kp * self.inertia_transverse).sqrt().max(0.0);
        rv * kp - self.angular_velocity * kd
    }

    /// Advance one step: integrate angular velocity under
    /// `torque` (world), exponential-map the orientation,
    /// project onto the swing/twist budget, and remove the
    /// into-the-stop velocity component when projection
    /// actually clamped. `damping` is 1/s exponential decay.
    /// Returns the orientation after the step.
    pub fn integrate(&mut self, dt: f32, torque: Vec3, damping: f32) -> Quat {
        if dt <= 0.0 || !dt.is_finite() {
            return self.orientation;
        }
        let dt = dt.min(0.1);
        if torque.is_finite() {
            self.apply_angular_impulse(torque * dt);
        }
        if damping > 0.0 {
            let decay = (-damping * dt).exp();
            self.angular_velocity = self.angular_velocity * decay;
        }
        // Exponential map: q' = exp(omega dt / 2) * q.
        let step = quat_from_rotvec(self.angular_velocity * dt);
        let proposed = quat_mul(step, self.orientation);
        // Hard projection here, deliberately: soft-limit
        // easing is a one-shot pose clamp, and iterating it
        // per step stalls the bone at the soft-band edge
        // (f(x) < x throughout the band). `softness` applies
        // to `clamp_swing_twist` on poses/targets; integration
        // rests on the hard stop via velocity removal below.
        let clamped = clamp_swing_twist(
            self.rest_orientation,
            proposed,
            self.bone_axis,
            self.limits.with_softness(0.0),
        );
        // Soft-limit easing also makes clamped != proposed
        // inside the band; that is not hitting a stop and must
        // not kill velocity (it would stall the bone at the
        // band edge). Only hard-limit excess counts.
        let (swing_ex, twist_ex) =
            limit_excess(self.rest_orientation, proposed, self.bone_axis, self.limits);
        if (swing_ex > 1e-5 || twist_ex > 1e-5) && quat_angle_to(proposed, clamped) > 1e-5 {
            // We hit a stop: kill the velocity component that
            // was pushing further into it (the correction
            // rotation direction), keep tangential slide.
            let correction = quat_to_rotvec(quat_mul(clamped, quat_inverse(proposed)));
            let dir = correction.normalized();
            if dir.length_sq() > 0.5 {
                let into = self.angular_velocity.dot(dir);
                if into < 0.0 {
                    self.angular_velocity = self.angular_velocity - dir * into;
                }
            }
        }
        self.orientation = clamped;
        self.orientation
    }

    /// Rotational kinetic energy, J: 1/2 omega . (I omega)
    /// in the segment frame. Feeds settle detection.
    pub fn rotational_kinetic_energy(&self) -> f32 {
        let axis = self.world_axis();
        let parallel = self.angular_velocity.dot(axis);
        let perp_sq = (self.angular_velocity.length_sq() - parallel * parallel).max(0.0);
        0.5 * (self.inertia_axial * parallel * parallel + self.inertia_transverse * perp_sq)
    }
}

/// Tier knobs: how much twist simulation a device class
/// runs. Tier 0 keeps limits (cheap, prevents grotesque
/// poses) but skips PD drive and soft bands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwistKnobs {
    pub integrate_twist: bool,
    pub pd_drive: bool,
    pub soft_limits: bool,
    /// Substeps for the orientation integrate.
    pub substeps: u32,
}

pub fn knobs_for_tier(tier: u8) -> TwistKnobs {
    match tier {
        0 => TwistKnobs {
            integrate_twist: true,
            pd_drive: false,
            soft_limits: false,
            substeps: 1,
        },
        1 => TwistKnobs {
            integrate_twist: true,
            pd_drive: true,
            soft_limits: true,
            substeps: 2,
        },
        _ => TwistKnobs {
            integrate_twist: true,
            pd_drive: true,
            soft_limits: true,
            substeps: 4,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Y: Vec3 = Vec3::UP;
    fn deg(d: f32) -> f32 {
        d * std::f32::consts::PI / 180.0
    }

    #[test]
    fn decompose_pure_twist_and_pure_swing() {
        let q = quat_from_axis_angle([0.0, 1.0, 0.0], deg(50.0));
        let st = decompose_swing_twist(q, Y);
        assert!((st.twist_angle_rad - deg(50.0)).abs() < 1e-4, "{st:?}");
        assert!(st.swing_angle_rad < 1e-4);

        let q = quat_from_axis_angle([1.0, 0.0, 0.0], deg(40.0));
        let st = decompose_swing_twist(q, Y);
        assert!(st.twist_angle_rad.abs() < 1e-4, "{st:?}");
        assert!((st.swing_angle_rad - deg(40.0)).abs() < 1e-4);
    }

    #[test]
    fn decompose_recomposes_exactly() {
        // Arbitrary combined rotation.
        let q = quat_mul(
            quat_from_axis_angle([1.0, 0.0, 0.0], deg(35.0)),
            quat_from_axis_angle([0.0, 1.0, 0.0], deg(-70.0)),
        );
        let st = decompose_swing_twist(q, Y);
        let back = quat_mul(st.swing, st.twist);
        assert!(quat_angle_to(q, back) < 1e-4);
        assert!((st.twist_angle_rad - deg(-70.0)).abs() < 1e-3, "{st:?}");
    }

    #[test]
    fn clamp_twist_asymmetric_and_swing_cone() {
        let limits = SwingTwistLimits::new(30.0, -10.0, 45.0).with_softness(0.0);
        // Twist 90 -> clamped to 45.
        let q = quat_from_axis_angle([0.0, 1.0, 0.0], deg(90.0));
        let c = clamp_swing_twist(QUAT_IDENTITY, q, Y, limits);
        let st = decompose_swing_twist(c, Y);
        assert!((st.twist_angle_rad - deg(45.0)).abs() < 1e-3, "{st:?}");
        // Twist -90 -> clamped to -10 (asymmetry honoured).
        let q = quat_from_axis_angle([0.0, 1.0, 0.0], deg(-90.0));
        let c = clamp_swing_twist(QUAT_IDENTITY, q, Y, limits);
        let st = decompose_swing_twist(c, Y);
        assert!((st.twist_angle_rad - deg(-10.0)).abs() < 1e-3, "{st:?}");
        // Swing 80 -> cone 30.
        let q = quat_from_axis_angle([0.0, 0.0, 1.0], deg(80.0));
        let c = clamp_swing_twist(QUAT_IDENTITY, q, Y, limits);
        let st = decompose_swing_twist(c, Y);
        assert!((st.swing_angle_rad - deg(30.0)).abs() < 1e-3, "{st:?}");
        // Inside budget: unchanged.
        let q = quat_mul(
            quat_from_axis_angle([1.0, 0.0, 0.0], deg(20.0)),
            quat_from_axis_angle([0.0, 1.0, 0.0], deg(30.0)),
        );
        let c = clamp_swing_twist(QUAT_IDENTITY, q, Y, limits);
        assert!(quat_angle_to(q, c) < 1e-4);
    }

    #[test]
    fn clamp_respects_rest_orientation() {
        let rest = quat_from_axis_angle([0.0, 0.0, 1.0], deg(90.0));
        let limits = JointClass::Knee.limits().with_softness(0.0);
        // Desired = rest twisted 60 about local Y: knee allows 8.
        let desired = quat_mul(rest, quat_from_axis_angle([0.0, 1.0, 0.0], deg(60.0)));
        let c = clamp_swing_twist(rest, desired, Y, limits);
        let (swing_ex, twist_ex) = limit_excess(rest, c, Y, limits);
        assert!(swing_ex < 1e-4 && twist_ex < 1e-4, "{swing_ex} {twist_ex}");
        let (_, twist_ex) = limit_excess(rest, desired, Y, limits);
        assert!((twist_ex - deg(52.0)).abs() < 1e-3);
    }

    #[test]
    fn twist_actually_integrates_into_orientation() {
        // The headline gap: spin about the bone axis must
        // change orientation, then rest on the twist stop.
        let limits = JointClass::Forearm.limits();
        let mut bone = TwistBoneState::new(QUAT_IDENTITY, Y, limits, 0.001, 0.02);
        bone.angular_velocity = Vec3::new(0.0, 6.0, 0.0);
        for _ in 0..240 {
            bone.integrate(1.0 / 240.0, Vec3::ZERO, 0.0);
        }
        let st = decompose_swing_twist(bone.orientation, Y);
        assert!(st.twist_angle_rad > deg(80.0), "twisted: {st:?}");
        assert!(
            st.twist_angle_rad <= deg(85.0) + 1e-3,
            "but stopped at the anatomical limit: {st:?}"
        );
        // Resting on the stop, not jittering through it.
        assert!(
            bone.angular_velocity.y.abs() < 0.5,
            "{:?}",
            bone.angular_velocity
        );
    }

    #[test]
    fn anisotropic_inertia_spins_easy_tumbles_hard() {
        let mut bone =
            TwistBoneState::new(QUAT_IDENTITY, Y, JointClass::Free.limits(), 0.001, 0.02);
        bone.apply_angular_impulse(Vec3::new(0.0, 0.01, 0.0));
        let spin = bone.angular_velocity.y;
        bone.angular_velocity = Vec3::ZERO;
        bone.apply_angular_impulse(Vec3::new(0.01, 0.0, 0.0));
        let tumble = bone.angular_velocity.x;
        assert!(spin > tumble * 10.0, "spin {spin} vs tumble {tumble}");
        assert!(bone.rotational_kinetic_energy() > 0.0);
    }

    #[test]
    fn pd_drive_converges_to_target_within_limits() {
        let limits = JointClass::Shoulder.limits();
        let mut bone = TwistBoneState::new(QUAT_IDENTITY, Y, limits, 0.002, 0.03);
        let target = quat_mul(
            quat_from_axis_angle([1.0, 0.0, 0.0], deg(60.0)),
            quat_from_axis_angle([0.0, 1.0, 0.0], deg(40.0)),
        );
        for _ in 0..480 {
            let torque = bone.drive_torque(target, 1.0);
            bone.integrate(1.0 / 240.0, torque, 0.5);
        }
        assert!(
            quat_angle_to(bone.orientation, target) < deg(3.0),
            "error {} deg",
            quat_angle_to(bone.orientation, target) * 180.0 / std::f32::consts::PI
        );
    }

    #[test]
    fn distribute_twist_sums_and_weights() {
        let parts = distribute_twist(deg(90.0), &[1.0, 2.0, 1.0]);
        assert!((parts.iter().sum::<f32>() - deg(90.0)).abs() < 1e-6);
        assert!((parts[1] - deg(45.0)).abs() < 1e-6);
        assert_eq!(distribute_twist(1.0, &[0.0, -1.0]), vec![0.0, 0.0]);
        assert!(distribute_twist(f32::NAN, &[1.0]).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn soft_clamp_compresses_band_hard_at_stop() {
        let limits = SwingTwistLimits::new(90.0, -90.0, 90.0).with_softness(0.15);
        // 80 deg is inside the soft band: compressed, never
        // expanded toward the stop.
        let q = quat_from_axis_angle([0.0, 1.0, 0.0], deg(80.0));
        let st = decompose_swing_twist(clamp_swing_twist(QUAT_IDENTITY, q, Y, limits), Y);
        assert!(
            st.twist_angle_rad > deg(63.0) && st.twist_angle_rad < deg(80.0),
            "{st:?}"
        );
        // Far beyond the stop: approaches it, never exceeds.
        let q = quat_from_axis_angle([0.0, 1.0, 0.0], deg(170.0));
        let st = decompose_swing_twist(clamp_swing_twist(QUAT_IDENTITY, q, Y, limits), Y);
        assert!(
            st.twist_angle_rad > deg(89.0) && st.twist_angle_rad <= deg(90.0),
            "{st:?}"
        );
    }

    #[test]
    fn swing_integration_rests_on_cone() {
        let limits = SwingTwistLimits::new(30.0, -180.0, 180.0);
        let mut bone = TwistBoneState::new(QUAT_IDENTITY, Y, limits, 0.001, 0.02);
        bone.angular_velocity = Vec3::new(8.0, 0.0, 0.0);
        for _ in 0..240 {
            bone.integrate(1.0 / 240.0, Vec3::ZERO, 0.0);
        }
        let st = decompose_swing_twist(bone.orientation, Y);
        assert!(st.swing_angle_rad <= deg(30.0) + 1e-3, "{st:?}");
        assert!(st.swing_angle_rad > deg(29.0), "{st:?}");
        assert!(
            bone.angular_velocity.x.abs() < 0.5,
            "{:?}",
            bone.angular_velocity
        );
    }

    #[test]
    fn presets_and_tiers_are_sane() {
        // Forearm twists far more than a knee; shoulder
        // swings further than spine.
        assert!(
            JointClass::Forearm.limits().twist_max_rad
                > JointClass::Knee.limits().twist_max_rad * 5.0
        );
        assert!(
            JointClass::Shoulder.limits().swing_cone_rad
                > JointClass::Spine.limits().swing_cone_rad
        );
        assert!(!knobs_for_tier(0).pd_drive);
        assert!(knobs_for_tier(2).substeps > knobs_for_tier(0).substeps);
        // Degenerate axis does not NaN.
        let c = clamp_swing_twist(
            QUAT_IDENTITY,
            quat_from_axis_angle([1.0, 0.0, 0.0], 1.0),
            Vec3::ZERO,
            JointClass::Hip.limits(),
        );
        assert!(c.iter().all(|v| v.is_finite()));
    }
}
