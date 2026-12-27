//! Inverse kinematics (Step 4): two-bone solver, foot placement, look-at.

use crate::math3::{clamp, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct TwoBoneResult {
    pub root: Vec3,
    pub mid: Vec3,  // elbow/knee position
    pub end: Vec3,  // reached end position (clamped to reach)
    pub reached: bool,
}

/// Analytic two-bone IK. `pole` is a world-space hint the mid joint bends
/// toward. Lengths l1 (root->mid), l2 (mid->end). Law of cosines for the
/// root angle; target clamped into the reachable annulus so the chain never
/// hyperextends or inverts.
pub fn solve_two_bone(root: Vec3, target: Vec3, l1: f32, l2: f32, pole: Vec3) -> TwoBoneResult {
    let to_target = target - root;
    let dist_raw = to_target.length();
    let max_reach = (l1 + l2) * 0.999; // keep a hair of bend, avoids singular straight pose
    let min_reach = (l1 - l2).abs() + 1e-4;
    let dist = clamp(dist_raw, min_reach, max_reach);
    let dir = if dist_raw < 1e-8 { Vec3::new(0.0, -1.0, 0.0) } else { to_target * (1.0 / dist_raw) };
    let end = root + dir * dist;
    // Angle at root between dir and the upper bone (law of cosines).
    let cos_a = clamp((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0);
    let a = cos_a.acos();
    // Bend plane: axis perpendicular to dir, oriented so mid moves toward pole.
    let pole_dir = pole - root;
    let mut axis = dir.cross(pole_dir);
    if axis.length() < 1e-6 {
        // Pole collinear with chain: pick any perpendicular.
        axis = dir.cross(Vec3::UP);
        if axis.length() < 1e-6 { axis = dir.cross(Vec3::new(1.0, 0.0, 0.0)); }
    }
    let axis = axis.normalized();
    // Rotating dir by +a around axis must head toward the pole side; flip if not.
    let upper_dir = dir.rotate_axis(axis, a);
    let upper_dir = if (upper_dir - dir).dot(pole_dir - dir * pole_dir.dot(dir)) < 0.0 {
        dir.rotate_axis(axis, -a)
    } else { upper_dir };
    let mid = root + upper_dir * l1;
    TwoBoneResult { root, mid, end, reached: dist_raw <= l1 + l2 }
}

// ---------------------------------------------------------------- foot placement

#[derive(Clone, Copy, Debug)]
pub struct RayHit { pub point: Vec3, pub normal: Vec3, pub distance: f32 }

#[derive(Clone, Copy, Debug)]
pub struct FootPlacement {
    pub left_target: Vec3,
    pub right_target: Vec3,
    pub left_normal: Vec3,
    pub right_normal: Vec3,
    /// Vertical pelvis offset so the lower foot plants without stretching:
    /// negative when a foot steps down (pelvis drops), positive stepping up.
    pub pelvis_offset_y: f32,
}

/// Given animated foot positions and ground raycast hits under each foot
/// (None = no ground within cast range, keep animated pose), compute IK
/// targets and the pelvis offset. `max_step` clamps how far a foot may be
/// pulled from its animated height; `pelvis_blend` in [0,1] softens the drop.
pub fn foot_placement(
    animated_left: Vec3, animated_right: Vec3,
    left_hit: Option<RayHit>, right_hit: Option<RayHit>,
    ankle_height: f32, max_step: f32, pelvis_blend: f32,
) -> FootPlacement {
    let solve = |anim: Vec3, hit: Option<RayHit>| -> (Vec3, Vec3, f32) {
        match hit {
            Some(h) => {
                let dy = clamp(h.point.y + ankle_height - anim.y, -max_step, max_step);
                (Vec3::new(anim.x, anim.y + dy, anim.z), h.normal.normalized(), dy)
            }
            None => (anim, Vec3::UP, 0.0),
        }
    };
    let (lt, ln, ldy) = solve(animated_left, left_hit);
    let (rt, rn, rdy) = solve(animated_right, right_hit);
    // Pelvis follows the lower foot (min dy) so neither leg over-extends;
    // the higher foot's IK absorbs the difference by bending.
    let pelvis = ldy.min(rdy) * clamp(pelvis_blend, 0.0, 1.0);
    FootPlacement { left_target: lt, right_target: rt, left_normal: ln, right_normal: rn,
                    pelvis_offset_y: pelvis }
}

// ---------------------------------------------------------------- look-at

#[derive(Clone, Copy, Debug)]
pub struct LookAtResult {
    pub yaw: f32,   // clamped head yaw relative to body facing (rad)
    pub pitch: f32, // clamped head pitch (rad, + = up)
    pub weight: f32, // fades to 0 as target leaves the comfortable cone
}

/// Look-at IK angles with anatomical clamps. `facing_yaw` is the body's yaw;
/// yaw 0 = +Z forward, positive yaw turns toward +X (right-hand about +Y
/// gives forward = (sin yaw, 0, cos yaw) with our rotate convention flipped;
/// we define forward explicitly here and stay consistent).
pub fn look_at(head: Vec3, target: Vec3, facing_yaw: f32, max_yaw: f32, max_pitch: f32) -> LookAtResult {
    let to = target - head;
    let horiz = (to.x * to.x + to.z * to.z).sqrt();
    let world_yaw = to.x.atan2(to.z);
    let rel_yaw = crate::math3::angle_delta(facing_yaw, world_yaw);
    let pitch = to.y.atan2(horiz.max(1e-6));
    let clamped_yaw = clamp(rel_yaw, -max_yaw, max_yaw);
    let clamped_pitch = clamp(pitch, -max_pitch, max_pitch);
    // Weight fades out beyond the clamp so the head eases off instead of
    // pinning at the limit staring at something behind the character.
    let over = (rel_yaw.abs() - max_yaw).max(0.0);
    let weight = clamp(1.0 - over / 0.6, 0.0, 1.0);
    LookAtResult { yaw: clamped_yaw, pitch: clamped_pitch, weight }
}

/// Distribute look-at across spine/neck/head chain with per-joint fractions
/// (fractions should sum to 1). Returns (yaw,pitch) per joint.
pub fn distribute_look_at(result: &LookAtResult, fractions: &[f32]) -> Vec<(f32, f32)> {
    fractions.iter()
        .map(|f| (result.yaw * f * result.weight, result.pitch * f * result.weight))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn two_bone_reaches_target() {
        let r = solve_two_bone(Vec3::ZERO, Vec3::new(0.5, -0.5, 0.0), 0.5, 0.5, Vec3::new(0., 0., 1.));
        assert!(r.reached);
        assert!(r.end.distance(Vec3::new(0.5, -0.5, 0.0)) < 1e-4);
        assert!((r.root.distance(r.mid) - 0.5).abs() < 1e-4);
        assert!((r.mid.distance(r.end) - 0.5).abs() < 1e-4);
        assert!(r.mid.z > 0.1, "knee bends toward pole: {:?}", r.mid);
    }
    #[test] fn two_bone_clamps_unreachable() {
        let r = solve_two_bone(Vec3::ZERO, Vec3::new(0., -5.0, 0.), 0.4, 0.4, Vec3::new(0., 0., 1.));
        assert!(!r.reached);
        assert!(r.end.length() <= 0.8 && r.end.length() > 0.79);
        assert!((r.mid.distance(r.end) - 0.4).abs() < 1e-3);
    }
    #[test] fn two_bone_pole_side() {
        // Pole behind (-Z): elbow must go to -Z.
        let r = solve_two_bone(Vec3::ZERO, Vec3::new(0.6, 0.0, 0.0), 0.5, 0.5, Vec3::new(0., 0., -1.));
        assert!(r.mid.z < -0.1, "{:?}", r.mid);
    }
    #[test] fn foot_placement_step_down_drops_pelvis() {
        let hit = |y: f32| Some(RayHit { point: Vec3::new(0., y, 0.), normal: Vec3::UP, distance: 1.0 });
        let fp = foot_placement(Vec3::new(-0.2, 0.1, 0.), Vec3::new(0.2, 0.1, 0.),
                                hit(0.0), hit(-0.3), 0.1, 0.5, 1.0);
        assert!((fp.left_target.y - 0.1).abs() < 1e-6);
        assert!((fp.right_target.y - (-0.2)).abs() < 1e-6);
        assert!((fp.pelvis_offset_y - (-0.3)).abs() < 1e-6);
    }
    #[test] fn foot_placement_no_ground_keeps_pose() {
        let fp = foot_placement(Vec3::new(0., 0.1, 0.), Vec3::new(0.4, 0.1, 0.),
                                None, None, 0.1, 0.5, 1.0);
        assert_eq!(fp.pelvis_offset_y, 0.0);
        assert_eq!(fp.left_target.y, 0.1);
    }
    #[test] fn look_at_clamps_and_fades() {
        let ahead = look_at(Vec3::ZERO, Vec3::new(0., 0., 5.), 0.0, 1.0, 0.6);
        assert!(ahead.yaw.abs() < 1e-6 && (ahead.weight - 1.0).abs() < 1e-6);
        let behind = look_at(Vec3::ZERO, Vec3::new(0., 0., -5.), 0.0, 1.0, 0.6);
        assert!((behind.yaw.abs() - 1.0).abs() < 1e-6, "clamped");
        assert_eq!(behind.weight, 0.0, "faded out behind");
        let up = look_at(Vec3::ZERO, Vec3::new(0., 10., 1.), 0.0, 1.0, 0.6);
        assert!((up.pitch - 0.6).abs() < 1e-6);
        let joints = distribute_look_at(&ahead, &[0.3, 0.3, 0.4]);
        assert_eq!(joints.len(), 3);
    }
}
