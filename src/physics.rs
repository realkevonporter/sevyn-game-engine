//! Physics-lite (slice 3, 2026-12-25): the formalized movement
//! and collision primitives the Runner sim is built on.
//!
//! - Axis-aligned bounding boxes with a swept (continuous) test,
//!   so a fast obstacle can never tunnel through the player
//!   between fixed steps — the slab method returns the exact
//!   time of impact inside the step.
//! - A critically-damped spring for lane movement: smooth,
//!   overshoot-free, frame-rate independent at the fixed step.
//! - Semi-implicit gravity integration for the jump arc, with a
//!   heavier fall than rise (the arc reads snappy, not floaty).
//!
//! Pure and dependency-free, mirrored in ts/engine.ts; every
//! function here is unit-tested below.

/// Axis-aligned box in world space (x right, y up, z toward the
/// camera; the track runs along -z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    pub fn new(center: [f32; 3], half: [f32; 3]) -> Self {
        Aabb {
            min: [center[0] - half[0], center[1] - half[1], center[2] - half[2]],
            max: [center[0] + half[0], center[1] + half[1], center[2] + half[2]],
        }
    }

    /// Box from a ground footprint: centre x/z, base y, size.
    pub fn from_base(x: f32, base_y: f32, z: f32, w: f32, h: f32, depth: f32) -> Self {
        Aabb {
            min: [x - w / 2.0, base_y, z - depth / 2.0],
            max: [x + w / 2.0, base_y + h, z + depth / 2.0],
        }
    }

    pub fn overlaps(&self, other: &Aabb) -> bool {
        (0..3).all(|i| self.min[i] < other.max[i] && other.min[i] < self.max[i])
    }

    pub fn translated(&self, d: [f32; 3]) -> Aabb {
        Aabb {
            min: [self.min[0] + d[0], self.min[1] + d[1], self.min[2] + d[2]],
            max: [self.max[0] + d[0], self.max[1] + d[1], self.max[2] + d[2]],
        }
    }
}

/// Swept AABB test: `a` moves at `a_vel`, `b` at `b_vel` (units
/// per second) over `dt` seconds. Returns the time of first
/// contact in `[0, dt]`, or None when the boxes never touch
/// during the step. Already-overlapping boxes report 0.
pub fn swept_toi(a: &Aabb, a_vel: [f32; 3], b: &Aabb, b_vel: [f32; 3], dt: f32) -> Option<f32> {
    if a.overlaps(b) {
        return Some(0.0);
    }
    // Relative motion of a against a stationary b (slab method).
    let mut t_enter = 0.0f32;
    let mut t_exit = dt;
    for i in 0..3 {
        let v = a_vel[i] - b_vel[i];
        if v.abs() < 1e-9 {
            // No relative motion on this axis: the slabs must
            // already overlap or they never will.
            if a.min[i] >= b.max[i] || b.min[i] >= a.max[i] {
                return None;
            }
            continue;
        }
        let (mut t1, mut t2) = if v > 0.0 {
            ((b.min[i] - a.max[i]) / v, (b.max[i] - a.min[i]) / v)
        } else {
            ((b.max[i] - a.min[i]) / v, (b.min[i] - a.max[i]) / v)
        };
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        t_enter = t_enter.max(t1);
        t_exit = t_exit.min(t2);
        if t_enter > t_exit {
            return None;
        }
    }
    if t_enter <= dt {
        Some(t_enter.max(0.0))
    } else {
        None
    }
}

/// Critically-damped spring step toward `target` (lane movement).
/// `omega` is the response rate: higher is snappier. Returns the
/// new (position, velocity); settles exactly on the target once
/// close, so the player never micro-jitters in a lane.
pub fn spring_step(x: f32, v: f32, target: f32, omega: f32, dt: f32) -> (f32, f32) {
    let accel = omega * omega * (target - x) - 2.0 * omega * v;
    let v2 = v + accel * dt;
    let x2 = x + v2 * dt;
    if (target - x2).abs() < 0.015 && v2.abs() < 0.4 {
        (target, 0.0)
    } else {
        (x2, v2)
    }
}

/// One gravity step for the jump arc. Rising uses `gravity`,
/// falling uses `gravity * fall_scale` so the descent is quicker
/// than the ascent. Returns (y, vy, landed) with y clamped at 0.
pub fn jump_step(y: f32, vy: f32, gravity: f32, fall_scale: f32, dt: f32) -> (f32, f32, bool) {
    let g = if vy < 0.0 { gravity * fall_scale } else { gravity };
    let vy2 = vy - g * dt;
    let y2 = y + vy2 * dt;
    if y2 <= 0.0 && vy2 < 0.0 {
        (0.0, 0.0, true)
    } else {
        (y2.max(0.0), vy2, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aabb_overlap_and_translation() {
        let a = Aabb::from_base(0.0, 0.0, 0.0, 1.0, 1.0, 1.0);
        let b = Aabb::from_base(0.9, 0.0, 0.0, 1.0, 1.0, 1.0);
        let c = Aabb::from_base(2.0, 0.0, 0.0, 1.0, 1.0, 1.0);
        assert!(a.overlaps(&b));
        assert!(!a.overlaps(&c));
        assert!(a.translated([2.0, 0.0, 0.0]).overlaps(&c));
        // Touching faces do not count as overlap (clearance is
        // clearance — a jump apex exactly at obstacle top clears).
        let d = Aabb::from_base(0.0, 1.0, 0.0, 1.0, 1.0, 1.0);
        assert!(!a.overlaps(&d));
    }

    #[test]
    fn swept_catches_tunneling() {
        // Obstacle crosses the whole player depth inside one step:
        // a discrete test at either end sees no overlap.
        let player = Aabb::from_base(0.0, 0.0, 0.0, 0.72, 1.64, 0.7);
        let obstacle = Aabb::from_base(0.0, 0.0, -3.0, 1.9, 0.85, 0.6);
        let dt = 1.0 / 60.0;
        // 360 u/s is far past MAX_SPEED — the point is the test
        // is continuous, not tuned to today's speed cap.
        let toi = swept_toi(&obstacle, [0.0, 0.0, 360.0], &player, [0.0; 3], dt);
        assert!(toi.is_some(), "swept test must catch the crossing");
        let t = toi.unwrap();
        assert!(t > 0.0 && t <= dt);
        // Same setup in the next lane: never touches.
        let side = Aabb::from_base(2.2, 0.0, -3.0, 1.9, 0.85, 0.6);
        assert!(swept_toi(&side, [0.0, 0.0, 360.0], &player, [0.0; 3], dt).is_none());
        // Moving away: no hit. Already overlapping: toi 0.
        assert!(swept_toi(&obstacle, [0.0, 0.0, -10.0], &player, [0.0; 3], dt).is_none());
        let inside = Aabb::from_base(0.0, 0.0, 0.0, 1.9, 0.85, 0.6);
        assert_eq!(
            swept_toi(&inside, [0.0; 3], &player, [0.0; 3], dt),
            Some(0.0)
        );
    }

    #[test]
    fn swept_respects_jump_clearance() {
        // Player above a low obstacle, falling: contact only once
        // the feet reach the obstacle top inside the step.
        let obstacle = Aabb::from_base(0.0, 0.0, 0.0, 1.9, 0.85, 0.6);
        let dt = 1.0 / 60.0;
        let high = Aabb::from_base(0.0, 1.4, 0.0, 0.72, 1.64, 0.7);
        assert!(swept_toi(&high, [0.0, -2.0, 0.0], &obstacle, [0.0; 3], dt).is_none());
        let dropping = Aabb::from_base(0.0, 0.9, 0.0, 0.72, 1.64, 0.7);
        assert!(swept_toi(&dropping, [0.0, -9.0, 0.0], &obstacle, [0.0; 3], dt).is_some());
    }

    #[test]
    fn lane_spring_settles_without_overshoot() {
        let (mut x, mut v) = (0.0f32, 0.0f32);
        let mut peak = 0.0f32;
        let mut settled_at = None;
        for step in 0..60 {
            let (nx, nv) = spring_step(x, v, 2.2, 18.0, 1.0 / 60.0);
            x = nx;
            v = nv;
            peak = peak.max(x);
            if settled_at.is_none() && x == 2.2 {
                settled_at = Some(step);
            }
        }
        assert!(peak <= 2.2 + 1e-4, "no overshoot past the lane: {peak}");
        let settled = settled_at.expect("spring settles exactly");
        assert!(settled < 30, "lane change lands in <0.5s: step {settled}");
        // Mid-flight reversal (steer back) stays bounded too.
        let (mut x, mut v) = (0.0f32, 0.0f32);
        for _ in 0..8 {
            let (nx, nv) = spring_step(x, v, 2.2, 18.0, 1.0 / 60.0);
            x = nx;
            v = nv;
        }
        for _ in 0..60 {
            let (nx, nv) = spring_step(x, v, -2.2, 18.0, 1.0 / 60.0);
            x = nx;
            v = nv;
            assert!(x >= -2.2 - 0.6, "reversal overshoot bounded: {x}");
        }
        assert_eq!(x, -2.2);
    }

    #[test]
    fn jump_arc_rises_clears_and_lands() {
        let (mut y, mut vy) = (0.0f32, 9.0f32);
        let mut peak = 0.0f32;
        let mut landed_at = None;
        for step in 0..120 {
            let (ny, nvy, landed) = jump_step(y, vy, 22.0, 1.35, 1.0 / 60.0);
            y = ny;
            vy = nvy;
            peak = peak.max(y);
            if landed {
                landed_at = Some(step);
                break;
            }
        }
        assert!(peak > 1.5, "apex clears a full obstacle top run: {peak}");
        assert!(peak < 2.1, "but never clears a full obstacle: {peak}");
        let air = landed_at.expect("lands");
        assert!(air > 30 && air < 60, "airtime ~0.7s: {air} steps");
        assert_eq!(y, 0.0);
    }
}
