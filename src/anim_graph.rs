//! Animation graph (Step 4): state machine with conditions + crossfade,
//! 1D/2D blend spaces, additive layers, root-motion extraction/accumulation.
//!
//! A pose here is per-bone local translation+rotation-axis-angle deltas in a
//! compact form (`BonePose`) sufficient for blending math; the engine's real
//! skeleton pose type slots in behind the same weight computations.

use crate::math3::{clamp, lerp, smoothstep01, Vec2, Vec3};
use std::collections::HashMap;

/// One bone's local pose sample: translation + rotation as axis*angle (rad).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BonePose { pub translation: Vec3, pub rotation: Vec3 }
impl BonePose {
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Self { translation: self.translation.lerp(o.translation, t),
               rotation: self.rotation.lerp(o.rotation, t) }
    }
    /// Additive application: `self + delta * weight` (delta authored vs a reference pose).
    pub fn add_additive(self, delta: Self, weight: f32) -> Self {
        Self { translation: self.translation + delta.translation * weight,
               rotation: self.rotation + delta.rotation * weight }
    }
    pub fn delta_from(self, reference: Self) -> Self {
        Self { translation: self.translation - reference.translation,
               rotation: self.rotation - reference.rotation }
    }
}

pub type Pose = Vec<BonePose>;

pub fn blend_poses(a: &Pose, b: &Pose, t: f32) -> Pose {
    a.iter().zip(b).map(|(x, y)| x.lerp(*y, t)).collect()
}
pub fn blend_many(poses: &[&Pose], weights: &[f32]) -> Pose {
    let n = poses.first().map(|p| p.len()).unwrap_or(0);
    let mut out = vec![BonePose::default(); n];
    for (pose, w) in poses.iter().zip(weights) {
        for (o, b) in out.iter_mut().zip(pose.iter()) {
            o.translation = o.translation + b.translation * *w;
            o.rotation = o.rotation + b.rotation * *w;
        }
    }
    out
}

/// Additive layer: a pose authored as deltas from `reference`, applied with
/// a (possibly masked per-bone) weight over the base pose. Aim offsets and
/// hit reactions are the canonical uses.
pub struct AdditiveLayer {
    pub pose: Pose,
    pub reference: Pose,
    pub weight: f32,
    /// Optional per-bone mask in [0,1]; empty = all bones.
    pub mask: Vec<f32>,
}
impl AdditiveLayer {
    pub fn apply(&self, base: &mut Pose) {
        for (i, bone) in base.iter_mut().enumerate() {
            if i >= self.pose.len() { break; }
            let m = self.mask.get(i).copied().unwrap_or(1.0);
            let delta = self.pose[i].delta_from(self.reference.get(i).copied().unwrap_or_default());
            *bone = bone.add_additive(delta, self.weight * clamp(m, 0.0, 1.0));
        }
    }
}

// ---------------------------------------------------------------- blend spaces

/// 1D blend space: clips keyed by a scalar parameter (e.g. speed).
/// Weights are the two bracketing clips, linearly interpolated; outside the
/// range the end clip takes full weight.
pub struct BlendSpace1D { pub points: Vec<(f32, usize)> } // (param, clip index), sorted
impl BlendSpace1D {
    pub fn new(mut points: Vec<(f32, usize)>) -> Self {
        points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        Self { points }
    }
    pub fn weights(&self, param: f32) -> Vec<(usize, f32)> {
        if self.points.is_empty() { return Vec::new(); }
        if param <= self.points[0].0 { return vec![(self.points[0].1, 1.0)]; }
        let last = self.points[self.points.len() - 1];
        if param >= last.0 { return vec![(last.1, 1.0)]; }
        for w in self.points.windows(2) {
            let (p0, c0) = w[0]; let (p1, c1) = w[1];
            if param >= p0 && param <= p1 {
                let t = if (p1 - p0).abs() < 1e-8 { 0.0 } else { (param - p0) / (p1 - p0) };
                return vec![(c0, 1.0 - t), (c1, t)];
            }
        }
        vec![(last.1, 1.0)]
    }
}

/// 2D blend space (e.g. velocity x/y for strafing): clips at 2D points,
/// triangulated (Delaunay via Bowyer–Watson), barycentric weights inside a
/// triangle; outside the hull, weights fall back to inverse-distance over
/// the nearest points so locomotion never pops to zero.
pub struct BlendSpace2D {
    pub points: Vec<(Vec2, usize)>,
    pub triangles: Vec<[usize; 3]>, // indices into points
}
impl BlendSpace2D {
    pub fn new(points: Vec<(Vec2, usize)>) -> Self {
        let triangles = triangulate(&points.iter().map(|p| p.0).collect::<Vec<_>>());
        Self { points, triangles }
    }
    pub fn weights(&self, param: Vec2) -> Vec<(usize, f32)> {
        for tri in &self.triangles {
            let (a, b, c) = (self.points[tri[0]].0, self.points[tri[1]].0, self.points[tri[2]].0);
            if let Some(w) = barycentric(param, a, b, c) {
                if w.iter().all(|&x| x >= -1e-5) {
                    return tri.iter().zip(w)
                        .map(|(&i, wi)| (self.points[i].1, clamp(wi, 0.0, 1.0)))
                        .filter(|(_, wi)| *wi > 1e-6).collect();
                }
            }
        }
        // Outside hull: inverse-distance-squared over all points, normalized.
        let mut ws: Vec<(usize, f32)> = self.points.iter()
            .map(|(p, clip)| (*clip, 1.0 / (param.distance(*p).powi(2) + 1e-4))).collect();
        let sum: f32 = ws.iter().map(|w| w.1).sum();
        for w in &mut ws { w.1 /= sum; }
        ws.retain(|w| w.1 > 1e-4);
        ws
    }
}

pub fn barycentric(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> Option<[f32; 3]> {
    let denom = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
    if denom.abs() < 1e-10 { return None; }
    let wa = ((b.y - c.y) * (p.x - c.x) + (c.x - b.x) * (p.y - c.y)) / denom;
    let wb = ((c.y - a.y) * (p.x - c.x) + (a.x - c.x) * (p.y - c.y)) / denom;
    Some([wa, wb, 1.0 - wa - wb])
}

/// Bowyer–Watson Delaunay triangulation. Returns triangles over input indices.
pub fn triangulate(pts: &[Vec2]) -> Vec<[usize; 3]> {
    if pts.len() < 3 { return Vec::new(); }
    // Super-triangle large enough to contain all points.
    let (mut min, mut max) = (pts[0], pts[0]);
    for p in pts { min = Vec2::new(min.x.min(p.x), min.y.min(p.y)); max = Vec2::new(max.x.max(p.x), max.y.max(p.y)); }
    let d = ((max.x - min.x).max(max.y - min.y)) * 20.0 + 1.0;
    let mid = Vec2::new((min.x + max.x) / 2.0, (min.y + max.y) / 2.0);
    let mut all: Vec<Vec2> = pts.to_vec();
    let base = all.len();
    all.push(Vec2::new(mid.x - d, mid.y - d));
    all.push(Vec2::new(mid.x, mid.y + d));
    all.push(Vec2::new(mid.x + d, mid.y - d));
    let mut tris: Vec<[usize; 3]> = vec![[base, base + 1, base + 2]];
    for pi in 0..pts.len() {
        let p = pts[pi];
        let bad: Vec<usize> = tris.iter().enumerate()
            .filter(|(_, t)| in_circumcircle(p, all[t[0]], all[t[1]], all[t[2]]))
            .map(|(i, _)| i).collect();
        // Boundary edges of the polygonal hole (edges used by exactly one bad tri).
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for &bi in &bad {
            let t = tris[bi];
            for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if let Some(pos) = edges.iter().position(|&x| x == (e.1, e.0)) { edges.remove(pos); }
                else { edges.push(e); }
            }
        }
        tris = tris.into_iter().enumerate().filter(|(i, _)| !bad.contains(i)).map(|(_, t)| t).collect();
        for e in edges { tris.push([e.0, e.1, pi]); }
    }
    tris.retain(|t| t.iter().all(|&i| i < base));
    tris
}

fn in_circumcircle(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    // Circumcenter via perpendicular-bisector intersection; robust enough for
    // authored blend-space point sets (small, well-spread).
    let d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
    if d.abs() < 1e-10 { return false; }
    let (a2, b2, c2) = (a.length_sq(), b.length_sq(), c.length_sq());
    let center = Vec2::new(
        (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d,
        (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d,
    );
    p.distance(center) < a.distance(center) - 1e-6
}

// ---------------------------------------------------------------- state machine

#[derive(Clone, Debug, PartialEq)]
pub enum Condition {
    BoolEq(String, bool),
    FloatGt(String, f32),
    FloatLt(String, f32),
    Trigger(String),
    Always,
}

#[derive(Clone, Debug, Default)]
pub struct AnimParams {
    pub bools: HashMap<String, bool>,
    pub floats: HashMap<String, f32>,
    pub triggers: HashMap<String, bool>,
}
impl AnimParams {
    pub fn set_bool(&mut self, k: &str, v: bool) { self.bools.insert(k.into(), v); }
    pub fn set_float(&mut self, k: &str, v: f32) { self.floats.insert(k.into(), v); }
    pub fn fire(&mut self, k: &str) { self.triggers.insert(k.into(), true); }
    fn check(&self, c: &Condition) -> bool {
        match c {
            Condition::Always => true,
            Condition::BoolEq(k, v) => self.bools.get(k).copied().unwrap_or(false) == *v,
            Condition::FloatGt(k, v) => self.floats.get(k).copied().unwrap_or(0.0) > *v,
            Condition::FloatLt(k, v) => self.floats.get(k).copied().unwrap_or(0.0) < *v,
            Condition::Trigger(k) => self.triggers.get(k).copied().unwrap_or(false),
        }
    }
    fn consume_triggers(&mut self, conds: &[Condition]) {
        for c in conds { if let Condition::Trigger(k) = c { self.triggers.insert(k.clone(), false); } }
    }
}

#[derive(Clone, Debug)]
pub struct Transition {
    pub from: usize, // state index, or ANY_STATE
    pub to: usize,
    pub conditions: Vec<Condition>, // all must hold
    pub crossfade: f32,             // seconds
    pub exit_time: Option<f32>,     // normalized [0,1] of source clip; None = any time
    pub priority: i32,              // higher wins when several match
}
pub const ANY_STATE: usize = usize::MAX;

#[derive(Clone, Debug)]
pub struct AnimState {
    pub name: String,
    pub clip: usize,
    pub duration: f32, // seconds
    pub looping: bool,
    pub speed: f32,
}

pub struct StateMachine {
    pub states: Vec<AnimState>,
    pub transitions: Vec<Transition>,
    pub current: usize,
    pub time_in_state: f32,
    /// Active crossfade: (from_state, from_time, elapsed, duration).
    pub fade: Option<(usize, f32, f32, f32)>,
}
impl StateMachine {
    pub fn new(states: Vec<AnimState>, transitions: Vec<Transition>, start: usize) -> Self {
        Self { states, transitions, current: start, time_in_state: 0.0, fade: None }
    }
    pub fn normalized_time(&self) -> f32 {
        let d = self.states[self.current].duration;
        if d <= 0.0 { 1.0 } else { self.time_in_state / d }
    }
    /// Advance; returns (clip, local_time, weight) samples to blend this frame.
    pub fn update(&mut self, dt: f32, params: &mut AnimParams) -> Vec<(usize, f32, f32)> {
        // Pick the best matching transition (not to self unless re-triggered from ANY).
        let mut best: Option<&Transition> = None;
        for t in &self.transitions {
            if t.from != ANY_STATE && t.from != self.current { continue; }
            if t.to == self.current && t.from != ANY_STATE { continue; }
            if let Some(exit) = t.exit_time {
                if self.normalized_time() < exit && !self.states[self.current].looping { continue; }
                if self.states[self.current].looping && self.normalized_time() % 1.0 < exit
                    && self.time_in_state < self.states[self.current].duration { continue; }
            }
            if !t.conditions.iter().all(|c| params.check(c)) { continue; }
            if best.map(|b| t.priority > b.priority).unwrap_or(true) { best = Some(t); }
        }
        if let Some(t) = best.cloned() {
            params.consume_triggers(&t.conditions);
            self.fade = Some((self.current, self.time_in_state, 0.0, t.crossfade.max(1e-4)));
            self.current = t.to;
            self.time_in_state = 0.0;
        }
        self.time_in_state += dt * self.states[self.current].speed;
        let st = &self.states[self.current];
        let local = if st.looping && st.duration > 0.0 { self.time_in_state % st.duration }
                    else { self.time_in_state.min(st.duration) };
        if let Some((from, from_time, elapsed, dur)) = &mut self.fade {
            *elapsed += dt;
            let w = smoothstep01(*elapsed / *dur);
            let from_state = &self.states[*from];
            let from_local = if from_state.looping && from_state.duration > 0.0 {
                (*from_time + *elapsed) % from_state.duration
            } else { (*from_time + *elapsed).min(from_state.duration) };
            let out = vec![(from_state.clip, from_local, 1.0 - w), (st.clip, local, w)];
            if *elapsed >= *dur { self.fade = None; }
            out
        } else {
            vec![(st.clip, local, 1.0)]
        }
    }
    pub fn is_finished(&self) -> bool {
        let st = &self.states[self.current];
        !st.looping && self.time_in_state >= st.duration
    }
}

// ---------------------------------------------------------------- root motion

/// A clip's root-motion track: (time, root position, root yaw) keyframes.
#[derive(Clone, Debug, Default)]
pub struct RootMotionTrack { pub keys: Vec<(f32, Vec3, f32)> }
impl RootMotionTrack {
    pub fn sample(&self, t: f32) -> (Vec3, f32) {
        if self.keys.is_empty() { return (Vec3::ZERO, 0.0); }
        if t <= self.keys[0].0 { return (self.keys[0].1, self.keys[0].2); }
        let last = self.keys[self.keys.len() - 1];
        if t >= last.0 { return (last.1, last.2); }
        for w in self.keys.windows(2) {
            if t >= w[0].0 && t <= w[1].0 {
                let f = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-8);
                return (w[0].1.lerp(w[1].1, f), lerp(w[0].2, w[1].2, f));
            }
        }
        (last.1, last.2)
    }
    /// Delta between two sample times, handling one loop wrap (duration given).
    /// This is what drives the character controller each frame: the capsule
    /// moves by the delta, the visual root stays at origin.
    pub fn delta(&self, t0: f32, t1: f32, duration: f32, looping: bool) -> (Vec3, f32) {
        if looping && t1 < t0 && duration > 0.0 {
            let (end_pos, end_yaw) = self.sample(duration);
            let (start_pos, start_yaw) = self.sample(0.0);
            let (p0, y0) = self.sample(t0);
            let (p1, y1) = self.sample(t1);
            // Remainder of the loop + wrapped head, rebased so the loop
            // displacement (end-start) is fully applied exactly once.
            let d_pos = (end_pos - p0) + (p1 - start_pos);
            let d_yaw = (end_yaw - y0) + (y1 - start_yaw);
            (d_pos, d_yaw)
        } else {
            let (p0, y0) = self.sample(t0);
            let (p1, y1) = self.sample(t1);
            (p1 - p0, y1 - y0)
        }
    }
}

/// Accumulates root-motion deltas from possibly several blended clips
/// (weighted) into a character transform update.
#[derive(Clone, Copy, Debug, Default)]
pub struct RootMotionAccumulator { pub translation: Vec3, pub yaw: f32 }
impl RootMotionAccumulator {
    pub fn add(&mut self, delta: Vec3, yaw: f32, weight: f32) {
        self.translation = self.translation + delta * weight;
        self.yaw += yaw * weight;
    }
    /// World-space translation given the character's current facing yaw.
    pub fn world_translation(&self, facing_yaw: f32) -> Vec3 {
        self.translation.rotate_axis(Vec3::UP, facing_yaw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn approx(a: f32, b: f32) -> bool { (a - b).abs() < 1e-4 }

    #[test] fn blend1d_weights() {
        let bs = BlendSpace1D::new(vec![(0.0, 0), (2.0, 1), (6.0, 2)]);
        assert_eq!(bs.weights(-1.0), vec![(0, 1.0)]);
        assert_eq!(bs.weights(99.0), vec![(2, 1.0)]);
        let w = bs.weights(4.0);
        assert!(approx(w[0].1, 0.5) && approx(w[1].1, 0.5));
        let w = bs.weights(1.0);
        assert!(approx(w[0].1, 0.5) && w[0].0 == 0 && w[1].0 == 1);
    }
    #[test] fn blend2d_triangulated_weights_sum_to_one() {
        // Idle center + 4 directional walks (strafe space).
        let bs = BlendSpace2D::new(vec![
            (Vec2::new(0., 0.), 0), (Vec2::new(0., 1.), 1), (Vec2::new(0., -1.), 2),
            (Vec2::new(1., 0.), 3), (Vec2::new(-1., 0.), 4),
        ]);
        assert!(!bs.triangles.is_empty());
        let w = bs.weights(Vec2::new(0.25, 0.25));
        let sum: f32 = w.iter().map(|x| x.1).sum();
        assert!(approx(sum, 1.0), "sum {sum} w {w:?}");
        // At the forward point, forward clip dominates.
        let w = bs.weights(Vec2::new(0.0, 1.0));
        assert!(w.iter().any(|(c, wi)| *c == 1 && *wi > 0.99), "{w:?}");
        // Outside hull still sums to 1.
        let w = bs.weights(Vec2::new(5.0, 5.0));
        assert!(approx(w.iter().map(|x| x.1).sum(), 1.0));
    }
    #[test] fn additive_layer_masked() {
        let mut base = vec![BonePose::default(), BonePose::default()];
        let layer = AdditiveLayer {
            pose: vec![BonePose { translation: Vec3::new(1.,0.,0.), rotation: Vec3::ZERO },
                       BonePose { translation: Vec3::new(0.,2.,0.), rotation: Vec3::ZERO }],
            reference: vec![BonePose::default(), BonePose::default()],
            weight: 0.5, mask: vec![1.0, 0.0],
        };
        layer.apply(&mut base);
        assert!(approx(base[0].translation.x, 0.5));
        assert!(approx(base[1].translation.y, 0.0)); // masked out
    }
    #[test] fn state_machine_transition_and_crossfade() {
        let states = vec![
            AnimState { name: "idle".into(), clip: 0, duration: 2.0, looping: true, speed: 1.0 },
            AnimState { name: "attack".into(), clip: 1, duration: 0.8, looping: false, speed: 1.0 },
        ];
        let trans = vec![Transition { from: ANY_STATE, to: 1,
            conditions: vec![Condition::Trigger("attack".into())],
            crossfade: 0.2, exit_time: None, priority: 10 }];
        let mut sm = StateMachine::new(states, trans, 0);
        let mut p = AnimParams::default();
        let s = sm.update(0.1, &mut p);
        assert_eq!(s.len(), 1); assert_eq!(sm.current, 0);
        p.fire("attack");
        let s = sm.update(0.1, &mut p); // halfway through 0.2 fade
        assert_eq!(sm.current, 1);
        assert_eq!(s.len(), 2);
        assert!(approx(s[0].2 + s[1].2, 1.0));
        assert!(s[1].2 > 0.4 && s[1].2 < 0.6);
        // Trigger consumed: no re-fire next frame.
        let s = sm.update(0.1, &mut p);
        assert_eq!(s.len(), 2); // fade completing
        let s = sm.update(0.1, &mut p);
        assert_eq!(s.len(), 1); assert_eq!(s[0].0, 1);
    }
    #[test] fn state_machine_condition_priority_and_exit_time() {
        let states = vec![
            AnimState { name: "a".into(), clip: 0, duration: 1.0, looping: false, speed: 1.0 },
            AnimState { name: "b".into(), clip: 1, duration: 1.0, looping: true, speed: 1.0 },
            AnimState { name: "c".into(), clip: 2, duration: 1.0, looping: true, speed: 1.0 },
        ];
        let trans = vec![
            Transition { from: 0, to: 1, conditions: vec![Condition::FloatGt("speed".into(), 0.1)],
                crossfade: 0.1, exit_time: Some(0.8), priority: 1 },
            Transition { from: 0, to: 2, conditions: vec![Condition::FloatGt("speed".into(), 0.1)],
                crossfade: 0.1, exit_time: None, priority: 5 },
        ];
        let mut sm = StateMachine::new(states, trans, 0);
        let mut p = AnimParams::default();
        p.set_float("speed", 1.0);
        sm.update(0.05, &mut p);
        assert_eq!(sm.current, 2, "higher priority, no exit-time gate wins");
    }
    #[test] fn root_motion_delta_and_loop_wrap() {
        let track = RootMotionTrack { keys: vec![
            (0.0, Vec3::ZERO, 0.0), (1.0, Vec3::new(0., 0., 3.0), 0.0)] };
        let (d, _) = track.delta(0.25, 0.75, 1.0, true);
        assert!(approx(d.z, 1.5));
        // Wrap: 0.9 -> 0.1 across the loop boundary = 0.2s of motion = 0.6m.
        let (d, _) = track.delta(0.9, 0.1, 1.0, true);
        assert!(approx(d.z, 0.6), "wrap delta {d:?}");
        let mut acc = RootMotionAccumulator::default();
        acc.add(Vec3::new(0., 0., 2.0), 0.0, 0.5);
        acc.add(Vec3::new(0., 0., 4.0), 0.0, 0.5);
        assert!(approx(acc.translation.z, 3.0));
    }
}

// ------------------------------------------------- motion matching (Wave A)
// Pose-database locomotion selection beside the state machine /
// blend spaces above: clips are cooked into a motion_matching
// PoseDatabase (trajectory features sampled from each clip's
// RootMotionTrack), and per frame the desired trajectory picks the
// best (clip, frame) with continuity re-ranking. The chosen pose
// blends through the existing blend/inertialize path — this
// selector owns *which* pose, not the blending. Retargeting for
// foreign rigs is motion_matching::retarget (auto bone mapping).

pub struct MotionMatchingSelector {
    db: crate::motion_matching::PoseDatabase,
    tree: Option<crate::motion_matching::KdTree>,
    weights: crate::motion_matching::GroupWeights,
    config: crate::motion_matching::SearchConfig,
    current: Option<(u32, u32)>,
    pub cost: crate::tier_cost::FrameCost,
}

/// Trajectory feature layout: 3 future root positions (xz) +
/// 3 future root velocities (xz), sampled at +0.33/+0.66/+1.0s.
pub fn trajectory_layout() -> crate::motion_matching::FeatureLayout {
    use crate::motion_matching::FeatureGroup;
    crate::motion_matching::FeatureLayout {
        groups: vec![(FeatureGroup::TrajectoryPos, 6), (FeatureGroup::TrajectoryVel, 6)],
    }
}

fn trajectory_feature(track: &RootMotionTrack, t: f32, duration: f32) -> Vec<f32> {
    let (origin, _) = track.sample(t);
    let mut feature = Vec::with_capacity(12);
    let mut positions = Vec::new();
    for dt in [0.33f32, 0.66, 1.0] {
        let sample_t = if duration > 0.0 { (t + dt) % duration } else { t + dt };
        let (pos, _) = track.sample(sample_t);
        let rel = pos - origin;
        positions.push(rel);
        feature.push(rel.x);
        feature.push(rel.z);
    }
    let mut prev = Vec3::ZERO;
    for (i, rel) in positions.iter().enumerate() {
        let vel = (*rel - prev) * (1.0 / 0.33);
        feature.push(vel.x);
        feature.push(vel.z);
        prev = *rel;
        let _ = i;
    }
    feature
}

impl MotionMatchingSelector {
    /// Cook selector from clips: (clip_id, root track, duration,
    /// tags). Poses are sampled every `sample_dt` seconds.
    pub fn from_clips(
        clips: &[(u32, &RootMotionTrack, f32, u64)],
        sample_dt: f32,
        engine_tier: u8,
    ) -> Result<Self, String> {
        use crate::motion_matching::{PoseDatabase, PoseEntry, SearchConfig};
        let mut entries = Vec::new();
        for &(clip_id, track, duration, tags) in clips {
            let frames = ((duration / sample_dt.max(0.01)).ceil() as u32).max(1);
            for frame in 0..frames {
                let t = frame as f32 * sample_dt;
                let (pos_now, _) = track.sample(t);
                let (pos_next, _) = track.sample((t + sample_dt).min(duration.max(t)));
                entries.push(PoseEntry {
                    clip_id,
                    frame,
                    feature: trajectory_feature(track, t, duration),
                    tags,
                    root_velocity: (pos_next - pos_now) * (1.0 / sample_dt.max(0.01)),
                });
            }
        }
        let db = PoseDatabase::build(trajectory_layout(), entries)?;
        let weights = crate::motion_matching::GroupWeights::default();
        let config =
            SearchConfig::for_tier(crate::tier_cost::Tier::from_engine_tier(engine_tier));
        let tree = if db.entries.len() > 64 {
            Some(crate::motion_matching::KdTree::build(&db, &weights))
        } else {
            None
        };
        Ok(Self {
            db,
            tree,
            weights,
            config,
            current: None,
            cost: crate::tier_cost::FrameCost::new(),
        })
    }

    pub fn pose_count(&self) -> usize {
        self.db.entries.len()
    }

    /// Pick the pose whose future trajectory best matches the
    /// desired root track (authored from player input / AI path).
    pub fn select(
        &mut self,
        desired: &RootMotionTrack,
        required_tags: u64,
        forbidden_tags: u64,
    ) -> Option<crate::motion_matching::MatchResult> {
        let query = crate::motion_matching::Query {
            feature: trajectory_feature(desired, 0.0, 0.0),
            required_tags,
            forbidden_tags,
            current: self.current,
        };
        let result = crate::motion_matching::query(
            &self.db,
            self.tree.as_ref(),
            &query,
            &self.weights,
            &self.config,
            &mut self.cost,
        )?;
        self.current = Some((result.clip_id, result.frame));
        Some(result)
    }
}

#[cfg(test)]
mod wave_a_motion_matching_tests {
    use super::*;

    fn track(speed: f32) -> RootMotionTrack {
        RootMotionTrack {
            keys: (0..=10)
                .map(|i| (i as f32 * 0.2, Vec3::new(0.0, 0.0, speed * i as f32 * 0.2), 0.0))
                .collect(),
        }
    }

    #[test]
    fn selector_picks_clip_matching_desired_speed() {
        let walk = track(1.4);
        let run = track(5.0);
        let mut selector =
            MotionMatchingSelector::from_clips(&[(1, &walk, 2.0, 0), (2, &run, 2.0, 0)], 0.1, 2)
                .unwrap();
        assert!(selector.pose_count() > 10);
        let desired_run = track(5.0);
        let result = selector.select(&desired_run, 0, 0).unwrap();
        assert_eq!(result.clip_id, 2, "run-speed trajectory must match the run clip");
        let desired_walk = track(1.4);
        let result = selector.select(&desired_walk, 0, 0).unwrap();
        assert_eq!(result.clip_id, 1);
    }
}
