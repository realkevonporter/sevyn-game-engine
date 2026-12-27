//! Skeletal + morph animation (engine completion, 2026-12-25).
//!
//! Real glTF animation: clips of channels (node translation /
//! rotation / scale / morph weights) over samplers with LINEAR,
//! STEP and CUBICSPLINE interpolation (Hermite, per spec),
//! skins with joints + inverse bind matrices, CPU skinning and
//! morph-target blending in the daemon. An `AnimationMixer`
//! plays actions (loop once / repeat / ping-pong, time scale,
//! weight, crossfade by weight ramping) and evaluates a node
//! pose; `Model::posed_meshes` (mesh.rs) turns a pose into
//! skinned/morphed draw meshes. The TS mirror in ts/engine.ts
//! implements the same sampling math so editor preview and
//! gameplay agree.
//!
//! Honest limits: CPU skinning (vertex counts here are small;
//! GPU skinning is a later optimization, not a correctness
//! gap), at most 4 joint influences per vertex (glTF JOINTS_0),
//! morph targets blend POSITION/NORMAL deltas only.

use crate::mesh::{mat_from_trs, mat_mul, Mat4};

/// One keyframe sampler: times + values. Value arity depends on
/// the channel path (3 translation/scale, 4 rotation, N morph
/// weights). CUBICSPLINE stores [in-tangent, value, out-tangent]
/// triples per key, exactly as authored.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampler {
    pub times: Vec<f32>,
    pub values: Vec<f32>,
    pub interpolation: Interpolation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Linear,
    Step,
    CubicSpline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelPath {
    Translation,
    Rotation,
    Scale,
    Weights,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Channel {
    pub node: usize,
    pub path: ChannelPath,
    pub sampler: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnimationClip {
    pub name: String,
    pub channels: Vec<Channel>,
    pub samplers: Vec<Sampler>,
    /// Longest sampler end time (seconds).
    pub duration: f32,
}

impl AnimationClip {
    pub fn new(name: String, channels: Vec<Channel>, samplers: Vec<Sampler>) -> Self {
        let duration = samplers
            .iter()
            .filter_map(|s| s.times.last().copied())
            .fold(0.0f32, f32::max);
        AnimationClip {
            name,
            channels,
            samplers,
            duration,
        }
    }
}

/// Quaternion helpers, [x, y, z, w] (glTF order).
pub fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len <= 1e-8 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    }
}

/// Spherical linear interpolation, shortest arc.
pub fn quat_slerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let a = quat_normalize(a);
    let mut b = quat_normalize(b);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.9995 {
        // Nearly parallel: normalized lerp is accurate here.
        return quat_normalize([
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

/// Sample one sampler at `time` into `out` (arity = out.len()).
/// Times outside the key range clamp to the end keys (the mixer
/// wraps loop time before sampling).
pub fn sample_sampler(sampler: &Sampler, time: f32, out: &mut [f32]) {
    let arity = out.len();
    if arity == 0 || sampler.times.is_empty() {
        return;
    }
    let stride = match sampler.interpolation {
        Interpolation::CubicSpline => arity * 3,
        _ => arity,
    };
    let key_value = |key: usize, out: &mut [f32]| {
        // CUBICSPLINE value is the middle of the triple.
        let base = key * stride + if stride == arity * 3 { arity } else { 0 };
        for (i, o) in out.iter_mut().enumerate() {
            *o = sampler.values.get(base + i).copied().unwrap_or(0.0);
        }
    };
    let last = sampler.times.len() - 1;
    if time <= sampler.times[0] {
        key_value(0, out);
        return;
    }
    if time >= sampler.times[last] {
        key_value(last, out);
        return;
    }
    // Binary search for the segment [k, k+1) containing time.
    let mut lo = 0usize;
    let mut hi = last;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if sampler.times[mid] <= time {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (t0, t1) = (sampler.times[lo], sampler.times[lo + 1]);
    let dt = (t1 - t0).max(1e-8);
    let f = (time - t0) / dt;
    match sampler.interpolation {
        Interpolation::Step => key_value(lo, out),
        Interpolation::Linear => {
            let mut a = vec![0.0f32; arity];
            let mut b = vec![0.0f32; arity];
            key_value(lo, &mut a);
            key_value(lo + 1, &mut b);
            if arity == 4 {
                // Rotation channel: slerp, not component lerp.
                let q = quat_slerp([a[0], a[1], a[2], a[3]], [b[0], b[1], b[2], b[3]], f);
                out.copy_from_slice(&q);
            } else {
                for i in 0..arity {
                    out[i] = a[i] + (b[i] - a[i]) * f;
                }
            }
        }
        Interpolation::CubicSpline => {
            // Hermite basis with tangents scaled by segment dt
            // (glTF spec: tangents are per-second derivatives).
            let f2 = f * f;
            let f3 = f2 * f;
            let h00 = 2.0 * f3 - 3.0 * f2 + 1.0;
            let h10 = f3 - 2.0 * f2 + f;
            let h01 = -2.0 * f3 + 3.0 * f2;
            let h11 = f3 - f2;
            let base0 = lo * stride;
            let base1 = (lo + 1) * stride;
            let get = |base: usize, i: usize| sampler.values.get(base + i).copied().unwrap_or(0.0);
            for i in 0..arity {
                let p0 = get(base0 + arity, i);
                let m0 = get(base0 + 2 * arity, i) * dt; // out-tangent
                let p1 = get(base1 + arity, i);
                let m1 = get(base1, i) * dt; // in-tangent
                out[i] = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;
            }
            if arity == 4 {
                let q = quat_normalize([out[0], out[1], out[2], out[3]]);
                out.copy_from_slice(&q);
            }
        }
    }
}

/// A node's local transform in a pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodePose {
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl NodePose {
    pub fn identity() -> Self {
        NodePose {
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
    pub fn matrix(&self) -> Mat4 {
        mat_from_trs(self.translation, self.rotation, self.scale)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMode {
    Once,
    Repeat,
    PingPong,
}

/// One playing clip in the mixer.
#[derive(Clone, Debug)]
pub struct Action {
    pub clip: usize,
    pub time: f32,
    pub time_scale: f32,
    pub weight: f32,
    pub loop_mode: LoopMode,
    pub playing: bool,
    /// Set when a Once action reaches the end (pose holds).
    pub finished: bool,
    /// Crossfade: weight ramps toward this at fade_rate /sec.
    pub target_weight: f32,
    pub fade_rate: f32,
}

impl Action {
    pub fn new(clip: usize) -> Self {
        Action {
            clip,
            time: 0.0,
            time_scale: 1.0,
            weight: 1.0,
            loop_mode: LoopMode::Repeat,
            playing: true,
            finished: false,
            target_weight: 1.0,
            fade_rate: 0.0,
        }
    }
    /// Clip-local sample time for the current action time.
    pub fn sample_time(&self, duration: f32) -> f32 {
        if duration <= 0.0 {
            return 0.0;
        }
        match self.loop_mode {
            LoopMode::Once => self.time.clamp(0.0, duration),
            LoopMode::Repeat => self.time.rem_euclid(duration),
            LoopMode::PingPong => {
                let cycle = self.time.rem_euclid(duration * 2.0);
                if cycle <= duration {
                    cycle
                } else {
                    duration * 2.0 - cycle
                }
            }
        }
    }
}

/// Blends actions over a model's rest pose. Weights normalize
/// across actions touching the same channel; channels no action
/// touches keep the rest pose.
#[derive(Clone, Debug, Default)]
pub struct AnimationMixer {
    pub actions: Vec<Action>,
}

impl AnimationMixer {
    pub fn new() -> Self {
        AnimationMixer {
            actions: Vec::new(),
        }
    }

    /// Play a clip, crossfading existing actions out over
    /// `fade_seconds` (0 = hard switch). Returns action index.
    pub fn play(&mut self, clip: usize, fade_seconds: f32) -> usize {
        for a in self.actions.iter_mut() {
            if fade_seconds > 0.0 {
                a.target_weight = 0.0;
                a.fade_rate = a.weight / fade_seconds;
            } else {
                a.weight = 0.0;
                a.target_weight = 0.0;
                a.playing = false;
            }
        }
        let mut action = Action::new(clip);
        if fade_seconds > 0.0 {
            action.weight = 0.0;
            action.target_weight = 1.0;
            action.fade_rate = 1.0 / fade_seconds;
        }
        self.actions.push(action);
        self.actions.len() - 1
    }

    pub fn stop_all(&mut self) {
        self.actions.clear();
    }

    /// Advance action clocks + fade weights by dt seconds.
    pub fn update(&mut self, dt: f32, clips: &[AnimationClip]) {
        for a in self.actions.iter_mut() {
            if a.fade_rate > 0.0 {
                let step = a.fade_rate * dt;
                if a.weight < a.target_weight {
                    a.weight = (a.weight + step).min(a.target_weight);
                } else if a.weight > a.target_weight {
                    a.weight = (a.weight - step).max(a.target_weight);
                }
                if (a.weight - a.target_weight).abs() < 1e-6 {
                    a.fade_rate = 0.0;
                    if a.target_weight == 0.0 {
                        a.playing = false;
                    }
                }
            }
            if !a.playing {
                continue;
            }
            a.time += dt * a.time_scale;
            if let Some(clip) = clips.get(a.clip) {
                if a.loop_mode == LoopMode::Once && a.time >= clip.duration {
                    a.time = clip.duration;
                    a.finished = true;
                    a.playing = false;
                }
            }
        }
        // Drop fully faded-out actions so the list stays small.
        self.actions
            .retain(|a| a.weight > 0.0 || a.target_weight > 0.0);
    }

    /// Evaluate weighted clip samples from the animation
    /// graph (anim_graph.rs StateMachine / blend spaces
    /// return (clip, local_time, weight) triples). Same
    /// blending as evaluate(); local_time is clip-local
    /// seconds (already loop-wrapped by the graph).
    pub fn evaluate_samples(
        samples: &[(usize, f32, f32)],
        clips: &[AnimationClip],
        rest: &[NodePose],
        rest_weights: &[Vec<f32>],
    ) -> (Vec<NodePose>, Vec<Vec<f32>>) {
        let mixer = AnimationMixer {
            actions: samples
                .iter()
                .map(|&(clip, time, weight)| Action {
                    clip,
                    time,
                    time_scale: 1.0,
                    weight,
                    loop_mode: LoopMode::Once,
                    playing: true,
                    finished: false,
                    target_weight: weight,
                    fade_rate: 0.0,
                })
                .collect(),
        };
        mixer.evaluate(clips, rest, rest_weights)
    }

    /// Evaluate the blended pose for every node + morph weights.
    /// `rest` is the model's node rest poses; `rest_weights` the
    /// per-node default morph weights. Returns (poses, weights).
    pub fn evaluate(
        &self,
        clips: &[AnimationClip],
        rest: &[NodePose],
        rest_weights: &[Vec<f32>],
    ) -> (Vec<NodePose>, Vec<Vec<f32>>) {
        let mut poses = rest.to_vec();
        let mut weights: Vec<Vec<f32>> = rest_weights.to_vec();
        // Accumulators: weighted sums + total weight per channel.
        struct Acc {
            t: [f32; 3],
            tw: f32,
            r: [f32; 4],
            rw: f32,
            s: [f32; 3],
            sw: f32,
            w: Vec<f32>,
            ww: f32,
        }
        let mut accs: Vec<Acc> = (0..rest.len())
            .map(|i| Acc {
                t: [0.0; 3],
                tw: 0.0,
                r: [0.0; 4],
                rw: 0.0,
                s: [0.0; 3],
                sw: 0.0,
                w: vec![0.0; rest_weights.get(i).map(|w| w.len()).unwrap_or(0)],
                ww: 0.0,
            })
            .collect();
        for action in &self.actions {
            if action.weight <= 0.0 {
                continue;
            }
            let Some(clip) = clips.get(action.clip) else {
                continue;
            };
            let time = action.sample_time(clip.duration);
            for channel in &clip.channels {
                if channel.node >= rest.len() {
                    continue;
                }
                let Some(sampler) = clip.samplers.get(channel.sampler) else {
                    continue;
                };
                let acc = &mut accs[channel.node];
                let w = action.weight;
                match channel.path {
                    ChannelPath::Translation => {
                        let mut v = [0.0f32; 3];
                        sample_sampler(sampler, time, &mut v);
                        for i in 0..3 {
                            acc.t[i] += v[i] * w;
                        }
                        acc.tw += w;
                    }
                    ChannelPath::Scale => {
                        let mut v = [0.0f32; 3];
                        sample_sampler(sampler, time, &mut v);
                        for i in 0..3 {
                            acc.s[i] += v[i] * w;
                        }
                        acc.sw += w;
                    }
                    ChannelPath::Rotation => {
                        let mut v = [0.0f32; 4];
                        sample_sampler(sampler, time, &mut v);
                        // Align hemisphere with the accumulator so
                        // opposing-sign quaternions don't cancel.
                        let dot =
                            acc.r[0] * v[0] + acc.r[1] * v[1] + acc.r[2] * v[2] + acc.r[3] * v[3];
                        let sign = if acc.rw > 0.0 && dot < 0.0 { -1.0 } else { 1.0 };
                        for i in 0..4 {
                            acc.r[i] += v[i] * w * sign;
                        }
                        acc.rw += w;
                    }
                    ChannelPath::Weights => {
                        if acc.w.is_empty() {
                            continue;
                        }
                        let mut v = vec![0.0f32; acc.w.len()];
                        sample_sampler(sampler, time, &mut v);
                        for (i, value) in v.iter().enumerate() {
                            acc.w[i] += value * w;
                        }
                        acc.ww += w;
                    }
                }
            }
        }
        for (i, acc) in accs.iter().enumerate() {
            // Blend animated value with rest pose by total weight
            // (weight < 1 = partial influence, e.g. mid-crossfade
            // from rest).
            if acc.tw > 0.0 {
                let w = acc.tw.min(1.0);
                for c in 0..3 {
                    poses[i].translation[c] =
                        rest[i].translation[c] * (1.0 - w) + (acc.t[c] / acc.tw) * w;
                }
            }
            if acc.sw > 0.0 {
                let w = acc.sw.min(1.0);
                for c in 0..3 {
                    poses[i].scale[c] = rest[i].scale[c] * (1.0 - w) + (acc.s[c] / acc.sw) * w;
                }
            }
            if acc.rw > 0.0 {
                let animated = quat_normalize(acc.r);
                let w = acc.rw.min(1.0);
                poses[i].rotation = quat_slerp(rest[i].rotation, animated, w);
            }
            if acc.ww > 0.0 {
                let w = acc.ww.min(1.0);
                for c in 0..weights[i].len() {
                    let rest_w = rest_weights[i].get(c).copied().unwrap_or(0.0);
                    weights[i][c] = rest_w * (1.0 - w) + (acc.w[c] / acc.ww) * w;
                }
            }
        }
        (poses, weights)
    }
}

/// A skin: joint node indices + inverse bind matrices.
#[derive(Clone, Debug, PartialEq)]
pub struct Skin {
    pub name: String,
    pub joints: Vec<usize>,
    pub inverse_bind: Vec<Mat4>,
    pub skeleton_root: Option<usize>,
}

/// World matrices for every node from local poses + parents.
/// Parents must precede children OR the walk resolves by
/// recursion with a cycle guard (glTF does not guarantee order).
pub fn world_matrices(poses: &[NodePose], parents: &[Option<usize>]) -> Vec<Mat4> {
    fn resolve(
        i: usize,
        poses: &[NodePose],
        parents: &[Option<usize>],
        out: &mut [Option<Mat4>],
        depth: usize,
    ) -> Mat4 {
        if let Some(m) = out[i] {
            return m;
        }
        let local = poses[i].matrix();
        let world = match parents.get(i).copied().flatten() {
            Some(p) if p < poses.len() && p != i && depth < 128 => {
                let parent_world = resolve(p, poses, parents, out, depth + 1);
                mat_mul(&parent_world, &local)
            }
            _ => local,
        };
        out[i] = Some(world);
        world
    }
    let mut out: Vec<Option<Mat4>> = vec![None; poses.len()];
    for i in 0..poses.len() {
        resolve(i, poses, parents, &mut out, 0);
    }
    out.into_iter()
        .map(|m| m.unwrap_or_else(crate::mesh::mat_identity))
        .collect()
}

/// Joint matrices for skinning: world(joint) * inverseBind.
/// `mesh_world` is the world matrix of the node carrying the
/// skinned mesh — glTF skinning is defined in model space, so
/// the caller transforms the result by the instance matrix.
pub fn joint_matrices(skin: &Skin, world: &[Mat4]) -> Vec<Mat4> {
    skin.joints
        .iter()
        .enumerate()
        .map(|(i, &joint)| {
            let joint_world = world
                .get(joint)
                .copied()
                .unwrap_or_else(crate::mesh::mat_identity);
            let ibm = skin
                .inverse_bind
                .get(i)
                .copied()
                .unwrap_or_else(crate::mesh::mat_identity);
            mat_mul(&joint_world, &ibm)
        })
        .collect()
}

/// Skin one vertex: weighted sum of joint matrices applied to
/// position; normal uses the same blend (renormalized).
pub fn skin_vertex(
    pos: [f32; 3],
    normal: [f32; 3],
    joints: [u16; 4],
    weights: [f32; 4],
    joint_mats: &[Mat4],
) -> ([f32; 3], [f32; 3]) {
    let total: f32 = weights.iter().sum();
    if total <= 1e-8 {
        return (pos, normal);
    }
    let mut p = [0.0f32; 3];
    let mut n = [0.0f32; 3];
    for k in 0..4 {
        let w = weights[k] / total;
        if w <= 0.0 {
            continue;
        }
        let Some(m) = joint_mats.get(joints[k] as usize) else {
            continue;
        };
        let tp = crate::mesh::mat_transform_point(m, pos);
        let tn = crate::mesh::mat_transform_dir(m, normal);
        for c in 0..3 {
            p[c] += tp[c] * w;
            n[c] += tn[c] * w;
        }
    }
    (p, crate::mesh::normalize(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(times: Vec<f32>, values: Vec<f32>, interp: Interpolation) -> Sampler {
        Sampler {
            times,
            values,
            interpolation: interp,
        }
    }

    #[test]
    fn linear_step_and_clamp_sampling() {
        let s = sampler(
            vec![0.0, 1.0, 2.0],
            vec![0.0, 0.0, 0.0, 2.0, 4.0, 6.0, 2.0, 4.0, 10.0],
            Interpolation::Linear,
        );
        let mut out = [0.0f32; 3];
        sample_sampler(&s, 0.5, &mut out);
        assert_eq!(out, [1.0, 2.0, 3.0]);
        sample_sampler(&s, -5.0, &mut out);
        assert_eq!(out, [0.0, 0.0, 0.0], "clamps to first key");
        sample_sampler(&s, 99.0, &mut out);
        assert_eq!(out, [2.0, 4.0, 10.0], "clamps to last key");
        let step = sampler(
            vec![0.0, 1.0],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            Interpolation::Step,
        );
        sample_sampler(&step, 0.99, &mut out);
        assert_eq!(out, [1.0, 2.0, 3.0]);
        sample_sampler(&step, 1.0, &mut out);
        assert_eq!(out, [4.0, 5.0, 6.0]);
    }

    #[test]
    fn rotation_slerp_halfway() {
        // Identity -> 180° about Y; halfway is 90° about Y.
        let s = sampler(
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            Interpolation::Linear,
        );
        let mut out = [0.0f32; 4];
        sample_sampler(&s, 0.5, &mut out);
        let expect = (std::f32::consts::FRAC_PI_4).sin();
        assert!((out[1] - expect).abs() < 1e-5, "{out:?}");
        assert!((out[3] - expect).abs() < 1e-5, "{out:?}");
    }

    #[test]
    fn cubic_spline_hermite() {
        // Keys at t=0 (value 0, out-tangent 0) and t=1 (value 1,
        // in-tangent 0): smoothstep, midpoint exactly 0.5,
        // quarter point 0.15625.
        let s = sampler(
            vec![0.0, 1.0],
            vec![
                0.0, 0.0, 0.0, // in, value, out (scalar arity 1 x3)
                0.0, 1.0, 0.0,
            ],
            Interpolation::CubicSpline,
        );
        let mut out = [0.0f32; 1];
        sample_sampler(&s, 0.5, &mut out);
        assert!((out[0] - 0.5).abs() < 1e-6, "{out:?}");
        sample_sampler(&s, 0.25, &mut out);
        assert!((out[0] - 0.15625).abs() < 1e-6, "{out:?}");
        sample_sampler(&s, 0.0, &mut out);
        assert_eq!(out[0], 0.0);
        sample_sampler(&s, 1.0, &mut out);
        assert_eq!(out[0], 1.0);
    }

    fn two_node_clip() -> (Vec<AnimationClip>, Vec<NodePose>, Vec<Vec<f32>>) {
        // Node 1 translates x 0->2 over 1s; morph weights on node 0.
        let clip = AnimationClip::new(
            "test".into(),
            vec![
                Channel {
                    node: 1,
                    path: ChannelPath::Translation,
                    sampler: 0,
                },
                Channel {
                    node: 0,
                    path: ChannelPath::Weights,
                    sampler: 1,
                },
            ],
            vec![
                sampler(
                    vec![0.0, 1.0],
                    vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
                    Interpolation::Linear,
                ),
                sampler(vec![0.0, 1.0], vec![0.0, 1.0], Interpolation::Linear),
            ],
        );
        (
            vec![clip],
            vec![NodePose::identity(), NodePose::identity()],
            vec![vec![0.0], vec![]],
        )
    }

    #[test]
    fn mixer_loop_modes_and_crossfade() {
        let (clips, rest, rest_w) = two_node_clip();
        let mut mixer = AnimationMixer::new();
        let a = mixer.play(0, 0.0);
        mixer.actions[a].loop_mode = LoopMode::Repeat;
        mixer.update(1.25, &clips);
        let (poses, weights) = mixer.evaluate(&clips, &rest, &rest_w);
        // Repeat wraps: t=0.25 -> x=0.5, morph 0.25.
        assert!((poses[1].translation[0] - 0.5).abs() < 1e-5);
        assert!((weights[0][0] - 0.25).abs() < 1e-5);
        // PingPong at 1.25 of 1s clip -> 0.75.
        mixer.actions[0].loop_mode = LoopMode::PingPong;
        let (poses, _) = mixer.evaluate(&clips, &rest, &rest_w);
        assert!((poses[1].translation[0] - 1.5).abs() < 1e-5);
        // Once finishes and holds the end pose.
        mixer.actions[0].loop_mode = LoopMode::Once;
        mixer.actions[0].time = 0.0;
        mixer.actions[0].playing = true;
        mixer.update(2.0, &clips);
        assert!(mixer.actions[0].finished);
        let (poses, _) = mixer.evaluate(&clips, &rest, &rest_w);
        assert!((poses[1].translation[0] - 2.0).abs() < 1e-5);
        // Crossfade: new action ramps in, old ramps out and is
        // dropped once weight hits zero.
        let mut mixer = AnimationMixer::new();
        mixer.play(0, 0.0);
        mixer.play(0, 0.5);
        mixer.update(0.25, &clips);
        assert_eq!(mixer.actions.len(), 2);
        assert!((mixer.actions[1].weight - 0.5).abs() < 1e-5);
        mixer.update(0.3, &clips);
        assert_eq!(mixer.actions.len(), 1, "faded action dropped");
        assert!((mixer.actions[0].weight - 1.0).abs() < 1e-5);
    }

    #[test]
    fn skinning_math() {
        // Joint at x=10 (world), inverse bind translates -10:
        // bind pose vertex unchanged. Then joint moves to x=12:
        // vertex follows +2.
        let skin = Skin {
            name: "s".into(),
            joints: vec![0],
            inverse_bind: vec![crate::mesh::mat_translation([-10.0, 0.0, 0.0])],
            skeleton_root: None,
        };
        let world = vec![crate::mesh::mat_translation([10.0, 0.0, 0.0])];
        let mats = joint_matrices(&skin, &world);
        let (p, _) = skin_vertex(
            [10.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0, 0, 0, 0],
            [1.0, 0.0, 0.0, 0.0],
            &mats,
        );
        assert_eq!(p, [10.0, 1.0, 0.0], "bind pose identity");
        let world = vec![crate::mesh::mat_translation([12.0, 0.0, 0.0])];
        let mats = joint_matrices(&skin, &world);
        let (p, _) = skin_vertex(
            [10.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0, 0, 0, 0],
            [1.0, 0.0, 0.0, 0.0],
            &mats,
        );
        assert_eq!(p, [12.0, 1.0, 0.0]);
        // Two-joint blend 50/50.
        let skin2 = Skin {
            name: "s2".into(),
            joints: vec![0, 1],
            inverse_bind: vec![crate::mesh::mat_identity(), crate::mesh::mat_identity()],
            skeleton_root: None,
        };
        let world = vec![
            crate::mesh::mat_translation([2.0, 0.0, 0.0]),
            crate::mesh::mat_translation([0.0, 4.0, 0.0]),
        ];
        let mats = joint_matrices(&skin2, &world);
        let (p, _) = skin_vertex(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0, 1, 0, 0],
            [0.5, 0.5, 0.0, 0.0],
            &mats,
        );
        assert_eq!(p, [1.0, 2.0, 0.0]);
    }

    #[test]
    fn world_matrices_hierarchy() {
        let poses = vec![
            NodePose {
                translation: [1.0, 0.0, 0.0],
                ..NodePose::identity()
            },
            NodePose {
                translation: [0.0, 2.0, 0.0],
                ..NodePose::identity()
            },
        ];
        let world = world_matrices(&poses, &[None, Some(0)]);
        let p = crate::mesh::mat_transform_point(&world[1], [0.0, 0.0, 0.0]);
        assert_eq!(p, [1.0, 2.0, 0.0]);
    }
}
