//! Facial / mocap pipeline: BVH parsing + blendshape solving.
//!
//! Real pieces: a BVH parser (hierarchy, channels, motion frames) with
//! forward kinematics honoring per-joint channel order, a bounded
//! non-negative least-squares blendshape solver (projected gradient
//! with momentum, weights clamped 0..=1) over landmark displacements,
//! a semantic landmark->weight extractor with neutral calibration, and
//! an EMA landmark smoother.
//!
//! Tier knobs: [`MocapConfig::for_tier`] — solver iterations, smoothing.
//!
//! Honest limits:
//! - No camera/ML landmark detection: landmarks are caller-supplied
//!   (e.g. from a face tracker). This module solves weights from them.
//! - The semantic extractor expects the named landmarks documented on
//!   [`semantic_weights`]; it is a geometric heuristic, not a trained
//!   model, and needs per-user neutral calibration to be accurate.
//! - BVH: no End Site geometry beyond a leaf joint, no scaling units
//!   conversion; rotations are degrees per the BVH convention.

use crate::tier_cost::{FrameCost, Tier};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct MocapConfig {
    pub solver_iterations: usize,
    /// EMA factor for landmark smoothing (1 = no smoothing).
    pub smoothing_alpha: f32,
}

impl MocapConfig {
    pub fn for_tier(tier: Tier) -> Self {
        match tier {
            Tier::Low => Self {
                solver_iterations: 50,
                smoothing_alpha: 0.5,
            },
            Tier::Medium => Self {
                solver_iterations: 150,
                smoothing_alpha: 0.65,
            },
            Tier::High => Self {
                solver_iterations: 300,
                smoothing_alpha: 0.8,
            },
            Tier::Ultra => Self {
                solver_iterations: 600,
                smoothing_alpha: 0.9,
            },
        }
    }
}

// ---------- BVH ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    XPosition,
    YPosition,
    ZPosition,
    XRotation,
    YRotation,
    ZRotation,
}

#[derive(Debug, Clone)]
pub struct BvhJoint {
    pub name: String,
    pub parent: Option<usize>,
    pub offset: [f32; 3],
    pub channels: Vec<Channel>,
    /// Index of this joint's first channel in a motion frame row.
    pub channel_start: usize,
    pub is_end_site: bool,
}

#[derive(Debug, Clone)]
pub struct BvhFile {
    pub joints: Vec<BvhJoint>,
    pub frame_count: usize,
    pub frame_time: f32,
    /// Motion rows, each `total_channels` long.
    pub frames: Vec<Vec<f32>>,
    pub total_channels: usize,
}

pub fn parse_bvh(text: &str) -> Result<BvhFile, String> {
    let mut lines = text.lines().enumerate().peekable();
    let mut joints: Vec<BvhJoint> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut total_channels = 0usize;
    let mut saw_hierarchy = false;
    let mut frame_count: Option<usize> = None;
    let mut frame_time: Option<f32> = None;
    let mut frames: Vec<Vec<f32>> = Vec::new();
    let mut in_motion = false;

    while let Some((lineno, raw)) = lines.next() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if in_motion {
            if let Some(rest) = line.strip_prefix("Frames:") {
                frame_count = Some(
                    rest.trim()
                        .parse()
                        .map_err(|_| format!("line {}: bad Frames count", lineno + 1))?,
                );
                continue;
            }
            if let Some(rest) = line.strip_prefix("Frame Time:") {
                frame_time = Some(
                    rest.trim()
                        .parse()
                        .map_err(|_| format!("line {}: bad Frame Time", lineno + 1))?,
                );
                continue;
            }
            // Motion data row.
            let row: Result<Vec<f32>, _> =
                line.split_whitespace().map(|t| t.parse::<f32>()).collect();
            let row = row.map_err(|_| format!("line {}: bad motion value", lineno + 1))?;
            if row.len() != total_channels {
                return Err(format!(
                    "line {}: motion row has {} values, expected {total_channels}",
                    lineno + 1,
                    row.len()
                ));
            }
            frames.push(row);
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("HIERARCHY") => saw_hierarchy = true,
            Some("ROOT") | Some("JOINT") => {
                let name = parts
                    .next()
                    .ok_or_else(|| format!("line {}: joint without name", lineno + 1))?
                    .to_string();
                joints.push(BvhJoint {
                    name,
                    parent: stack.last().copied(),
                    offset: [0.0; 3],
                    channels: Vec::new(),
                    channel_start: total_channels,
                    is_end_site: false,
                });
                // The opening brace is on the next non-empty line in
                // well-formed BVH; handle both same-line and next-line.
                if !line.contains('{') {
                    expect_brace(&mut lines, lineno)?;
                }
                stack.push(joints.len() - 1);
            }
            Some("End") => {
                // "End Site"
                joints.push(BvhJoint {
                    name: format!(
                        "{}_end",
                        stack
                            .last()
                            .map(|&i| joints[i].name.clone())
                            .unwrap_or_else(|| "root".into())
                    ),
                    parent: stack.last().copied(),
                    offset: [0.0; 3],
                    channels: Vec::new(),
                    channel_start: total_channels,
                    is_end_site: true,
                });
                if !line.contains('{') {
                    expect_brace(&mut lines, lineno)?;
                }
                stack.push(joints.len() - 1);
            }
            Some("OFFSET") => {
                let vals: Vec<f32> = parts
                    .map(|t| t.parse::<f32>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("line {}: bad OFFSET", lineno + 1))?;
                if vals.len() != 3 {
                    return Err(format!("line {}: OFFSET needs 3 values", lineno + 1));
                }
                let joint = stack
                    .last()
                    .ok_or_else(|| format!("line {}: OFFSET outside joint", lineno + 1))?;
                joints[*joint].offset = [vals[0], vals[1], vals[2]];
            }
            Some("CHANNELS") => {
                let count: usize = parts
                    .next()
                    .and_then(|t| t.parse().ok())
                    .ok_or_else(|| format!("line {}: bad CHANNELS count", lineno + 1))?;
                let names: Vec<&str> = parts.collect();
                if names.len() != count {
                    return Err(format!(
                        "line {}: CHANNELS declares {count}, lists {}",
                        lineno + 1,
                        names.len()
                    ));
                }
                let joint = *stack
                    .last()
                    .ok_or_else(|| format!("line {}: CHANNELS outside joint", lineno + 1))?;
                joints[joint].channel_start = total_channels;
                for name in names {
                    let channel = match name {
                        "Xposition" => Channel::XPosition,
                        "Yposition" => Channel::YPosition,
                        "Zposition" => Channel::ZPosition,
                        "Xrotation" => Channel::XRotation,
                        "Yrotation" => Channel::YRotation,
                        "Zrotation" => Channel::ZRotation,
                        other => {
                            return Err(format!("line {}: unknown channel {other}", lineno + 1))
                        }
                    };
                    joints[joint].channels.push(channel);
                    total_channels += 1;
                }
            }
            Some("}") => {
                if stack.pop().is_none() {
                    return Err(format!("line {}: unmatched }}", lineno + 1));
                }
            }
            Some("MOTION") => {
                if !stack.is_empty() {
                    return Err("MOTION before hierarchy closed".into());
                }
                in_motion = true;
            }
            Some(other) => {
                return Err(format!("line {}: unexpected token {other}", lineno + 1));
            }
            None => {}
        }
    }
    if !saw_hierarchy {
        return Err("missing HIERARCHY".into());
    }
    if joints.is_empty() {
        return Err("no joints".into());
    }
    let frame_count = frame_count.ok_or("missing Frames: in MOTION")?;
    let frame_time = frame_time.ok_or("missing Frame Time: in MOTION")?;
    if frames.len() != frame_count {
        return Err(format!(
            "declared {frame_count} frames, found {}",
            frames.len()
        ));
    }
    Ok(BvhFile {
        joints,
        frame_count,
        frame_time,
        frames,
        total_channels,
    })
}

fn expect_brace(
    lines: &mut std::iter::Peekable<std::iter::Enumerate<std::str::Lines>>,
    after_line: usize,
) -> Result<(), String> {
    for (_, raw) in lines.by_ref() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line == "{" {
            return Ok(());
        }
        return Err(format!(
            "expected '{{' after line {}, found {line}",
            after_line + 1
        ));
    }
    Err("unexpected EOF expecting {".into())
}

// Minimal 3x3 rotation for FK.
#[derive(Clone, Copy)]
struct Mat3 {
    m: [[f32; 3]; 3], // rows
}

impl Mat3 {
    fn identity() -> Self {
        Self {
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }
    fn mul(self, o: Mat3) -> Mat3 {
        let mut m = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = (0..3).map(|k| self.m[i][k] * o.m[k][j]).sum();
            }
        }
        Mat3 { m }
    }
    fn apply(self, v: [f32; 3]) -> [f32; 3] {
        [
            self.m[0][0] * v[0] + self.m[0][1] * v[1] + self.m[0][2] * v[2],
            self.m[1][0] * v[0] + self.m[1][1] * v[1] + self.m[1][2] * v[2],
            self.m[2][0] * v[0] + self.m[2][1] * v[1] + self.m[2][2] * v[2],
        ]
    }
    fn rot_x(deg: f32) -> Mat3 {
        let (s, c) = deg.to_radians().sin_cos();
        Self {
            m: [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        }
    }
    fn rot_y(deg: f32) -> Mat3 {
        let (s, c) = deg.to_radians().sin_cos();
        Self {
            m: [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        }
    }
    fn rot_z(deg: f32) -> Mat3 {
        let (s, c) = deg.to_radians().sin_cos();
        Self {
            m: [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        }
    }
}

impl BvhFile {
    /// World positions of every joint for a frame (FK honoring each
    /// joint's declared channel order; rotations in degrees).
    pub fn joint_world_positions(&self, frame: usize) -> Result<Vec<[f32; 3]>, String> {
        let row = self
            .frames
            .get(frame)
            .ok_or_else(|| format!("frame {frame} out of range"))?;
        let mut world_rot: Vec<Mat3> = Vec::with_capacity(self.joints.len());
        let mut world_pos: Vec<[f32; 3]> = Vec::with_capacity(self.joints.len());
        for joint in &self.joints {
            // Local transform from channels, in declared order.
            let mut local_rot = Mat3::identity();
            let mut local_trans = joint.offset;
            for (i, channel) in joint.channels.iter().enumerate() {
                let value = row[joint.channel_start + i];
                match channel {
                    Channel::XPosition => local_trans[0] = value,
                    Channel::YPosition => local_trans[1] = value,
                    Channel::ZPosition => local_trans[2] = value,
                    Channel::XRotation => local_rot = local_rot.mul(Mat3::rot_x(value)),
                    Channel::YRotation => local_rot = local_rot.mul(Mat3::rot_y(value)),
                    Channel::ZRotation => local_rot = local_rot.mul(Mat3::rot_z(value)),
                }
            }
            match joint.parent {
                None => {
                    world_rot.push(local_rot);
                    world_pos.push(local_trans);
                }
                Some(parent) => {
                    let rotated = world_rot[parent].apply(local_trans);
                    let p = world_pos[parent];
                    world_pos.push([p[0] + rotated[0], p[1] + rotated[1], p[2] + rotated[2]]);
                    world_rot.push(world_rot[parent].mul(local_rot));
                }
            }
        }
        Ok(world_pos)
    }

    pub fn joint_index(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }
}

// ---------- blendshape solve ----------

/// Solve `min ||B w - d||^2` subject to `0 <= w <= 1`, where `basis`
/// is row-major [landmark_dims x shapes] (displacement per unit weight)
/// and `target` is the observed displacement. Projected gradient with
/// Nesterov momentum; step size from a power-iteration estimate of the
/// largest eigenvalue of B^T B.
pub fn solve_blendshapes(
    basis: &[Vec<f32>],
    target: &[f32],
    config: &MocapConfig,
    cost: &mut FrameCost,
) -> Result<(Vec<f32>, f32), String> {
    if basis.is_empty() {
        return Err("empty basis".into());
    }
    let dims = basis.len();
    let shapes = basis[0].len();
    if shapes == 0 {
        return Err("basis has zero shapes".into());
    }
    if target.len() != dims {
        return Err(format!(
            "target has {} dims, basis has {dims}",
            target.len()
        ));
    }
    if basis.iter().any(|row| row.len() != shapes) {
        return Err("ragged basis".into());
    }
    // Lipschitz constant L = largest eigenvalue of B^T B (power iteration).
    let mut v = vec![1.0f32 / (shapes as f32).sqrt(); shapes];
    let mut l = 1.0f32;
    for _ in 0..30 {
        let bv = mat_vec(basis, &v);
        let btbv = mat_t_vec(basis, &bv);
        l = btbv.iter().map(|x| x * x).sum::<f32>().sqrt();
        if l < 1e-9 {
            break;
        }
        v = btbv.iter().map(|x| x / l).collect();
    }
    let step = if l > 1e-9 { 1.0 / l } else { 1.0 };

    let mut w = vec![0.0f32; shapes];
    let mut y = w.clone();
    let mut t = 1.0f32;
    for _ in 0..config.solver_iterations {
        let residual: Vec<f32> = mat_vec(basis, &y)
            .iter()
            .zip(target)
            .map(|(p, d)| p - d)
            .collect();
        let grad = mat_t_vec(basis, &residual);
        let w_new: Vec<f32> = y
            .iter()
            .zip(&grad)
            .map(|(yi, g)| (yi - step * g).clamp(0.0, 1.0))
            .collect();
        let t_new = (1.0 + (1.0 + 4.0 * t * t).sqrt()) / 2.0;
        let momentum = (t - 1.0) / t_new;
        y = w_new
            .iter()
            .zip(&w)
            .map(|(wn, wo)| wn + momentum * (wn - wo))
            .collect();
        // Keep the extrapolated point in bounds too (projection stability).
        for yi in &mut y {
            *yi = yi.clamp(0.0, 1.0);
        }
        w = w_new;
        t = t_new;
        cost.add_ops((dims * shapes * 2) as u64);
    }
    let residual: Vec<f32> = mat_vec(basis, &w)
        .iter()
        .zip(target)
        .map(|(p, d)| p - d)
        .collect();
    let rmse = (residual.iter().map(|r| r * r).sum::<f32>() / dims as f32).sqrt();
    cost.add_items(shapes as u64);
    Ok((w, rmse))
}

fn mat_vec(basis: &[Vec<f32>], w: &[f32]) -> Vec<f32> {
    basis
        .iter()
        .map(|row| row.iter().zip(w).map(|(b, wi)| b * wi).sum())
        .collect()
}
fn mat_t_vec(basis: &[Vec<f32>], r: &[f32]) -> Vec<f32> {
    let shapes = basis[0].len();
    let mut out = vec![0.0f32; shapes];
    for (row, &ri) in basis.iter().zip(r) {
        for (j, &b) in row.iter().enumerate() {
            out[j] += b * ri;
        }
    }
    out
}

// ---------- semantic landmarks ----------

pub type Landmarks = HashMap<String, [f32; 2]>;

fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Geometric blendshape weights from named 2D landmarks, normalized by
/// inter-ocular distance and calibrated against a neutral capture.
///
/// Expected landmarks: `eye_l`, `eye_r`, `eye_l_top`, `eye_l_bottom`,
/// `eye_r_top`, `eye_r_bottom`, `brow_l`, `brow_r`, `mouth_l`,
/// `mouth_r`, `mouth_top`, `mouth_bottom`, `jaw`, `nose`.
/// Missing landmarks simply omit the affected weights (reported in the
/// returned map's absence, never invented).
///
/// Output weights (0..=1): `jawOpen`, `mouthSmile`, `mouthFrown`-ish via
/// corner drop is folded into smile sign loss — only non-negative
/// weights are emitted: `jawOpen`, `mouthSmile`, `eyeBlinkLeft`,
/// `eyeBlinkRight`, `browRaise`.
pub fn semantic_weights(
    landmarks: &Landmarks,
    neutral: &Landmarks,
    cost: &mut FrameCost,
) -> HashMap<String, f32> {
    let mut out = HashMap::new();
    let get = |m: &Landmarks, name: &str| m.get(name).copied();
    let (Some(eye_l), Some(eye_r)) = (get(landmarks, "eye_l"), get(landmarks, "eye_r")) else {
        return out;
    };
    let iod = dist(eye_l, eye_r).max(1e-6);
    let neutral_iod = match (get(neutral, "eye_l"), get(neutral, "eye_r")) {
        (Some(a), Some(b)) => dist(a, b).max(1e-6),
        _ => iod,
    };
    // All measures are ratios to IOD, compared against neutral ratio.
    let ratio = |m: &Landmarks, a: &str, b: &str, scale: f32| -> Option<f32> {
        Some(dist(get(m, a)?, get(m, b)?) / scale)
    };
    let delta_weight = |cur: Option<f32>, base: Option<f32>, gain: f32| -> Option<f32> {
        Some(((cur? - base?) * gain).clamp(0.0, 1.0))
    };

    if let Some(w) = delta_weight(
        ratio(landmarks, "mouth_top", "mouth_bottom", iod),
        ratio(neutral, "mouth_top", "mouth_bottom", neutral_iod),
        3.0,
    ) {
        out.insert("jawOpen".to_string(), w);
    }
    // Smile: mouth corners widen + rise relative to mouth center.
    if let (Some(ml), Some(mr), Some(nml), Some(nmr)) = (
        get(landmarks, "mouth_l"),
        get(landmarks, "mouth_r"),
        get(neutral, "mouth_l"),
        get(neutral, "mouth_r"),
    ) {
        let width_delta = dist(ml, mr) / iod - dist(nml, nmr) / neutral_iod;
        out.insert(
            "mouthSmile".to_string(),
            (width_delta * 2.5).clamp(0.0, 1.0),
        );
    }
    // Blink: eye openness shrinks vs neutral.
    for (name, top, bottom) in [
        ("eyeBlinkLeft", "eye_l_top", "eye_l_bottom"),
        ("eyeBlinkRight", "eye_r_top", "eye_r_bottom"),
    ] {
        if let (Some(cur), Some(base)) = (
            ratio(landmarks, top, bottom, iod),
            ratio(neutral, top, bottom, neutral_iod),
        ) {
            if base > 1e-6 {
                out.insert(name.to_string(), (1.0 - cur / base).clamp(0.0, 1.0));
            }
        }
    }
    // Brow raise: brow-to-eye distance grows vs neutral.
    if let (Some(cur_l), Some(base_l), Some(cur_r), Some(base_r)) = (
        ratio(landmarks, "brow_l", "eye_l", iod),
        ratio(neutral, "brow_l", "eye_l", neutral_iod),
        ratio(landmarks, "brow_r", "eye_r", iod),
        ratio(neutral, "brow_r", "eye_r", neutral_iod),
    ) {
        let delta = ((cur_l - base_l) + (cur_r - base_r)) / 2.0;
        out.insert("browRaise".to_string(), (delta * 4.0).clamp(0.0, 1.0));
    }
    cost.add_items(out.len() as u64);
    cost.add_ops(64);
    out
}

/// Exponential moving average smoother for landmark streams.
pub struct LandmarkSmoother {
    alpha: f32,
    state: Option<Landmarks>,
}

impl LandmarkSmoother {
    pub fn new(config: &MocapConfig) -> Self {
        Self {
            alpha: config.smoothing_alpha.clamp(0.01, 1.0),
            state: None,
        }
    }
    pub fn update(&mut self, landmarks: &Landmarks) -> Landmarks {
        match &mut self.state {
            None => {
                self.state = Some(landmarks.clone());
                landmarks.clone()
            }
            Some(state) => {
                for (name, pos) in landmarks {
                    let entry = state.entry(name.clone()).or_insert(*pos);
                    entry[0] += self.alpha * (pos[0] - entry[0]);
                    entry[1] += self.alpha * (pos[1] - entry[1]);
                }
                state.clone()
            }
        }
    }
    pub fn reset(&mut self) {
        self.state = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_BVH: &str = "\
HIERARCHY
ROOT Hips
{
    OFFSET 0 100 0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
    JOINT Spine
    {
        OFFSET 0 10 0
        CHANNELS 3 Zrotation Yrotation Xrotation
        JOINT Head
        {
            OFFSET 0 20 0
            CHANNELS 3 Zrotation Yrotation Xrotation
            End Site
            {
                OFFSET 0 15 0
            }
        }
    }
    JOINT LeftLeg
    {
        OFFSET 10 -5 0
        CHANNELS 3 Zrotation Yrotation Xrotation
        End Site
        {
            OFFSET 0 -40 0
        }
    }
}
MOTION
Frames: 2
Frame Time: 0.0333333
0 100 0 0 0 0 0 0 0 0 0 0 0 0 0
10 100 0 0 0 90 0 0 0 0 0 0 0 0 0
";

    #[test]
    fn bvh_parses_hierarchy_and_motion() {
        let bvh = parse_bvh(SAMPLE_BVH).unwrap();
        assert_eq!(bvh.joints.len(), 6); // Hips Spine Head Head_end LeftLeg LeftLeg_end
        assert_eq!(bvh.frame_count, 2);
        assert_eq!(bvh.total_channels, 15);
        assert!((bvh.frame_time - 0.0333333).abs() < 1e-6);
        assert_eq!(bvh.joint_index("Head"), Some(2));
        assert!(bvh.joints[3].is_end_site);
        assert_eq!(bvh.joints[1].parent, Some(0));
    }

    #[test]
    fn bvh_fk_identity_frame() {
        let bvh = parse_bvh(SAMPLE_BVH).unwrap();
        let pos = bvh.joint_world_positions(0).unwrap();
        // Hips at (0,100,0), Spine +10y, Head +20y, end +15y.
        assert_eq!(pos[0], [0.0, 100.0, 0.0]);
        assert_eq!(pos[2], [0.0, 130.0, 0.0]);
        assert_eq!(pos[3], [0.0, 145.0, 0.0]);
        assert_eq!(pos[4], [10.0, 95.0, 0.0]);
    }

    #[test]
    fn bvh_fk_root_rotation_moves_children() {
        // Frame 1: hips moved to x=10, Xrotation 90deg (last channel in
        // declared order Z,Y,X). Spine offset (0,10,0) rotated about X
        // by 90deg -> (0,0,10).
        let bvh = parse_bvh(SAMPLE_BVH).unwrap();
        let pos = bvh.joint_world_positions(1).unwrap();
        assert_eq!(pos[0], [10.0, 100.0, 0.0]);
        let spine = pos[1];
        assert!((spine[0] - 10.0).abs() < 1e-4, "{spine:?}");
        assert!((spine[1] - 100.0).abs() < 1e-4, "{spine:?}");
        assert!((spine[2] - 10.0).abs() < 1e-4, "{spine:?}");
    }

    #[test]
    fn bvh_rejects_malformed() {
        assert!(parse_bvh("not a bvh").is_err());
        let bad_row = SAMPLE_BVH.replace("0 100 0 0 0 0 0 0 0 0 0 0 0 0 0", "0 100 0");
        assert!(parse_bvh(&bad_row).is_err());
        let bad_channel = SAMPLE_BVH.replace("Zrotation", "Wrotation");
        assert!(parse_bvh(&bad_channel).is_err());
    }

    #[test]
    fn solver_recovers_known_weights() {
        // 6 landmark dims, 3 shapes with distinct patterns.
        let basis = vec![
            vec![1.0, 0.0, 0.2],
            vec![0.0, 1.0, 0.1],
            vec![0.5, 0.0, 1.0],
            vec![0.0, 0.5, 0.0],
            vec![0.2, 0.2, 0.0],
            vec![0.0, 0.0, 0.5],
        ];
        let truth = [0.7, 0.3, 0.9];
        let target: Vec<f32> = basis
            .iter()
            .map(|row| row.iter().zip(&truth).map(|(b, w)| b * w).sum())
            .collect();
        let config = MocapConfig::for_tier(Tier::High);
        let mut cost = FrameCost::new();
        let (w, rmse) = solve_blendshapes(&basis, &target, &config, &mut cost).unwrap();
        for (got, want) in w.iter().zip(&truth) {
            assert!((got - want).abs() < 0.02, "got {w:?} want {truth:?}");
        }
        assert!(rmse < 0.01);
    }

    #[test]
    fn solver_respects_bounds() {
        // Target beyond weight 1 and negative direction.
        let basis = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let config = MocapConfig::for_tier(Tier::Medium);
        let mut cost = FrameCost::new();
        let (w, _) = solve_blendshapes(&basis, &[5.0, -3.0], &config, &mut cost).unwrap();
        assert!((w[0] - 1.0).abs() < 0.01);
        assert!(w[1].abs() < 0.01);
        assert!(solve_blendshapes(&basis, &[1.0], &config, &mut cost).is_err());
    }

    fn neutral_landmarks() -> Landmarks {
        let mut m = Landmarks::new();
        m.insert("eye_l".into(), [40.0, 50.0]);
        m.insert("eye_r".into(), [60.0, 50.0]);
        m.insert("eye_l_top".into(), [40.0, 47.0]);
        m.insert("eye_l_bottom".into(), [40.0, 53.0]);
        m.insert("eye_r_top".into(), [60.0, 47.0]);
        m.insert("eye_r_bottom".into(), [60.0, 53.0]);
        m.insert("brow_l".into(), [40.0, 40.0]);
        m.insert("brow_r".into(), [60.0, 40.0]);
        m.insert("mouth_l".into(), [42.0, 75.0]);
        m.insert("mouth_r".into(), [58.0, 75.0]);
        m.insert("mouth_top".into(), [50.0, 74.0]);
        m.insert("mouth_bottom".into(), [50.0, 76.0]);
        m
    }

    #[test]
    fn semantic_neutral_gives_zero_weights() {
        let neutral = neutral_landmarks();
        let mut cost = FrameCost::new();
        let w = semantic_weights(&neutral, &neutral, &mut cost);
        assert!(w.values().all(|v| *v < 0.01), "{w:?}");
    }

    #[test]
    fn semantic_detects_jaw_open_blink_brow_smile() {
        let neutral = neutral_landmarks();
        let mut face = neutral.clone();
        face.insert("mouth_bottom".into(), [50.0, 84.0]); // jaw open
        face.insert("eye_l_top".into(), [40.0, 49.5]); // left blink
        face.insert("eye_l_bottom".into(), [40.0, 50.5]);
        face.insert("brow_l".into(), [40.0, 36.0]); // brows raise
        face.insert("brow_r".into(), [60.0, 36.0]);
        face.insert("mouth_l".into(), [38.0, 73.0]); // smile widen
        face.insert("mouth_r".into(), [62.0, 73.0]);
        let mut cost = FrameCost::new();
        let w = semantic_weights(&face, &neutral, &mut cost);
        assert!(w["jawOpen"] > 0.5, "{w:?}");
        assert!(w["eyeBlinkLeft"] > 0.7, "{w:?}");
        assert!(w["eyeBlinkRight"] < 0.1, "{w:?}");
        assert!(w["browRaise"] > 0.3, "{w:?}");
        assert!(w["mouthSmile"] > 0.3, "{w:?}");
    }

    #[test]
    fn semantic_missing_landmarks_omit_weights() {
        let neutral = neutral_landmarks();
        let mut cost = FrameCost::new();
        let w = semantic_weights(&Landmarks::new(), &neutral, &mut cost);
        assert!(w.is_empty());
    }

    #[test]
    fn smoother_damps_jitter() {
        let config = MocapConfig {
            solver_iterations: 10,
            smoothing_alpha: 0.5,
        };
        let mut smoother = LandmarkSmoother::new(&config);
        let mut a = Landmarks::new();
        a.insert("nose".into(), [0.0, 0.0]);
        smoother.update(&a);
        let mut b = Landmarks::new();
        b.insert("nose".into(), [10.0, 0.0]);
        let out = smoother.update(&b);
        assert_eq!(out["nose"], [5.0, 0.0]);
        let out = smoother.update(&b);
        assert_eq!(out["nose"], [7.5, 0.0]);
    }
}
