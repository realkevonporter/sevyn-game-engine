//! Motion matching + animation retargeting.
//!
//! Real pieces: weighted feature vectors with per-dimension normalization,
//! an exact brute-force search, an exact KD-tree search (branch-and-bound,
//! must agree with brute force), continuity/tag-aware query scoring with a
//! per-group cost breakdown, and skeleton retargeting (bone mapping with
//! aliases, rest-pose delta quaternions, root/limb scaling).
//!
//! Tier knobs: [`SearchConfig::for_tier`] — Low uses brute force over a
//! strided subset, Medium/High use the KD-tree, Ultra widens the candidate
//! re-rank pool.
//!
//! Honest limits:
//! - Feature layout is fixed by the caller; there is no learned embedding.
//! - KD-tree is exact, so worst case still visits every node (high-dim
//!   features degrade toward brute force). It is rebuilt from scratch;
//!   no incremental insert/delete.
//! - Retargeting copies local rotations through a rest-pose delta. It does
//!   not do IK foot locking, contact cleanup, or twist-bone distribution.
//! - No inertialization/blending of the chosen pose into the current pose;
//!   the engine's existing blend path owns that.

use crate::tier_cost::{FrameCost, Tier};
use std::collections::HashMap;

// Engine math: Vec3 is crate::math3::Vec3 (deduped at integration;
// the authoring crate carried a local copy). Quat stays here: the
// engine has quaternion helpers in anim.rs but no Quat type.
pub use crate::math3::Vec3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const IDENTITY: Quat = Quat {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };
    pub fn from_axis_angle(axis: Vec3, radians: f32) -> Quat {
        let len = axis.length();
        if len < 1e-8 {
            return Quat::IDENTITY;
        }
        let s = (radians * 0.5).sin() / len;
        Quat {
            x: axis.x * s,
            y: axis.y * s,
            z: axis.z * s,
            w: (radians * 0.5).cos(),
        }
        .normalized()
    }
    pub fn normalized(self) -> Quat {
        let n = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if n < 1e-8 {
            return Quat::IDENTITY;
        }
        Quat {
            x: self.x / n,
            y: self.y / n,
            z: self.z / n,
            w: self.w / n,
        }
    }
    /// Hamilton product: apply `o` first, then `self`.
    pub fn mul(self, o: Quat) -> Quat {
        Quat {
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        }
        .normalized()
    }
    pub fn conjugate(self) -> Quat {
        Quat {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }
    pub fn inverse(self) -> Quat {
        self.conjugate().normalized()
    }
    pub fn rotate(self, v: Vec3) -> Vec3 {
        // v' = q * v * q^-1, expanded.
        let qv = Vec3::new(self.x, self.y, self.z);
        let uv = Vec3::new(
            qv.y * v.z - qv.z * v.y,
            qv.z * v.x - qv.x * v.z,
            qv.x * v.y - qv.y * v.x,
        );
        let uuv = Vec3::new(
            qv.y * uv.z - qv.z * uv.y,
            qv.z * uv.x - qv.x * uv.z,
            qv.x * uv.y - qv.y * uv.x,
        );
        v + uv * (2.0 * self.w) + uuv * 2.0
    }
    /// Smallest angle between two rotations, radians in [0, pi].
    pub fn angle_to(self, o: Quat) -> f32 {
        let d = (self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w)
            .abs()
            .clamp(0.0, 1.0);
        2.0 * d.acos()
    }
}

// ---------- feature vectors & pose database ----------

/// Feature groups, for weighted scoring + cost breakdown. The caller lays
/// out the vector as: trajectory positions, trajectory velocities,
/// foot positions, foot velocities, pose velocities (any counts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeatureGroup {
    TrajectoryPos,
    TrajectoryVel,
    FootPos,
    FootVel,
    PoseVel,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FeatureLayout {
    /// (group, dimension count) in vector order.
    pub groups: Vec<(FeatureGroup, usize)>,
}

impl FeatureLayout {
    pub fn dims(&self) -> usize {
        self.groups.iter().map(|(_, n)| *n).sum()
    }
    fn group_ranges(&self) -> Vec<(FeatureGroup, std::ops::Range<usize>)> {
        let mut out = Vec::new();
        let mut start = 0;
        for (g, n) in &self.groups {
            out.push((*g, start..start + n));
            start += n;
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct PoseEntry {
    pub clip_id: u32,
    pub frame: u32,
    pub feature: Vec<f32>,
    /// Bitmask of tags (e.g. locomotion, crouch, in-air). Query requires
    /// `(entry.tags & required) == required` and `(entry.tags & forbidden) == 0`.
    pub tags: u64,
    pub root_velocity: Vec3,
}

#[derive(Debug, Clone)]
pub struct PoseDatabase {
    pub layout: FeatureLayout,
    pub entries: Vec<PoseEntry>,
    mean: Vec<f32>,
    inv_std: Vec<f32>,
}

impl PoseDatabase {
    /// Builds the DB and computes per-dimension normalization stats.
    /// Entries with a wrong feature length are rejected (count returned
    /// via `Err` listing the first bad index).
    pub fn build(layout: FeatureLayout, entries: Vec<PoseEntry>) -> Result<Self, String> {
        let dims = layout.dims();
        if dims == 0 {
            return Err("feature layout has zero dimensions".into());
        }
        for (i, e) in entries.iter().enumerate() {
            if e.feature.len() != dims {
                return Err(format!(
                    "entry {i} has {} dims, layout expects {dims}",
                    e.feature.len()
                ));
            }
            if e.feature.iter().any(|v| !v.is_finite()) {
                return Err(format!("entry {i} has non-finite feature values"));
            }
        }
        let n = entries.len().max(1) as f32;
        let mut mean = vec![0.0f32; dims];
        for e in &entries {
            for (m, v) in mean.iter_mut().zip(&e.feature) {
                *m += v / n;
            }
        }
        let mut var = vec![0.0f32; dims];
        for e in &entries {
            for (i, v) in e.feature.iter().enumerate() {
                let d = v - mean[i];
                var[i] += d * d / n;
            }
        }
        // Floor the std so constant dimensions don't explode.
        let inv_std: Vec<f32> = var.iter().map(|v| 1.0 / v.sqrt().max(1e-4)).collect();
        Ok(Self {
            layout,
            entries,
            mean,
            inv_std,
        })
    }

    pub fn normalize(&self, feature: &[f32]) -> Vec<f32> {
        feature
            .iter()
            .enumerate()
            .map(|(i, v)| (v - self.mean[i]) * self.inv_std[i])
            .collect()
    }

    fn normalized_entries(&self) -> Vec<Vec<f32>> {
        self.entries
            .iter()
            .map(|e| self.normalize(&e.feature))
            .collect()
    }
}

// ---------- search ----------

#[derive(Debug, Clone, Copy)]
pub struct GroupWeights {
    pub trajectory_pos: f32,
    pub trajectory_vel: f32,
    pub foot_pos: f32,
    pub foot_vel: f32,
    pub pose_vel: f32,
}

impl Default for GroupWeights {
    fn default() -> Self {
        Self {
            trajectory_pos: 1.0,
            trajectory_vel: 1.0,
            foot_pos: 0.75,
            foot_vel: 0.5,
            pose_vel: 0.5,
        }
    }
}

impl GroupWeights {
    fn of(&self, g: FeatureGroup) -> f32 {
        match g {
            FeatureGroup::TrajectoryPos => self.trajectory_pos,
            FeatureGroup::TrajectoryVel => self.trajectory_vel,
            FeatureGroup::FootPos => self.foot_pos,
            FeatureGroup::FootVel => self.foot_vel,
            FeatureGroup::PoseVel => self.pose_vel,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMethod {
    BruteForce,
    KdTree,
}

#[derive(Debug, Clone, Copy)]
pub struct SearchConfig {
    pub method: SearchMethod,
    /// Brute-force stride (Low tier samples every Nth pose).
    pub stride: usize,
    /// Candidates kept for continuity re-ranking.
    pub rerank_pool: usize,
    /// Bonus subtracted from cost for the natural next frame of the
    /// currently playing clip (prevents jittery switching).
    pub continuity_bonus: f32,
    /// Penalty added when switching clips at all.
    pub switch_penalty: f32,
}

impl SearchConfig {
    pub fn for_tier(tier: Tier) -> Self {
        match tier {
            Tier::Low => Self {
                method: SearchMethod::BruteForce,
                stride: 4,
                rerank_pool: 4,
                continuity_bonus: 0.05,
                switch_penalty: 0.02,
            },
            Tier::Medium => Self {
                method: SearchMethod::KdTree,
                stride: 1,
                rerank_pool: 8,
                continuity_bonus: 0.05,
                switch_penalty: 0.02,
            },
            Tier::High => Self {
                method: SearchMethod::KdTree,
                stride: 1,
                rerank_pool: 16,
                continuity_bonus: 0.05,
                switch_penalty: 0.02,
            },
            Tier::Ultra => Self {
                method: SearchMethod::KdTree,
                stride: 1,
                rerank_pool: 32,
                continuity_bonus: 0.05,
                switch_penalty: 0.02,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct Query {
    pub feature: Vec<f32>,
    pub required_tags: u64,
    pub forbidden_tags: u64,
    /// Currently playing (clip, frame), for continuity scoring.
    pub current: Option<(u32, u32)>,
}

#[derive(Debug, Clone)]
pub struct MatchResult {
    pub entry_index: usize,
    pub clip_id: u32,
    pub frame: u32,
    /// Final cost after continuity/switch adjustments.
    pub cost: f32,
    /// Raw weighted feature distance (before adjustments).
    pub feature_cost: f32,
    /// Per-group contribution to `feature_cost`.
    pub group_costs: Vec<(FeatureGroup, f32)>,
}

/// Weighted squared distance in normalized space, with group breakdown.
fn weighted_cost(
    layout: &FeatureLayout,
    weights: &GroupWeights,
    a_norm: &[f32],
    b_norm: &[f32],
    cost: &mut FrameCost,
) -> (f32, Vec<(FeatureGroup, f32)>) {
    let mut total = 0.0f32;
    let mut groups = Vec::new();
    for (g, range) in layout.group_ranges() {
        let w = weights.of(g);
        let mut sum = 0.0f32;
        let range_len = range.end - range.start;
        for i in range {
            let d = a_norm[i] - b_norm[i];
            sum += d * d;
        }
        cost.add_ops(range_len as u64 * 2);
        let weighted = w * sum;
        total += weighted;
        groups.push((g, weighted));
    }
    (total, groups)
}

fn passes_tags(entry: &PoseEntry, q: &Query) -> bool {
    (entry.tags & q.required_tags) == q.required_tags && (entry.tags & q.forbidden_tags) == 0
}

/// Exact brute-force search. Returns up to `pool` best candidates
/// (feature cost only), ascending.
pub fn search_bruteforce(
    db: &PoseDatabase,
    query: &Query,
    weights: &GroupWeights,
    stride: usize,
    pool: usize,
    cost: &mut FrameCost,
) -> Vec<(usize, f32)> {
    let q = db.normalize(&query.feature);
    let stride = stride.max(1);
    let mut best: Vec<(usize, f32)> = Vec::new();
    for (i, entry) in db.entries.iter().enumerate().step_by(stride) {
        if !passes_tags(entry, query) {
            continue;
        }
        let e = db.normalize(&entry.feature);
        let (c, _) = weighted_cost(&db.layout, weights, &q, &e, cost);
        cost.add_items(1);
        best.push((i, c));
    }
    best.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    best.truncate(pool.max(1));
    best
}

// KD-tree over normalized, weight-scaled features. Scaling each dimension
// by sqrt(group weight) makes plain Euclidean distance in tree space equal
// to the weighted cost, so branch-and-bound stays exact.
struct KdNode {
    entry_index: usize,
    point: Vec<f32>,
    split_dim: usize,
    left: Option<Box<KdNode>>,
    right: Option<Box<KdNode>>,
}

pub struct KdTree {
    root: Option<Box<KdNode>>,
    dims: usize,
    /// Per-dimension scale applied before indexing/querying.
    dim_scale: Vec<f32>,
    pub len: usize,
}

impl KdTree {
    pub fn build(db: &PoseDatabase, weights: &GroupWeights) -> KdTree {
        let dims = db.layout.dims();
        let mut dim_scale = vec![1.0f32; dims];
        for (g, range) in db.layout.group_ranges() {
            let s = weights.of(g).max(0.0).sqrt();
            for i in range {
                dim_scale[i] = s;
            }
        }
        let normalized = db.normalized_entries();
        let mut points: Vec<(usize, Vec<f32>)> = normalized
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                let scaled: Vec<f32> = p.iter().zip(&dim_scale).map(|(v, s)| v * s).collect();
                (i, scaled)
            })
            .collect();
        let len = points.len();
        let root = Self::build_rec(&mut points, 0, dims);
        KdTree {
            root,
            dims,
            dim_scale,
            len,
        }
    }

    fn build_rec(
        points: &mut [(usize, Vec<f32>)],
        depth: usize,
        dims: usize,
    ) -> Option<Box<KdNode>> {
        if points.is_empty() {
            return None;
        }
        // Split on the dimension with the widest spread (better pruning
        // than depth-cycling when groups have very different scales).
        let mut split_dim = depth % dims;
        let mut best_spread = -1.0f32;
        for d in 0..dims {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for (_, p) in points.iter() {
                lo = lo.min(p[d]);
                hi = hi.max(p[d]);
            }
            if hi - lo > best_spread {
                best_spread = hi - lo;
                split_dim = d;
            }
        }
        points.sort_by(|a, b| {
            a.1[split_dim]
                .partial_cmp(&b.1[split_dim])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mid = points.len() / 2;
        let (left, rest) = points.split_at_mut(mid);
        let (node_slice, right) = rest.split_at_mut(1);
        let (entry_index, point) = node_slice[0].clone();
        Some(Box::new(KdNode {
            entry_index,
            point,
            split_dim,
            left: Self::build_rec(left, depth + 1, dims),
            right: Self::build_rec(right, depth + 1, dims),
        }))
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Exact k-nearest search. Tag filtering is applied during traversal;
    /// pruning uses only distance, so filtering never breaks exactness
    /// (a filtered-out node still bounds its subtree correctly).
    pub fn knn(
        &self,
        db: &PoseDatabase,
        query: &Query,
        k: usize,
        cost: &mut FrameCost,
    ) -> Vec<(usize, f32)> {
        let q_norm = db.normalize(&query.feature);
        let q: Vec<f32> = q_norm
            .iter()
            .zip(&self.dim_scale)
            .map(|(v, s)| v * s)
            .collect();
        let mut best: Vec<(usize, f32)> = Vec::new();
        if let Some(root) = &self.root {
            Self::knn_rec(root, db, query, &q, k.max(1), &mut best, cost);
        }
        best.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        best
    }

    fn knn_rec(
        node: &KdNode,
        db: &PoseDatabase,
        query: &Query,
        q: &[f32],
        k: usize,
        best: &mut Vec<(usize, f32)>,
        cost: &mut FrameCost,
    ) {
        cost.add_items(1);
        let dist2: f32 = node
            .point
            .iter()
            .zip(q)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        cost.add_ops(node.point.len() as u64 * 2);
        if passes_tags(&db.entries[node.entry_index], query) {
            best.push((node.entry_index, dist2));
            best.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            best.truncate(k);
        }
        let diff = q[node.split_dim] - node.point[node.split_dim];
        let (near, far) = if diff < 0.0 {
            (&node.left, &node.right)
        } else {
            (&node.right, &node.left)
        };
        if let Some(n) = near {
            Self::knn_rec(n, db, query, q, k, best, cost);
        }
        // Explore far side only if the splitting plane is within the
        // current k-th best distance (or we don't have k yet).
        let worst = if best.len() >= k {
            best.last().map(|(_, c)| *c).unwrap_or(f32::INFINITY)
        } else {
            f32::INFINITY
        };
        if diff * diff < worst {
            if let Some(f) = far {
                Self::knn_rec(f, db, query, q, k, best, cost);
            }
        }
    }
}

/// Full query: candidate search + continuity re-ranking.
pub fn query(
    db: &PoseDatabase,
    tree: Option<&KdTree>,
    query: &Query,
    weights: &GroupWeights,
    config: &SearchConfig,
    cost: &mut FrameCost,
) -> Option<MatchResult> {
    if query.feature.len() != db.layout.dims() || db.entries.is_empty() {
        return None;
    }
    let candidates = match (config.method, tree) {
        (SearchMethod::KdTree, Some(t)) => t.knn(db, query, config.rerank_pool, cost),
        _ => search_bruteforce(db, query, weights, config.stride, config.rerank_pool, cost),
    };
    let q_norm = db.normalize(&query.feature);
    let mut best: Option<MatchResult> = None;
    for (idx, feature_cost) in candidates {
        let entry = &db.entries[idx];
        let mut adjusted = feature_cost;
        if let Some((cur_clip, cur_frame)) = query.current {
            if entry.clip_id == cur_clip && entry.frame == cur_frame + 1 {
                adjusted -= config.continuity_bonus;
            } else if entry.clip_id != cur_clip {
                adjusted += config.switch_penalty;
            }
        }
        let e_norm = db.normalize(&entry.feature);
        let (_, group_costs) = weighted_cost(&db.layout, weights, &q_norm, &e_norm, cost);
        let result = MatchResult {
            entry_index: idx,
            clip_id: entry.clip_id,
            frame: entry.frame,
            cost: adjusted,
            feature_cost,
            group_costs,
        };
        if best.as_ref().map(|b| adjusted < b.cost).unwrap_or(true) {
            best = Some(result);
        }
    }
    best
}

// ---------- retargeting ----------

#[derive(Debug, Clone)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_local_translation: Vec3,
    pub rest_local_rotation: Quat,
}

#[derive(Debug, Clone)]
pub struct Skeleton {
    pub bones: Vec<Bone>,
}

impl Skeleton {
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }
    /// Approximate character height: max root-to-leaf chain length.
    pub fn height(&self) -> f32 {
        let mut best = 0.0f32;
        for i in 0..self.bones.len() {
            let mut len = 0.0;
            let mut cur = Some(i);
            while let Some(c) = cur {
                len += self.bones[c].rest_local_translation.length();
                cur = self.bones[c].parent;
            }
            best = best.max(len);
        }
        best
    }
    /// World rest rotation of a bone (parents must precede children).
    pub fn rest_world_rotation(&self, bone: usize) -> Quat {
        let mut chain = Vec::new();
        let mut cur = Some(bone);
        while let Some(c) = cur {
            chain.push(c);
            cur = self.bones[c].parent;
        }
        let mut q = Quat::IDENTITY;
        for &c in chain.iter().rev() {
            q = q.mul(self.bones[c].rest_local_rotation);
        }
        q
    }
}

#[derive(Debug, Clone, Default)]
pub struct BoneMapping {
    /// target bone name -> source bone name
    pub target_to_source: HashMap<String, String>,
}

impl BoneMapping {
    /// Identity mapping for same-named bones, plus common alias pairs
    /// (Mixamo-style prefixes stripped, Left/Right and L/R variants).
    pub fn auto(source: &Skeleton, target: &Skeleton) -> BoneMapping {
        let mut map = HashMap::new();
        let canon = |name: &str| -> String {
            let mut s = name.to_lowercase();
            for prefix in ["mixamorig:", "mixamorig_", "armature|", "bip001_"] {
                if let Some(rest) = s.strip_prefix(prefix) {
                    s = rest.to_string();
                }
            }
            s.replace(['_', ' ', '-'], "")
                .replace("left", "l")
                .replace("right", "r")
        };
        let mut source_by_canon: HashMap<String, String> = HashMap::new();
        for b in &source.bones {
            source_by_canon
                .entry(canon(&b.name))
                .or_insert_with(|| b.name.clone());
        }
        for b in &target.bones {
            if source.index_of(&b.name).is_some() {
                map.insert(b.name.clone(), b.name.clone());
            } else if let Some(src) = source_by_canon.get(&canon(&b.name)) {
                map.insert(b.name.clone(), src.clone());
            }
        }
        BoneMapping {
            target_to_source: map,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Pose {
    /// Local rotation per bone.
    pub rotations: Vec<Quat>,
    pub root_translation: Vec3,
}

#[derive(Debug, Clone)]
pub struct RetargetReport {
    pub pose: Pose,
    pub mapped_bones: usize,
    pub unmapped_target_bones: Vec<String>,
    pub scale: f32,
}

/// Retarget a source pose onto the target skeleton.
///
/// Rotation transfer uses the rest-pose delta method:
/// `target_local = target_rest_local * (source_rest_local^-1 * source_local)`
/// applied in local space, which preserves the *change* from rest rather
/// than absolute orientation — correct when both skeletons share bone
/// axis conventions after the rest pose. Root translation scales by the
/// height ratio. Unmapped target bones keep their rest rotation.
pub fn retarget(
    source: &Skeleton,
    target: &Skeleton,
    mapping: &BoneMapping,
    source_pose: &Pose,
    cost: &mut FrameCost,
) -> RetargetReport {
    let src_h = source.height();
    let tgt_h = target.height();
    let scale = if src_h > 1e-6 { tgt_h / src_h } else { 1.0 };
    let mut rotations = Vec::with_capacity(target.bones.len());
    let mut unmapped = Vec::new();
    let mut mapped = 0usize;
    for tb in &target.bones {
        cost.add_items(1);
        match mapping
            .target_to_source
            .get(&tb.name)
            .and_then(|src_name| source.index_of(src_name))
        {
            Some(si) if si < source_pose.rotations.len() => {
                let delta = source.bones[si]
                    .rest_local_rotation
                    .inverse()
                    .mul(source_pose.rotations[si]);
                rotations.push(tb.rest_local_rotation.mul(delta));
                mapped += 1;
                cost.add_ops(32);
            }
            _ => {
                rotations.push(tb.rest_local_rotation);
                unmapped.push(tb.name.clone());
            }
        }
    }
    RetargetReport {
        pose: Pose {
            rotations,
            root_translation: source_pose.root_translation * scale,
        },
        mapped_bones: mapped,
        unmapped_target_bones: unmapped,
        scale,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> FeatureLayout {
        FeatureLayout {
            groups: vec![
                (FeatureGroup::TrajectoryPos, 6),
                (FeatureGroup::TrajectoryVel, 6),
                (FeatureGroup::FootPos, 6),
                (FeatureGroup::PoseVel, 3),
            ],
        }
    }

    fn synthetic_db(n: usize) -> PoseDatabase {
        // Deterministic pseudo-random features (LCG), no external crates.
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) & 0xFFFF) as f32 / 65535.0 * 2.0 - 1.0
        };
        let dims = layout().dims();
        let entries = (0..n)
            .map(|i| PoseEntry {
                clip_id: (i / 50) as u32,
                frame: (i % 50) as u32,
                feature: (0..dims).map(|_| next()).collect(),
                tags: if i % 3 == 0 { 0b01 } else { 0b10 },
                root_velocity: Vec3::new(0.0, 0.0, 1.0),
            })
            .collect();
        PoseDatabase::build(layout(), entries).unwrap()
    }

    #[test]
    fn quat_rotate_and_angle() {
        let q = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), std::f32::consts::FRAC_PI_2);
        let v = q.rotate(Vec3::new(1.0, 0.0, 0.0));
        assert!(v.z < -0.99 && v.x.abs() < 0.01, "got {v:?}");
        assert!((q.angle_to(Quat::IDENTITY) - std::f32::consts::FRAC_PI_2).abs() < 1e-4);
        let inv = q.mul(q.inverse());
        assert!(inv.angle_to(Quat::IDENTITY) < 1e-4);
    }

    #[test]
    fn db_rejects_bad_dims_and_non_finite() {
        let bad = vec![PoseEntry {
            clip_id: 0,
            frame: 0,
            feature: vec![0.0; 3],
            tags: 0,
            root_velocity: Vec3::default(),
        }];
        assert!(PoseDatabase::build(layout(), bad).is_err());
        let mut e = synthetic_db(4).entries;
        e[0].feature[0] = f32::NAN;
        assert!(PoseDatabase::build(layout(), e).is_err());
    }

    #[test]
    fn exact_match_has_zero_cost() {
        let db = synthetic_db(200);
        let target = db.entries[77].feature.clone();
        let q = Query {
            feature: target,
            required_tags: 0,
            forbidden_tags: 0,
            current: None,
        };
        let mut cost = FrameCost::new();
        let r = query(
            &db,
            None,
            &q,
            &GroupWeights::default(),
            &SearchConfig::for_tier(Tier::High),
            &mut cost,
        )
        .unwrap();
        assert_eq!(r.entry_index, 77);
        assert!(r.feature_cost < 1e-6);
        assert_eq!(r.group_costs.len(), 4);
    }

    #[test]
    fn kd_tree_agrees_with_bruteforce() {
        let db = synthetic_db(500);
        let weights = GroupWeights::default();
        let tree = KdTree::build(&db, &weights);
        assert_eq!(tree.len, 500);
        for probe in [0usize, 123, 499] {
            // Query slightly perturbed from a real entry.
            let mut f = db.entries[probe].feature.clone();
            f[0] += 0.01;
            let q = Query {
                feature: f,
                required_tags: 0,
                forbidden_tags: 0,
                current: None,
            };
            let mut c1 = FrameCost::new();
            let mut c2 = FrameCost::new();
            let brute = search_bruteforce(&db, &q, &weights, 1, 8, &mut c1);
            let kd = tree.knn(&db, &q, 8, &mut c2);
            assert_eq!(brute.len(), kd.len());
            for ((bi, bc), (ki, kc)) in brute.iter().zip(&kd) {
                assert_eq!(bi, ki, "probe {probe}");
                assert!((bc - kc).abs() < 1e-4, "probe {probe}: {bc} vs {kc}");
            }
        }
    }

    #[test]
    fn kd_tree_visits_fewer_nodes_than_bruteforce_on_clustered_data() {
        // Clustered data prunes well; count visited items.
        let dims = layout().dims();
        let entries: Vec<PoseEntry> = (0..1000)
            .map(|i| {
                let cluster = (i / 100) as f32;
                PoseEntry {
                    clip_id: 0,
                    frame: i as u32,
                    feature: (0..dims)
                        .map(|d| cluster * 10.0 + (i % 100) as f32 * 0.01 + d as f32 * 0.001)
                        .collect(),
                    tags: 0,
                    root_velocity: Vec3::default(),
                }
            })
            .collect();
        let db = PoseDatabase::build(layout(), entries).unwrap();
        let weights = GroupWeights::default();
        let tree = KdTree::build(&db, &weights);
        let q = Query {
            feature: db.entries[350].feature.clone(),
            required_tags: 0,
            forbidden_tags: 0,
            current: None,
        };
        let mut cost = FrameCost::new();
        let kd = tree.knn(&db, &q, 4, &mut cost);
        assert_eq!(kd[0].0, 350);
        assert!(
            cost.items_processed < 1000,
            "visited {}",
            cost.items_processed
        );
    }

    #[test]
    fn tag_filtering_excludes_entries() {
        let db = synthetic_db(90);
        // Entry 0 has tags 0b01; require 0b10 so it cannot win even exact.
        let q = Query {
            feature: db.entries[0].feature.clone(),
            required_tags: 0b10,
            forbidden_tags: 0,
            current: None,
        };
        let mut cost = FrameCost::new();
        let r = query(
            &db,
            None,
            &q,
            &GroupWeights::default(),
            &SearchConfig::for_tier(Tier::High),
            &mut cost,
        )
        .unwrap();
        assert_ne!(r.entry_index, 0);
        assert_eq!(db.entries[r.entry_index].tags & 0b10, 0b10);
    }

    #[test]
    fn continuity_bonus_prefers_next_frame() {
        // Two entries identical features: clip 0 frame 11 (next) and clip 1.
        let dims = layout().dims();
        let mk = |clip: u32, frame: u32| PoseEntry {
            clip_id: clip,
            frame,
            feature: vec![0.5; dims],
            tags: 0,
            root_velocity: Vec3::default(),
        };
        let mut entries = vec![mk(1, 0), mk(0, 11)];
        // Pad so normalization variance is non-zero.
        for i in 0..20 {
            let mut e = mk(2, i);
            e.feature = vec![i as f32; dims];
            entries.push(e);
        }
        let db = PoseDatabase::build(layout(), entries).unwrap();
        let q = Query {
            feature: vec![0.5; dims],
            required_tags: 0,
            forbidden_tags: 0,
            current: Some((0, 10)),
        };
        let mut cost = FrameCost::new();
        let r = query(
            &db,
            None,
            &q,
            &GroupWeights::default(),
            &SearchConfig::for_tier(Tier::High),
            &mut cost,
        )
        .unwrap();
        assert_eq!((r.clip_id, r.frame), (0, 11));
    }

    #[test]
    fn tier_configs_differ() {
        assert_eq!(
            SearchConfig::for_tier(Tier::Low).method,
            SearchMethod::BruteForce
        );
        assert!(SearchConfig::for_tier(Tier::Low).stride > 1);
        assert!(
            SearchConfig::for_tier(Tier::Ultra).rerank_pool
                > SearchConfig::for_tier(Tier::Medium).rerank_pool
        );
    }

    fn skeleton(names: &[&str], bone_len: f32) -> Skeleton {
        Skeleton {
            bones: names
                .iter()
                .enumerate()
                .map(|(i, n)| Bone {
                    name: n.to_string(),
                    parent: if i == 0 { None } else { Some(i - 1) },
                    rest_local_translation: if i == 0 {
                        Vec3::new(0.0, bone_len, 0.0)
                    } else {
                        Vec3::new(0.0, bone_len, 0.0)
                    },
                    rest_local_rotation: Quat::IDENTITY,
                })
                .collect(),
        }
    }

    #[test]
    fn retarget_scales_root_and_copies_rotation_delta() {
        let src = skeleton(&["Hips", "Spine", "Head"], 0.5);
        let tgt = skeleton(&["Hips", "Spine", "Head"], 1.0); // 2x taller
        let mapping = BoneMapping::auto(&src, &tgt);
        let bend = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.5);
        let pose = Pose {
            rotations: vec![Quat::IDENTITY, bend, Quat::IDENTITY],
            root_translation: Vec3::new(0.0, 1.0, 2.0),
        };
        let mut cost = FrameCost::new();
        let report = retarget(&src, &tgt, &mapping, &pose, &mut cost);
        assert!((report.scale - 2.0).abs() < 1e-5);
        assert!((report.pose.root_translation.y - 2.0).abs() < 1e-5);
        assert!((report.pose.root_translation.z - 4.0).abs() < 1e-5);
        assert!(report.pose.rotations[1].angle_to(bend) < 1e-4);
        assert_eq!(report.mapped_bones, 3);
        assert!(report.unmapped_target_bones.is_empty());
    }

    #[test]
    fn retarget_rest_delta_with_different_rest_pose() {
        // Source rest spine is rotated 90deg about X; pose = rest + 0.3 rad.
        // Target rest is identity, so target local should be just 0.3 rad.
        let mut src = skeleton(&["Hips", "Spine"], 0.5);
        let rest = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), std::f32::consts::FRAC_PI_2);
        src.bones[1].rest_local_rotation = rest;
        let tgt = skeleton(&["Hips", "Spine"], 0.5);
        let extra = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.3);
        let pose = Pose {
            rotations: vec![Quat::IDENTITY, rest.mul(extra)],
            root_translation: Vec3::default(),
        };
        let mapping = BoneMapping::auto(&src, &tgt);
        let mut cost = FrameCost::new();
        let report = retarget(&src, &tgt, &mapping, &pose, &mut cost);
        assert!(
            report.pose.rotations[1].angle_to(extra) < 1e-4,
            "angle {}",
            report.pose.rotations[1].angle_to(extra)
        );
    }

    #[test]
    fn auto_mapping_handles_mixamo_prefix_and_unmapped() {
        let src = skeleton(&["mixamorig:Hips", "mixamorig:LeftArm"], 0.5);
        let tgt = skeleton(&["Hips", "LArm", "Tail"], 0.5);
        // "LeftArm" canon -> "larm"; "LArm" canon -> "larm". Tail unmapped.
        let mapping = BoneMapping::auto(&src, &tgt);
        assert_eq!(
            mapping.target_to_source.get("Hips").map(|s| s.as_str()),
            Some("mixamorig:Hips")
        );
        assert_eq!(
            mapping.target_to_source.get("LArm").map(|s| s.as_str()),
            Some("mixamorig:LeftArm")
        );
        let pose = Pose {
            rotations: vec![Quat::IDENTITY, Quat::IDENTITY],
            root_translation: Vec3::default(),
        };
        let mut cost = FrameCost::new();
        let report = retarget(&src, &tgt, &mapping, &pose, &mut cost);
        assert_eq!(report.mapped_bones, 2);
        assert_eq!(report.unmapped_target_bones, vec!["Tail".to_string()]);
    }
}
