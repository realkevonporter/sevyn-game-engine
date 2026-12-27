//! GPU skinning data prep (Step 4): bone palette packing for a storage
//! buffer, joint/weight validation + normalization, morph-target blending,
//! and the WGSL vertex-shader skinning source the renderer compiles.

use crate::math3::{clamp, Mat4, Vec3};

pub const MAX_INFLUENCES: usize = 4;

/// Pack bone matrices (model-space bone * inverse-bind, computed CPU-side per
/// frame) into the flat f32 layout a WGSL `array<mat4x4<f32>>` storage buffer
/// expects: column-major, 16 floats per bone, no padding.
pub fn pack_bone_palette(bones: &[Mat4]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bones.len() * 16);
    for b in bones { out.extend_from_slice(&b.0); }
    out
}

/// Skinning matrix for one bone: model-space bone transform * inverse bind.
pub fn skin_matrix(bone_model: Mat4, inverse_bind: Mat4) -> Mat4 {
    bone_model.mul_mat(inverse_bind)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SkinError {
    JointOutOfRange { vertex: usize, joint: u32, bone_count: usize },
    NegativeWeight { vertex: usize },
    ZeroTotalWeight { vertex: usize },
    LengthMismatch,
}

/// Validate + normalize per-vertex joint indices/weights in place.
/// Weights are renormalized to sum to 1 (importers routinely emit sums of
/// 0.999/1.001); zero-weight influences are allowed if another carries weight.
pub fn validate_and_normalize(
    joints: &[[u32; MAX_INFLUENCES]],
    weights: &mut [[f32; MAX_INFLUENCES]],
    bone_count: usize,
) -> Result<(), SkinError> {
    if joints.len() != weights.len() { return Err(SkinError::LengthMismatch); }
    for (v, (js, ws)) in joints.iter().zip(weights.iter_mut()).enumerate() {
        let mut sum = 0.0f32;
        for i in 0..MAX_INFLUENCES {
            if ws[i] < 0.0 { return Err(SkinError::NegativeWeight { vertex: v }); }
            if ws[i] > 0.0 && (js[i] as usize) >= bone_count {
                return Err(SkinError::JointOutOfRange { vertex: v, joint: js[i], bone_count });
            }
            sum += ws[i];
        }
        if sum <= 1e-8 { return Err(SkinError::ZeroTotalWeight { vertex: v }); }
        for w in ws.iter_mut() { *w /= sum; }
    }
    Ok(())
}

/// Keep only the top-4 influences from an arbitrary-length list (cook step
/// for meshes authored with more), renormalized.
pub fn prune_influences(influences: &[(u32, f32)]) -> ([u32; MAX_INFLUENCES], [f32; MAX_INFLUENCES]) {
    let mut sorted: Vec<(u32, f32)> = influences.iter().copied().filter(|(_, w)| *w > 0.0).collect();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    sorted.truncate(MAX_INFLUENCES);
    let sum: f32 = sorted.iter().map(|i| i.1).sum();
    let mut joints = [0u32; MAX_INFLUENCES];
    let mut weights = [0f32; MAX_INFLUENCES];
    if sum > 1e-8 {
        for (i, (j, w)) in sorted.iter().enumerate() { joints[i] = *j; weights[i] = w / sum; }
    }
    (joints, weights)
}

/// CPU reference skinning of one vertex — the ground truth the WGSL must
/// match (used in tests and for CPU fallback / picking).
pub fn skin_vertex_cpu(
    pos: Vec3, joints: [u32; MAX_INFLUENCES], weights: [f32; MAX_INFLUENCES], palette: &[Mat4],
) -> Vec3 {
    let mut out = Vec3::ZERO;
    for i in 0..MAX_INFLUENCES {
        if weights[i] > 0.0 {
            out = out + palette[joints[i] as usize].transform_point(pos) * weights[i];
        }
    }
    out
}

// ---------------------------------------------------------------- morph targets

/// One morph target: per-vertex position deltas (sparse form: index+delta).
#[derive(Clone, Debug, Default)]
pub struct MorphTarget { pub deltas: Vec<(u32, Vec3)> }

/// Blend morph targets into a base position buffer. Weights clamped to
/// [0,1] per target (facial rigs may exceed for exaggeration — clamp is the
/// cook-declared policy here; see facial module for unclamped expression math).
pub fn apply_morphs(base: &mut [Vec3], targets: &[MorphTarget], weights: &[f32]) {
    for (target, w) in targets.iter().zip(weights) {
        let w = clamp(*w, 0.0, 1.0);
        if w.abs() < 1e-6 { continue; }
        for (idx, delta) in &target.deltas {
            if let Some(p) = base.get_mut(*idx as usize) { *p = *p + *delta * w; }
        }
    }
}

/// WGSL skinning chunk for the vertex shader. Bindings: group(2) binding(0)
/// is the bone palette storage buffer; vertex inputs carry joint indices
/// (vec4<u32>) and weights (vec4<f32>) as attributes. Morph deltas are
/// applied before skinning via a second storage buffer of packed deltas in
/// the full shader; this chunk is the skinning core.
pub const WGSL_SKINNING: &str = r#"
// Sevyn Engine GPU skinning (Step 4). Palette: model-space bone * inverse-bind.
@group(2) @binding(0) var<storage, read> bone_palette: array<mat4x4<f32>>;

fn skin_matrix(joints: vec4<u32>, weights: vec4<f32>) -> mat4x4<f32> {
    return bone_palette[joints.x] * weights.x
         + bone_palette[joints.y] * weights.y
         + bone_palette[joints.z] * weights.z
         + bone_palette[joints.w] * weights.w;
}

fn skin_position(pos: vec3<f32>, joints: vec4<u32>, weights: vec4<f32>) -> vec3<f32> {
    let m = skin_matrix(joints, weights);
    return (m * vec4<f32>(pos, 1.0)).xyz;
}

fn skin_normal(normal: vec3<f32>, joints: vec4<u32>, weights: vec4<f32>) -> vec3<f32> {
    let m = skin_matrix(joints, weights);
    // Upper 3x3 only; assumes near-rigid bones (uniform scale). Non-uniform
    // bone scale requires inverse-transpose palette -- declared limit.
    return normalize((m * vec4<f32>(normal, 0.0)).xyz);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn palette_packing_layout() {
        let bones = vec![Mat4::IDENTITY, Mat4::from_translation(Vec3::new(1., 2., 3.))];
        let packed = pack_bone_palette(&bones);
        assert_eq!(packed.len(), 32);
        assert_eq!(packed[0], 1.0); // identity [0][0]
        assert_eq!(&packed[16 + 12..16 + 15], &[1.0, 2.0, 3.0]); // translation column
    }
    #[test] fn validate_normalizes_and_rejects() {
        let joints = vec![[0, 1, 0, 0], [5, 0, 0, 0]];
        let mut weights = vec![[2.0, 2.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        assert_eq!(validate_and_normalize(&joints, &mut weights, 2),
                   Err(SkinError::JointOutOfRange { vertex: 1, joint: 5, bone_count: 2 }));
        let joints = vec![[0, 1, 0, 0]];
        let mut weights = vec![[3.0, 1.0, 0.0, 0.0]];
        validate_and_normalize(&joints, &mut weights, 2).unwrap();
        assert!((weights[0][0] - 0.75).abs() < 1e-6);
        assert!((weights[0].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let mut zero = vec![[0.0; 4]];
        assert_eq!(validate_and_normalize(&joints, &mut zero, 2),
                   Err(SkinError::ZeroTotalWeight { vertex: 0 }));
    }
    #[test] fn prune_keeps_top4() {
        let (j, w) = prune_influences(&[(0, 0.1), (1, 0.5), (2, 0.2), (3, 0.05), (4, 0.15)]);
        assert_eq!(j, [1, 2, 4, 0]);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
    #[test] fn cpu_skin_matches_manual() {
        let palette = vec![Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0., 2., 0.))];
        let p = skin_vertex_cpu(Vec3::new(1., 0., 0.), [0, 1, 0, 0], [0.5, 0.5, 0., 0.], &palette);
        assert!(p.distance(Vec3::new(1., 1., 0.)) < 1e-6);
        // skin_matrix: bone moved +2y, inverse bind -2y => identity.
        let m = skin_matrix(Mat4::from_translation(Vec3::new(0., 2., 0.)),
                            Mat4::from_translation(Vec3::new(0., -2., 0.)));
        assert_eq!(m, Mat4::IDENTITY);
    }
    #[test] fn morph_blending() {
        let mut base = vec![Vec3::ZERO, Vec3::new(1., 0., 0.)];
        let targets = vec![
            MorphTarget { deltas: vec![(0, Vec3::new(0., 1., 0.))] },
            MorphTarget { deltas: vec![(0, Vec3::new(0., 0., 2.)), (1, Vec3::new(0., 1., 0.))] },
        ];
        apply_morphs(&mut base, &targets, &[0.5, 2.0]); // second clamped to 1
        assert!(base[0].distance(Vec3::new(0., 0.5, 2.)) < 1e-6);
        assert!(base[1].distance(Vec3::new(1., 1., 0.)) < 1e-6);
    }
    #[test] fn wgsl_source_shape() {
        assert!(WGSL_SKINNING.contains("bone_palette: array<mat4x4<f32>>"));
        assert!(WGSL_SKINNING.contains("fn skin_position"));
        assert!(WGSL_SKINNING.contains("fn skin_normal"));
        assert!(WGSL_SKINNING.contains("@group(2) @binding(0)"));
        // Balanced braces — a cheap syntax sanity gate until wgpu compiles it.
        assert_eq!(WGSL_SKINNING.matches('{').count(), WGSL_SKINNING.matches('}').count());
    }
}
