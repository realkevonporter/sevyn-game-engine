//! Shared small-vector math for the increment-2 systems
//! (clustered/probe/ssr/anim-graph/ik/nav/spatial-audio),
//! unified from the three draft crates' math modules
//! (2026-12-26 snapshot-copy, reviewed). The engine's
//! existing [f32;3]/mesh::Mat4 remain the renderer types;
//! these Vec2/Vec3/Mat4 are the gameplay/animation types.
//! smoothstep is GLSL 3-arg; smoothstep01 is the anim
//! draft's 1-arg form (renamed — the two drafts disagreed
//! on the signature under one name).

use std::ops::{Add, Mul, Neg, Sub};

pub fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}
pub fn clamp01(x: f32) -> f32 {
    clamp(x, 0.0, 1.0)
}
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
/// GLSL-style smoothstep, safe for edge0 == edge1.
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < f32::EPSILON {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = clamp01((x - edge0) / (edge1 - edge0));
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}
impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(lerp(self.x, other.x, t), lerp(self.y, other.y, t))
    }
}
impl Add for Vec2 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }
}
impl Sub for Vec2 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }
}
impl Mul<f32> for Vec2 {
    type Output = Self;
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}
impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    pub fn splat(v: f32) -> Self {
        Self::new(v, v, v)
    }
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn distance(self, o: Self) -> f32 {
        (self - o).length()
    }
    pub fn normalized(self) -> Self {
        let l = self.length();
        if l < 1e-8 {
            Self::ZERO
        } else {
            self * (1.0 / l)
        }
    }
    pub fn component_min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    pub fn component_max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        Self::new(
            clamp(self.x, lo.x, hi.x),
            clamp(self.y, lo.y, hi.y),
            clamp(self.z, lo.z, hi.z),
        )
    }
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Self::new(
            lerp(self.x, o.x, t),
            lerp(self.y, o.y, t),
            lerp(self.z, o.z, t),
        )
    }
    /// Rec.709 luma, used for luminance-difference rejection in TAA.
    pub fn luminance(self) -> f32 {
        0.2126 * self.x + 0.7152 * self.y + 0.0722 * self.z
    }
}
impl Add for Vec3 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}


impl Vec2 {
    pub fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y }
    pub fn cross(self, o: Self) -> f32 { self.x * o.y - self.y * o.x }
    pub fn length_sq(self) -> f32 { self.dot(self) }
    pub fn normalized(self) -> Self {
        let l = self.length();
        if l < 1e-8 { Self::ZERO } else { self * (1.0 / l) }
    }
    pub fn perp(self) -> Self { Self::new(-self.y, self.x) }
    pub fn distance(self, o: Self) -> f32 { (self - o).length() }
    pub fn to_array(self) -> [f32; 2] { [self.x, self.y] }
    pub fn from_array(a: [f32; 2]) -> Self { Self::new(a[0], a[1]) }
}
impl Vec3 {
    pub const UP: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn length_sq(self) -> f32 { self.dot(self) }
    /// Rotate around a unit axis by `angle` radians (Rodrigues).
    pub fn rotate_axis(self, axis: Self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        self * c + axis.cross(self) * s + axis * (axis.dot(self) * (1.0 - c))
    }
    pub fn is_finite(self) -> bool { self.x.is_finite() && self.y.is_finite() && self.z.is_finite() }
    pub fn to_array(self) -> [f32; 3] { [self.x, self.y, self.z] }
    pub fn from_array(a: [f32; 3]) -> Self { Self::new(a[0], a[1], a[2]) }
}

/// Column-major 4x4, `m[col*4 + row]`, WGSL layout. Distinct
/// from mesh::Mat4 ([f32;16] alias) only in being a named
/// type for the animation/skinning modules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4(pub [f32; 16]);
impl Mat4 {
    pub const IDENTITY: Self = Self([
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ]);
    pub fn from_translation(t: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.0[12] = t.x; m.0[13] = t.y; m.0[14] = t.z;
        m
    }
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let a = axis.normalized();
        let (s, c) = angle.sin_cos();
        let ic = 1.0 - c;
        Self([
            c + a.x * a.x * ic, a.y * a.x * ic + a.z * s, a.z * a.x * ic - a.y * s, 0.0,
            a.x * a.y * ic - a.z * s, c + a.y * a.y * ic, a.z * a.y * ic + a.x * s, 0.0,
            a.x * a.z * ic + a.y * s, a.y * a.z * ic - a.x * s, c + a.z * a.z * ic, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }
    pub fn mul_mat(self, o: Self) -> Self {
        let mut r = [0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                r[col * 4 + row] = (0..4).map(|k| self.0[k * 4 + row] * o.0[col * 4 + k]).sum();
            }
        }
        Self(r)
    }
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.0[0] * p.x + self.0[4] * p.y + self.0[8] * p.z + self.0[12],
            self.0[1] * p.x + self.0[5] * p.y + self.0[9] * p.z + self.0[13],
            self.0[2] * p.x + self.0[6] * p.y + self.0[10] * p.z + self.0[14],
        )
    }
    pub fn transform_dir(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.0[0] * p.x + self.0[4] * p.y + self.0[8] * p.z,
            self.0[1] * p.x + self.0[5] * p.y + self.0[9] * p.z,
            self.0[2] * p.x + self.0[6] * p.y + self.0[10] * p.z,
        )
    }
    pub fn translation(self) -> Vec3 { Vec3::new(self.0[12], self.0[13], self.0[14]) }
    /// Weighted sum (matrix palette / pose blending). Caller
    /// normalizes weights.
    pub fn weighted_sum(mats: &[Mat4], weights: &[f32]) -> Mat4 {
        let mut r = [0f32; 16];
        for (m, w) in mats.iter().zip(weights) {
            for i in 0..16 { r[i] += m.0[i] * w; }
        }
        Mat4(r)
    }
}

/// 1-arg smoothstep over [0,1] (anim draft form).
pub fn smoothstep01(t: f32) -> f32 {
    let t = clamp01(t);
    t * t * (3.0 - 2.0 * t)
}
/// Signed smallest angle from a to b, in (-pi, pi].
pub fn angle_delta(a: f32, b: f32) -> f32 {
    let mut d = (b - a) % (2.0 * std::f32::consts::PI);
    if d > std::f32::consts::PI { d -= 2.0 * std::f32::consts::PI; }
    if d <= -std::f32::consts::PI { d += 2.0 * std::f32::consts::PI; }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn smoothstep_and_clamp() {
        assert_eq!(clamp(2.0, 0.0, 1.0), 1.0);
        assert!((smoothstep(0.0, 1.0, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(smoothstep(1.0, 1.0, 0.5), 0.0);
        assert!((smoothstep01(0.5) - 0.5).abs() < 1e-6);
    }
    #[test]
    fn vec_ops() {
        let a = Vec3::new(3.0, 4.0, 0.0);
        assert!((a.length() - 5.0).abs() < 1e-6);
        assert_eq!(Vec3::new(1., 0., 0.).cross(Vec3::new(0., 1., 0.)), Vec3::new(0., 0., 1.));
        let r = Vec3::new(1., 0., 0.).rotate_axis(Vec3::UP, std::f32::consts::FRAC_PI_2);
        assert!(r.distance(Vec3::new(0., 0., -1.)) < 1e-6);
    }
    #[test]
    fn mat4_and_angle() {
        let m = Mat4::from_translation(Vec3::new(1., 2., 3.))
            .mul_mat(Mat4::from_translation(Vec3::new(10., 0., 0.)));
        assert_eq!(m.transform_point(Vec3::ZERO), Vec3::new(11., 2., 3.));
        assert!((angle_delta(3.0, -3.0) - (2.0 * std::f32::consts::PI - 6.0)).abs() < 1e-6);
    }
}
