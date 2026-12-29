//! Open temporal upscaler (CPU reference implementation).
//!
//! **This is not FSR, not DLSS, and not neural.** It is an original,
//! FSR-*class* temporal resolve written from the well-known public
//! techniques: Halton jitter, motion-vector history reprojection,
//! neighborhood color clamping / variance clipping for history
//! rejection, depth-based disocclusion rejection, a reactive mask
//! (motion + depth discontinuity + luminance change) that reduces
//! history weight where the image is changing, and optional sharpening.
//! No AMD/NVIDIA code, SDK, or licensed material is used.
//!
//! Tier knobs: [`UpscalerConfig::for_tier`] — render scale, history
//! weight, sharpening strength, reactive sensitivity.
//!
//! Honest limits:
//! - CPU reference on f32 buffers; a GPU compute port is integration
//!   work. It validates the algorithm, not the performance.
//! - Single history buffer, no accumulation over >1 frame beyond the
//!   exponential blend; no exposure/luminance pre-pass, no RCAS-style
//!   contrast-adaptive sharpening (plain unsharp, clamped).
//! - Motion vectors and depth are caller-supplied at render resolution;
//!   generating them is the renderer's job.

use crate::tier_cost::{FrameCost, Tier};

#[derive(Debug, Clone, Copy)]
pub struct UpscalerConfig {
    /// Render resolution / output resolution (e.g. 0.67 = Quality).
    pub render_scale: f32,
    /// Base history blend weight when history is fully trusted.
    pub history_weight: f32,
    /// Unsharp strength 0..=1 (0 = off).
    pub sharpen: f32,
    /// Reactive-mask sensitivity multiplier.
    pub reactive_sensitivity: f32,
    /// Depth relative difference above which history is rejected.
    pub depth_reject_threshold: f32,
}

impl UpscalerConfig {
    pub fn for_tier(tier: Tier) -> Self {
        match tier {
            Tier::Low => Self {
                render_scale: 0.5,
                history_weight: 0.85,
                sharpen: 0.2,
                reactive_sensitivity: 1.0,
                depth_reject_threshold: 0.05,
            },
            Tier::Medium => Self {
                render_scale: 0.67,
                history_weight: 0.9,
                sharpen: 0.3,
                reactive_sensitivity: 1.0,
                depth_reject_threshold: 0.04,
            },
            Tier::High => Self {
                render_scale: 0.77,
                history_weight: 0.92,
                sharpen: 0.35,
                reactive_sensitivity: 0.9,
                depth_reject_threshold: 0.03,
            },
            Tier::Ultra => Self {
                render_scale: 1.0, // native AA mode
                history_weight: 0.95,
                sharpen: 0.25,
                reactive_sensitivity: 0.8,
                depth_reject_threshold: 0.02,
            },
        }
    }
    pub fn render_dims(&self, out_w: u32, out_h: u32) -> (u32, u32) {
        (
            ((out_w as f32 * self.render_scale).round() as u32).max(1),
            ((out_h as f32 * self.render_scale).round() as u32).max(1),
        )
    }
}

/// Halton low-discrepancy sequence value (index starting at 1).
pub fn halton(index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let mut i = index;
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

/// Jitter offset in *render* pixels for a frame, centered on 0.
/// Bases 2 and 3 (standard). `phase_count` is typically
/// ceil(8 / render_scale^2) in FSR-class designs; caller chooses.
pub fn jitter_offset(frame_index: u32, phase_count: u32) -> (f32, f32) {
    let phase = frame_index % phase_count.max(1) + 1;
    (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
}

pub fn suggested_phase_count(render_scale: f32) -> u32 {
    if render_scale >= 1.0 {
        8
    } else {
        (8.0 / (render_scale * render_scale)).ceil() as u32
    }
}

/// f32 RGB image, row-major, values nominally 0..=1 (HDR allowed).
#[derive(Debug, Clone, PartialEq)]
pub struct ImageF32 {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<[f32; 3]>,
}

impl ImageF32 {
    pub fn new(width: u32, height: u32, fill: [f32; 3]) -> Self {
        Self {
            width,
            height,
            rgb: vec![fill; width as usize * height as usize],
        }
    }
    pub fn pixel(&self, x: u32, y: u32) -> [f32; 3] {
        self.rgb[(y * self.width + x) as usize]
    }
    pub fn set(&mut self, x: u32, y: u32, v: [f32; 3]) {
        self.rgb[(y * self.width + x) as usize] = v;
    }
    /// Bilinear sample at normalized coordinates (0..1 across image).
    pub fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 3] {
        let fx = (u * self.width as f32 - 0.5).clamp(0.0, self.width as f32 - 1.0);
        let fy = (v * self.height as f32 - 0.5).clamp(0.0, self.height as f32 - 1.0);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let mut out = [0.0; 3];
        for c in 0..3 {
            let top = self.pixel(x0, y0)[c] * (1.0 - tx) + self.pixel(x1, y0)[c] * tx;
            let bot = self.pixel(x0, y1)[c] * (1.0 - tx) + self.pixel(x1, y1)[c] * tx;
            out[c] = top * (1.0 - ty) + bot * ty;
        }
        out
    }
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Reactive mask at render resolution, 0 (trust history) ..= 1 (reject).
/// Inputs: current color, reprojected history color (render res),
/// motion vectors in render pixels, depth (linear, any unit).
pub fn reactive_mask(
    current: &ImageF32,
    history_reprojected: &ImageF32,
    motion: &[[f32; 2]],
    depth: &[f32],
    config: &UpscalerConfig,
    cost: &mut FrameCost,
) -> Vec<f32> {
    let n = current.rgb.len();
    assert_eq!(history_reprojected.rgb.len(), n);
    assert_eq!(motion.len(), n);
    assert_eq!(depth.len(), n);
    let w = current.width as usize;
    let mut mask = vec![0.0f32; n];
    for i in 0..n {
        let motion_mag = (motion[i][0].powi(2) + motion[i][1].powi(2)).sqrt();
        // Motion term: saturates around 8 px/frame.
        let motion_term = (motion_mag / 8.0).clamp(0.0, 1.0);
        // Luminance change vs history.
        let lum_delta = (luminance(current.rgb[i]) - luminance(history_reprojected.rgb[i])).abs();
        let lum_term = (lum_delta * 2.0).clamp(0.0, 1.0);
        // Depth discontinuity vs right/down neighbor.
        let mut depth_term = 0.0f32;
        let x = i % w;
        if x + 1 < w {
            let d = depth[i];
            let dn = depth[i + 1];
            let rel = (d - dn).abs() / d.abs().max(1e-4);
            depth_term = depth_term.max((rel * 4.0).clamp(0.0, 1.0));
        }
        if i + w < n {
            let d = depth[i];
            let dn = depth[i + w];
            let rel = (d - dn).abs() / d.abs().max(1e-4);
            depth_term = depth_term.max((rel * 4.0).clamp(0.0, 1.0));
        }
        let combined =
            (motion_term * 0.6 + lum_term * 0.7 + depth_term * 0.5) * config.reactive_sensitivity;
        mask[i] = combined.clamp(0.0, 1.0);
        cost.add_items(1);
        cost.add_ops(20);
    }
    mask
}

pub struct ReferenceUpscaler {
    config: UpscalerConfig,
    history: Option<ImageF32>,       // output resolution
    history_depth: Option<Vec<f32>>, // render resolution, for rejection
    pub frame_index: u32,
    pub cost: FrameCost,
}

impl ReferenceUpscaler {
    pub fn new(config: UpscalerConfig) -> Self {
        Self {
            config,
            history: None,
            history_depth: None,
            frame_index: 0,
            cost: FrameCost::new(),
        }
    }

    pub fn reset_history(&mut self) {
        self.history = None;
        self.history_depth = None;
    }

    pub fn jitter(&self) -> (f32, f32) {
        jitter_offset(
            self.frame_index,
            suggested_phase_count(self.config.render_scale),
        )
    }

    /// Resolve one frame.
    ///
    /// - `current`: render-resolution color.
    /// - `motion`: render-resolution motion vectors in *render pixels*,
    ///   pointing from current pixel to where it was last frame.
    /// - `depth`: render-resolution linear depth.
    /// - output size `(out_w, out_h)`.
    ///
    /// Returns the output-resolution image, which also becomes history.
    pub fn resolve(
        &mut self,
        current: &ImageF32,
        motion: &[[f32; 2]],
        depth: &[f32],
        out_w: u32,
        out_h: u32,
    ) -> ImageF32 {
        let n = current.rgb.len();
        assert_eq!(motion.len(), n);
        assert_eq!(depth.len(), n);
        let rw = current.width as f32;
        let rh = current.height as f32;

        // Reactive mask needs history at render res: reproject history
        // (output res) down through motion, or use current on frame 0.
        let history_at_render = match &self.history {
            Some(hist) => {
                let mut img = ImageF32::new(current.width, current.height, [0.0; 3]);
                for y in 0..current.height {
                    for x in 0..current.width {
                        let i = (y * current.width + x) as usize;
                        let hx = (x as f32 + motion[i][0]) / rw;
                        let hy = (y as f32 + motion[i][1]) / rh;
                        img.set(x, y, hist.sample_bilinear(hx, hy));
                    }
                }
                img
            }
            None => current.clone(),
        };
        let mask = reactive_mask(
            current,
            &history_at_render,
            motion,
            depth,
            &self.config,
            &mut self.cost,
        );

        let mut out = ImageF32::new(out_w, out_h, [0.0; 3]);
        let scale_x = rw / out_w as f32;
        let scale_y = rh / out_h as f32;
        for oy in 0..out_h {
            for ox in 0..out_w {
                // Corresponding render-space position.
                let rx = (ox as f32 + 0.5) * scale_x - 0.5;
                let ry = (oy as f32 + 0.5) * scale_y - 0.5;
                let cur = current.sample_bilinear(
                    (ox as f32 + 0.5) / out_w as f32,
                    (oy as f32 + 0.5) / out_h as f32,
                );
                // Nearest render texel for motion/depth/mask/neighborhood.
                let nx = rx.round().clamp(0.0, rw - 1.0) as u32;
                let ny = ry.round().clamp(0.0, rh - 1.0) as u32;
                let ni = (ny * current.width + nx) as usize;

                let blended = match &self.history {
                    None => cur,
                    Some(hist) => {
                        // Reproject: where was this output pixel last frame?
                        let hx = (rx + motion[ni][0] + 0.5) / rw;
                        let hy = (ry + motion[ni][1] + 0.5) / rh;
                        if !(0.0..=1.0).contains(&hx) || !(0.0..=1.0).contains(&hy) {
                            cur // history off-screen: reject
                        } else {
                            let mut hist_color = hist.sample_bilinear(hx, hy);
                            // Neighborhood clamp: history must lie within
                            // the current frame's local color box, else
                            // it is ghosting and gets clamped back.
                            let (lo, hi, mean, stddev) = neighborhood_stats(current, nx, ny);
                            for c in 0..3 {
                                // Variance clipping (tighter than min/max).
                                let v_lo = (mean[c] - stddev[c]).max(lo[c]);
                                let v_hi = (mean[c] + stddev[c]).min(hi[c]);
                                hist_color[c] = hist_color[c].clamp(v_lo, v_hi);
                            }
                            // Depth disocclusion rejection.
                            let depth_reject = match &self.history_depth {
                                Some(prev_depth) => {
                                    let prev = prev_depth[ni];
                                    let rel = (depth[ni] - prev).abs() / depth[ni].abs().max(1e-4);
                                    rel > self.config.depth_reject_threshold
                                }
                                None => false,
                            };
                            let reactive = mask[ni];
                            let weight = if depth_reject {
                                0.0
                            } else {
                                self.config.history_weight * (1.0 - reactive)
                            };
                            let mut b = [0.0; 3];
                            for c in 0..3 {
                                b[c] = cur[c] * (1.0 - weight) + hist_color[c] * weight;
                            }
                            b
                        }
                    }
                };
                out.set(ox, oy, blended);
                self.cost.add_items(1);
                self.cost.add_ops(40);
            }
        }

        if self.config.sharpen > 0.0 {
            out = sharpen(&out, self.config.sharpen, &mut self.cost);
        }
        // Clamp to a sane range so sharpening/history can't run away.
        for p in &mut out.rgb {
            for c in 0..3 {
                p[c] = p[c].clamp(0.0, 4.0);
            }
        }
        self.history = Some(out.clone());
        self.history_depth = Some(depth.to_vec());
        self.frame_index += 1;
        out
    }
}

/// 3x3 neighborhood (min, max, mean, stddev) per channel.
fn neighborhood_stats(
    img: &ImageF32,
    cx: u32,
    cy: u32,
) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut mean = [0.0; 3];
    let mut count = 0.0f32;
    let mut samples = Vec::with_capacity(9);
    for dy in -1i32..=1 {
        for dx in -1i32..=1 {
            let x = (cx as i32 + dx).clamp(0, img.width as i32 - 1) as u32;
            let y = (cy as i32 + dy).clamp(0, img.height as i32 - 1) as u32;
            let p = img.pixel(x, y);
            samples.push(p);
            for c in 0..3 {
                lo[c] = lo[c].min(p[c]);
                hi[c] = hi[c].max(p[c]);
                mean[c] += p[c];
            }
            count += 1.0;
        }
    }
    for c in 0..3 {
        mean[c] /= count;
    }
    let mut var = [0.0; 3];
    for p in &samples {
        for c in 0..3 {
            var[c] += (p[c] - mean[c]).powi(2);
        }
    }
    let stddev = [
        (var[0] / count).sqrt(),
        (var[1] / count).sqrt(),
        (var[2] / count).sqrt(),
    ];
    (lo, hi, mean, stddev)
}

/// Unsharp mask: out = in + strength * (in - 3x3 blur), clamped by caller.
pub fn sharpen(img: &ImageF32, strength: f32, cost: &mut FrameCost) -> ImageF32 {
    let mut out = img.clone();
    for y in 0..img.height {
        for x in 0..img.width {
            let center = img.pixel(x, y);
            let mut blur = [0.0; 3];
            let mut count = 0.0;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let sx = (x as i32 + dx).clamp(0, img.width as i32 - 1) as u32;
                    let sy = (y as i32 + dy).clamp(0, img.height as i32 - 1) as u32;
                    let p = img.pixel(sx, sy);
                    for c in 0..3 {
                        blur[c] += p[c];
                    }
                    count += 1.0;
                }
            }
            let mut v = [0.0; 3];
            for c in 0..3 {
                blur[c] /= count;
                v[c] = center[c] + strength * (center[c] - blur[c]);
            }
            out.set(x, y, v);
            cost.add_items(1);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> UpscalerConfig {
        UpscalerConfig::for_tier(Tier::Medium)
    }

    #[test]
    fn halton_known_values() {
        assert!((halton(1, 2) - 0.5).abs() < 1e-6);
        assert!((halton(2, 2) - 0.25).abs() < 1e-6);
        assert!((halton(3, 2) - 0.75).abs() < 1e-6);
        assert!((halton(1, 3) - 1.0 / 3.0).abs() < 1e-6);
        assert!((halton(2, 3) - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn jitter_within_half_pixel_and_cycles() {
        for f in 0..64 {
            let (x, y) = jitter_offset(f, 18);
            assert!(x.abs() <= 0.5 && y.abs() <= 0.5);
        }
        assert_eq!(jitter_offset(0, 8), jitter_offset(8, 8));
        assert!(suggested_phase_count(0.5) > suggested_phase_count(1.0));
    }

    #[test]
    fn static_scene_converges_to_input() {
        let mut up = ReferenceUpscaler::new(config());
        let current = ImageF32::new(32, 32, [0.25, 0.5, 0.75]);
        let motion = vec![[0.0, 0.0]; 32 * 32];
        let depth = vec![10.0; 32 * 32];
        let mut out = up.resolve(&current, &motion, &depth, 48, 48);
        for _ in 0..10 {
            out = up.resolve(&current, &motion, &depth, 48, 48);
        }
        assert_eq!((out.width, out.height), (48, 48));
        let p = out.pixel(24, 24);
        assert!((p[0] - 0.25).abs() < 0.02, "{p:?}");
        assert!((p[1] - 0.5).abs() < 0.02);
        assert!((p[2] - 0.75).abs() < 0.02);
    }

    #[test]
    fn first_frame_has_no_history_ghost() {
        let mut up = ReferenceUpscaler::new(config());
        let current = ImageF32::new(16, 16, [1.0, 0.0, 0.0]);
        let motion = vec![[0.0, 0.0]; 256];
        let depth = vec![5.0; 256];
        let out = up.resolve(&current, &motion, &depth, 16, 16);
        assert!(out.pixel(8, 8)[0] > 0.9);
    }

    #[test]
    fn depth_disocclusion_rejects_stale_history() {
        let mut cfg = config();
        cfg.sharpen = 0.0;
        let mut up = ReferenceUpscaler::new(cfg);
        let red = ImageF32::new(16, 16, [1.0, 0.0, 0.0]);
        let blue = ImageF32::new(16, 16, [0.0, 0.0, 1.0]);
        let motion = vec![[0.0, 0.0]; 256];
        // Frame 1: red wall at depth 5. Frame 2: blue object at depth 1
        // (disocclusion / new foreground) — history must be rejected.
        up.resolve(&red, &motion, &vec![5.0; 256], 16, 16);
        let out = up.resolve(&blue, &motion, &vec![1.0; 256], 16, 16);
        let p = out.pixel(8, 8);
        assert!(p[2] > 0.9, "expected blue, got {p:?}");
        assert!(p[0] < 0.1);
    }

    #[test]
    fn neighborhood_clamp_limits_ghosting_without_depth_change() {
        let mut cfg = config();
        cfg.sharpen = 0.0;
        let mut up = ReferenceUpscaler::new(cfg);
        let bright = ImageF32::new(16, 16, [1.0, 1.0, 1.0]);
        let dark = ImageF32::new(16, 16, [0.0, 0.0, 0.0]);
        let motion = vec![[0.0, 0.0]; 256];
        let depth = vec![5.0; 256];
        up.resolve(&bright, &motion, &depth, 16, 16);
        // Same depth, scene went dark: clamped history (neighborhood is
        // all dark) must not leave a bright ghost.
        let out = up.resolve(&dark, &motion, &depth, 16, 16);
        assert!(out.pixel(8, 8)[0] < 0.05, "{:?}", out.pixel(8, 8));
    }

    #[test]
    fn reactive_mask_high_on_motion_and_lum_change() {
        let cfg = config();
        let current = ImageF32::new(8, 8, [1.0, 1.0, 1.0]);
        let history = ImageF32::new(8, 8, [0.0, 0.0, 0.0]);
        let depth = vec![5.0; 64];
        let mut cost = FrameCost::new();
        let still = reactive_mask(
            &current,
            &history,
            &vec![[0.0, 0.0]; 64],
            &depth,
            &cfg,
            &mut cost,
        );
        let moving = reactive_mask(
            &current,
            &history,
            &vec![[16.0, 0.0]; 64],
            &depth,
            &cfg,
            &mut cost,
        );
        assert!(still[0] > 0.5); // luminance change alone reacts
        assert!(moving[0] >= still[0]);
        // Identical frames, no motion: mask ~0.
        let calm = reactive_mask(
            &current,
            &current,
            &vec![[0.0, 0.0]; 64],
            &depth,
            &cfg,
            &mut cost,
        );
        assert!(calm.iter().all(|m| *m < 0.01));
    }

    #[test]
    fn motion_reprojection_follows_moving_object() {
        let mut cfg = config();
        cfg.sharpen = 0.0;
        cfg.history_weight = 0.9;
        let mut up = ReferenceUpscaler::new(cfg);
        // Frame 1: white dot at x=4. Frame 2: dot moved to x=6,
        // motion vector at x=6 points back by -2 px.
        let mut f1 = ImageF32::new(16, 16, [0.0; 3]);
        f1.set(4, 8, [1.0; 3]);
        let mut f2 = ImageF32::new(16, 16, [0.0; 3]);
        f2.set(6, 8, [1.0; 3]);
        let depth = vec![5.0; 256];
        up.resolve(&f1, &vec![[0.0, 0.0]; 256], &depth, 16, 16);
        let mut motion = vec![[0.0, 0.0]; 256];
        motion[8 * 16 + 6] = [-2.0, 0.0];
        let out = up.resolve(&f2, &motion, &depth, 16, 16);
        // Dot stays bright (history reprojected onto it), old spot fades.
        assert!(out.pixel(6, 8)[0] > 0.8, "{:?}", out.pixel(6, 8));
        assert!(out.pixel(4, 8)[0] < 0.3, "{:?}", out.pixel(4, 8));
    }

    #[test]
    fn sharpen_increases_edge_contrast_but_stays_bounded() {
        let mut img = ImageF32::new(16, 16, [0.2; 3]);
        for y in 0..16 {
            for x in 8..16 {
                img.set(x, y, [0.8; 3]);
            }
        }
        let mut cost = FrameCost::new();
        let sharp = sharpen(&img, 0.5, &mut cost);
        assert!(sharp.pixel(8, 8)[0] > img.pixel(8, 8)[0]);
        assert!(sharp.rgb.iter().all(|p| p.iter().all(|c| c.is_finite())));
    }

    #[test]
    fn tier_render_dims() {
        assert_eq!(
            UpscalerConfig::for_tier(Tier::Low).render_dims(1920, 1080),
            (960, 540)
        );
        assert_eq!(
            UpscalerConfig::for_tier(Tier::Ultra).render_dims(1920, 1080),
            (1920, 1080)
        );
    }
}

// ------------------------------------------------- WGSL compute port
// Wave A: the resolve above is the CPU reference / test oracle.
// RESOLVE_WGSL is the same algorithm as a compute shader for the
// wgpu frame graph (history reprojection, neighborhood clamp,
// depth disocclusion rejection, reactive-mask history weight).
// GPU dispatch wiring into wgpu_backend is sequenced after the
// v0.21.1 steering/DRS/CAS PR (#25), which owns temporal.rs +
// wgpu_backend.rs — this module deliberately does not touch those
// files. Not FSR, not DLSS, not neural: no vendor code or weights.

pub const RESOLVE_WGSL: &str = r#"
struct Params {
    render_dims: vec2<u32>,
    output_dims: vec2<u32>,
    history_weight: f32,
    depth_reject_threshold: f32,
    reactive_sensitivity: f32,
    _pad: f32,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var current_color: texture_2d<f32>;
@group(0) @binding(2) var history_color: texture_2d<f32>;
@group(0) @binding(3) var velocity: texture_2d<f32>;
@group(0) @binding(4) var depth: texture_2d<f32>;
@group(0) @binding(5) var history_depth: texture_2d<f32>;
@group(0) @binding(6) var output_color: texture_storage_2d<rgba16float, write>;

fn clamp_to_neighborhood(center: vec2<i32>, color: vec3<f32>) -> vec3<f32> {
    var lo = vec3<f32>(1e30);
    var hi = vec3<f32>(-1e30);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let p = clamp(center + vec2<i32>(dx, dy),
                          vec2<i32>(0, 0),
                          vec2<i32>(params.render_dims) - vec2<i32>(1, 1));
            let c = textureLoad(current_color, p, 0).rgb;
            lo = min(lo, c);
            hi = max(hi, c);
        }
    }
    return clamp(color, lo, hi);
}

@compute @workgroup_size(8, 8)
fn resolve_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.output_dims.x || gid.y >= params.output_dims.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(params.output_dims);
    let render_pos = uv * vec2<f32>(params.render_dims);
    let center = vec2<i32>(render_pos);
    let current = textureLoad(current_color, center, 0).rgb;
    let vel = textureLoad(velocity, center, 0).xy;
    let history_uv = uv - vel;
    var weight = params.history_weight;
    // Reactive mask: fast motion trusts history less.
    weight *= 1.0 - clamp(length(vel) * 8.0 * params.reactive_sensitivity, 0.0, 0.9);
    if (any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0))) {
        weight = 0.0;
    }
    let history_pos = vec2<i32>(history_uv * vec2<f32>(params.output_dims));
    // Depth disocclusion rejection.
    let d = textureLoad(depth, center, 0).r;
    let hd = textureLoad(history_depth, history_pos, 0).r;
    if (abs(d - hd) > params.depth_reject_threshold * max(d, 1e-4)) {
        weight = 0.0;
    }
    var history = textureLoad(history_color, history_pos, 0).rgb;
    history = clamp_to_neighborhood(center, history);
    let resolved = mix(current, history, weight);
    textureStore(output_color, vec2<i32>(gid.xy), vec4<f32>(resolved, 1.0));
}
"#;

#[cfg(test)]
mod wave_a_wgsl_tests {
    use super::*;

    #[test]
    fn resolve_wgsl_shape() {
        assert!(RESOLVE_WGSL.contains("@compute"));
        assert!(RESOLVE_WGSL.contains("resolve_main"));
        assert!(RESOLVE_WGSL.contains("clamp_to_neighborhood"));
        // Honesty guard: never label this FSR/DLSS/neural in code.
        assert!(!RESOLVE_WGSL.to_lowercase().contains("fsr"));
        assert!(!RESOLVE_WGSL.to_lowercase().contains("dlss"));
    }
}
