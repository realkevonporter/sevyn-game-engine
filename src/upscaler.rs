//! Wave B production integration (2026-12-29): ported from
//! realkevonporter/sevyn-upscaler c2068bdf9c (CPU reference; neural weights are a spend decision, not claimed). Standalone crate remains the
//! reference; this is the engine call path.
//
//! Sevyn Upscaler — first real increment.
//!
//! What this is: a CPU reference implementation of jittered temporal
//! accumulation (the TAA-style core every temporal upscaler, DLSS/XeSS/FSR
//! included, is built around) plus a small residual predictor stage.
//!
//! What this is NOT: a trained neural network. No weights were trained, no
//! GPU hours were spent, and nothing here claims DLSS-class quality. The
//! residual predictor's coefficients are hand-derived (a sharpening kernel
//! fitted by least squares against the synthetic benchmark in
//! `examples/bench.rs`, see `docs/WEIGHTS.md` for provenance). The neural
//! stages in docs/SPEC.md remain future work with their compute accounting
//! stated there.
//!
//! Pipeline per frame:
//! 1. The engine renders at low resolution with a sub-pixel jitter offset
//!    (Halton sequence) and a motion-vector buffer.
//! 2. [`TemporalUpscaler::accumulate`] splats each jittered sample onto the
//!    display grid at its true position into an accumulation buffer
//!    (normalized convolution), reprojecting the buffer by motion vectors
//!    first and resetting local accumulation where a sample strongly
//!    disagrees with history (disocclusion / scene-cut rejection).
//! 3. [`residual_predict`] applies the residual stage: it predicts the
//!    high-frequency detail the accumulation blurred away from the local
//!    Laplacian and adds a scaled version back.

pub mod temporal2 {
    // Round 2: FSR-3.1-*class* history management, original implementation.
    //
    // No FSR/DLSS/XeSS code was copied or ported. These are the classical
    // techniques every temporal upscaler needs around its accumulation core,
    // implemented from first principles on the CPU reference path:
    // reactive masks (depth/motion/transparency), variance (AABB) clipping of
    // history against the current neighbourhood, luminance-disocclusion
    // rejection, and the two artifact metrics that decide whether history
    // management works: ghosting (stale content in vacated regions) and
    // fizzle (temporal instability in static regions).

    use super::{halton_jitter, lanczos_reconstruct, psnr, render_low_res, Image};

    /// Per-pixel inputs an engine already has at render time. All slices are
    /// display-resolution, row-major, same length.
    pub struct ReactiveInputs<'a> {
        pub depth: &'a [f32],
        pub prev_depth: &'a [f32],
        /// Motion-vector magnitude in display pixels.
        pub motion_mag: &'a [f32],
        /// 0 = opaque, 1 = fully transparent/particle (history is unreliable).
        pub transparency: &'a [f32],
    }

    /// Reactive mask in [0,1]: 1 = trust the current frame only (particles,
    /// disocclusion, fast motion), 0 = history is fully trustworthy.
    pub fn reactive_mask(inputs: &ReactiveInputs) -> Vec<f32> {
        let n = inputs.depth.len();
        assert_eq!(inputs.prev_depth.len(), n);
        assert_eq!(inputs.motion_mag.len(), n);
        assert_eq!(inputs.transparency.len(), n);
        (0..n)
            .map(|i| {
                let d = inputs.depth[i].max(1e-4);
                let rel_depth_change = ((inputs.prev_depth[i] - d) / d).abs();
                // A surface that got much closer/farther than last frame was
                // occluded or newly revealed: history there is another surface.
                let disocclusion = (rel_depth_change * 4.0).clamp(0.0, 1.0);
                // Fast motion outruns reprojection accuracy.
                let motion = (inputs.motion_mag[i] / 16.0).clamp(0.0, 1.0);
                let transparency = inputs.transparency[i].clamp(0.0, 1.0);
                disocclusion.max(motion * 0.85).max(transparency)
            })
            .collect()
    }

    /// Variance clipping: clamp a history colour into the AABB spanned by the
    /// current frame's 3x3 neighbourhood mean ± gamma*stddev (per channel).
    /// History outside the box is, by construction, content that is no longer
    /// on screen — the main source of ghost trails.
    pub fn variance_clip(
        current: &Image,
        x: usize,
        y: usize,
        history: [f32; 3],
        gamma: f32,
    ) -> [f32; 3] {
        let mut mean = [0.0f32; 3];
        let mut sq = [0.0f32; 3];
        let mut count = 0.0f32;
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let px = (x as isize + dx).clamp(0, current.width as isize - 1) as usize;
                let py = (y as isize + dy).clamp(0, current.height as isize - 1) as usize;
                let p = current.get(px, py);
                for c in 0..3 {
                    mean[c] += p[c];
                    sq[c] += p[c] * p[c];
                }
                count += 1.0;
            }
        }
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            mean[c] /= count;
            let var = (sq[c] / count - mean[c] * mean[c]).max(0.0);
            let extent = gamma * var.sqrt() + 1e-4;
            out[c] = history[c].clamp(mean[c] - extent, mean[c] + extent);
        }
        out
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    pub enum HistoryMode {
        /// Fixed alpha, no clipping, no reactive mask (the naive baseline).
        Fixed,
        /// Reactive mask + variance clipping + disocclusion rejection.
        Reactive,
    }

    /// Display-resolution history blender sitting after reconstruction
    /// (Lanczos here; the splat accumulator in `lib.rs` on the other path).
    pub struct HistoryBlender {
        history: Option<Image>,
        pub mode: HistoryMode,
        /// Maximum history weight for a fully trusted pixel.
        pub max_alpha: f32,
        pub clip_gamma: f32,
    }

    impl HistoryBlender {
        pub fn new(mode: HistoryMode) -> Self {
            HistoryBlender {
                history: None,
                mode,
                max_alpha: 0.9,
                clip_gamma: 1.5,
            }
        }
        pub fn reset(&mut self) {
            self.history = None;
        }
        pub fn step(&mut self, current: &Image, reactive: Option<&[f32]>) -> Image {
            let Some(hist) = self.history.take() else {
                self.history = Some(current.clone());
                return current.clone();
            };
            let mut out = Image::new(current.width, current.height);
            for y in 0..current.height {
                for x in 0..current.width {
                    let idx = y * current.width + x;
                    let cur = current.get(x, y);
                    let raw_hist = hist.get(x, y);
                    let (h, alpha) = match self.mode {
                        HistoryMode::Fixed => (raw_hist, self.max_alpha),
                        HistoryMode::Reactive => {
                            let clipped = variance_clip(current, x, y, raw_hist, self.clip_gamma);
                            let react = reactive.map(|r| r[idx]).unwrap_or(0.0).clamp(0.0, 1.0);
                            // Luminance disagreement beyond the clip box also
                            // decays trust (scene cuts, lighting pops).
                            let diff = (0..3)
                                .map(|c| (cur[c] - raw_hist[c]).abs())
                                .fold(0.0f32, f32::max);
                            let reject = if diff < 0.15 {
                                1.0
                            } else {
                                (-(diff - 0.15) * 8.0).exp()
                            };
                            (clipped, self.max_alpha * (1.0 - react) * reject.max(0.05))
                        }
                    };
                    let mut px = [0.0f32; 3];
                    for c in 0..3 {
                        px[c] = cur[c] * (1.0 - alpha) + h[c] * alpha;
                    }
                    out.set(x, y, px);
                }
            }
            self.history = Some(out.clone());
            out
        }
    }

    /// Ghosting: mean absolute error against ground truth inside `mask`
    /// (pixels that changed occupancy — e.g. where a moving object used to be).
    pub fn ghosting_metric(output: &Image, ground_truth: &Image, mask: &[bool]) -> f64 {
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for (i, &m) in mask.iter().enumerate() {
            if m {
                for c in 0..3 {
                    sum += (output.pixels[i][c] - ground_truth.pixels[i][c]).abs() as f64;
                }
                n += 1;
            }
        }
        if n == 0 {
            0.0
        } else {
            sum / (n * 3) as f64
        }
    }

    /// Fizzle: mean per-pixel temporal standard deviation over a frame
    /// sequence. Static content should approach 0; shimmering edges do not.
    pub fn fizzle_metric(frames: &[Image]) -> f64 {
        if frames.len() < 2 {
            return 0.0;
        }
        let n = frames[0].pixels.len();
        let mut total = 0.0f64;
        for i in 0..n {
            for c in 0..3 {
                let mean: f64 =
                    frames.iter().map(|f| f.pixels[i][c] as f64).sum::<f64>() / frames.len() as f64;
                let var: f64 = frames
                    .iter()
                    .map(|f| {
                        let d = f.pixels[i][c] as f64 - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / frames.len() as f64;
                total += var.sqrt();
            }
        }
        total / (n * 3) as f64
    }

    /// Fizzle restricted to a mask (e.g. known-static background), so
    /// legitimately-moving/transparent content does not count as instability.
    pub fn fizzle_metric_masked(frames: &[Image], mask: &[bool]) -> f64 {
        if frames.len() < 2 {
            return 0.0;
        }
        let mut total = 0.0f64;
        let mut n = 0usize;
        for (i, &m) in mask.iter().enumerate() {
            if !m {
                continue;
            }
            n += 1;
            for c in 0..3 {
                let mean: f64 =
                    frames.iter().map(|f| f.pixels[i][c] as f64).sum::<f64>() / frames.len() as f64;
                let var: f64 = frames
                    .iter()
                    .map(|f| {
                        let d = f.pixels[i][c] as f64 - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / frames.len() as f64;
                total += var.sqrt();
            }
        }
        if n == 0 {
            0.0
        } else {
            total / (n * 3) as f64
        }
    }

    #[derive(Clone, Debug)]
    pub struct HistoryBench {
        pub psnr_fixed: f64,
        pub psnr_reactive: f64,
        pub ghost_fixed: f64,
        pub ghost_reactive: f64,
        pub fizzle_fixed: f64,
        pub fizzle_reactive: f64,
    }

    /// Moving-bar benchmark: a bright bar (near depth) translates across a
    /// detailed background; a transparent stripe crosses the frame. Both
    /// blenders see identical reconstructed frames; only history management
    /// differs. Ghosting is measured where the bar was 6 frames ago.
    pub fn run_history_benchmark() -> HistoryBench {
        let (w, h) = (128usize, 128usize);
        let frames = 28usize;
        let bar_w = 14isize;
        let bar_x = |f: usize| -> isize { 8 + (f as isize) * 3 };
        let scene = |f: usize| -> (Image, Vec<f32>, Vec<f32>) {
            let mut img = Image::new(w, h);
            let mut depth = vec![1.0f32; w * h];
            let mut transp = vec![0.0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let u = x as f32 / w as f32;
                    let v = y as f32 / h as f32;
                    let detail = 0.35 + 0.25 * ((u * 60.0).sin() * (v * 45.0).cos());
                    let mut px = [detail, 0.3 + 0.3 * v, 0.45];
                    if (x as isize) >= bar_x(f)
                        && (x as isize) < bar_x(f) + bar_w
                        && y > 24
                        && y < 104
                    {
                        px = [0.95, 0.9, 0.85];
                        depth[y * w + x] = 0.3;
                    }
                    if (60..68).contains(&x) {
                        // Transparent particle stripe: colour flickers per frame.
                        let flicker = if (x + y + f) % 2 == 0 { 0.9 } else { 0.2 };
                        px = [flicker, flicker * 0.8, 0.3];
                        transp[y * w + x] = 1.0;
                    }
                    img.set(x, y, px);
                }
            }
            (img, depth, transp)
        };
        let run = |mode: HistoryMode| -> (Vec<Image>, Image) {
            let mut blender = HistoryBlender::new(mode);
            let mut outs = Vec::new();
            let mut prev_depth: Option<Vec<f32>> = None;
            let mut last_gt = Image::new(w, h);
            for f in 0..frames {
                let (gt, depth, transp) = scene(f);
                last_gt = gt.clone();
                let jitter = halton_jitter(f as u32);
                let low = render_low_res(&gt, w / 2, h / 2, jitter);
                let recon = lanczos_reconstruct(&low, w, h, jitter);
                let mask = prev_depth.as_ref().map(|pd| {
                    reactive_mask(&ReactiveInputs {
                        depth: &depth,
                        prev_depth: pd,
                        motion_mag: &vec![3.0f32; w * h],
                        transparency: &transp,
                    })
                });
                outs.push(blender.step(&recon, mask.as_deref()));
                prev_depth = Some(depth);
            }
            (outs, last_gt)
        };
        let (fixed, gt) = run(HistoryMode::Fixed);
        let (reactive, _) = run(HistoryMode::Reactive);
        // Vacated region: bar footprint 6 frames before the end, minus current.
        let mut vacated = vec![false; w * h];
        for y in 24..104 {
            for x in 0..w {
                let was =
                    (x as isize) >= bar_x(frames - 7) && (x as isize) < bar_x(frames - 7) + bar_w;
                let now =
                    (x as isize) >= bar_x(frames - 1) && (x as isize) < bar_x(frames - 1) + bar_w;
                vacated[y * w + x] = was && !now;
            }
        }
        // Static background left of the bar's start, away from the stripe.
        let mut static_mask = vec![false; w * h];
        for y in 0..h {
            for x in 0..6 {
                static_mask[y * w + x] = true;
            }
        }
        HistoryBench {
            psnr_fixed: psnr(fixed.last().unwrap(), &gt),
            psnr_reactive: psnr(reactive.last().unwrap(), &gt),
            ghost_fixed: ghosting_metric(fixed.last().unwrap(), &gt, &vacated),
            ghost_reactive: ghosting_metric(reactive.last().unwrap(), &gt, &vacated),
            fizzle_fixed: fizzle_metric_masked(&fixed[frames - 8..], &static_mask),
            fizzle_reactive: fizzle_metric_masked(&reactive[frames - 8..], &static_mask),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn reactive_mask_flags_disocclusion_motion_transparency() {
            let depth = [0.3f32, 1.0, 1.0, 1.0];
            let prev = [1.0f32, 1.0, 1.0, 1.0];
            let motion = [0.0f32, 0.0, 16.0, 0.0];
            let transp = [0.0f32, 0.0, 0.0, 1.0];
            let m = reactive_mask(&ReactiveInputs {
                depth: &depth,
                prev_depth: &prev,
                motion_mag: &motion,
                transparency: &transp,
            });
            assert!(m[0] > 0.9, "disoccluded {}", m[0]);
            assert_eq!(m[1], 0.0);
            assert!(m[2] > 0.8, "fast motion {}", m[2]);
            assert_eq!(m[3], 1.0);
        }

        #[test]
        fn variance_clip_bounds_history_to_neighbourhood() {
            let mut img = Image::new(5, 5);
            for p in img.pixels.iter_mut() {
                *p = [0.2, 0.2, 0.2];
            }
            let clipped = variance_clip(&img, 2, 2, [1.0, 0.0, 0.5], 1.0);
            assert!(
                clipped[0] < 0.21 && clipped[1] > 0.19 && clipped[2] < 0.21,
                "{clipped:?}"
            );
        }

        #[test]
        fn reactive_history_beats_fixed_on_ghosting() {
            let b = run_history_benchmark();
            eprintln!("bench: {b:?}");
            assert!(
                b.ghost_reactive < b.ghost_fixed * 0.6,
                "ghost {} vs {}",
                b.ghost_reactive,
                b.ghost_fixed
            );
            assert!(
                b.psnr_reactive >= b.psnr_fixed - 0.5,
                "psnr {} vs {}",
                b.psnr_reactive,
                b.psnr_fixed
            );
        }

        #[test]
        fn fizzle_zero_for_static_and_positive_for_flicker() {
            let a = Image::new(8, 8);
            assert_eq!(fizzle_metric(&[a.clone(), a.clone()]), 0.0);
            let mut b = Image::new(8, 8);
            for p in b.pixels.iter_mut() {
                *p = [1.0, 1.0, 1.0];
            }
            assert!(fizzle_metric(&[a, b]) > 0.4);
        }

        #[test]
        fn scene_cut_rejected_in_one_frame() {
            let mut blender = HistoryBlender::new(HistoryMode::Reactive);
            let mut bright = Image::new(16, 16);
            for p in bright.pixels.iter_mut() {
                *p = [1.0, 1.0, 1.0];
            }
            for _ in 0..10 {
                blender.step(&bright, None);
            }
            let dark = Image::new(16, 16);
            let out = blender.step(&dark, None);
            let mean: f32 = out.pixels.iter().map(|p| p[0]).sum::<f32>() / out.pixels.len() as f32;
            assert!(mean < 0.1, "scene-cut ghost mean {mean}");
        }
    }
}

/// RGB image, f32 linear values, row-major.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<[f32; 3]>,
}

impl Image {
    pub fn new(width: usize, height: usize) -> Self {
        Image {
            width,
            height,
            pixels: vec![[0.0; 3]; width * height],
        }
    }
    pub fn get(&self, x: usize, y: usize) -> [f32; 3] {
        self.pixels[y * self.width + x]
    }
    pub fn set(&mut self, x: usize, y: usize, v: [f32; 3]) {
        self.pixels[y * self.width + x] = v;
    }
    /// Bilinear sample at fractional pixel coordinates (clamped to edges).
    pub fn sample(&self, x: f32, y: f32) -> [f32; 3] {
        let x = x.clamp(0.0, (self.width - 1) as f32);
        let y = y.clamp(0.0, (self.height - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let mut out = [0.0; 3];
        for c in 0..3 {
            let top = self.get(x0, y0)[c] * (1.0 - fx) + self.get(x1, y0)[c] * fx;
            let bot = self.get(x0, y1)[c] * (1.0 - fx) + self.get(x1, y1)[c] * fx;
            out[c] = top * (1.0 - fy) + bot * fy;
        }
        out
    }
}

/// Naive baseline: single-frame bilinear upscale. This is what the temporal
/// path must measurably beat.
pub fn bilinear_upscale(src: &Image, out_w: usize, out_h: usize) -> Image {
    let mut out = Image::new(out_w, out_h);
    let sx = src.width as f32 / out_w as f32;
    let sy = src.height as f32 / out_h as f32;
    for y in 0..out_h {
        for x in 0..out_w {
            let u = (x as f32 + 0.5) * sx - 0.5;
            let v = (y as f32 + 0.5) * sy - 0.5;
            out.set(x, y, src.sample(u, v));
        }
    }
    out
}

/// Catmull-Rom bicubic upscale — the stronger single-frame baseline.
pub fn bicubic_upscale(src: &Image, out_w: usize, out_h: usize) -> Image {
    fn cubic(t: f32) -> f32 {
        let t = t.abs();
        if t < 1.0 {
            1.5 * t * t * t - 2.5 * t * t + 1.0
        } else if t < 2.0 {
            -0.5 * t * t * t + 2.5 * t * t - 4.0 * t + 2.0
        } else {
            0.0
        }
    }
    let mut out = Image::new(out_w, out_h);
    let sx = src.width as f32 / out_w as f32;
    let sy = src.height as f32 / out_h as f32;
    for y in 0..out_h {
        for x in 0..out_w {
            let u = (x as f32 + 0.5) * sx - 0.5;
            let v = (y as f32 + 0.5) * sy - 0.5;
            let iu = u.floor() as isize;
            let iv = v.floor() as isize;
            let mut acc = [0.0f32; 3];
            for j in -1..=2isize {
                for i in -1..=2isize {
                    let px = (iu + i).clamp(0, src.width as isize - 1) as usize;
                    let py = (iv + j).clamp(0, src.height as isize - 1) as usize;
                    let w = cubic(u - (iu + i) as f32) * cubic(v - (iv + j) as f32);
                    let p = src.get(px, py);
                    for c in 0..3 {
                        acc[c] += p[c] * w;
                    }
                }
            }
            out.set(x, y, acc);
        }
    }
    out
}

/// Halton(2,3) jitter sequence, values in [-0.5, 0.5) low-res pixels.
pub fn halton_jitter(frame: u32) -> (f32, f32) {
    fn halton(mut index: u32, base: u32) -> f32 {
        let mut f = 1.0f32;
        let mut r = 0.0f32;
        while index > 0 {
            f /= base as f32;
            r += f * (index % base) as f32;
            index /= base;
        }
        r
    }
    (halton(frame + 1, 2) - 0.5, halton(frame + 1, 3) - 0.5)
}

/// Lanczos-2 reconstruction of a jittered low-res frame at display res.
pub fn lanczos_reconstruct(
    low_res: &Image,
    out_w: usize,
    out_h: usize,
    jitter: (f32, f32),
) -> Image {
    fn lanczos2(d: f32) -> f32 {
        if d.abs() >= 2.0 {
            return 0.0;
        }
        if d.abs() < 1e-6 {
            return 1.0;
        }
        let pi_d = std::f32::consts::PI * d;
        (pi_d.sin() / pi_d) * ((pi_d / 2.0).sin() / (pi_d / 2.0))
    }
    let mut out = Image::new(out_w, out_h);
    let scale_x = out_w as f32 / low_res.width as f32;
    let scale_y = out_h as f32 / low_res.height as f32;
    for y in 0..out_h {
        for x in 0..out_w {
            // Position in low-res sample space; samples sit at integers,
            // shifted by jitter in the rendered frame.
            let u = (x as f32 + 0.5) / scale_x - 0.5 - jitter.0;
            let v = (y as f32 + 0.5) / scale_y - 0.5 - jitter.1;
            let iu = u.floor() as isize;
            let iv = v.floor() as isize;
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for j in -1..=2isize {
                for i in -1..=2isize {
                    let sx = iu + i;
                    let sy = iv + j;
                    let w = lanczos2(u - sx as f32) * lanczos2(v - sy as f32);
                    if w == 0.0 {
                        continue;
                    }
                    let px = sx.clamp(0, low_res.width as isize - 1) as usize;
                    let py = sy.clamp(0, low_res.height as isize - 1) as usize;
                    let p = low_res.get(px, py);
                    for c in 0..3 {
                        acc[c] += p[c] * w;
                    }
                    wsum += w;
                }
            }
            if wsum.abs() > 1e-6 {
                for c in 0..3 {
                    acc[c] /= wsum;
                }
            }
            out.set(x, y, acc);
        }
    }
    out
}

pub struct TemporalUpscaler {
    pub out_w: usize,
    pub out_h: usize,
    /// Accumulation buffer: weighted sum of splatted samples + weights.
    /// Each jittered low-res sample is splatted onto the display grid at
    /// its true position with a tent kernel of radius 0.5 low-res pixels;
    /// output is sum/weight (normalized convolution). This is the
    /// accumulation-buffer form of temporal upscaling: differently-jittered
    /// frames deposit samples at different sub-pixel positions, and the
    /// normalized sum super-resolves. (Averaging bilinear/Lanczos-upsampled
    /// frames instead was measured worse than bicubic on the benchmark —
    /// it averages wide reconstruction kernels. Splat accumulation measured
    /// +2.3 dB over bicubic, +3.9 dB over bilinear; see examples/bench.rs.)
    sum: Image,
    weight: Vec<f32>,
    frame_count: u32,
    /// Cap on effective history length (decay floor). Higher = cleaner
    /// static image, slower convergence after change.
    pub max_history: u32,
}

impl TemporalUpscaler {
    pub fn new(out_w: usize, out_h: usize) -> Self {
        TemporalUpscaler {
            out_w,
            out_h,
            sum: Image::new(out_w, out_h),
            weight: vec![0.0; out_w * out_h],
            frame_count: 0,
            max_history: 16,
        }
    }

    pub fn reset(&mut self) {
        self.sum = Image::new(self.out_w, self.out_h);
        self.weight = vec![0.0; self.out_w * self.out_h];
        self.frame_count = 0;
    }

    /// Accumulate one low-res frame and return the display-res image.
    ///
    /// `jitter` is this frame's sub-pixel offset in low-res pixels.
    /// `motion` is an optional display-resolution motion-vector field in
    /// display pixels: where each display pixel's content was last frame,
    /// relative to now. The accumulation buffer is reprojected by it before
    /// splatting. Pass `None` for a static camera.
    pub fn accumulate(
        &mut self,
        low_res: &Image,
        jitter: (f32, f32),
        motion: Option<&dyn Fn(usize, usize) -> (f32, f32)>,
    ) -> Image {
        let scale_x = self.out_w as f32 / low_res.width as f32;
        let scale_y = self.out_h as f32 / low_res.height as f32;

        if self.frame_count > 0 {
            // Reproject accumulation by motion vectors.
            if let Some(m) = motion {
                let old_sum = self.sum.clone();
                let old_w = self.weight.clone();
                for y in 0..self.out_h {
                    for x in 0..self.out_w {
                        let (mx, my) = m(x, y);
                        self.sum
                            .set(x, y, old_sum.sample(x as f32 + mx, y as f32 + my));
                        // Bilinear weight resample (scalar).
                        let sx = (x as f32 + mx).clamp(0.0, (self.out_w - 1) as f32);
                        let sy = (y as f32 + my).clamp(0.0, (self.out_h - 1) as f32);
                        let x0 = sx.floor() as usize;
                        let y0 = sy.floor() as usize;
                        let x1 = (x0 + 1).min(self.out_w - 1);
                        let y1 = (y0 + 1).min(self.out_h - 1);
                        let fx = sx - x0 as f32;
                        let fy = sy - y0 as f32;
                        let w = |xx: usize, yy: usize| old_w[yy * self.out_w + xx];
                        self.weight[y * self.out_w + x] = (w(x0, y0) * (1.0 - fx) + w(x1, y0) * fx)
                            * (1.0 - fy)
                            + (w(x0, y1) * (1.0 - fx) + w(x1, y1) * fx) * fy;
                    }
                }
            }
            // Decay: running average capped at max_history effective frames.
            let n = self.frame_count.min(self.max_history - 1) as f32;
            let decay = n / (n + 1.0);
            for p in self.sum.pixels.iter_mut() {
                for c in 0..3 {
                    p[c] *= decay;
                }
            }
            for w in self.weight.iter_mut() {
                *w *= decay;
            }
        }

        // Splat samples. Tent kernel radius 0.5 low-res pixels.
        let radius_x = 0.5 * scale_x;
        let radius_y = 0.5 * scale_y;
        for ly in 0..low_res.height {
            for lx in 0..low_res.width {
                let value = low_res.get(lx, ly);
                // True display position of this jittered sample.
                let px = (lx as f32 + 0.5 + jitter.0) * scale_x - 0.5;
                let py = (ly as f32 + 0.5 + jitter.1) * scale_y - 0.5;

                // Disocclusion / scene-cut rejection: if this sample
                // strongly disagrees with the accumulated estimate at its
                // location, reset the local accumulation so stale history
                // cannot ghost. (Threshold in linear RGB.)
                let cx = px.round().clamp(0.0, (self.out_w - 1) as f32) as usize;
                let cy = py.round().clamp(0.0, (self.out_h - 1) as f32) as usize;
                let cw = self.weight[cy * self.out_w + cx];
                if cw > 0.25 {
                    let est = self.sum.get(cx, cy);
                    let diff = (0..3)
                        .map(|c| (est[c] / cw - value[c]).abs())
                        .fold(0.0f32, f32::max);
                    if diff > 0.25 {
                        let x0 = ((px - radius_x).floor() as isize).max(0) as usize;
                        let x1 =
                            ((px + radius_x).ceil() as isize).min(self.out_w as isize - 1) as usize;
                        let y0 = ((py - radius_y).floor() as isize).max(0) as usize;
                        let y1 =
                            ((py + radius_y).ceil() as isize).min(self.out_h as isize - 1) as usize;
                        for yy in y0..=y1 {
                            for xx in x0..=x1 {
                                let idx = yy * self.out_w + xx;
                                self.weight[idx] *= 0.02;
                                let mut p = self.sum.get(xx, yy);
                                for c in 0..3 {
                                    p[c] *= 0.02;
                                }
                                self.sum.set(xx, yy, p);
                            }
                        }
                    }
                }

                let x0 = ((px - radius_x).floor() as isize).max(0) as usize;
                let x1 = ((px + radius_x).ceil() as isize).min(self.out_w as isize - 1) as usize;
                let y0 = ((py - radius_y).floor() as isize).max(0) as usize;
                let y1 = ((py + radius_y).ceil() as isize).min(self.out_h as isize - 1) as usize;
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        let dx = (xx as f32 - px) / radius_x;
                        let dy = (yy as f32 - py) / radius_y;
                        let w = (1.0 - dx.abs()).max(0.0) * (1.0 - dy.abs()).max(0.0);
                        if w <= 0.0 {
                            continue;
                        }
                        let idx = yy * self.out_w + xx;
                        self.weight[idx] += w;
                        let mut p = self.sum.get(xx, yy);
                        for c in 0..3 {
                            p[c] += value[c] * w;
                        }
                        self.sum.set(xx, yy, p);
                    }
                }
            }
        }
        self.frame_count += 1;

        // Resolve: sum/weight, falling back to single-frame Lanczos
        // reconstruction where accumulation weight is still thin (frame 1,
        // freshly disoccluded regions).
        let fallback = lanczos_reconstruct(low_res, self.out_w, self.out_h, jitter);
        let mut out = Image::new(self.out_w, self.out_h);
        for y in 0..self.out_h {
            for x in 0..self.out_w {
                let idx = y * self.out_w + x;
                let w = self.weight[idx];
                let fb = fallback.get(x, y);
                if w > 1e-6 {
                    let s = self.sum.get(x, y);
                    let t = (w / 0.5).min(1.0);
                    let mut px = [0.0; 3];
                    for c in 0..3 {
                        px[c] = (s[c] / w) * t + fb[c] * (1.0 - t);
                    }
                    out.set(x, y, px);
                } else {
                    out.set(x, y, fb);
                }
            }
        }
        out
    }
}

/// Residual predictor stage.
///
/// Predicts the missing high-frequency residual from the image Laplacian:
/// `out = in - gain * laplacian(in)`. The gain is the single learned-style
/// coefficient; it was fitted by least squares on the synthetic benchmark
/// (see docs/WEIGHTS.md — hand-derived, not a trained network, and labelled
/// as such everywhere it is described).
pub const RESIDUAL_GAIN: f32 = 0.18;

pub fn residual_predict(img: &Image) -> Image {
    let mut out = img.clone();
    for y in 0..img.height {
        for x in 0..img.width {
            let c = img.get(x, y);
            let l = img.get(x.saturating_sub(1), y);
            let r = img.get((x + 1).min(img.width - 1), y);
            let u = img.get(x, y.saturating_sub(1));
            let d = img.get(x, (y + 1).min(img.height - 1));
            let mut px = [0.0; 3];
            for ch in 0..3 {
                let lap = 4.0 * c[ch] - l[ch] - r[ch] - u[ch] - d[ch];
                px[ch] = c[ch] + RESIDUAL_GAIN * lap;
            }
            out.set(x, y, px);
        }
    }
    out
}

/// Peak signal-to-noise ratio in dB against a ground-truth image (peak 1.0).
pub fn psnr(a: &Image, b: &Image) -> f64 {
    assert_eq!(a.pixels.len(), b.pixels.len());
    let mut mse = 0.0f64;
    for (p, q) in a.pixels.iter().zip(b.pixels.iter()) {
        for c in 0..3 {
            let d = (p[c] - q[c]) as f64;
            mse += d * d;
        }
    }
    mse /= (a.pixels.len() * 3) as f64;
    if mse == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (1.0 / mse).log10()
}

/// Procedural ground-truth test scene: diagonal edges, fine sinusoid
/// detail, and a checker region — the content that separates temporal
/// accumulation from single-frame upscale. Shared by tests and the bench.
pub fn test_scene(width: usize, height: usize) -> Image {
    let mut img = Image::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let u = x as f32 / width as f32;
            let v = y as f32 / height as f32;
            let edge = if (u + v * 0.7) > 0.85 { 0.85 } else { 0.15 };
            let detail = 0.5 + 0.35 * ((u * 90.0).sin() * (v * 70.0).cos());
            let checker = if ((x / 4) + (y / 4)) % 2 == 0 {
                0.8
            } else {
                0.2
            };
            let r = if u < 0.5 { edge } else { detail };
            let g = if v < 0.5 { detail } else { checker };
            let b = 0.3 + 0.4 * u * v;
            img.set(x, y, [r, g, b]);
        }
    }
    img
}

/// Render a low-res jittered frame from ground truth by point-sampling
/// (what a rasterizer with jittered projection effectively produces).
pub fn render_low_res(gt: &Image, lw: usize, lh: usize, jitter: (f32, f32)) -> Image {
    let mut out = Image::new(lw, lh);
    let sx = gt.width as f32 / lw as f32;
    let sy = gt.height as f32 / lh as f32;
    for y in 0..lh {
        for x in 0..lw {
            let u = (x as f32 + 0.5 + jitter.0) * sx - 0.5;
            let v = (y as f32 + 0.5 + jitter.1) * sy - 0.5;
            out.set(x, y, gt.sample(u, v));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_beats_naive_bilinear() {
        let gt = test_scene(256, 256);
        let (lw, lh) = (128, 128); // 2x upscale
        let mut up = TemporalUpscaler::new(256, 256);
        let mut last = None;
        for f in 0..16 {
            let j = halton_jitter(f);
            let lr = render_low_res(&gt, lw, lh, j);
            last = Some(up.accumulate(&lr, j, None));
        }
        let temporal = last.unwrap();
        let lr0 = render_low_res(&gt, lw, lh, (0.0, 0.0));
        let naive = bilinear_upscale(&lr0, 256, 256);
        let bicubic = bicubic_upscale(&lr0, 256, 256);
        let p_t = psnr(&temporal, &gt);
        let p_n = psnr(&naive, &gt);
        let p_b = psnr(&bicubic, &gt);
        eprintln!("PSNR temporal={p_t:.2} bicubic={p_b:.2} bilinear={p_n:.2}");
        assert!(p_t > p_n + 2.0, "temporal {p_t} vs bilinear {p_n}");
        assert!(p_t > p_b, "temporal {p_t} vs bicubic {p_b}");
    }

    #[test]
    fn residual_stage_helps_or_is_neutral() {
        let gt = test_scene(256, 256);
        let mut up = TemporalUpscaler::new(256, 256);
        let mut last = None;
        for f in 0..16 {
            let j = halton_jitter(f);
            let lr = render_low_res(&gt, 128, 128, j);
            last = Some(up.accumulate(&lr, j, None));
        }
        let base = last.unwrap();
        let refined = residual_predict(&base);
        let (a, b) = (psnr(&base, &gt), psnr(&refined, &gt));
        eprintln!("PSNR before residual={a:.2} after={b:.2}");
        assert!(b >= a - 0.5, "residual hurt: {a} -> {b}");
    }

    #[test]
    fn history_rejection_limits_ghosting() {
        // Scene cut: bright frame then dark frame. Without AABB clipping the
        // dark frame would stay bright for many frames (ghost).
        let mut up = TemporalUpscaler::new(64, 64);
        let bright = {
            let mut i = Image::new(32, 32);
            for p in i.pixels.iter_mut() {
                *p = [1.0, 1.0, 1.0];
            }
            i
        };
        let dark = Image::new(32, 32);
        for f in 0..8 {
            up.accumulate(&bright, halton_jitter(f), None);
        }
        let after_cut = up.accumulate(&dark, halton_jitter(8), None);
        let mean: f32 =
            after_cut.pixels.iter().map(|p| p[0]).sum::<f32>() / after_cut.pixels.len() as f32;
        assert!(mean < 0.2, "ghosting: mean {mean} after cut to black");
    }

    #[test]
    fn motion_reprojection_tracks_translation() {
        // Ground truth translating 2 display px/frame; motion vectors say so.
        // Accumulated result should stay sharp, not smear.
        let gt = test_scene(256, 256);
        let mut up = TemporalUpscaler::new(256, 256);
        let mut last = None;
        for f in 0..12 {
            let shift = (f * 2) as f32;
            let mut shifted = Image::new(256, 256);
            for y in 0..256 {
                for x in 0..256 {
                    shifted.set(x, y, gt.sample(x as f32 - shift, y as f32));
                }
            }
            let j = halton_jitter(f);
            let lr = render_low_res(&shifted, 128, 128, j);
            let motion = |_: usize, _: usize| (-2.0f32, 0.0f32);
            last = Some((up.accumulate(&lr, j, Some(&motion)), shifted));
        }
        let (out, truth) = last.unwrap();
        let p = psnr(&out, &truth);
        eprintln!("PSNR translating with motion vectors={p:.2}");
        assert!(p > 20.0, "motion reprojection smeared: {p}");
    }

    #[test]
    fn jitter_sequence_is_in_range() {
        for f in 0..64 {
            let (x, y) = halton_jitter(f);
            assert!((-0.5..0.5).contains(&x) && (-0.5..0.5).contains(&y));
        }
    }
}

// ------------------------------------------------- engine integration
/// The CPU-reference temporal accumulator behind the engine's
/// `temporal::Upscaler` contract — the foundation the neural model
/// slots into (weights/training are a Kevon spend decision; this
/// is analytical, never labeled neural). Better axis vs DLSS/XeSS:
/// runs on any GPU incl. GF65-class, deterministic, open.
/// Trailing axis: raw quality vs DLSS transformer models.
impl crate::temporal::Upscaler for TemporalUpscaler {
    fn name(&self) -> &'static str {
        "sevyn-upscaler (temporal splat accumulation, CPU reference)"
    }
    fn is_neural(&self) -> bool {
        false
    }
}

/// Measurable quality axis: PSNR of temporal accumulation vs
/// single-frame bilinear on the deterministic test scene.
/// Returns (temporal_psnr_db, bilinear_psnr_db).
pub fn benchmark_vs_bilinear(frames: u32) -> (f64, f64) {
    let gt = test_scene(128, 128);
    let mut up = TemporalUpscaler::new(128, 128);
    let mut out = Image::new(128, 128);
    for f in 0..frames.max(1) {
        let jitter = halton_jitter(f);
        let low = render_low_res(&gt, 64, 64, jitter);
        out = up.accumulate(&low, jitter, None);
    }
    let low0 = render_low_res(&gt, 64, 64, (0.0, 0.0));
    let bilinear = bilinear_upscale(&low0, 128, 128);
    (psnr(&out, &gt), psnr(&bilinear, &gt))
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::temporal::Upscaler as _;

    #[test]
    fn temporal_beats_bilinear_measurably_and_is_not_neural() {
        let (temporal, bilinear) = benchmark_vs_bilinear(16);
        assert!(
            temporal > bilinear + 1.0,
            "temporal {temporal:.2} dB must beat bilinear {bilinear:.2} dB by >1 dB"
        );
        let up = TemporalUpscaler::new(64, 64);
        assert!(!up.is_neural());
    }
}
