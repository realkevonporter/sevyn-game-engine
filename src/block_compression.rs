//! BC/ASTC atlas transcode core: format policy plus real BC1/BC3 codecs.
//!
//! This module decides which atlas format a device tier should use and
//! provides the software BC1 (DXT1) and BC3 (DXT5) encoders/decoders used
//! to transcode RGBA8 atlas pages into GPU block-compressed payloads.
//! It has zero external dependencies and uses no licensed SDKs; the block
//! layouts are the public BC1/BC3 formats.
//!
//! # Honest limits
//!
//! - **There is no ASTC encoder in the engine yet.** ASTC atlas pages must
//!   arrive pre-encoded from the cook step; [`select_atlas_format`] only
//!   selects ASTC when the payloads are already ASTC and the knobs allow
//!   pre-encoded payloads. On an ASTC-only device without pre-encoded
//!   payloads it falls back to RGBA8 and says so in the reason string
//!   (`"rgba8-fallback-astc-no-encoder"`) rather than pretending to encode.
//! - **BC1 has no alpha.** The encoder drops the alpha channel and the
//!   decoder reports alpha 255. The encoder never emits BC1's 3-color /
//!   1-bit punch-through mode (it always forces the 4-color mode), but the
//!   decoder correctly decodes 3-color blocks produced by other encoders,
//!   including the transparent-black fourth entry.
//! - **BC3 alpha** is 8 interpolated values between two endpoints (the
//!   encoder always emits the `alpha0 > alpha1` 8-value mode; the decoder
//!   also handles the 6-value + 0/255 mode from other encoders).
//! - **Quality is below BC7 and below a real ASTC encoder (astcenc).**
//!   BC1/BC3 store one RGB565 endpoint pair per 4x4 block, so smooth
//!   gradients band and high-frequency color detail is lost. The encoder
//!   minimizes plain squared error in encoded (byte) space: no perceptual
//!   weighting, no sRGB-linear error metric, no dithering. It is a solid
//!   transcode core for atlas pages, not a replacement for an offline
//!   BC7/ASTC cook where quality matters most (e.g. normal maps).
//! - No mip generation, no threading: callers parallelize per page if
//!   needed.

/// Atlas page storage format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtlasFormat {
    /// Uncompressed RGBA8, 4 bytes per pixel.
    Rgba8,
    /// BC1 / DXT1: 8 bytes per 4x4 block, no alpha.
    Bc1,
    /// BC3 / DXT5: 16 bytes per 4x4 block, interpolated alpha + BC1 color.
    Bc3,
    /// ASTC with 4x4 blocks: 16 bytes per block. Decode-side only here;
    /// payloads must arrive pre-encoded (see module docs).
    Astc4x4,
}

impl AtlasFormat {
    /// Stable lowercase label, e.g. for manifests and logs.
    pub fn label(&self) -> &'static str {
        match self {
            AtlasFormat::Rgba8 => "rgba8",
            AtlasFormat::Bc1 => "bc1",
            AtlasFormat::Bc3 => "bc3",
            AtlasFormat::Astc4x4 => "astc4x4",
        }
    }

    /// Block width in pixels (1 for uncompressed).
    pub fn block_width(&self) -> u32 {
        match self {
            AtlasFormat::Rgba8 => 1,
            AtlasFormat::Bc1 | AtlasFormat::Bc3 | AtlasFormat::Astc4x4 => 4,
        }
    }

    /// Block height in pixels (1 for uncompressed).
    pub fn block_height(&self) -> u32 {
        match self {
            AtlasFormat::Rgba8 => 1,
            AtlasFormat::Bc1 | AtlasFormat::Bc3 | AtlasFormat::Astc4x4 => 4,
        }
    }

    /// Bytes stored per block (per pixel for RGBA8).
    pub fn bytes_per_block(&self) -> usize {
        match self {
            AtlasFormat::Rgba8 => 4,
            AtlasFormat::Bc1 => 8,
            AtlasFormat::Bc3 | AtlasFormat::Astc4x4 => 16,
        }
    }

    /// Exact payload size for a `w` x `h` image. Compressed formats round
    /// each dimension up to whole blocks. Saturates at `usize::MAX` for
    /// absurd dimensions instead of overflowing.
    pub fn bytes_for(&self, w: u32, h: u32) -> usize {
        let exact = bytes_for_exact(*self, w, h);
        if exact > usize::MAX as u128 {
            usize::MAX
        } else {
            exact as usize
        }
    }

    /// Whether this format is block-compressed.
    pub fn is_compressed(&self) -> bool {
        !matches!(self, AtlasFormat::Rgba8)
    }

    /// Whether this format stores an alpha channel. BC1 does not.
    pub fn has_alpha(&self) -> bool {
        !matches!(self, AtlasFormat::Bc1)
    }
}

fn bytes_for_exact(format: AtlasFormat, w: u32, h: u32) -> u128 {
    let bw = format.block_width() as u128;
    let bh = format.block_height() as u128;
    let blocks_x = (w as u128 + bw - 1) / bw;
    let blocks_y = (h as u128 + bh - 1) / bh;
    blocks_x * blocks_y * format.bytes_per_block() as u128
}

/// Encoder effort: how many endpoint-refinement rounds run per block after
/// the initial candidate set. Higher effort only ever keeps a candidate if
/// it lowers the block's squared error, so quality is monotonic in effort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeEffort {
    Fast,
    Balanced,
    Quality,
}

impl EncodeEffort {
    /// Endpoint-refinement rounds per block (least-squares refit plus
    /// endpoint perturbations, keeping the minimum-SSE result).
    pub fn refinement_rounds(&self) -> u32 {
        match self {
            EncodeEffort::Fast => 0,
            EncodeEffort::Balanced => 3,
            EncodeEffort::Quality => 6,
        }
    }
}

/// Per-tier atlas knobs.
#[derive(Clone, Copy, Debug)]
pub struct AtlasKnobs {
    pub tier: u8,
    pub prefer_compressed: bool,
    pub effort: EncodeEffort,
    pub allow_astc_preencoded: bool,
}

impl AtlasKnobs {
    /// Default knobs for a device tier: every tier prefers compressed
    /// atlases and accepts pre-encoded ASTC payloads; effort scales with
    /// tier (0 = Fast, 1 = Balanced, 2+ = Quality).
    pub fn for_tier(tier: u8) -> Self {
        let effort = match tier {
            0 => EncodeEffort::Fast,
            1 => EncodeEffort::Balanced,
            _ => EncodeEffort::Quality,
        };
        AtlasKnobs {
            tier,
            prefer_compressed: true,
            effort,
            allow_astc_preencoded: true,
        }
    }
}

/// Result of [`select_atlas_format`]: the chosen format and a stable,
/// machine-readable reason label.
#[derive(Clone, Debug)]
pub struct FormatSelection {
    pub format: AtlasFormat,
    pub reason: &'static str,
}

/// Choose the atlas format for a device.
///
/// Policy, in order:
/// 1. Compression not preferred -> RGBA8 (`"rgba8-knob"`).
/// 2. ASTC supported, payloads already ASTC-encoded, and knobs allow
///    pre-encoded ASTC -> ASTC 4x4 (`"astc4x4-preencoded"`).
/// 3. BC supported -> BC3 transcode (`"bc3-transcode"`). BC3 rather than
///    BC1 because atlas pages carry alpha.
/// 4. ASTC supported but payloads are not pre-encoded -> RGBA8
///    (`"rgba8-fallback-astc-no-encoder"`): the engine has no ASTC encoder
///    yet, and the reason says so instead of hiding the fallback.
/// 5. No compression support -> RGBA8 (`"rgba8-fallback-no-compression"`).
pub fn select_atlas_format(
    knobs: &AtlasKnobs,
    bc_supported: bool,
    astc_supported: bool,
    payloads_preencoded_astc: bool,
) -> FormatSelection {
    if !knobs.prefer_compressed {
        return FormatSelection {
            format: AtlasFormat::Rgba8,
            reason: "rgba8-knob",
        };
    }
    if astc_supported && payloads_preencoded_astc && knobs.allow_astc_preencoded {
        return FormatSelection {
            format: AtlasFormat::Astc4x4,
            reason: "astc4x4-preencoded",
        };
    }
    if bc_supported {
        return FormatSelection {
            format: AtlasFormat::Bc3,
            reason: "bc3-transcode",
        };
    }
    if astc_supported && !payloads_preencoded_astc {
        return FormatSelection {
            format: AtlasFormat::Rgba8,
            reason: "rgba8-fallback-astc-no-encoder",
        };
    }
    FormatSelection {
        format: AtlasFormat::Rgba8,
        reason: "rgba8-fallback-no-compression",
    }
}

// ---------------------------------------------------------------------------
// RGB565 helpers
// ---------------------------------------------------------------------------

fn pack_rgb565(r: u8, g: u8, b: u8) -> u16 {
    let r5 = ((r as u32 * 31 + 127) / 255) as u16;
    let g6 = ((g as u32 * 63 + 127) / 255) as u16;
    let b5 = ((b as u32 * 31 + 127) / 255) as u16;
    (r5 << 11) | (g6 << 5) | b5
}

fn unpack_rgb565(c: u16) -> [u8; 3] {
    let r5 = ((c >> 11) & 0x1f) as u8;
    let g6 = ((c >> 5) & 0x3f) as u8;
    let b5 = (c & 0x1f) as u8;
    // Bit replication: 5 bits -> 8, 6 bits -> 8.
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

fn quantize_endpoint(e: [f32; 3]) -> u16 {
    let c = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    pack_rgb565(c(e[0]), c(e[1]), c(e[2]))
}

/// The 4-entry BC color palette for endpoints `c0 > c1` (4-color mode).
/// Interpolation rounds to nearest; the encoder evaluates candidates with
/// exactly this palette so its error model matches the decoder.
fn color_palette_4(c0: u16, c1: u16) -> [[u8; 3]; 4] {
    let a = unpack_rgb565(c0);
    let b = unpack_rgb565(c1);
    let mix = |x: u8, y: u8| ((2 * x as u32 + y as u32 + 1) / 3) as u8;
    [
        a,
        b,
        [mix(a[0], b[0]), mix(a[1], b[1]), mix(a[2], b[2])],
        [mix(b[0], a[0]), mix(b[1], a[1]), mix(b[2], a[2])],
    ]
}

// ---------------------------------------------------------------------------
// Color block encoding
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ColorBlock {
    sse: u64,
    c0: u16,
    c1: u16,
    indices: [u8; 16],
}

/// Evaluate one endpoint pair: quantize to RGB565, force 4-color ordering
/// (`c0 >= c1`; the palette set is symmetric under endpoint swap), assign
/// each pixel its nearest palette entry, and return total squared error.
fn eval_color_candidate(pixels: &[[u8; 4]; 16], e0: [f32; 3], e1: [f32; 3]) -> ColorBlock {
    let mut c0 = quantize_endpoint(e0);
    let mut c1 = quantize_endpoint(e1);
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let palette = if c0 == c1 {
        let a = unpack_rgb565(c0);
        [a, a, a, a]
    } else {
        color_palette_4(c0, c1)
    };
    let mut sse: u64 = 0;
    let mut indices = [0u8; 16];
    for (i, p) in pixels.iter().enumerate() {
        let mut best = 0usize;
        let mut best_err = u64::MAX;
        for (j, q) in palette.iter().enumerate() {
            let dr = p[0] as i32 - q[0] as i32;
            let dg = p[1] as i32 - q[1] as i32;
            let db = p[2] as i32 - q[2] as i32;
            let err = (dr * dr + dg * dg + db * db) as u64;
            if err < best_err {
                best_err = err;
                best = j;
            }
        }
        indices[i] = best as u8;
        sse += best_err;
    }
    ColorBlock {
        sse,
        c0,
        c1,
        indices,
    }
}

/// Principal axis of the block's colors via power iteration on the 3x3
/// covariance matrix. Returns (mean, axis, projections onto the axis).
fn principal_axis(pixels: &[[u8; 4]; 16]) -> ([f32; 3], [f32; 3], [f32; 16]) {
    let mut mean = [0f32; 3];
    for p in pixels {
        for ch in 0..3 {
            mean[ch] += p[ch] as f32;
        }
    }
    for m in &mut mean {
        *m /= 16.0;
    }
    let mut cov = [[0f32; 3]; 3];
    for p in pixels {
        let d = [
            p[0] as f32 - mean[0],
            p[1] as f32 - mean[1],
            p[2] as f32 - mean[2],
        ];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }
    // Seed with the bounding-box diagonal; fall back to +R for solid blocks.
    let mut lo = [255f32; 3];
    let mut hi = [0f32; 3];
    for p in pixels {
        for ch in 0..3 {
            lo[ch] = lo[ch].min(p[ch] as f32);
            hi[ch] = hi[ch].max(p[ch] as f32);
        }
    }
    let mut axis = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if norm < 1e-6 {
        axis = [1.0, 0.0, 0.0];
    } else {
        for a in &mut axis {
            *a /= norm;
        }
    }
    for _ in 0..16 {
        let mut next = [0f32; 3];
        for i in 0..3 {
            next[i] = cov[i][0] * axis[0] + cov[i][1] * axis[1] + cov[i][2] * axis[2];
        }
        let n = (next[0] * next[0] + next[1] * next[1] + next[2] * next[2]).sqrt();
        if n < 1e-6 {
            break;
        }
        for a in &mut next {
            *a /= n;
        }
        axis = next;
    }
    let mut proj = [0f32; 16];
    for (i, p) in pixels.iter().enumerate() {
        proj[i] = (p[0] as f32 - mean[0]) * axis[0]
            + (p[1] as f32 - mean[1]) * axis[1]
            + (p[2] as f32 - mean[2]) * axis[2];
    }
    (mean, axis, proj)
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Least-squares endpoint refit for the current index assignment: palette
/// entries sit at t = 0, 1, 1/3, 2/3 along c0 -> c1, so the optimal
/// endpoints are a 2-parameter linear regression per channel.
fn refit_color_endpoints(
    pixels: &[[u8; 4]; 16],
    indices: &[u8; 16],
) -> Option<([f32; 3], [f32; 3])> {
    const T: [f32; 4] = [0.0, 1.0, 1.0 / 3.0, 2.0 / 3.0];
    let (mut s0, mut s1, mut s2) = (0f32, 0f32, 0f32);
    let mut rhs0 = [0f32; 3];
    let mut rhs1 = [0f32; 3];
    for (p, &idx) in pixels.iter().zip(indices.iter()) {
        let t = T[idx as usize];
        let u = 1.0 - t;
        s0 += u * u;
        s1 += u * t;
        s2 += t * t;
        for ch in 0..3 {
            rhs0[ch] += u * p[ch] as f32;
            rhs1[ch] += t * p[ch] as f32;
        }
    }
    let det = s0 * s2 - s1 * s1;
    if det.abs() < 1e-6 {
        return None;
    }
    let mut c0 = [0f32; 3];
    let mut c1 = [0f32; 3];
    for ch in 0..3 {
        c0[ch] = (s2 * rhs0[ch] - s1 * rhs1[ch]) / det;
        c1[ch] = (s0 * rhs1[ch] - s1 * rhs0[ch]) / det;
    }
    Some((c0, c1))
}

/// Encode one 4x4 color block (shared by BC1 and BC3; BC3 color blocks are
/// always 4-color, and this encoder forces 4-color ordering for BC1 too).
///
/// Endpoint selection is better than naive min/max: the initial candidate
/// set is built from the block's principal axis (extreme pixels, their
/// projections onto the axis, 1/16-inset variants of both, mean +/- 1.5
/// sigma along the axis) plus the bounding-box corners, and every
/// candidate is scored by exact SSE against the quantized RGB565 palette.
/// Refinement rounds (per effort) then try a least-squares refit for the
/// current index assignment and endpoint perturbations along the endpoint
/// axis with a halving step, keeping only improvements.
fn encode_color_block(pixels: &[[u8; 4]; 16], effort: EncodeEffort) -> [u8; 8] {
    let (mean, axis, proj) = principal_axis(pixels);
    let mut imin = 0usize;
    let mut imax = 0usize;
    for i in 1..16 {
        if proj[i] < proj[imin] {
            imin = i;
        }
        if proj[i] > proj[imax] {
            imax = i;
        }
    }
    let px = |i: usize| {
        [
            pixels[i][0] as f32,
            pixels[i][1] as f32,
            pixels[i][2] as f32,
        ]
    };
    let extreme_hi = px(imax);
    let extreme_lo = px(imin);
    let proj_hi = [
        mean[0] + axis[0] * proj[imax],
        mean[1] + axis[1] * proj[imax],
        mean[2] + axis[2] * proj[imax],
    ];
    let proj_lo = [
        mean[0] + axis[0] * proj[imin],
        mean[1] + axis[1] * proj[imin],
        mean[2] + axis[2] * proj[imin],
    ];
    let sigma = (proj.iter().map(|t| t * t).sum::<f32>() / 16.0).sqrt();
    let sigma_hi = [
        mean[0] + axis[0] * 1.5 * sigma,
        mean[1] + axis[1] * 1.5 * sigma,
        mean[2] + axis[2] * 1.5 * sigma,
    ];
    let sigma_lo = [
        mean[0] - axis[0] * 1.5 * sigma,
        mean[1] - axis[1] * 1.5 * sigma,
        mean[2] - axis[2] * 1.5 * sigma,
    ];
    let mut lo = [255f32; 3];
    let mut hi = [0f32; 3];
    for p in pixels {
        for ch in 0..3 {
            lo[ch] = lo[ch].min(p[ch] as f32);
            hi[ch] = hi[ch].max(p[ch] as f32);
        }
    }
    // 1/16 inset: palette entries sit at 0, 1/3, 2/3, 1, so pulling the
    // endpoints slightly inward often lowers SSE when few pixels sit at
    // the extremes. It is only a candidate; SSE decides.
    let inset = 1.0 / 16.0;
    let candidates: [([f32; 3], [f32; 3]); 6] = [
        (extreme_hi, extreme_lo),
        (
            lerp3(extreme_hi, extreme_lo, inset),
            lerp3(extreme_lo, extreme_hi, inset),
        ),
        (proj_hi, proj_lo),
        (
            lerp3(proj_hi, proj_lo, inset),
            lerp3(proj_lo, proj_hi, inset),
        ),
        (hi, lo),
        (sigma_hi, sigma_lo),
    ];
    let mut best: Option<ColorBlock> = None;
    for (e0, e1) in candidates {
        let block = eval_color_candidate(pixels, e0, e1);
        if best.map_or(true, |b| block.sse < b.sse) {
            best = Some(block);
        }
    }
    let mut best = best.expect("candidate set is non-empty");

    for round in 0..effort.refinement_rounds() {
        if best.sse == 0 {
            break;
        }
        let cur0 = unpack_rgb565(best.c0);
        let cur1 = unpack_rgb565(best.c1);
        let c0 = [cur0[0] as f32, cur0[1] as f32, cur0[2] as f32];
        let c1 = [cur1[0] as f32, cur1[1] as f32, cur1[2] as f32];
        let delta = [c0[0] - c1[0], c0[1] - c1[1], c0[2] - c1[2]];
        let len = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if len < 1e-6 {
            break;
        }
        let dir = [delta[0] / len, delta[1] / len, delta[2] / len];
        let step = len * 0.25 / (1u32 << round) as f32;
        let shift = |e: [f32; 3], s: f32| [e[0] + dir[0] * s, e[1] + dir[1] * s, e[2] + dir[2] * s];
        let mut trials: Vec<([f32; 3], [f32; 3])> = vec![
            (shift(c0, step), c1),
            (shift(c0, -step), c1),
            (c0, shift(c1, step)),
            (c0, shift(c1, -step)),
            (shift(c0, step), shift(c1, -step)), // expand
            (shift(c0, -step), shift(c1, step)), // shrink
        ];
        if let Some(refit) = refit_color_endpoints(pixels, &best.indices) {
            trials.push(refit);
        }
        for (e0, e1) in trials {
            let block = eval_color_candidate(pixels, e0, e1);
            if block.sse < best.sse {
                best = block;
            }
        }
    }

    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&best.c0.to_le_bytes());
    out[2..4].copy_from_slice(&best.c1.to_le_bytes());
    let mut bits: u32 = 0;
    for (i, &idx) in best.indices.iter().enumerate() {
        bits |= (idx as u32) << (2 * i);
    }
    out[4..8].copy_from_slice(&bits.to_le_bytes());
    out
}

// ---------------------------------------------------------------------------
// BC3 alpha block encoding
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct AlphaBlock {
    sse: u64,
    a0: u8,
    a1: u8,
    indices: [u8; 16],
}

/// The 8-value BC3 alpha palette for `a0 > a1`: endpoints plus 6
/// interpolated values at sevenths. Rounding matches the decoder.
fn alpha_palette_8(a0: u8, a1: u8) -> [u8; 8] {
    let mut palette = [0u8; 8];
    palette[0] = a0;
    palette[1] = a1;
    for k in 1..=6u32 {
        palette[1 + k as usize] = (((7 - k) * a0 as u32 + k * a1 as u32 + 3) / 7) as u8;
    }
    palette
}

fn eval_alpha_candidate(alphas: &[u8; 16], e0: f32, e1: f32) -> AlphaBlock {
    let mut a0 = e0.round().clamp(0.0, 255.0) as u8;
    let mut a1 = e1.round().clamp(0.0, 255.0) as u8;
    // Force the 8-value mode ordering; the palette set is symmetric under
    // endpoint swap, so this loses nothing.
    if a0 < a1 {
        std::mem::swap(&mut a0, &mut a1);
    }
    let palette = if a0 == a1 {
        [a0; 8]
    } else {
        alpha_palette_8(a0, a1)
    };
    let mut sse: u64 = 0;
    let mut indices = [0u8; 16];
    for (i, &a) in alphas.iter().enumerate() {
        let mut best = 0usize;
        let mut best_err = u64::MAX;
        for (j, &q) in palette.iter().enumerate() {
            let d = a as i32 - q as i32;
            let err = (d * d) as u64;
            if err < best_err {
                best_err = err;
                best = j;
            }
        }
        indices[i] = best as u8;
        sse += best_err;
    }
    AlphaBlock {
        sse,
        a0,
        a1,
        indices,
    }
}

/// Encode one BC3 alpha block: endpoints start at the block's alpha
/// extremes (alpha0 = max, alpha1 = min, the 8-value mode), then
/// refinement rounds try a least-squares refit (palette entries sit at
/// t = 0, 1, 1/7 .. 6/7 along a0 -> a1) and endpoint perturbations,
/// keeping the minimum-SSE pair.
fn encode_alpha_block(alphas: &[u8; 16], effort: EncodeEffort) -> [u8; 8] {
    let amax = *alphas.iter().max().unwrap_or(&0) as f32;
    let amin = *alphas.iter().min().unwrap_or(&0) as f32;
    let mut best = eval_alpha_candidate(alphas, amax, amin);

    const T: [f32; 8] = [
        0.0,
        1.0,
        1.0 / 7.0,
        2.0 / 7.0,
        3.0 / 7.0,
        4.0 / 7.0,
        5.0 / 7.0,
        6.0 / 7.0,
    ];
    for round in 0..effort.refinement_rounds() {
        if best.sse == 0 {
            break;
        }
        let range = best.a0 as f32 - best.a1 as f32;
        if range < 1e-6 {
            break;
        }
        let step = (range * 0.25 / (1u32 << round) as f32).max(1.0);
        let (a0, a1) = (best.a0 as f32, best.a1 as f32);
        let mut trials: Vec<(f32, f32)> = vec![
            (a0 + step, a1),
            (a0 - step, a1),
            (a0, a1 + step),
            (a0, a1 - step),
            (a0 + step, a1 - step),
            (a0 - step, a1 + step),
        ];
        // Least-squares refit for the current index assignment.
        let (mut s0, mut s1, mut s2) = (0f32, 0f32, 0f32);
        let (mut rhs0, mut rhs1) = (0f32, 0f32);
        for (&a, &idx) in alphas.iter().zip(best.indices.iter()) {
            let t = T[idx as usize];
            let u = 1.0 - t;
            s0 += u * u;
            s1 += u * t;
            s2 += t * t;
            rhs0 += u * a as f32;
            rhs1 += t * a as f32;
        }
        let det = s0 * s2 - s1 * s1;
        if det.abs() >= 1e-6 {
            trials.push(((s2 * rhs0 - s1 * rhs1) / det, (s0 * rhs1 - s1 * rhs0) / det));
        }
        for (e0, e1) in trials {
            let block = eval_alpha_candidate(alphas, e0, e1);
            if block.sse < best.sse {
                best = block;
            }
        }
    }

    let mut out = [0u8; 8];
    out[0] = best.a0;
    out[1] = best.a1;
    let mut bits: u64 = 0;
    for (i, &idx) in best.indices.iter().enumerate() {
        bits |= (idx as u64) << (3 * i);
    }
    out[2..8].copy_from_slice(&bits.to_le_bytes()[0..6]);
    out
}

// ---------------------------------------------------------------------------
// Image encode / decode
// ---------------------------------------------------------------------------

fn check_rgba_input(rgba: &[u8], w: u32, h: u32) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err(format!(
            "block_compression: dimensions must be non-zero, got {w}x{h}"
        ));
    }
    let expected = w as u128 * h as u128 * 4;
    if rgba.len() as u128 != expected {
        return Err(format!(
            "block_compression: rgba input for {w}x{h} must be {expected} bytes, got {}",
            rgba.len()
        ));
    }
    Ok(())
}

fn check_payload_input(format: AtlasFormat, data: &[u8], w: u32, h: u32) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err(format!(
            "block_compression: dimensions must be non-zero, got {w}x{h}"
        ));
    }
    let expected = bytes_for_exact(format, w, h);
    if data.len() as u128 != expected {
        return Err(format!(
            "block_compression: {} payload for {w}x{h} must be {expected} bytes, got {}",
            format.label(),
            data.len()
        ));
    }
    Ok(())
}

/// Gather a 4x4 block, clamping coordinates at the image edge so
/// non-multiple-of-4 dimensions replicate border pixels.
fn gather_block(rgba: &[u8], w: u32, h: u32, bx: u32, by: u32) -> [[u8; 4]; 16] {
    let mut pixels = [[0u8; 4]; 16];
    for dy in 0..4u32 {
        let y = (by * 4 + dy).min(h - 1);
        for dx in 0..4u32 {
            let x = (bx * 4 + dx).min(w - 1);
            let src = ((y * w + x) * 4) as usize;
            pixels[(dy * 4 + dx) as usize] =
                [rgba[src], rgba[src + 1], rgba[src + 2], rgba[src + 3]];
        }
    }
    pixels
}

fn encode_image(
    format: AtlasFormat,
    rgba: &[u8],
    w: u32,
    h: u32,
    effort: EncodeEffort,
) -> Result<Vec<u8>, String> {
    check_rgba_input(rgba, w, h)?;
    let blocks_x = w.div_ceil(4);
    let blocks_y = h.div_ceil(4);
    let mut out = Vec::with_capacity(format.bytes_for(w, h));
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let pixels = gather_block(rgba, w, h, bx, by);
            if format == AtlasFormat::Bc3 {
                let mut alphas = [0u8; 16];
                for (i, p) in pixels.iter().enumerate() {
                    alphas[i] = p[3];
                }
                out.extend_from_slice(&encode_alpha_block(&alphas, effort));
            }
            out.extend_from_slice(&encode_color_block(&pixels, effort));
        }
    }
    Ok(out)
}

/// Encode an RGBA8 image to BC1 (DXT1). Alpha is dropped; see module docs.
/// Dimensions need not be multiples of 4 (edge pixels are replicated).
pub fn encode_bc1_image(
    rgba: &[u8],
    w: u32,
    h: u32,
    effort: EncodeEffort,
) -> Result<Vec<u8>, String> {
    encode_image(AtlasFormat::Bc1, rgba, w, h, effort)
}

/// Encode an RGBA8 image to BC3 (DXT5): interpolated alpha block plus
/// 4-color block per 4x4 tile. Dimensions need not be multiples of 4.
pub fn encode_bc3_image(
    rgba: &[u8],
    w: u32,
    h: u32,
    effort: EncodeEffort,
) -> Result<Vec<u8>, String> {
    encode_image(AtlasFormat::Bc3, rgba, w, h, effort)
}

/// Decode one BC1 color block. `force_four_color` is set for BC3 color
/// blocks, which are always 4-color regardless of endpoint ordering.
/// Otherwise `c0 <= c1` selects the 3-color mode whose fourth entry is
/// transparent black.
fn decode_color_block(block: &[u8], force_four_color: bool) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let palette: [[u8; 4]; 4] = if force_four_color || c0 > c1 {
        let p = color_palette_4(c0, c1);
        [
            [p[0][0], p[0][1], p[0][2], 255],
            [p[1][0], p[1][1], p[1][2], 255],
            [p[2][0], p[2][1], p[2][2], 255],
            [p[3][0], p[3][1], p[3][2], 255],
        ]
    } else {
        let a = unpack_rgb565(c0);
        let b = unpack_rgb565(c1);
        let mid = [
            ((a[0] as u32 + b[0] as u32 + 1) / 2) as u8,
            ((a[1] as u32 + b[1] as u32 + 1) / 2) as u8,
            ((a[2] as u32 + b[2] as u32 + 1) / 2) as u8,
        ];
        [
            [a[0], a[1], a[2], 255],
            [b[0], b[1], b[2], 255],
            [mid[0], mid[1], mid[2], 255],
            [0, 0, 0, 0],
        ]
    };
    let mut pixels = [[0u8; 4]; 16];
    for (i, px) in pixels.iter_mut().enumerate() {
        *px = palette[((bits >> (2 * i)) & 0x3) as usize];
    }
    pixels
}

/// Decode one BC3 alpha block, handling both the 8-value mode
/// (`a0 > a1`) and the 6-value + 0/255 mode (`a0 <= a1`).
fn decode_alpha_block(block: &[u8]) -> [u8; 16] {
    let a0 = block[0];
    let a1 = block[1];
    let mut bits: u64 = 0;
    for i in 0..6 {
        bits |= (block[2 + i] as u64) << (8 * i);
    }
    let palette: [u8; 8] = if a0 > a1 {
        alpha_palette_8(a0, a1)
    } else {
        let mut p = [0u8; 8];
        p[0] = a0;
        p[1] = a1;
        for k in 1..=4u32 {
            p[1 + k as usize] = (((5 - k) * a0 as u32 + k * a1 as u32 + 2) / 5) as u8;
        }
        p[6] = 0;
        p[7] = 255;
        p
    };
    let mut alphas = [0u8; 16];
    for (i, a) in alphas.iter_mut().enumerate() {
        *a = palette[((bits >> (3 * i)) & 0x7) as usize];
    }
    alphas
}

fn decode_image(format: AtlasFormat, data: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    check_payload_input(format, data, w, h)?;
    let blocks_x = w.div_ceil(4);
    let blocks_y = h.div_ceil(4);
    let block_bytes = format.bytes_per_block();
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let start = ((by * blocks_x + bx) as usize) * block_bytes;
            let block = &data[start..start + block_bytes];
            let (pixels, alphas) = if format == AtlasFormat::Bc3 {
                (
                    decode_color_block(&block[8..16], true),
                    Some(decode_alpha_block(&block[0..8])),
                )
            } else {
                (decode_color_block(block, false), None)
            };
            for dy in 0..4u32 {
                let y = by * 4 + dy;
                if y >= h {
                    break;
                }
                for dx in 0..4u32 {
                    let x = bx * 4 + dx;
                    if x >= w {
                        break;
                    }
                    let i = (dy * 4 + dx) as usize;
                    let dst = ((y * w + x) * 4) as usize;
                    out[dst] = pixels[i][0];
                    out[dst + 1] = pixels[i][1];
                    out[dst + 2] = pixels[i][2];
                    out[dst + 3] = match alphas {
                        Some(a) => a[i],
                        None => pixels[i][3],
                    };
                }
            }
        }
    }
    Ok(out)
}

/// Decode a BC1 payload to RGBA8 (`w * h * 4` bytes). Alpha is 255 except
/// for 3-color-mode blocks, whose fourth palette entry is transparent.
pub fn decode_bc1_image(data: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    decode_image(AtlasFormat::Bc1, data, w, h)
}

/// Decode a BC3 payload to RGBA8 (`w * h * 4` bytes).
pub fn decode_bc3_image(data: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    decode_image(AtlasFormat::Bc3, data, w, h)
}

// ---------------------------------------------------------------------------
// Metrics and validation
// ---------------------------------------------------------------------------

/// Peak signal-to-noise ratio in dB between two equal-length RGBA buffers,
/// over all four channels. Returns `f64::INFINITY` for identical buffers
/// (including both empty) and `0.0` for mismatched lengths.
pub fn psnr_rgba(a: &[u8], b: &[u8]) -> f64 {
    if a.len() != b.len() {
        return 0.0;
    }
    if a.is_empty() {
        return f64::INFINITY;
    }
    let mut sse: f64 = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x as f64 - y as f64;
        sse += d * d;
    }
    if sse == 0.0 {
        return f64::INFINITY;
    }
    let mse = sse / a.len() as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

/// Largest absolute per-channel difference between two RGBA buffers.
/// Returns 255 for mismatched lengths, 0 for two empty buffers.
pub fn max_channel_error(a: &[u8], b: &[u8]) -> u8 {
    if a.len() != b.len() {
        return 255;
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

/// Validate that a payload has exactly the byte size `format` requires for
/// a `w` x `h` image. Size only; block contents are not inspected.
pub fn validate_compressed_payload(
    format: AtlasFormat,
    data: &[u8],
    w: u32,
    h: u32,
) -> Result<(), String> {
    let expected = bytes_for_exact(format, w, h);
    if data.len() as u128 != expected {
        return Err(format!(
            "block_compression: {} payload for {w}x{h} must be {expected} bytes, got {}",
            format.label(),
            data.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, px: [u8; 4]) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            v.extend_from_slice(&px);
        }
        v
    }

    fn gradient(w: u32, h: u32) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                v.extend_from_slice(&[
                    (x * 255 / (w - 1)) as u8,
                    (y * 255 / (h - 1)) as u8,
                    ((x + y) * 255 / (w + h - 2)) as u8,
                    255,
                ]);
            }
        }
        v
    }

    /// Deterministic photo-ish pattern: smooth base plus per-pixel hash
    /// noise, so blocks contain real color spread.
    fn noisy(w: u32, h: u32) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 4) as usize);
        let mut state: u32 = 0x1234_5678;
        for y in 0..h {
            for x in 0..w {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let n = ((state >> 24) & 0x3f) as i32 - 32;
                let base = [(x * 255 / (w - 1)) as i32, (y * 255 / (h - 1)) as i32, 128];
                for ch in 0..3 {
                    v.push((base[ch] + n).clamp(0, 255) as u8);
                }
                v.push(255);
            }
        }
        v
    }

    #[test]
    fn size_math_all_formats() {
        assert_eq!(AtlasFormat::Rgba8.bytes_for(5, 3), 60);
        assert_eq!(AtlasFormat::Bc1.bytes_for(5, 3), 16); // 2x1 blocks
        assert_eq!(AtlasFormat::Bc3.bytes_for(5, 3), 32);
        assert_eq!(AtlasFormat::Astc4x4.bytes_for(5, 3), 32);
        assert_eq!(AtlasFormat::Bc1.bytes_for(4, 4), 8);
        assert_eq!(AtlasFormat::Bc1.bytes_for(1, 1), 8);
        assert_eq!(AtlasFormat::Bc3.bytes_for(1, 1), 16);
        assert_eq!(AtlasFormat::Astc4x4.bytes_for(64, 64), 64 * 64);
        assert_eq!(AtlasFormat::Rgba8.bytes_for(0, 0), 0);
        assert_eq!(AtlasFormat::Bc1.bytes_for(0, 8), 0);
    }

    #[test]
    fn format_metadata() {
        assert_eq!(AtlasFormat::Rgba8.label(), "rgba8");
        assert_eq!(AtlasFormat::Bc1.label(), "bc1");
        assert_eq!(AtlasFormat::Bc3.label(), "bc3");
        assert_eq!(AtlasFormat::Astc4x4.label(), "astc4x4");
        assert_eq!(
            (
                AtlasFormat::Rgba8.block_width(),
                AtlasFormat::Rgba8.block_height(),
                AtlasFormat::Rgba8.bytes_per_block()
            ),
            (1, 1, 4)
        );
        for f in [AtlasFormat::Bc1, AtlasFormat::Bc3, AtlasFormat::Astc4x4] {
            assert_eq!((f.block_width(), f.block_height()), (4, 4));
            assert!(f.is_compressed());
        }
        assert_eq!(AtlasFormat::Bc1.bytes_per_block(), 8);
        assert_eq!(AtlasFormat::Bc3.bytes_per_block(), 16);
        assert_eq!(AtlasFormat::Astc4x4.bytes_per_block(), 16);
        assert!(!AtlasFormat::Rgba8.is_compressed());
        assert!(!AtlasFormat::Bc1.has_alpha());
        assert!(AtlasFormat::Rgba8.has_alpha());
        assert!(AtlasFormat::Bc3.has_alpha());
        assert!(AtlasFormat::Astc4x4.has_alpha());
    }

    #[test]
    fn knobs_for_tier() {
        let t0 = AtlasKnobs::for_tier(0);
        assert!(t0.prefer_compressed && t0.allow_astc_preencoded);
        assert_eq!(t0.effort, EncodeEffort::Fast);
        assert_eq!(AtlasKnobs::for_tier(1).effort, EncodeEffort::Balanced);
        assert_eq!(AtlasKnobs::for_tier(2).effort, EncodeEffort::Quality);
        assert_eq!(AtlasKnobs::for_tier(9).effort, EncodeEffort::Quality);
        assert!(
            EncodeEffort::Fast.refinement_rounds() < EncodeEffort::Balanced.refinement_rounds()
        );
        assert!(
            EncodeEffort::Balanced.refinement_rounds() < EncodeEffort::Quality.refinement_rounds()
        );
    }

    #[test]
    fn format_selection_all_branches() {
        let knobs = AtlasKnobs::for_tier(1);
        // Knob off wins over everything.
        let off = AtlasKnobs {
            prefer_compressed: false,
            ..knobs
        };
        let s = select_atlas_format(&off, true, true, true);
        assert_eq!((s.format, s.reason), (AtlasFormat::Rgba8, "rgba8-knob"));
        // Pre-encoded ASTC beats BC transcode.
        let s = select_atlas_format(&knobs, true, true, true);
        assert_eq!(
            (s.format, s.reason),
            (AtlasFormat::Astc4x4, "astc4x4-preencoded")
        );
        // BC transcode when payloads are not pre-encoded ASTC.
        let s = select_atlas_format(&knobs, true, true, false);
        assert_eq!((s.format, s.reason), (AtlasFormat::Bc3, "bc3-transcode"));
        let s = select_atlas_format(&knobs, true, false, false);
        assert_eq!((s.format, s.reason), (AtlasFormat::Bc3, "bc3-transcode"));
        // Pre-encoded ASTC disallowed by knobs -> BC transcode.
        let no_pre = AtlasKnobs {
            allow_astc_preencoded: false,
            ..knobs
        };
        let s = select_atlas_format(&no_pre, true, true, true);
        assert_eq!((s.format, s.reason), (AtlasFormat::Bc3, "bc3-transcode"));
        // ASTC-only device, no pre-encoded payloads: honest fallback label.
        let s = select_atlas_format(&knobs, false, true, false);
        assert_eq!(
            (s.format, s.reason),
            (AtlasFormat::Rgba8, "rgba8-fallback-astc-no-encoder")
        );
        // No compression support at all.
        let s = select_atlas_format(&knobs, false, false, false);
        assert_eq!(
            (s.format, s.reason),
            (AtlasFormat::Rgba8, "rgba8-fallback-no-compression")
        );
    }

    #[test]
    fn solid_color_roundtrip_near_exact() {
        let img = solid(16, 16, [200, 100, 50, 255]);
        for effort in [
            EncodeEffort::Fast,
            EncodeEffort::Balanced,
            EncodeEffort::Quality,
        ] {
            let bc1 = encode_bc1_image(&img, 16, 16, effort).unwrap();
            assert_eq!(bc1.len(), AtlasFormat::Bc1.bytes_for(16, 16));
            let back = decode_bc1_image(&bc1, 16, 16).unwrap();
            // Only RGB565 quantization error remains.
            assert!(max_channel_error(&img, &back) <= 4);
            assert!(psnr_rgba(&img, &back) > 40.0);

            let bc3 = encode_bc3_image(&img, 16, 16, effort).unwrap();
            assert_eq!(bc3.len(), AtlasFormat::Bc3.bytes_for(16, 16));
            let back = decode_bc3_image(&bc3, 16, 16).unwrap();
            assert!(max_channel_error(&img, &back) <= 4);
            assert!(psnr_rgba(&img, &back) > 40.0);
        }
        // Solid color with non-opaque alpha: BC3 keeps alpha, BC1 drops it.
        let img = solid(8, 8, [30, 160, 220, 128]);
        let back = decode_bc3_image(
            &encode_bc3_image(&img, 8, 8, EncodeEffort::Balanced).unwrap(),
            8,
            8,
        )
        .unwrap();
        assert!(max_channel_error(&img, &back) <= 4);
        let back = decode_bc1_image(
            &encode_bc1_image(&img, 8, 8, EncodeEffort::Balanced).unwrap(),
            8,
            8,
        )
        .unwrap();
        assert!(back.chunks_exact(4).all(|p| p[3] == 255));
    }

    #[test]
    fn gradient_psnr() {
        let img = gradient(64, 64);
        for effort in [EncodeEffort::Fast, EncodeEffort::Quality] {
            let bc3 = encode_bc3_image(&img, 64, 64, effort).unwrap();
            let back = decode_bc3_image(&bc3, 64, 64).unwrap();
            let psnr = psnr_rgba(&img, &back);
            eprintln!("gradient bc3 {effort:?} psnr = {psnr:.2} dB");
            assert!(psnr > 38.0, "gradient psnr {psnr}");
        }
        let bc1 = encode_bc1_image(&img, 64, 64, EncodeEffort::Quality).unwrap();
        let back = decode_bc1_image(&bc1, 64, 64).unwrap();
        let psnr = psnr_rgba(&img, &back);
        eprintln!("gradient bc1 quality psnr = {psnr:.2} dB");
        assert!(psnr > 38.0, "gradient bc1 psnr {psnr}");
    }

    #[test]
    fn noisy_image_psnr_and_effort_monotonic() {
        let img = noisy(64, 64);
        let mut psnrs = Vec::new();
        for effort in [
            EncodeEffort::Fast,
            EncodeEffort::Balanced,
            EncodeEffort::Quality,
        ] {
            let bc3 = encode_bc3_image(&img, 64, 64, effort).unwrap();
            let back = decode_bc3_image(&bc3, 64, 64).unwrap();
            let psnr = psnr_rgba(&img, &back);
            eprintln!("noisy bc3 {effort:?} psnr = {psnr:.2} dB");
            psnrs.push(psnr);
        }
        // Refinement only keeps improvements, so effort never hurts.
        assert!(psnrs[1] >= psnrs[0] - 1e-9);
        assert!(psnrs[2] >= psnrs[1] - 1e-9);
        assert!(psnrs[2] > 33.0, "noisy psnr {}", psnrs[2]);
    }

    #[test]
    fn bc3_alpha_ramp_preserved() {
        // 16x4, constant color, alpha ramp 0, 17, 34, ..., 255.
        let mut img = Vec::new();
        for _y in 0..4 {
            for x in 0..16u32 {
                img.extend_from_slice(&[90, 140, 200, (x * 17) as u8]);
            }
        }
        let bc3 = encode_bc3_image(&img, 16, 4, EncodeEffort::Quality).unwrap();
        let back = decode_bc3_image(&bc3, 16, 4).unwrap();
        let alphas: Vec<u8> = back.chunks_exact(4).take(16).map(|p| p[3]).collect();
        for x in 0..16usize {
            let want = (x * 17) as i32;
            assert!(
                (alphas[x] as i32 - want).abs() <= 8,
                "alpha at {x}: got {}, want {want}",
                alphas[x]
            );
            if x > 0 {
                assert!(alphas[x] >= alphas[x - 1], "alpha ramp not monotonic");
            }
        }
        assert_eq!(alphas[0], 0);
        assert_eq!(alphas[15], 255);
    }

    #[test]
    fn non_multiple_of_four_dims() {
        for (w, h) in [(5u32, 3u32), (7, 7), (1, 1), (3, 9), (17, 5)] {
            let img = solid(w, h, [12, 200, 99, 77]);
            let bc1 = encode_bc1_image(&img, w, h, EncodeEffort::Balanced).unwrap();
            assert_eq!(bc1.len(), AtlasFormat::Bc1.bytes_for(w, h));
            let back = decode_bc1_image(&bc1, w, h).unwrap();
            assert_eq!(back.len(), (w * h * 4) as usize);
            assert!(back
                .chunks_exact(4)
                .all(|p| p[0].abs_diff(12) <= 4 && p[1].abs_diff(200) <= 4 && p[3] == 255));

            let bc3 = encode_bc3_image(&img, w, h, EncodeEffort::Balanced).unwrap();
            assert_eq!(bc3.len(), AtlasFormat::Bc3.bytes_for(w, h));
            let back = decode_bc3_image(&bc3, w, h).unwrap();
            assert_eq!(back.len(), (w * h * 4) as usize);
            assert!(max_channel_error(&img, &back) <= 4);
        }
        // Gradient at odd dims still decodes to the right shape and quality.
        let img = gradient(37, 23);
        let bc3 = encode_bc3_image(&img, 37, 23, EncodeEffort::Balanced).unwrap();
        let back = decode_bc3_image(&bc3, 37, 23).unwrap();
        assert_eq!(back.len(), img.len());
        assert!(psnr_rgba(&img, &back) > 28.0);
    }

    #[test]
    fn invalid_inputs_error() {
        assert!(encode_bc1_image(&[0u8; 10], 4, 4, EncodeEffort::Fast).is_err());
        assert!(encode_bc3_image(&[0u8; 64], 0, 4, EncodeEffort::Fast).is_err());
        assert!(encode_bc3_image(&[0u8; 64], 4, 0, EncodeEffort::Fast).is_err());
        assert!(decode_bc1_image(&[0u8; 7], 4, 4).is_err());
        assert!(decode_bc1_image(&[0u8; 16], 4, 4).is_err());
        assert!(decode_bc3_image(&[0u8; 8], 4, 4).is_err());
        assert!(decode_bc3_image(&[0u8; 16], 0, 4).is_err());
        assert!(validate_compressed_payload(AtlasFormat::Bc1, &[0u8; 8], 4, 4).is_ok());
        assert!(validate_compressed_payload(AtlasFormat::Bc1, &[0u8; 9], 4, 4).is_err());
        assert!(validate_compressed_payload(AtlasFormat::Bc3, &[0u8; 32], 5, 3).is_ok());
        assert!(validate_compressed_payload(AtlasFormat::Astc4x4, &[0u8; 16], 4, 4).is_ok());
        assert!(validate_compressed_payload(AtlasFormat::Rgba8, &[0u8; 60], 5, 3).is_ok());
        assert!(validate_compressed_payload(AtlasFormat::Rgba8, &[0u8; 59], 5, 3).is_err());
    }

    #[test]
    fn decode_bc1_three_color_mode_hand_crafted() {
        // c0 = blue (0x001F) <= c1 = red (0xF800): 3-color mode.
        // First row indices 0,1,2,3; remaining pixels index 0.
        let mut block = [0u8; 8];
        block[0..2].copy_from_slice(&0x001fu16.to_le_bytes());
        block[2..4].copy_from_slice(&0xf800u16.to_le_bytes());
        let bits: u32 = 0 | (1 << 2) | (2 << 4) | (3 << 6);
        block[4..8].copy_from_slice(&bits.to_le_bytes());
        let img = decode_bc1_image(&block, 4, 4).unwrap();
        let px = |i: usize| [img[i * 4], img[i * 4 + 1], img[i * 4 + 2], img[i * 4 + 3]];
        assert_eq!(px(0), [0, 0, 255, 255]); // c0
        assert_eq!(px(1), [255, 0, 0, 255]); // c1
        assert_eq!(px(2), [128, 0, 128, 255]); // midpoint
        assert_eq!(px(3), [0, 0, 0, 0]); // transparent
        assert_eq!(px(4), [0, 0, 255, 255]);
    }

    #[test]
    fn decode_bc3_alpha_six_value_mode_hand_crafted() {
        // a0 = 0 <= a1 = 255: 6-value mode, indices 6 -> 0, 7 -> 255,
        // 2 -> (4*0 + 255)/5 = 51.
        let mut block = [0u8; 16];
        block[0] = 0;
        block[1] = 255;
        let bits: u64 = 6 | (7 << 3) | (2 << 6);
        block[2..8].copy_from_slice(&bits.to_le_bytes()[0..6]);
        // Color block: solid white endpoints.
        block[8..10].copy_from_slice(&0xffffu16.to_le_bytes());
        block[10..12].copy_from_slice(&0xffffu16.to_le_bytes());
        let img = decode_bc3_image(&block, 4, 4).unwrap();
        assert_eq!(img[3], 0);
        assert_eq!(img[7], 255);
        assert_eq!(img[11], 51);
        assert_eq!(&img[0..3], &[255, 255, 255]);
    }

    #[test]
    fn metrics_basics() {
        let a = [10u8, 20, 30, 40];
        assert_eq!(psnr_rgba(&a, &a), f64::INFINITY);
        assert_eq!(psnr_rgba(&[], &[]), f64::INFINITY);
        assert_eq!(psnr_rgba(&a, &[10, 20]), 0.0);
        let b = [11u8, 20, 30, 40];
        // MSE = 1/4, PSNR = 10*log10(255^2 / 0.25) ~= 54.15 dB.
        assert!((psnr_rgba(&a, &b) - 54.15).abs() < 0.01);
        assert_eq!(max_channel_error(&a, &b), 1);
        assert_eq!(max_channel_error(&a, &a), 0);
        assert_eq!(max_channel_error(&a, &[10, 20]), 255);
        assert_eq!(max_channel_error(&[], &[]), 0);
    }

    #[test]
    fn rgb565_pack_unpack() {
        assert_eq!(pack_rgb565(255, 0, 0), 0xf800);
        assert_eq!(pack_rgb565(0, 255, 0), 0x07e0);
        assert_eq!(pack_rgb565(0, 0, 255), 0x001f);
        assert_eq!(unpack_rgb565(0xffff), [255, 255, 255]);
        assert_eq!(unpack_rgb565(0x0000), [0, 0, 0]);
        for v in [0u8, 17, 100, 128, 200, 255] {
            let back = unpack_rgb565(pack_rgb565(v, v, v));
            assert!(back.iter().all(|&c| c.abs_diff(v) <= 4));
        }
    }
}
