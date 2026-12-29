//! Texture compression pipeline: mip chain + BC encode + cook manifest.
//!
//! Real pieces: RGBA8 mip generation (box filter, optional sRGB-linear
//! averaging, NPOT handling), real BC1 (DXT1) and BC3 (DXT5) block
//! encoders with decoders for verification, a packed cooked-texture blob
//! with header, and a cook manifest (content hash, format, mip table,
//! offsets) for the asset pipeline.
//!
//! Tier knobs: [`CookConfig::for_tier`] — max dimension (mip skip),
//! encoder quality (endpoint refinement iterations).
//!
//! Honest limits:
//! - BC7 and ASTC are *hooks only*: [`encode_block`] returns
//!   `Unsupported` for them rather than emitting fake data. A real BC7
//!   encoder is a separate, larger work item.
//! - BC1/BC3 endpoint selection is min/max + principal-axis refinement,
//!   not cluster-fit; quality is below a production cooker (e.g. ISPC
//!   texture compressor) but the format output is valid.
//! - No normal-map (BC5) or HDR (BC6H) encoding yet; BC5 would reuse the
//!   BC3 alpha-block code path twice.
//! - Content hash is FNV-1a (cache key, not cryptographic).

use crate::tier_cost::{FrameCost, Tier};

#[derive(Debug, Clone, PartialEq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    /// Row-major RGBA8, len == width*height*4.
    pub pixels: Vec<u8>,
}

impl RgbaImage {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("zero dimension".into());
        }
        if pixels.len() != (width as usize) * (height as usize) * 4 {
            return Err(format!(
                "pixel buffer {} bytes, expected {}",
                pixels.len(),
                width as usize * height as usize * 4
            ));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }
    pub fn solid(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..(width as usize * height as usize) {
            pixels.extend_from_slice(&rgba);
        }
        Self {
            width,
            height,
            pixels,
        }
    }
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * self.width + x) * 4) as usize;
        [
            self.pixels[i],
            self.pixels[i + 1],
            self.pixels[i + 2],
            self.pixels[i + 3],
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorSpace {
    /// Average in sRGB byte space (fast, slightly dark mips).
    SrgbNaive,
    /// Linearize, average, re-encode (correct energy).
    SrgbLinear,
    /// Data texture: plain average, no gamma interpretation.
    LinearData,
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// One mip step: halve dimensions (floor, min 1), box-filter 2x2
/// (clamped at NPOT edges). Alpha is averaged plainly in all modes.
pub fn downsample(src: &RgbaImage, space: ColorSpace, cost: &mut FrameCost) -> RgbaImage {
    let w = (src.width / 2).max(1);
    let h = (src.height / 2).max(1);
    let mut pixels = Vec::with_capacity(w as usize * h as usize * 4);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            let mut count = 0.0f32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let sx = (x * 2 + dx).min(src.width - 1);
                    let sy = (y * 2 + dy).min(src.height - 1);
                    // Skip duplicate edge samples for NPOT so edge texels
                    // are not double-weighted.
                    if x * 2 + dx >= src.width && dx > 0 {
                        continue;
                    }
                    if y * 2 + dy >= src.height && dy > 0 {
                        continue;
                    }
                    let p = src.pixel(sx, sy);
                    for c in 0..3 {
                        let v = p[c] as f32 / 255.0;
                        acc[c] += match space {
                            ColorSpace::SrgbLinear => srgb_to_linear(v),
                            _ => v,
                        };
                    }
                    acc[3] += p[3] as f32 / 255.0;
                    count += 1.0;
                }
            }
            for c in 0..4 {
                let avg = acc[c] / count;
                let out = if c < 3 && space == ColorSpace::SrgbLinear {
                    linear_to_srgb(avg)
                } else {
                    avg
                };
                pixels.push((out.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            cost.add_items(1);
            cost.add_ops(16);
        }
    }
    RgbaImage {
        width: w,
        height: h,
        pixels,
    }
}

/// Full mip chain including the source as level 0, down to 1x1.
/// `max_dimension` skips leading levels larger than it (tier mip-skip);
/// the returned chain starts at the first level that fits.
pub fn mip_chain(
    src: &RgbaImage,
    space: ColorSpace,
    max_dimension: u32,
    cost: &mut FrameCost,
) -> Vec<RgbaImage> {
    let mut chain = vec![src.clone()];
    while chain
        .last()
        .map(|m| m.width > 1 || m.height > 1)
        .unwrap_or(false)
    {
        let next = downsample(chain.last().unwrap(), space, cost);
        chain.push(next);
    }
    if max_dimension > 0 {
        while chain.len() > 1 && (chain[0].width > max_dimension || chain[0].height > max_dimension)
        {
            chain.remove(0);
        }
    }
    chain
}

// ---------- BC encoding ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcFormat {
    Bc1,
    Bc3,
    /// Hook only — not implemented, returns Unsupported.
    Bc7,
    /// Hook only — not implemented, returns Unsupported.
    Astc4x4,
}

impl BcFormat {
    pub fn block_bytes(self) -> usize {
        match self {
            BcFormat::Bc1 => 8,
            BcFormat::Bc3 | BcFormat::Bc7 | BcFormat::Astc4x4 => 16,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            BcFormat::Bc1 => "BC1",
            BcFormat::Bc3 => "BC3",
            BcFormat::Bc7 => "BC7",
            BcFormat::Astc4x4 => "ASTC4x4",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum EncodeError {
    Unsupported(BcFormat),
    BadDimensions(String),
}

/// Encode a whole image (dimensions padded to multiples of 4 by edge
/// clamp). Returns block data.
pub fn encode_image(
    img: &RgbaImage,
    format: BcFormat,
    refine_iters: u32,
    cost: &mut FrameCost,
) -> Result<Vec<u8>, EncodeError> {
    // Dedupe (Wave A): the BC1/BC3 codec itself is the engine's
    // block_compression module (already production, atlas-tested);
    // this module owns mip generation + cook manifest around it.
    // refine_iters maps to the codec's EncodeEffort tiers.
    use crate::block_compression::{encode_bc1_image, encode_bc3_image, EncodeEffort};
    let effort = if refine_iters == 0 {
        EncodeEffort::Fast
    } else if refine_iters <= 2 {
        EncodeEffort::Balanced
    } else {
        EncodeEffort::Quality
    };
    let out = match format {
        BcFormat::Bc1 => encode_bc1_image(&img.pixels, img.width, img.height, effort),
        BcFormat::Bc3 => encode_bc3_image(&img.pixels, img.width, img.height, effort),
        BcFormat::Bc7 | BcFormat::Astc4x4 => return Err(EncodeError::Unsupported(format)),
    }
    .map_err(EncodeError::BadDimensions)?;
    let blocks = ((img.width + 3) / 4) as u64 * ((img.height + 3) / 4) as u64;
    cost.add_items(blocks);
    cost.add_ops(blocks * 16 * (4 + refine_iters as u64 * 4));
    cost.add_bytes(out.len() as u64);
    Ok(out)
}

/// Decode BC1/BC3 back to RGBA (verification + CPU fallback path).
pub fn decode_image(
    data: &[u8],
    width: u32,
    height: u32,
    format: BcFormat,
) -> Result<RgbaImage, EncodeError> {
    use crate::block_compression::{decode_bc1_image, decode_bc3_image};
    let pixels = match format {
        BcFormat::Bc1 => decode_bc1_image(data, width, height),
        BcFormat::Bc3 => decode_bc3_image(data, width, height),
        BcFormat::Bc7 | BcFormat::Astc4x4 => return Err(EncodeError::Unsupported(format)),
    }
    .map_err(EncodeError::BadDimensions)?;
    RgbaImage::new(width, height, pixels).map_err(EncodeError::BadDimensions)
}

pub fn mean_abs_error(a: &RgbaImage, b: &RgbaImage) -> f32 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let sum: u64 = a
        .pixels
        .iter()
        .zip(&b.pixels)
        .map(|(x, y)| (*x as i32 - *y as i32).unsigned_abs() as u64)
        .sum();
    sum as f32 / a.pixels.len() as f32
}

// ---------- cook pipeline + manifest ----------

#[derive(Debug, Clone, Copy)]
pub struct CookConfig {
    pub format: BcFormat,
    pub color_space: ColorSpace,
    pub max_dimension: u32,
    pub refine_iters: u32,
}

impl CookConfig {
    pub fn for_tier(tier: Tier, format: BcFormat) -> Self {
        match tier {
            Tier::Low => Self {
                format,
                color_space: ColorSpace::SrgbNaive,
                max_dimension: 512,
                refine_iters: 0,
            },
            Tier::Medium => Self {
                format,
                color_space: ColorSpace::SrgbLinear,
                max_dimension: 1024,
                refine_iters: 1,
            },
            Tier::High => Self {
                format,
                color_space: ColorSpace::SrgbLinear,
                max_dimension: 2048,
                refine_iters: 2,
            },
            Tier::Ultra => Self {
                format,
                color_space: ColorSpace::SrgbLinear,
                max_dimension: 4096,
                refine_iters: 4,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MipEntry {
    pub level: u32,
    pub width: u32,
    pub height: u32,
    pub offset: usize,
    pub size: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CookManifest {
    pub source_name: String,
    /// FNV-1a 64 of source pixels + dimensions (cache key).
    pub source_hash: u64,
    pub format: BcFormat,
    pub color_space: ColorSpace,
    pub mips: Vec<MipEntry>,
    pub total_bytes: usize,
}

impl CookManifest {
    /// Stable text form for the asset pipeline / diffing in reviews.
    pub fn to_text(&self) -> String {
        let mut s = format!(
            "texture {}\nformat {}\ncolor_space {:?}\nsource_hash {:016x}\ntotal_bytes {}\n",
            self.source_name,
            self.format.name(),
            self.color_space,
            self.source_hash,
            self.total_bytes
        );
        for m in &self.mips {
            s.push_str(&format!(
                "mip {} {}x{} offset {} size {}\n",
                m.level, m.width, m.height, m.offset, m.size
            ));
        }
        s
    }

    /// Parse the `to_text` form back (Wave A: batch cook handoff +
    /// runtime manifest load beside the packed blob).
    pub fn from_text(text: &str) -> Result<Self, String> {
        let mut source_name = String::new();
        let mut format = BcFormat::Bc1;
        let mut color_space = ColorSpace::SrgbNaive;
        let mut source_hash = 0u64;
        let mut total_bytes = 0usize;
        let mut mips = Vec::new();
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            match parts.next() {
                Some("texture") => source_name = parts.collect::<Vec<_>>().join(" "),
                Some("format") => {
                    format = match parts.next() {
                        Some("BC1") => BcFormat::Bc1,
                        Some("BC3") => BcFormat::Bc3,
                        Some("BC7") => BcFormat::Bc7,
                        Some("ASTC4x4") => BcFormat::Astc4x4,
                        other => return Err(format!("manifest: unknown format {other:?}")),
                    }
                }
                Some("color_space") => {
                    color_space = match parts.next() {
                        Some("SrgbNaive") => ColorSpace::SrgbNaive,
                        Some("SrgbLinear") => ColorSpace::SrgbLinear,
                        Some("LinearData") => ColorSpace::LinearData,
                        other => return Err(format!("manifest: unknown color_space {other:?}")),
                    }
                }
                Some("source_hash") => {
                    source_hash = u64::from_str_radix(parts.next().unwrap_or("0"), 16)
                        .map_err(|e| format!("manifest: source_hash: {e}"))?;
                }
                Some("total_bytes") => {
                    total_bytes = parts
                        .next()
                        .and_then(|s| s.parse().ok())
                        .ok_or("manifest: bad total_bytes")?;
                }
                Some("mip") => {
                    let level: u32 = parts.next().and_then(|s| s.parse().ok()).ok_or("manifest: bad mip level")?;
                    let dims = parts.next().ok_or("manifest: bad mip dims")?;
                    let (w, h) = dims.split_once('x').ok_or("manifest: bad mip dims")?;
                    let _offset_kw = parts.next();
                    let offset: usize = parts.next().and_then(|s| s.parse().ok()).ok_or("manifest: bad mip offset")?;
                    let _size_kw = parts.next();
                    let size: usize = parts.next().and_then(|s| s.parse().ok()).ok_or("manifest: bad mip size")?;
                    mips.push(MipEntry {
                        level,
                        width: w.parse().map_err(|_| "manifest: bad mip width")?,
                        height: h.parse().map_err(|_| "manifest: bad mip height")?,
                        offset,
                        size,
                    });
                }
                _ => {}
            }
        }
        if source_name.is_empty() || mips.is_empty() {
            return Err("manifest: missing texture/mips".into());
        }
        Ok(Self { source_name, source_hash, format, color_space, mips, total_bytes })
    }
}

pub fn fnv1a64(data: &[u8], seed: u64) -> u64 {
    let mut hash = seed;
    for &b in data {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

pub struct CookedTexture {
    pub manifest: CookManifest,
    /// Packed mip data, offsets per manifest.
    pub data: Vec<u8>,
}

/// Full cook: mip chain (tier-capped) + BC encode each level + manifest.
pub fn cook(
    source_name: impl Into<String>,
    src: &RgbaImage,
    config: &CookConfig,
    cost: &mut FrameCost,
) -> Result<CookedTexture, EncodeError> {
    let chain = mip_chain(src, config.color_space, config.max_dimension, cost);
    let mut data = Vec::new();
    let mut mips = Vec::new();
    for (level, mip) in chain.iter().enumerate() {
        let encoded = encode_image(mip, config.format, config.refine_iters, cost)?;
        mips.push(MipEntry {
            level: level as u32,
            width: mip.width,
            height: mip.height,
            offset: data.len(),
            size: encoded.len(),
        });
        data.extend_from_slice(&encoded);
    }
    let mut hash = fnv1a64(&src.width.to_le_bytes(), 0xcbf2_9ce4_8422_2325);
    hash = fnv1a64(&src.height.to_le_bytes(), hash);
    hash = fnv1a64(&src.pixels, hash);
    let manifest = CookManifest {
        source_name: source_name.into(),
        source_hash: hash,
        format: config.format,
        color_space: config.color_space,
        total_bytes: data.len(),
        mips,
    };
    Ok(CookedTexture { manifest, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: u32, h: u32) -> RgbaImage {
        let mut pixels = Vec::new();
        for y in 0..h {
            for x in 0..w {
                pixels.extend_from_slice(&[
                    (x * 255 / w.max(1)) as u8,
                    (y * 255 / h.max(1)) as u8,
                    128,
                    255,
                ]);
            }
        }
        RgbaImage::new(w, h, pixels).unwrap()
    }

    #[test]
    fn mip_chain_dimensions_and_1x1_end() {
        let img = gradient(64, 32);
        let mut cost = FrameCost::new();
        let chain = mip_chain(&img, ColorSpace::SrgbNaive, 0, &mut cost);
        let dims: Vec<(u32, u32)> = chain.iter().map(|m| (m.width, m.height)).collect();
        assert_eq!(
            dims,
            vec![(64, 32), (32, 16), (16, 8), (8, 4), (4, 2), (2, 1), (1, 1)]
        );
    }

    #[test]
    fn mip_chain_npot_and_max_dimension_skip() {
        let img = gradient(100, 50);
        let mut cost = FrameCost::new();
        let chain = mip_chain(&img, ColorSpace::SrgbNaive, 32, &mut cost);
        assert!(chain[0].width <= 32 && chain[0].height <= 32);
        let last = chain.last().unwrap();
        assert_eq!((last.width, last.height), (1, 1));
    }

    #[test]
    fn downsample_averages_and_srgb_linear_is_brighter() {
        // Checkerboard black/white: naive avg = 127, linear avg ~= 188.
        let mut pixels = Vec::new();
        for y in 0..2 {
            for x in 0..2 {
                let v = if (x + y) % 2 == 0 { 0 } else { 255 };
                pixels.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let img = RgbaImage::new(2, 2, pixels).unwrap();
        let mut cost = FrameCost::new();
        let naive = downsample(&img, ColorSpace::SrgbNaive, &mut cost);
        let linear = downsample(&img, ColorSpace::SrgbLinear, &mut cost);
        assert!((naive.pixel(0, 0)[0] as i32 - 128).abs() <= 1);
        assert!(linear.pixel(0, 0)[0] > 180, "got {}", linear.pixel(0, 0)[0]);
    }

    #[test]
    fn bc1_solid_color_roundtrip_near_exact() {
        let img = RgbaImage::solid(16, 16, [200, 40, 90, 255]);
        let mut cost = FrameCost::new();
        let data = encode_image(&img, BcFormat::Bc1, 2, &mut cost).unwrap();
        assert_eq!(data.len(), 4 * 4 * 8);
        let decoded = decode_image(&data, 16, 16, BcFormat::Bc1).unwrap();
        assert!(mean_abs_error(&img, &decoded) < 4.0);
    }

    #[test]
    fn bc1_gradient_error_bounded_and_refinement_helps_or_matches() {
        let img = gradient(64, 64);
        let mut cost = FrameCost::new();
        let coarse = encode_image(&img, BcFormat::Bc1, 0, &mut cost).unwrap();
        let refined = encode_image(&img, BcFormat::Bc1, 4, &mut cost).unwrap();
        let e_coarse = mean_abs_error(&img, &decode_image(&coarse, 64, 64, BcFormat::Bc1).unwrap());
        let e_refined = mean_abs_error(
            &img,
            &decode_image(&refined, 64, 64, BcFormat::Bc1).unwrap(),
        );
        assert!(e_refined < 12.0, "refined MAE {e_refined}");
        assert!(e_refined <= e_coarse + 0.5, "{e_refined} vs {e_coarse}");
    }

    #[test]
    fn bc3_alpha_ramp_roundtrip() {
        let mut pixels = Vec::new();
        for _y in 0..4 {
            for x in 0..16 {
                pixels.extend_from_slice(&[255, 0, 0, (x * 17) as u8]);
            }
        }
        let img = RgbaImage::new(16, 4, pixels).unwrap();
        let mut cost = FrameCost::new();
        let data = encode_image(&img, BcFormat::Bc3, 1, &mut cost).unwrap();
        assert_eq!(data.len(), 4 * 1 * 16);
        let decoded = decode_image(&data, 16, 4, BcFormat::Bc3).unwrap();
        assert!(mean_abs_error(&img, &decoded) < 10.0);
        assert!(decoded.pixel(0, 0)[3] < 20);
        assert!(decoded.pixel(15, 0)[3] > 235);
    }

    #[test]
    fn bc7_astc_hooks_return_unsupported_not_fake_data() {
        let img = RgbaImage::solid(4, 4, [0, 0, 0, 255]);
        let mut cost = FrameCost::new();
        assert_eq!(
            encode_image(&img, BcFormat::Bc7, 0, &mut cost),
            Err(EncodeError::Unsupported(BcFormat::Bc7))
        );
        assert_eq!(
            encode_image(&img, BcFormat::Astc4x4, 0, &mut cost),
            Err(EncodeError::Unsupported(BcFormat::Astc4x4))
        );
    }

    #[test]
    fn cook_manifest_offsets_sizes_and_hash() {
        let img = gradient(32, 32);
        let config = CookConfig::for_tier(Tier::High, BcFormat::Bc3);
        let mut cost = FrameCost::new();
        let cooked = cook("hero_diffuse", &img, &config, &mut cost).unwrap();
        let m = &cooked.manifest;
        assert_eq!(m.mips.len(), 6); // 32,16,8,4,2,1
        assert_eq!(m.total_bytes, cooked.data.len());
        let mut expected_offset = 0;
        for mip in &m.mips {
            assert_eq!(mip.offset, expected_offset);
            let blocks = ((mip.width + 3) / 4) * ((mip.height + 3) / 4);
            assert_eq!(mip.size, blocks as usize * 16);
            expected_offset += mip.size;
        }
        // Hash changes when a pixel changes, stable otherwise.
        let again = cook("hero_diffuse", &img, &config, &mut cost).unwrap();
        assert_eq!(again.manifest.source_hash, m.source_hash);
        let mut changed = img.clone();
        changed.pixels[0] ^= 0xFF;
        let changed = cook("hero_diffuse", &changed, &config, &mut cost).unwrap();
        assert_ne!(changed.manifest.source_hash, m.source_hash);
        assert!(m.to_text().contains("format BC3"));
    }

    #[test]
    fn cook_tier_caps_dimension() {
        let img = gradient(1024, 16);
        let config = CookConfig::for_tier(Tier::Low, BcFormat::Bc1);
        let mut cost = FrameCost::new();
        let cooked = cook("wide", &img, &config, &mut cost).unwrap();
        assert!(cooked.manifest.mips[0].width <= 512);
    }

    #[test]
    fn decode_rejects_short_data() {
        assert!(decode_image(&[0; 4], 16, 16, BcFormat::Bc1).is_err());
    }
}
