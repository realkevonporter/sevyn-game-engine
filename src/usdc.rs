//! USDC (USD crate) structural reader — bounded subset, honestly labeled.
//!
//! Spec basis: the AOUSD USD Core Specification (v1.0.1, 2025-12-12,
//! CC-BY-ND-4.0, published at github.com/aousd/specifications-public)
//! defines USDC byte layout; crate 0.8.0 is the canonical minimum and
//! readers must handle up to 0.13.0. This module was written from that
//! public specification's documented layout (bootstrap, TOC, section
//! forms, LZ4 wrapper, compressed-integer encoding).
//!
//! Implemented for real: bootstrap + TOC parsing with bounds checks,
//! TOKENS (own LZ4 block decoder), STRINGS, compressed-integer arrays,
//! FIELDS token indices + raw value-rep words, FIELDSETS, PATHS (raw
//! arrays + path reconstruction), SPECS (path/fieldset/type triples).
//!
//! Honest limits / blocker for the rest:
//! - **Value decoding is NOT implemented.** Turning a 64-bit value rep
//!   into typed values (arrays, dictionaries, list ops, splines, time
//!   samples, payloads/references composition) is the bulk of a crate
//!   reader and needs the spec's full value-type tables plus a
//!   conformance corpus of real .usdc files to validate against.
//!   [`decode_value_rep`] returns `Unsupported` instead of guessing.
//! - No composition (LIVERPS), no stage population: this reads one
//!   layer's structure, like the engine's existing USDA/FBX/USDA parsers
//!   read one file.
//! - Validation so far is against synthetic fixtures built to the
//!   documented layout (see tests), NOT against real OpenUSD-written
//!   files — no such fixture was available in the sandbox and none was
//!   fetched. First integration step: run against usdcat-produced files.
//! - Versions < 0.4.0 (uncompressed sections) and > 0.13.0 (newer than
//!   the spec) are rejected explicitly.

use crate::tier_cost::{FrameCost, Tier};

#[derive(Debug, Clone, Copy)]
pub struct UsdcConfig {
    pub max_file_bytes: usize,
    pub max_tokens: usize,
    pub max_entries: usize,
}

impl UsdcConfig {
    pub fn for_tier(tier: Tier) -> Self {
        match tier {
            Tier::Low => Self {
                max_file_bytes: 16 * 1024 * 1024,
                max_tokens: 100_000,
                max_entries: 1_000_000,
            },
            Tier::Medium => Self {
                max_file_bytes: 64 * 1024 * 1024,
                max_tokens: 500_000,
                max_entries: 4_000_000,
            },
            Tier::High | Tier::Ultra => Self {
                max_file_bytes: 256 * 1024 * 1024,
                max_tokens: 2_000_000,
                max_entries: 16_000_000,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum UsdcError {
    BadMagic,
    UnsupportedVersion { major: u8, minor: u8, patch: u8 },
    Truncated(String),
    Malformed(String),
    TooLarge(String),
    Unsupported(String),
}

impl std::fmt::Display for UsdcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UsdcError::BadMagic => write!(f, "not a USDC crate (bad PXR-USDC magic)"),
            UsdcError::UnsupportedVersion {
                major,
                minor,
                patch,
            } => {
                write!(f, "unsupported crate version {major}.{minor}.{patch}")
            }
            UsdcError::Truncated(m) => write!(f, "truncated: {m}"),
            UsdcError::Malformed(m) => write!(f, "malformed: {m}"),
            UsdcError::TooLarge(m) => write!(f, "too large: {m}"),
            UsdcError::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}
impl std::error::Error for UsdcError {}

type Result<T> = std::result::Result<T, UsdcError>;

// ---------- LZ4 block codec (own implementation) ----------

/// Decompress a raw LZ4 block (no frame header) to exactly
/// `expected_len` bytes.
pub fn lz4_block_decompress(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(expected_len);
    let mut i = 0usize;
    while i < input.len() {
        let token = input[i];
        i += 1;
        let mut literal_len = (token >> 4) as usize;
        if literal_len == 15 {
            loop {
                let b = *input
                    .get(i)
                    .ok_or_else(|| UsdcError::Truncated("lz4 literal length".into()))?;
                i += 1;
                literal_len += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        if i + literal_len > input.len() {
            return Err(UsdcError::Truncated("lz4 literals overrun input".into()));
        }
        out.extend_from_slice(&input[i..i + literal_len]);
        i += literal_len;
        if i >= input.len() {
            break; // last sequence is literals only
        }
        if i + 2 > input.len() {
            return Err(UsdcError::Truncated("lz4 match offset".into()));
        }
        let offset = u16::from_le_bytes([input[i], input[i + 1]]) as usize;
        i += 2;
        if offset == 0 || offset > out.len() {
            return Err(UsdcError::Malformed(format!(
                "lz4 match offset {offset} with {} bytes output",
                out.len()
            )));
        }
        let mut match_len = (token & 0x0F) as usize;
        if match_len == 15 {
            loop {
                let b = *input
                    .get(i)
                    .ok_or_else(|| UsdcError::Truncated("lz4 match length".into()))?;
                i += 1;
                match_len += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        match_len += 4; // minmatch
        let start = out.len() - offset;
        for k in 0..match_len {
            let byte = out[start + k];
            out.push(byte);
        }
        if out.len() > expected_len {
            return Err(UsdcError::Malformed(
                "lz4 output exceeds expected length".into(),
            ));
        }
    }
    if out.len() != expected_len {
        return Err(UsdcError::Malformed(format!(
            "lz4 decoded {} bytes, expected {expected_len}",
            out.len()
        )));
    }
    Ok(out)
}

/// Literal-only LZ4 block encoder. Valid LZ4 (no matches); used for
/// test fixtures and any future writer path where ratio doesn't matter.
pub fn lz4_block_compress_literals(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut remaining = input;
    // LZ4 sequences: emit literals in one final sequence.
    let len = remaining.len();
    if len < 15 {
        out.push((len as u8) << 4);
    } else {
        out.push(0xF0);
        let mut extra = len - 15;
        while extra >= 255 {
            out.push(255);
            extra -= 255;
        }
        out.push(extra as u8);
    }
    out.extend_from_slice(remaining);
    remaining = &[];
    let _ = remaining;
    out
}

/// OpenUSD TfFastCompression wrapper: first byte is chunk count;
/// 0 = rest is one LZ4 block; otherwise each chunk is i32 size + block.
pub fn tf_decompress(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let (&chunks, rest) = input
        .split_first()
        .ok_or_else(|| UsdcError::Truncated("tf compression wrapper".into()))?;
    if chunks == 0 {
        return lz4_block_decompress(rest, expected_len);
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0usize;
    for _ in 0..chunks {
        if pos + 4 > rest.len() {
            return Err(UsdcError::Truncated("tf chunk size".into()));
        }
        let size = i32::from_le_bytes(rest[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + size > rest.len() {
            return Err(UsdcError::Truncated("tf chunk data".into()));
        }
        // Each chunk decompresses to at most the remaining expected
        // bytes; the exact split is not stored, so decode with the
        // remaining length as the cap and accept the final total.
        let remaining = expected_len - out.len();
        let decoded = lz4_block_decompress_capped(&rest[pos..pos + size], remaining)?;
        out.extend_from_slice(&decoded);
        pos += size;
    }
    if out.len() != expected_len {
        return Err(UsdcError::Malformed(format!(
            "tf decoded {} bytes, expected {expected_len}",
            out.len()
        )));
    }
    Ok(out)
}

fn lz4_block_decompress_capped(input: &[u8], cap: usize) -> Result<Vec<u8>> {
    // Decode without knowing exact length: try cap, then trim check by
    // re-running the exact decoder against the produced length is
    // circular; instead decode with a sentinel expected = cap and
    // accept shorter output via a tolerant path.
    match lz4_block_decompress(input, cap) {
        Ok(v) => Ok(v),
        Err(UsdcError::Malformed(m)) if m.contains("expected") => {
            // Produced fewer bytes than cap: decode again measuring.
            // The block is self-terminating, so decode with a large
            // expected and parse the produced count from the error is
            // fragile — do a direct tolerant decode instead.
            lz4_block_decompress_tolerant(input, cap)
        }
        Err(e) => Err(e),
    }
}

fn lz4_block_decompress_tolerant(input: &[u8], cap: usize) -> Result<Vec<u8>> {
    // Same algorithm as lz4_block_decompress but final length may be
    // <= cap. Implemented by padding expected via a wrapper struct:
    // simplest correct approach is duplicating the loop with a flag.
    let mut out: Vec<u8> = Vec::new();
    let mut i = 0usize;
    while i < input.len() {
        let token = input[i];
        i += 1;
        let mut literal_len = (token >> 4) as usize;
        if literal_len == 15 {
            loop {
                let b = *input
                    .get(i)
                    .ok_or_else(|| UsdcError::Truncated("lz4 literal length".into()))?;
                i += 1;
                literal_len += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        if i + literal_len > input.len() {
            return Err(UsdcError::Truncated("lz4 literals".into()));
        }
        out.extend_from_slice(&input[i..i + literal_len]);
        i += literal_len;
        if i >= input.len() {
            break;
        }
        if i + 2 > input.len() {
            return Err(UsdcError::Truncated("lz4 offset".into()));
        }
        let offset = u16::from_le_bytes([input[i], input[i + 1]]) as usize;
        i += 2;
        if offset == 0 || offset > out.len() {
            return Err(UsdcError::Malformed("lz4 offset".into()));
        }
        let mut match_len = (token & 0x0F) as usize;
        if match_len == 15 {
            loop {
                let b = *input
                    .get(i)
                    .ok_or_else(|| UsdcError::Truncated("lz4 match length".into()))?;
                i += 1;
                match_len += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        match_len += 4;
        let start = out.len() - offset;
        for k in 0..match_len {
            let byte = out[start + k];
            out.push(byte);
        }
        if out.len() > cap {
            return Err(UsdcError::Malformed("lz4 chunk exceeds cap".into()));
        }
    }
    Ok(out)
}

pub fn tf_compress_literals(input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8]; // one chunk
    out.extend_from_slice(&lz4_block_compress_literals(input));
    out
}

// ---------- compressed integers ----------

/// Decode a compressed-integer array per the spec: u64 compressed size,
/// then a Tf/LZ4 block decompressing to [common value][2-bit codes]
/// [non-common diffs]. Element = previous + diff (first from 0).
/// Returns (values, bytes consumed from `input`).
pub fn decode_compressed_ints(
    input: &[u8],
    count: usize,
    width64: bool,
) -> Result<(Vec<i64>, usize)> {
    if input.len() < 8 {
        return Err(UsdcError::Truncated("compressed ints size".into()));
    }
    let compressed_size = u64::from_le_bytes(input[0..8].try_into().unwrap()) as usize;
    if 8 + compressed_size > input.len() {
        return Err(UsdcError::Truncated("compressed ints block".into()));
    }
    let block = &input[8..8 + compressed_size];
    // Decompressed size is not stored; decode tolerantly with a cap:
    // common(4/8) + codes(ceil(count/4)) + count * width.
    let elem = if width64 { 8 } else { 4 };
    let cap = elem + count.div_ceil(4) + count * elem;
    let raw = tf_decompress_capped(block, cap)?;
    if raw.len() < elem + count.div_ceil(4) {
        return Err(UsdcError::Truncated("compressed ints payload".into()));
    }
    let common: i64 = if width64 {
        i64::from_le_bytes(raw[0..8].try_into().unwrap())
    } else {
        i32::from_le_bytes(raw[0..4].try_into().unwrap()) as i64
    };
    let codes_start = elem;
    let mut pos = codes_start + count.div_ceil(4);
    let read_signed = |raw: &[u8], pos: &mut usize, bytes: usize| -> Result<i64> {
        if *pos + bytes > raw.len() {
            return Err(UsdcError::Truncated("compressed int diff".into()));
        }
        let mut buf = [0u8; 8];
        buf[..bytes].copy_from_slice(&raw[*pos..*pos + bytes]);
        // Sign-extend.
        if bytes < 8 && raw[*pos + bytes - 1] & 0x80 != 0 {
            for b in &mut buf[bytes..] {
                *b = 0xFF;
            }
        }
        *pos += bytes;
        Ok(i64::from_le_bytes(buf))
    };
    let mut values = Vec::with_capacity(count);
    let mut prev: i64 = 0;
    for i in 0..count {
        let code_byte = raw[codes_start + i / 4];
        let code = (code_byte >> ((i % 4) * 2)) & 0b11;
        let diff = match (code, width64) {
            (0, _) => common,
            (1, false) => read_signed(&raw, &mut pos, 1)?,
            (2, false) => read_signed(&raw, &mut pos, 2)?,
            (3, false) => read_signed(&raw, &mut pos, 4)?,
            (1, true) => read_signed(&raw, &mut pos, 2)?,
            (2, true) => read_signed(&raw, &mut pos, 4)?,
            (3, true) => read_signed(&raw, &mut pos, 8)?,
            _ => unreachable!(),
        };
        prev = prev.wrapping_add(diff);
        values.push(prev);
    }
    Ok((values, 8 + compressed_size))
}

fn tf_decompress_capped(input: &[u8], cap: usize) -> Result<Vec<u8>> {
    let (&chunks, rest) = input
        .split_first()
        .ok_or_else(|| UsdcError::Truncated("tf wrapper".into()))?;
    if chunks == 0 {
        return lz4_block_decompress_tolerant(rest, cap);
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    for _ in 0..chunks {
        if pos + 4 > rest.len() {
            return Err(UsdcError::Truncated("tf chunk size".into()));
        }
        let size = i32::from_le_bytes(rest[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + size > rest.len() {
            return Err(UsdcError::Truncated("tf chunk".into()));
        }
        let decoded = lz4_block_decompress_tolerant(&rest[pos..pos + size], cap - out.len())?;
        out.extend_from_slice(&decoded);
        pos += size;
    }
    Ok(out)
}

// ---------- crate structure ----------

#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    pub name: String,
    pub start: usize,
    pub size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecType {
    Unknown = 0,
    Attribute = 1,
    Connection = 2,
    Expression = 3,
    Mapper = 4,
    MapperArgument = 5,
    Prim = 6,
    PseudoRoot = 7,
    Relationship = 8,
    RelationshipTarget = 9,
    Variant = 10,
    VariantSet = 11,
}

impl SpecType {
    fn from_i64(v: i64) -> Option<Self> {
        Some(match v {
            0 => Self::Unknown,
            1 => Self::Attribute,
            2 => Self::Connection,
            3 => Self::Expression,
            4 => Self::Mapper,
            5 => Self::MapperArgument,
            6 => Self::Prim,
            7 => Self::PseudoRoot,
            8 => Self::Relationship,
            9 => Self::RelationshipTarget,
            10 => Self::Variant,
            11 => Self::VariantSet,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    pub path_index: usize,
    pub field_set_index: usize,
    pub spec_type: SpecType,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct CrateLayer {
    pub version: (u8, u8, u8),
    pub sections: Vec<Section>,
    pub tokens: Vec<String>,
    /// String table: indices into tokens.
    pub strings: Vec<u32>,
    /// Field name token indices.
    pub field_token_indices: Vec<u32>,
    /// Raw 64-bit value reps, parallel to field_token_indices.
    /// NOT decoded (see module limits).
    pub field_value_reps: Vec<u64>,
    /// Field sets: runs of field indices.
    pub field_sets: Vec<Vec<u32>>,
    /// Reconstructed absolute paths, indexed by path index.
    pub paths: Vec<String>,
    pub specs: Vec<Spec>,
}

impl CrateLayer {
    pub fn token(&self, index: u32) -> Option<&str> {
        self.tokens.get(index as usize).map(|s| s.as_str())
    }
    /// Field names for a spec, via its field set.
    pub fn spec_field_names(&self, spec: &Spec) -> Vec<Option<&str>> {
        // field_set_index is the start offset into the flattened
        // field-set runs; our field_sets are already split, so map by
        // cumulative length.
        let mut offset = 0usize;
        for set in &self.field_sets {
            if offset == spec.field_set_index {
                return set
                    .iter()
                    .map(|&fi| {
                        self.field_token_indices
                            .get(fi as usize)
                            .and_then(|&ti| self.token(ti))
                    })
                    .collect();
            }
            offset += set.len() + 1; // + terminator
        }
        Vec::new()
    }
}

/// Value decoding is the documented blocker (see module docs).
pub fn decode_value_rep(_rep: u64) -> Result<()> {
    Err(UsdcError::Unsupported(
        "USDC value-rep decoding not implemented: needs spec value-type \
         tables + real-file conformance corpus; structural layer only"
            .into(),
    ))
}

fn read_u64(data: &[u8], offset: usize) -> Result<u64> {
    data.get(offset..offset + 8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| UsdcError::Truncated(format!("u64 at {offset}")))
}

pub fn parse_crate(data: &[u8], config: &UsdcConfig, cost: &mut FrameCost) -> Result<CrateLayer> {
    if data.len() > config.max_file_bytes {
        return Err(UsdcError::TooLarge(format!(
            "{} bytes > tier cap {}",
            data.len(),
            config.max_file_bytes
        )));
    }
    if data.len() < 32 {
        return Err(UsdcError::Truncated("bootstrap".into()));
    }
    if &data[0..8] != b"PXR-USDC" {
        return Err(UsdcError::BadMagic);
    }
    let version = (data[8], data[9], data[10]);
    // Spec: readers handle up to 0.13.0; this subset needs >= 0.4.0
    // (compressed structural sections).
    if version.0 != 0 || version.1 > 13 || version.1 < 4 {
        return Err(UsdcError::UnsupportedVersion {
            major: version.0,
            minor: version.1,
            patch: version.2,
        });
    }
    let toc_offset = read_u64(data, 16)? as usize;
    if toc_offset + 8 > data.len() {
        return Err(UsdcError::Truncated("TOC offset outside file".into()));
    }
    let section_count = read_u64(data, toc_offset)? as usize;
    if section_count > 64 {
        return Err(UsdcError::Malformed(format!(
            "implausible section count {section_count}"
        )));
    }
    let mut sections = Vec::new();
    for i in 0..section_count {
        let entry = toc_offset + 8 + i * 32;
        if entry + 32 > data.len() {
            return Err(UsdcError::Truncated("TOC entry".into()));
        }
        let name_bytes = &data[entry..entry + 16];
        let name_end = name_bytes.iter().position(|&b| b == 0).unwrap_or(16);
        let name = String::from_utf8_lossy(&name_bytes[..name_end]).into_owned();
        let start = read_u64(data, entry + 16)? as usize;
        let size = read_u64(data, entry + 24)? as usize;
        if start
            .checked_add(size)
            .map(|end| end > data.len())
            .unwrap_or(true)
        {
            return Err(UsdcError::Truncated(format!(
                "section {name} [{start}, +{size}) outside file"
            )));
        }
        sections.push(Section { name, start, size });
    }
    cost.add_bytes(data.len() as u64);

    let section_data = |name: &str| -> Option<&[u8]> {
        sections
            .iter()
            .find(|s| s.name == name)
            .map(|s| &data[s.start..s.start + s.size])
    };

    let mut layer = CrateLayer {
        version,
        sections: sections.clone(),
        ..Default::default()
    };

    // TOKENS: u64 count, u64 uncompressed size, u64 compressed size,
    // then Tf/LZ4 block of NUL-terminated UTF-8 strings.
    if let Some(sec) = section_data("TOKENS") {
        if sec.len() < 24 {
            return Err(UsdcError::Truncated("TOKENS header".into()));
        }
        let count = read_u64(sec, 0)? as usize;
        let uncompressed = read_u64(sec, 8)? as usize;
        let compressed = read_u64(sec, 16)? as usize;
        if count > config.max_tokens {
            return Err(UsdcError::TooLarge(format!("{count} tokens")));
        }
        if 24 + compressed > sec.len() {
            return Err(UsdcError::Truncated("TOKENS block".into()));
        }
        let raw = tf_decompress(&sec[24..24 + compressed], uncompressed)?;
        let mut tokens = Vec::with_capacity(count);
        let mut start = 0usize;
        for i in 0..raw.len() {
            if raw[i] == 0 {
                tokens.push(
                    String::from_utf8(raw[start..i].to_vec())
                        .map_err(|_| UsdcError::Malformed("token is not UTF-8".into()))?,
                );
                start = i + 1;
            }
        }
        if tokens.len() != count {
            return Err(UsdcError::Malformed(format!(
                "TOKENS declares {count}, decoded {}",
                tokens.len()
            )));
        }
        layer.tokens = tokens;
        cost.add_items(count as u64);
    }

    // STRINGS: u64 count, then u32 token indices.
    if let Some(sec) = section_data("STRINGS") {
        if sec.len() < 8 {
            return Err(UsdcError::Truncated("STRINGS header".into()));
        }
        let count = read_u64(sec, 0)? as usize;
        if count > config.max_entries || 8 + count * 4 > sec.len() {
            return Err(UsdcError::Truncated("STRINGS body".into()));
        }
        layer.strings = (0..count)
            .map(|i| u32::from_le_bytes(sec[8 + i * 4..8 + i * 4 + 4].try_into().unwrap()))
            .collect();
    }

    // FIELDS: u64 count; compressed token indices; u64 size + Tf/LZ4
    // array of u64 value reps.
    if let Some(sec) = section_data("FIELDS") {
        if sec.len() < 8 {
            return Err(UsdcError::Truncated("FIELDS header".into()));
        }
        let count = read_u64(sec, 0)? as usize;
        if count > config.max_entries {
            return Err(UsdcError::TooLarge(format!("{count} fields")));
        }
        let (token_indices, consumed) = decode_compressed_ints(&sec[8..], count, false)?;
        layer.field_token_indices = token_indices
            .iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| UsdcError::Malformed(format!("field token index {v}")))
            })
            .collect::<Result<Vec<u32>>>()?;
        let rest = &sec[8 + consumed..];
        if rest.len() < 8 {
            return Err(UsdcError::Truncated("FIELDS value reps size".into()));
        }
        let reps_size = read_u64(rest, 0)? as usize;
        if 8 + reps_size > rest.len() {
            return Err(UsdcError::Truncated("FIELDS value reps block".into()));
        }
        let raw = tf_decompress(&rest[8..8 + reps_size], count * 8)?;
        layer.field_value_reps = (0..count)
            .map(|i| u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap()))
            .collect();
        cost.add_items(count as u64);
    }

    // FIELDSETS: u64 count (total indices incl. terminators), then
    // compressed field indices; runs end with 0xFFFFFFFF (-1 as i32).
    if let Some(sec) = section_data("FIELDSETS") {
        if sec.len() < 8 {
            return Err(UsdcError::Truncated("FIELDSETS header".into()));
        }
        let count = read_u64(sec, 0)? as usize;
        if count > config.max_entries {
            return Err(UsdcError::TooLarge(format!("{count} fieldset entries")));
        }
        let (indices, _) = decode_compressed_ints(&sec[8..], count, false)?;
        let mut current = Vec::new();
        for v in indices {
            if v == -1 {
                layer.field_sets.push(std::mem::take(&mut current));
            } else {
                current.push(
                    u32::try_from(v)
                        .map_err(|_| UsdcError::Malformed(format!("fieldset index {v}")))?,
                );
            }
        }
        if !current.is_empty() {
            return Err(UsdcError::Malformed(
                "FIELDSETS final run missing terminator".into(),
            ));
        }
    }

    // PATHS: u64 count, then three compressed arrays.
    if let Some(sec) = section_data("PATHS") {
        if sec.len() < 8 {
            return Err(UsdcError::Truncated("PATHS header".into()));
        }
        let count = read_u64(sec, 0)? as usize;
        if count > config.max_entries {
            return Err(UsdcError::TooLarge(format!("{count} paths")));
        }
        let mut offset = 8;
        let (path_indices, c) = decode_compressed_ints(&sec[offset..], count, false)?;
        offset += c;
        let (element_tokens, c) = decode_compressed_ints(&sec[offset..], count, false)?;
        offset += c;
        let (jumps, _) = decode_compressed_ints(&sec[offset..], count, false)?;
        layer.paths =
            reconstruct_paths(&layer.tokens, &path_indices, &element_tokens, &jumps, count)?;
        cost.add_items(count as u64);
    }

    // SPECS: u64 count, then three compressed arrays.
    if let Some(sec) = section_data("SPECS") {
        if sec.len() < 8 {
            return Err(UsdcError::Truncated("SPECS header".into()));
        }
        let count = read_u64(sec, 0)? as usize;
        if count > config.max_entries {
            return Err(UsdcError::TooLarge(format!("{count} specs")));
        }
        let mut offset = 8;
        let (path_indices, c) = decode_compressed_ints(&sec[offset..], count, false)?;
        offset += c;
        let (fieldset_indices, c) = decode_compressed_ints(&sec[offset..], count, false)?;
        offset += c;
        let (spec_types, _) = decode_compressed_ints(&sec[offset..], count, false)?;
        for i in 0..count {
            layer.specs.push(Spec {
                path_index: usize::try_from(path_indices[i])
                    .map_err(|_| UsdcError::Malformed("spec path index".into()))?,
                field_set_index: usize::try_from(fieldset_indices[i])
                    .map_err(|_| UsdcError::Malformed("spec fieldset index".into()))?,
                spec_type: SpecType::from_i64(spec_types[i])
                    .ok_or_else(|| UsdcError::Malformed(format!("spec type {}", spec_types[i])))?,
            });
        }
        cost.add_items(count as u64);
    }

    Ok(layer)
}

/// Reconstruct absolute paths from the DFS arrays. Jump semantics:
/// >0 child next, sibling `jump` entries ahead; 0 sibling next, no
/// child; -1 child next, no sibling; -2 leaf. Element token positive =
/// prim step `/name`, negative = property step `.name` (token index is
/// the absolute value). First entry is the root `/`.
fn reconstruct_paths(
    tokens: &[String],
    path_indices: &[i64],
    element_tokens: &[i64],
    jumps: &[i64],
    count: usize,
) -> Result<Vec<String>> {
    let mut paths = vec![String::new(); count];
    // Stack of (path string, sibling position that pops this frame).
    let mut stack: Vec<(String, Option<usize>)> = Vec::new();
    for pos in 0..count {
        while let Some((_, Some(sibling_at))) = stack.last() {
            if *sibling_at == pos {
                stack.pop();
            } else {
                break;
            }
        }
        let parent_path = stack.last().map(|(p, _)| p.clone()).unwrap_or_default();
        let element = element_tokens[pos];
        let path = if pos == 0 {
            "/".to_string()
        } else {
            let token_index = element.unsigned_abs() as usize;
            let name = tokens.get(token_index).ok_or_else(|| {
                UsdcError::Malformed(format!("path element token {token_index} out of range"))
            })?;
            if element > 0 {
                if parent_path == "/" {
                    format!("/{name}")
                } else {
                    format!("{parent_path}/{name}")
                }
            } else if element < 0 {
                format!("{parent_path}.{name}")
            } else {
                return Err(UsdcError::Malformed(
                    "path element token 0 (never valid)".into(),
                ));
            }
        };
        let path_index = usize::try_from(path_indices[pos])
            .map_err(|_| UsdcError::Malformed("path index".into()))?;
        if path_index >= count {
            return Err(UsdcError::Malformed(format!(
                "path index {path_index} >= count {count}"
            )));
        }
        paths[path_index] = path.clone();
        match jumps[pos] {
            j if j > 0 => {
                stack.push((path, Some(pos + j as usize)));
            }
            -1 => {
                stack.push((path, None));
            }
            0 | -2 => {}
            other => {
                return Err(UsdcError::Malformed(format!("path jump {other}")));
            }
        }
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz4_roundtrip_literals_and_matches() {
        let data = b"hello hello hello hello world world world";
        let compressed = tf_compress_literals(data);
        let out = tf_decompress(&compressed, data.len()).unwrap();
        assert_eq!(out, data);
        // Hand-built block with a match: literals "abcd", offset 4,
        // match length token low nibble 0 => 4 bytes => "abcdabcd".
        let block = [0x40u8, b'a', b'b', b'c', b'd', 4, 0];
        let out = lz4_block_decompress(&block, 8).unwrap();
        assert_eq!(out, b"abcdabcd");
        // Overlapping match (RLE): "a" + offset 1, len 4+5=9 => 10 a's.
        let block = [0x15u8, b'a', 1, 0];
        let out = lz4_block_decompress(&block, 10).unwrap();
        assert_eq!(out, vec![b'a'; 10]);
    }

    #[test]
    fn lz4_rejects_bad_offset_and_length() {
        let block = [0x10u8, b'a', 5, 0]; // offset beyond output
        assert!(lz4_block_decompress(&block, 5).is_err());
        let block = [0x40u8, b'a', b'b', b'c', b'd'];
        assert!(lz4_block_decompress(&block, 99).is_err());
    }

    /// Spec-encoding helper for fixtures: choose common = most frequent
    /// diff, emit codes + diffs, wrap in Tf/LZ4 literals.
    fn encode_compressed_ints(values: &[i64]) -> Vec<u8> {
        let mut diffs = Vec::new();
        let mut prev = 0i64;
        for &v in values {
            diffs.push(v - prev);
            prev = v;
        }
        // Most frequent diff.
        let mut common = 0i64;
        let mut best_count = 0;
        for &d in &diffs {
            let c = diffs.iter().filter(|&&x| x == d).count();
            if c > best_count {
                best_count = c;
                common = d;
            }
        }
        let mut codes = vec![0u8; values.len().div_ceil(4)];
        let mut payload = Vec::new();
        payload.extend_from_slice(&(common as i32).to_le_bytes());
        let mut diff_bytes = Vec::new();
        for (i, &d) in diffs.iter().enumerate() {
            let code: u8 = if d == common {
                0
            } else if (-128..=127).contains(&d) {
                diff_bytes.extend_from_slice(&(d as i8).to_le_bytes());
                1
            } else if (-32768..=32767).contains(&d) {
                diff_bytes.extend_from_slice(&(d as i16).to_le_bytes());
                2
            } else {
                diff_bytes.extend_from_slice(&(d as i32).to_le_bytes());
                3
            };
            codes[i / 4] |= code << ((i % 4) * 2);
        }
        payload.extend_from_slice(&codes);
        payload.extend_from_slice(&diff_bytes);
        let compressed = tf_compress_literals(&payload);
        let mut out = Vec::new();
        out.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        out.extend_from_slice(&compressed);
        out
    }

    #[test]
    fn compressed_ints_roundtrip() {
        for values in [
            vec![123, 124, 125, 100125],
            vec![0, 1, 2, 3, 4, 5],
            vec![5, -1, 5, -1, 5, -1],
            vec![100000, -100000, 0, 42],
            vec![],
            vec![7],
        ] {
            let encoded = encode_compressed_ints(&values);
            let (decoded, consumed) =
                decode_compressed_ints(&encoded, values.len(), false).unwrap();
            assert_eq!(decoded, values, "values {values:?}");
            assert_eq!(consumed, encoded.len());
        }
    }

    /// Build a synthetic crate to the documented layout:
    /// tokens ["", "World", "Cube", "xformOp:translate", "Mesh"],
    /// paths /, /World, /World/Cube, /World/Cube.xformOp:translate
    /// specs: pseudo-root, prim World, prim Cube, attribute.
    fn synthetic_crate() -> Vec<u8> {
        let tokens = ["", "World", "Cube", "xformOp:translate", "Mesh"];
        let mut token_bytes = Vec::new();
        for t in tokens {
            token_bytes.extend_from_slice(t.as_bytes());
            token_bytes.push(0);
        }
        let mut tokens_sec = Vec::new();
        tokens_sec.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        tokens_sec.extend_from_slice(&(token_bytes.len() as u64).to_le_bytes());
        let compressed = tf_compress_literals(&token_bytes);
        tokens_sec.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        tokens_sec.extend_from_slice(&compressed);

        let mut strings_sec = Vec::new();
        strings_sec.extend_from_slice(&1u64.to_le_bytes());
        strings_sec.extend_from_slice(&4u32.to_le_bytes()); // "Mesh"

        // Fields: token indices [3] (xformOp:translate), one raw rep.
        let mut fields_sec = Vec::new();
        fields_sec.extend_from_slice(&1u64.to_le_bytes());
        fields_sec.extend_from_slice(&encode_compressed_ints(&[3]));
        let reps = tf_compress_literals(&0xDEAD_BEEFu64.to_le_bytes());
        fields_sec.extend_from_slice(&(reps.len() as u64).to_le_bytes());
        fields_sec.extend_from_slice(&reps);

        // Fieldsets: [0, -1] one set containing field 0; plus empty set
        // [-1] for prims. Flattened: [0,-1,-1], count 3.
        let mut fieldsets_sec = Vec::new();
        fieldsets_sec.extend_from_slice(&3u64.to_le_bytes());
        fieldsets_sec.extend_from_slice(&encode_compressed_ints(&[0, -1, -1]));

        // Paths DFS: /(idx0, tok0? root element 0 special-cased, jump -1)
        // /World (idx1, tok+1, jump -1), /World/Cube (idx2, tok+2,
        // jump -1), .xformOp:translate (idx3, tok-3, jump -2)
        let mut paths_sec = Vec::new();
        paths_sec.extend_from_slice(&4u64.to_le_bytes());
        paths_sec.extend_from_slice(&encode_compressed_ints(&[0, 1, 2, 3]));
        paths_sec.extend_from_slice(&encode_compressed_ints(&[0, 1, 2, -3]));
        paths_sec.extend_from_slice(&encode_compressed_ints(&[-1, -1, -1, -2]));

        // Specs: (path0, fieldset2, pseudoRoot7), (path1, fs2, prim6),
        // (path2, fs2, prim6), (path3, fs0, attribute1)
        let mut specs_sec = Vec::new();
        specs_sec.extend_from_slice(&4u64.to_le_bytes());
        specs_sec.extend_from_slice(&encode_compressed_ints(&[0, 1, 2, 3]));
        specs_sec.extend_from_slice(&encode_compressed_ints(&[2, 2, 2, 0]));
        specs_sec.extend_from_slice(&encode_compressed_ints(&[7, 6, 6, 1]));

        let sections: Vec<(&str, Vec<u8>)> = vec![
            ("TOKENS", tokens_sec),
            ("STRINGS", strings_sec),
            ("FIELDS", fields_sec),
            ("FIELDSETS", fieldsets_sec),
            ("PATHS", paths_sec),
            ("SPECS", specs_sec),
        ];
        // 88-byte header, sections, TOC.
        let mut out = vec![0u8; 88];
        out[0..8].copy_from_slice(b"PXR-USDC");
        out[8] = 0;
        out[9] = 8; // version 0.8.0
        out[10] = 0;
        let mut toc_entries = Vec::new();
        for (name, sec) in &sections {
            let start = out.len();
            out.extend_from_slice(sec);
            toc_entries.push((name.to_string(), start, sec.len()));
        }
        let toc_offset = out.len();
        out[16..24].copy_from_slice(&(toc_offset as u64).to_le_bytes());
        out.extend_from_slice(&(toc_entries.len() as u64).to_le_bytes());
        for (name, start, size) in toc_entries {
            let mut name_buf = [0u8; 16];
            name_buf[..name.len()].copy_from_slice(name.as_bytes());
            out.extend_from_slice(&name_buf);
            out.extend_from_slice(&(start as u64).to_le_bytes());
            out.extend_from_slice(&(size as u64).to_le_bytes());
        }
        out
    }

    #[test]
    fn synthetic_crate_parses_structure() {
        let data = synthetic_crate();
        let mut cost = FrameCost::new();
        let layer = parse_crate(&data, &UsdcConfig::for_tier(Tier::Medium), &mut cost).unwrap();
        assert_eq!(layer.version, (0, 8, 0));
        assert_eq!(
            layer.tokens,
            vec!["", "World", "Cube", "xformOp:translate", "Mesh"]
        );
        assert_eq!(layer.strings, vec![4]);
        assert_eq!(layer.field_token_indices, vec![3]);
        assert_eq!(layer.field_value_reps, vec![0xDEAD_BEEF]);
        assert_eq!(layer.field_sets, vec![vec![0], vec![]]);
        assert_eq!(
            layer.paths,
            vec![
                "/",
                "/World",
                "/World/Cube",
                "/World/Cube.xformOp:translate"
            ]
        );
        assert_eq!(layer.specs.len(), 4);
        assert_eq!(layer.specs[0].spec_type, SpecType::PseudoRoot);
        assert_eq!(layer.specs[2].spec_type, SpecType::Prim);
        assert_eq!(layer.specs[3].spec_type, SpecType::Attribute);
        assert_eq!(
            layer.spec_field_names(&layer.specs[3]),
            vec![Some("xformOp:translate")]
        );
    }

    #[test]
    fn crate_rejects_bad_magic_version_and_truncation() {
        let config = UsdcConfig::for_tier(Tier::Medium);
        let mut cost = FrameCost::new();
        assert_eq!(
            parse_crate(b"#usda 1.0\n", &config, &mut cost),
            Err(UsdcError::Truncated("bootstrap".into()))
        );
        let mut data = synthetic_crate();
        data[0] = b'X';
        assert_eq!(
            parse_crate(&data, &config, &mut cost),
            Err(UsdcError::BadMagic)
        );
        let mut data = synthetic_crate();
        data[9] = 99; // version 0.99.0, newer than spec
        assert!(matches!(
            parse_crate(&data, &config, &mut cost),
            Err(UsdcError::UnsupportedVersion { .. })
        ));
        let data = synthetic_crate();
        assert!(parse_crate(&data[..data.len() / 2], &config, &mut cost).is_err());
    }

    #[test]
    fn value_decoding_is_explicitly_unsupported() {
        assert!(matches!(
            decode_value_rep(0),
            Err(UsdcError::Unsupported(_))
        ));
    }

    #[test]
    fn sibling_paths_reconstruct() {
        // /, /A (child B, sibling C ahead), /A/B leaf, /C leaf
        // DFS: root(-1), A(jump=2 -> sibling at pos 3), B(-2), C(-2)
        let tokens = vec!["".into(), "A".into(), "B".into(), "C".into()];
        let paths =
            reconstruct_paths(&tokens, &[0, 1, 2, 3], &[0, 1, 2, 3], &[-1, 2, -2, -2], 4).unwrap();
        assert_eq!(paths, vec!["/", "/A", "/A/B", "/C"]);
    }
}
