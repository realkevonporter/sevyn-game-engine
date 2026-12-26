//! PNG encoder (slice 4; realism pass 2026-12-26) — real
//! fixed-Huffman deflate (LZ77 hash-chain matcher) + per-row
//! PNG filter selection (None/Sub/Up/Paeth by minimum sum of
//! absolute signed residuals). The v1 stored-deflate encoder
//! made every 256px texture 262 KB uncompressed; procedural
//! PBR maps now compress 4-10x. Decoding is the `image`
//! crate's job (texture.rs, feature "textures").

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_data = Vec::with_capacity(4 + data.len());
    crc_data.extend_from_slice(kind);
    crc_data.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_data).to_be_bytes());
}

struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter {
            out: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }
    /// Write `count` bits LSB-first (deflate bit order).
    fn bits(&mut self, value: u32, count: u32) {
        self.acc |= value << self.bits;
        self.bits += count;
        while self.bits >= 8 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }
    /// Write a Huffman code (stored MSB-first in the spec, so
    /// reverse it into the LSB-first stream).
    fn huff(&mut self, code: u32, count: u32) {
        let mut reversed = 0u32;
        for i in 0..count {
            reversed |= ((code >> (count - 1 - i)) & 1) << i;
        }
        self.bits(reversed, count);
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.acc & 0xff) as u8);
        }
        self.out
    }
}

/// Fixed-Huffman literal/length code for symbols 0..=287.
fn fixed_lit_code(sym: u32) -> (u32, u32) {
    match sym {
        0..=143 => (0x30 + sym, 8),
        144..=255 => (0x190 + (sym - 144), 9),
        256..=279 => (sym - 256, 7),
        _ => (0xc0 + (sym - 280), 8),
    }
}

const LENGTH_BASE: [u32; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Deflate (RFC 1951) fixed-Huffman block with greedy LZ77.
/// Hash chains over 3-byte sequences, 32 KiB window.
fn deflate_fixed(data: &[u8]) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.bits(1, 1); // BFINAL
    w.bits(0b01, 2); // BTYPE = fixed Huffman
    const HASH_BITS: u32 = 15;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let hash3 = |i: usize| -> usize {
        let v = (data[i] as u32) << 16 | (data[i + 1] as u32) << 8 | data[i + 2] as u32;
        ((v.wrapping_mul(0x9e37_79b1)) >> (32 - HASH_BITS)) as usize & (HASH_SIZE - 1)
    };
    let mut head = vec![-1i32; HASH_SIZE];
    let mut prev = vec![-1i32; data.len()];
    let emit_literal = |w: &mut BitWriter, byte: u8| {
        let (code, len) = fixed_lit_code(byte as u32);
        w.huff(code, len);
    };
    let mut i = 0usize;
    while i < data.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + 3 <= data.len() {
            let h = hash3(i);
            let mut candidate = head[h];
            let mut chain = 0;
            while candidate >= 0 && chain < 48 {
                let start = candidate as usize;
                let dist = i - start;
                if dist > 32768 {
                    break;
                }
                let max_len = (data.len() - i).min(258);
                let mut len = 0;
                while len < max_len && data[start + len] == data[i + len] {
                    len += 1;
                }
                if len >= 3 && len > best_len {
                    best_len = len;
                    best_dist = dist;
                    if len >= 258 {
                        break;
                    }
                }
                candidate = prev[start];
                chain += 1;
            }
            // Insert current position (and only it; positions
            // inside a match get inserted as we step through
            // the tail below for better ratios on repeats).
            prev[i] = head[h];
            head[h] = i as i32;
        }
        if best_len >= 3 {
            // Length symbol.
            let mut sym = 28usize;
            while sym > 0 && LENGTH_BASE[sym] as usize > best_len {
                sym -= 1;
            }
            let (code, len) = fixed_lit_code(257 + sym as u32);
            w.huff(code, len);
            if LENGTH_EXTRA[sym] > 0 {
                w.bits(best_len as u32 - LENGTH_BASE[sym], LENGTH_EXTRA[sym]);
            }
            // Distance symbol (fixed: 5-bit codes).
            let mut dsym = 29usize;
            while dsym > 0 && DIST_BASE[dsym] as usize > best_dist {
                dsym -= 1;
            }
            w.huff(dsym as u32, 5);
            if DIST_EXTRA[dsym] > 0 {
                w.bits(best_dist as u32 - DIST_BASE[dsym], DIST_EXTRA[dsym]);
            }
            // Insert hash entries for the matched span's tail so
            // later matches can anchor inside it.
            let end = i + best_len;
            let mut j = i + 1;
            while j + 3 <= data.len() && j < end {
                let h = hash3(j);
                prev[j] = head[h];
                head[h] = j as i32;
                j += 1;
            }
            i = end;
        } else {
            emit_literal(&mut w, data[i]);
            i += 1;
        }
    }
    let (code, len) = fixed_lit_code(256);
    w.huff(code, len);
    w.finish()
}

fn paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Filtered scanlines: per row pick None/Sub/Up/Paeth by the
/// smallest sum of |signed residual| (standard heuristic).
fn filtered_scanlines(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let stride = (width * 4) as usize;
    let bpp = 4usize;
    let mut out = Vec::with_capacity((stride + 1) * height as usize);
    for row in 0..height as usize {
        let cur = &rgba[row * stride..(row + 1) * stride];
        let prev_row: &[u8] = if row == 0 {
            &[]
        } else {
            &rgba[(row - 1) * stride..row * stride]
        };
        let mut best: Option<(u64, u8, Vec<u8>)> = None;
        for filter in [0u8, 1, 2, 4] {
            let mut filtered = Vec::with_capacity(stride);
            let mut score = 0u64;
            for i in 0..stride {
                let a = if i >= bpp { cur[i - bpp] as i32 } else { 0 };
                let b = if prev_row.is_empty() {
                    0
                } else {
                    prev_row[i] as i32
                };
                let c = if i >= bpp && !prev_row.is_empty() {
                    prev_row[i - bpp] as i32
                } else {
                    0
                };
                let predictor = match filter {
                    0 => 0,
                    1 => a,
                    2 => b,
                    _ => paeth(a, b, c),
                };
                let residual = (cur[i] as i32 - predictor).rem_euclid(256) as u8;
                score += (residual as i8).unsigned_abs() as u64;
                filtered.push(residual);
            }
            if best.as_ref().map(|(s, _, _)| score < *s).unwrap_or(true) {
                best = Some((score, filter, filtered));
            }
        }
        let (_, filter, filtered) = best.unwrap();
        out.push(filter);
        out.extend_from_slice(&filtered);
    }
    out
}

/// Encode RGBA8 (row-major, top first) as PNG bytes.
pub fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || rgba.len() != (width * height * 4) as usize {
        return Err(format!(
            "bad PNG input {width}x{height} with {} bytes",
            rgba.len()
        ));
    }
    let raw = filtered_scanlines(width, height, rgba);
    let compressed = deflate_fixed(&raw);
    let mut zlib = vec![0x78, 0x9c];
    zlib.extend_from_slice(&compressed);
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_signature_and_chunks() {
        let png = encode_png_rgba(2, 2, &[255, 0, 0, 255].repeat(4)).unwrap();
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[12..16], b"IHDR");
        assert!(encode_png_rgba(2, 2, &[0; 4]).is_err());
        assert!(encode_png_rgba(0, 2, &[]).is_err());
    }

    #[test]
    fn deflate_actually_compresses() {
        // Smooth gradient + flat areas (texture-like): the
        // realism maps must not ship stored/uncompressed.
        let (w, h) = (256u32, 256u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = (x / 2) as u8;
                rgba[i + 1] = (y / 2) as u8;
                rgba[i + 2] = 90;
                rgba[i + 3] = 255;
            }
        }
        let png = encode_png_rgba(w, h, &rgba).unwrap();
        assert!(
            png.len() < (w * h * 4) as usize / 8,
            "gradient PNG {} bytes vs raw {}",
            png.len(),
            w * h * 4
        );
        // Flat colour collapses to almost nothing.
        let flat = encode_png_rgba(128, 128, &[40, 42, 50, 255].repeat(128 * 128)).unwrap();
        assert!(flat.len() < 900, "flat PNG {} bytes", flat.len());
    }
}
