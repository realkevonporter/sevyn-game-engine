//! Draw-list wire protocol (sevyn-gamed RENDER payload).
//!
//! Shape (ts/engine.ts drawListJson):
//!   {"w":W,"h":H,"quads":[[x,y,w,h,"#rrggbb",radius,z,
//!                          material,phase],...]}
//! Slice 2 sent 7 fields per quad (no material/phase); slice 3
//! appends material id + phase. The parser accepts both — an old
//! app against a new daemon renders flat, never errors — and
//! rejects anything malformed with a reason, never a panic.
//! Colour strings are interned by the caller (the daemon leaks
//! one copy per distinct colour, bounded by the palette).

use std::collections::HashMap;

use crate::render::{Material, Quad};

pub const MAX_QUADS: usize = 4096;
pub const MAX_W: u32 = 1920;
pub const MAX_H: u32 = 1080;

fn number_after(json: &str, key: &str) -> Option<f64> {
    let at = json.find(key)? + key.len();
    let rest = json[at..].trim_start_matches([':', ' ', '\t']);
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '.' | 'e' | 'E' | '+')))
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Parse one RENDER payload into (width, height, quads) in
/// painter order, exactly as sent.
pub fn parse_draw_list(
    json: &str,
    intern: &mut HashMap<String, &'static str>,
) -> Result<(u32, u32, Vec<Quad>), String> {
    let width = number_after(json, "\"w\"").ok_or("missing w")? as u32;
    let height = number_after(json, "\"h\"").ok_or("missing h")? as u32;
    if width == 0 || height == 0 || width > MAX_W || height > MAX_H {
        return Err(format!("bad frame size {width}x{height}"));
    }
    let quads_at = json.find("\"quads\"").ok_or("missing quads")?;
    let bytes = json.as_bytes();
    let mut i = quads_at;
    while i < bytes.len() && bytes[i] != b'[' {
        i += 1;
    }
    if i >= bytes.len() {
        return Err("quads is not an array".into());
    }
    i += 1; // past the outer '['
    let mut quads: Vec<Quad> = Vec::new();
    loop {
        // Skip separators/whitespace between quad arrays.
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b',') {
            i += 1;
        }
        if i >= bytes.len() {
            return Err("unterminated quads array".into());
        }
        if bytes[i] == b']' {
            break;
        }
        if bytes[i] != b'[' {
            return Err(format!("expected quad array at byte {i}"));
        }
        i += 1;
        // Tokenize one quad: numbers and one "#hex" string.
        let mut nums: Vec<f64> = Vec::new();
        let mut color: Option<&'static str> = None;
        let mut color_at = usize::MAX; // nums.len() when colour seen
        loop {
            while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b',') {
                i += 1;
            }
            if i >= bytes.len() {
                return Err("unterminated quad".into());
            }
            match bytes[i] {
                b']' => {
                    i += 1;
                    break;
                }
                b'"' => {
                    let start = i + 1;
                    let mut end = start;
                    while end < bytes.len() && bytes[end] != b'"' {
                        end += 1;
                    }
                    if end >= bytes.len() {
                        return Err("unterminated colour string".into());
                    }
                    let s = &json[start..end];
                    if !s.starts_with('#') {
                        return Err(format!("bad quad colour {s:?}"));
                    }
                    color = Some(match intern.get(s) {
                        Some(c) => c,
                        None => {
                            let leaked: &'static str =
                                Box::leak(s.to_string().into_boxed_str());
                            intern.insert(s.to_string(), leaked);
                            leaked
                        }
                    });
                    color_at = nums.len();
                    i = end + 1;
                }
                b'-' | b'0'..=b'9' => {
                    let start = i;
                    while i < bytes.len()
                        && (bytes[i].is_ascii_digit()
                            || matches!(bytes[i], b'-' | b'.' | b'e' | b'E' | b'+'))
                    {
                        i += 1;
                    }
                    let v: f64 = json[start..i]
                        .parse()
                        .map_err(|_| "bad number in quad".to_string())?;
                    nums.push(v);
                }
                _ => return Err(format!("unexpected byte in quad at {i}")),
            }
        }
        // [x,y,w,h, colour, radius,z] (slice 2) or
        // [x,y,w,h, colour, radius,z,material,phase] (slice 3).
        let color = color.ok_or("quad without colour")?;
        if color_at != 4 || (nums.len() != 6 && nums.len() != 8) {
            return Err(format!(
                "quad shape: {} numbers, colour at {color_at}",
                nums.len()
            ));
        }
        let material = if nums.len() == 8 {
            Material::from_id(nums[6] as i64)
        } else {
            Material::Flat
        };
        quads.push(Quad {
            x: nums[0] as f32,
            y: nums[1] as f32,
            w: nums[2] as f32,
            h: nums[3] as f32,
            color,
            radius: nums[4] as f32,
            z: nums[5] as f32,
            material,
            phase: if nums.len() == 8 { nums[7] as f32 } else { 0.0 },
        });
        if quads.len() > MAX_QUADS {
            return Err("too many quads".into());
        }
    }
    Ok((width, height, quads))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_slice3_materials_and_phase() {
        let mut intern = HashMap::new();
        let (w, h, quads) = parse_draw_list(
            "{\"w\":800,\"h\":600,\"quads\":[[10,20,30,40,\"#3a3f4a\",0,-12.5,1,44.2],[1,2,3,4,\"#fbbf24\",2,0,5,1.5]]}",
            &mut intern,
        )
        .unwrap();
        assert_eq!((w, h), (800, 600));
        assert_eq!(quads.len(), 2);
        assert_eq!(quads[0].material, Material::Asphalt);
        assert!((quads[0].phase - 44.2).abs() < 0.01);
        assert_eq!(quads[1].material, Material::Coin);
        assert_eq!(quads[1].color, "#fbbf24");
    }

    #[test]
    fn parses_legacy_slice2_quads_as_flat() {
        let mut intern = HashMap::new();
        let (_, _, quads) = parse_draw_list(
            "{\"w\":320,\"h\":240,\"quads\":[[0,0,10,10,\"#2563eb\",4,0]]}",
            &mut intern,
        )
        .unwrap();
        assert_eq!(quads[0].material, Material::Flat);
        assert_eq!(quads[0].phase, 0.0);
    }

    #[test]
    fn malformed_payloads_error_never_panic() {
        let mut intern = HashMap::new();
        for bad in [
            "",
            "{}",
            "{\"w\":0,\"h\":10,\"quads\":[]}",
            "{\"w\":9999,\"h\":10,\"quads\":[]}",
            "{\"w\":10,\"h\":10}",
            "{\"w\":10,\"h\":10,\"quads\":[[1,2,3]]}",
            "{\"w\":10,\"h\":10,\"quads\":[[1,2,3,4,\"red\",0,0]]}",
            "{\"w\":10,\"h\":10,\"quads\":[[1,2,3,4,\"#fff\",0,0]",
            "{\"w\":10,\"h\":10,\"quads\":[[1,2,3,4,\"#ffffff\",0,0,1]]}",
        ] {
            assert!(parse_draw_list(bad, &mut intern).is_err(), "accepted: {bad}");
        }
        // Empty quad list is a valid (sky-only) frame.
        let (_, _, quads) =
            parse_draw_list("{\"w\":10,\"h\":10,\"quads\":[]}", &mut intern).unwrap();
        assert!(quads.is_empty());
        // Unknown material ids degrade to Flat, not an error.
        let (_, _, quads) = parse_draw_list(
            "{\"w\":10,\"h\":10,\"quads\":[[0,0,5,5,\"#ffffff\",0,0,99,0]]}",
            &mut intern,
        )
        .unwrap();
        assert_eq!(quads[0].material, Material::Flat);
    }
}
