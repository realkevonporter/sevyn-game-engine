//! Texture decoding (slice 4): PNG/JPEG -> RGBA8 via the
//! `image` crate (MIT/Apache-2.0, png+jpeg features only — the
//! one new dependency of this slice; hand-rolling JPEG decode
//! would be a worse trade than a pinned, audited crate).
//! Behind feature "textures" so the zero-dep core still builds
//! alone; sevyn-gamed and sevyn-cook enable it. Without the
//! feature, decoding fails honestly with the reason — the glTF
//! loader then keeps the material's base-colour factor and
//! names the undecoded texture in the model warnings.

use crate::mesh::TextureImage;

pub const MAX_TEXTURE_DIM: u32 = 4096;

/// Decode PNG or JPEG bytes to RGBA8. `name` labels the source
/// for inspectors and error messages.
#[cfg(feature = "textures")]
pub fn decode_texture(bytes: &[u8], name: &str) -> Result<TextureImage, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("texture {name}: decode failed: {e}"))?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    if width == 0 || height == 0 || width > MAX_TEXTURE_DIM || height > MAX_TEXTURE_DIM {
        return Err(format!(
            "texture {name}: bad dimensions {width}x{height} (max {MAX_TEXTURE_DIM})"
        ));
    }
    Ok(TextureImage {
        width,
        height,
        rgba: rgba.into_raw(),
        name: name.to_string(),
    })
}

#[cfg(not(feature = "textures"))]
pub fn decode_texture(_bytes: &[u8], name: &str) -> Result<TextureImage, String> {
    Err(format!(
        "texture {name}: this build has no texture decoder (feature \"textures\" off)"
    ))
}

#[cfg(all(test, feature = "textures"))]
mod tests {
    use super::*;
    use crate::png::encode_png_rgba;

    #[test]
    fn png_round_trips_through_real_decoder() {
        let mut rgba = Vec::new();
        for y in 0..4u8 {
            for x in 0..4u8 {
                rgba.extend_from_slice(&[x * 60, y * 60, 128, 255]);
            }
        }
        let png = encode_png_rgba(4, 4, &rgba).unwrap();
        let decoded = decode_texture(&png, "fixture.png").unwrap();
        assert_eq!((decoded.width, decoded.height), (4, 4));
        assert_eq!(decoded.rgba, rgba);
    }

    #[test]
    fn garbage_texture_errors_honestly() {
        assert!(decode_texture(b"not an image", "junk.png").is_err());
        assert!(decode_texture(&[], "empty.jpg").is_err());
    }
}
