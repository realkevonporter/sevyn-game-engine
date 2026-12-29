//! Asset cook step (slice 4): validate game assets and produce
//! the content-hashed manifest a .sevyn bundle carries under
//! assets/ (asset-manifest.json). Cooking a glTF model loads it
//! for real (parse + texture decode), so a broken model fails
//! the cook with the loader's reason instead of failing on a
//! player's device. The manifest records per-asset sha256,
//! bytes, kind, and model stats (triangles/vertices/textures/
//! warnings) plus a total size report — the editor's asset
//! browser and the bundle build both consume it.

use std::path::{Path, PathBuf};

use crate::gltf::load_model;
use crate::json::{stringify_sorted, Json};
use crate::sha256::sha256_hex;

pub const MANIFEST_VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct CookedAsset {
    /// Path inside the bundle, e.g. "assets/models/coin.glb".
    pub path: String,
    pub kind: String, // "model" | "texture" | "sound" | "scene" | "data"
    pub bytes: usize,
    pub sha256: String,
    pub triangles: Option<usize>,
    pub vertices: Option<usize>,
    pub textures: Option<usize>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct CookReport {
    pub assets: Vec<CookedAsset>,
    pub total_bytes: usize,
}

pub fn asset_kind(path: &str) -> &'static str {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".glb")
        || lower.ends_with(".gltf")
        || lower.ends_with(".fbx")
        || lower.ends_with(".usda")
        || lower.ends_with(".usd")
    {
        "model"
    } else if lower.ends_with(".png") || lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "texture"
    } else if lower.ends_with(".wav")
        || lower.ends_with(".ogg")
        || lower.ends_with(".opus")
        || lower.ends_with(".mp3")
    {
        "sound"
    } else if lower.ends_with(".ivf") || lower.ends_with(".av1") {
        "video"
    } else if lower.ends_with(".scene.json") {
        "scene"
    } else {
        "data"
    }
}

/// Validate + hash one asset. `resolve` serves external glTF
/// resources (buffers/images) relative to the asset.
pub fn cook_asset(
    path: &str,
    bytes: &[u8],
    resolve: &crate::gltf::Resolver,
) -> Result<CookedAsset, String> {
    let kind = asset_kind(path);
    let mut asset = CookedAsset {
        path: path.to_string(),
        kind: kind.to_string(),
        bytes: bytes.len(),
        sha256: sha256_hex(bytes),
        triangles: None,
        vertices: None,
        textures: None,
        warnings: Vec::new(),
    };
    match kind {
        "model" => {
            let lower = path.to_ascii_lowercase();
            if lower.ends_with(".fbx") || lower.ends_with(".usda") || lower.ends_with(".usd") {
                // Wave B: open FBX/USD import in the production cook
                // path (sevyn-fbx-import, no Autodesk SDK). Fidelity
                // report lands in the manifest warnings — declared
                // loss, never silent dropping.
                let scene = crate::import_fidelity::import_asset(
                    path,
                    bytes,
                    crate::import_fidelity::ImportOptions::default(),
                )
                .map_err(|e| format!("cook {path}: {e}"))?;
                asset.triangles = Some(scene.report.triangles);
                asset.vertices = Some(scene.report.vertices);
                asset.textures = Some(scene.report.textures.len());
                asset.warnings.push(format!(
                    "{} import: {} meshes, {} joints, {} anim curves",
                    scene.report.format,
                    scene.report.meshes,
                    scene.report.joints,
                    scene.report.anim_curves
                ));
                for entry in &scene.report.entries {
                    if entry.outcome != crate::import_fidelity::FeatureOutcome::Mapped {
                        asset
                            .warnings
                            .push(format!("{}: {:?}", entry.feature, entry.outcome));
                    }
                }
            } else {
                let model =
                    load_model(path, bytes, resolve).map_err(|e| format!("cook {path}: {e}"))?;
                asset.triangles = Some(model.triangle_count());
                asset.vertices = Some(model.vertex_count());
                asset.textures = Some(model.texture_count);
                asset.warnings = model.warnings;
            }
        }
        "texture" => {
            let tex = crate::texture::decode_texture(bytes, path)
                .map_err(|e| format!("cook {path}: {e}"))?;
            asset.textures = Some(1);
            asset
                .warnings
                .push(format!("{}x{} RGBA", tex.width, tex.height));
        }
        "sound" | "video" => {
            // Wave B: AV1/Opus media path validation (sevyn-codecs).
            if let Some(info) = crate::media_codecs::validate_media(path, bytes)
                .map_err(|e| format!("cook {path}: {e}"))?
            {
                asset.warnings.push(format!(
                    "{} media: duration {:?}s, {}x{}, frames {:?}, channels {:?}",
                    info.kind,
                    info.duration_s,
                    info.width.unwrap_or(0),
                    info.height.unwrap_or(0),
                    info.frames,
                    info.channels
                ));
            } else if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
                if path.to_ascii_lowercase().ends_with(".wav") {
                    return Err(format!("cook {path}: not a WAV file"));
                }
            }
        }
        "scene" => {
            let text = std::str::from_utf8(bytes)
                .map_err(|_| format!("cook {path}: scene is not UTF-8 JSON"))?;
            let scene = crate::json::parse(text).map_err(|e| format!("cook {path}: {e}"))?;
            validate_scene(&scene).map_err(|e| format!("cook {path}: {e}"))?;
        }
        _ => {}
    }
    Ok(asset)
}

/// Scene JSON contract shared with the editor inspector and the
/// TS API: {name, entities:[{name, model?, position:[x,y,z],
/// rotationY?, scale?, color?}]}. Returns entity count.
pub fn validate_scene(scene: &Json) -> Result<usize, String> {
    let entities = scene
        .get("entities")
        .and_then(|e| e.as_arr())
        .ok_or("scene missing entities array")?;
    for (i, entity) in entities.iter().enumerate() {
        if entity.get("name").and_then(|n| n.as_str()).is_none() {
            return Err(format!("entity {i} missing name"));
        }
        if let Some(pos) = entity.get("position") {
            if pos.as_f32s::<3>().is_none() {
                return Err(format!("entity {i} position must be [x,y,z] numbers"));
            }
        }
        if let Some(scale) = entity.get("scale") {
            match scale.as_f64() {
                Some(s) if s > 0.0 => {}
                _ => return Err(format!("entity {i} scale must be a positive number")),
            }
        }
    }
    Ok(entities.len())
}

pub fn cook_assets(
    inputs: &[(String, Vec<u8>)],
    resolve: &crate::gltf::Resolver,
) -> Result<CookReport, String> {
    let mut assets = Vec::new();
    let mut total = 0usize;
    for (path, bytes) in inputs {
        let cooked = cook_asset(path, bytes, resolve)?;
        total += cooked.bytes;
        assets.push(cooked);
    }
    assets.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(CookReport {
        assets,
        total_bytes: total,
    })
}

/// asset-manifest.json content (stable key order).
pub fn manifest_json(report: &CookReport) -> String {
    let assets: Vec<Json> = report
        .assets
        .iter()
        .map(|a| {
            let mut pairs: Vec<(String, Json)> = vec![
                ("path".into(), Json::Str(a.path.clone())),
                ("kind".into(), Json::Str(a.kind.clone())),
                ("bytes".into(), Json::Num(a.bytes as f64)),
                ("sha256".into(), Json::Str(a.sha256.clone())),
            ];
            if let Some(t) = a.triangles {
                pairs.push(("triangles".into(), Json::Num(t as f64)));
            }
            if let Some(v) = a.vertices {
                pairs.push(("vertices".into(), Json::Num(v as f64)));
            }
            if let Some(t) = a.textures {
                pairs.push(("textures".into(), Json::Num(t as f64)));
            }
            if !a.warnings.is_empty() {
                pairs.push((
                    "warnings".into(),
                    Json::Arr(a.warnings.iter().map(|w| Json::Str(w.clone())).collect()),
                ));
            }
            Json::Obj(pairs)
        })
        .collect();
    stringify_sorted(&Json::Obj(vec![
        ("version".into(), Json::Num(MANIFEST_VERSION as f64)),
        ("totalBytes".into(), Json::Num(report.total_bytes as f64)),
        ("assets".into(), Json::Arr(assets)),
    ])) + "\n"
}

/// Human size report (cook CLI + editor output panel).
pub fn size_report(report: &CookReport) -> String {
    let mut out = String::new();
    for a in &report.assets {
        out.push_str(&format!(
            "{} {} {} bytes sha256:{}",
            a.kind,
            a.path,
            a.bytes,
            &a.sha256[..12]
        ));
        if let Some(t) = a.triangles {
            out.push_str(&format!(" {t} tris"));
        }
        if !a.warnings.is_empty() {
            out.push_str(&format!(" warnings: {}", a.warnings.join("; ")));
        }
        out.push('\n');
    }
    out.push_str(&format!(
        "total {} assets, {} bytes\n",
        report.assets.len(),
        report.total_bytes
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gltf::write_glb;
    use crate::mesh::MeshVertex;

    fn tri_glb() -> Vec<u8> {
        let verts = vec![
            MeshVertex {
                pos: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            MeshVertex {
                pos: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            MeshVertex {
                pos: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ];
        write_glb("tri", &verts, &[0, 1, 2], [1.0; 4], None)
    }

    #[test]
    fn cook_hashes_and_reports_models() {
        let glb = tri_glb();
        let report = cook_assets(
            &[
                ("assets/models/tri.glb".into(), glb.clone()),
                (
                    "assets/scenes/main.scene.json".into(),
                    br#"{"name":"main","entities":[{"name":"coin","model":"assets/models/tri.glb","position":[0,1,-5]}]}"#
                        .to_vec(),
                ),
            ],
            &|uri| Err(format!("no external {uri}")),
        )
        .unwrap();
        assert_eq!(report.assets.len(), 2);
        assert_eq!(report.total_bytes, glb.len() + report.assets[1].bytes);
        let model = &report.assets[0];
        assert_eq!(model.kind, "model");
        assert_eq!(model.triangles, Some(1));
        assert_eq!(model.sha256, sha256_hex(&glb));
        let manifest = manifest_json(&report);
        let parsed = crate::json::parse(&manifest).unwrap();
        assert_eq!(parsed.get("version").unwrap().as_usize(), Some(1));
        assert!(size_report(&report).contains("1 tris"));
    }

    #[test]
    fn cook_rejects_broken_assets() {
        let no_ext = &|uri: &str| Err(format!("no external {uri}"));
        assert!(cook_asset("assets/models/bad.glb", b"glTF junk", no_ext).is_err());
        assert!(cook_asset("assets/sounds/bad.wav", b"NOPE", no_ext).is_err());
        assert!(cook_asset(
            "assets/scenes/bad.scene.json",
            br#"{"entities":[{"position":[0,0]}]}"#,
            no_ext
        )
        .is_err());
    }
}

/// Asset-cook CLI entry, shared by the sevyn-cook binary and
/// `sevyn-gamed cook` (the image stages only sevyn-gamed —
/// ESP budget; a second copy of the glTF/texture code in
/// sevyn-cook cost ~0.45 MiB compressed initramfs).
/// Returns the process exit code.
pub fn run_cli(args: &[String]) -> i32 {
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut out_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_dir = args.get(i).map(PathBuf::from);
                if out_dir.is_none() {
                    eprintln!("sevyn-cook: --out needs a directory");
                    return 2;
                }
            }
            "--help" | "-h" => {
                println!("usage: sevyn-cook <asset...> [--out <dir>]");
                return 0;
            }
            other => inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }
    if inputs.is_empty() {
        eprintln!("usage: sevyn-cook <asset...> [--out <dir>]");
        return 2;
    }

    // Bundle path: keep the file name under assets/<kind-dir>/.
    let bundle_path = |p: &Path| -> String {
        let name = p.file_name().unwrap_or_default().to_string_lossy();
        let kind = asset_kind(&name);
        let dir = match kind {
            "model" => "models",
            "texture" => "textures",
            "sound" => "sounds",
            "scene" => "scenes",
            _ => "data",
        };
        format!("assets/{dir}/{name}")
    };

    let mut files: Vec<(String, Vec<u8>, PathBuf)> = Vec::new();
    for input in &inputs {
        match std::fs::read(input) {
            Ok(bytes) => files.push((bundle_path(input), bytes, input.clone())),
            Err(e) => {
                eprintln!("sevyn-cook: cannot read {}: {e}", input.display());
                return 1;
            }
        }
    }
    // External glTF resources resolve beside each asset file.
    let bases: Vec<PathBuf> = inputs
        .iter()
        .map(|p| p.parent().map(|d| d.to_path_buf()).unwrap_or_default())
        .collect();
    let resolve = |uri: &str| -> Result<Vec<u8>, String> {
        if uri.contains("..") || uri.starts_with('/') {
            return Err(format!("refusing external path {uri:?}"));
        }
        for base in &bases {
            let candidate = base.join(uri);
            if let Ok(bytes) = std::fs::read(&candidate) {
                return Ok(bytes);
            }
        }
        Err(format!("external resource {uri:?} not found beside assets"))
    };
    let pairs: Vec<(String, Vec<u8>)> = files
        .iter()
        .map(|(path, bytes, _)| (path.clone(), bytes.clone()))
        .collect();
    let report = match cook_assets(&pairs, &resolve) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("sevyn-cook: {e}");
            return 1;
        }
    };
    print!("{}", size_report(&report));

    if let Some(out) = out_dir {
        for (path, bytes, _) in &files {
            let dest = out.join(path);
            if let Some(parent) = dest.parent() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    eprintln!("sevyn-cook: mkdir {}: {e}", parent.display());
                    return 1;
                }
            }
            if let Err(e) = std::fs::write(&dest, bytes) {
                eprintln!("sevyn-cook: write {}: {e}", dest.display());
                return 1;
            }
        }
        let manifest_path = out.join("assets/asset-manifest.json");
        if let Err(e) = std::fs::write(&manifest_path, manifest_json(&report)) {
            eprintln!("sevyn-cook: write {}: {e}", manifest_path.display());
            return 1;
        }
        println!("packed -> {}", out.display());
        println!("manifest -> {}", manifest_path.display());
    }
    0
}

#[cfg(test)]
mod wave_b_tests {
    use super::*;

    #[test]
    fn cook_validates_usda_and_av1_ivf_and_rejects_garbage_fbx() {
        let resolve = |uri: &str| Err(format!("no external {uri}"));
        let usda = "#usda 1.0\ndef Mesh \"Face\"\n{\n    point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0)]\n    int[] faceVertexCounts = [3]\n    int[] faceVertexIndices = [0, 1, 2]\n}\n";
        let asset = cook_asset("models/face.usda", usda.as_bytes(), &resolve).unwrap();
        assert_eq!(asset.kind, "model");
        assert_eq!(asset.triangles, Some(1));

        // Minimal AV1 IVF: header + one frame record.
        let mut ivf = Vec::new();
        ivf.extend_from_slice(b"DKIF");
        ivf.extend_from_slice(&0u16.to_le_bytes()); // version
        ivf.extend_from_slice(&32u16.to_le_bytes()); // header len
        ivf.extend_from_slice(b"AV01");
        ivf.extend_from_slice(&640u16.to_le_bytes());
        ivf.extend_from_slice(&360u16.to_le_bytes());
        ivf.extend_from_slice(&30u32.to_le_bytes()); // frame rate
        ivf.extend_from_slice(&1u32.to_le_bytes()); // time scale
        ivf.extend_from_slice(&1u32.to_le_bytes()); // frame count
        ivf.extend_from_slice(&0u32.to_le_bytes()); // unused
        ivf.extend_from_slice(&4u32.to_le_bytes()); // frame size
        ivf.extend_from_slice(&0u64.to_le_bytes()); // timestamp
        ivf.extend_from_slice(&[0u8; 4]);
        let asset = cook_asset("cutscenes/intro.ivf", &ivf, &resolve).unwrap();
        assert_eq!(asset.kind, "video");
        assert!(
            asset.warnings[0].contains("av1-ivf"),
            "{:?}",
            asset.warnings
        );

        assert!(cook_asset("models/bad.fbx", b"not an fbx", &resolve).is_err());
        assert!(cook_asset("sounds/bad.opus", b"not ogg", &resolve).is_err());
    }
}

// ------------------------------------------------- texture cook (Wave A)
// Mip generation + BC cook for bundle textures. The BC codec is
// block_compression (production); texture_cook adds the mip chain
// (box filter, sRGB-linear option, NPOT, tier mip-skip) and the
// per-mip offset manifest the runtime streams from. BC7/ASTC stay
// honest Unsupported hooks in texture_cook — never fake data.

/// Cook one RGBA8 texture for a bundle: tier-capped mip chain,
/// BC3 when the source has meaningful alpha, BC1 otherwise.
pub fn cook_texture_asset(
    path: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
    engine_tier: u8,
) -> Result<crate::texture_cook::CookedTexture, String> {
    use crate::texture_cook::{cook, BcFormat, CookConfig, RgbaImage};
    let has_alpha = rgba.chunks_exact(4).any(|p| p[3] < 250);
    let format = if has_alpha { BcFormat::Bc3 } else { BcFormat::Bc1 };
    let config = CookConfig::for_tier(
        crate::tier_cost::Tier::from_engine_tier(engine_tier),
        format,
    );
    let img = RgbaImage::new(width, height, rgba.to_vec())
        .map_err(|e| format!("cook {path}: {e}"))?;
    let mut cost = crate::tier_cost::FrameCost::new();
    cook(path, &img, &config, &mut cost).map_err(|e| format!("cook {path}: {e:?}"))
}

/// Cook a batch of textures in parallel on the async_streaming
/// job pool (cook is CPU-bound per texture; the pool's priority +
/// backpressure keep a huge bundle cook from flooding memory).
/// Results come back in input order; failures are per-texture.
pub fn cook_texture_batch(
    textures: Vec<(String, Vec<u8>, u32, u32)>,
    engine_tier: u8,
) -> Vec<Result<crate::texture_cook::CookedTexture, String>> {
    use crate::async_streaming::{Completion, JobPool, Priority, StreamConfig};
    let config = StreamConfig::for_tier(crate::tier_cost::Tier::from_engine_tier(engine_tier));
    let pool = JobPool::new(config);
    let count = textures.len();
    for (index, (path, rgba, width, height)) in textures.into_iter().enumerate() {
        let _ = pool.submit(format!("texcook:{index}"), Priority::Normal, move |_token| {
            let cooked = cook_texture_asset(&path, &rgba, width, height, engine_tier)?;
            // Serialize manifest text + packed data for the handoff;
            // the caller re-derives the CookedTexture from the
            // manifest offsets (data is the payload that ships).
            let mut out = cooked.manifest.to_text().into_bytes();
            out.push(0);
            out.extend_from_slice(&cooked.data);
            Ok(out)
        });
    }
    let mut results: Vec<Option<Result<crate::texture_cook::CookedTexture, String>>> =
        (0..count).map(|_| None).collect();
    let mut remaining = count;
    while remaining > 0 {
        for completion in pool.drain_completions() {
            let (index, result) = match completion {
                Completion::Done { key, bytes, .. } => {
                    let index: usize = key
                        .strip_prefix("texcook:")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(usize::MAX);
                    let split = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
                    let manifest_text = String::from_utf8_lossy(&bytes[..split]).into_owned();
                    let data = bytes[split + 1.min(bytes.len() - split)..].to_vec();
                    (
                        index,
                        crate::texture_cook::CookManifest::from_text(&manifest_text)
                            .map(|manifest| crate::texture_cook::CookedTexture { manifest, data })
                            .map_err(|e| format!("texcook manifest round-trip: {e}")),
                    )
                }
                Completion::Failed { key, error, .. } => {
                    let index: usize = key
                        .strip_prefix("texcook:")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(usize::MAX);
                    (index, Err(error))
                }
                Completion::Cancelled { key, .. } => {
                    let index: usize = key
                        .strip_prefix("texcook:")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(usize::MAX);
                    (index, Err("texcook cancelled".into()))
                }
            };
            if index < count && results[index].is_none() {
                results[index] = Some(result);
                remaining -= 1;
            }
        }
        if remaining > 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    results
        .into_iter()
        .map(|r| r.unwrap_or_else(|| Err("texcook: missing result".into())))
        .collect()
}

#[cfg(test)]
mod wave_a_texture_cook_tests {
    use super::*;

    #[test]
    fn cook_texture_asset_builds_mip_chain_and_manifest() {
        let rgba = vec![200u8, 40, 40, 255].repeat(64 * 64);
        let cooked = cook_texture_asset("assets/tex/brick.png", &rgba, 64, 64, 2).unwrap();
        assert!(cooked.manifest.mips.len() >= 6, "{:?}", cooked.manifest.mips.len());
        assert_eq!(cooked.data.len(), cooked.manifest.total_bytes);
        // Alpha source selects BC3.
        let rgba_a = vec![10u8, 20, 30, 128].repeat(16 * 16);
        let cooked_a = cook_texture_asset("assets/tex/glass.png", &rgba_a, 16, 16, 2).unwrap();
        assert_eq!(cooked_a.manifest.format, crate::texture_cook::BcFormat::Bc3);
    }

    #[test]
    fn cook_texture_batch_parallel_preserves_order() {
        let batch = vec![
            ("a.png".to_string(), vec![255u8, 0, 0, 255].repeat(32 * 32), 32, 32),
            ("b.png".to_string(), vec![0u8, 255, 0, 255].repeat(16 * 16), 16, 16),
        ];
        let results = cook_texture_batch(batch, 1);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].as_ref().unwrap().manifest.source_name, "a.png");
        assert_eq!(results[1].as_ref().unwrap().manifest.source_name, "b.png");
    }
}
