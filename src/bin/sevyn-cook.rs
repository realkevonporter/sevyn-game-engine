//! sevyn-cook — asset pipeline CLI (slice 4).
//!
//!   sevyn-cook <asset...> [--out <dir>] [--manifest <path>]
//!
//! Validates each asset for real (glTF parse + texture decode,
//! WAV header, scene JSON contract), prints the size report,
//! and with --out packs the assets under <dir>/assets/... plus
//! <dir>/assets/asset-manifest.json (content hashes + stats) —
//! the layout a .sevyn bundle carries. Exit 1 with the reason
//! on the first broken asset; nothing is packed on failure.

use std::path::{Path, PathBuf};

use sevyn_game_engine::cook::{cook_assets, manifest_json, size_report};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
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
                    std::process::exit(2);
                }
            }
            "--help" | "-h" => {
                println!("usage: sevyn-cook <asset...> [--out <dir>]");
                return;
            }
            other => inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }
    if inputs.is_empty() {
        eprintln!("usage: sevyn-cook <asset...> [--out <dir>]");
        std::process::exit(2);
    }

    // Bundle path: keep the file name under assets/<kind-dir>/.
    let bundle_path = |p: &Path| -> String {
        let name = p.file_name().unwrap_or_default().to_string_lossy();
        let kind = sevyn_game_engine::cook::asset_kind(&name);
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
                std::process::exit(1);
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
            std::process::exit(1);
        }
    };
    print!("{}", size_report(&report));

    if let Some(out) = out_dir {
        for (path, bytes, _) in &files {
            let dest = out.join(path);
            if let Some(parent) = dest.parent() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    eprintln!("sevyn-cook: mkdir {}: {e}", parent.display());
                    std::process::exit(1);
                }
            }
            if let Err(e) = std::fs::write(&dest, bytes) {
                eprintln!("sevyn-cook: write {}: {e}", dest.display());
                std::process::exit(1);
            }
        }
        let manifest_path = out.join("assets/asset-manifest.json");
        if let Err(e) = std::fs::write(&manifest_path, manifest_json(&report)) {
            eprintln!("sevyn-cook: write {}: {e}", manifest_path.display());
            std::process::exit(1);
        }
        println!("packed -> {}", out.display());
        println!("manifest -> {}", manifest_path.display());
    }
}
