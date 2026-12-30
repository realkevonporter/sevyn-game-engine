//! Author real-name sign GLBs (Wave 4): business fascia signs
//! carrying OSM business names in original Sevyn styling, and
//! a highway guide sign from OSM destination tags. The Hartford
//! cook bakes the same text into per-cell atlases; these models
//! are the standalone/engine form (procedural city, previews).
//! Usage: cargo run --example gen_signs -- [out-dir]

use sevyn_game_engine::underground_models::{
    business_sign_glb, highway_guide_sign_glb, BUSINESS_SIGN_COLORS,
};

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "assets/underground".to_string());
    std::fs::create_dir_all(&out).expect("create out dir");
    let models: Vec<(String, Vec<u8>)> = vec![
        (
            "business-sign-dunkin.glb".into(),
            business_sign_glb("Dunkin'", BUSINESS_SIGN_COLORS[0]),
        ),
        (
            "business-sign-barnes-noble.glb".into(),
            business_sign_glb("Barnes & Noble", BUSINESS_SIGN_COLORS[6]),
        ),
        (
            "business-sign-bears-smokehouse.glb".into(),
            business_sign_glb("Bear's Smokehouse BBQ", BUSINESS_SIGN_COLORS[2]),
        ),
        (
            "highway-guide-sign-exit30.glb".into(),
            highway_guide_sign_glb(
                Some("30"),
                Some("I 84 East"),
                &["East Hartford", "Boston"],
            ),
        ),
        (
            "highway-guide-sign-i91.glb".into(),
            highway_guide_sign_glb(
                Some("51"),
                Some("I 91 North"),
                &["Springfield", "Bradley International Airport"],
            ),
        ),
    ];
    for (name, bytes) in models {
        let path = format!("{out}/{name}");
        std::fs::write(&path, &bytes).expect("write glb");
        let model = sevyn_game_engine::gltf::load_model_embedded(&name, &bytes)
            .expect("authored sign loads");
        println!(
            "wrote {path}: {} bytes, {} tris, bounds {:?}..{:?}",
            bytes.len(),
            model.triangle_count(),
            model.bounds.min,
            model.bounds.max
        );
    }
}
