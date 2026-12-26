//! Author assets/underground/*.glb — the Sevyn Underground
//! procedural models (original cars/city/props,
//! src/underground_models.rs).
//! Usage: cargo run --example gen_underground -- [out-dir]

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "assets/underground".to_string());
    std::fs::create_dir_all(&out).expect("create out dir");
    for (name, bytes) in sevyn_game_engine::underground_models::underground_models() {
        let path = format!("{out}/{name}");
        std::fs::write(&path, &bytes).expect("write glb");
        let model = sevyn_game_engine::gltf::load_model_embedded(name, &bytes)
            .expect("authored model loads");
        println!(
            "wrote {path}: {} bytes, {} tris, bounds {:?}..{:?}",
            bytes.len(),
            model.triangle_count(),
            model.bounds.min,
            model.bounds.max
        );
    }
}
