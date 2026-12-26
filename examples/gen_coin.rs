//! Author assets/coin.glb — the Runner coin as a real glTF
//! asset (procedural geometry + PNG face texture, showcase.rs).
//! Usage: cargo run --example gen_coin -- [out-path]

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "assets/coin.glb".to_string());
    let glb = sevyn_game_engine::showcase::coin_glb();
    if let Some(parent) = std::path::Path::new(&out).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("create assets dir");
        }
    }
    std::fs::write(&out, &glb).expect("write coin.glb");
    // Prove the authored asset loads through the real pipeline.
    let model = sevyn_game_engine::gltf::load_model_embedded("coin.glb", &glb)
        .expect("authored coin loads");
    println!(
        "wrote {out}: {} bytes, {} tris, {} verts, bounds {:?}..{:?}, warnings {:?}",
        glb.len(),
        model.triangle_count(),
        model.vertex_count(),
        model.bounds.min,
        model.bounds.max,
        model.warnings
    );
}
