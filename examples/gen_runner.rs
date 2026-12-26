//! Write assets/runner.glb (rigged animated character) from
//! showcase::runner_glb. Usage: cargo run --example gen_runner [out]
fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "assets/runner.glb".into());
    let bytes = sevyn_game_engine::showcase::runner_glb();
    std::fs::write(&out, &bytes).expect("write runner.glb");
    println!("wrote {out} ({} bytes)", bytes.len());
}
