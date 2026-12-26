//! Generate the Runner sound WAVs from the engine synth.
//! Usage: cargo run --example gen_sounds -- <out-dir>
//! SevynOS bundles the output under assets/sounds/ in the
//! Runner .sevyn package (audiod plays files; apps cannot
//! synthesize to disk at runtime). Deterministic output.

use sevyn_game_engine::audio::{wav_bytes, Sound};

fn main() {
    let out = std::env::args().nth(1).expect("usage: gen_sounds <out-dir>");
    std::fs::create_dir_all(&out).expect("create out dir");
    for sound in Sound::all() {
        let path = format!("{out}/{}", sound.file_name());
        let bytes = wav_bytes(sound, 0.9);
        std::fs::write(&path, &bytes).expect("write wav");
        println!("{path} {} bytes", bytes.len());
    }
}
