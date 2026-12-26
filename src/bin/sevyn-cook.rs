//! sevyn-cook — asset pipeline CLI (slice 4). Thin wrapper
//! over cook::run_cli; the SevynOS image stages only
//! sevyn-gamed and forwards `sevyn game cook` to
//! `sevyn-gamed cook` (ESP budget).

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(sevyn_game_engine::cook::run_cli(&args));
}
