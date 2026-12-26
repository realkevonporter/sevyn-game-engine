# Sevyn Game Engine

The native game engine for [SevynOS](https://sevynos.org) — a
hand-rolled Rust ECS core with a fixed-timestep sim, an FOV-62
projection draw-list, and a wgpu backend behind that draw-list,
exposed to developers through a React Native / TypeScript API
(`ts/engine.ts`, Three.js-familiar Scene/Camera/Mesh shapes).
Three.js stays the web/embed layer; this is the native path.

Extracted 2026-12-25 from
[realkevonporter/sevynos](https://github.com/realkevonporter/sevynos)
at `ec6534ab` (slices #774/#775) into its own repo, the same split
Genesis (the compositor) and Sevyn ID already made. SevynOS
consumes this repo by pinned-commit fetch — see
`v2/image/game-engine-pin.txt` and `v2/image/fetch-game-engine.sh`
in sevynos (not a submodule, not a vendored copy). Platform
integration stays in sevynos: the Fabric `SevynGameView`, the host
game client, gamepad/rumble, the Sevyn Runner app, and image
staging of the `sevyn-gamed` binary built from the pinned tree.

## Why hand-rolled ECS, not Bevy

Bevy is pre-1.0 (API breaks roughly every release) and pulls a
large dependency tree into CI and the image. The core is
hand-rolled and zero-dependency; wgpu itself is the one real
dependency, behind the optional `wgpu` feature so the core
still builds/tests alone.

- `src/lib.rs` — ECS world (entities, component stores, systems
  as plain deterministic functions).
- `src/runner.rs` — Sevyn Runner sim at fixed 60 Hz, embed parity
  (3 lanes, low/high/full rows, coin line in the free lane,
  +25/coin, speed 14 ramping, score = floor(distance)+coins*25).
- `src/render.rs` — FOV-62 camera projection to a painter-ordered
  draw-list: the render contract every backend consumes.
- `src/instance.rs` — draw-list -> GPU instances (colour parse,
  distance fog to sky, directional shade), pure + unit-tested
  for 1:1 parity with the draw-list.
- `src/wgpu_backend.rs` (feature `wgpu`) — instanced-quad wgpu
  renderer: rounded-corner SDF, top-light gradient, painter
  order. Adapter selection is Vulkan where an ICD exists, GL
  (Mesa EGL/GLES — what the SevynOS image stages today) otherwise,
  software adapter last and reported as software, never dressed
  as GPU.
- `src/bin/sevyn-gamed.rs` — the surface host daemon the SevynOS
  image stages (`/usr/local/bin/sevyn-gamed`, socket
  `/run/sevyn-game.sock`). Apps with the `game` permission send
  a draw-list via `Sevyn.gameRender`; the daemon renders it
  with wgpu into `/sevyn-game-<id>` SHM
  (sevynos `v2/game/game-frame.h`) and the Fabric `SevynGameView`
  composites it — the MapFrame/WebFrame pattern. Honest limit:
  the frame renders to an offscreen wgpu texture published via
  SHM, not a direct wl_subsurface swapchain (Genesis does not
  expose subsurface placement to app windows yet); no WebView
  or canvas anywhere. `sevyn-gamed --selftest` renders one
  Runner frame and prints the adapter + checksum.
- `ts/engine.ts` — the developer-facing RN/TypeScript API plus a
  sim mirror implementing the identical constants and rules as
  the Rust crate. Keep constants in lockstep with `src/runner.rs`.

The Sevyn Runner Native screen sends its draw-list to the wgpu
surface each frame and falls back to drawing the same list as
RN Views — labeled with the reason — when no adapter answers.

## Build / test

```sh
cargo test                    # core (zero-dep)
cargo test --features wgpu    # backend; renders a real frame when
                              # an adapter exists, skips honestly
                              # when none does
cargo build --release --locked --features wgpu --bin sevyn-gamed
```

CI (`.github/workflows/ci.yml`) runs exactly these.

## License

GPL-3.0-or-later. See `LICENSE`.
