# Sevyn Game Engine

The native game engine for [SevynOS](https://sevynos.org) — a
hand-rolled Rust ECS core with a fixed-timestep sim, an FOV-62
projection draw-list with procedural materials, ECS particles
and camera juice, formalized physics-lite (spring lanes,
buffered/coyote input, swept AABB collision, render
interpolation), a procedural audio synth, a glTF 2.0 asset
pipeline (loader, cook/manifest, skeletal/morph animation,
PBR materials + punctual lights, wgpu PBR rendering with
shadow maps and point/spot lights), UDP/TCP multiplayer with
entity replication, direct Wayland swapchain presentation,
and a wgpu backend behind that draw-list,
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
  +25/coin, speed 14 ramping, score = floor(distance)+coins*25),
  plus slice-3 juice: ECS particles (coin/crash/landing/slide
  dust), camera shake, FOV speed kick, landing squash, crash
  hit-stop, input buffering + coyote time, slam-to-slide.
- `src/physics.rs` — physics-lite: AABB + swept (continuous)
  collision, critically-damped lane spring, gravity jump arc
  with a heavier fall. Pure, unit-tested, TS-mirrored.
- `src/rigid.rs` — rigid-body physics (0.9.0): static/dynamic/
  kinematic bodies, sphere/box/capsule/compound shapes,
  spatial-hash broadphase, sequential-impulse solver (friction,
  restitution, positional correction), distance/ball/hinge
  joints (limits + motor), swept-AABB CCD, raycast/overlap,
  triggers + contact events, sleeping, deterministic fixed
  step with substeps and a replay checksum. Zero-dep.
  Honest limits: CCD is swept-AABB (conservative for rotated
  shapes), capsule-box is alternating-projection closest
  point, inertia is diagonal-local, no warm-starting.
- `src/streaming.rs` — world streaming (0.9.0): grid cells
  with a hard residency budget (bytes + count), priority by
  distance + velocity-lookahead prefetch + frustum, load/
  unload hysteresis (thrash counted in stats), async-shaped
  load queue with concurrency caps and eviction, frustum
  culling, LOD selection with hysteresis, instancing batcher.
  GPU skinning is not in this slice (CPU skinning stands).
- `src/render.rs` — FOV-62 camera projection to a painter-ordered
  draw-list: the render contract every backend consumes. Every
  quad carries a procedural `Material` id + phase (asphalt,
  grass, lane paint, sky, coin, hazard, foliage, trunk, player,
  particle, shadow); the wgpu shader shades them with
  world-locked noise — no texture assets. Render state is
  interpolated between fixed steps.
- `src/audio.rs` — procedural synth: coin/jump/slide/land/crash/
  UI/start SFX + an 8 s seamless chiptune loop, deterministic
  PCM/WAV rendering, volume/mute/honest-unavailable state.
  `examples/gen_sounds.rs` writes the WAVs the SevynOS Runner
  bundle carries for audiod (apps cannot synthesize to disk).
- `src/protocol.rs` — the sevyn-gamed RENDER payload parser
  (slice-3 material/phase quads; slice-2 quads still accepted;
  slice-4 optional `camera3d` + `meshes` glTF instances the
  daemon loads from allowlisted paths, caches by mtime+size,
  and draws textured/depth-tested interleaved by painter z;
  the reply carries per-model stats for editor inspectors).
- `src/instance.rs` — draw-list -> GPU instances (colour parse,
  distance fog to sky, directional shade), pure + unit-tested
  for 1:1 parity with the draw-list.
- `src/wgpu_backend.rs` (feature `wgpu`) — instanced-quad wgpu
  renderer: rounded-corner SDF, top-light gradient, procedural
  material shading, painter order.
  `examples/render_frame.rs` dumps a frame to PPM for inspection. Adapter selection is Vulkan where an ICD exists, GL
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
- `src/gltf.rs` — glTF 2.0 loader (slice 4): .gltf JSON and
  .glb binary, buffers/bufferViews/accessors (all component
  types, normalized, interleaved), meshes/primitives
  (POSITION/NORMAL/TEXCOORD_0), PBR base-colour factor +
  texture, embedded/external/data-URI images (PNG/JPEG decoded
  via the `image` crate, feature `textures` — MIT/Apache-2.0,
  png+jpeg only), node hierarchy flattened to world space,
  cameras. Skinning/animation/morphs/extensions are named in
  model warnings, never faked (bind/static pose renders).
  Hand-rolled over `src/json.rs` so the core stays zero-dep.
- `src/mesh.rs` — model/mesh types + Mat4/TRS/orbit camera math.
- `src/cook.rs` + `src/bin/sevyn-cook.rs` — asset cook step:
  validates models/textures/sounds/scenes for real, packs them
  under `assets/` with a content-hashed `asset-manifest.json`
  (sha256, bytes, triangle/texture stats, warnings) + size
  report. A broken model fails the cook, not the player.
- `assets/coin.glb` — the Runner coin as a real glTF asset
  (procedural disc + generated PNG face texture,
  `examples/gen_coin.rs`); the Runner bundle ships it and
  sevyn-gamed renders every track coin from it.
  `examples/render_model.rs` dumps a model render to PPM.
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
cargo run --features textures --bin sevyn-cook -- assets/coin.glb --out /tmp/cooked
cargo run --features wgpu --example render_model -- assets/coin.glb /tmp/coin.ppm
```

CI (`.github/workflows/ci.yml`) runs exactly these.

## License

GPL-3.0-or-later. See `LICENSE`.

## Engine completion (2026-12-25, v0.5.0)

- `src/anim.rs` — glTF animation: channels/samplers
  (LINEAR/STEP/CUBICSPLINE), skins/joints/inverse-bind
  matrices, morph targets, CPU skinning + morph blending,
  `AnimationMixer` (loop once/repeat/ping-pong, time scale,
  crossfade weights). `assets/runner.glb` is a rigged
  13-joint character (run/idle/jump/slide + squash morph)
  authored in-repo by `examples/gen_runner.rs`.
- `src/light.rs` + PBR mesh shader — metallic-roughness GGX,
  normal maps (derivative TBN), emissive, alpha MASK/BLEND,
  directional shadow map (1024, PCF 3x3, one cascade),
  point/spot lights (inverse-square + range cutoff),
  hemisphere ambient, ACES tone mapping. Runner scene casts
  real shadows.
- `src/net.rs` — multiplayer: UDP (reliable-ordered control
  channel + unreliable snapshots) and TCP transports sharing
  one codec, host/join by session code or address, entity
  replication with snapshot interpolation, host relay.
  **LAN/direct only**: the code encodes the host IP:port —
  no NAT traversal, relay, or matchmaking. Runner ghost mode
  proves two instances sync (CI loopback test).
- `src/present.rs` — direct swapchain: sevyn-gamed is a
  Wayland client (xdg_toplevel `sevyn-game`), wgpu presents
  straight to Genesis, which adopts the surface into the app
  window's game-view rect. Frame callbacks pace vsync;
  configure drives resize. SHM readback remains the labeled
  fallback when no compositor surface is available.
- Daemon verbs: `RENDER` (quads + posed meshes + lights),
  `NET <json>` (host/join/start/snapshot/poll/leave),
  `PRESENT <json>` (start/stop/status), `STATUS` (adapter +
  present mode + pid, honest labels).

## Sevyn Underground slice (2026-12-26, v0.6.0)

The street-racer foundation Sevyn Underground ships on —
original game, procedural everything, no borrowed IP/assets:

- `src/vehicle.rs` — vehicle physics: bicycle-geometry heading
  over world-space velocity, tire-grip rate with handbrake
  drift (measurable slip angle, counter-steer recovery),
  6-speed gearbox + torque curve + rev limiter (auto/manual),
  nitro with drift refill, four-corner suspension springs
  (pitch/roll/heave, ramp launches + landing), two-circle
  footprint collision vs AABBs and other cars, near-miss
  predicate. Mirrored in ts/engine.ts.
- `src/city.rs` — deterministic procedural night district
  (7x7 blocks, 548 m): building lots with neon signs,
  streetlights, drift plaza with launch ramps, collectible
  shards, circuit/sprint/drift/drag checkpoint routes.
  Mirrored in ts/engine.ts (same seed/RNG order).
- `src/underground_models.rs` — procedurally authored glTF:
  four original cars (hatch/coupe/sedan/SUV, nose +Z) plus
  the 2013 Accord EX-L hero sedan, wheels,
  spoilers, buildings
  with emissive lit-window textures, road/intersection/plaza
  tiles, streetlights, original neon signage, checkpoint arch,
  barriers, ramps, shards, perimeter wall. `paint`/`neon`
  material names are per-instance colour slots.
- Renderer/protocol: per-instance paint/neon colours, rotZ
  (local roll), scale3 (non-uniform), emissive textures in the
  GLB writer, and a daemon static-scene cache (`staticScene`
  upload + `useStatic` reference) so a streamed city is not
  resent every frame.
- Audio: engine RPM-band loops (bands, labeled, because audiod
  plays files and cannot pitch-shift), nitro, skid, checkpoint,
  countdown, finish, horn, cash, and a 16 s original night-drive
  music loop. Wave 5 (2026-12-30): the engine voice is a
  synthesized 4-cyl firing-pulse stack (exhaust formants +
  load-scaled intake + crank burble) in 8 RPM bands x load/coast
  with audible-band harmonics and RMS-normalized levels, plus a
  quiet city-ambience bed, doppler pass-by and shift cue; the
  night loop is softened (pad + bass, no square arp/kick) and
  skid/crash/horn/chimes are balanced down. See src/audio.rs.

## Sevyn Underground realism pass (2026-12-26, v0.7.0)

Kevon: "more realistic like nfsu2" — original assets only, no
EA IP. What changed:

- Renderer atmosphere (`SceneLights.fog/wetness/bloom/time`,
  wire `lights.fog/wetness/bloom/time`, TS mirror): exp2
  distance fog/haze, wet-road specular streak reflections from
  point/spot lights on up-facing puddle-mask areas (rain-rippled
  micro-normals), procedural night-environment reflection
  (neon horizon band) on paint/glass/wet ground, clearcoat lobe
  on the paint slot, vignette, and a bloom post chain
  (soft-knee bright pass + separable blur + additive composite;
  scene renders to an intermediate only when bloom is on, so
  the Runner daytime path is unchanged). ACES was already in.
- Textures: mipmapped uploads (CPU box-filter chain) +
  anisotropic sampler; glTF writer now emits normal +
  metallic-roughness textures; PNG encoder is real
  fixed-Huffman deflate + row filters (was stored/uncompressed).
- Models (`src/underground_models.rs`, 38 GLBs): lofted
  smooth-shaded car bodies with wheel arches and fender flares,
  interior behind tinted blend glass, detailed wheels (tread/
  sidewall textures, twin-spoke/mesh/dish, drilled brake discs,
  calipers), procedural albedo+normal+MR maps (wet asphalt
  aggregate/cracks/oil/puddles/worn paint, concrete slabs,
  facades with storefronts/awnings/AC units, paint flake,
  carbon weave, headlight/taillight lens emissives), and new
  props: traffic lights, storefront modules, benches, planters,
  hydrants, dumpsters, bus stops, headlight glow cones, skyline
  backdrop ring. Curbs/sidewalks/drains on road tiles.
- Honest limits: reflections are streak/env approximations, not
  planar/SSR; bloom is LDR post-tonemap; rain/spray are
  app-side particles. GF65 fps/proof still owed.

## Sevyn Underground building realism pass (2026-12-26, v0.8.0)

Kevon on the realism screenshot: "Looks better, but the
buildings still look fake" — original assets only, no EA IP.
Diagnosis: one 24x36 m facade texture was instance-stretched
to 11..68 m heights, lit windows shared one colour per
building, walls were near-black slabs, ground floors were
blocky emissive camo. What changed:

- Buildings are now 6 facade styles (brick, concrete panel,
  glass curtain wall, stone ashlar, metal panel, painted
  brick) x 4 height tiers authored at real floor heights
  (58 GLBs total); instance Y-scale stays ~0.74..1.28, so
  windows keep their proportions at every height.
- Procedural PBR facade maps per style/tier: material pattern
  (brick courses, panel seams, ashlar blocks, curtain-wall
  spandrels, metal seams), grime streaks, floor banding,
  baked AO (cornice/reveals/base) and baked light spill.
  Per-window seeded states: dark reflective glass with sky
  streak, warm/cool lit at varied intensity, blinds,
  curtains, dim, TV-blue, boarded, louver vents.
- Storefronts in texture and geometry: display windows with
  soft interior glow (shelves/lamps/counter), recessed entry
  with glass doors, shuttered bay, columns, striped awnings,
  protruding sign boxes with original neon text, sidewalk
  light-spill pools. The standalone storefront module got the
  same treatment.
- Depth geometry: cornices/parapets/dentils, floor-band
  ledges, pilasters/curtain fins, balconies, fire escapes,
  AC units aligned to the window grid, corner downpipes,
  setback upper floors with terrace, rooftop water towers /
  HVAC / vents / antennas / beacons. Skyline backdrop:
  setback towers, mixed warm/cool windows, beacons, haze.
- City facade style is now 0..6 (Rust + TS mirror); the TS
  API exports buildingTierForHeight / buildingAuthoredHeight
  / buildingModelName and the full 58-model list.
- Honest limits: window recess is painted + normal-mapped
  (geometry carries the silhouette: bands, pilasters,
  balconies, fire escapes); spill is baked, not dynamic
  lights. GF65 fps/proof still owed.

## 12-technique realism build (2026-12-26, v0.10.0)

All 12 techniques integrated in one frame graph (slices
A pipeline-core + B SSAO/motion + C planar/volumetric +
D content), plus adaptive quality (below).
What changed:

- Frame graph: shadow maps -> planar reflection + mips ->
  main scene into Rgba16Float linear HDR MRT (fs_mesh does
  no tonemap: colour, normal+roughness [sky = (0,0,0,1)],
  Rg16Float velocity [NDC delta from prev MVP], R16Float
  linear depth [Euclidean view distance, sky = 30000],
  sampled Depth32Float) -> SSAO -> volumetrics -> motion
  blur -> HDR bloom -> composite last (exposure -> ACES ->
  vignette -> piecewise sRGB, hardware encode on sRGB
  targets). SSAO/volumetric/motion-blur ping-pong the HDR
  target; bloom/composite sample the current one.
  Painter-order quads after the last mesh draw (HUD) render
  after composite, crisp; earlier quads ride the HDR scene
  MRT (authored colours preserved via inverse-ACES write;
  normal/velocity/depth written as sky markers), and
  quad-only frames keep the legacy direct path.
- Bloom is HDR now: soft-knee bright-pass at ~1.0 linear,
  5-level down/up chain, additive pre-tonemap. Emissive/neon
  above 1 blooms; lit diffuse below 1 does not. (Quad
  highlights no longer bloom — only mesh emissive/lights.)
- Height fog: density falls exp(-heightFalloff * height
  above groundY), integrated analytically along the view
  ray; falloff 0 is the old flat exp2 exactly, fog density
  keeps its ground-level meaning.
- Clearcoat is a proper dielectric GGX lobe (amount/
  roughness uniforms, all light terms incl. env, fresnel
  attenuates the base layer) on paint-slot materials;
  defaults (1.0 / 0.07) are the lobe paint always had.
- Wetness lerps roughness dry->wet: puddle-mask areas (low
  MR roughness) fall to ~0.05, plain asphalt to ~60% of dry
  (0.85 stays 0.85 at wetness 0); up-facing wets fully.
- Shadows: directional map is quality-sized (1024/2048/
  2048) with 5x5 wide PCF; cast_shadow spots get real
  perspective shadow maps (array, count/size by quality
  1x512 / 2x1024 / 4x1024, re-aimed per frame, 3x3 PCF) —
  cars ground under streetlights/headlights. Senders order
  shadow spots nearest-first.
- SSAO: 32-tap hemisphere from depth+normal reconstruction
  at quality scale, bilateral blur, plain multiply (not
  ambient-only weighted). Motion blur: velocity tile-max
  16x16 + neighbour-max + gather; prev transforms/camera
  over the wire (`prevPos/prevRot*/prevEye/prevTarget`),
  shutter `lights.motionBlurShutter`; the player car stays
  sharp because its camera-relative velocity is small.
- Planar reflection: mirrored camera about groundY,
  Lengyel oblique clip, Rgba16Float + mip chain at quality
  scale, sampled by up-facing wet surfaces (puddle mask x
  wetness x fresnel, mip by roughness); frame-time EMA
  auto-off with cooldown, reported in STATUS
  (`planarAutoOff/planarEmaMs/planarCooldownFrames`).
  Volumetrics: raymarch through the height-fog medium,
  Henyey-Greenstein phase, directional + shadow-casting
  spot in-scattering shadow-sampled per step (points
  unshadowed), depth-aware termination, frame jitter,
  bilateral upsample composited in linear HDR before
  motion blur/bloom.
- RenderQuality tiers (0/1/2) shared by all slices
  (ssao/motion/planar/volumetric scales included), wire
  `lights.quality/groundY/fog.heightFalloff/clearcoat/
  frameIndex/motionBlurShutter/planar/volumetric`,
  `spots[].shadow`, TS mirror +
  `renderQualityForTier`. Frame-time EMA stats on the
  renderer (CPU submit + shadow/scene/post groups) and in
  daemon STATUS (`frameMsEma`, `planarAutoOff`, ...).
- Content (slice D + leap B car models): hero cars under
  their original names plus the new SUV (`car-hatch/coupe/
  sedan/suv.glb`, 10,066-10,474 tris — curved 11-point body /
  10-point glasshouse loft profiles, panoramic roof, light
  signatures per style, ambient interior; strip geometry as
  flank quads so hero GLBs shrank despite the detail; wheels
  `wheel-0/1/2/3.glb` ~5.0-5.2k tris incl. twisted-turbine
  style 3, tread grooves, polished lips, spoke face plates;
  segmented swept GT wing `spoiler-0.glb` 468 tris) with
  traffic/distance LOD variants `car-*-lod1.glb`
  (2,830-2,978, panel gaps/DRL/interior hint) /
  `car-*-lod2.glb` (1,384-1,494) and `wheel-*-lod1/lod2.glb`
  — 76 underground models total (CI count updated). Bayview surfaces rebaked
  with dry roughness + puddle mask (asphalt dry 0.85 ->
  puddle 0.05) so the wetness lerp has real dry values to
  start from. The Hartford full-PBR generator (tileable
  albedo/normal/roughness maps, world-scale UVs) is ready
  but NOT in this repo: it belongs in SevynOS
  (`v2/apps/assets/underground/generate-hartford.py`) and
  placement is pending SevynOS clearance — the coordinator
  places it post-clearance and reruns it there.
- Adaptive quality (Kevon vision 2026-12-26: the engine
  automatically chooses resolution/quality from device
  capabilities — open, any machine). Sender quality is the
  CEILING (`lights.quality`, incl. `renderScale` 0.5..1);
  `lights.adaptive{enabled,targetMs}` defaults enabled at
  33.3 ms. Effective quality seeds from the adapter type
  (Cpu -> tier0 scales, Integrated -> tier1, Discrete ->
  ceiling) and walks against the frame-time EMA:
  sustained EMA > target*1.15 steps ONE feature down in
  the order planar scale -> volumetric steps/scale ->
  SSAO scale -> motion samples -> spot shadow count/size
  -> render scale (1.0/0.85/0.7/0.55/0.5), through tier
  values to tier0 floors; sustained EMA < target*0.6
  (hysteresis) steps back up in reverse order; cooldowns
  after every step prevent oscillation. Adaptation never
  disables a feature and never goes below tier0 floors
  (render scale floor 0.5); the planar auto-off remains
  the only adaptive off switch. Render scale sizes the
  scene/post targets at output*scale and the composite
  bilinear-upscales to the output size (HUD native); tier
  presets keep renderScale 1.0, so only adaptation or an
  explicit sender value lowers resolution. STATUS exposes
  `adaptive{enabled,targetMs,emaMs,seedTier,stepsDown,
  stepsUp,cooldownFrames,lastStep}` + `effectiveQuality`.
  Disable adaptive for deterministic frames (the
  render_underground screenshot renders frame 1 at the
  ceiling this way; on llvmpipe the live daemon seeds
  tier0 and steps down from there).
- Honest limits: point-light cube shadows are not
  implemented (flag parsed, spots/directional cast;
  volumetric point in-scattering unshadowed); SSAO is a
  plain multiply; planar pass re-renders scene geometry
  (~2x draws when on, no HUD/volumetrics in reflection);
  GPU timestamp queries not wired (CPU timings only — the
  adaptive EMA is the readback-path frame time incl. GPU
  wait on SHM, CPU submit only on the present path, so
  present-path adaptation under-reads GPU load);
  blend materials write their own normal/velocity/depth
  (replace, not blended); GF65 fps/proof still owed —
  llvmpipe numbers are not GF65 numbers.

## TAA + DRS + benchmark profiles (2026-12-26, v0.11.0)

Roadmap Step 2 (temporal reconstruction) + the Step 16
upscaler interface baseline + Step 22 profile identity,
wired into the frame graph — not dead modules:

- **TAA** (`temporal.rs` policy + `postfx.rs` resolve):
  Halton(2,3) jittered projection (8 phases native, 16/32
  when upscaling), history reprojected through the SAME
  velocity attachment motion blur consumes (velocity MVP
  is unjittered so reprojection does not inherit jitter),
  closest-depth velocity dilation, Karis neighbourhood-AABB
  clipping, depth/velocity disocclusion trust, warmup ramp
  after cuts (frame-index rewind/jump, resize, quad-only
  frame all invalidate history). Runs after volumetrics,
  before motion blur, in linear HDR. The seed frame renders
  unjittered, so single-frame renders stay byte-stable;
  accumulation starts frame two. On at every tier
  (`quality.taa`, `quality.taaHistoryWeight` 0.88/0.92/0.95;
  wire + TS mirror). STATUS: `temporal{taaActive,
  taaHistoryValid, taaFramesSinceReset}`.
- **DRS** (dynamic resolution scaling): a continuous
  frame-time controller (deadband, fast-down/slow-up
  asymmetric steps, per-scene scale memory keyed by
  `lights.sceneId`) owns `renderScale` while
  adaptive+`adaptive.drs`+TAA are on — it replaces the old
  render-scale ladder rungs; the feature ladder still sheds
  planar/volumetric/SSAO/motion/shadow cost. TAA
  accumulation at render resolution absorbs scale changes;
  composite bilinear-upscales, HUD native. STATUS:
  `adaptive.drsScale/drsSaturatedLow`.
- **Benchmark profile identity**: reuse is decided by the
  full tuple (device fingerprint, game version, engine
  version, driver version, resolution, refresh) — exact
  tuple reuses with zero benchmark time, partial matches
  seed-then-verify, anything else re-benchmarks. Tier is
  assigned from measured per-system frame costs, never
  spec lookup (`AdaptiveQuality::apply_benchmark`).
  Persistence of profiles to disk is the host's job; the
  identity/reuse logic is engine-side so every host decides
  identically.
- **Upscaler trait** (`temporal::Upscaler`): the open
  Step 16 interface. The shipped implementation is
  temporal accumulation + bilinear present. It is NOT FSR
  and NOT a neural upscaler and is never labeled as either;
  the FSR 3.1 WGSL port and the Sevyn neural model replace
  it behind the same trait.
- Honest limits: no reactive masks yet (particles/
  transparency rely on neighbourhood clipping + trust);
  HUD/quads are not
  temporally accumulated (crisp by design); DRS target is
  the sender `targetMs`, refresh/VRR-aware target selection
  (`choose_target_fps`) is in the API but the daemon does
  not yet feed it display refresh; GF65 fps/proof still
  owed — llvmpipe accumulation proof is not GF65 proof.
  Remaining roadmap (clustered lighting/shadow atlas, GPU
  skinning/anim graph, probe GI/SSR, navmesh/AI, spatial
  audio, streaming maturity, character/ragdoll/destruction,
  terrain/water/sky, crowd/traffic, networking maturity,
  cinematics, virtual geometry/texturing, hardware RT,
  shader graph, FBX/USD) is NOT in this release and is not
  claimed anywhere above.

## Increment 2: clustered lighting, probe GI, SSR, anim/AI, spatial audio (2026-12-26, v0.12.0)

Roadmap Steps 3/4/5/6/7 wired into the frame graph and
sim — snapshot-copied from the standalone draft crates
(render-systems / anim-ai / audio-world), reviewed and
fixed in integration (spot cluster bounding sphere now
covers wide cones; cluster AABBs precomputed; SSR shader
rewritten for the engine attachments — the draft assumed
NDC depth and encoded normals):

- **Clustered forward lighting** (`clustered.rs`): up to
  256 point+spot lights in storage buffers, CPU frustum
  assignment (16x9 tiles x 24 log depth slices,
  importance-capped per cluster with counted overflow),
  fragment shader shades only its cluster's list.
  `quality.clustered=false` keeps the legacy 8+8 uniform
  path (also what the planar reflection pass shades).
  **Shadow atlas**: spot shadow maps shelf-pack into one
  depth texture (2/4/8 slots by tier, importance
  allocation, evictions declared in STATUS
  `increment2`), replacing the 4-layer array. Atlas size
  clamps to device texture limits (llvmpipe 2048).
- **Probe GI** (`probe_gi.rs`): 8x4x8 irradiance grid
  baked per frame analytically from scene lights
  (hemisphere + directional + point/spot direct + one
  ground bounce), validity-weighted trilinear in the mesh
  shader, hemisphere as declared coverage fallback.
  Honest label: direct-light irradiance + one bounce,
  not path-traced GI; validity is 1 until cook-side
  occlusion baking lands (the weighting already handles
  it). **SSR** (`ssr.rs` policy + `postfx.rs` march):
  view-space ray march over linear depth at
  `quality.ssrScale`, thickness test + binary refinement,
  confidence (edge/roughness/travel) blend over the
  planar/env fallback, before TAA. Miss = fallback
  untouched, never black.
- **Animation** (`anim_graph.rs`, `ik.rs`, `skinning.rs`):
  state machine (conditions/priority/exit-time/ANY-state,
  smoothstep crossfade), 1D/2D blend spaces (Delaunay +
  barycentric), additive layers, root-motion tracks;
  graph samples feed `AnimationMixer::evaluate_samples`.
  Two-bone/foot/look-at IK. **GPU skinning**: bind-pose
  vertices + joint/weight attributes + bone-palette
  storage buffer in mesh and shadow vertex shaders;
  daemon uses it whenever a model has skins (morph deltas
  still CPU-applied in bind space). GPU-vs-CPU pose test
  on llvmpipe.
- **Nav/AI** (`nav.rs` over `navmesh.rs`/`avoidance.rs`/
  `behavior.rs`/`perception.rs`): `AgentWorld::step` —
  perception (sight cone/hearing/memory decay) ->
  behavior tree (blackboard alert/last-known) -> A* +
  funnel path -> RVO crowd avoidance -> integrate.
  Deterministic fixed-step; LOS raycast is the caller's.
- **Spatial audio** (`spatial_audio.rs` + `audio.rs`):
  `render_spatial_stereo`/`mix_spatial_stereo` —
  equal-power pan, Woodworth ITD delay, ILD head shadow,
  inverse attenuation, doppler resampling, occlusion +
  air-absorption low-pass, plus mixer buses/effects/
  voice management/dynamic music in the module. Labeled
  approximation, not a measured HRTF.
- Adaptive ladder: SSR sheds first (recovers last), then
  planar/volumetric/SSAO/motion/cluster-cap/spot-atlas.
  Wire + TS mirrors for every knob; STATUS
  `increment2{clusterLights, clusterOverflow,
  spotShadowsActive, atlasEvictions, probeGiActive,
  ssrActive, gpuSkinnedSubmeshes}`.
- Honest limits: cluster assignment is CPU per frame
  (compute version is future work; 256 lights x 3456
  clusters with precomputed AABBs); point cube shadows
  still not implemented; probe bake has no occlusion;
  SSR is single-bounce screen-space only; navmesh
  generation from level geometry is cook-side future
  work (meshes are authored/generated by the caller);
  GF65 proof/fps still owed — llvmpipe is software.

## v0.13.0 — world, character, crowd/net, virtualized rendering

Integrated 2026-12-27 (15 new modules, ~21.6k lines, 202 new
tests; 439 core / 465 wgpu-feature tests passing):

- **Streaming maturity** (`streaming_maturity`): HLOD chains with
  screen-space error metric + crossfade/hysteresis, texture mip
  residency (screen-coverage-first eviction), per-frame upload
  queue, Hi-Z occlusion pyramid tests, floating origin with
  precision guard, predictive prefetch.
- **World** (`terrain`, `vegetation`, `water_sky`): heightmap
  splat/LOD stitching/skirts/raycast, deterministic vegetation
  scatter with slope/exclusion rules + wind + GPU instance
  packing, Gerstner water with steepness guard + Fresnel optics,
  solar-position sky/day-night/height fog.
- **Character** (`character`, `ragdoll`, `destruction`, `cloth`):
  capsule controller (step-up, slope, ground snap, moving
  platforms, coyote/buffer), verlet ragdoll with animation blend
  + rigid-world export, bonded-chunk destruction with support
  reachability + persistent debris, XPBD cloth (tearing, aero
  wind) + hair guide strands.
- **Crowd/traffic + net + cinematic** (`crowd_traffic`,
  `net_prediction`, `cinematic`): lane graph + signals + IDM
  car-following, pedestrian brain LODs + reactions, wanted
  escalation; client prediction/reconciliation, snapshot delta
  codec, interest management, dedicated-server authority
  validation, NAT/relay state machine (logic layer; sockets stay
  host-side); sequencer tracks with seamless blend, viseme
  lip-sync + expression layering.
- **Virtualized + tools** (`virtual_geometry`,
  `virtual_texture`, `shader_graph`, `import_fidelity`):
  meshlet cluster DAG with measured error + LOD cut + page
  streaming, virtual-texture page table/atlas/feedback, visual
  shader graph compiling to WGSL, own FBX (binary/ASCII) + USDA
  parsers with honest fidelity reports (no licensed SDKs).

Every system exposes tier-scaled adaptive knobs + frame-cost
counters. Honest limits are documented in each module header
(e.g. VG simplification is vertex clustering, not edge collapse;
VT page decode/upload is backend work; NAT/relay is the decision
layer, not relay infrastructure; hardware RT still needs an
RTX-class machine and the neural upscaler still needs training
GPU-hours — neither is faked here). CPU proof render:
`cargo run --release --example render_world` (terrain raycast +
Gerstner water + sky; not GF65/wgpu proof — device fps remains
Gate G0).

## v0.14.0 — GPU virtualized frame graph + limit closures

Built 2026-12-27 on v0.13.0 (455 core / 489 wgpu-feature
tests passing, up from 439/465; `gpu_virtual` + closures in
`character`, `ragdoll`, `cloth`, `virtual_geometry`,
`virtual_texture`, `import_fidelity`):

- **GPU wiring** (`gpu_virtual`, wgpu feature): virtual-geometry
  cluster cull compute dispatch (frustum + screen-error + Hi-Z
  max-depth pyramid sampling) with indirect-args compaction;
  virtual-texture resolve compute dispatch (page-table storage
  buffer, ancestor fallback, packed feedback) with page
  decode (PNG/JPEG/raw) + border expansion + atlas upload and
  atlas texel readback; `VirtualizedFrameGraph` consuming the
  CPU policy layers (LOD cut, streaming residency admission,
  HLOD representation with hysteresis, Hi-Z cell occlusion,
  feedback → prioritized upload queue → resident) and encoding
  cull + VT resolve into a caller encoder.
  `WgpuRenderer::encode_virtualized_frame` lazily creates the
  graph at the adaptive seed tier and mirrors counters into
  `FrameStats`; the `render_ops` hot path is unchanged.
  Shaders stay within downlevel limits (4 storage buffers per
  stage; atlas capped by `max_texture_dimension_2d`).
- **Naga validation harness**: every engine WGSL module
  (cluster cull, virtual texture, cluster assign, probe GI,
  skinning, SSR, volumetric + composite, mip, indirect
  compaction) and shader-graph-generated WGSL are parsed +
  validated with naga in tests; invalid WGSL (incl. `u64`)
  is rejected.
- **Character manifolds**: sphere + capsule colliders and
  triangle-mesh colliders (capsule-vs-mesh contacts,
  ground probe with barycentric height, step-up obstruction)
  join AABB/plane in collide-and-slide. Mesh is a two-sided
  shell, not a solid; no OBB yet.
- **Ragdoll**: anisotropic rotational inertia (solid-capsule
  principal moments) for offset impulses, rotational KE in
  settle detection, angular momentum, and capsule
  self-collision (tiers 1–2; tier 0 off as a declared
  adaptive trade). Twist orientation is tracked, not
  integrated.
- **Cloth/hair self-collision**: spatial-hash particle pairs
  with exclusion sets, repair pass preserving stretch/collider
  invariants (tiers 1–2, pair-budgeted; tier 0 off).
  Particle-particle only, no continuous tri-tri.
- **VG simplification**: Garland–Heckbert QEM edge collapse
  (half-edge, pinned boundary, fold-over rejection) is the
  tier ≥1 default; vertex clustering remains tier 0 and the
  fallback when the triangle cap is unreachable.
- **Import**: FBX node hierarchy reconstruction from
  Connections (OO/OP) with Lcl transforms + geometry
  attachment, blend-shape extraction (Shape geometry →
  BlendShapeChannel → deformer chain, weights, morph targets
  on draw meshes); USDA prim hierarchy with xformOps +
  BlendShape prims + SkelAnimation weights. USDC (binary
  crate) is still rejected by name — it needs the crate spec
  + a real-file corpus and is not faked.

Honest limits: RGBA8 atlas (no BC/ASTC transcode), Hi-Z from a
CPU-uploaded previous-frame pyramid (no GPU depth-pyramid
generation yet), blocking readbacks are tool/test paths,
indirect args packed as `vec4<u32>`. Hardware RT still needs
an RTX-class machine and the neural upscaler still needs
training GPU-hours — neither is faked. GF65 fps/proof (Gate
G0) still owed for everything; llvmpipe dispatch in CI is a
correctness proof, not device performance. Showcase +
benchmarks: `cargo run --features wgpu --example
render_virtualized -- out.png` (software adapter labeled).

## sevyn-gamed world protocol (v0.15.0)

RENDER payloads may add an optional top-level `"world"` object
(requires `camera3d`): terrain, water, sky, vegetation,
crowd/traffic, character/ragdoll/cloth actors, and
streaming/virtualized knobs, tier-scaled and capped. The daemon
expands it into procedural meshes from the real v0.13/v0.14
modules through the existing wgpu PBR path; the reply gains a
`"world"` stats block with honest fallback labels, and STATUS
reports `"worldProtocol":1,"engineVersion":"0.15.0"`. An old
daemon ignores the key and renders none of it — absent stats
mean knob-mirror fallback, never daemon-rendered. TS surface:
`WorldRequest`, `worldQualityForTier`, `undergroundWorld` /
`heroWorld` presets, `frameJsonWithWorld`, `worldLabel` in
`ts/engine.ts`. Honest limits: CPU-merged vegetation/crowd,
CPU-displaced water, gradient sky dome, stateless ragdoll/cloth
re-sim, virtual-geometry/VT residency planned-only for
procedural meshes; GF65 proof owed (llvmpipe labeled).

## World protocol maturity (v0.16.0)

Same v1 envelope, three session systems in the daemon
(`world::WorldSession`, survives across RENDER frames):

- **Actor state sync** — actors may carry `id`/`seq`/`vel`;
  stale sequences are rejected and the daemon dead-reckons
  the last accepted state (`actorSyncAccepted/Stale`,
  `actorsTracked` in reply stats). No id = stateless v0.15
  actor. Daemon restart loses tracked state; clients re-sync.
- **Streaming residency over the socket** —
  `streaming.{focus,radius,budgetMb,cells[]}` declares cells;
  the daemon plans residency nearest-first through the real
  `ResidencyManager` (coverage-weighted eviction, release on
  leaving radius, rejection = `streamingDegraded`, never
  silently over budget). Reply: `residentCells/Bytes`,
  `residencyEvicted/Rejected`. This is residency *planning*;
  procedural meshes still render CPU-merged (VG/VT GPU
  residency for them remains planned-only, labeled).
- **Cinematic tracks over the protocol** —
  `world.cinematic{t,prevT,duration,camera[],subtitles[],
  events[],audio[],anim[]}` evaluates the real `Sequence`;
  the daemon blends the cinematic camera with gameplay
  (`blend_cameras`, seamless handoff) and replies
  `cinematicWeight/Events/Audio/Subtitle/Anim`. Events/audio
  fire only for the `(prevT, t]` window the sender declares.

STATUS reports `"engineVersion":"0.16.0"`. GF65 proof owed.

## v0.17.0 — GPU depth-pyramid Hi-Z + BC/ASTC atlas

Built 2026-12-27 on v0.16.0 (`depth_pyramid_gpu`,
`block_compression`, atlas/frame-graph wiring in
`gpu_virtual`, device features in `wgpu_backend`):

- **GPU depth-pyramid generation** (`depth_pyramid_gpu`):
  previous-frame depth (Depth32Float or float linear-depth
  view) is copied and max-downsampled on GPU into an
  R32Float mip pyramid the cluster cull samples — replacing
  the CPU-uploaded pyramid, which remains the labeled
  fallback (`hiz_source_label`: `gpu-depth` /
  `gpu-float-depth` / `cpu-upload`). Edge-inclusive max
  under floor mip dims keeps occlusion conservative;
  tier 0 uses a half-res base (declared precision trade).
  Measured GL/llvmpipe findings baked in: depth
  `textureLoad` does not translate to GLSL, so GL uses a
  comparison-sampling binary-search variant (conservative
  upper bound, error ≤2⁻²⁰); same-texture sampled+storage
  mip feedback silently zeroes on GL, so downsample sources
  stage through a scratch texture. Copy dispatch
  max-reduces each texel's source footprint.
- **BC/ASTC virtual-texture atlas** (`block_compression` +
  `gpu_virtual`): real BC1/BC3 encoders (principal-axis
  endpoints, SSE-scored candidates, least-squares refit
  refinement per effort tier; gradient PSNR ~40 dB, noisy
  ~35 dB measured) and decoders; adaptive atlas format
  selection from device features with honest fallback
  labels (`bc3-transcode`, `astc4x4-preencoded`,
  `rgba8-fallback-astc-no-encoder`, ...). RGBA pages
  transcode to BC3 on upload (counted, bytes saved vs
  RGBA8); pre-encoded BC3/ASTC pages upload directly;
  compressed readback sample-decodes on GPU (compressed
  texture-to-buffer copy silently zeroes on GL — measured).
  Renderer now requests BC/ASTC features when the adapter
  offers them. No ASTC encoder/decoder in-engine yet:
  ASTC pages must arrive pre-encoded from cook, and that
  is labeled, never faked.
- Frame graph: `FrameInput::gpu_depth` feeds GPU pyramid
  generation into the same encoder before cluster cull;
  `FrameStats` mirrors pyramid generations, Hi-Z source,
  atlas format/reason, transcode counters. Upload-queue
  page bytes now use the compressed page size.

Honest limits: previous-frame Hi-Z semantics unchanged,
reverse-Z unsupported, BC quality below BC7/astcenc (no
perceptual weighting/dithering), blocking readbacks are
tool paths. Hardware RT (RTX machine) and neural upscaler
(GPU-hours) remain spend-gated, not faked. GF65 proof
(Gate G0) still owed. Showcase + benchmarks:
`cargo run --features wgpu --example render_depth_atlas
-- out.png` (software adapter labeled).

## v0.18.0 — ragdoll twist + vehicle actor kind

Built 2026-12-27 on v0.17.0 (`ragdoll_twist`, `ragdoll`,
`world`, `protocol`, `ts/engine.ts`, `sevyn-gamed`):

- **Ragdoll swing/twist** (`ragdoll_twist`): swing/twist
  decomposition (`q = swing * twist`), anatomical
  swing-cone + asymmetric twist limits per joint class
  (neck/spine/shoulder/elbow/forearm/wrist/hip/knee/
  ankle/free) with soft-limit easing, per-bone
  `TwistBoneState` orientation integration under
  anisotropic capsule inertia with PD drive and
  limit projection that removes into-the-stop velocity,
  and `distribute_twist` chain spreading (forearm
  pronation). `Ragdoll` carries one twist state per bone:
  the axial component of angular velocity now integrates
  into bone orientation in `derive_rotations`, bounded by
  the joint-class budget (forearm ±85°, shin/knee ±8°) —
  closing the stated gap where twist was tracked but
  never integrated and limits were cone/hinge only.
  `bone_twist_angle` / `bone_twist_state` expose it.
  Honest limit: positional limit projection, not an
  impulse joint solver; segment direction still owns
  swing, full rigid orientation is the rigid export.
- **Vehicle actor kind** (`world`/`protocol`/TS/daemon):
  `{"kind":"vehicle"}` joins character/ragdoll/cloth in
  the world protocol — the Underground player/traffic
  sync kind. `pos`/`heading`/`vel` seed a real
  `vehicle::Vehicle`; `steer`/`throttle`/`brake`/
  `handbrake`/`nitro` drive `step_vehicle` for
  `simSeconds` (stateless re-sim, tier-capped), or
  `simSeconds: 0` renders exactly at the synced pose
  with sender `pitch`/`roll`/`steerAngle`/`wheelSpin`
  (per-frame sync path). Session sync applies unchanged:
  stale `seq` rejected, dead-reckoned by `vel`. Daemon
  renders body/cabin/steered+spun wheels/lights as
  oriented meshes through the wgpu PBR path; reply stats
  gain `actorsVehicle` + `vehicle:stateless-resim` /
  `vehicle:synced-pose` labels. TS: `vehicleActor()`
  builder, `undergroundWorld({actors})`,
  `WorldReplyStats.actorsVehicle`, `worldLabel` counts
  them. Honest limit: re-sim ground is flat at the
  actor datum; collision stays with the sender's sim
  (synced-pose path) — no daemon traffic AI.

STATUS reports `"engineVersion":"0.18.0"`. Proof:
`cargo run --features wgpu --example render_vehicle_actor
-- out.png` (software adapter labeled). GF65 proof owed.

## v0.19.0 — daemon socket ownership + renderer crash marker

Built 2026-12-27 on v0.18.0 (`sevyn-gamed`, `ts/engine.ts`) from
the GF65 dark-games diagnosis — three faults that together left
games dark with no usable HUD detail:

- **Socket ownership probe** (`sevyn-gamed`): startup no longer
  unconditionally unlinks the socket and binds. It probes the
  existing socket by connecting: a live daemon means this is a
  duplicate spawn — log already-running and exit 0 without
  unlinking. Only a refused (stale) socket file is removed, and
  only the exact file that was probed (dev+inode rechecked), so
  a racing bind is never stolen either. Previously a duplicate
  spawn stole the socket from the supervisor's daemon, and if
  the duplicate then died in renderer creation the original was
  alive but unreachable and never respawned.
- **Renderer crash marker** (`sevyn-gamed`): the adapter probe
  runs in a child, but the in-process `WgpuRenderer::new` after
  it can still segfault/abort (release is panic=abort). A marker
  file (`sevyn-gamed-renderer-creating` next to the socket,
  `/run/sevyn-gamed-renderer-creating` by default;
  `SEVYN_GAMED_RENDERER_MARKER` overrides) is written immediately
  before in-process creation, recording hardware/software, and
  cleared on success or clean failure. A marker left behind
  means creation crashed the daemon: the next start forces the
  labeled software-GL path instead of crashing on hardware
  again. If even software creation crashed, the daemon stays up
  reporting no-adapter with that reason instead of crash-looping
  (marker kept; clear it or reboot — `/run` is tmpfs — to retry).
- **HUD errno detail** (`ts/engine.ts`): `surfaceLabel` no longer
  discards `reply.error` for `game-unavailable`; the host's errno
  detail (refused vs missing vs timeout) reaches the HUD.

STATUS reports `"engineVersion":"0.19.0"` (including the
no-adapter reply, which previously omitted it). Proof: unit
tests for the bind-probe and marker logic in `sevyn-gamed`, plus
CI daemon steps (pre-seeded crash marker cleared after clean
creation; duplicate spawn exits 0 and the live daemon still
answers PING). GF65 proof owed.

## v0.19.1 — daemon render-crash fallback

Built 2026-12-27 on v0.19.0 from the GF65 flash-then-dark
episode (frame appears, goes dark, HUD Connection refused,
stale previous-game frame). The daemon created its renderer
fine and died RENDERING; every v0.19 safeguard missed that:

- **Marker covers render** (`sevyn-gamed`): the crash marker
  is kept until the first successful frame in the process,
  not cleared on creation. A render crash leaves it, so the
  next start forces software instead of crash-looping
  hardware. Actual adapter mode is recorded (a software-only
  machine's llvmpipe is recorded software).
- **Real software selection** (`wgpu_backend::new_software`):
  GL backend only, enumerate adapters, require Cpu/llvmpipe,
  honest Err naming what was found. The old
  LIBGL_ALWAYS_SOFTWARE/GALLIUM_DRIVER env fallback never
  engaged when wgpu picked Vulkan hardware.
- **Probe renders a frame**: `--adapter-probe` (with
  `--software` for the fallback path) renders the coin glTF
  mesh frame (shadow/post path) in the child; a render crash
  kills only the child and the parent falls back.
- **Uncaptured-error handler**: wgpu validation/OOM errors
  and device-lost are recorded and returned as frame Err
  (`gpu error:` / `gpu device lost:`) instead of panicking
  (panic=abort killed the daemon). The daemon then re-probes
  in-process — marker forces software after hardware failure,
  refuses after software failure — socket stays up, RENDER
  replies `code:"game-restarting"` meanwhile.

STATUS reports `"engineVersion":"0.19.1"`. Honest limits:
software llvmpipe is slow (labeled, adaptive tiers drop);
a segfault inside the driver during render still kills the
daemon once — the marker makes the NEXT start software.
GF65 proof owed.

## v0.20.0 — Underground polish (GF65 video 2026-12-27)

Hartford renders, car/headlights/wet reflections/minimap work;
gaps were washed-out blue, pink-blob car, floating trees,
blown-out headlight pool, unknown/slow fps. Engine-side fixes:

- **Colour**: sky-driven fog/ambient colours are linearized
  (display-authored values were fed raw into linear HDR),
  day/twilight sky colours deepened, night exposure dip,
  composite saturation+contrast grade on atmosphere rigs.
- **Vehicle actor**: paint-slot metallic body (clearcoat lobe,
  instance paint = actor colour), dark trim, glass cabin with
  paint roof, disc wheels + metal hubs (were boxes), emissive
  head/tail lamps capped at 1.5/1.1.
- **Vegetation**: `vegetation.groundY` (+center/size) flat-seats
  trees on city ground without terrain; trunk sinks below the
  seat; 8-gon canopies. Terrain seating unchanged otherwise.
- **Headlights**: inverse-square near-field cap (0.8 m floor),
  smoothstep spot cone, bloom threshold 1.0→1.25, bloom
  strength 0.85→0.62.
- **Perf**: world expansion cache in the daemon session
  (heightmap/terrain/sky/vegetation; stats
  `expansionCacheHits/Misses`), static world draws carry GPU
  `cache_key`s (were re-uploaded every frame), GPU model cache
  evicts oldest instead of clear-all, frame-graph targets
  pooled (scene/shadow/bloom/output), empty shadow atlas and
  disabled directional shadow allocate 1x1, severe-over-budget
  DRS steps twice as fast.

Honest limits: vegetation wind sway is baked static in the
cached merge; game-side light intensities/colours and the
SevynOS pin bump are separate (parent-owned). llvmpipe proof
only — GF65 proof owed.

## v0.21.0 — Underground perf / Hero quality (GF65 2026-12-28)

Kevon: "Underground has bad performance, hero is way better
performance, but the graphic quality is bad". Profiled both
payloads on llvmpipe at 1280x720 through the daemon frame
path (`examples/profile_both.rs`, SHM readback, adaptive on):
Underground 240 draws/468k tris, median 1579 ms, last-5
1078 ms, DRS saturated at the 0.5 floor, CPU submit EMA
340 ms; Hero world payload median total 616 ms of which
world expansion was 224 ms (cloth stateless re-sim alone
149 ms) despite expansion-cache hits, DRS also at 0.5.
llvmpipe != GF65 — the fixed costs below are the transferable
signal, and they were resolution-independent, which is why
DRS cratering to half-res bought so little and cost Hero
its sharpness.

- **Draw submission**: frustum culling (bounding sphere vs
  main/planar/shadow frusta; culled draws stay as painter
  markers), ONE batched mesh render pass (was one
  `begin_render_pass` per draw), mesh/shadow uniforms packed
  into arenas at dynamic offsets with bind groups cached
  per GPU-cached model (was ~10k buffer/bind-group creations
  per Underground frame), shadow binds only for casters
  visible to that map, shared identity bone palette.
  Underground: 155/240 draws culled, scene encode EMA
  20.9 -> 1.0 ms, CPU submit EMA 340 -> 38 ms.
- **Adaptive**: severity-scaled ladder (a 3x miss sheds 3
  rungs in 2 frames with a 10-frame cooldown; a 1.2x miss
  keeps the old slow cadence), DRS gated to >= 0.8 while
  feature rungs remain and floored at 0.67 (was 0.5), and
  emergency rungs past the tier0 floors under a >2.5x miss
  (SSR -> planar -> volumetric -> motion blur -> SSAO off,
  restored by headroom; explicit sender-off untouched).
  Cost sheds before resolution does.
- **Hero quality**: composite CAS-style sharpening scaled
  by DRS downscale (0 at native, neighbour-clamped, no
  halos) over the bilinear upscale; 0.67 floor + sharpening
  replaces half-res bilinear + TAA blur.
- **Stateful actors**: cloth/ragdoll persist in the daemon
  world session and step frame dt (simSeconds = one-time
  warmup; teleport/param change rebuilds). Hero expansion
  224 -> 5.4 ms. Stateless path unchanged without a session.
- **Honest samples**: daemon overhead (parse + expansion +
  publish) feeds the adaptive EMA (it was blind to the
  dominant Hero cost); RENDER replies carry a `perf`
  fragment (frameMsEma, overheadMs, drsScale, renderScale,
  drawsSubmitted/Culled, stepsDown, lastStep).

Measured after (same llvmpipe profile, 30 frames):
Underground median 995 ms / last-5 689 ms at renderScale
0.67 (was 0.5); Hero median total 272 ms / last-5 195 ms.
GF65 proof owed — pin bump is parent-owned.

## v0.21.1 — steering direction + DRS dwell (GF65 2026-12-29)

Kevon GF65 video: right key turned the Underground car
left, graphics choppy, performance not smooth (Intel UHD
630, SHM present, Hartford).

- **Steering sign**: `VehicleInput.steer` is documented
  -1 left .. +1 right, but forward=(sin,cos) in xz means
  heading increase rotates toward +x = screen-left from a
  chase camera facing +z, so +1 steered left. Fixed at the
  engine layer (Rust + TS mirror): right input now yields
  negative steer_angle, heading decreases, car yaws toward
  screen-right. Test asserts heading/x sign; AI callers
  flip their desired-heading steer sign.
- **DRS dwell/quantize**: adjust interval 4 -> 15 frames,
  max step down 0.08 -> 0.04, scale quantized to a 0.025
  grid. Constant render-size changes invalidated size-keyed
  TAA history, leaving no AA while adapting.
- **CAS soften**: sharpening amount
  ((1-scale)*1.0).clamp(0.1, 0.35), was *1.6 clamp
  (0.15, 0.65) — unsharpening an aliased upscale into
  crunch on integrated graphics.

GF65 proof owed.

## v0.21.2 — model-cache thrash fix (GF65 Hartford)

Audit after v0.21.1: daemon model cache cleared itself
past 32 models; Hartford frames carry 29 resident cell
GLBs + car/wheels/props, so every frame re-read and
re-parsed MBs of GLB on the render thread.

- Model cache: LRU evict-oldest-quarter past 256,
  cache-first lookup, mtime revalidation at most 1/sec
  per path (was stat-per-instance per frame).
- RENDER reply model stats opt-in (`modelStats: true`,
  editor inspector); games no longer receive/parse tens
  of KB of stats JSON per frame. Perf fragment gains
  modelLoads/modelCacheHits counters.
- Adaptive emergency off-rungs open at ratio > 1.5 when
  ceiling is tier 0 (was 2.5): the 40-80 ms band on
  integrated graphics shed nothing.

GF65 proof owed.
## v0.22.0 — Wave A next-gap integration (2026-12-29)

Next-gap authoring crate (~7,350 lines, 81 tests) deduped against
v0.21.0 main and integrated into production paths, in dependency
order. Dedupe verdicts: virtual_geometry already superseded
in-engine (QEM cluster DAG + cut + page cache — authoring version
not copied); BC1/BC3 codec already production in
block_compression (texture_cook reuses it, adds mip generation +
cook manifest); TAA/DRS already in temporal.rs + wgpu composite
(temporal_upscaler adds the full-frame CPU reference resolve +
WGSL compute source as oracle/port, GPU dispatch sequenced after
the v0.21.1 steering/DRS/CAS PR which owns those files); facial
viseme/expression stack already in cinematic.rs (facial_mocap
adds BVH parse/FK, blendshape solver, landmark extractor feeding
that stack); NAT/relay was FSM-only in net_prediction (net_relay
adds the real server/client transport behind it).

- **async_streaming + texture_cook first**: thread-pool job queue
  (priority/cancel/backpressure), byte-budget LRU residency with
  pinning, per-frame handoff metering; `PrefetchExecutor` in
  streaming_maturity runs predictive-prefetch cell loads
  off-thread into residency. Texture cook: mip chain (box filter,
  sRGB-linear, NPOT, tier mip-skip) + BC1/BC3 via
  block_compression + offset manifest (text round-trip);
  `cook_texture_asset`/`cook_texture_batch` (parallel batch on
  the job pool) in cook.rs. BC7/ASTC remain honest Unsupported.
- **motion_matching + retarget, facial_mocap**: weighted feature
  pose DB, exact brute-force + KD-tree search, continuity
  re-ranking, skeleton retargeting (Mixamo prefixes, rest-pose
  deltas, height-ratio root scale) on engine math3::Vec3;
  `MotionMatchingSelector` in anim_graph cooks trajectory
  features from RootMotionTracks and selects (clip, frame) per
  frame. BVH parser + FK, bounded blendshape solver, semantic
  landmark weights + smoother; cinematic Expression adapters
  layer mocap over gameplay facial state. Landmarks are
  caller-supplied — no ML detection claimed.
- **temporal_upscaler**: CPU reference resolve (Halton jitter,
  motion-vector reprojection, neighborhood/variance clamp, depth
  disocclusion rejection, reactive mask, sharpening) + WGSL
  compute port source. Not FSR, not DLSS, not neural — no vendor
  code/weights; neural stages remain compute-spend decisions.
- **net_relay**: UDP relay server/client (registration, address
  learning, forwarding, expiry, token-bucket rate limit,
  keepalive/RTT, punch + relay fallback) + in-memory transport;
  `RelayTransport` in net_prediction drives the NatSession FSM
  into RelayConnected and refuses sends before allocation.
  FLAGGED before internet exposure: no encryption/auth (session
  id is a bearer token — DTLS-equivalent + Sevyn ID identity
  required), hosting/abuse policy is a Kevon decision. Real-UDP
  loopback test stays #[ignore]d (sandbox blocks UDP sends);
  run on a normal host/GF65 before calling relay proven.
- **usdc last**: structural reader (bootstrap/TOC/tokens/strings/
  compressed ints/fields/fieldsets/paths/specs, own LZ4) wired
  into import_fidelity — .usdc now reports parsed structure with
  the blocker named instead of a blanket reject. Value-rep
  decoding + composition remain unimplemented; synthetic-fixture
  validated only, real OpenUSD-written corpus owed. No scene
  import claim.

Evidence level: code + unit tests (incl. 7 production-wiring
tests) + CI. No llvmpipe/GF65 claim for these systems yet;
frame-cost counters are heuristics until profiled on GF65.

## v0.23.0 — G0 benchmark mode (Gate G0 "Measured" path)

- **`benchmark.rs`** (core, zero-dep): deterministic
  fixed-path night-city drive (north leg, quarter-turn,
  east neon leg), per-tier run plan (tier 0/1/2 fixed with
  adaptation off + one adaptive run), warmup discard,
  frame-time capture with mean/p50/p95/p99, avg fps, 1%
  lows, stutter count and render-scale trace.
- **Results format**: benchmark-profiles schema-v1 JSON
  keyed by the full tuple (hardware fingerprint + game +
  engine + driver + OS build + backend + RAM/storage
  class + resolution + refresh); `tuple_hash` is sha256
  of the canonical tuple JSON, byte-identical to the
  benchmark-profiles validator (seed-vector test).
  Fingerprint is capability classes only — no serials.
  `signature: null`: signing is the submitter's Sevyn ID /
  device-key step; unsigned is seed-only per that spec.
- **Standalone**: `cargo run --release --features wgpu
  --example benchmark_g0 -- --width 1920 --height 1080
  --frames 600 --outdir /tmp/g0 --game-version <v>
  --driver <driver> --os-build <nightly> --refresh 60`
  writes `g0-{tier0,tier1,tier2,adaptive}.json` +
  `summary.txt` + last-frame PNGs. One GF65 run publishes
  the G0 numbers.
- **In-game**: sevyn-gamed `BENCH START tier=1 adaptive=0
  frames=600 warmup=100 game=... gameVersion=...
  refresh=60 driver=... os=...`, game drives its fixed
  path with ordinary RENDER frames, `BENCH STOP` returns
  `{summary, g0Eligible, profile}`; `BENCH STATUS` /
  STATUS `bench` field report capture progress. Frame
  time = daemon RENDER wall incl. publish, declared in
  every result (`frame_time_source`).
- **Honest label enforced in code**: software adapters
  (llvmpipe/Cpu) produce `g0_eligible=false` and a
  SOFTWARE summary line — llvmpipe numbers are relative
  cost signal, never G0 evidence. CI runs the benchmark
  on llvmpipe and asserts that label. GF65 fps itself is
  still unmeasured until the run above happens on the
  device (pin bump parent-owned); this release is the
  measurement path, not the measurement.

## v0.24.0 — graphics-quality pass

Audit-driven quality fixes across the frame graph (no new
passes, same contracts):

- **Probe GI bounce-only**: `bake_from_scene` no longer
  bakes direct irradiance into probes (fs_mesh already
  shades every direct light per fragment — the probe was
  double-counting it). Probes carry hemisphere ambient +
  one ground bounce of the direct lights, staged by
  `PROBE_BOUNCE_COEFFICIENT`. The duplicate ambient-
  specular term in fs_mesh (irradiance x fresnel, on top
  of the env/planar lobes) is removed.
- **Composite**: CAS clamp box includes the centre texel
  (bright/dark detail is no longer clamped into the
  neighbour range), interleaved-gradient-noise dither at
  +-1 LSB against 8-bit banding, aspect-correct (circular)
  vignette.
- **Normals**: cofactor (inverse-transpose) normal
  transform for model + bone matrices (non-uniform scale
  no longer skews normals), `front_facing` flip for
  double-sided materials, derivative-based specular AA
  roughness widening against sub-pixel normal sparkle.
- **TAA**: variance clipping (mean +- stddev intersected
  with the neighbourhood AABB, ported from the
  temporal_upscaler CPU reference), Karis tonemapped
  blend weights, Catmull-Rom history sampling, and a
  negative texture mip bias scaled by render_scale
  (log2(scale) - 0.5 with TAA on).
- **Shadows**: directional cascade centre texel-snapped
  in light space (no edge crawl), rotated Poisson-disk
  PCF (directional + spot), normal-offset directional
  sampling, cascade edge fade to lit, and spot shadow
  selection by importance (intensity/distance^2 to the
  camera) instead of sender list order.
- **SSR**: early-out on up-facing pixels when the planar
  pass is active (no double reflection on wet ground),
  fresnel-weighted confidence.
- **Bloom/SSAO**: Karis 13-tap downsample with
  1/(1+luminance) firefly weighting, 9-tap tent upsample;
  SSAO luminance gate (emissive/bright pixels are not
  AO-darkened) and frame-rotated kernel hash for TAA to
  average out.
- **Adaptive step-up**: UP_FACTOR 0.6 -> 0.75, UP_FRAMES
  240 -> 90, UP_COOLDOWN 180 -> 60, severity mirroring
  (ratio < 0.35 recovers multi-rung fast), and no feature
  step-up while DRS scale is still below the ceiling
  render_scale (resolution recovers first).
- **Tier 3 Ultra preset** (sender ceiling only; adaptive
  seeding still caps by adapter class): SSAO 1.0, motion
  24, planar 1.0, volumetrics 40 @ 0.75, directional
  shadow 4096, spot shadows 8 @ 1024 in a 4096 atlas,
  cluster lights 128, SSR 1.0/96 steps, TAA history 0.96.
  Mirrored in protocol parsing and ts/engine.ts.

## v0.25.0 — graphics leap

Kevon GF65 verdict on v0.24: performance good, "the games
looks like something from the 70s". Three tracks, fragment
ALU / geometry only, no new passes or textures:

- **PBR/lighting** (`src/pbr.rs` CPU mirror + WGSL):
  height-correlated Smith visibility, energy-calibrated
  Burley diffuse, multiscatter compensation (rough metal
  no longer dead black), split-sum DFG env weighting,
  Lagarde roughness-capped fresnel, horizon occlusion,
  metal-free ambient diffuse, procedural micro-detail
  (correlated albedo/roughness + derivative-bump normals,
  distance/footprint faded, paint excluded), wet diffuse
  darkening + smooth wet-streak ripples, directional fog
  inscattering.
- **Night sky + grade** (`water_sky.rs`/`postfx.rs` CPU
  references + WGSL mirrors): three-stop gradient, warm
  city-glow horizon with azimuth falloff, two star layers
  with horizon extinction, Milky-Way band, limb-darkened
  moon with maria/halo, value-noise clouds lit from below;
  halation-warm soft-capped bloom, luminance-weighted
  saturation restore, soft S-curve toe/shoulder, split
  tone, luminance-weighted grain merged with dither.
- **Car models** (`underground_models.rs`, assets
  regenerated): 11-point curved loft profiles, distinct
  coupe/hatch/sedan silhouettes + new SUV and turbine
  wheel (76 models), DRL/light signatures per style,
  panoramic roof/B-pillar/mirrors, interior neon/seat
  detail, traffic-lod1 panel gaps/creases, segmented GT
  wing. Hero tris ~10.1k (down from ~11.3k), traffic
  lod1 within 3k budget.

GF65 proof owed after pin bump: grade/sky, car detail,
perf not regressed. Sandbox screenshots are SwiftShader /
CPU-reference labeled, not GF65 evidence.

## v0.26.0 — 2013 Accord EX-L hero car

Kevon 2026-12-30: "Underground cars don't look real, design
the main car as a 2013 Honda Accord EX-L." New model set
(`car-accord.glb` + lod1/lod2, `wheel-4` EX-L alloy + LODs;
82 models total), authored to the real sedan's dimensions:
4.862 m long, 1.849 m wide (body), 1.466 m tall, 2.776 m
wheelbase, P215/55R17 tires (0.668 m OD) on 17-inch
split-spoke alloys with brake discs/calipers. 9th-gen cues:
chrome grille bar + mesh, projector headlights with LED DRL
strip, fog lamps, hood character lines, fastback-ish
greenhouse with chrome window surround, body-colour mirrors
with turn signals, chrome handles, character crease, wrap
taillights with chrome trunk bar, dual exhaust, shark-fin
antenna, sunroof, panel gaps, ivory leather interior with
dual-screen centre stack behind tinted glass, clearcoat-look
paint PBR. Generic roundel badge — no Honda logo/trademark.
Tris: hero 11,208 / lod1 2,496 / lod2 1,098; wheel
4,348 / 1,492 / 504. GF65 proof owed after pin bump (look,
perf, wheel fitment at the real track).

## v0.26.1 — wheel annulus fix (no more black discs)

Every wheel (wheel-0..4, all LODs) read as an opaque black
disc: tire/rim/brake were capped cylinders, and the sidewall
cap fan sat in front of the spokes (rim-barrel cap in front
of the brake). New `annulus_x` builder primitive — outer +
inner barrel and annular side faces, centre open — now
builds tire, rim barrel/lip, brake disc, tread grooves,
sidewall shoulder rings, turbine ring and the dish ring
(dish windows are real gaps between broad spokes). Spokes,
machined face plates and brake discs are visible again.
Regression test `wheels_are_annuli_not_black_discs` asserts
no sidewall/barrel/brake vertex near the axis and spoke-face
geometry present on every wheel LOD. GLBs regenerated.
GF65 proof owed after pin bump + Underground publish.

## v0.27.0 — Underground visual overhaul (engine half)

Night-city look pass (Kevon: graphics don't come close to NFS
Underground). Black crush: composite S-curve 0.35 -> 0.15,
vignette 0.34 -> 0.22, SSAO strength 0.9 -> 0.55 with a tighter
luminance gate. Signage emissive raised above the 1.25 bloom
threshold (sign 3.2, billboard 2.6, facade windows 1.6,
storefront sign 3.0) and the neon slot now multiplies its
material emissive factor (was ignored; glow cone renormalised
so it does not blow out). Wet road: asphalt albedo lifted,
wet-streak gain 1.9 -> 2.8 with wider elongated falloff, neon
env horizon band up, puddle threshold 0.62 -> 0.55, paint
markings narrowed to 3 px / dimmer / more worn. Paint:
clearcoat roughness default 0.07 -> 0.04, Accord metallic
0.55 -> 0.75, paint MR roughness/metal range lowered/raised,
glass roughness down. Signage density: 10 sign variants
(original generic names), city sign probability 0.34 -> 0.60
plus a second wall sign (`sign2`/`signWall2`, optional in TS;
RNG stream changes vs v0.26 — TS mirror updated identically),
facade lit ratios up. Volumetric/planar/legacy uniform light
arrays 8 -> 12 points/spots (spot shadows stay 8; senders
order hero-first). `render_underground` rig updated to the new
sender values. GLBs NOT regenerated in this change — parent
stages them after the merge decision; GF65 proof owed.

## v0.28.0 — Underground 8-wave overhaul (2026-12-30)

Integration of eight parallel waves on top of v0.27.0:

- Terrain/I-84: vehicle slope gravity, crest launch, deck-edge
  airborne fall (TS + Rust mirror).
- Collision: exact footprint polygon collision
  (`collideVehiclePolygons`/`polygonDistance`), two-circle
  car-vs-car footprints.
- Business signs: sign font punctuation, multi-line sign
  textures, `business_sign_glb` / `highway_guide_sign_glb`
  (real OSM names as plain text, no logos/trade dress).
- Audio: synthesized 4-cylinder engine voice (8 RPM bands x
  load/coast, audible on laptop speakers), city-ambience bed,
  doppler pass-by, softened skid/crash/chimes.
- Graphics: window emissive below bloom blow-out, smooth env
  probe + probe-GI-tinted specular, facade grime/normal detail,
  road gravel fix.
- Ray tracing: experimental wgpu ray-query path
  (`raytrace.rs`/`raytrace_gpu.rs`), default **off**, raster
  fallback with named reasons; GF65 (GTX 1660 Ti, no RT cores)
  selects raster. **RT is built + structurally tested, unproven
  until RTX hardware**; no frame-graph wiring yet.
- Engine gates G0-G14 remain unpassed (GF65 fps never measured).
