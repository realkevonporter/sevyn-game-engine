# License replacements — production integration (Wave B, 2026-12-29)

Principle (Kevon, locked 2026-12-26): anything that needs a license
gets an open-source replacement, made measurably better on named
axes, trailing axis stated honestly. Standalone crates live under
`realkevonporter/sevyn-*`; this file records where each one is on
the engine production path (standalone ≠ integrated).

| Replacement | Engine call path | Better axis (measurable) | Trailing axis |
|---|---|---|---|
| sevyn-license-scanner `c81ad91bdf` | CI `license-scan` job, pinned checkout, scans this tree | Non-open dep/blob fails build; $0 vs per-title audit | Scanner coverage (manifests/provenance, not full SBOM diffing) |
| sevyn-fbx-import `aacba6c360` | `import_fidelity` + `cook` validates `.fbx/.usda/.usd`, fidelity report in manifest | No Autodesk EULA; declared loss, deterministic | Export, exotic FBX edge cases; binary USDC unsupported (loud) |
| sevyn-audio `d139a72bb0` | `spatial_audio` runtime + `audio_authoring` (HRTF grid, rooms→reverb zones, occlusion bands) | $0 vs FMOD $18k / Wwise ~$76k per title; text authoring | Designer tooling; HRTF grid synthetic until measured CSV loads |
| sevyn-vegetation `f6a853bb72` | `vegetation` scatter/wind/LOD + `vegetation_gen` L-system trees seated on `terrain` | $0, redistributable open trees, deterministic seeds | Species-library breadth, artist tooling |
| sevyn-codecs `9f7147c803` | `media_codecs` + `cook` validates `.opus/.ogg/.ivf/.av1` (Ogg CRC, OpusHead, IVF walk) | $0/unit vs Bink/patent pools; AV1 ~30% smaller than HEVC | No in-engine AV1/Opus decoder yet (dav1d/libopus next); SW decode cost |
| sevyn-physics-animation `3396fb01cc` | `cloth` (XPBD+tearing+hair), `ragdoll`, `destruction`, `cinematic` visemes | $0 vs Havok $50k/product; deterministic | Solver large-stack maturity, lip-sync quality |
| sevyn-upscaler `c2068bdf9c` | `upscaler` CPU temporal accumulator behind `temporal::Upscaler`; PSNR benchmark vs bilinear in tests | Any GPU incl. GF65-class (DLSS/XeSS exclude it), open, deterministic | Raw quality vs DLSS transformer; neural weights = spend decision, not claimed |
| sevyn-anticheat `dc61ab0389` | `anticheat` server validation + hash-chained replay from `net_prediction` inputs; matchmaking/tokens in `anticheat::online` | Zero Ring-0, no DRM, replay-evidence appeals | Cheat-intelligence network effect; DMA/AI-aimbot arms race (operations) |
| sevyn-open-console `a6075fa659` | `console_profile` profiles/QA/save/economics → `engine_budget` for adaptive runtime | $0 devkit, no approval/NDA/cert gate, patch in minutes | Installed base ~zero vs licensed consoles (decade-scale) |

Gate impact: G7 (online) gains replay-verified matches; G10
(open rendering) gains the upscaler foundation + benchmark, neural
proof still owed; G12 (interchange) gains cook-path FBX/USD;
G13 (open console) gains profile→budget wiring, TV-profile device
proof still owed. None of these gates is claimed passed by this
integration alone.
