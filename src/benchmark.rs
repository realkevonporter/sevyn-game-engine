//! G0 benchmark mode: fixed-path frame capture, per-tier
//! statistics, and publishable results in the Sevyn
//! Benchmark Profiles schema-v1 shape (ROADMAP Step 1 /
//! Gate G0 "Measured", §10.1 profile identity).
//!
//! What this module is: the pure logic every host shares —
//! the deterministic camera path, warmup/capture bookkeeping,
//! frame-time statistics (mean/p50/p95/p99, 1% lows, stutter
//! count, render-scale trace), the profile tuple
//! (hardware + game + engine + driver + OS + backend + RAM
//! class + storage class + resolution + refresh), its
//! canonical-JSON `tuple_hash`, and the schema-v1 profile
//! JSON emitter. The wgpu example (`benchmark_g0`) and the
//! sevyn-gamed `BENCH` verb feed it real frame times; this
//! module never invents a number.
//!
//! Honest labels, enforced in code:
//! - A software adapter (llvmpipe/Cpu) produces a result
//!   whose `g0_eligible()` is false and whose summary says
//!   SOFTWARE in plain text. llvmpipe numbers are relative
//!   cost signal, never G0 evidence (gate discipline,
//!   ROADMAP §4).
//! - The hardware fingerprint is a hash of capability
//!   classes (adapter name + device type + backend). No
//!   serials, no usernames, no unique device IDs — identical
//!   machines produce the identical fingerprint, which is
//!   what makes sharing work.
//! - `signature` is emitted as null with provenance
//!   `measured`: signing is the submitter's Sevyn ID /
//!   device key step (benchmark-profiles CONTRIBUTING), not
//!   something the engine can forge on the player's behalf.
//!   Unsigned = seed-only until signed, per that spec.
//! - Frame time here is whatever the host measured and
//!   declared in `frame_time_source` (CPU submit + readback
//!   wait on the SHM path, GPU timestamp where available).
//!   The source string travels with the numbers so a reader
//!   never has to guess what was timed.

use crate::sha256::sha256_hex;

/// Benchmark scene identity (provenance.benchmark_scene).
/// Bump the version when the path/scene changes materially;
/// results across versions are not comparable.
pub const BENCH_SCENE_ID: &str = "sevyn-underground-night-city";
pub const BENCH_SCENE_VERSION: &str = "1";

/// One point on the fixed benchmark path. The path drives
/// north through the Hartford night city at vehicle speed,
/// then turns east through the neon district — the heaviest
/// lighting in Underground — so a run exercises clustered
/// lights, shadows, planar/SSR reflections and streaming
/// density the same way on every machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchPose {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    /// Player-car position (headlights + shadow center ride
    /// with it, as in game).
    pub car: [f32; 3],
    pub car_heading: f32,
}

/// Deterministic pose for frame `frame` of `total` capture
/// frames (warmup frames use the same path, offset by the
/// caller). Pure function of (frame, total): identical on
/// every machine, which is the point of a benchmark.
pub fn bench_pose(frame: u32, total: u32) -> BenchPose {
    let t = if total <= 1 {
        0.0
    } else {
        frame as f32 / (total - 1) as f32
    };
    // City grid: road_line(i) = -266 + i*76 (city.rs). Start
    // south of the center driving north (-Z) along x=38,
    // then curve east (+X) along z=-38. Two straight legs
    // with a smooth quarter-turn between t=0.45..0.55.
    let (x, z, fwd) = if t < 0.45 {
        let u = t / 0.45;
        (38.0, 150.0 - u * 168.0, [0.0f32, -1.0f32])
    } else if t > 0.55 {
        let u = (t - 0.55) / 0.45;
        (58.0 + u * 152.0, -38.0, [1.0f32, 0.0f32])
    } else {
        // Quarter circle, radius 20, center (58, -18):
        // enters at (38,-18) heading north, exits at
        // (58,-38) heading east; tangent is the forward.
        let u = (t - 0.45) / 0.10;
        let a = std::f32::consts::PI + u * std::f32::consts::FRAC_PI_2;
        (
            58.0 + 20.0 * a.cos(),
            -18.0 + 20.0 * a.sin(),
            [-a.sin(), a.cos()],
        )
    };
    let heading = fwd[0].atan2(fwd[1]);
    // Chase camera behind/above the car, looking ahead —
    // same framing class as gameplay, not a beauty shot.
    // Forward on the ground plane for heading convention
    // (vehicle.rs: forward = (sin, cos) in XZ, heading PI =
    // -Z). Camera sits opposite forward.
    BenchPose {
        eye: [x - fwd[0] * 11.0, 4.2, z - fwd[1] * 11.0],
        target: [x + fwd[0] * 30.0, 2.2, z + fwd[1] * 30.0],
        car: [x, 0.42, z],
        car_heading: heading,
    }
}

/// Per-tier run plan. G0 publishes fps per tier: fixed
/// tiers 0/1/2 with adaptation OFF (the tier is the
/// variable being measured), plus one adaptive run (tier-2
/// ceiling, adaptive+DRS on, target = refresh) which is
/// what a player actually experiences.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BenchRun {
    pub tier: u8,
    pub adaptive: bool,
    pub warmup_frames: u32,
    pub capture_frames: u32,
}

pub fn g0_run_plan(capture_frames: u32) -> [BenchRun; 4] {
    let warmup = (capture_frames / 6).max(30);
    [
        BenchRun {
            tier: 0,
            adaptive: false,
            warmup_frames: warmup,
            capture_frames,
        },
        BenchRun {
            tier: 1,
            adaptive: false,
            warmup_frames: warmup,
            capture_frames,
        },
        BenchRun {
            tier: 2,
            adaptive: false,
            warmup_frames: warmup,
            capture_frames,
        },
        BenchRun {
            tier: 2,
            adaptive: true,
            warmup_frames: warmup,
            capture_frames,
        },
    ]
}

impl BenchRun {
    pub fn label(&self) -> String {
        if self.adaptive {
            "adaptive".to_string()
        } else {
            format!("tier{}", self.tier)
        }
    }
}

/// Frame-time statistics over a capture. Percentiles are
/// nearest-rank on sorted samples; 1% low fps is the mean
/// fps of the slowest 1% of frames (the number players
/// feel as stutter), not 1000/p99.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameStats {
    pub samples: usize,
    pub mean_ms: f32,
    pub p50_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub min_ms: f32,
    pub max_ms: f32,
    pub avg_fps: f32,
    pub low_1pct_fps: f32,
    /// Frames slower than 2x the median (visible hitch).
    pub stutter_frames: usize,
    pub render_scale_floor: f32,
    pub render_scale_typical: f32,
    pub render_scale_ceiling: f32,
}

fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((q * sorted.len() as f32).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1]
}

pub fn frame_stats(frame_ms: &[f32], render_scales: &[f32]) -> Option<FrameStats> {
    let mut sorted: Vec<f32> = frame_ms.iter().copied().filter(|v| *v > 0.0).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let mean = sorted.iter().sum::<f32>() / n as f32;
    let p50 = percentile(&sorted, 0.50);
    let slow_n = ((n as f32 * 0.01).ceil() as usize).max(1);
    let slow_mean = sorted[n - slow_n..].iter().sum::<f32>() / slow_n as f32;
    let mut scales: Vec<f32> = render_scales.iter().copied().filter(|v| *v > 0.0).collect();
    if scales.is_empty() {
        scales.push(1.0);
    }
    scales.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(FrameStats {
        samples: n,
        mean_ms: mean,
        p50_ms: p50,
        p95_ms: percentile(&sorted, 0.95),
        p99_ms: percentile(&sorted, 0.99),
        min_ms: sorted[0],
        max_ms: sorted[n - 1],
        avg_fps: if mean > 0.0 { 1000.0 / mean } else { 0.0 },
        low_1pct_fps: if slow_mean > 0.0 {
            1000.0 / slow_mean
        } else {
            0.0
        },
        stutter_frames: sorted.iter().filter(|v| **v > 2.0 * p50).count(),
        render_scale_floor: scales[0],
        render_scale_typical: percentile(&scales, 0.50),
        render_scale_ceiling: scales[scales.len() - 1],
    })
}

/// Capture bookkeeping for one run: warmup frames are
/// counted and discarded (shader compile / cache fill is
/// not steady-state fps), capture frames are recorded with
/// their render scale.
#[derive(Clone, Debug)]
pub struct BenchCapture {
    pub run: BenchRun,
    warmup_seen: u32,
    pub frame_ms: Vec<f32>,
    pub render_scales: Vec<f32>,
}

impl BenchCapture {
    pub fn new(run: BenchRun) -> Self {
        BenchCapture {
            run,
            warmup_seen: 0,
            frame_ms: Vec::new(),
            render_scales: Vec::new(),
        }
    }
    /// Feed one rendered frame. Returns true when the
    /// capture is complete.
    pub fn push(&mut self, frame_ms: f32, render_scale: f32) -> bool {
        if self.warmup_seen < self.run.warmup_frames {
            self.warmup_seen += 1;
            return false;
        }
        if (self.frame_ms.len() as u32) < self.run.capture_frames {
            self.frame_ms.push(frame_ms);
            self.render_scales.push(render_scale);
        }
        self.done()
    }
    pub fn done(&self) -> bool {
        self.frame_ms.len() as u32 >= self.run.capture_frames
    }
    pub fn stats(&self) -> Option<FrameStats> {
        frame_stats(&self.frame_ms, &self.render_scales)
    }
}

/// The full profile identity tuple (schema v1). Any
/// component change is a different profile.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchTuple {
    pub hardware_fingerprint: String,
    pub game_id: String,
    pub game_version: String,
    pub engine_version: String,
    pub driver_version: String,
    pub os_build: String,
    pub gpu_api_backend: String,
    pub ram_class: String,
    pub storage_class: String,
    pub resolution: (u32, u32),
    pub refresh_hz: f32,
}

/// Fingerprint from capability classes only: adapter name +
/// device type + backend. No serials/IDs.
pub fn hardware_fingerprint(adapter_name: &str, device_type: &str, backend: &str) -> String {
    format!(
        "sha256:{}",
        sha256_hex(format!("{adapter_name}|{device_type}|{backend}").as_bytes())
    )
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Python `json.dumps(..., sort_keys=True,
/// separators=(",", ":"))` float formatting for the values
/// this schema carries: integral floats print as `60.0`.
fn json_f32(v: f32) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{v:.1}")
    } else {
        let s = format!("{v}");
        s
    }
}

impl BenchTuple {
    /// Canonical JSON of the tuple, byte-identical to the
    /// benchmark-profiles validator's canonicalization
    /// (sorted keys, no spaces). tuple_hash is sha256 of
    /// exactly these bytes.
    pub fn canonical_json(&self) -> String {
        format!(
            "{{\"driver_version\":\"{}\",\"engine_version\":\"{}\",\"game_id\":\"{}\",\"game_version\":\"{}\",\"gpu_api_backend\":\"{}\",\"hardware_fingerprint\":\"{}\",\"os_build\":\"{}\",\"ram_class\":\"{}\",\"refresh_rate_hz\":{},\"resolution\":{{\"height\":{},\"width\":{}}},\"storage_class\":\"{}\"}}",
            json_escape(&self.driver_version),
            json_escape(&self.engine_version),
            json_escape(&self.game_id),
            json_escape(&self.game_version),
            json_escape(&self.gpu_api_backend),
            json_escape(&self.hardware_fingerprint),
            json_escape(&self.os_build),
            json_escape(&self.ram_class),
            json_f32(self.refresh_hz),
            self.resolution.1,
            self.resolution.0,
            json_escape(&self.storage_class),
        )
    }
    pub fn tuple_hash(&self) -> String {
        sha256_hex(self.canonical_json().as_bytes())
    }
}

/// One completed run, ready to publish.
#[derive(Clone, Debug)]
pub struct BenchResult {
    pub tuple: BenchTuple,
    pub run: BenchRun,
    pub stats: FrameStats,
    /// Per-system EMA costs at end of capture (ms), host
    /// measured: e.g. cpu_submit / shadow / scene / post.
    pub per_system_ms: Vec<(String, f32)>,
    pub target_fps: f32,
    /// Schema tier name (potato/integrated/handheld/
    /// gf65_class/high/ultra) — the device class, not the
    /// quality tier; quality tier rides in knobs.
    pub device_tier: String,
    pub display_class: String,
    pub software: bool,
    pub adapter_name: String,
    pub device_type: String,
    /// What was actually timed, declared with the numbers.
    pub frame_time_source: String,
    pub measured_at: String,
    pub draw_calls: u32,
    pub triangles: u64,
}

impl BenchResult {
    /// G0 evidence requires real hardware. Software results
    /// are labeled and never gate evidence.
    pub fn g0_eligible(&self) -> bool {
        !self.software && self.stats.samples >= 60
    }

    pub fn summary_line(&self) -> String {
        format!(
            "{} {} {}x{}@{}Hz adapter=\"{}\" ({}{}) avg={:.1}fps p50={:.2}ms p95={:.2}ms p99={:.2}ms 1%low={:.1}fps stutter={}/{} scale={:.2}/{:.2}/{:.2} draws={} tris={} g0_eligible={}",
            BENCH_SCENE_ID,
            self.run.label(),
            self.tuple.resolution.0,
            self.tuple.resolution.1,
            json_f32(self.tuple.refresh_hz),
            self.adapter_name,
            self.device_type,
            if self.software { ", SOFTWARE - not G0 evidence" } else { "" },
            self.stats.avg_fps,
            self.stats.p50_ms,
            self.stats.p95_ms,
            self.stats.p99_ms,
            self.stats.low_1pct_fps,
            self.stats.stutter_frames,
            self.stats.samples,
            self.stats.render_scale_floor,
            self.stats.render_scale_typical,
            self.stats.render_scale_ceiling,
            self.draw_calls,
            self.triangles,
            self.g0_eligible(),
        )
    }

    /// Schema-v1 profile JSON (benchmark-profiles). Keys
    /// sorted, matching the validator's canonical form.
    /// `signature: null` — signing is the submitter's step.
    pub fn profile_json(&self) -> String {
        let mut costs = String::new();
        let mut sorted_costs = self.per_system_ms.clone();
        sorted_costs.sort_by(|a, b| a.0.cmp(&b.0));
        for (i, (k, v)) in sorted_costs.iter().enumerate() {
            if i > 0 {
                costs.push(',');
            }
            costs.push_str(&format!("\"{}\":{}", json_escape(k), json_f32(round4(*v))));
        }
        if costs.is_empty() {
            costs = format!("\"frame\":{}", json_f32(round4(self.stats.mean_ms)));
        }
        format!(
            "{{\"confidence\":{},\"display\":{{\"display_class\":\"{}\",\"hdr\":false,\"vrr\":false}},\"knobs\":{{\"adaptive\":{},\"avg_fps\":{},\"draw_calls\":{},\"frame_time_source\":\"{}\",\"g0_eligible\":{},\"low_1pct_fps\":{},\"quality_tier\":{},\"software\":{},\"stutter_frames\":{},\"triangles\":{}}},\"measurements\":{{\"frame_time_ms\":{{\"p50\":{},\"p95\":{},\"p99\":{}}},\"measured_at\":\"{}\",\"per_system_costs_ms\":{{{}}},\"render_scale\":{{\"ceiling\":{},\"floor\":{},\"typical\":{}}},\"sample_count\":{}}},\"power_variant\":\"unknown\",\"provenance\":{{\"benchmark_scene\":{{\"id\":\"{}\",\"version\":\"{}\"}},\"kind\":\"measured\"}},\"schema_version\":1,\"signature\":null,\"target_fps\":{},\"tier\":\"{}\",\"tuple\":{},\"tuple_hash\":\"{}\"}}",
            if self.software { "0.3" } else { "0.8" },
            json_escape(&self.display_class),
            self.run.adaptive,
            json_f32(round4(self.stats.avg_fps)),
            self.draw_calls,
            json_escape(&self.frame_time_source),
            self.g0_eligible(),
            json_f32(round4(self.stats.low_1pct_fps)),
            self.run.tier,
            self.software,
            self.stats.stutter_frames,
            self.triangles,
            json_f32(round4(self.stats.p50_ms)),
            json_f32(round4(self.stats.p95_ms)),
            json_f32(round4(self.stats.p99_ms)),
            json_escape(&self.measured_at),
            costs,
            json_f32(round4(self.stats.render_scale_ceiling)),
            json_f32(round4(self.stats.render_scale_floor)),
            json_f32(round4(self.stats.render_scale_typical)),
            self.stats.samples,
            BENCH_SCENE_ID,
            BENCH_SCENE_VERSION,
            json_f32(self.target_fps),
            json_escape(&self.device_tier),
            self.tuple.canonical_json(),
            self.tuple.tuple_hash(),
        )
    }
}

fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}

/// Device-class tier name from adapter type + measured
/// cost, for the schema `tier` field. Honest classes only:
/// a discrete GPU that measures slow is not renamed
/// "ultra"; the numbers ride along regardless.
pub fn device_tier_name(device_type: &str, software: bool, avg_fps_at_tier1: f32) -> &'static str {
    if software {
        "potato"
    } else if device_type == "IntegratedGpu" {
        "integrated"
    } else if avg_fps_at_tier1 >= 55.0 {
        "gf65_class"
    } else {
        "integrated"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_is_deterministic_and_moves() {
        let a = bench_pose(0, 600);
        let b = bench_pose(0, 600);
        assert_eq!(a, b);
        let mid = bench_pose(300, 600);
        let end = bench_pose(599, 600);
        assert!(a.car[2] > 100.0, "starts south: {:?}", a.car);
        assert!(end.car[0] > 150.0, "ends east: {:?}", end.car);
        assert!(mid.car[0] >= 38.0 && mid.car[2] <= 0.0);
        // No teleports: consecutive poses stay close.
        let mut prev = bench_pose(0, 600);
        for f in 1..600 {
            let p = bench_pose(f, 600);
            let d = ((p.car[0] - prev.car[0]).powi(2) + (p.car[2] - prev.car[2]).powi(2)).sqrt();
            assert!(d < 2.0, "frame {f} jump {d}");
            prev = p;
        }
    }

    #[test]
    fn stats_percentiles_and_lows() {
        // 100 frames: 99 at 10ms, 1 at 100ms.
        let mut frames = vec![10.0f32; 99];
        frames.push(100.0);
        let s = frame_stats(&frames, &[1.0; 100]).unwrap();
        assert_eq!(s.samples, 100);
        assert!((s.p50_ms - 10.0).abs() < 0.01);
        assert!((s.p99_ms - 10.0).abs() < 0.01);
        assert!((s.max_ms - 100.0).abs() < 0.01);
        assert_eq!(s.stutter_frames, 1);
        // 1% low = slowest 1 frame = 100ms -> 10fps.
        assert!((s.low_1pct_fps - 10.0).abs() < 0.1);
        assert!(s.avg_fps > 90.0 && s.avg_fps < 100.0);
        assert!(frame_stats(&[], &[]).is_none());
    }

    #[test]
    fn capture_discards_warmup() {
        let run = BenchRun {
            tier: 1,
            adaptive: false,
            warmup_frames: 3,
            capture_frames: 2,
        };
        let mut c = BenchCapture::new(run);
        assert!(!c.push(999.0, 1.0));
        assert!(!c.push(999.0, 1.0));
        assert!(!c.push(999.0, 1.0));
        assert!(!c.push(16.0, 0.9));
        assert!(c.push(17.0, 0.8));
        let s = c.stats().unwrap();
        assert_eq!(s.samples, 2);
        assert!((s.render_scale_floor - 0.8).abs() < 0.001);
    }

    #[test]
    fn tuple_hash_matches_benchmark_profiles_seed_vector() {
        // Seed profile ci-seed-2026 (2560x1440) from
        // sevyn-benchmark-profiles: tuple_hash must reproduce
        // byte-for-byte or published results won't validate.
        let tuple = BenchTuple {
            hardware_fingerprint:
                "sha256:f8d163dafad4454858485ebd9f41f549dcd3f85ca97315687a61530336435239".into(),
            game_id: "sevyn-engine-calibration".into(),
            game_version: "1.0.0".into(),
            engine_version: "0.12.0".into(),
            driver_version: "llvmpipe-ci (software raster, no GPU measured)".into(),
            os_build: "Linux CI sandbox".into(),
            gpu_api_backend: "opengl".into(),
            ram_class: "unknown-ci".into(),
            storage_class: "unknown".into(),
            resolution: (2560, 1440),
            refresh_hz: 60.0,
        };
        assert_eq!(
            tuple.tuple_hash(),
            "08f1454b0d4acc7a4589931799901817804323fbfa74541c971695736e1e8008"
        );
    }

    #[test]
    fn software_result_is_never_g0_eligible() {
        let stats = frame_stats(&vec![16.0; 120], &vec![1.0; 120]).unwrap();
        let mk = |software: bool| BenchResult {
            tuple: BenchTuple {
                hardware_fingerprint: hardware_fingerprint("llvmpipe", "Cpu", "Gl"),
                game_id: "sevyn-underground".into(),
                game_version: "1.11.4".into(),
                engine_version: "0.23.0".into(),
                driver_version: "unknown".into(),
                os_build: "SevynOS".into(),
                gpu_api_backend: "vulkan".into(),
                ram_class: "unknown".into(),
                storage_class: "unknown".into(),
                resolution: (1920, 1080),
                refresh_hz: 60.0,
            },
            run: BenchRun {
                tier: 1,
                adaptive: false,
                warmup_frames: 30,
                capture_frames: 120,
            },
            stats,
            per_system_ms: vec![("scene".into(), 9.0), ("post".into(), 3.0)],
            target_fps: 60.0,
            device_tier: "potato".into(),
            display_class: "internal".into(),
            software,
            adapter_name: "llvmpipe".into(),
            device_type: "Cpu".into(),
            frame_time_source: "cpu_submit+readback".into(),
            measured_at: "2026-12-29T00:00:00Z".into(),
            draw_calls: 100,
            triangles: 1000,
        };
        assert!(!mk(true).g0_eligible());
        assert!(mk(false).g0_eligible());
        let json = mk(true).profile_json();
        assert!(json.contains("\"kind\":\"measured\""));
        assert!(json.contains("\"g0_eligible\":false"));
        assert!(json.contains("\"signature\":null"));
        assert!(mk(true).summary_line().contains("SOFTWARE"));
    }

    #[test]
    fn run_plan_covers_tiers_plus_adaptive() {
        let plan = g0_run_plan(600);
        assert_eq!(plan.len(), 4);
        assert_eq!(plan[0].tier, 0);
        assert_eq!(plan[2].tier, 2);
        assert!(plan[3].adaptive);
        assert!(plan.iter().all(|r| r.warmup_frames >= 30));
    }
}
