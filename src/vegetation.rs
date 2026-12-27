//! Vegetation (track A): deterministic instanced foliage
//! placement with density/slope/height rules and exclusion
//! zones, wind sway math, distance LOD/culling with stable
//! tier thinning, and GPU instance packing. Adapted from the
//! audio-world draft crate (tested logic), ported to
//! `crate::math3` + `crate::terrain::Heightmap`, extended
//! with tier-scaled quality knobs and frame-cost counters.
//! Determinism is the point: same seed + params + terrain =
//! identical placement on every machine (cook-time and
//! runtime scatter agree; tier thinning survivors are a
//! superset of lower tiers, so adaptation never shimmers).

use crate::math3::{clamp, clamp01, smoothstep, Vec3};
use crate::terrain::Heightmap;

// ------------------------------------------------- deterministic rng / hash

/// Deterministic SplitMix64 RNG — same seed, same scatter on
/// every machine. Not cryptographic. (Local to this module:
/// `crate::math3` carries no RNG and the engine LCG in lib.rs
/// is the Runner sim's; scatter needs 64-bit seeds.)
#[derive(Clone, Debug)]
pub struct ScatterRng {
    state: u64,
}

impl ScatterRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
    pub fn range_usize(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}

/// Stable 0..1 hash of integer cell coordinates + seed, for
/// density thinning that must not change when neighbouring
/// cells are added/removed.
pub fn hash01(x: i64, z: i64, seed: u64) -> f32 {
    let mut h = seed ^ (x as u64).wrapping_mul(0xA24B_AED4_963E_E407);
    h ^= (z as u64).wrapping_mul(0x9FB2_1C65_1E98_DF25);
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 32;
    (h >> 40) as f32 / (1u64 << 24) as f32
}

// ------------------------------------------------------- quality + counters

/// Adaptive quality knobs for vegetation, tier-scaled to
/// match `RenderQuality::for_tier` (0 low, 1 default, 2 high).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VegetationQuality {
    pub tier: u8,
    /// Fraction of scattered instances kept (stable hash
    /// thinning; survivors superset lower tiers).
    pub density_factor: f32,
    /// Full-mesh distance for foliage LOD.
    pub full_distance_m: f32,
    /// Billboard/cull distance.
    pub billboard_distance_m: f32,
    /// Fade band before cull distance.
    pub fade_band_m: f32,
    /// Hard cap on instances per scatter call (0 = uncapped).
    pub max_instances: usize,
    /// Wind flutter (high-frequency term) enabled.
    pub flutter_enabled: bool,
}

impl VegetationQuality {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => Self {
                tier: 0,
                density_factor: 0.35,
                full_distance_m: 35.0,
                billboard_distance_m: 120.0,
                fade_band_m: 20.0,
                max_instances: 20_000,
                flutter_enabled: false,
            },
            1 => Self {
                tier: 1,
                density_factor: 0.65,
                full_distance_m: 60.0,
                billboard_distance_m: 220.0,
                fade_band_m: 30.0,
                max_instances: 60_000,
                flutter_enabled: true,
            },
            _ => Self {
                tier: 2,
                density_factor: 1.0,
                full_distance_m: 100.0,
                billboard_distance_m: 350.0,
                fade_band_m: 45.0,
                max_instances: 150_000,
                flutter_enabled: true,
            },
        }
    }

    pub fn lod_config(&self) -> FoliageLodConfig {
        FoliageLodConfig {
            full_distance: self.full_distance_m,
            billboard_distance: self.billboard_distance_m,
            fade_band: self.fade_band_m,
        }
    }
}

impl Default for VegetationQuality {
    fn default() -> Self {
        Self::for_tier(1)
    }
}

/// Frame-cost instrumentation for vegetation. Cumulative
/// until `reset_frame`; snapshot into stats/STATUS per frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VegetationCounters {
    pub scatter_candidates: u64,
    pub scatter_accepted: u64,
    pub rejected_mask: u64,
    pub rejected_slope: u64,
    pub rejected_height: u64,
    pub rejected_exclusion: u64,
    pub cull_tested: u64,
    pub cull_full: u64,
    pub cull_billboard: u64,
    pub cull_culled: u64,
    pub density_thinned: u64,
    pub wind_evals: u64,
}

impl VegetationCounters {
    pub fn reset_frame(&mut self) {
        *self = Self::default();
    }
    /// Relative CPU-cost proxy (not milliseconds). Slope
    /// rejection is the expensive scatter path (normal eval).
    pub fn estimated_cost_units(&self) -> u64 {
        self.scatter_candidates * 3
            + self.rejected_slope * 4
            + self.cull_tested
            + self.wind_evals * 2
    }
    /// Instances that will draw this frame.
    pub fn drawn_instances(&self) -> u64 {
        self.cull_full + self.cull_billboard
    }
}

// ------------------------------------------------------------------ scatter

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoliageInstance {
    pub position: Vec3,
    pub rotation_y: f32,
    pub scale: f32,
    /// Species/mesh variant index chosen at scatter time.
    pub variant: u32,
    /// Per-instance phase so wind doesn't move the whole
    /// field in lockstep.
    pub phase: f32,
}

/// Circular no-grow zone (roads, buildings, spawn pads).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExclusionZone {
    pub centre_x: f32,
    pub centre_z: f32,
    pub radius_m: f32,
}

impl ExclusionZone {
    pub fn contains(&self, x: f32, z: f32) -> bool {
        let dx = x - self.centre_x;
        let dz = z - self.centre_z;
        dx * dx + dz * dz <= self.radius_m * self.radius_m
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScatterParams {
    /// Target instances per square metre before masking.
    pub density_per_m2: f32,
    pub seed: u64,
    pub min_scale: f32,
    pub max_scale: f32,
    pub variant_count: u32,
    /// Reject placement outside this slope band (radians).
    /// `min_slope_rad` > 0 suits rock-clinging species.
    pub min_slope_rad: f32,
    pub max_slope_rad: f32,
    /// Reject placement outside this height band (metres).
    pub min_height: f32,
    pub max_height: f32,
    /// Jitter as a fraction of the grid cell (0 = strict
    /// grid, 1 = full jitter). Jittered grid is the standard
    /// cheap approximation to blue-noise placement.
    pub jitter: f32,
    /// No-grow circles (roads/buildings).
    pub exclusion_zones: Vec<ExclusionZone>,
    /// Hard cap on accepted instances (0 = uncapped). The cap
    /// truncates in deterministic scan order.
    pub max_instances: usize,
}

impl Default for ScatterParams {
    fn default() -> Self {
        Self {
            density_per_m2: 0.5,
            seed: 1,
            min_scale: 0.8,
            max_scale: 1.3,
            variant_count: 4,
            min_slope_rad: 0.0,
            max_slope_rad: 0.7,
            min_height: -5.0,
            max_height: 500.0,
            jitter: 0.85,
            exclusion_zones: Vec::new(),
            max_instances: 0,
        }
    }
}

/// Density mask sampled in world space: a grid of 0..1
/// multipliers (painted in the editor, or derived from splat
/// weights — grass grows on grass).
#[derive(Clone, Debug, PartialEq)]
pub struct DensityMask {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
    pub world_size_x: f32,
    pub world_size_z: f32,
    pub origin_x: f32,
    pub origin_z: f32,
}

impl DensityMask {
    pub fn uniform(value: f32) -> Self {
        Self {
            width: 1,
            height: 1,
            values: vec![value],
            world_size_x: 1.0,
            world_size_z: 1.0,
            origin_x: 0.0,
            origin_z: 0.0,
        }
    }
    pub fn sample_world(&self, x: f32, z: f32) -> f32 {
        if self.width == 1 && self.height == 1 {
            return clamp01(self.values[0]);
        }
        let u = clamp01((x - self.origin_x) / self.world_size_x);
        let v = clamp01((z - self.origin_z) / self.world_size_z);
        let fx = u * (self.width - 1) as f32;
        let fz = v * (self.height - 1) as f32;
        let x0 = (fx.floor() as usize).min(self.width - 1);
        let z0 = (fz.floor() as usize).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let z1 = (z0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let a = self.values[z0 * self.width + x0];
        let b = self.values[z0 * self.width + x1];
        let c = self.values[z1 * self.width + x0];
        let d = self.values[z1 * self.width + x1];
        clamp01((a * (1.0 - tx) + b * tx) * (1.0 - tz) + (c * (1.0 - tx) + d * tx) * tz)
    }
}

/// Deterministic seeded scatter over a world-space rectangle,
/// seated on the terrain, with instrumentation. Same seed +
/// params + terrain = identical placement on every machine.
#[allow(clippy::too_many_arguments)]
pub fn scatter_counted(
    terrain: &Heightmap,
    mask: &DensityMask,
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
    params: &ScatterParams,
    counters: &mut VegetationCounters,
) -> Vec<FoliageInstance> {
    if params.density_per_m2 <= 0.0 || max_x <= min_x || max_z <= min_z {
        return Vec::new();
    }
    let cell = 1.0 / params.density_per_m2.sqrt();
    let cols = ((max_x - min_x) / cell).ceil() as i64;
    let rows = ((max_z - min_z) / cell).ceil() as i64;
    let mut rng = ScatterRng::new(params.seed);
    let mut out = Vec::new();
    let jitter = clamp01(params.jitter);
    for row in 0..rows {
        for col in 0..cols {
            counters.scatter_candidates += 1;
            // Draw all randoms unconditionally so rejection of
            // one candidate never shifts the stream for later
            // candidates (stability when masks/terrain edit).
            let jx = rng.next_f32();
            let jz = rng.next_f32();
            let accept_roll = rng.next_f32();
            let rotation = rng.range_f32(0.0, std::f32::consts::TAU);
            let scale = rng.range_f32(params.min_scale, params.max_scale);
            let variant = rng.range_usize(params.variant_count.max(1) as usize) as u32;
            let phase = rng.range_f32(0.0, std::f32::consts::TAU);

            let cx = min_x + (col as f32 + 0.5) * cell;
            let cz = min_z + (row as f32 + 0.5) * cell;
            let x = cx + (jx - 0.5) * cell * jitter;
            let z = cz + (jz - 0.5) * cell * jitter;
            if x < min_x || x > max_x || z < min_z || z > max_z {
                continue;
            }
            if params
                .exclusion_zones
                .iter()
                .any(|zone| zone.contains(x, z))
            {
                counters.rejected_exclusion += 1;
                continue;
            }
            if accept_roll > mask.sample_world(x, z) {
                counters.rejected_mask += 1;
                continue;
            }
            let h = terrain.sample_world(x, z);
            if h < params.min_height || h > params.max_height {
                counters.rejected_height += 1;
                continue;
            }
            let slope = terrain.slope_world(x, z);
            if slope < params.min_slope_rad || slope > params.max_slope_rad {
                counters.rejected_slope += 1;
                continue;
            }
            out.push(FoliageInstance {
                position: Vec3::new(x, h, z),
                rotation_y: rotation,
                scale,
                variant,
                phase,
            });
            counters.scatter_accepted += 1;
            if params.max_instances > 0 && out.len() >= params.max_instances {
                return out;
            }
        }
    }
    out
}

/// `scatter_counted` without instrumentation.
pub fn scatter(
    terrain: &Heightmap,
    mask: &DensityMask,
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
    params: &ScatterParams,
) -> Vec<FoliageInstance> {
    let mut counters = VegetationCounters::default();
    scatter_counted(
        terrain,
        mask,
        min_x,
        min_z,
        max_x,
        max_z,
        params,
        &mut counters,
    )
}

/// Scatter with the tier cap applied (`max_instances` from
/// quality wins when params leave it uncapped or higher).
#[allow(clippy::too_many_arguments)]
pub fn scatter_for_quality(
    terrain: &Heightmap,
    mask: &DensityMask,
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
    params: &ScatterParams,
    quality: &VegetationQuality,
    counters: &mut VegetationCounters,
) -> Vec<FoliageInstance> {
    let mut capped = params.clone();
    if quality.max_instances > 0
        && (capped.max_instances == 0 || capped.max_instances > quality.max_instances)
    {
        capped.max_instances = quality.max_instances;
    }
    scatter_counted(terrain, mask, min_x, min_z, max_x, max_z, &capped, counters)
}

// --------------------------------------------------------------------- wind

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindParams {
    /// Horizontal wind direction (normalized in evaluation).
    pub direction: Vec3,
    /// Base wind speed m/s.
    pub speed: f32,
    /// Gust amplitude as a fraction of base speed (0..1).
    pub gust_amount: f32,
    /// Spatial frequency of gusts travelling across the field.
    pub gust_scale: f32,
    /// How stiff the plant is: higher = less bend.
    pub stiffness: f32,
    /// High-frequency flutter term on/off (tier knob).
    pub flutter_enabled: bool,
}

impl Default for WindParams {
    fn default() -> Self {
        Self {
            direction: Vec3::new(1.0, 0.0, 0.3),
            speed: 3.0,
            gust_amount: 0.5,
            gust_scale: 0.05,
            stiffness: 1.0,
            flutter_enabled: true,
        }
    }
}

impl WindParams {
    pub fn for_quality(quality: &VegetationQuality) -> Self {
        Self {
            flutter_enabled: quality.flutter_enabled,
            ..Self::default()
        }
    }
}

/// Gust multiplier at a position/time: travelling wave along
/// the wind direction + per-instance phase. ~1 ± gust_amount.
pub fn gust_factor(instance_pos: Vec3, phase: f32, time_s: f32, wind: &WindParams) -> f32 {
    let dir = Vec3::new(wind.direction.x, 0.0, wind.direction.z).normalized();
    let travel = instance_pos.dot(dir) * wind.gust_scale;
    1.0 + wind.gust_amount * (time_s * 1.3 - travel * std::f32::consts::TAU + phase).sin()
}

/// Wind sway offset for a vertex at `height_fraction`
/// (0 = root, 1 = tip) of an instance. Bend grows
/// quadratically up the plant (cantilever), gusts travel
/// across the field, flutter adds life. Roots never move.
pub fn wind_sway(
    instance_pos: Vec3,
    phase: f32,
    height_fraction: f32,
    time_s: f32,
    wind: &WindParams,
) -> Vec3 {
    let hf = clamp01(height_fraction);
    if hf <= 0.0 || wind.speed <= 0.0 {
        return Vec3::ZERO;
    }
    let dir = Vec3::new(wind.direction.x, 0.0, wind.direction.z).normalized();
    if dir == Vec3::ZERO {
        return Vec3::ZERO;
    }
    let gust = gust_factor(instance_pos, phase, time_s, wind);
    let flutter = if wind.flutter_enabled {
        0.15 * (time_s * 7.0 + phase * 3.0 + hf * 4.0).sin()
    } else {
        0.0
    };
    let bend = (wind.speed * gust + flutter) / wind.stiffness.max(0.05) * 0.02;
    let amount = bend * hf * hf;
    Vec3::new(
        dir.x * amount,
        -0.35 * amount * amount.abs(),
        dir.z * amount,
    )
}

/// Counted form of `wind_sway` for frame instrumentation.
pub fn wind_sway_counted(
    instance_pos: Vec3,
    phase: f32,
    height_fraction: f32,
    time_s: f32,
    wind: &WindParams,
    counters: &mut VegetationCounters,
) -> Vec3 {
    counters.wind_evals += 1;
    wind_sway(instance_pos, phase, height_fraction, time_s, wind)
}

// ------------------------------------------------------------------ LOD/cull

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoliageLod {
    Full,
    Billboard,
    Culled,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoliageLodConfig {
    pub full_distance: f32,
    pub billboard_distance: f32,
    /// Fade band before cull distance where instances fade
    /// out (alpha-hash in shader; factor for CPU-side use).
    pub fade_band: f32,
}

impl Default for FoliageLodConfig {
    fn default() -> Self {
        Self {
            full_distance: 60.0,
            billboard_distance: 220.0,
            fade_band: 30.0,
        }
    }
}

impl FoliageLodConfig {
    pub fn classify(&self, distance_m: f32) -> FoliageLod {
        if distance_m <= self.full_distance {
            FoliageLod::Full
        } else if distance_m <= self.billboard_distance {
            FoliageLod::Billboard
        } else {
            FoliageLod::Culled
        }
    }
    /// 1 = fully visible, 0 = at/past cull distance.
    pub fn fade_factor(&self, distance_m: f32) -> f32 {
        let start = self.billboard_distance - self.fade_band.max(0.0);
        1.0 - smoothstep(start, self.billboard_distance, distance_m)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FoliageCullStats {
    pub full: usize,
    pub billboard: usize,
    pub culled: usize,
    /// Of `culled`, how many were density-thinned (tier)
    /// rather than distance-culled.
    pub density_thinned: usize,
}

/// Partition instances by LOD for a camera position. Also
/// applies quality-tier density thinning: `density_factor`
/// 0..1 keeps a stable hash-selected subset (same instances
/// survive at a given tier; survivors are a superset of
/// lower tiers — no shimmer when adaptation changes tier).
pub fn cull_foliage(
    instances: &[FoliageInstance],
    camera_pos: Vec3,
    cfg: &FoliageLodConfig,
    density_factor: f32,
    seed: u64,
) -> (Vec<(usize, FoliageLod, f32)>, FoliageCullStats) {
    let mut counters = VegetationCounters::default();
    cull_foliage_counted(
        instances,
        camera_pos,
        cfg,
        density_factor,
        seed,
        &mut counters,
    )
}

/// `cull_foliage` with frame-cost instrumentation.
pub fn cull_foliage_counted(
    instances: &[FoliageInstance],
    camera_pos: Vec3,
    cfg: &FoliageLodConfig,
    density_factor: f32,
    seed: u64,
    counters: &mut VegetationCounters,
) -> (Vec<(usize, FoliageLod, f32)>, FoliageCullStats) {
    let mut out = Vec::new();
    let mut stats = FoliageCullStats::default();
    let density = clamp01(density_factor);
    for (i, inst) in instances.iter().enumerate() {
        counters.cull_tested += 1;
        let hx = (inst.position.x * 10.0).round() as i64;
        let hz = (inst.position.z * 10.0).round() as i64;
        if hash01(hx, hz, seed) > density {
            stats.culled += 1;
            stats.density_thinned += 1;
            counters.cull_culled += 1;
            counters.density_thinned += 1;
            continue;
        }
        let dist = inst.position.distance(camera_pos);
        match cfg.classify(dist) {
            FoliageLod::Culled => {
                stats.culled += 1;
                counters.cull_culled += 1;
            }
            lod @ FoliageLod::Full => {
                stats.full += 1;
                counters.cull_full += 1;
                out.push((i, lod, 1.0));
            }
            lod @ FoliageLod::Billboard => {
                stats.billboard += 1;
                counters.cull_billboard += 1;
                out.push((i, lod, cfg.fade_factor(dist)));
            }
        }
    }
    (out, stats)
}

/// Clamp helper for callers building custom scatter rules.
pub fn clamp_slope(slope_rad: f32) -> f32 {
    clamp(slope_rad, 0.0, std::f32::consts::FRAC_PI_2)
}

// ------------------------------------------------------------ instance packing

/// Packed GPU instance record: position xyz, rotation_y,
/// scale, variant (as f32), phase, fade. 8 floats = 32 B,
/// matching a vec4 pair in the instance buffer.
pub const INSTANCE_FLOATS: usize = 8;

pub fn pack_instance(instance: &FoliageInstance, fade: f32) -> [f32; INSTANCE_FLOATS] {
    [
        instance.position.x,
        instance.position.y,
        instance.position.z,
        instance.rotation_y,
        instance.scale,
        instance.variant as f32,
        instance.phase,
        clamp01(fade),
    ]
}

/// Pack a culled draw list into a flat instance buffer
/// (append to `out`, returns instances packed).
pub fn pack_instances(
    instances: &[FoliageInstance],
    draw_list: &[(usize, FoliageLod, f32)],
    out: &mut Vec<f32>,
) -> usize {
    let mut packed = 0;
    for &(index, _lod, fade) in draw_list {
        if let Some(instance) = instances.get(index) {
            out.extend_from_slice(&pack_instance(instance, fade));
            packed += 1;
        }
    }
    packed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_terrain() -> Heightmap {
        Heightmap::from_fn(9, 9, 200.0, |_, _| 10.0)
    }

    #[test]
    fn rng_and_hash_deterministic() {
        let mut a = ScatterRng::new(42);
        let mut b = ScatterRng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        assert_ne!(
            ScatterRng::new(42).next_u64(),
            ScatterRng::new(43).next_u64()
        );
        let mut d = ScatterRng::new(7);
        for _ in 0..1000 {
            assert!((0.0..1.0).contains(&d.next_f32()));
        }
        assert_eq!(hash01(3, -5, 9), hash01(3, -5, 9));
        assert_ne!(hash01(3, -5, 9), hash01(4, -5, 9));
        assert!((0.0..1.0).contains(&hash01(0, 0, 0)));
    }

    #[test]
    fn quality_tiers_scale_vegetation() {
        let low = VegetationQuality::for_tier(0);
        let high = VegetationQuality::for_tier(2);
        assert!(low.density_factor < high.density_factor);
        assert!(low.billboard_distance_m < high.billboard_distance_m);
        assert!(!low.flutter_enabled && high.flutter_enabled);
        assert_eq!(low.lod_config().full_distance, 35.0);
        assert!(!WindParams::for_quality(&low).flutter_enabled);
    }

    #[test]
    fn scatter_is_deterministic_and_seated() {
        let terrain = flat_terrain();
        let mask = DensityMask::uniform(1.0);
        let params = ScatterParams {
            density_per_m2: 0.25,
            seed: 99,
            ..Default::default()
        };
        let mut counters = VegetationCounters::default();
        let a = scatter_counted(
            &terrain,
            &mask,
            0.0,
            0.0,
            100.0,
            100.0,
            &params,
            &mut counters,
        );
        let b = scatter(&terrain, &mask, 0.0, 0.0, 100.0, 100.0, &params);
        assert_eq!(a, b);
        assert!(a.len() > 2000 && a.len() <= 2601, "count {}", a.len());
        assert_eq!(counters.scatter_accepted, a.len() as u64);
        assert!(counters.scatter_candidates >= counters.scatter_accepted);
        assert!(a.iter().all(|i| (i.position.y - 10.0).abs() < 1e-6));
        assert!(a
            .iter()
            .all(|i| i.scale >= params.min_scale && i.scale <= params.max_scale));
        assert!(a.iter().all(|i| i.variant < params.variant_count));
        let c = scatter(
            &terrain,
            &mask,
            0.0,
            0.0,
            100.0,
            100.0,
            &ScatterParams {
                seed: 100,
                ..params.clone()
            },
        );
        assert_ne!(a[0].position, c[0].position);
    }

    #[test]
    fn scatter_respects_mask_slope_height_exclusion() {
        let terrain = flat_terrain();
        let params = ScatterParams {
            density_per_m2: 0.25,
            seed: 5,
            ..Default::default()
        };
        let none = scatter(
            &terrain,
            &DensityMask::uniform(0.0),
            0.0,
            0.0,
            100.0,
            100.0,
            &params,
        );
        assert!(none.is_empty());
        let half = scatter(
            &terrain,
            &DensityMask::uniform(0.5),
            0.0,
            0.0,
            100.0,
            100.0,
            &params,
        );
        let full = scatter(
            &terrain,
            &DensityMask::uniform(1.0),
            0.0,
            0.0,
            100.0,
            100.0,
            &params,
        );
        assert!(half.len() > full.len() / 3 && half.len() < full.len() * 2 / 3);

        let cliff = Heightmap::from_fn(101, 3, 100.0, |u, _| 200.0 * u);
        let mut counters = VegetationCounters::default();
        let on_cliff = scatter_counted(
            &cliff,
            &DensityMask::uniform(1.0),
            10.0,
            10.0,
            90.0,
            90.0,
            &params,
            &mut counters,
        );
        assert!(on_cliff.is_empty(), "grew on cliff: {}", on_cliff.len());
        assert!(counters.rejected_slope > 0);

        let banded = ScatterParams {
            min_height: 50.0,
            ..params.clone()
        };
        assert!(scatter(
            &terrain,
            &DensityMask::uniform(1.0),
            0.0,
            0.0,
            100.0,
            100.0,
            &banded
        )
        .is_empty());

        // Exclusion zone clears its circle, keeps the rest.
        let zoned = ScatterParams {
            exclusion_zones: vec![ExclusionZone {
                centre_x: 50.0,
                centre_z: 50.0,
                radius_m: 20.0,
            }],
            ..params.clone()
        };
        let mut counters = VegetationCounters::default();
        let kept = scatter_counted(
            &terrain,
            &DensityMask::uniform(1.0),
            0.0,
            0.0,
            100.0,
            100.0,
            &zoned,
            &mut counters,
        );
        assert!(kept.len() < full.len());
        assert!(counters.rejected_exclusion > 0);
        assert!(kept.iter().all(|i| {
            let dx = i.position.x - 50.0;
            let dz = i.position.z - 50.0;
            dx * dx + dz * dz > 400.0
        }));
        // Min-slope species: nothing on flat ground.
        let rock_species = ScatterParams {
            min_slope_rad: 0.3,
            ..params.clone()
        };
        assert!(scatter(
            &terrain,
            &DensityMask::uniform(1.0),
            0.0,
            0.0,
            100.0,
            100.0,
            &rock_species
        )
        .is_empty());
    }

    #[test]
    fn scatter_cap_and_quality_cap() {
        let terrain = flat_terrain();
        let params = ScatterParams {
            density_per_m2: 0.25,
            seed: 5,
            max_instances: 100,
            ..Default::default()
        };
        let capped = scatter(
            &terrain,
            &DensityMask::uniform(1.0),
            0.0,
            0.0,
            100.0,
            100.0,
            &params,
        );
        assert_eq!(capped.len(), 100);
        // Quality cap applies when params are uncapped.
        let uncapped = ScatterParams {
            max_instances: 0,
            ..params.clone()
        };
        let quality = VegetationQuality {
            max_instances: 50,
            ..VegetationQuality::for_tier(0)
        };
        let mut counters = VegetationCounters::default();
        let out = scatter_for_quality(
            &terrain,
            &DensityMask::uniform(1.0),
            0.0,
            0.0,
            100.0,
            100.0,
            &uncapped,
            &quality,
            &mut counters,
        );
        assert_eq!(out.len(), 50);
    }

    #[test]
    fn density_mask_bilinear() {
        let mask = DensityMask {
            width: 2,
            height: 2,
            values: vec![0.0, 1.0, 0.0, 1.0],
            world_size_x: 100.0,
            world_size_z: 100.0,
            origin_x: 0.0,
            origin_z: 0.0,
        };
        assert!((mask.sample_world(0.0, 50.0)).abs() < 1e-6);
        assert!((mask.sample_world(100.0, 50.0) - 1.0).abs() < 1e-6);
        assert!((mask.sample_world(50.0, 50.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn wind_sway_roots_still_tips_bend() {
        let wind = WindParams::default();
        let pos = Vec3::new(10.0, 0.0, 10.0);
        assert_eq!(wind_sway(pos, 0.0, 0.0, 1.0, &wind), Vec3::ZERO);
        let mid = wind_sway(pos, 0.0, 0.5, 1.0, &wind);
        let tip = wind_sway(pos, 0.0, 1.0, 1.0, &wind);
        assert!(tip.length() > mid.length() * 2.0);
        assert!(tip.x > 0.0);
        let stiff = WindParams {
            stiffness: 4.0,
            ..wind
        };
        assert!(wind_sway(pos, 0.0, 1.0, 1.0, &stiff).length() < tip.length());
        let storm = WindParams {
            speed: 12.0,
            ..wind
        };
        assert!(wind_sway(pos, 0.0, 1.0, 1.0, &storm).length() > tip.length());
        let far = wind_sway(Vec3::new(110.0, 0.0, 10.0), 0.0, 1.0, 1.0, &wind);
        assert!((far.length() - tip.length()).abs() > 1e-4);
        // Gust factor stays in its band; calm wind = no sway.
        for t in [0.0, 1.3, 7.9] {
            let g = gust_factor(pos, 0.0, t, &wind);
            assert!((0.5..=1.5).contains(&g), "gust {g}");
        }
        let calm = WindParams { speed: 0.0, ..wind };
        assert_eq!(wind_sway(pos, 0.0, 1.0, 1.0, &calm), Vec3::ZERO);
        let mut counters = VegetationCounters::default();
        wind_sway_counted(pos, 0.0, 1.0, 1.0, &wind, &mut counters);
        assert_eq!(counters.wind_evals, 1);
    }

    #[test]
    fn foliage_lod_and_fade() {
        let cfg = FoliageLodConfig::default();
        assert_eq!(cfg.classify(10.0), FoliageLod::Full);
        assert_eq!(cfg.classify(100.0), FoliageLod::Billboard);
        assert_eq!(cfg.classify(500.0), FoliageLod::Culled);
        assert_eq!(cfg.fade_factor(100.0), 1.0);
        assert_eq!(cfg.fade_factor(220.0), 0.0);
        let mid = cfg.fade_factor(205.0);
        assert!(mid > 0.3 && mid < 0.7);
    }

    #[test]
    fn cull_stats_tier_thinning_and_packing() {
        let terrain = flat_terrain();
        let params = ScatterParams {
            density_per_m2: 0.04,
            seed: 3,
            ..Default::default()
        };
        let instances = scatter(
            &terrain,
            &DensityMask::uniform(1.0),
            0.0,
            0.0,
            200.0,
            200.0,
            &params,
        );
        let cam = Vec3::new(100.0, 12.0, 100.0);
        let cfg = FoliageLodConfig::default();
        let mut counters = VegetationCounters::default();
        let (all, stats) = cull_foliage_counted(&instances, cam, &cfg, 1.0, 7, &mut counters);
        assert_eq!(stats.full + stats.billboard + stats.culled, instances.len());
        assert_eq!(all.len(), stats.full + stats.billboard);
        assert!(stats.full > 0);
        assert_eq!(counters.cull_tested, instances.len() as u64);
        assert_eq!(counters.drawn_instances(), all.len() as u64);

        let (half, half_stats) = cull_foliage(&instances, cam, &cfg, 0.5, 7);
        assert!(half.len() < all.len());
        assert!(half.len() > all.len() / 4);
        assert!(half_stats.density_thinned > 0);
        let all_ids: std::collections::HashSet<usize> = all.iter().map(|(i, _, _)| *i).collect();
        assert!(half.iter().all(|(i, _, _)| all_ids.contains(i)));

        // Packing: 8 floats per drawn instance, fields land.
        let mut buffer = Vec::new();
        let packed = pack_instances(&instances, &all, &mut buffer);
        assert_eq!(packed, all.len());
        assert_eq!(buffer.len(), all.len() * INSTANCE_FLOATS);
        let first = instances[all[0].0];
        assert_eq!(buffer[0], first.position.x);
        assert_eq!(buffer[4], first.scale);
        assert_eq!(buffer[5], first.variant as f32);
        assert!((0.0..=1.0).contains(&buffer[7]));
        counters.reset_frame();
        assert_eq!(counters, VegetationCounters::default());
        assert_eq!(clamp_slope(2.0), std::f32::consts::FRAC_PI_2);
    }
}
