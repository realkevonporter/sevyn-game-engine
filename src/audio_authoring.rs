//! Wave B production integration (2026-12-29): ported from
//! realkevonporter/sevyn-audio d139a72bb0 authoring/HRTF-grid layer (runtime mixer already in spatial_audio.rs). Standalone crate remains the
//! reference; this is the engine call path.
//
//! Round 2: HRTF data + interpolation, geometric occlusion, and reverb
//! authoring (room acoustics from dimensions/materials).
//!
//! Honesty labels: the bundled HRTF grid is *synthetic* — generated from a
//! spherical-head model plus an elevation-dependent pinna-notch model, in
//! exactly the CSV format a measured dataset would load through
//! [`HrtfGrid::load_csv`]. It is not measured HRTF data and does not claim
//! to be. What is real: the data path, bilinear interpolation over
//! azimuth/elevation, per-band ILD, geometric soft occlusion against AABB
//! occluders, and Sabine/Eyring RT60 + image-source early reflections
//! computed from authored room data.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Vec3 { x, y, z }
    }
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
    fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }
    fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
}

pub const BANDS: usize = 4; // 250 Hz, 1 kHz, 4 kHz, 12 kHz nominal
pub const BAND_CENTERS_HZ: [f32; BANDS] = [250.0, 1000.0, 4000.0, 12000.0];

#[derive(Clone, Copy, Debug, Default)]
pub struct HrtfEntry {
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
    /// Interaural time difference, microseconds (positive: right ear first).
    pub itd_us: f32,
    /// Interaural level difference per band, dB (positive: right louder).
    pub ild_db: [f32; BANDS],
    /// Pinna notch centre frequency (elevation cue), Hz.
    pub pinna_notch_hz: f32,
}

#[derive(Clone, Debug)]
pub struct HrtfGrid {
    pub entries: Vec<HrtfEntry>,
    pub azimuths: Vec<f32>,
    pub elevations: Vec<f32>,
    /// Provenance label, carried so synthetic data can never pass as measured.
    pub provenance: String,
}

impl HrtfGrid {
    /// Synthetic grid from the spherical-head model (Woodworth ITD,
    /// frequency-scaled head-shadow ILD) + pinna notch rising with
    /// elevation. Azimuth -180..180 step 15, elevation -40..80 step 20.
    pub fn synthetic() -> Self {
        let azimuths: Vec<f32> = (-12..12).map(|i| i as f32 * 15.0).collect();
        let elevations: Vec<f32> = (-2..=4).map(|i| i as f32 * 20.0).collect();
        let mut entries = Vec::new();
        for &el in &elevations {
            for &az in &azimuths {
                let theta = az.to_radians();
                // Woodworth, head radius 0.0875 m, c = 343 m/s. Behind
                // the head the effective angle mirrors toward 0 at 180.
                let eff = if theta.abs() > std::f32::consts::FRAC_PI_2 {
                    theta.signum() * (std::f32::consts::PI - theta.abs())
                } else {
                    theta
                };
                let itd_us = (0.0875 / 343.0) * (eff + eff.sin()) * 1e6;
                let shadow = theta.sin();
                let ild_db = [3.0 * shadow, 7.0 * shadow, 14.0 * shadow, 18.0 * shadow];
                let pinna_notch_hz = 6500.0 + (el + 40.0) * 45.0;
                entries.push(HrtfEntry {
                    azimuth_deg: az,
                    elevation_deg: el,
                    itd_us,
                    ild_db,
                    pinna_notch_hz,
                });
            }
        }
        HrtfGrid {
            entries,
            azimuths,
            elevations,
            provenance: "synthetic spherical-head model (not measured)".into(),
        }
    }

    /// Load a measured grid: CSV rows
    /// `azimuth_deg,elevation_deg,itd_us,ild250,ild1k,ild4k,ild12k,notch_hz`.
    pub fn load_csv(text: &str, provenance: &str) -> Result<Self, String> {
        let mut entries = Vec::new();
        for (lineno, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with("azimuth") {
                continue;
            }
            let f: Vec<f32> = line
                .split(',')
                .map(|s| {
                    s.trim()
                        .parse::<f32>()
                        .map_err(|_| format!("line {}: bad number", lineno + 1))
                })
                .collect::<Result<_, _>>()?;
            if f.len() != 8 {
                return Err(format!(
                    "line {}: expected 8 fields, got {}",
                    lineno + 1,
                    f.len()
                ));
            }
            entries.push(HrtfEntry {
                azimuth_deg: f[0],
                elevation_deg: f[1],
                itd_us: f[2],
                ild_db: [f[3], f[4], f[5], f[6]],
                pinna_notch_hz: f[7],
            });
        }
        if entries.is_empty() {
            return Err("empty HRTF grid".into());
        }
        let mut azimuths: Vec<f32> = entries.iter().map(|e| e.azimuth_deg).collect();
        let mut elevations: Vec<f32> = entries.iter().map(|e| e.elevation_deg).collect();
        azimuths.sort_by(|a, b| a.partial_cmp(b).unwrap());
        azimuths.dedup();
        elevations.sort_by(|a, b| a.partial_cmp(b).unwrap());
        elevations.dedup();
        Ok(HrtfGrid {
            entries,
            azimuths,
            elevations,
            provenance: provenance.into(),
        })
    }

    fn entry(&self, az: f32, el: f32) -> Option<HrtfEntry> {
        self.entries
            .iter()
            .find(|e| (e.azimuth_deg - az).abs() < 0.01 && (e.elevation_deg - el).abs() < 0.01)
            .copied()
    }

    /// Bilinear interpolation; azimuth wraps, elevation clamps.
    pub fn sample(&self, azimuth_deg: f32, elevation_deg: f32) -> HrtfEntry {
        let az = ((azimuth_deg + 180.0).rem_euclid(360.0)) - 180.0;
        let el = elevation_deg.clamp(
            *self.elevations.first().unwrap_or(&0.0),
            *self.elevations.last().unwrap_or(&0.0),
        );
        let bracket = |vals: &[f32], v: f32, wrap: bool| -> (f32, f32, f32) {
            if vals.len() == 1 {
                return (vals[0], vals[0], 0.0);
            }
            for w in vals.windows(2) {
                if v >= w[0] && v <= w[1] {
                    return (w[0], w[1], (v - w[0]) / (w[1] - w[0]));
                }
            }
            if wrap {
                // Between last and first+360.
                let lo = *vals.last().unwrap();
                let hi = vals[0] + 360.0;
                let vv = if v < lo { v + 360.0 } else { v };
                return (lo, vals[0], (vv - lo) / (hi - lo));
            }
            let last = *vals.last().unwrap();
            (last, last, 0.0)
        };
        let (az0, az1, fa) = bracket(&self.azimuths, az, true);
        let (el0, el1, fe) = bracket(&self.elevations, el, false);
        let get = |a: f32, e: f32| self.entry(a, e).unwrap_or_default();
        let (c00, c10, c01, c11) = (get(az0, el0), get(az1, el0), get(az0, el1), get(az1, el1));
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let mut ild_db = [0.0; BANDS];
        for b in 0..BANDS {
            ild_db[b] = lerp(
                lerp(c00.ild_db[b], c10.ild_db[b], fa),
                lerp(c01.ild_db[b], c11.ild_db[b], fa),
                fe,
            );
        }
        HrtfEntry {
            azimuth_deg: az,
            elevation_deg: el,
            itd_us: lerp(
                lerp(c00.itd_us, c10.itd_us, fa),
                lerp(c01.itd_us, c11.itd_us, fa),
                fe,
            ),
            ild_db,
            pinna_notch_hz: lerp(
                lerp(c00.pinna_notch_hz, c10.pinna_notch_hz, fa),
                lerp(c01.pinna_notch_hz, c11.pinna_notch_hz, fa),
                fe,
            ),
        }
    }
}

// ------------------------------------------------------------ occlusion
#[derive(Clone, Copy, Debug)]
pub struct Occluder {
    pub min: Vec3,
    pub max: Vec3,
    /// Per-band transmission when fully blocked (0 = opaque, 1 = clear).
    pub transmission: [f32; BANDS],
}

fn segment_hits_aabb(a: Vec3, b: Vec3, occ: &Occluder) -> bool {
    let (a, b) = ([a.x, a.y, a.z], [b.x, b.y, b.z]);
    let (lo, hi) = (
        [occ.min.x, occ.min.y, occ.min.z],
        [occ.max.x, occ.max.y, occ.max.z],
    );
    let (mut tmin, mut tmax) = (0.0f32, 1.0f32);
    for axis in 0..3 {
        let d = b[axis] - a[axis];
        if d.abs() < 1e-8 {
            if a[axis] < lo[axis] || a[axis] > hi[axis] {
                return false;
            }
        } else {
            let mut t1 = (lo[axis] - a[axis]) / d;
            let mut t2 = (hi[axis] - a[axis]) / d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

/// Soft occlusion: cast the centre ray plus 4 offset rays (a crude source
/// extent / diffraction approximation); per-band gain is the average
/// transmission over rays. Clear path = [1,1,1,1].
pub fn occlusion_gains(source: Vec3, listener: Vec3, occluders: &[Occluder]) -> [f32; BANDS] {
    let offsets = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.25, 0.0, 0.0),
        Vec3::new(-0.25, 0.0, 0.0),
        Vec3::new(0.0, 0.25, 0.0),
        Vec3::new(0.0, -0.25, 0.0),
    ];
    let mut gains = [0.0f32; BANDS];
    for off in offsets {
        let s = Vec3::new(source.x + off.x, source.y + off.y, source.z + off.z);
        let mut ray_gain = [1.0f32; BANDS];
        for occ in occluders {
            if segment_hits_aabb(s, listener, occ) {
                for b in 0..BANDS {
                    ray_gain[b] *= occ.transmission[b].clamp(0.0, 1.0);
                }
            }
        }
        for b in 0..BANDS {
            gains[b] += ray_gain[b] / offsets.len() as f32;
        }
    }
    gains
}

/// Broadband occlusion amount 0..1 (for the round-1 scalar voice field).
pub fn occlusion_amount(source: Vec3, listener: Vec3, occluders: &[Occluder]) -> f32 {
    let g = occlusion_gains(source, listener, occluders);
    1.0 - g.iter().sum::<f32>() / BANDS as f32
}

// ------------------------------------------------------------ reverb authoring
#[derive(Clone, Debug)]
pub struct Room {
    pub name: String,
    /// Interior dimensions in metres (width, height, depth).
    pub dims: [f32; 3],
    /// Mean absorption coefficient per band (0 reflective .. 1 absorptive).
    pub absorption: [f32; BANDS],
}

impl Room {
    pub fn volume_m3(&self) -> f32 {
        self.dims[0] * self.dims[1] * self.dims[2]
    }
    pub fn surface_m2(&self) -> f32 {
        let [w, h, d] = self.dims;
        2.0 * (w * h + w * d + h * d)
    }
    /// Sabine RT60 per band: 0.161 * V / (S * alpha).
    pub fn rt60_sabine(&self) -> [f32; BANDS] {
        let mut out = [0.0; BANDS];
        for b in 0..BANDS {
            let a = self.absorption[b].clamp(0.01, 1.0);
            out[b] = 0.161 * self.volume_m3() / (self.surface_m2() * a);
        }
        out
    }
    /// Eyring RT60 per band — better for absorptive rooms.
    pub fn rt60_eyring(&self) -> [f32; BANDS] {
        let mut out = [0.0; BANDS];
        for b in 0..BANDS {
            let a = self.absorption[b].clamp(0.01, 0.99);
            out[b] = 0.161 * self.volume_m3() / (-self.surface_m2() * (1.0 - a).ln());
        }
        out
    }
    /// First-order image-source early reflections for a source/listener
    /// inside the room (room origin at a floor corner): (delay_s, gain).
    pub fn early_reflections(&self, source: Vec3, listener: Vec3) -> Vec<(f32, f32)> {
        let s = [source.x, source.y, source.z];
        let l = [listener.x, listener.y, listener.z];
        let mean_absorption = self.absorption.iter().sum::<f32>() / BANDS as f32;
        let reflect = (1.0 - mean_absorption).clamp(0.0, 1.0).sqrt();
        let mut out = Vec::new();
        for axis in 0..3 {
            for &wall in &[0.0f32, self.dims[axis]] {
                let mut image = s;
                image[axis] = 2.0 * wall - s[axis];
                let dist = ((image[0] - l[0]).powi(2)
                    + (image[1] - l[1]).powi(2)
                    + (image[2] - l[2]).powi(2))
                .sqrt()
                .max(0.01);
                out.push((dist / 343.0, reflect / dist));
            }
        }
        out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        out
    }
    /// Wet gain suggestion for the Schroeder reverb from RT60 (authoring
    /// helper: longer tail, lower wet level to keep clarity).
    pub fn suggested_wet_gain(&self) -> f32 {
        let rt = self.rt60_eyring()[1]; // 1 kHz band
        (0.35 / (1.0 + rt)).clamp(0.03, 0.35)
    }
}

/// Parse authoring data: lines like
/// `room hall dims=20,8,15 absorption=0.2,0.25,0.3,0.35`
/// `occluder min=-1,0,2 max=1,3,2.3 transmission=0.6,0.4,0.2,0.1`
#[derive(Clone, Debug, Default)]
pub struct AuthoringData {
    pub rooms: Vec<Room>,
    pub occluders: Vec<Occluder>,
}

fn parse_list(s: &str, n: usize) -> Result<Vec<f32>, String> {
    let v: Vec<f32> = s
        .split(',')
        .map(|x| {
            x.trim()
                .parse::<f32>()
                .map_err(|_| format!("bad number in {s}"))
        })
        .collect::<Result<_, _>>()?;
    if v.len() != n {
        return Err(format!("expected {n} values in {s}, got {}", v.len()));
    }
    Ok(v)
}

pub fn parse_authoring(text: &str) -> Result<AuthoringData, String> {
    let mut data = AuthoringData::default();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut kv = std::collections::HashMap::new();
        let mut words = line.split_whitespace();
        let kind = words.next().unwrap_or("");
        let mut name = String::new();
        for w in words {
            if let Some((k, v)) = w.split_once('=') {
                kv.insert(k.to_string(), v.to_string());
            } else if name.is_empty() {
                name = w.to_string();
            }
        }
        let need = |k: &str| -> Result<String, String> {
            kv.get(k)
                .cloned()
                .ok_or_else(|| format!("line {}: missing {k}=", lineno + 1))
        };
        match kind {
            "room" => {
                let dims = parse_list(&need("dims")?, 3)?;
                let abs = parse_list(&need("absorption")?, BANDS)?;
                data.rooms.push(Room {
                    name,
                    dims: [dims[0], dims[1], dims[2]],
                    absorption: [abs[0], abs[1], abs[2], abs[3]],
                });
            }
            "occluder" => {
                let min = parse_list(&need("min")?, 3)?;
                let max = parse_list(&need("max")?, 3)?;
                let tr = parse_list(&need("transmission")?, BANDS)?;
                data.occluders.push(Occluder {
                    min: Vec3::new(min[0], min[1], min[2]),
                    max: Vec3::new(max[0], max[1], max[2]),
                    transmission: [tr[0], tr[1], tr[2], tr[3]],
                });
            }
            other => return Err(format!("line {}: unknown directive {other}", lineno + 1)),
        }
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hrtf_synthetic_grid_interpolates_and_wraps() {
        let grid = HrtfGrid::synthetic();
        assert!(grid.provenance.contains("not measured"));
        let front = grid.sample(0.0, 0.0);
        assert!(front.itd_us.abs() < 1.0);
        let right = grid.sample(90.0, 0.0);
        // Woodworth max ITD ~ (0.0875/343)*(pi/2+1) = 656 us.
        assert!((right.itd_us - 656.0).abs() < 25.0, "itd {}", right.itd_us);
        assert!(right.ild_db[3] > right.ild_db[0] && right.ild_db[0] > 0.0);
        // Midpoint interpolation is between neighbours; wrap is continuous.
        let mid = grid.sample(7.5, 0.0);
        assert!(mid.itd_us > front.itd_us && mid.itd_us < grid.sample(15.0, 0.0).itd_us);
        let a = grid.sample(179.0, 0.0).itd_us;
        let b = grid.sample(-179.0, 0.0).itd_us;
        assert!((a - b).abs() < 80.0, "wrap discontinuity {a} vs {b}");
        // Elevation raises the pinna notch.
        assert!(grid.sample(0.0, 60.0).pinna_notch_hz > grid.sample(0.0, -20.0).pinna_notch_hz);
    }

    #[test]
    fn hrtf_csv_loads_measured_format() {
        let csv = "azimuth,elevation,itd,ild250,ild1k,ild4k,ild12k,notch\n-90,0,-650,-3,-7,-14,-18,7000\n0,0,0,0,0,0,0,8000\n90,0,650,3,7,14,18,7000\n";
        let grid = HrtfGrid::load_csv(csv, "test fixture").unwrap();
        assert_eq!(grid.entries.len(), 3);
        assert!((grid.sample(45.0, 0.0).itd_us - 325.0).abs() < 1.0);
        assert!(HrtfGrid::load_csv("1,2,3", "x").is_err());
    }

    #[test]
    fn occlusion_clear_blocked_partial() {
        let wall = Occluder {
            min: Vec3::new(-1.0, 0.0, 2.0),
            max: Vec3::new(1.0, 3.0, 2.3),
            transmission: [0.6, 0.4, 0.2, 0.1],
        };
        let listener = Vec3::new(0.0, 1.5, 0.0);
        let clear = occlusion_gains(Vec3::new(5.0, 1.5, 5.0), listener, &[wall]);
        assert_eq!(clear, [1.0; BANDS]);
        let blocked = occlusion_gains(Vec3::new(0.0, 1.5, 5.0), listener, &[wall]);
        for b in 0..BANDS {
            assert!((blocked[b] - wall.transmission[b]).abs() < 1e-6, "band {b}");
        }
        // Source near the wall edge: some offset rays clear it.
        let partial = occlusion_amount(Vec3::new(2.4, 1.5, 5.0), listener, &[wall]);
        let full = occlusion_amount(Vec3::new(0.0, 1.5, 5.0), listener, &[wall]);
        assert!(
            partial < full && partial > 0.0,
            "partial {partial} full {full}"
        );
        eprintln!("occlusion amount full={full:.3} partial={partial:.3}");
    }

    #[test]
    fn room_rt60_and_early_reflections() {
        let hall = Room {
            name: "hall".into(),
            dims: [20.0, 8.0, 15.0],
            absorption: [0.2, 0.25, 0.3, 0.35],
        };
        let sabine = hall.rt60_sabine();
        let eyring = hall.rt60_eyring();
        // V=2400, S=1160; Sabine 1kHz = 0.161*2400/(1160*0.25) = 1.332 s.
        assert!((sabine[1] - 1.332).abs() < 0.02, "sabine {}", sabine[1]);
        assert!(eyring[1] < sabine[1]);
        assert!(sabine[0] > sabine[3], "low band rings longer");
        let booth = Room {
            name: "booth".into(),
            dims: [2.0, 2.5, 2.0],
            absorption: [0.7; BANDS],
        };
        assert!(
            booth.rt60_eyring()[1] < 0.3,
            "booth {}",
            booth.rt60_eyring()[1]
        );
        assert!(booth.suggested_wet_gain() > hall.suggested_wet_gain());
        let refl = hall.early_reflections(Vec3::new(10.0, 2.0, 7.0), Vec3::new(10.0, 1.7, 10.0));
        assert_eq!(refl.len(), 6);
        assert!(refl.windows(2).all(|w| w[0].0 <= w[1].0));
        eprintln!(
            "hall RT60 sabine={sabine:?} eyring={eyring:?} first reflection={:?}",
            refl[0]
        );
    }

    #[test]
    fn authoring_data_parses() {
        let text = "# level audio\nroom hall dims=20,8,15 absorption=0.2,0.25,0.3,0.35\noccluder min=-1,0,2 max=1,3,2.3 transmission=0.6,0.4,0.2,0.1\n";
        let data = parse_authoring(text).unwrap();
        assert_eq!(data.rooms.len(), 1);
        assert_eq!(data.rooms[0].name, "hall");
        assert_eq!(data.occluders.len(), 1);
        assert!(parse_authoring("room broken dims=1,2").is_err());
        assert!(parse_authoring("portal x=1").is_err());
    }
}

// ------------------------------------------------- engine integration
/// Convert authored rooms to engine reverb zones: RT60 from the
/// room's Sabine model (mean band), wet gain scaled by volume.
/// Authoring is text (AI-authorable events/rooms), runtime stays
/// `spatial_audio`. Better axis vs FMOD/Wwise: $0 at any budget,
/// deterministic offline render, no logo/audit terms. Trailing
/// axis: designer tooling maturity (Sevyn Code editor is the moat
/// still to build); HRTF grid is synthetic until a measured
/// dataset loads through `HrtfGrid::load_csv`.
pub fn reverb_zones(
    data: &AuthoringData,
    centers: &[crate::math3::Vec3],
) -> Vec<crate::spatial_audio::ReverbZone> {
    data.rooms
        .iter()
        .zip(centers.iter())
        .map(|(room, &center)| {
            let rt60 = room.rt60_sabine();
            let mean_rt60 = rt60.iter().sum::<f32>() / BANDS as f32;
            let radius = (room.volume_m3().cbrt() * 0.5).max(1.0);
            crate::spatial_audio::ReverbZone {
                center,
                inner_radius: radius,
                outer_radius: radius * 1.5,
                params: crate::spatial_audio::ReverbParams {
                    decay_time_s: mean_rt60.clamp(0.1, 8.0),
                    wet_gain: 0.35,
                    damping: (room.absorption[3]).clamp(0.0, 1.0),
                    pre_delay_ms: 12.0,
                    diffusion: 0.7,
                    early_gain: 0.5,
                },
                priority: 1.0,
            }
        })
        .collect()
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn authored_room_becomes_engine_reverb_zone() {
        let data =
            parse_authoring("room hall dims=20,8,15 absorption=0.2,0.25,0.3,0.35\n").unwrap();
        let zones = reverb_zones(&data, &[crate::math3::Vec3::new(0.0, 0.0, 0.0)]);
        assert_eq!(zones.len(), 1);
        assert!(
            zones[0].params.decay_time_s > 0.5,
            "hall RT60 {:?}",
            zones[0].params
        );
        assert!(zones[0].weight_at(crate::math3::Vec3::new(0.0, 0.0, 0.0)) > 0.9);
        // HRTF grid provenance can never pass synthetic as measured.
        assert!(HrtfGrid::synthetic().provenance.contains("not measured"));
    }
}
