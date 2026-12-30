//! Procedural night-city district (Sevyn Underground slice,
//! 2026-12-26): the original free-roam map the racer drives.
//! Everything is generated from one seed — road grid, building
//! lots, streetlights, neon signs, ramps, collectibles, race
//! routes — no external map data, no borrowed layout. The same
//! generator is mirrored in ts/engine.ts with identical constants
//! and RNG sequence, so the Rust tests, the TS game, AI routes
//! and collision all agree on the same city.
//!
//! Layout: 7x7 blocks. Pitch 76 m = 60 m block + 16 m road
//! (two lanes each way). District extent 548 m square, centred
//! on the origin, walled by a perimeter barrier. One block is
//! the drift plaza (ramps, no buildings); the rest are building
//! lots (2x2 per block) with heights rising toward the centre.
//! Coordinates: x east, z south, metres. Road centre lines sit
//! at -266 + i*76 for i in 0..=7 on both axes.

use crate::Rng;

pub const CITY_BLOCKS: i32 = 7;
pub const CITY_PITCH: f32 = 76.0;
pub const CITY_ROAD_WIDTH: f32 = 16.0;
pub const CITY_BLOCK_SIZE: f32 = 60.0;
/// Half extent of the district (perimeter wall inner face).
pub const CITY_HALF: f32 = 274.0;
/// First road centre line coordinate.
pub const CITY_FIRST_LINE: f32 = -266.0;
pub const CITY_SEED: u32 = 0x5eed_2601;
/// Lane offset from a road centre line (right-hand traffic).
pub const LANE_OFFSET: f32 = 4.0;

/// Road centre line coordinate for grid index 0..=7.
pub fn road_line(i: i32) -> f32 {
    CITY_FIRST_LINE + i as f32 * CITY_PITCH
}

/// Nearest road line index for a coordinate (clamped).
pub fn nearest_line(v: f32) -> i32 {
    (((v - CITY_FIRST_LINE) / CITY_PITCH).round() as i32).clamp(0, CITY_BLOCKS)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Building {
    pub x: f32,
    pub z: f32,
    /// Footprint width (x) and depth (z).
    pub w: f32,
    pub d: f32,
    pub height: f32,
    /// Facade style 0..6 (see underground_models::BUILDING_STYLES).
    pub variant: u8,
    /// Neon sign variant on a road-facing wall, -1 = none.
    /// Range 0..SIGN_VARIANTS (underground_models).
    pub sign: i8,
    /// Sign wall: 0 = -z, 1 = +z, 2 = -x, 3 = +x.
    pub sign_wall: u8,
    /// Second wall sign (v0.27.0), -1 = none. Additive field:
    /// the TS mirror carries it as optional `sign2`/`signWall2`
    /// so older senders/consumers keep working; placement code
    /// that ignores it just renders the primary sign as before.
    pub sign2: i8,
    /// Second sign wall, perpendicular to `sign_wall`.
    pub sign_wall2: u8,
}

impl Building {
    pub fn aabb(&self) -> (f32, f32, f32, f32) {
        // Authored building models are 24x24 m at the wall
        // plane but ground-floor pilasters/trim reach
        // x +-12.57, z +-13.2 (measured from the GLBs): the
        // collider covers the trim the player sees, scaled
        // with the instance, so the nose stops at the facade
        // instead of sinking ~1.3 m into it.
        (
            self.x - self.w / 2.0 - 0.57 * (self.w / 24.0),
            self.z - self.d / 2.0 - 1.2 * (self.d / 24.0),
            self.x + self.w / 2.0 + 0.57 * (self.w / 24.0),
            self.z + self.d / 2.0 + 1.2 * (self.d / 24.0),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Streetlight {
    pub x: f32,
    pub z: f32,
    /// Heading the lamp arm faces (toward the road).
    pub heading: f32,
}

/// A launch ramp: rectangle rising along its heading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ramp {
    pub x: f32,
    pub z: f32,
    pub heading: f32,
    pub length: f32,
    pub width: f32,
    pub height: f32,
}

impl Ramp {
    /// Ground height contributed at a point (0 outside).
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let (fx, fz) = (self.heading.sin(), self.heading.cos());
        let (rx, rz) = (self.heading.cos(), -self.heading.sin());
        let dx = x - self.x;
        let dz = z - self.z;
        let along = dx * fx + dz * fz;
        let side = dx * rx + dz * rz;
        if along < -self.length / 2.0 || along > self.length / 2.0 || side.abs() > self.width / 2.0
        {
            return 0.0;
        }
        let t = (along + self.length / 2.0) / self.length;
        t * self.height
    }
}

/// One race checkpoint gate on a road.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Checkpoint {
    pub x: f32,
    pub z: f32,
    /// Travel heading through the gate.
    pub heading: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct City {
    pub buildings: Vec<Building>,
    pub streetlights: Vec<Streetlight>,
    pub ramps: Vec<Ramp>,
    /// Collectible neon shards (x, z).
    pub shards: Vec<(f32, f32)>,
    /// Drift plaza block centre.
    pub plaza: (f32, f32),
    /// Garage marker position (drive-in point).
    pub garage: (f32, f32),
}

impl City {
    /// Collision boxes: every building + the perimeter wall.
    pub fn collision_boxes(&self) -> Vec<(f32, f32, f32, f32)> {
        let mut boxes: Vec<_> = self.buildings.iter().map(|b| b.aabb()).collect();
        let h = CITY_HALF;
        let t = 6.0;
        boxes.push((-h - t, -h - t, h + t, -h));
        boxes.push((-h - t, h, h + t, h + t));
        boxes.push((-h - t, -h, -h, h));
        boxes.push((h, -h, h + t, h));
        boxes
    }

    /// Drivable surface height (ramps; flat elsewhere).
    pub fn ground_height(&self, x: f32, z: f32) -> f32 {
        self.ramps
            .iter()
            .map(|r| r.height_at(x, z))
            .fold(0.0f32, f32::max)
    }

    /// True when a point is on a road surface (not inside a
    /// block) — AI/traffic sanity + spawn checks.
    pub fn on_road(&self, x: f32, z: f32) -> bool {
        let near_line = |v: f32| {
            let i = nearest_line(v);
            (v - road_line(i)).abs() <= CITY_ROAD_WIDTH / 2.0
        };
        near_line(x) || near_line(z)
    }
}

/// Generate the district. Deterministic for a seed; the TS
/// mirror consumes the RNG in exactly this order.
pub fn generate_city(seed: u32) -> City {
    let mut rng = Rng(seed);
    let mut buildings = Vec::new();
    // Drift plaza: block (5, 2) — east side, north of centre.
    let plaza_block = (5i32, 2i32);
    let block_centre = |bx: i32, bz: i32| {
        (
            road_line(bx) + CITY_PITCH / 2.0,
            road_line(bz) + CITY_PITCH / 2.0,
        )
    };
    let plaza = block_centre(plaza_block.0, plaza_block.1);
    for bz in 0..CITY_BLOCKS {
        for bx in 0..CITY_BLOCKS {
            if (bx, bz) == plaza_block {
                continue;
            }
            let (cx, cz) = block_centre(bx, bz);
            // Height field: taller near the centre.
            let centre_dist = ((bx - 3) as f32).hypot((bz - 3) as f32);
            for lot_z in 0..2 {
                for lot_x in 0..2 {
                    let lx = cx - 15.0 + lot_x as f32 * 30.0;
                    let lz = cz - 15.0 + lot_z as f32 * 30.0;
                    let w = 19.0 + rng.next_f32() * 7.0;
                    let d = 19.0 + rng.next_f32() * 7.0;
                    let base = 46.0 - centre_dist * 7.0;
                    let height = (base * (0.55 + rng.next_f32() * 0.9)).clamp(11.0, 68.0);
                    let variant = (rng.next_f32() * 6.0) as u8 % 6;
                    let sign_roll = rng.next_f32();
                    // v0.27.0: sign probability 0.34 -> 0.60 and
                    // variants 4 -> SIGN_VARIANTS (10). NOTE: this
                    // changes RNG consumption vs v0.26, so the
                    // generated district differs from older builds
                    // (TS mirror updated identically).
                    let sign = if sign_roll < 0.60 {
                        (rng.next_f32() * crate::underground_models::SIGN_VARIANTS as f32) as i8
                            % crate::underground_models::SIGN_VARIANTS as i8
                    } else {
                        -1
                    };
                    // Sign faces the nearest road: outer lots face
                    // outward on their block edge.
                    let sign_wall = if lot_x == 0 && rng.next_f32() < 0.5 {
                        2
                    } else if lot_x == 1 && rng.next_f32() < 0.5 {
                        3
                    } else if lot_z == 0 {
                        0
                    } else {
                        1
                    };
                    // Second sign (v0.27.0): derived from a lot
                    // hash, NOT the RNG, so adding it does not
                    // shift the mirrored RNG stream. ~30% of
                    // buildings, on the perpendicular road-facing
                    // wall, variant always != the primary's.
                    // TS mirror: Math.imul(idx, 2654435761) >>> 24.
                    let lot_idx = (((bz * CITY_BLOCKS + bx) * 4 + lot_z * 2 + lot_x) as u32)
                        .wrapping_mul(2654435761)
                        >> 24;
                    let sign2 = if lot_idx % 100 < 30 {
                        if sign >= 0 {
                            (sign + 1 + ((lot_idx >> 3) % 9) as i8)
                                % crate::underground_models::SIGN_VARIANTS as i8
                        } else {
                            (lot_idx % crate::underground_models::SIGN_VARIANTS as u32) as i8
                        }
                    } else {
                        -1
                    };
                    let sign_wall2 = if sign_wall < 2 {
                        if lot_x == 0 {
                            2
                        } else {
                            3
                        }
                    } else if lot_z == 0 {
                        0
                    } else {
                        1
                    };
                    buildings.push(Building {
                        x: lx,
                        z: lz,
                        w,
                        d,
                        height,
                        variant,
                        sign,
                        sign_wall,
                        sign2,
                        sign_wall2,
                    });
                }
            }
        }
    }
    // Streetlights: along every road line, every 38 m, sides
    // alternating; skip inside intersections.
    let mut streetlights = Vec::new();
    for i in 0..=CITY_BLOCKS {
        let line = road_line(i);
        let mut k = 0;
        let mut v = -CITY_HALF + 19.0;
        while v < CITY_HALF - 10.0 {
            let side = if k % 2 == 0 { 1.0 } else { -1.0 };
            let off = CITY_ROAD_WIDTH / 2.0 + 1.2;
            // Vertical road (along z): lamps face -/+ x.
            streetlights.push(Streetlight {
                x: line + side * off,
                z: v,
                heading: if side > 0.0 {
                    -std::f32::consts::FRAC_PI_2
                } else {
                    std::f32::consts::FRAC_PI_2
                },
            });
            // Horizontal road (along x): lamps face -/+ z.
            streetlights.push(Streetlight {
                x: v,
                z: line + side * off,
                heading: if side > 0.0 {
                    std::f32::consts::PI
                } else {
                    0.0
                },
            });
            v += 38.0;
            k += 1;
        }
    }
    // Plaza ramps: four launch ramps aimed across the plaza.
    let ramps = vec![
        Ramp {
            x: plaza.0 - 14.0,
            z: plaza.1,
            heading: std::f32::consts::FRAC_PI_2,
            length: 13.0,
            width: 7.0,
            height: 2.4,
        },
        Ramp {
            x: plaza.0 + 14.0,
            z: plaza.1,
            heading: -std::f32::consts::FRAC_PI_2,
            length: 13.0,
            width: 7.0,
            height: 2.4,
        },
        Ramp {
            x: plaza.0,
            z: plaza.1 - 14.0,
            heading: 0.0,
            length: 13.0,
            width: 7.0,
            height: 2.4,
        },
        Ramp {
            x: plaza.0,
            z: plaza.1 + 14.0,
            heading: std::f32::consts::PI,
            length: 13.0,
            width: 7.0,
            height: 2.4,
        },
    ];
    // Neon shards: plaza corners, alleys between lots, ring road.
    let mut shards = Vec::new();
    for (dx, dz) in [
        (-24.0, -24.0),
        (24.0, -24.0),
        (-24.0, 24.0),
        (24.0, 24.0),
        (0.0, 0.0),
    ] {
        shards.push((plaza.0 + dx, plaza.1 + dz));
    }
    for i in 0..15 {
        let bx = (rng.next_f32() * CITY_BLOCKS as f32) as i32 % CITY_BLOCKS;
        let bz = (rng.next_f32() * CITY_BLOCKS as f32) as i32 % CITY_BLOCKS;
        let (cx, cz) = block_centre(bx, bz);
        // Alley cross at the block centre (between the 4 lots).
        let jitter_x = (rng.next_f32() - 0.5) * 3.0;
        let jitter_z = (rng.next_f32() - 0.5) * 3.0;
        let _ = i;
        shards.push((cx + jitter_x, cz + jitter_z));
    }
    // Garage marker: south-west block frontage on the ring road.
    let garage = (road_line(1) + LANE_OFFSET, road_line(6) - 20.0);
    City {
        buildings,
        streetlights,
        ramps,
        shards,
        plaza,
        garage,
    }
}

/// Race routes as checkpoint gates. Headings: 0 = +z (south),
/// pi/2 = +x (east), pi = -z (north), -pi/2 = -x (west).
pub mod routes {
    use super::{road_line, Checkpoint, LANE_OFFSET};
    use std::f32::consts::{FRAC_PI_2, PI};

    fn gate(x: f32, z: f32, heading: f32) -> Checkpoint {
        Checkpoint { x, z, heading }
    }

    /// Circuit: clockwise loop on the inner ring roads
    /// (lines 2..5), gates at corners + straights.
    pub fn circuit() -> Vec<Checkpoint> {
        let (w, e, n, s) = (road_line(2), road_line(5), road_line(2), road_line(5));
        // Right-hand lanes: eastbound on the south side of the
        // north road is wrong-side; race line uses road centre
        // for gates (full width usable), AI offsets itself.
        vec![
            gate(w, n, FRAC_PI_2),
            gate(road_line(3), n, FRAC_PI_2),
            gate(road_line(4), n, FRAC_PI_2),
            gate(e, n, 0.0),
            gate(e, road_line(3), 0.0),
            gate(e, road_line(4), 0.0),
            gate(e, s, -FRAC_PI_2),
            gate(road_line(4), s, -FRAC_PI_2),
            gate(road_line(3), s, -FRAC_PI_2),
            gate(w, s, PI),
            gate(w, road_line(4), PI),
            gate(w, road_line(3), PI),
        ]
    }

    /// Sprint: south-west corner to north-east corner, weaving
    /// through the centre.
    pub fn sprint() -> Vec<Checkpoint> {
        vec![
            gate(road_line(1), road_line(6), PI),
            gate(road_line(1), road_line(5), PI),
            gate(road_line(1), road_line(4), FRAC_PI_2),
            gate(road_line(2), road_line(4), FRAC_PI_2),
            gate(road_line(3), road_line(4), PI),
            gate(road_line(3), road_line(3), FRAC_PI_2),
            gate(road_line(4), road_line(3), PI),
            gate(road_line(4), road_line(2), FRAC_PI_2),
            gate(road_line(5), road_line(2), PI),
            gate(road_line(5), road_line(1), FRAC_PI_2),
            gate(road_line(6), road_line(1), PI),
            gate(road_line(6), road_line(0), PI),
        ]
    }

    /// Drift route: plaza loop gates (score zone is the plaza +
    /// surrounding ring; gates keep the run flowing).
    pub fn drift() -> Vec<Checkpoint> {
        let (px, pz) = (road_line(5) + 38.0, road_line(2) + 38.0);
        vec![
            gate(px - 38.0, pz - 38.0, FRAC_PI_2),
            gate(px + 38.0, pz - 38.0, 0.0),
            gate(px + 38.0, pz + 38.0, -FRAC_PI_2),
            gate(px - 38.0, pz + 38.0, PI),
        ]
    }

    /// Drag strip: the south boulevard, west to east, 400 m.
    /// Start/finish only — the strip is barriered in the game.
    pub fn drag() -> Vec<Checkpoint> {
        let z = road_line(7) - LANE_OFFSET;
        vec![
            gate(road_line(1) + 10.0, z, FRAC_PI_2),
            gate(road_line(1) + 210.0, z, FRAC_PI_2),
            gate(road_line(1) + 410.0, z, FRAC_PI_2),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn city_is_deterministic_and_complete() {
        let a = generate_city(CITY_SEED);
        let b = generate_city(CITY_SEED);
        assert_eq!(a, b);
        // 48 blocks x 4 lots (plaza block empty).
        assert_eq!(a.buildings.len(), 48 * 4);
        assert!(a.streetlights.len() > 150);
        assert_eq!(a.shards.len(), 20);
        assert_eq!(a.ramps.len(), 4);
        for building in &a.buildings {
            assert!(building.height >= 11.0 && building.height <= 68.0);
            assert!(building.x.abs() < CITY_HALF && building.z.abs() < CITY_HALF);
            // Buildings never sit on roads.
            assert!(
                !a.on_road(building.x, building.z),
                "building on road at {},{}",
                building.x,
                building.z
            );
        }
        // All six facade styles appear across the district.
        for style in 0..6u8 {
            assert!(
                a.buildings.iter().any(|b| b.variant == style),
                "facade style {style} placed"
            );
        }
        let signed = a.buildings.iter().filter(|b| b.sign >= 0).count();
        // v0.27.0 density: p=0.60 primary over 192 buildings.
        assert!(signed > 85, "neon signs placed: {signed}");
        let signed2 = a.buildings.iter().filter(|b| b.sign2 >= 0).count();
        assert!(signed2 > 30, "second wall signs placed: {signed2}");
        for b in &a.buildings {
            assert!(b.sign < crate::underground_models::SIGN_VARIANTS as i8);
            assert!(b.sign2 < crate::underground_models::SIGN_VARIANTS as i8);
            if b.sign >= 0 && b.sign2 >= 0 {
                assert_ne!(b.sign, b.sign2, "second sign differs from primary");
                assert_ne!(b.sign_wall, b.sign_wall2, "second sign on another wall");
            }
        }
    }

    #[test]
    fn routes_stay_on_roads() {
        let city = generate_city(CITY_SEED);
        for route in [
            routes::circuit(),
            routes::sprint(),
            routes::drift(),
            routes::drag(),
        ] {
            assert!(route.len() >= 3);
            for gate in &route {
                assert!(
                    city.on_road(gate.x, gate.z),
                    "gate off road at {},{}",
                    gate.x,
                    gate.z
                );
            }
        }
        // Circuit is a closed loop: last gate leads back to first.
        let circuit = routes::circuit();
        let first = circuit[0];
        let last = circuit[circuit.len() - 1];
        assert_eq!(first.x, last.x);
        // Drag strip is a straight 400 m.
        let drag = routes::drag();
        assert!((drag[2].x - drag[0].x - 400.0).abs() < 0.01);
        assert_eq!(drag[0].z, drag[2].z);
    }

    #[test]
    fn ramps_and_collision_boxes() {
        let city = generate_city(CITY_SEED);
        let ramp = city.ramps[0];
        // Top of the ramp (along +heading end) is full height.
        let top_x = ramp.x + ramp.heading.sin() * (ramp.length / 2.0 - 0.1);
        let top_z = ramp.z + ramp.heading.cos() * (ramp.length / 2.0 - 0.1);
        assert!(city.ground_height(top_x, top_z) > 2.2);
        assert_eq!(city.ground_height(0.0, 0.0), 0.0);
        let boxes = city.collision_boxes();
        assert_eq!(boxes.len(), city.buildings.len() + 4);
        // Plaza centre is open (no building box contains it).
        assert!(!boxes.iter().any(|b| {
            city.plaza.0 > b.0 && city.plaza.0 < b.2 && city.plaza.1 > b.1 && city.plaza.1 < b.3
        }));
        // Garage marker is on a road.
        assert!(city.on_road(city.garage.0, city.garage.1));
    }
}
