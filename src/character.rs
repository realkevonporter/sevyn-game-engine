//! Capsule character controller (track B, 2026-12-27).
//!
//! Ported and extended from the gameplay draft's policy layer
//! (`gameplay-tools-net/src/character.rs`: step-up, slope
//! walkability, wall sliding, ground snapping decided from
//! contact manifolds) into a self-contained controller that
//! generates its own manifolds: the capsule is swept in
//! substeps against AABB and infinite-plane colliders,
//! depenetrated iteratively (collide-and-slide), and the
//! policy decisions run on the contacts that sweep finds.
//! No host solver is required; `capsule_contacts` is public
//! so a host can also query the same manifolds directly.
//!
//! Conventions match the rest of the engine: `math3::Vec3`,
//! right-handed Y-up, metres, seconds. The character's
//! `position` is the feet point (bottom of the capsule);
//! velocity is the character's own velocity — a moving
//! platform's velocity is carried separately and only folded
//! into `velocity` on jump (inheritance), so standing on a
//! platform never contaminates air control.
//!
//! Honest limits: colliders are AABBs and planes only (no
//! OBB / triangle mesh sweep — that belongs to `rigid.rs`
//! narrowphase); step-up lifts as soon as the capsule radius
//! reaches a steppable ledge, which reads as stepping up a
//! fraction early at large radii; there is no crouch /
//! capsule resize and no pushing of dynamic bodies.

use crate::math3::{clamp, clamp01, Vec3};

// ---------------------------------------------------------------- config

#[derive(Clone, Copy, Debug)]
pub struct CapsuleConfig {
    pub radius: f32,
    /// Total capsule height including hemispherical caps.
    pub height: f32,
    /// Tallest ledge stepped onto without jumping (metres).
    pub step_offset: f32,
    /// Steepest walkable slope, degrees from horizontal.
    pub max_slope_deg: f32,
    /// How far below the feet we snap to ground walking downhill.
    pub ground_snap_distance: f32,
    /// Separation kept from surfaces after depenetration.
    pub skin_width: f32,
    pub gravity: f32,
    pub jump_speed: f32,
    /// Grace period to still jump after leaving a ledge.
    pub coyote_time: f32,
    /// How early a jump press is remembered before landing.
    pub jump_buffer_time: f32,
    pub max_fall_speed: f32,
    /// Horizontal acceleration toward the wish velocity (m/s^2).
    pub ground_acceleration: f32,
    pub air_acceleration: f32,
    /// Downward speed pressed into the ground while grounded,
    /// so contact (and therefore groundedness) is stable.
    pub ground_stick_speed: f32,
    /// Fraction of platform velocity inherited on jump, [0, 1].
    pub platform_inherit: f32,
}

impl Default for CapsuleConfig {
    fn default() -> Self {
        Self {
            radius: 0.35,
            height: 1.8,
            step_offset: 0.45,
            max_slope_deg: 50.0,
            ground_snap_distance: 0.5,
            skin_width: 0.01,
            gravity: 9.81,
            jump_speed: 5.5,
            coyote_time: 0.12,
            jump_buffer_time: 0.12,
            max_fall_speed: 30.0,
            ground_acceleration: 60.0,
            air_acceleration: 18.0,
            ground_stick_speed: 2.0,
            platform_inherit: 1.0,
        }
    }
}

impl CapsuleConfig {
    /// Centre of the lower hemisphere for a feet position.
    pub fn lower_sphere_centre(&self, feet: Vec3) -> Vec3 {
        feet + Vec3::UP * self.radius
    }
    /// Centre of the upper hemisphere for a feet position.
    pub fn upper_sphere_centre(&self, feet: Vec3) -> Vec3 {
        feet + Vec3::UP * (self.height - self.radius).max(self.radius)
    }
    pub fn is_walkable_normal(&self, normal: Vec3) -> bool {
        slope_angle_deg(normal) <= self.max_slope_deg + 1e-4
    }
    pub fn can_step(&self, obstacle_top_height_above_feet: f32) -> bool {
        obstacle_top_height_above_feet > 0.0
            && obstacle_top_height_above_feet <= self.step_offset + 1e-4
    }
}

/// Slope angle of a surface in degrees: 0 = flat floor, 90 = wall.
pub fn slope_angle_deg(normal: Vec3) -> f32 {
    normal.normalized().y.clamp(-1.0, 1.0).acos().to_degrees()
}

/// Clamp a desired horizontal speed on a slope: steeper uphill
/// is slower, downhill slightly faster, both bounded (declared
/// game-feel curve, from the gameplay draft).
pub fn slope_speed_factor(normal: Vec3, moving_uphill: bool) -> f32 {
    let angle = slope_angle_deg(normal);
    if moving_uphill {
        clamp(1.0 - angle / 90.0, 0.35, 1.0)
    } else {
        clamp(1.0 + angle / 180.0, 1.0, 1.25)
    }
}

/// Decide a ground snap. Returns the (negative) Y delta, if
/// any. Snapping only applies when we were grounded, are not
/// moving up (jump), and the ground is within snap distance
/// below the feet — the classic fix for going airborne
/// walking down stairs and slopes.
pub fn ground_snap_delta(
    feet_y: f32,
    ground_y: f32,
    was_grounded: bool,
    vertical_velocity: f32,
    cfg: &CapsuleConfig,
) -> Option<f32> {
    if !was_grounded || vertical_velocity > 0.01 {
        return None;
    }
    let drop = feet_y - ground_y;
    if drop > 0.0 && drop <= cfg.ground_snap_distance {
        Some(-drop)
    } else {
        None
    }
}

// ---------------------------------------------------------------- colliders

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColliderShape {
    Aabb {
        min: Vec3,
        max: Vec3,
    },
    /// Infinite plane `normal · x = d`; normal need not be unit
    /// on construction (it is normalized), solid side is behind it.
    Plane {
        normal: Vec3,
        d: f32,
    },
}

/// One static or kinematic (moving-platform) collider.
/// `velocity` is the platform velocity imparted to a character
/// standing on it; zero for static geometry.
#[derive(Clone, Copy, Debug)]
pub struct Collider {
    pub id: u32,
    pub shape: ColliderShape,
    pub velocity: Vec3,
}

impl Collider {
    pub fn aabb(id: u32, min: Vec3, max: Vec3) -> Self {
        Self {
            id,
            shape: ColliderShape::Aabb {
                min: min.component_min(max),
                max: min.component_max(max),
            },
            velocity: Vec3::ZERO,
        }
    }
    pub fn plane(id: u32, normal: Vec3, d: f32) -> Self {
        let n = normal.normalized();
        Self {
            id,
            shape: ColliderShape::Plane {
                normal: n,
                d: if n.length_sq() > 0.0 { d } else { 0.0 },
            },
            velocity: Vec3::ZERO,
        }
    }
    /// Ground plane at height `y`.
    pub fn ground(id: u32, y: f32) -> Self {
        Self::plane(id, Vec3::UP, y)
    }
    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        self.velocity = velocity;
        self
    }
    /// Top surface height for AABBs (step-up / snap queries).
    pub fn top_y(&self) -> Option<f32> {
        match self.shape {
            ColliderShape::Aabb { max, .. } => Some(max.y),
            ColliderShape::Plane { .. } => None,
        }
    }
    /// Approximate distance from a point to the collider
    /// (broadphase ordering for the adaptive collider cap).
    fn approx_distance(&self, p: Vec3) -> f32 {
        match self.shape {
            ColliderShape::Aabb { min, max } => p.distance(p.clamp(min, max)),
            ColliderShape::Plane { normal, d } => (normal.dot(p) - d).abs(),
        }
    }
}

/// A capsule contact manifold. `normal` points from the
/// collider toward the capsule; `penetration` > 0.
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub collider: u32,
    pub point: Vec3,
    pub normal: Vec3,
    pub penetration: f32,
    pub platform_velocity: Vec3,
    pub walkable: bool,
}

fn closest_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let denom = ab.length_sq();
    if denom < 1e-12 {
        return a;
    }
    let t = clamp((p - a).dot(ab) / denom, 0.0, 1.0);
    a + ab * t
}

/// Capsule-vs-collider contact, if penetrating. The capsule
/// segment runs between the two hemisphere centres; the AABB
/// case finds the closest segment/box point pair by
/// alternating projection (the same approach `rigid.rs`
/// documents for capsule-box), with a minimum-exit axis when
/// the segment is inside the box.
fn capsule_contact(feet: Vec3, cfg: &CapsuleConfig, collider: &Collider) -> Option<Contact> {
    let a = cfg.lower_sphere_centre(feet);
    let b = cfg.upper_sphere_centre(feet);
    let r = cfg.radius;
    let (point, normal, penetration) = match collider.shape {
        ColliderShape::Plane { normal: n, d } => {
            if n.length_sq() < 0.5 {
                return None; // degenerate plane from a zero normal
            }
            let da = n.dot(a) - d;
            let db = n.dot(b) - d;
            let (centre, dist) = if da <= db { (a, da) } else { (b, db) };
            if dist >= r {
                return None;
            }
            (centre - n * dist, n, r - dist)
        }
        ColliderShape::Aabb { min, max } => {
            let mut seg = a;
            let mut box_pt = seg.clamp(min, max);
            for _ in 0..8 {
                seg = closest_on_segment(box_pt, a, b);
                box_pt = seg.clamp(min, max);
            }
            let delta = seg - box_pt;
            let dist = delta.length();
            if dist > 1e-8 {
                if dist >= r {
                    return None;
                }
                (box_pt, delta * (1.0 / dist), r - dist)
            } else {
                // Segment inside the box: exit through the
                // nearest face of the closest segment point.
                let exits = [
                    (seg.x - min.x, Vec3::new(-1.0, 0.0, 0.0)),
                    (max.x - seg.x, Vec3::new(1.0, 0.0, 0.0)),
                    (seg.y - min.y, Vec3::new(0.0, -1.0, 0.0)),
                    (max.y - seg.y, Vec3::new(0.0, 1.0, 0.0)),
                    (seg.z - min.z, Vec3::new(0.0, 0.0, -1.0)),
                    (max.z - seg.z, Vec3::new(0.0, 0.0, 1.0)),
                ];
                let (exit, normal) =
                    exits
                        .into_iter()
                        .fold((f32::INFINITY, Vec3::UP), |best, e| {
                            if e.0 < best.0 {
                                e
                            } else {
                                best
                            }
                        });
                (box_pt, normal, r + exit.max(0.0))
            }
        }
    };
    Some(Contact {
        collider: collider.id,
        point,
        normal,
        penetration,
        platform_velocity: collider.velocity,
        walkable: cfg.is_walkable_normal(normal),
    })
}

/// All penetrating contacts of the capsule at `feet`.
/// Public for host queries (spawn validation, debug draw,
/// ground probes) using the controller's own manifolds.
pub fn capsule_contacts(feet: Vec3, cfg: &CapsuleConfig, colliders: &[Collider]) -> Vec<Contact> {
    colliders
        .iter()
        .filter_map(|c| capsule_contact(feet, cfg, c))
        .collect()
}

/// Slide `velocity` along every contact normal in turn
/// (iterated so corners formed by two walls resolve instead
/// of jittering). Walkable ground projects velocity onto the
/// slope plane only when pressing into it.
pub fn slide_velocity(velocity: Vec3, contacts: &[Contact], cfg: &CapsuleConfig) -> Vec3 {
    let mut v = velocity;
    for _ in 0..3 {
        for c in contacts {
            let n = c.normal.normalized();
            let into = v.dot(n);
            if into < 0.0 {
                v = v - n * into;
            }
            let _ = cfg; // walkable and wall both remove the into-component
        }
    }
    v
}

// ---------------------------------------------------------------- adaptive knobs

/// Per-tier solver budget. Tier numbering matches
/// `temporal::assign_tier` / the adaptive controller:
/// 0 = weakest device, 2 = full quality. Lower tiers sweep
/// in fewer substeps, resolve fewer slide iterations, and
/// test only the nearest colliders — the character still
/// collides with everything that can reach it this step,
/// because the cap is by distance, not by list order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CharacterKnobs {
    pub max_substeps: usize,
    pub slide_iterations: usize,
    pub max_colliders: usize,
}

pub fn knobs_for_tier(tier: u8) -> CharacterKnobs {
    match tier {
        0 => CharacterKnobs {
            max_substeps: 4,
            slide_iterations: 2,
            max_colliders: 64,
        },
        1 => CharacterKnobs {
            max_substeps: 8,
            slide_iterations: 4,
            max_colliders: 512,
        },
        _ => CharacterKnobs {
            max_substeps: 16,
            slide_iterations: 6,
            max_colliders: 4096,
        },
    }
}

/// Cumulative cost counters (reset by the host per frame /
/// per benchmark window). These are the numbers the adaptive
/// controller and benchmark profiles consume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CharacterCost {
    pub steps: u64,
    pub substeps: u64,
    pub substeps_capped: u64,
    pub colliders_tested: u64,
    pub colliders_skipped: u64,
    pub contacts_found: u64,
    pub slide_iterations: u64,
    pub step_ups: u64,
    pub ground_snaps: u64,
}

// ---------------------------------------------------------------- controller

#[derive(Clone, Copy, Debug, Default)]
pub struct CharacterInput {
    /// Desired horizontal move direction (need not be unit;
    /// magnitude above 1 is clamped, below 1 is analogue).
    pub wish_dir: Vec3,
    /// Desired horizontal speed at full deflection (m/s).
    pub wish_speed: f32,
    /// Jump pressed this step (edge, not held).
    pub jump_pressed: bool,
}

#[derive(Clone, Debug)]
pub struct MoveReport {
    pub position: Vec3,
    pub velocity: Vec3,
    pub grounded: bool,
    pub ground_normal: Vec3,
    pub ground_collider: Option<u32>,
    pub platform_velocity: Vec3,
    pub stepped_up: f32,
    pub snapped_down: f32,
    pub hit_wall: bool,
    pub hit_ceiling: bool,
    pub jumped: bool,
    /// Airborne -> grounded this step.
    pub landed: bool,
    /// Downward speed at landing (0 when not landed).
    pub landing_impact: f32,
    pub contacts: Vec<Contact>,
}

#[derive(Clone, Debug)]
pub struct CharacterController {
    pub config: CapsuleConfig,
    pub knobs: CharacterKnobs,
    /// Feet position.
    pub position: Vec3,
    /// Own velocity (platform velocity excluded; see module docs).
    pub velocity: Vec3,
    pub grounded: bool,
    pub ground_normal: Vec3,
    pub ground_collider: Option<u32>,
    pub platform_velocity: Vec3,
    coyote_timer: f32,
    jump_buffer_timer: f32,
    pub cost: CharacterCost,
}

impl CharacterController {
    pub fn new(position: Vec3) -> Self {
        Self::with_config(position, CapsuleConfig::default(), knobs_for_tier(2))
    }
    pub fn with_config(position: Vec3, config: CapsuleConfig, knobs: CharacterKnobs) -> Self {
        Self {
            config,
            knobs,
            position,
            velocity: Vec3::ZERO,
            grounded: false,
            ground_normal: Vec3::UP,
            ground_collider: None,
            platform_velocity: Vec3::ZERO,
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
            cost: CharacterCost::default(),
        }
    }
    pub fn set_tier(&mut self, tier: u8) {
        self.knobs = knobs_for_tier(tier);
    }
    /// Teleport (respawn / level transition): clears velocity
    /// and timers so no stale coyote jump fires at the new spot.
    pub fn teleport(&mut self, position: Vec3) {
        self.position = position;
        self.velocity = Vec3::ZERO;
        self.grounded = false;
        self.ground_collider = None;
        self.platform_velocity = Vec3::ZERO;
        self.coyote_timer = 0.0;
        self.jump_buffer_timer = 0.0;
    }
    pub fn coyote_remaining(&self) -> f32 {
        self.coyote_timer
    }
    pub fn jump_buffer_remaining(&self) -> f32 {
        self.jump_buffer_timer
    }

    /// Colliders considered this step, nearest-first when the
    /// tier cap bites.
    fn active_colliders<'a>(&mut self, colliders: &'a [Collider]) -> Vec<&'a Collider> {
        if colliders.len() <= self.knobs.max_colliders {
            self.cost.colliders_tested += colliders.len() as u64;
            return colliders.iter().collect();
        }
        let mut order: Vec<usize> = (0..colliders.len()).collect();
        let pos = self.position;
        order.sort_by(|&i, &j| {
            colliders[i]
                .approx_distance(pos)
                .partial_cmp(&colliders[j].approx_distance(pos))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.cost.colliders_tested += self.knobs.max_colliders as u64;
        self.cost.colliders_skipped += (colliders.len() - self.knobs.max_colliders) as u64;
        order
            .into_iter()
            .take(self.knobs.max_colliders)
            .map(|i| &colliders[i])
            .collect()
    }

    /// Highest walkable support at or below the feet within
    /// snap range: (support feet-y, normal, collider).
    fn ground_probe<'a>(
        &self,
        feet: Vec3,
        colliders: &[&'a Collider],
    ) -> Option<(f32, Vec3, &'a Collider)> {
        let cfg = &self.config;
        let mut best: Option<(f32, Vec3, &Collider)> = None;
        for c in colliders {
            let candidate = match c.shape {
                ColliderShape::Aabb { min, max } => {
                    // Horizontal distance from feet axis to footprint.
                    let dx = (min.x - feet.x).max(feet.x - max.x).max(0.0);
                    let dz = (min.z - feet.z).max(feet.z - max.z).max(0.0);
                    if (dx * dx + dz * dz).sqrt() > cfg.radius {
                        None
                    } else {
                        Some((max.y, Vec3::UP))
                    }
                }
                ColliderShape::Plane { normal: n, d } => {
                    if n.y < 0.2 || !cfg.is_walkable_normal(n) {
                        None
                    } else {
                        // Feet height where the lower hemisphere rests on the plane.
                        let y = (d + cfg.radius * (1.0 - n.y) - n.x * feet.x - n.z * feet.z) / n.y;
                        Some((y, n))
                    }
                }
            };
            if let Some((y, normal)) = candidate {
                let drop = feet.y - y;
                if drop >= -1e-4 && drop <= cfg.ground_snap_distance {
                    if best.map_or(true, |(by, _, _)| y > by) {
                        best = Some((y, normal, c));
                    }
                }
            }
        }
        best
    }

    /// Advance one fixed step. `colliders` is the static /
    /// kinematic world near the character (host broadphase
    /// may pre-filter; the tier cap also applies).
    pub fn step(&mut self, input: CharacterInput, colliders: &[Collider], dt: f32) -> MoveReport {
        let cfg = self.config;
        let dt = dt.max(0.0);
        self.cost.steps += 1;
        let was_grounded = self.grounded;
        let fall_speed_before = -self.velocity.y;

        // ---- timers -------------------------------------------------
        if was_grounded {
            self.coyote_timer = cfg.coyote_time;
        } else {
            self.coyote_timer = (self.coyote_timer - dt).max(0.0);
        }
        if input.jump_pressed {
            self.jump_buffer_timer = cfg.jump_buffer_time;
        } else {
            self.jump_buffer_timer = (self.jump_buffer_timer - dt).max(0.0);
        }

        // ---- horizontal control ------------------------------------
        let wish = Vec3::new(input.wish_dir.x, 0.0, input.wish_dir.z);
        let wish_len = wish.length();
        let mut target = if wish_len > 1e-6 {
            wish * (clamp01(wish_len) / wish_len) * input.wish_speed.max(0.0)
        } else {
            Vec3::ZERO
        };
        if was_grounded && wish_len > 1e-6 {
            // Uphill when the wish direction opposes the ground
            // normal's horizontal component.
            let uphill =
                wish.normalized()
                    .dot(Vec3::new(self.ground_normal.x, 0.0, self.ground_normal.z))
                    < -0.05;
            target = target * slope_speed_factor(self.ground_normal, uphill);
        }
        let accel = if was_grounded {
            cfg.ground_acceleration
        } else {
            cfg.air_acceleration
        };
        let horizontal = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
        let delta = target - horizontal;
        let max_delta = accel * dt;
        let new_horizontal = if delta.length() <= max_delta {
            target
        } else {
            horizontal + delta.normalized() * max_delta
        };
        self.velocity.x = new_horizontal.x;
        self.velocity.z = new_horizontal.z;

        // ---- jump / gravity -----------------------------------------
        let mut jumped = false;
        let can_jump = was_grounded || self.coyote_timer > 0.0;
        if self.jump_buffer_timer > 0.0 && can_jump {
            self.velocity.y = cfg.jump_speed;
            // Inherit platform motion so jumping off a moving
            // platform keeps its momentum.
            self.velocity = self.velocity + self.platform_velocity * cfg.platform_inherit;
            self.jump_buffer_timer = 0.0;
            self.coyote_timer = 0.0;
            jumped = true;
        } else if was_grounded {
            // Grounded velocity is tangent to the ground
            // plane (climbing a slope has real upward
            // velocity); the stick press into the ground is
            // applied to the displacement along the normal
            // below, not folded into velocity — folding it
            // in and sliding it would push the character
            // downhill on every slope.
            let n = self.ground_normal;
            self.velocity.y = if n.y > 0.2 {
                -(n.x * self.velocity.x + n.z * self.velocity.z) / n.y
            } else {
                0.0
            };
        } else {
            self.velocity.y = (self.velocity.y - cfg.gravity * dt).max(-cfg.max_fall_speed);
        }

        // ---- swept move ----------------------------------------------
        let active = self.active_colliders(colliders);
        let carry = if was_grounded && !jumped {
            self.platform_velocity
        } else {
            Vec3::ZERO
        };
        let stick = if was_grounded && !jumped {
            self.ground_normal * cfg.ground_stick_speed
        } else {
            Vec3::ZERO
        };
        let displacement = (self.velocity + carry - stick) * dt;
        let substep_len = (cfg.radius * 0.5).max(1e-4);
        let wanted = ((displacement.length() / substep_len).ceil() as usize).max(1);
        let substeps = wanted.min(self.knobs.max_substeps.max(1));
        if wanted > substeps {
            self.cost.substeps_capped += 1;
        }
        self.cost.substeps += substeps as u64;
        let step_disp = displacement * (1.0 / substeps as f32);

        let mut pos = self.position;
        let mut contacts: Vec<Contact> = Vec::new();
        let mut grounded = false;
        let mut ground_normal = Vec3::UP;
        let mut ground_collider: Option<u32> = None;
        let mut platform_velocity = Vec3::ZERO;
        let mut stepped_up = 0.0f32;
        let mut hit_wall = false;
        let mut hit_ceiling = false;

        for _ in 0..substeps {
            pos = pos + step_disp;
            for _ in 0..self.knobs.slide_iterations.max(1) {
                self.cost.slide_iterations += 1;
                let found: Vec<Contact> = active
                    .iter()
                    .filter_map(|c| capsule_contact(pos, &cfg, c))
                    .collect();
                if found.is_empty() {
                    break;
                }
                self.cost.contacts_found += found.len() as u64;

                // Step-up first: a blocking AABB whose top is
                // within step offset lifts the capsule onto it
                // (rejected if the lifted pose is obstructed,
                // e.g. a low ceiling over the step).
                let mut did_step = false;
                if was_grounded && !jumped {
                    for contact in &found {
                        if contact.walkable || contact.normal.y < -0.7 {
                            continue;
                        }
                        if self.velocity.dot(contact.normal) >= 0.0
                            && step_disp.dot(contact.normal) >= 0.0
                        {
                            continue; // not moving into this ledge
                        }
                        let Some(collider) = active.iter().find(|c| c.id == contact.collider)
                        else {
                            continue;
                        };
                        let Some(top) = collider.top_y() else {
                            continue;
                        };
                        if !cfg.can_step(top - pos.y) {
                            continue;
                        }
                        let lifted = Vec3::new(pos.x, top, pos.z);
                        let obstructed = active.iter().any(|c| {
                            capsule_contact(lifted, &cfg, c)
                                .map_or(false, |lc| lc.penetration > cfg.skin_width)
                        });
                        if obstructed {
                            continue;
                        }
                        stepped_up = stepped_up.max(top - self.position.y);
                        pos = lifted;
                        grounded = true;
                        ground_normal = Vec3::UP;
                        ground_collider = Some(collider.id);
                        platform_velocity = collider.velocity;
                        self.cost.step_ups += 1;
                        did_step = true;
                        break;
                    }
                }
                if did_step {
                    continue;
                }

                // Depenetrate along the deepest contact, then
                // re-query (corners resolve over iterations).
                let deepest = found
                    .iter()
                    .max_by(|a, b| {
                        a.penetration
                            .partial_cmp(&b.penetration)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .copied()
                    .unwrap();
                pos = pos + deepest.normal * deepest.penetration;
                for contact in &found {
                    if contact.walkable && contact.normal.y > 0.0 {
                        grounded = true;
                        ground_normal = contact.normal;
                        ground_collider = Some(contact.collider);
                        platform_velocity = contact.platform_velocity;
                    } else if contact.normal.y < -0.7 {
                        hit_ceiling = true;
                    } else {
                        hit_wall = true;
                    }
                    if !contacts.iter().any(|c| {
                        c.collider == contact.collider && c.normal.distance(contact.normal) < 1e-4
                    }) {
                        contacts.push(*contact);
                    }
                }
                if deepest.penetration <= 1e-6 {
                    break;
                }
            }
        }

        // ---- ground snap ---------------------------------------------
        let mut snapped_down = 0.0f32;
        if !grounded && !jumped {
            if let Some((support_y, normal, collider)) = self.ground_probe(pos, &active) {
                if let Some(delta) =
                    ground_snap_delta(pos.y, support_y, was_grounded, self.velocity.y, &cfg)
                {
                    pos.y += delta;
                    snapped_down = -delta;
                    grounded = true;
                    ground_normal = normal;
                    ground_collider = Some(collider.id);
                    platform_velocity = collider.velocity;
                    self.cost.ground_snaps += 1;
                }
            }
        }

        // ---- velocity resolution --------------------------------------
        // Slide only against non-walkable contacts; grounded
        // velocity is made tangent to the ground plane
        // instead (see the stick note above).
        let blocking: Vec<Contact> = contacts.iter().filter(|c| !c.walkable).copied().collect();
        let mut velocity = slide_velocity(self.velocity, &blocking, &cfg);
        if hit_ceiling && velocity.y > 0.0 {
            velocity.y = 0.0;
        }
        let landed = grounded && !was_grounded && !jumped;
        if grounded {
            let n = ground_normal;
            velocity.y = if n.y > 0.2 {
                -(n.x * velocity.x + n.z * velocity.z) / n.y
            } else {
                0.0
            };
        }

        // Buffered jump pressed just before landing fires now.
        if landed && self.jump_buffer_timer > 0.0 {
            velocity.y = cfg.jump_speed;
            velocity = velocity + platform_velocity * cfg.platform_inherit;
            self.jump_buffer_timer = 0.0;
            jumped = true;
            grounded = false;
            ground_collider = None;
        }

        self.position = pos;
        self.velocity = velocity;
        self.grounded = grounded;
        if grounded {
            self.ground_normal = ground_normal;
            self.ground_collider = ground_collider;
            self.platform_velocity = platform_velocity;
        } else {
            self.ground_collider = None;
            if jumped {
                self.platform_velocity = Vec3::ZERO;
            }
        }

        MoveReport {
            position: pos,
            velocity,
            grounded,
            ground_normal: self.ground_normal,
            ground_collider: self.ground_collider,
            platform_velocity: self.platform_velocity,
            stepped_up,
            snapped_down,
            hit_wall,
            hit_ceiling,
            jumped,
            landed,
            landing_impact: if landed {
                fall_speed_before.max(0.0)
            } else {
                0.0
            },
            contacts,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    fn ground() -> Vec<Collider> {
        vec![Collider::ground(1, 0.0)]
    }
    fn run(
        c: &mut CharacterController,
        input: CharacterInput,
        cols: &[Collider],
        n: usize,
    ) -> MoveReport {
        let mut report = c.step(input, cols, DT);
        for _ in 1..n {
            report = c.step(input, cols, DT);
        }
        report
    }
    fn walk_x() -> CharacterInput {
        CharacterInput {
            wish_dir: Vec3::new(1.0, 0.0, 0.0),
            wish_speed: 3.0,
            jump_pressed: false,
        }
    }

    #[test]
    fn falls_and_lands_on_plane() {
        let mut c = CharacterController::new(Vec3::new(0.0, 2.0, 0.0));
        let r = run(&mut c, CharacterInput::default(), &ground(), 120);
        assert!(r.grounded);
        assert!(r.position.y.abs() < 0.02, "feet at {}", r.position.y);
        assert_eq!(r.ground_collider, Some(1));
    }

    #[test]
    fn lands_on_aabb_top_and_reports_landing() {
        let cols = vec![Collider::aabb(
            7,
            Vec3::new(-2.0, 0.0, -2.0),
            Vec3::new(2.0, 1.0, 2.0),
        )];
        let mut c = CharacterController::new(Vec3::new(0.0, 3.0, 0.0));
        let mut landed = None;
        for _ in 0..180 {
            let r = c.step(CharacterInput::default(), &cols, DT);
            if r.landed {
                landed = Some(r);
                break;
            }
        }
        let r = landed.expect("should land");
        assert!((r.position.y - 1.0).abs() < 0.02);
        assert!(r.landing_impact > 3.0, "impact {}", r.landing_impact);
        assert_eq!(r.ground_collider, Some(7));
    }

    #[test]
    fn wall_blocks_and_slides_tangentially() {
        let mut cols = ground();
        cols.push(Collider::aabb(
            2,
            Vec3::new(1.0, 0.0, -5.0),
            Vec3::new(1.5, 3.0, 5.0),
        ));
        let mut c = CharacterController::new(Vec3::ZERO);
        c.grounded = true;
        let input = CharacterInput {
            wish_dir: Vec3::new(1.0, 0.0, 1.0).normalized(),
            wish_speed: 3.0,
            jump_pressed: false,
        };
        let r = run(&mut c, input, &cols, 120);
        assert!(r.hit_wall);
        // Capsule radius keeps the axis off the wall face...
        assert!(r.position.x <= 1.0 - 0.35 + 0.02, "x {}", r.position.x);
        // ...while tangential (+Z) motion continued.
        assert!(r.position.z > 1.0, "z {}", r.position.z);
    }

    #[test]
    fn steps_up_low_ledge_but_not_tall_one() {
        let step = |top: f32| {
            vec![
                Collider::ground(1, 0.0),
                Collider::aabb(2, Vec3::new(1.0, 0.0, -2.0), Vec3::new(8.0, top, 2.0)),
            ]
        };
        let mut c = CharacterController::new(Vec3::ZERO);
        c.grounded = true;
        let r = run(&mut c, walk_x(), &step(0.4), 120);
        assert!(
            r.position.x > 2.0,
            "climbed and continued, x {}",
            r.position.x
        );
        assert!((r.position.y - 0.4).abs() < 0.02, "y {}", r.position.y);
        assert!(c.cost.step_ups >= 1);

        let mut c2 = CharacterController::new(Vec3::ZERO);
        c2.grounded = true;
        let r2 = run(&mut c2, walk_x(), &step(0.8), 120);
        assert!(
            r2.position.x < 1.0,
            "tall ledge blocks, x {}",
            r2.position.x
        );
        assert!(r2.position.y.abs() < 0.02);
        assert!(r2.hit_wall);
    }

    #[test]
    fn walkable_slope_grounds_and_climbs_steep_slope_slides() {
        // 30-degree ramp rising toward +X: normal (-sin30, cos30, 0), through origin.
        let n30 = Vec3::new(-0.5, 0.866_025_4, 0.0);
        let cols = vec![Collider::plane(1, n30, 0.0)];
        let mut c = CharacterController::new(Vec3::new(0.0, 0.3, 0.0));
        let r = run(&mut c, walk_x(), &cols, 180);
        assert!(r.grounded, "30deg is walkable");
        assert!(r.position.y > 0.5, "climbed ramp, y {}", r.position.y);
        assert!((slope_angle_deg(r.ground_normal) - 30.0).abs() < 1.0);

        // 60-degree slope exceeds the 50-degree limit: no ground, slides down.
        let n60 = Vec3::new(-0.866_025_4, 0.5, 0.0);
        let cols60 = vec![Collider::plane(1, n60, 0.0)];
        let mut c2 = CharacterController::new(Vec3::new(0.0, 0.6, 0.0));
        let r2 = run(&mut c2, CharacterInput::default(), &cols60, 120);
        assert!(!r2.grounded, "60deg is not walkable");
        assert!(r2.position.x < -0.3, "slid downhill, x {}", r2.position.x);
        assert!(r2.position.y < 0.6, "lost height, y {}", r2.position.y);
    }

    #[test]
    fn ground_snap_keeps_contact_down_stairs() {
        // Platform at y=0.45 ending at x=1, floor at y=0 beyond.
        let cols = vec![
            Collider::ground(1, 0.0),
            Collider::aabb(2, Vec3::new(-4.0, 0.0, -2.0), Vec3::new(1.0, 0.45, 2.0)),
        ];
        let mut c = CharacterController::new(Vec3::new(0.0, 0.45, 0.0));
        c.grounded = true;
        let mut airborne_frames = 0;
        let mut snapped = false;
        for _ in 0..120 {
            let r = c.step(walk_x(), &cols, DT);
            if !r.grounded {
                airborne_frames += 1;
            }
            snapped |= r.snapped_down > 0.0;
        }
        assert_eq!(airborne_frames, 0, "snap keeps the character grounded");
        assert!(snapped, "the 0.45 drop was snapped, not fallen");
        assert!(c.position.y.abs() < 0.02);
        assert!(c.position.x > 2.0);
    }

    #[test]
    fn coyote_time_allows_late_jump() {
        let cols = vec![Collider::aabb(
            1,
            Vec3::new(-4.0, 0.0, -2.0),
            Vec3::new(0.0, 1.0, 2.0),
        )];
        let mut c = CharacterController::new(Vec3::new(-0.5, 1.0, 0.0));
        c.grounded = true;
        // Walk off the edge, wait ~0.08s airborne (< 0.12 coyote), jump.
        let mut airborne = 0;
        let mut jumped = false;
        for _ in 0..120 {
            let press = airborne == 5;
            let r = c.step(
                CharacterInput {
                    jump_pressed: press,
                    ..walk_x()
                },
                &cols,
                DT,
            );
            if !r.grounded && !r.jumped {
                airborne += 1;
            }
            if r.jumped {
                jumped = true;
                assert!(r.velocity.y > 4.0);
                break;
            }
        }
        assert!(jumped, "coyote jump fired");
        assert!(airborne >= 1, "jump happened after leaving ground");
    }

    #[test]
    fn jump_buffer_fires_on_landing() {
        let mut c = CharacterController::new(Vec3::new(0.0, 1.2, 0.0));
        let mut pressed = false;
        let mut jumped_after_press = false;
        for _ in 0..180 {
            // Press once while falling, shortly before touchdown.
            let press = !pressed && c.position.y < 0.35 && c.velocity.y < 0.0;
            pressed |= press;
            let r = c.step(
                CharacterInput {
                    jump_pressed: press,
                    ..Default::default()
                },
                &ground(),
                DT,
            );
            if pressed && r.jumped {
                jumped_after_press = true;
                break;
            }
        }
        assert!(
            pressed && jumped_after_press,
            "buffered jump fired on landing"
        );
    }

    #[test]
    fn moving_platform_carries_and_jump_inherits() {
        let platform = Collider::aabb(3, Vec3::new(-2.0, 0.0, -2.0), Vec3::new(6.0, 1.0, 2.0))
            .with_velocity(Vec3::new(2.0, 0.0, 0.0));
        let cols = vec![platform];
        let mut c = CharacterController::new(Vec3::new(0.0, 1.0, 0.0));
        c.grounded = true;
        c.platform_velocity = Vec3::new(2.0, 0.0, 0.0);
        let r = run(&mut c, CharacterInput::default(), &cols, 60);
        assert!(r.grounded);
        assert!(r.position.x > 1.8, "carried 1s at 2m/s, x {}", r.position.x);
        assert!(r.velocity.x.abs() < 0.01, "own velocity stays clean");
        c.config.air_acceleration = 2.0; // momentum-preserving air control
                                         // Jump: inherits platform velocity.
        let r = c.step(
            CharacterInput {
                jump_pressed: true,
                ..Default::default()
            },
            &cols,
            DT,
        );
        assert!(r.jumped);
        assert!((r.velocity.x - 2.0).abs() < 0.1, "vx {}", r.velocity.x);
        let x_at_jump = r.position.x;
        let r = run(&mut c, CharacterInput::default(), &cols, 30);
        assert!(
            r.position.x > x_at_jump + 0.5,
            "keeps platform momentum in air"
        );
    }

    #[test]
    fn ceiling_kills_upward_velocity() {
        let cols = vec![
            Collider::ground(1, 0.0),
            Collider::aabb(2, Vec3::new(-2.0, 2.2, -2.0), Vec3::new(2.0, 3.0, 2.0)),
        ];
        let mut c = CharacterController::new(Vec3::ZERO);
        c.grounded = true;
        let mut hit = false;
        for i in 0..120 {
            let r = c.step(
                CharacterInput {
                    jump_pressed: i == 0,
                    ..Default::default()
                },
                &cols,
                DT,
            );
            if r.hit_ceiling {
                hit = true;
                assert!(r.velocity.y <= 0.01);
                assert!(r.position.y + 1.8 <= 2.2 + 0.02, "head below ceiling");
                break;
            }
        }
        assert!(hit, "jump bonked the ceiling");
    }

    #[test]
    fn fast_fall_does_not_tunnel_through_thin_box() {
        let cols = vec![Collider::aabb(
            1,
            Vec3::new(-2.0, 0.9, -2.0),
            Vec3::new(2.0, 1.0, 2.0),
        )];
        let mut c = CharacterController::new(Vec3::new(0.0, 6.0, 0.0));
        c.velocity.y = -29.0; // near max fall: ~0.48m per step
        let r = run(&mut c, CharacterInput::default(), &cols, 60);
        assert!(r.grounded);
        assert!(
            (r.position.y - 1.0).abs() < 0.02,
            "landed on thin box, y {}",
            r.position.y
        );
    }

    #[test]
    fn tier_knobs_and_cost_counters() {
        let (t0, t1, t2) = (knobs_for_tier(0), knobs_for_tier(1), knobs_for_tier(2));
        assert!(t0.max_substeps < t1.max_substeps && t1.max_substeps < t2.max_substeps);
        assert!(t0.max_colliders < t1.max_colliders && t1.max_colliders < t2.max_colliders);
        assert!(t0.slide_iterations < t2.slide_iterations);

        // Collider cap: nearest are tested, the rest counted skipped.
        let mut cols = ground();
        for i in 0..200 {
            cols.push(Collider::aabb(
                100 + i,
                Vec3::new(50.0 + i as f32, 0.0, 50.0),
                Vec3::new(51.0 + i as f32, 1.0, 51.0),
            ));
        }
        let mut c = CharacterController::new(Vec3::new(0.0, 0.5, 0.0));
        c.set_tier(0);
        let r = run(&mut c, CharacterInput::default(), &cols, 60);
        assert!(r.grounded, "ground plane is nearest, still tested");
        assert!(c.cost.colliders_skipped > 0);
        assert!(c.cost.steps == 60 && c.cost.substeps >= 60);
        assert!(c.cost.contacts_found > 0);
    }

    #[test]
    fn slope_helpers_and_snap_policy() {
        let cfg = CapsuleConfig::default();
        assert!(cfg.is_walkable_normal(Vec3::UP));
        assert!(!cfg.is_walkable_normal(Vec3::new(1.0, 0.0, 0.0)));
        assert!((slope_angle_deg(Vec3::new(0.5, 0.866, 0.0)) - 30.0).abs() < 0.1);
        assert!(slope_speed_factor(Vec3::UP, true) == 1.0);
        assert!(slope_speed_factor(Vec3::new(0.866, 0.5, 0.0), true) < 0.5);
        assert!(ground_snap_delta(1.0, 0.7, true, 0.0, &cfg).is_some());
        assert!(ground_snap_delta(1.0, 0.7, false, 0.0, &cfg).is_none());
        assert!(ground_snap_delta(1.0, 0.7, true, 3.0, &cfg).is_none());
        assert!(ground_snap_delta(1.0, 0.2, true, 0.0, &cfg).is_none());
        // Public manifold query agrees with the controller.
        let contacts = capsule_contacts(Vec3::new(0.0, -0.1, 0.0), &cfg, &ground());
        assert_eq!(contacts.len(), 1);
        assert!(contacts[0].walkable && contacts[0].penetration > 0.09);
    }
}
