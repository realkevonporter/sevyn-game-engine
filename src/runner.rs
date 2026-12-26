//! Sevyn Runner native sim — parity with the Three.js embed
//! (games.sevynos.org/runner): 3 lanes at x = [-2.2, 0, 2.2],
//! low/high/full obstacles in rows blocking 1–2 lanes (45% two),
//! a coin line in the free lane, coin = +25, speed starts at 14,
//! score = floor(distance) + coins * 25. The TypeScript mirror in
//! ts/engine.ts implements these exact constants
//! and rules; keep them in lockstep.
//!
//! Slice 3 (2026-12-25) formalizes the feel on physics.rs:
//! critically-damped spring lane movement, a gravity jump arc
//! with a heavier fall, input buffering + coyote time, swept
//! AABB collision (no tunneling at any speed), ECS particles
//! (coin/crash/landing/slide dust), camera shake + FOV speed
//! kick + landing squash + crash hit-stop, and fixed-timestep
//! render interpolation. Gameplay constants are unchanged, so
//! the track, score and difficulty are exactly slice 1/2's.

use crate::physics::{jump_step, spring_step, swept_toi, Aabb};
use crate::{Kind, Particle, Position, Rng, World};

pub const LANE_X: [f32; 3] = [-2.2, 0.0, 2.2];
pub const START_SPEED: f32 = 14.0;
pub const MAX_SPEED: f32 = 26.0;
pub const SPEED_RAMP: f32 = 0.15; // units/sec per sec
pub const SPAWN_Z: f32 = -72.0;
pub const DESPAWN_Z: f32 = 9.0;
/// Jump height above which a low obstacle is cleared (embed: 0.85).
/// The low obstacle's AABB top is exactly this height.
pub const CLEAR_HEIGHT: f32 = 0.85;
pub const GRAVITY: f32 = 22.0;
pub const JUMP_VELOCITY: f32 = 9.0;
/// Falling gravity multiplier: descent is quicker than ascent.
pub const FALL_SCALE: f32 = 1.35;
/// Slide pressed mid-air slams down at this velocity, then the
/// buffered slide engages on landing.
pub const SLAM_VELOCITY: f32 = -15.0;
pub const SLIDE_SECONDS: f32 = 0.6;
pub const COIN_SCORE: i64 = 25;
/// Fixed simulation step; the renderer interpolates between the
/// previous and current step by accumulator / FIXED_DT.
pub const FIXED_DT: f32 = 1.0 / 60.0;
/// Lane spring response (physics::spring_step omega).
pub const LANE_OMEGA: f32 = 18.0;
/// How long a jump/slide press stays buffered (seconds), so a
/// press just before landing still counts.
pub const INPUT_BUFFER_SECONDS: f32 = 0.12;
/// Grace window after leaving the ground where jump still fires.
pub const COYOTE_SECONDS: f32 = 0.09;
/// Crash hit-stop: the world freezes this long (real seconds)
/// before the crash burst plays out.
pub const HITSTOP_SECONDS: f32 = 0.09;
/// Particle cap: bursts past this are dropped, never queued.
pub const MAX_PARTICLES: usize = 260;
/// Player AABB size (standing); sliding lowers the height.
pub const PLAYER_W: f32 = 0.72;
pub const PLAYER_H: f32 = 1.64;
pub const PLAYER_SLIDE_H: f32 = 0.65;
pub const PLAYER_DEPTH: f32 = 0.7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ready,
    Running,
    Paused,
    Over,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    /// -1 / 0 / +1, edge-triggered lane change.
    pub steer: i32,
    pub jump: bool,
    pub slide: bool,
    pub pause: bool,
    pub start: bool,
}

pub struct Runner {
    pub world: World,
    pub status: Status,
    pub lane: usize,
    pub player_x: f32,
    pub player_y: f32,
    /// Lane spring velocity (physics-lite movement state).
    pub player_vx: f32,
    vy: f32,
    pub slide_left: f32,
    pub speed: f32,
    pub distance: f32,
    pub coins: i64,
    pub best: i64,
    rng: Rng,
    /// Separate FX rng: particles must never perturb the track
    /// spawn sequence (determinism of the game itself).
    fx_rng: Rng,
    next_row_in: f32, // distance units until the next obstacle row
    next_tree_in: f32,
    accumulator: f32,
    /// Previous-step render state for interpolation.
    pub prev_player_x: f32,
    pub prev_player_y: f32,
    pub prev_distance: f32,
    pub last_travel: f32,
    /// Buffered inputs + coyote/ground timers (seconds left).
    jump_buffer: f32,
    slide_buffer: f32,
    coyote: f32,
    grounded: bool,
    /// Juice state: camera shake 0..1, FOV kick degrees, landing
    /// squash timer, crash hit-stop timer, sim clock for FX.
    pub shake: f32,
    pub fov_kick: f32,
    pub squash_left: f32,
    hitstop_left: f32,
    pub time: f32,
    dust_in: f32,
    /// One-step events for the shell: rumble, sound, flashes.
    pub coin_event: bool,
    pub crash_event: bool,
    pub jump_event: bool,
    pub land_event: bool,
    pub slide_event: bool,
    pub start_event: bool,
}

impl Runner {
    pub fn new(seed: u32, best: i64) -> Self {
        let mut world = World::new();
        world.spawn(Kind::Player, Position { x: 0.0, y: 0.0, z: 0.0 });
        let seed = if seed == 0 { 7 } else { seed };
        Runner {
            world,
            status: Status::Ready,
            lane: 1,
            player_x: 0.0,
            player_y: 0.0,
            player_vx: 0.0,
            vy: 0.0,
            slide_left: 0.0,
            speed: START_SPEED,
            distance: 0.0,
            coins: 0,
            best,
            rng: Rng(seed),
            fx_rng: Rng(seed ^ 0x9e37_79b9),
            next_row_in: 26.0,
            next_tree_in: 4.0,
            accumulator: 0.0,
            prev_player_x: 0.0,
            prev_player_y: 0.0,
            prev_distance: 0.0,
            last_travel: 0.0,
            jump_buffer: 0.0,
            slide_buffer: 0.0,
            coyote: 0.0,
            grounded: true,
            shake: 0.0,
            fov_kick: 0.0,
            squash_left: 0.0,
            hitstop_left: 0.0,
            time: 0.0,
            dust_in: 0.0,
            coin_event: false,
            crash_event: false,
            jump_event: false,
            land_event: false,
            slide_event: false,
            start_event: false,
        }
    }

    pub fn score(&self) -> i64 {
        self.distance.floor() as i64 + self.coins * COIN_SCORE
    }

    pub fn sliding(&self) -> bool {
        self.slide_left > 0.0
    }

    /// Render interpolation factor 0..1 between the previous and
    /// current fixed step.
    pub fn alpha(&self) -> f32 {
        (self.accumulator / FIXED_DT).clamp(0.0, 1.0)
    }

    /// Interpolated player position for the renderer.
    pub fn render_player(&self) -> (f32, f32) {
        let a = self.alpha();
        (
            self.prev_player_x + (self.player_x - self.prev_player_x) * a,
            self.prev_player_y + (self.player_y - self.prev_player_y) * a,
        )
    }

    /// Interpolated distance (ground scroll) for the renderer.
    pub fn render_distance(&self) -> f32 {
        let a = self.alpha();
        self.prev_distance + (self.distance - self.prev_distance) * a
    }

    /// Camera FOV right now: base 62 + speed kick (faster feels
    /// faster) + transient juice kick.
    pub fn fov(&self) -> f32 {
        let speed_kick = ((self.speed - START_SPEED) / (MAX_SPEED - START_SPEED)).clamp(0.0, 1.0)
            * 6.0;
        62.0 + speed_kick + self.fov_kick
    }

    /// Advance by a real frame dt, stepping the sim at FIXED_DT.
    /// Input edges apply to the first fixed step of the frame.
    pub fn advance(&mut self, dt: f32, input: Input) {
        self.start_event = false;
        if input.pause {
            match self.status {
                Status::Running => self.status = Status::Paused,
                Status::Paused => self.status = Status::Running,
                _ => {}
            }
        }
        if input.start {
            match self.status {
                Status::Ready | Status::Paused => {
                    self.status = Status::Running;
                    self.start_event = true;
                }
                Status::Over => {
                    let best = self.best.max(self.score());
                    *self = Runner::new(self.rng.0, best);
                    self.status = Status::Running;
                    self.start_event = true;
                }
                Status::Running => {}
            }
        }
        if self.status == Status::Over {
            // Crash aftermath: hit-stop first (world frozen),
            // then particles + shake play out behind the banner.
            let mut fx_dt = dt.min(0.1);
            if self.hitstop_left > 0.0 {
                let used = fx_dt.min(self.hitstop_left);
                self.hitstop_left -= used;
                fx_dt -= used;
            }
            if fx_dt > 0.0 {
                self.time += fx_dt;
                self.update_particles(fx_dt, 0.0);
                self.decay_juice(fx_dt);
            }
            return;
        }
        if self.status != Status::Running {
            return;
        }
        self.accumulator += dt.min(0.1);
        let mut first = true;
        while self.accumulator >= FIXED_DT {
            self.accumulator -= FIXED_DT;
            let step_input = if first { input } else { Input::default() };
            first = false;
            self.step(FIXED_DT, step_input);
            if self.status != Status::Running {
                self.accumulator = 0.0;
                break;
            }
        }
    }

    fn decay_juice(&mut self, dt: f32) {
        self.shake = (self.shake - dt * 2.6).max(0.0);
        self.fov_kick = (self.fov_kick - dt * 14.0).max(0.0);
        self.squash_left = (self.squash_left - dt).max(0.0);
    }

    fn burst(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        count: usize,
        colors: &[&'static str],
        speed: f32,
        up: f32,
        size: f32,
        life: f32,
        gravity_scale: f32,
    ) {
        for _ in 0..count {
            if self.world.count_kind(Kind::Particle) >= MAX_PARTICLES {
                return;
            }
            let angle = self.fx_rng.next_f32() * std::f32::consts::TAU;
            let radial = speed * (0.35 + 0.65 * self.fx_rng.next_f32());
            let color = colors
                [(self.fx_rng.next_f32() * colors.len() as f32) as usize % colors.len()];
            let max_life = life * (0.6 + 0.7 * self.fx_rng.next_f32());
            self.world.spawn_particle(
                Position { x, y, z },
                Particle {
                    vx: angle.cos() * radial,
                    vy: up * (0.4 + self.fx_rng.next_f32()),
                    vz: angle.sin() * radial * 0.6,
                    life: max_life,
                    max_life,
                    size: size * (0.7 + 0.6 * self.fx_rng.next_f32()),
                    color,
                    gravity_scale,
                    drag: 1.6,
                },
            );
        }
    }

    fn update_particles(&mut self, dt: f32, travel: f32) {
        let mut dead = Vec::new();
        for (e, pos, p) in self.world.iter_particles().collect::<Vec<_>>() {
            let life = p.life - dt;
            if life <= 0.0 {
                dead.push(e);
                continue;
            }
            let drag = (1.0 - p.drag * dt).max(0.0);
            let vx = p.vx * drag;
            let vz = p.vz * drag;
            let vy = p.vy - GRAVITY * p.gravity_scale * dt;
            if let Some(slot) = &mut self.world.positions[e as usize] {
                slot.x = pos.x + vx * dt;
                slot.y = (pos.y + vy * dt).max(0.03);
                slot.z = pos.z + vz * dt + travel;
            }
            if let Some(slot) = &mut self.world.particles[e as usize] {
                slot.vx = vx;
                slot.vy = vy;
                slot.vz = vz;
                slot.life = life;
            }
        }
        for e in dead {
            self.world.despawn(e);
        }
    }

    fn spawn_row(&mut self) {
        // Block 1 lane (55%) or 2 lanes (45%); always a free lane,
        // and the coin line goes in that free lane (embed parity).
        let two = self.rng.next_f32() < 0.45;
        let free = (self.rng.next_f32() * 3.0) as usize % 3;
        for lane in 0..3 {
            if lane == free {
                continue;
            }
            if !two && lane != (free + 1) % 3 {
                continue; // single-block row: only one blocked lane
            }
            let kind = match (self.rng.next_f32() * 3.0) as usize % 3 {
                0 => Kind::ObstacleLow,
                1 => Kind::ObstacleHigh,
                _ => Kind::ObstacleFull,
            };
            self.world.spawn(kind, Position { x: LANE_X[lane], y: 0.0, z: SPAWN_Z });
        }
        for i in 0..5 {
            self.world.spawn(
                Kind::Coin,
                Position { x: LANE_X[free], y: 0.9, z: SPAWN_Z - i as f32 * 2.0 },
            );
        }
    }

    /// Obstacle/coin AABB for the swept test. Heights encode the
    /// rules: low top = CLEAR_HEIGHT (jump it), high bar floats
    /// at slide-under height, full is taller than jump apex.
    fn entity_aabb(kind: Kind, pos: Position) -> Option<Aabb> {
        match kind {
            Kind::ObstacleLow => {
                Some(Aabb::from_base(pos.x, 0.0, pos.z, 1.9, CLEAR_HEIGHT, 0.6))
            }
            Kind::ObstacleHigh => {
                Some(Aabb::from_base(pos.x, 1.05, pos.z, 1.9, 0.55, 0.6))
            }
            Kind::ObstacleFull => Some(Aabb::from_base(pos.x, 0.0, pos.z, 1.9, 2.1, 0.6)),
            Kind::Coin => Some(Aabb::new([pos.x, pos.y, pos.z], [0.42, 0.42, 0.45])),
            _ => None,
        }
    }

    fn step(&mut self, dt: f32, input: Input) {
        self.coin_event = false;
        self.crash_event = false;
        self.jump_event = false;
        self.land_event = false;
        self.slide_event = false;
        self.prev_player_x = self.player_x;
        self.prev_player_y = self.player_y;
        self.prev_distance = self.distance;
        self.time += dt;

        if input.steer < 0 {
            self.lane = self.lane.saturating_sub(1);
        } else if input.steer > 0 {
            self.lane = (self.lane + 1).min(2);
        }
        let (x, vx) = spring_step(self.player_x, self.player_vx, LANE_X[self.lane], LANE_OMEGA, dt);
        self.player_x = x;
        self.player_vx = vx;

        // Input buffering: presses are remembered briefly so a
        // jump tapped just before landing still fires.
        if input.jump {
            self.jump_buffer = INPUT_BUFFER_SECONDS;
        } else {
            self.jump_buffer = (self.jump_buffer - dt).max(0.0);
        }
        if input.slide {
            self.slide_buffer = INPUT_BUFFER_SECONDS;
            if !self.grounded && self.vy > SLAM_VELOCITY {
                // Slam: slide mid-air drops fast, slide on land.
                self.vy = SLAM_VELOCITY;
            }
        } else {
            self.slide_buffer = (self.slide_buffer - dt).max(0.0);
        }
        self.coyote = if self.grounded {
            COYOTE_SECONDS
        } else {
            (self.coyote - dt).max(0.0)
        };

        if self.jump_buffer > 0.0 && (self.grounded || self.coyote > 0.0) {
            self.vy = JUMP_VELOCITY;
            self.slide_left = 0.0;
            self.jump_buffer = 0.0;
            self.coyote = 0.0;
            self.grounded = false;
            self.jump_event = true;
            let (px, py) = (self.player_x, 0.08);
            self.burst(px, py, 0.3, 6, &["#d6c7a8", "#b8a888"], 1.4, 0.8, 0.14, 0.4, 0.35);
        }
        if self.slide_buffer > 0.0 && self.grounded {
            if self.slide_left <= 0.0 {
                self.slide_event = true;
            }
            self.slide_left = SLIDE_SECONDS;
            self.slide_buffer = 0.0;
        }

        if !self.grounded || self.vy != 0.0 || self.player_y > 0.0 {
            let fall_speed = -self.vy;
            let (y, vy, landed) = jump_step(self.player_y, self.vy, GRAVITY, FALL_SCALE, dt);
            self.player_y = y;
            self.vy = vy;
            if landed {
                self.grounded = true;
                self.land_event = true;
                self.squash_left = 0.16;
                self.shake = self.shake.max((fall_speed / 60.0).min(0.22));
                let px = self.player_x;
                self.burst(px, 0.08, 0.3, 10, &["#d6c7a8", "#b8a888", "#e8dcc0"], 2.0, 1.0, 0.16, 0.5, 0.4);
            }
        }
        if self.slide_left > 0.0 {
            self.slide_left = (self.slide_left - dt).max(0.0);
        }

        self.speed = (self.speed + SPEED_RAMP * dt).min(MAX_SPEED);
        let travel = self.speed * dt;
        self.last_travel = travel;
        self.distance += travel;

        self.next_row_in -= travel;
        if self.next_row_in <= 0.0 {
            self.spawn_row();
            self.next_row_in = 17.0 + self.rng.next_f32() * 9.0;
        }
        self.next_tree_in -= travel;
        if self.next_tree_in <= 0.0 {
            for side in [-6.4_f32, 6.4] {
                self.world.spawn(Kind::Tree, Position { x: side, y: 0.0, z: SPAWN_Z });
            }
            self.next_tree_in = 7.0 + self.rng.next_f32() * 6.0;
        }

        // Running/sliding dust at the feet.
        self.dust_in -= dt;
        if self.grounded && self.dust_in <= 0.0 {
            self.dust_in = if self.sliding() { 0.05 } else { 0.13 };
            let px = self.player_x;
            let n = if self.sliding() { 3 } else { 2 };
            self.burst(px, 0.06, 0.45, n, &["#cbbfa3", "#b8a888"], 0.9, 0.55, 0.13, 0.45, 0.3);
        }

        // Player AABB at step start; swept against each entity's
        // motion (world scrolls toward the player at `speed`,
        // player moves by spring/jump velocity).
        let player_h = if self.sliding() { PLAYER_SLIDE_H } else { PLAYER_H };
        let player_box = Aabb::from_base(
            self.prev_player_x,
            self.prev_player_y,
            0.0,
            PLAYER_W,
            player_h,
            PLAYER_DEPTH,
        );
        let player_vel = [
            (self.player_x - self.prev_player_x) / dt,
            (self.player_y - self.prev_player_y) / dt,
            0.0,
        ];

        let mut dead = Vec::new();
        let mut coin_bursts: Vec<Position> = Vec::new();
        let entities: Vec<_> = self.world.iter().collect();
        for (e, kind, pos) in entities {
            if kind == Kind::Player || kind == Kind::Particle {
                continue;
            }
            let z = pos.z + travel;
            if let Some(p) = &mut self.world.positions[e as usize] {
                p.z = z;
            }
            if z > DESPAWN_Z {
                dead.push(e);
                continue;
            }
            if let Some(entity_box) = Self::entity_aabb(kind, pos) {
                // Only sweep entities that can reach the player
                // this step (cheap broadphase on z).
                if pos.z > -3.0 && pos.z < 3.0 {
                    let hit = swept_toi(
                        &entity_box,
                        [0.0, 0.0, self.speed],
                        &player_box,
                        player_vel,
                        dt,
                    );
                    if hit.is_some() {
                        match kind {
                            Kind::Coin => {
                                self.coins += 1;
                                self.coin_event = true;
                                self.fov_kick = (self.fov_kick + 0.7).min(2.2);
                                coin_bursts.push(Position { x: pos.x, y: pos.y, z });
                                dead.push(e);
                            }
                            _ => {
                                self.status = Status::Over;
                                self.crash_event = true;
                                self.hitstop_left = HITSTOP_SECONDS;
                                self.shake = 1.0;
                                self.fov_kick = 3.0;
                                self.best = self.best.max(self.score());
                            }
                        }
                    }
                }
            }
        }
        for e in dead {
            self.world.despawn(e);
        }
        for pos in coin_bursts {
            self.burst(pos.x, pos.y, pos.z, 12, &["#fbbf24", "#f59e0b", "#fde68a"], 2.6, 2.2, 0.13, 0.55, 0.55);
        }
        if self.crash_event {
            let px = self.player_x;
            self.burst(px, 0.9, 0.0, 28, &["#f97316", "#ef4444", "#9ca3af", "#2563eb"], 4.2, 3.6, 0.17, 0.9, 0.8);
        }

        self.update_particles(dt, travel);
        self.decay_juice(dt);

        // Keep the player entity position in sync for renderers.
        for (e, kind, _) in self.world.iter().collect::<Vec<_>>() {
            if kind == Kind::Player {
                if let Some(p) = &mut self.world.positions[e as usize] {
                    p.x = self.player_x;
                    p.y = self.player_y;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn running(seed: u32) -> Runner {
        let mut r = Runner::new(seed, 0);
        r.advance(0.0, Input { start: true, ..Default::default() });
        r
    }

    fn run_seconds(r: &mut Runner, secs: f32, input: Input) {
        let steps = (secs / FIXED_DT) as usize;
        for _ in 0..steps {
            r.advance(FIXED_DT, input);
        }
    }

    #[test]
    fn determinism_same_seed_same_track() {
        let mut a = running(42);
        let mut b = running(42);
        // Dodge-free run in the centre lane: both must evolve
        // identically until (possibly) the same crash.
        run_seconds(&mut a, 6.0, Input::default());
        run_seconds(&mut b, 6.0, Input::default());
        assert_eq!(a.status, b.status);
        assert_eq!(a.score(), b.score());
        assert_eq!(a.coins, b.coins);
        let ea: Vec<_> = a.world.iter().map(|(_, k, p)| (k, p.z.to_bits())).collect();
        let eb: Vec<_> = b.world.iter().map(|(_, k, p)| (k, p.z.to_bits())).collect();
        assert_eq!(ea, eb);
    }

    #[test]
    fn every_row_leaves_a_free_lane_with_coins() {
        let mut r = running(7);
        for _ in 0..60 * 30 {
            // Park in a lane that is free of near obstacles.
            // Free lane is per ROW (same spawn z): consecutive rows
            // may block different lanes, that is the game.
            let mut rows: Vec<(i32, Vec<usize>)> = Vec::new();
            for (_, k, p) in r.world.iter() {
                if matches!(k, Kind::ObstacleLow | Kind::ObstacleHigh | Kind::ObstacleFull) {
                    let key = (p.z * 10.0) as i32;
                    let lane = LANE_X.iter().position(|x| *x == p.x).unwrap();
                    match rows.iter_mut().find(|(z, _)| *z == key) {
                        Some((_, lanes)) => lanes.push(lane),
                        None => rows.push((key, vec![lane])),
                    }
                }
            }
            for (_, lanes) in &rows {
                assert!(lanes.len() < 3, "a row blocked all three lanes");
            }
            let blocked: Vec<usize> = r
                .world
                .iter()
                .filter(|(_, k, p)| {
                    matches!(k, Kind::ObstacleLow | Kind::ObstacleHigh | Kind::ObstacleFull)
                        && p.z > -16.0
                        && p.z < 2.0
                })
                .map(|(_, _, p)| LANE_X.iter().position(|x| *x == p.x).unwrap())
                .collect();
            let free = (0..3).find(|l| !blocked.contains(l));
            let steer = match free {
                Some(f) if f < r.lane => -1,
                Some(f) if f > r.lane => 1,
                _ => 0,
            };
            r.advance(FIXED_DT, Input { steer, jump: true, slide: true, ..Default::default() });
            if r.status == Status::Over {
                break;
            }
        }
        assert!(r.distance > 100.0, "survived a long run, distance {}", r.distance);
    }

    #[test]
    fn low_obstacle_jumped_high_obstacle_slid_full_crashes() {
        for (kind, input, survives) in [
            (Kind::ObstacleLow, Input { jump: true, ..Default::default() }, true),
            (Kind::ObstacleLow, Input::default(), false),
            (Kind::ObstacleHigh, Input { slide: true, ..Default::default() }, true),
            (Kind::ObstacleHigh, Input::default(), false),
            (Kind::ObstacleFull, Input { jump: true, ..Default::default() }, false),
        ] {
            let mut r = running(3);
            r.world.spawn(kind, Position { x: 0.0, y: 0.0, z: -6.0 });
            // Act when the obstacle is ~0.35s out so jump apex /
            // slide window covers the crossing.
            let mut acted = false;
            for _ in 0..120 {
                let near = r.world.iter().any(|(_, k, p)| k == kind && p.z > -5.2);
                let inp = if near && !acted {
                    acted = true;
                    input
                } else {
                    Input::default()
                };
                r.advance(FIXED_DT, inp);
                if r.status == Status::Over {
                    break;
                }
            }
            assert_eq!(r.status != Status::Over, survives, "{kind:?} survives={survives}");
        }
    }

    #[test]
    fn coin_collects_for_25_and_score_is_distance_plus_coins() {
        let mut r = running(5);
        r.world.spawn(Kind::Coin, Position { x: 0.0, y: 0.9, z: -3.0 });
        run_seconds(&mut r, 0.5, Input::default());
        assert_eq!(r.coins, 1);
        assert_eq!(r.score(), r.distance.floor() as i64 + 25);
    }

    #[test]
    fn speed_starts_at_14_and_ramps() {
        let mut r = running(9);
        assert_eq!(r.speed, START_SPEED);
        run_seconds(&mut r, 4.0, Input::default());
        assert!(r.speed > START_SPEED + 0.5);
    }

    #[test]
    fn pause_and_restart() {
        let mut r = running(11);
        run_seconds(&mut r, 1.0, Input::default());
        let d = r.distance;
        r.advance(0.0, Input { pause: true, ..Default::default() });
        assert_eq!(r.status, Status::Paused);
        run_seconds(&mut r, 1.0, Input::default());
        assert_eq!(r.distance, d, "paused: no travel");
        r.advance(0.0, Input { pause: true, ..Default::default() });
        assert_eq!(r.status, Status::Running);
    }

    // ---- slice 3: juice / physics-lite --------------------------

    #[test]
    fn lane_change_is_spring_smooth_and_settles() {
        let mut r = running(7);
        r.advance(FIXED_DT, Input { steer: 1, ..Default::default() });
        let mut prev = r.player_x;
        let mut max_step = 0.0f32;
        for _ in 0..40 {
            r.advance(FIXED_DT, Input::default());
            max_step = max_step.max((r.player_x - prev).abs());
            prev = r.player_x;
            assert!(r.player_x <= 2.2 + 1e-4, "no overshoot: {}", r.player_x);
        }
        assert_eq!(r.player_x, 2.2, "settles exactly in the lane");
        assert!(max_step < 0.35, "smooth, not a teleport: {max_step}/step");
    }

    #[test]
    fn jump_is_buffered_before_landing() {
        let mut r = running(7);
        r.advance(FIXED_DT, Input { jump: true, ..Default::default() });
        assert!(r.jump_event);
        // Fall most of the way, then press jump while still
        // airborne: the buffer must fire it on landing.
        let mut pressed = false;
        let mut rejumped = false;
        for _ in 0..90 {
            let press = !pressed && r.player_y > 0.0 && r.player_y < 0.55 && r.vy < 0.0;
            if press {
                pressed = true;
            }
            r.advance(FIXED_DT, Input { jump: press, ..Default::default() });
            if pressed && r.jump_event {
                rejumped = true;
                break;
            }
        }
        assert!(pressed && rejumped, "buffered jump fires on landing");
    }

    #[test]
    fn slide_mid_air_slams_and_slides_on_land() {
        let mut r = running(7);
        r.advance(FIXED_DT, Input { jump: true, ..Default::default() });
        for _ in 0..20 {
            r.advance(FIXED_DT, Input::default());
        }
        assert!(r.player_y > 0.8, "airborne: {}", r.player_y);
        r.advance(FIXED_DT, Input { slide: true, ..Default::default() });
        let mut landed_sliding = false;
        for _ in 0..40 {
            r.advance(FIXED_DT, Input::default());
            if r.land_event {
                // Slide buffer may need one more step to engage.
                r.advance(FIXED_DT, Input::default());
                landed_sliding = r.sliding();
                break;
            }
        }
        assert!(landed_sliding, "slam lands into a slide");
    }

    #[test]
    fn swept_collision_cannot_tunnel_at_speed() {
        // At MAX_SPEED an obstacle starting the step clear of
        // the player (box gap > 0) and crossing into them inside
        // the step still crashes — the swept test, not an
        // end-of-step overlap check. (physics.rs proves the
        // same test at 360 u/s, far past the speed cap.)
        let mut r = running(7);
        r.speed = MAX_SPEED;
        r.world.spawn(Kind::ObstacleFull, Position { x: 0.0, y: 0.0, z: -1.0 });
        r.advance(FIXED_DT, Input::default());
        assert_eq!(r.status, Status::Over);
        assert!(r.crash_event);
        assert!(r.shake > 0.9, "crash shake: {}", r.shake);
    }

    #[test]
    fn particles_burst_on_coin_crash_and_land_then_expire() {
        let mut r = running(5);
        r.world.spawn(Kind::Coin, Position { x: 0.0, y: 0.9, z: -1.0 });
        let mut saw_coin_particles = false;
        for _ in 0..30 {
            r.advance(FIXED_DT, Input::default());
            if r.coin_event && r.world.count_kind(Kind::Particle) >= 8 {
                saw_coin_particles = true;
            }
        }
        assert!(saw_coin_particles, "coin burst spawned");
        // Landing dust + jump/land events.
        let mut r = running(5);
        r.advance(FIXED_DT, Input { jump: true, ..Default::default() });
        let mut landed = false;
        for _ in 0..90 {
            r.advance(FIXED_DT, Input::default());
            if r.land_event {
                landed = true;
                assert!(r.squash_left > 0.0, "landing squash");
                break;
            }
        }
        assert!(landed);
        // Crash burst plays out after hit-stop, then expires.
        let mut r = running(5);
        r.world.spawn(Kind::ObstacleFull, Position { x: 0.0, y: 0.0, z: -1.0 });
        for _ in 0..30 {
            r.advance(FIXED_DT, Input::default());
            if r.status == Status::Over {
                break;
            }
        }
        assert_eq!(r.status, Status::Over);
        assert!(r.world.count_kind(Kind::Particle) >= 20, "crash burst");
        let frozen: Vec<_> = r
            .world
            .iter_particles()
            .map(|(_, p, _)| p.y.to_bits())
            .collect();
        r.advance(0.05, Input::default()); // inside hit-stop
        let still: Vec<_> = r
            .world
            .iter_particles()
            .map(|(_, p, _)| p.y.to_bits())
            .collect();
        assert_eq!(frozen, still, "hit-stop freezes the burst");
        for _ in 0..180 {
            r.advance(FIXED_DT, Input::default());
        }
        assert_eq!(r.world.count_kind(Kind::Particle), 0, "particles expire");
        assert_eq!(r.shake, 0.0, "shake decays");
    }

    #[test]
    fn fov_kicks_with_speed_and_interpolation_is_between_steps() {
        let mut r = running(7);
        assert!((r.fov() - 62.0).abs() < 0.01);
        r.speed = MAX_SPEED;
        assert!(r.fov() > 67.0, "speed FOV kick: {}", r.fov());
        // Half-step advance: render state sits between steps.
        let mut r = running(7);
        r.advance(FIXED_DT, Input { steer: 1, ..Default::default() });
        r.advance(FIXED_DT / 2.0, Input::default());
        let (rx, _) = r.render_player();
        assert!(rx >= r.prev_player_x && rx <= r.player_x + 1e-6);
        assert!(r.alpha() > 0.4 && r.alpha() < 0.6);
        let rd = r.render_distance();
        assert!(rd >= r.prev_distance && rd <= r.distance + 1e-6);
    }

    #[test]
    fn particles_never_perturb_the_track() {
        // Same seed with FX-heavy play (jumps/slides/steers) vs
        // idle: obstacle/coin spawn sequence (kind + lane) must
        // match — particles draw from fx_rng, not the track rng.
        let track = |r: &Runner| -> Vec<(Kind, i32)> {
            let mut v: Vec<_> = r
                .world
                .iter()
                .filter(|(_, k, _)| {
                    matches!(
                        k,
                        Kind::ObstacleLow
                            | Kind::ObstacleHigh
                            | Kind::ObstacleFull
                            | Kind::Coin
                    )
                })
                .map(|(_, k, p)| (k, (p.x * 10.0) as i32))
                .collect();
            v.sort_by_key(|(k, x)| (*k as u8, *x));
            v
        };
        let mut idle = running(21);
        let mut busy = running(21);
        for i in 0..240 {
            idle.advance(FIXED_DT, Input::default());
            busy.advance(
                FIXED_DT,
                Input {
                    steer: if i % 50 == 0 { 1 } else if i % 50 == 25 { -1 } else { 0 },
                    jump: i % 40 == 0,
                    slide: i % 40 == 20,
                    ..Default::default()
                },
            );
            if idle.status == Status::Over || busy.status == Status::Over {
                break;
            }
        }
        assert_eq!(track(&idle), track(&busy));
        assert!(busy.world.count_kind(Kind::Particle) > 0);
    }
}
