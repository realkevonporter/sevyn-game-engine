//! Crowd / traffic simulation: lane-graph vehicle following with
//! signals and IDM car-following, pedestrian density + LOD brains
//! with reactions, and a wanted/escalation state machine.
//!
//! Ported/adapted from the gameplay-tools-net draft `traffic.rs`
//! into engine conventions (`crate::math3`, deterministic seeded
//! choices, no wall-clock randomness). This is the logic layer:
//! rendering, physics bodies and navmesh pathing stay with the
//! host / `navmesh.rs` / `avoidance.rs`; agents here produce
//! positions, speeds and reaction events the game consumes.
//!
//! Adaptive knobs (`CrowdTrafficConfig`) scale population caps,
//! brain LOD radii and tick intervals under frame pressure;
//! `CrowdCostCounters` records what a tick actually spent so the
//! adaptive layer (and benchmarks) can see the real cost.

use crate::avoidance::{choose_velocity, Agent as AvoidAgent};
use crate::math3::{clamp, clamp01, Vec2, Vec3};
use std::collections::{BTreeMap, HashMap, VecDeque};

fn horizontal(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z)
}

// ------------------------------------------------------------ adaptive knobs

/// Tunable population / LOD budget. `for_tier` seeds it from the
/// adaptive quality tier (0 = weakest device); `apply_pressure`
/// shrinks it further when a frame budget is being missed and
/// restores it (up to the tier seed) when there is headroom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdTrafficConfig {
    pub max_vehicles: usize,
    pub max_pedestrians: usize,
    /// Spawn/despawn radii (despawn > spawn: hysteresis, no pop thrash).
    pub spawn_radius: f32,
    pub despawn_radius: f32,
    /// Brain LOD band edges in metres from the player/camera.
    pub full_brain_radius: f32,
    pub simplified_brain_radius: f32,
    pub statistical_brain_radius: f32,
    /// Multiplier on brain tick intervals (>1 = brains tick less often).
    pub brain_interval_scale: f32,
    /// 0..1 population density multiplier applied to the caps.
    pub density_scale: f32,
    /// Run RVO avoidance for Full-LOD pedestrians with neighbours.
    pub pedestrian_avoidance: bool,
}

impl Default for CrowdTrafficConfig {
    fn default() -> Self {
        Self::for_tier(2)
    }
}

impl CrowdTrafficConfig {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => Self {
                max_vehicles: 24,
                max_pedestrians: 40,
                spawn_radius: 120.0,
                despawn_radius: 170.0,
                full_brain_radius: 25.0,
                simplified_brain_radius: 70.0,
                statistical_brain_radius: 180.0,
                brain_interval_scale: 2.0,
                density_scale: 0.5,
                pedestrian_avoidance: false,
            },
            1 => Self {
                max_vehicles: 48,
                max_pedestrians: 90,
                spawn_radius: 180.0,
                despawn_radius: 250.0,
                full_brain_radius: 32.0,
                simplified_brain_radius: 90.0,
                statistical_brain_radius: 260.0,
                brain_interval_scale: 1.5,
                density_scale: 0.75,
                pedestrian_avoidance: true,
            },
            _ => Self {
                max_vehicles: 96,
                max_pedestrians: 180,
                spawn_radius: 240.0,
                despawn_radius: 330.0,
                full_brain_radius: 40.0,
                simplified_brain_radius: 120.0,
                statistical_brain_radius: 350.0,
                brain_interval_scale: 1.0,
                density_scale: 1.0,
                pedestrian_avoidance: true,
            },
        }
    }

    pub fn effective_max_vehicles(&self) -> usize {
        ((self.max_vehicles as f32) * clamp01(self.density_scale)).round() as usize
    }
    pub fn effective_max_pedestrians(&self) -> usize {
        ((self.max_pedestrians as f32) * clamp01(self.density_scale)).round() as usize
    }

    /// `pressure` 0 = lots of headroom, 1 = badly over budget.
    /// Shrinks density/radii and stretches brain intervals; never
    /// grows past the values already set (the tier seed is the cap).
    pub fn apply_pressure(&mut self, pressure: f32) {
        let p = clamp01(pressure);
        self.density_scale = clamp(1.0 - 0.6 * p, 0.25, 1.0).min(self.density_scale.max(0.25));
        if p > 0.05 {
            self.brain_interval_scale = (self.brain_interval_scale * (1.0 + p)).min(4.0);
            self.full_brain_radius = (self.full_brain_radius * (1.0 - 0.3 * p)).max(12.0);
            self.statistical_brain_radius =
                (self.statistical_brain_radius * (1.0 - 0.25 * p)).max(80.0);
        }
    }
}

/// What crowd/traffic work actually cost, counted not estimated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrowdCostCounters {
    pub vehicle_updates: u64,
    pub idm_evaluations: u64,
    pub lane_transitions: u64,
    pub route_queries: u64,
    pub signal_updates: u64,
    pub ped_brain_ticks: u64,
    pub ped_statistical_ticks: u64,
    pub ped_dormant_skips: u64,
    pub avoidance_solves: u64,
    pub reactions_emitted: u64,
    pub spawns: u64,
    pub despawns: u64,
}

impl CrowdCostCounters {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
    /// Rough relative work units for budget comparisons between
    /// configs (avoidance dominates; a statistical tick is ~free).
    pub fn work_units(&self) -> u64 {
        self.vehicle_updates * 4
            + self.idm_evaluations * 2
            + self.ped_brain_ticks * 6
            + self.ped_statistical_ticks
            + self.avoidance_solves * 40
            + self.route_queries * 25
            + self.signal_updates
    }
}

// ---------------------------------------------------------------- lane graph

pub type NodeId = u32;
pub type LaneId = u32;

#[derive(Clone, Debug)]
pub struct Lane {
    pub id: LaneId,
    pub from: NodeId,
    pub to: NodeId,
    pub points: Vec<Vec3>,
    pub speed_limit_mps: f32,
    /// Lanes that may be entered at the end of this lane.
    pub successors: Vec<LaneId>,
    /// Signalised approach at the end of this lane, if any.
    pub signal_node: Option<NodeId>,
    pub approach: Option<Approach>,
}

impl Lane {
    pub fn new(
        id: LaneId,
        from: NodeId,
        to: NodeId,
        points: Vec<Vec3>,
        speed_limit_mps: f32,
        successors: Vec<LaneId>,
    ) -> Self {
        Self {
            id,
            from,
            to,
            points,
            speed_limit_mps,
            successors,
            signal_node: None,
            approach: None,
        }
    }
    pub fn signalised(mut self, node: NodeId, approach: Approach) -> Self {
        self.signal_node = Some(node);
        self.approach = Some(approach);
        self
    }
    pub fn length(&self) -> f32 {
        self.points.windows(2).map(|w| w[0].distance(w[1])).sum()
    }
    /// Position + direction at arc-length `s` along the lane.
    pub fn sample(&self, s: f32) -> (Vec3, Vec3) {
        if self.points.len() < 2 {
            return (
                self.points.first().copied().unwrap_or_default(),
                Vec3::new(0.0, 0.0, 1.0),
            );
        }
        let mut remaining = s.max(0.0);
        for w in self.points.windows(2) {
            let seg = w[1] - w[0];
            let len = seg.length();
            if remaining <= len || len < 1e-6 {
                let t = if len > 1e-6 {
                    (remaining / len).min(1.0)
                } else {
                    0.0
                };
                return (w[0].lerp(w[1], t), seg.normalized());
            }
            remaining -= len;
        }
        let n = self.points.len();
        (
            self.points[n - 1],
            (self.points[n - 1] - self.points[n - 2]).normalized(),
        )
    }
    /// Heading (yaw, forward = (sin, 0, cos) as in `perception.rs`)
    /// at arc-length `s`.
    pub fn yaw_at(&self, s: f32) -> f32 {
        let (_, dir) = self.sample(s);
        dir.x.atan2(dir.z)
    }
}

#[derive(Clone, Debug, Default)]
pub struct LaneGraph {
    pub nodes: BTreeMap<NodeId, Vec3>,
    pub lanes: BTreeMap<LaneId, Lane>,
}

impl LaneGraph {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_node(&mut self, id: NodeId, pos: Vec3) {
        self.nodes.insert(id, pos);
    }
    pub fn add_lane(&mut self, lane: Lane) {
        self.lanes.insert(lane.id, lane);
    }
    pub fn outgoing(&self, node: NodeId) -> Vec<LaneId> {
        self.lanes
            .values()
            .filter(|l| l.from == node)
            .map(|l| l.id)
            .collect()
    }
    /// Shortest route (by metres) from lane `start` to any lane
    /// ending at `goal_node`, following successor links (Dijkstra
    /// over lanes; linear-scan frontier — lane graphs are small
    /// and this keeps tie-breaking deterministic).
    pub fn route(&self, start: LaneId, goal_node: NodeId) -> Option<Vec<LaneId>> {
        if !self.lanes.contains_key(&start) {
            return None;
        }
        let mut dist: HashMap<LaneId, f32> = HashMap::new();
        let mut prev: HashMap<LaneId, LaneId> = HashMap::new();
        let mut frontier: Vec<(LaneId, f32)> = vec![(start, 0.0)];
        dist.insert(start, 0.0);
        let mut goal: Option<LaneId> = None;
        while !frontier.is_empty() {
            let (idx, _) = frontier.iter().enumerate().min_by(|a, b| {
                a.1 .1
                    .partial_cmp(&b.1 .1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1 .0.cmp(&b.1 .0))
            })?;
            let (lane_id, d) = frontier.remove(idx);
            if d > *dist.get(&lane_id).unwrap_or(&f32::INFINITY) {
                continue;
            }
            let lane = &self.lanes[&lane_id];
            if lane.to == goal_node {
                goal = Some(lane_id);
                break;
            }
            for &next in &lane.successors {
                if let Some(nl) = self.lanes.get(&next) {
                    let nd = d + nl.length();
                    if nd < *dist.get(&next).unwrap_or(&f32::INFINITY) {
                        dist.insert(next, nd);
                        prev.insert(next, lane_id);
                        frontier.push((next, nd));
                    }
                }
            }
        }
        let mut lane_id = goal?;
        let mut path = vec![lane_id];
        while lane_id != start {
            lane_id = *prev.get(&lane_id)?;
            path.push(lane_id);
        }
        path.reverse();
        Some(path)
    }
}

// ------------------------------------------------------------------- signals

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Approach {
    NorthSouth,
    EastWest,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalPhase {
    NsGreen,
    NsYellow,
    EwGreen,
    EwYellow,
    AllRed,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Light {
    Green,
    Yellow,
    Red,
}

#[derive(Clone, Debug)]
pub struct IntersectionSignal {
    pub node: NodeId,
    pub phase: SignalPhase,
    pub timer: f32,
    pub green_duration: f32,
    pub yellow_duration: f32,
    pub all_red_duration: f32,
    /// Axis that greens after the current all-red interval.
    pending: SignalPhase,
    /// Pedestrian walk window runs with the parallel green; the
    /// flashing-don't-walk tail is `ped_clearance` seconds.
    pub ped_clearance: f32,
}

impl IntersectionSignal {
    pub fn new(node: NodeId) -> Self {
        Self {
            node,
            phase: SignalPhase::NsGreen,
            timer: 0.0,
            green_duration: 18.0,
            yellow_duration: 3.0,
            all_red_duration: 1.0,
            pending: SignalPhase::EwGreen,
            ped_clearance: 6.0,
        }
    }
    fn phase_duration(&self) -> f32 {
        match self.phase {
            SignalPhase::NsGreen | SignalPhase::EwGreen => self.green_duration,
            SignalPhase::NsYellow | SignalPhase::EwYellow => self.yellow_duration,
            SignalPhase::AllRed => self.all_red_duration,
        }
    }
    fn next_phase(&self) -> SignalPhase {
        match self.phase {
            SignalPhase::NsGreen => SignalPhase::NsYellow,
            SignalPhase::NsYellow => SignalPhase::AllRed,
            SignalPhase::AllRed => self.pending,
            SignalPhase::EwGreen => SignalPhase::EwYellow,
            SignalPhase::EwYellow => SignalPhase::AllRed,
        }
    }
    pub fn update(&mut self, dt: f32) {
        self.timer += dt.max(0.0);
        // Guard against zero-duration phases looping forever.
        let mut guard = 0;
        while self.timer >= self.phase_duration().max(1e-4) && guard < 64 {
            self.timer -= self.phase_duration().max(1e-4);
            let leaving = self.phase;
            self.phase = self.next_phase();
            if leaving == SignalPhase::NsYellow {
                self.pending = SignalPhase::EwGreen;
            }
            if leaving == SignalPhase::EwYellow {
                self.pending = SignalPhase::NsGreen;
            }
            guard += 1;
        }
    }
    /// Seconds until `approach` next sees green (0 if green now) —
    /// lets stopped drivers/peds anticipate instead of polling.
    pub fn time_to_green(&self, approach: Approach) -> f32 {
        if self.light_for(approach) == Light::Green {
            return 0.0;
        }
        let remaining = (self.phase_duration() - self.timer).max(0.0);
        match (self.phase, approach) {
            (SignalPhase::AllRed, _) => {
                if (self.pending == SignalPhase::NsGreen) == (approach == Approach::NorthSouth) {
                    remaining
                } else {
                    remaining + self.green_duration + self.yellow_duration + self.all_red_duration
                }
            }
            (SignalPhase::NsYellow, Approach::EastWest)
            | (SignalPhase::EwYellow, Approach::NorthSouth) => remaining + self.all_red_duration,
            // Other axis is green (or this axis yellow): full other cycle first.
            _ => {
                remaining
                    + self.yellow_duration
                    + self.all_red_duration
                    + self.green_duration
                    + self.yellow_duration
                    + self.all_red_duration
            }
        }
    }
    pub fn light_for(&self, approach: Approach) -> Light {
        match (self.phase, approach) {
            (SignalPhase::NsGreen, Approach::NorthSouth) => Light::Green,
            (SignalPhase::NsYellow, Approach::NorthSouth) => Light::Yellow,
            (SignalPhase::EwGreen, Approach::EastWest) => Light::Green,
            (SignalPhase::EwYellow, Approach::EastWest) => Light::Yellow,
            _ => Light::Red,
        }
    }
    /// May a vehicle enter now? Green yes; yellow only if too close
    /// to stop comfortably; red never (emergency handled by caller).
    pub fn may_enter(&self, approach: Approach, distance_m: f32, speed_mps: f32) -> bool {
        match self.light_for(approach) {
            Light::Green => true,
            Light::Yellow => distance_m < speed_mps.max(0.0),
            Light::Red => false,
        }
    }
    /// Pedestrians crossing parallel to `approach`: walk while the
    /// parallel axis is green and not in its clearance tail.
    pub fn ped_may_start_crossing(&self, approach: Approach) -> bool {
        self.light_for(approach) == Light::Green
            && self.timer < (self.green_duration - self.ped_clearance).max(0.0)
    }
}

/// Right-of-way at an unsignalised / all-red intersection.
#[derive(Clone, Copy, Debug)]
pub struct IntersectionClaim {
    pub agent: u64,
    pub arrival_time: f32,
    pub emergency: bool,
    pub has_yield_sign: bool,
    pub turning_left: bool,
}

/// Order claims: emergency, non-yielding, straight-over-left,
/// earliest arrival, then id (deterministic).
pub fn right_of_way_order(claims: &[IntersectionClaim]) -> Vec<u64> {
    let mut sorted: Vec<IntersectionClaim> = claims.to_vec();
    sorted.sort_by(|a, b| {
        b.emergency
            .cmp(&a.emergency)
            .then(a.has_yield_sign.cmp(&b.has_yield_sign))
            .then(a.turning_left.cmp(&b.turning_left))
            .then(
                a.arrival_time
                    .partial_cmp(&b.arrival_time)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
            .then(a.agent.cmp(&b.agent))
    });
    sorted.iter().map(|c| c.agent).collect()
}

// ------------------------------------------------------------ IDM car-following

/// Intelligent Driver Model parameters (Treiber): free-flow term
/// pulls speed to `desired`, interaction term brakes for a leader
/// keeping a speed-dependent desired gap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IdmParams {
    pub max_accel: f32,         // m/s^2 comfortable acceleration a
    pub comfortable_decel: f32, // m/s^2 b
    pub min_gap: f32,           // m standstill gap s0
    pub time_headway: f32,      // s desired time gap T
    pub delta: f32,             // free-flow exponent (4 classic)
    pub max_brake: f32,         // m/s^2 hard clamp on output
}

impl Default for IdmParams {
    fn default() -> Self {
        Self {
            max_accel: 2.2,
            comfortable_decel: 2.8,
            min_gap: 2.0,
            time_headway: 1.4,
            delta: 4.0,
            max_brake: 7.0,
        }
    }
}

/// IDM acceleration. `leader` = (bumper-to-bumper gap m, leader
/// speed m/s). A red light / stop line is modelled by the caller
/// as a stopped leader at the stop-line gap — same maths.
pub fn idm_acceleration(
    speed: f32,
    desired_speed: f32,
    leader: Option<(f32, f32)>,
    p: &IdmParams,
) -> f32 {
    let v = speed.max(0.0);
    let v0 = desired_speed.max(0.1);
    let free = 1.0 - (v / v0).powf(p.delta);
    let mut accel = p.max_accel * free;
    if let Some((gap, leader_speed)) = leader {
        let gap = gap.max(0.1);
        let dv = v - leader_speed.max(0.0); // closing rate
        let s_star = p.min_gap
            + (v * p.time_headway + v * dv / (2.0 * (p.max_accel * p.comfortable_decel).sqrt()))
                .max(0.0);
        accel -= p.max_accel * (s_star / gap) * (s_star / gap);
    }
    clamp(accel, -p.max_brake, p.max_accel)
}

// ------------------------------------------------------------ traffic vehicle

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VehicleState {
    Driving,
    StoppedAtSignal,
    Queued,
    Finished, // route ended / no successor: host despawns
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reaction {
    None,
    Look,
    Startle,
    Flee,
    Cower,
    Honk,
    Brake,
    Swerve,
}

/// A lane-following traffic vehicle. Position is derived from
/// (lane, s); the host places its physics/render body there.
#[derive(Clone, Debug)]
pub struct TrafficVehicle {
    pub id: u64,
    pub lane: LaneId,
    /// Arc-length of the front bumper along the lane.
    pub s: f32,
    pub speed: f32,
    pub length: f32,
    /// Driver personality: desired speed = limit * factor.
    pub desired_speed_factor: f32,
    pub idm: IdmParams,
    /// Planned route (lane ids); empty = pick successors by seed.
    pub route: Vec<LaneId>,
    pub route_index: usize,
    pub state: VehicleState,
    pub emergency: bool,
    seed: u64,
    honk_cooldown: f32,
}

impl TrafficVehicle {
    pub fn new(id: u64, lane: LaneId, s: f32, seed: u64) -> Self {
        // Deterministic driver variation from the seed.
        let f = ((seed ^ id.wrapping_mul(0x9E37_79B9)) % 1000) as f32 / 1000.0;
        Self {
            id,
            lane,
            s,
            speed: 0.0,
            length: 4.4,
            desired_speed_factor: 0.85 + 0.3 * f,
            idm: IdmParams::default(),
            route: Vec::new(),
            route_index: 0,
            state: VehicleState::Driving,
            emergency: false,
            seed,
            honk_cooldown: 0.0,
        }
    }
    pub fn position(&self, graph: &LaneGraph) -> Option<(Vec3, Vec3)> {
        graph.lanes.get(&self.lane).map(|l| l.sample(self.s))
    }
    fn pick_successor(&mut self, lane: &Lane) -> Option<LaneId> {
        if !self.route.is_empty() {
            // Advance along the planned route if it continues here.
            if self.route.get(self.route_index) == Some(&self.lane) {
                self.route_index += 1;
            }
            if let Some(&next) = self.route.get(self.route_index) {
                if lane.successors.contains(&next) {
                    return Some(next);
                }
            }
            if self.route_index >= self.route.len() {
                return None; // arrived
            }
        }
        if lane.successors.is_empty() {
            return None;
        }
        self.seed = self
            .seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let idx = ((self.seed >> 33) as usize) % lane.successors.len();
        Some(lane.successors[idx])
    }

    /// Advance one tick. `leader` = (gap m, leader speed) for the
    /// vehicle ahead on this lane (host finds it; see
    /// `leader_for`). `signals` keyed by node id. Returns a
    /// reaction event (brake/honk) for audio/animation.
    pub fn update(
        &mut self,
        graph: &LaneGraph,
        signals: &BTreeMap<NodeId, IntersectionSignal>,
        leader: Option<(f32, f32)>,
        dt: f32,
        counters: &mut CrowdCostCounters,
    ) -> Reaction {
        counters.vehicle_updates += 1;
        if self.state == VehicleState::Finished || dt <= 0.0 {
            return Reaction::None;
        }
        self.honk_cooldown = (self.honk_cooldown - dt).max(0.0);
        let Some(lane) = graph.lanes.get(&self.lane) else {
            self.state = VehicleState::Finished;
            return Reaction::None;
        };
        let lane_len = lane.length();
        let desired = lane.speed_limit_mps * self.desired_speed_factor;

        // Signal stop line as a virtual stopped leader.
        let mut effective_leader = leader;
        let mut stopped_for_signal = false;
        if !self.emergency {
            if let (Some(node), Some(approach)) = (lane.signal_node, lane.approach) {
                if let Some(signal) = signals.get(&node) {
                    let dist_to_line = lane_len - self.s;
                    // Only obey before the line; once in the box, clear it.
                    if dist_to_line > 0.0 && !signal.may_enter(approach, dist_to_line, self.speed) {
                        let gap = dist_to_line.max(0.1);
                        effective_leader = Some(match effective_leader {
                            Some((g, v)) if g < gap => (g, v),
                            _ => (gap, 0.0),
                        });
                        stopped_for_signal = true;
                    }
                }
            }
        }

        counters.idm_evaluations += 1;
        let accel = idm_acceleration(self.speed, desired, effective_leader, &self.idm);
        self.speed = (self.speed + accel * dt).max(0.0);
        // Never overrun a leader/stop line within the tick.
        if let Some((gap, leader_speed)) = effective_leader {
            let max_advance = gap + leader_speed * dt - 0.3;
            if self.speed * dt > max_advance.max(0.0) && gap < 30.0 {
                self.speed = (max_advance.max(0.0) / dt).min(self.speed);
            }
        }
        self.s += self.speed * dt;

        self.state = if self.speed < 0.15 && stopped_for_signal {
            VehicleState::StoppedAtSignal
        } else if self.speed < 0.15 && leader.is_some() {
            VehicleState::Queued
        } else {
            VehicleState::Driving
        };

        // Lane transition (possibly several short lanes per tick).
        let mut guard = 0;
        loop {
            let Some(cur) = graph.lanes.get(&self.lane) else {
                self.state = VehicleState::Finished;
                break;
            };
            let cur_len = cur.length();
            if self.s < cur_len || guard >= 8 {
                break;
            }
            let overshoot = self.s - cur_len;
            match self.pick_successor(cur) {
                Some(next) => {
                    self.lane = next;
                    self.s = overshoot;
                    counters.lane_transitions += 1;
                }
                None => {
                    self.s = cur_len;
                    self.speed = 0.0;
                    self.state = VehicleState::Finished;
                    break;
                }
            }
            guard += 1;
        }

        // Reactions: hard braking, or honking at a stalled leader.
        let reaction = if accel < -3.5 && self.speed > 2.0 {
            Reaction::Brake
        } else if self.state == VehicleState::Queued
            && self.honk_cooldown <= 0.0
            && leader.map_or(false, |(_, v)| v < 0.1)
        {
            self.honk_cooldown = 4.0;
            Reaction::Honk
        } else {
            Reaction::None
        };
        if reaction != Reaction::None {
            counters.reactions_emitted += 1;
        }
        reaction
    }
}

/// Leader (gap, speed) for `vehicle` among `vehicles` on the same
/// lane: nearest front-bumper ahead, gap bumper-to-bumper.
pub fn leader_for(vehicle: &TrafficVehicle, vehicles: &[TrafficVehicle]) -> Option<(f32, f32)> {
    let mut best: Option<(f32, f32)> = None;
    for other in vehicles {
        if other.id == vehicle.id || other.lane != vehicle.lane {
            continue;
        }
        let gap = (other.s - other.length) - vehicle.s;
        if gap > -other.length && best.map_or(true, |(g, _)| gap < g) {
            best = Some((gap.max(0.1), other.speed));
        }
    }
    best
}

// ------------------------------------------- density + identity persistence

/// Persistent identity of a traffic/pedestrian agent. Survives
/// despawn so the same car (model, colour, driver, damage) reappears
/// when the player returns — crowds must not visibly reshuffle.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentIdentity {
    pub id: u64,
    pub model: u32,
    pub colour: u32,
    pub driver_seed: u64,
    pub damage: f32,
    pub route_progress_m: f32,
    pub home: Vec3,
}

impl AgentIdentity {
    /// Deterministic identity from a seed (splitmix64).
    pub fn from_seed(id: u64, seed: u64, home: Vec3) -> Self {
        let mut s = seed ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next = move || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            id,
            model: (next() % 24) as u32,
            colour: (next() % 16) as u32,
            driver_seed: next(),
            damage: 0.0,
            route_progress_m: 0.0,
            home,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DensityManager {
    pub spawn_radius: f32,
    pub despawn_radius: f32,
    pub max_active: usize,
    pub active: BTreeMap<u64, AgentIdentity>,
    pub dormant: BTreeMap<u64, AgentIdentity>,
}

impl DensityManager {
    pub fn new(spawn_radius: f32, despawn_radius: f32, max_active: usize) -> Self {
        Self {
            spawn_radius,
            despawn_radius: despawn_radius.max(spawn_radius + 1.0),
            max_active,
            active: BTreeMap::new(),
            dormant: BTreeMap::new(),
        }
    }
    pub fn from_config(cfg: &CrowdTrafficConfig, vehicles: bool) -> Self {
        Self::new(
            cfg.spawn_radius,
            cfg.despawn_radius,
            if vehicles {
                cfg.effective_max_vehicles()
            } else {
                cfg.effective_max_pedestrians()
            },
        )
    }
    /// Reconcile the active set with the player position.
    /// `candidates` are (id, position, seed) spawn points the world
    /// offers this tick. Returns (spawned, despawned); despawning
    /// stores identity, respawning restores the same identity.
    pub fn update(
        &mut self,
        player: Vec3,
        candidates: &[(u64, Vec3, u64)],
        positions: &HashMap<u64, Vec3>,
        counters: &mut CrowdCostCounters,
    ) -> (Vec<u64>, Vec<u64>) {
        let mut despawned = Vec::new();
        let to_despawn: Vec<u64> = self
            .active
            .keys()
            .copied()
            .filter(|id| {
                positions
                    .get(id)
                    .map_or(false, |p| p.distance(player) > self.despawn_radius)
            })
            .collect();
        for id in to_despawn {
            if let Some(identity) = self.active.remove(&id) {
                self.dormant.insert(id, identity);
                despawned.push(id);
            }
        }
        counters.despawns += despawned.len() as u64;
        // Nearest candidates first so the cap keeps the closest.
        let mut sorted: Vec<(u64, Vec3, u64)> = candidates.to_vec();
        sorted.sort_by(|a, b| {
            a.1.distance(player)
                .partial_cmp(&b.1.distance(player))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        let mut spawned = Vec::new();
        for (id, pos, seed) in sorted {
            if self.active.len() >= self.max_active {
                break;
            }
            if self.active.contains_key(&id) || pos.distance(player) > self.spawn_radius {
                continue;
            }
            let identity = self
                .dormant
                .remove(&id)
                .unwrap_or_else(|| AgentIdentity::from_seed(id, seed, pos));
            self.active.insert(id, identity);
            spawned.push(id);
        }
        counters.spawns += spawned.len() as u64;
        (spawned, despawned)
    }
    pub fn identity(&self, id: u64) -> Option<&AgentIdentity> {
        self.active.get(&id).or_else(|| self.dormant.get(&id))
    }
}

// ------------------------------------------------------------ crowd LOD brain

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrainLod {
    Full,
    Simplified,
    Statistical,
    Dormant,
}

impl BrainLod {
    pub fn for_distance(distance_m: f32, cfg: &CrowdTrafficConfig) -> Self {
        if distance_m < cfg.full_brain_radius {
            Self::Full
        } else if distance_m < cfg.simplified_brain_radius {
            Self::Simplified
        } else if distance_m < cfg.statistical_brain_radius {
            Self::Statistical
        } else {
            Self::Dormant
        }
    }
    /// Seconds between brain ticks at this LOD (budget lever).
    pub fn tick_interval(&self, cfg: &CrowdTrafficConfig) -> f32 {
        let base = match self {
            Self::Full => 0.05,
            Self::Simplified => 0.25,
            Self::Statistical => 1.0,
            Self::Dormant => return f32::INFINITY,
        };
        base * cfg.brain_interval_scale.max(0.1)
    }
    /// Statistical agents move along their route without steering
    /// or reactions; Full/Simplified perceive and react.
    pub fn perceives_threats(&self) -> bool {
        matches!(self, Self::Full | Self::Simplified)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PedState {
    Walking,
    Idle,
    Fleeing,
    Cowering,
    Crossing,
    Looking, // startled/attentive, not yet fleeing
}

/// A threat stimulus: position, radius, and how alarming it is
/// (gunshot 1.0, speeding car 0.6, honk 0.2).
#[derive(Clone, Copy, Debug)]
pub struct Threat {
    pub position: Vec3,
    pub radius: f32,
    pub severity: f32,
}

#[derive(Clone, Debug)]
pub struct Pedestrian {
    pub id: u64,
    pub position: Vec3,
    pub velocity: Vec3,
    pub goal: Vec3,
    pub state: PedState,
    pub panic: f32, // 0..1
    pub walk_speed: f32,
    tick_accumulator: f32,
}

impl Pedestrian {
    pub fn new(id: u64, position: Vec3, goal: Vec3) -> Self {
        Self {
            id,
            position,
            velocity: Vec3::ZERO,
            goal,
            state: PedState::Walking,
            panic: 0.0,
            walk_speed: 1.4,
            tick_accumulator: 0.0,
        }
    }

    /// Reaction implied by current panic / threat proximity.
    pub fn reaction(&self, threat: Option<Threat>) -> Reaction {
        if self.panic > 0.75 {
            Reaction::Cower
        } else if self.panic > 0.3 {
            Reaction::Flee
        } else if threat.map_or(false, |t| self.position.distance(t.position) < t.radius) {
            if self.panic > 0.12 {
                Reaction::Startle
            } else {
                Reaction::Look
            }
        } else {
            Reaction::None
        }
    }

    /// Advance. `neighbours` (XZ positions+velocities) feed RVO
    /// avoidance at Full LOD when the config enables it. Returns
    /// the reaction to surface (animation/audio), if any changed
    /// this tick.
    pub fn update(
        &mut self,
        dt: f32,
        player_distance: f32,
        threat: Option<Threat>,
        neighbours: &[AvoidAgent],
        cfg: &CrowdTrafficConfig,
        counters: &mut CrowdCostCounters,
    ) -> Reaction {
        let lod = BrainLod::for_distance(player_distance, cfg);
        if lod == BrainLod::Dormant {
            counters.ped_dormant_skips += 1;
            return Reaction::None;
        }
        self.tick_accumulator += dt.max(0.0);
        if self.tick_accumulator < lod.tick_interval(cfg) {
            // Still integrate motion between brain ticks.
            self.position = self.position + self.velocity * dt.max(0.0);
            return Reaction::None;
        }
        let step = self.tick_accumulator;
        self.tick_accumulator = 0.0;
        if lod == BrainLod::Statistical {
            counters.ped_statistical_ticks += 1;
        } else {
            counters.ped_brain_ticks += 1;
        }

        let before = self.reaction(threat);
        if lod.perceives_threats() {
            if let Some(t) = threat {
                let d = self.position.distance(t.position);
                if d < t.radius && t.radius > 0.0 {
                    self.panic =
                        clamp01(self.panic + (1.0 - d / t.radius) * 1.5 * clamp01(t.severity));
                }
            }
        }
        self.panic = clamp01(self.panic - step * 0.08); // calm slowly

        self.state = if self.panic > 0.75 {
            PedState::Cowering
        } else if self.panic > 0.3 {
            PedState::Fleeing
        } else if self.panic > 0.12 && threat.is_some() {
            PedState::Looking
        } else if self.position.distance(self.goal) < 1.0 {
            PedState::Idle
        } else if self.state == PedState::Crossing {
            PedState::Crossing // host clears when across
        } else {
            PedState::Walking
        };

        self.velocity = match self.state {
            PedState::Walking | PedState::Crossing => {
                horizontal(self.goal - self.position).normalized() * self.walk_speed
            }
            PedState::Fleeing => {
                let away = threat
                    .map(|t| horizontal(self.position - t.position).normalized())
                    .unwrap_or_else(|| horizontal(self.position - self.goal).normalized());
                away * self.walk_speed * (1.6 + self.panic)
            }
            PedState::Idle | PedState::Cowering | PedState::Looking => Vec3::ZERO,
        };

        // Full-LOD local avoidance around the desired velocity.
        if lod == BrainLod::Full && cfg.pedestrian_avoidance && !neighbours.is_empty() {
            let me = AvoidAgent {
                pos: Vec2::new(self.position.x, self.position.z),
                vel: Vec2::new(self.velocity.x, self.velocity.z),
                radius: 0.35,
                max_speed: self.walk_speed * 2.6,
                pref_vel: Vec2::new(self.velocity.x, self.velocity.z),
            };
            let chosen = choose_velocity(&me, neighbours, 2.0);
            counters.avoidance_solves += 1;
            self.velocity = Vec3::new(chosen.x, 0.0, chosen.y);
        }

        self.position = self.position + self.velocity * step;
        let after = self.reaction(threat);
        if after != before && after != Reaction::None {
            counters.reactions_emitted += 1;
            after
        } else {
            Reaction::None
        }
    }
}

// ------------------------------------------------------- wanted / escalation

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseTier {
    None,
    Patrol,     // 1 star: nearest unit investigates
    Pursuit,    // 2: active chase
    Roadblocks, // 3
    AirSupport, // 4: helicopter
    Maximum,    // 5: everything
}

#[derive(Clone, Debug)]
pub struct WantedSystem {
    /// Continuous heat; displayed stars = ceil, capped.
    pub heat: f32,
    pub max_stars: u32,
    pub last_seen_position: Vec3,
    pub time_since_seen: f32,
    pub seen: bool,
    /// Seconds unseen (and outside search radius) to lose one star.
    pub decay_seconds_per_star: f32,
}

impl Default for WantedSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl WantedSystem {
    pub fn new() -> Self {
        Self {
            heat: 0.0,
            max_stars: 5,
            last_seen_position: Vec3::ZERO,
            time_since_seen: 0.0,
            seen: false,
            decay_seconds_per_star: 25.0,
        }
    }
    pub fn stars(&self) -> u32 {
        if self.heat <= 0.0 {
            0
        } else {
            (self.heat.ceil() as u32).min(self.max_stars)
        }
    }
    pub fn tier(&self) -> ResponseTier {
        match self.stars() {
            0 => ResponseTier::None,
            1 => ResponseTier::Patrol,
            2 => ResponseTier::Pursuit,
            3 => ResponseTier::Roadblocks,
            4 => ResponseTier::AirSupport,
            _ => ResponseTier::Maximum,
        }
    }
    /// Crime severity in stars (speeding 0.3, hit-and-run 1,
    /// shooting 2...). Witnessed adds full heat; unwitnessed a
    /// fraction. Returns stars before/after for HUD escalation.
    pub fn commit_crime(&mut self, severity: f32, witnessed: bool, at: Vec3) -> (u32, u32) {
        let before = self.stars();
        let added = severity.max(0.0) * if witnessed { 1.0 } else { 0.35 };
        self.heat = clamp(self.heat + added, 0.0, self.max_stars as f32);
        if witnessed {
            self.seen = true;
            self.last_seen_position = at;
            self.time_since_seen = 0.0;
        }
        (before, self.stars())
    }
    pub fn report_seen(&mut self, at: Vec3) {
        if self.heat > 0.0 {
            self.seen = true;
            self.last_seen_position = at;
            self.time_since_seen = 0.0;
        }
    }
    /// Search radius grows with stars and time since seen (police
    /// fan out), capped so escape stays possible.
    pub fn search_radius(&self) -> f32 {
        if self.heat <= 0.0 {
            return 0.0;
        }
        (60.0 + 45.0 * self.stars() as f32 + self.time_since_seen * 2.5).min(600.0)
    }
    pub fn desired_pursuers(&self) -> usize {
        match self.stars() {
            0 => 0,
            1 => 1,
            2 => 3,
            3 => 5,
            4 => 8,
            _ => 12,
        }
    }
    pub fn roadblocks_allowed(&self) -> bool {
        self.stars() >= 3
    }
    pub fn helicopter_allowed(&self) -> bool {
        self.stars() >= 4
    }
    /// Advance escape logic. Heat decays only while unseen AND
    /// outside the search radius. True on the tick of full escape.
    pub fn update(&mut self, dt: f32, player_pos: Vec3, police_can_see: bool) -> bool {
        if self.heat <= 0.0 {
            self.seen = false;
            return false;
        }
        if police_can_see {
            self.report_seen(player_pos);
            return false;
        }
        self.seen = false;
        self.time_since_seen += dt.max(0.0);
        let outside = player_pos.distance(self.last_seen_position) > self.search_radius();
        if outside {
            let before = self.heat;
            self.heat = (self.heat - dt.max(0.0) / self.decay_seconds_per_star).max(0.0);
            if before > 0.0 && self.heat == 0.0 {
                self.time_since_seen = 0.0;
                return true;
            }
        }
        false
    }
}

/// Pursuit steering: intercept point from target velocity,
/// acceleration clamped, arrival slowdown (no orbiting/ramming).
pub fn pursuit_steering(
    unit_pos: Vec3,
    unit_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    max_speed: f32,
    max_accel: f32,
) -> Vec3 {
    let to_target = target_pos - unit_pos;
    let distance = to_target.length();
    let closing = (unit_vel - target_vel).dot(to_target.normalized()).max(1.0);
    let lead = clamp(distance / closing, 0.0, 2.5);
    let intercept = target_pos + target_vel * lead;
    let desired_dir = (intercept - unit_pos).normalized();
    let desired_speed = if distance < 8.0 {
        target_vel.length() + (max_speed - target_vel.length()) * (distance / 8.0)
    } else {
        max_speed
    };
    let desired_vel = desired_dir * desired_speed.max(0.0);
    let accel = desired_vel - unit_vel;
    let len = accel.length();
    if len > max_accel && len > 1e-6 {
        accel * (max_accel / len)
    } else {
        accel
    }
}

/// Bounded queue of recent crimes for HUD / police radio.
#[derive(Clone, Debug, Default)]
pub struct CrimeLog {
    pub entries: VecDeque<(f32, String)>,
}
impl CrimeLog {
    pub fn record(&mut self, time: f32, what: &str) {
        self.entries.push_back((time, what.to_string()));
        while self.entries.len() > 32 {
            self.entries.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_graph() -> LaneGraph {
        // Square 0->1->2->3->0 with diagonal shortcut lane 4 (1->3).
        let mut g = LaneGraph::new();
        g.add_node(0, Vec3::new(0.0, 0.0, 0.0));
        g.add_node(1, Vec3::new(100.0, 0.0, 0.0));
        g.add_node(2, Vec3::new(100.0, 0.0, 100.0));
        g.add_node(3, Vec3::new(0.0, 0.0, 100.0));
        g.add_lane(Lane::new(
            0,
            0,
            1,
            vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(100.0, 0.0, 0.0)],
            13.0,
            vec![1, 4],
        ));
        g.add_lane(Lane::new(
            1,
            1,
            2,
            vec![Vec3::new(100.0, 0.0, 0.0), Vec3::new(100.0, 0.0, 100.0)],
            13.0,
            vec![2],
        ));
        g.add_lane(Lane::new(
            2,
            2,
            3,
            vec![Vec3::new(100.0, 0.0, 100.0), Vec3::new(0.0, 0.0, 100.0)],
            13.0,
            vec![3],
        ));
        g.add_lane(Lane::new(
            3,
            3,
            0,
            vec![Vec3::new(0.0, 0.0, 100.0), Vec3::new(0.0, 0.0, 0.0)],
            13.0,
            vec![0],
        ));
        g.add_lane(Lane::new(
            4,
            1,
            3,
            vec![Vec3::new(100.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 100.0)],
            13.0,
            vec![3],
        ));
        g
    }

    #[test]
    fn lane_sample_length_yaw() {
        let g = grid_graph();
        assert_eq!(g.lanes[&0].length(), 100.0);
        let (pos, dir) = g.lanes[&0].sample(25.0);
        assert_eq!(pos, Vec3::new(25.0, 0.0, 0.0));
        assert_eq!(dir, Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(g.lanes[&0].sample(10_000.0).0, Vec3::new(100.0, 0.0, 0.0));
        // +X heading: yaw = atan2(1, 0) = pi/2.
        assert!((g.lanes[&0].yaw_at(0.0) - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
    }

    #[test]
    fn route_prefers_shortcut() {
        let g = grid_graph();
        assert_eq!(g.route(0, 3).expect("route"), vec![0, 4]);
        assert!(g.route(0, 99).is_none());
        assert!(g.route(99, 3).is_none());
    }

    #[test]
    fn signal_cycles_both_axes_with_all_red() {
        let mut s = IntersectionSignal::new(7);
        assert_eq!(s.light_for(Approach::NorthSouth), Light::Green);
        assert_eq!(s.light_for(Approach::EastWest), Light::Red);
        assert_eq!(s.time_to_green(Approach::NorthSouth), 0.0);
        assert!(s.time_to_green(Approach::EastWest) > 18.0);
        s.update(18.0);
        assert_eq!(s.light_for(Approach::NorthSouth), Light::Yellow);
        s.update(3.0);
        assert_eq!(s.phase, SignalPhase::AllRed);
        assert!(!s.may_enter(Approach::NorthSouth, 0.0, 10.0));
        assert!(!s.may_enter(Approach::EastWest, 0.0, 10.0));
        s.update(1.0);
        assert_eq!(s.light_for(Approach::EastWest), Light::Green);
        s.update(22.0);
        assert_eq!(s.light_for(Approach::NorthSouth), Light::Green);
    }

    #[test]
    fn yellow_entry_and_ped_window() {
        let mut s = IntersectionSignal::new(1);
        assert!(s.ped_may_start_crossing(Approach::NorthSouth));
        s.update(13.0); // into clearance tail (18-6=12)
        assert!(!s.ped_may_start_crossing(Approach::NorthSouth));
        s.update(5.0); // NS yellow
        assert!(s.may_enter(Approach::NorthSouth, 5.0, 13.0));
        assert!(!s.may_enter(Approach::NorthSouth, 40.0, 13.0));
    }

    #[test]
    fn right_of_way_ordering() {
        let claims = vec![
            IntersectionClaim {
                agent: 1,
                arrival_time: 1.0,
                emergency: false,
                has_yield_sign: false,
                turning_left: true,
            },
            IntersectionClaim {
                agent: 2,
                arrival_time: 2.0,
                emergency: false,
                has_yield_sign: false,
                turning_left: false,
            },
            IntersectionClaim {
                agent: 3,
                arrival_time: 5.0,
                emergency: true,
                has_yield_sign: false,
                turning_left: false,
            },
            IntersectionClaim {
                agent: 4,
                arrival_time: 0.5,
                emergency: false,
                has_yield_sign: true,
                turning_left: false,
            },
        ];
        assert_eq!(right_of_way_order(&claims), vec![3, 2, 1, 4]);
    }

    #[test]
    fn idm_free_flow_and_braking() {
        let p = IdmParams::default();
        // Below desired, no leader: accelerate; at desired: ~0.
        assert!(idm_acceleration(5.0, 13.0, None, &p) > 1.0);
        assert!(idm_acceleration(13.0, 13.0, None, &p).abs() < 1e-4);
        assert!(idm_acceleration(16.0, 13.0, None, &p) < 0.0);
        // Close stopped leader: hard brake, clamped.
        let a = idm_acceleration(13.0, 13.0, Some((5.0, 0.0)), &p);
        assert!(a < -3.0 && a >= -p.max_brake, "{a}");
        // Comfortable gap behind same-speed leader: gentle.
        let a = idm_acceleration(10.0, 13.0, Some((40.0, 10.0)), &p);
        assert!(a > -0.5, "{a}");
        // Equilibrium gap: braking grows monotonically as gap shrinks.
        let far = idm_acceleration(10.0, 13.0, Some((30.0, 8.0)), &p);
        let near = idm_acceleration(10.0, 13.0, Some((10.0, 8.0)), &p);
        assert!(near < far);
    }

    #[test]
    fn vehicle_follows_lane_route_and_finishes() {
        let g = grid_graph();
        let signals = BTreeMap::new();
        let mut counters = CrowdCostCounters::default();
        let mut car = TrafficVehicle::new(1, 0, 0.0, 42);
        car.route = vec![0, 4, 3];
        car.speed = 10.0;
        for _ in 0..60 * 60 {
            car.update(&g, &signals, None, 1.0 / 60.0, &mut counters);
            if car.state == VehicleState::Finished {
                break;
            }
        }
        assert_eq!(car.state, VehicleState::Finished);
        assert_eq!(car.lane, 3);
        assert!(counters.lane_transitions >= 2);
        assert!(counters.vehicle_updates > 100);
        assert!(counters.work_units() > 0);
    }

    #[test]
    fn vehicle_stops_at_red_and_goes_on_green() {
        let mut g = LaneGraph::new();
        g.add_node(0, Vec3::ZERO);
        g.add_node(1, Vec3::new(100.0, 0.0, 0.0));
        g.add_node(2, Vec3::new(200.0, 0.0, 0.0));
        g.add_lane(
            Lane::new(
                0,
                0,
                1,
                vec![Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)],
                13.0,
                vec![1],
            )
            .signalised(1, Approach::EastWest),
        );
        g.add_lane(Lane::new(
            1,
            1,
            2,
            vec![Vec3::new(100.0, 0.0, 0.0), Vec3::new(200.0, 0.0, 0.0)],
            13.0,
            vec![],
        ));
        // Signal starts NS green => EW approach is red.
        let mut signals = BTreeMap::new();
        signals.insert(1, IntersectionSignal::new(1));
        let mut counters = CrowdCostCounters::default();
        let mut car = TrafficVehicle::new(1, 0, 60.0, 7);
        car.speed = 12.0;
        for _ in 0..60 * 15 {
            car.update(&g, &signals, None, 1.0 / 60.0, &mut counters);
        }
        assert_eq!(car.lane, 0, "held at red, s={}", car.s);
        assert!(
            car.s <= 100.0 && car.s > 90.0,
            "stopped near line s={}",
            car.s
        );
        assert_eq!(car.state, VehicleState::StoppedAtSignal);
        // Cycle to EW green and let it through.
        signals.get_mut(&1).unwrap().update(22.0);
        assert_eq!(signals[&1].light_for(Approach::EastWest), Light::Green);
        for _ in 0..60 * 20 {
            car.update(&g, &signals, None, 1.0 / 60.0, &mut counters);
            if car.lane == 1 {
                break;
            }
        }
        assert_eq!(car.lane, 1, "crossed on green");
    }

    #[test]
    fn vehicle_queues_behind_leader_without_overlap() {
        let g = grid_graph();
        let signals = BTreeMap::new();
        let mut counters = CrowdCostCounters::default();
        let mut cars = vec![
            TrafficVehicle::new(1, 0, 50.0, 1), // stopped leader
            TrafficVehicle::new(2, 0, 20.0, 2),
        ];
        cars[1].speed = 12.0;
        for _ in 0..60 * 20 {
            let leader = leader_for(&cars[1], &cars);
            let (head, tail) = cars.split_at_mut(1);
            tail[0].update(&g, &signals, leader, 1.0 / 60.0, &mut counters);
            let _ = head;
        }
        let gap = (cars[0].s - cars[0].length) - cars[1].s;
        assert!(gap > 0.5 && gap < 6.0, "queued at IDM gap, gap={gap}");
        assert!(cars[1].speed < 0.5);
        assert_eq!(cars[1].state, VehicleState::Queued);
    }

    #[test]
    fn density_spawn_despawn_preserves_identity() {
        let mut dm = DensityManager::new(100.0, 150.0, 10);
        let mut counters = CrowdCostCounters::default();
        let candidates = vec![(42u64, Vec3::new(50.0, 0.0, 0.0), 7u64)];
        let (spawned, _) = dm.update(Vec3::ZERO, &candidates, &HashMap::new(), &mut counters);
        assert_eq!(spawned, vec![42]);
        let original = dm.identity(42).unwrap().clone();
        dm.active.get_mut(&42).unwrap().damage = 0.6;
        let far: HashMap<u64, Vec3> = [(42, Vec3::new(500.0, 0.0, 0.0))].into_iter().collect();
        let (_, despawned) = dm.update(Vec3::ZERO, &[], &far, &mut counters);
        assert_eq!(despawned, vec![42]);
        let (spawned2, _) = dm.update(Vec3::ZERO, &candidates, &HashMap::new(), &mut counters);
        assert_eq!(spawned2, vec![42]);
        let restored = dm.identity(42).unwrap();
        assert_eq!(restored.model, original.model);
        assert_eq!(restored.colour, original.colour);
        assert_eq!(restored.damage, 0.6);
        assert_eq!(counters.spawns, 2);
        assert_eq!(counters.despawns, 1);
    }

    #[test]
    fn density_hysteresis_cap_and_config() {
        let cfg = CrowdTrafficConfig::for_tier(0);
        assert!(cfg.effective_max_vehicles() < CrowdTrafficConfig::for_tier(2).max_vehicles);
        let mut pressured = CrowdTrafficConfig::for_tier(2);
        pressured.apply_pressure(1.0);
        assert!(pressured.density_scale < 1.0);
        assert!(pressured.brain_interval_scale > 1.0);
        assert!(pressured.full_brain_radius < 40.0);

        let mut dm = DensityManager::new(100.0, 150.0, 2);
        let mut counters = CrowdCostCounters::default();
        let candidates: Vec<(u64, Vec3, u64)> = (0..5)
            .map(|i| (i, Vec3::new(10.0 + i as f32 * 10.0, 0.0, 0.0), 1))
            .collect();
        let (spawned, _) = dm.update(Vec3::ZERO, &candidates, &HashMap::new(), &mut counters);
        assert_eq!(spawned, vec![0, 1], "cap keeps nearest two");
        let pos: HashMap<u64, Vec3> = [
            (0, Vec3::new(120.0, 0.0, 0.0)),
            (1, Vec3::new(120.0, 0.0, 0.0)),
        ]
        .into_iter()
        .collect();
        let (_, despawned) = dm.update(Vec3::ZERO, &[], &pos, &mut counters);
        assert!(despawned.is_empty(), "hysteresis band: no thrash");
    }

    #[test]
    fn identity_from_seed_is_deterministic() {
        let a = AgentIdentity::from_seed(9, 123, Vec3::ZERO);
        let b = AgentIdentity::from_seed(9, 123, Vec3::ZERO);
        let c = AgentIdentity::from_seed(10, 123, Vec3::ZERO);
        assert_eq!(a, b);
        assert_ne!(a.driver_seed, c.driver_seed);
    }

    #[test]
    fn crowd_lod_bands_and_brain_budget() {
        let cfg = CrowdTrafficConfig::default();
        assert_eq!(BrainLod::for_distance(10.0, &cfg), BrainLod::Full);
        assert_eq!(BrainLod::for_distance(80.0, &cfg), BrainLod::Simplified);
        assert_eq!(BrainLod::for_distance(200.0, &cfg), BrainLod::Statistical);
        assert_eq!(BrainLod::for_distance(900.0, &cfg), BrainLod::Dormant);
        assert!(BrainLod::Full.tick_interval(&cfg) < BrainLod::Statistical.tick_interval(&cfg));
        let mut counters = CrowdCostCounters::default();
        let mut ped = Pedestrian::new(1, Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0));
        ped.update(0.016, 900.0, None, &[], &cfg, &mut counters);
        assert_eq!(ped.position, Vec3::ZERO);
        assert_eq!(counters.ped_dormant_skips, 1);
    }

    #[test]
    fn pedestrian_flees_threat_then_calms() {
        let cfg = CrowdTrafficConfig::default();
        let mut counters = CrowdCostCounters::default();
        let mut ped = Pedestrian::new(1, Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0));
        let threat = Threat {
            position: Vec3::new(3.0, 0.0, 0.0),
            radius: 12.0,
            severity: 1.0,
        };
        let mut saw_reaction = false;
        for _ in 0..10 {
            if ped.update(0.05, 10.0, Some(threat), &[], &cfg, &mut counters) != Reaction::None {
                saw_reaction = true;
            }
        }
        assert!(saw_reaction);
        assert!(matches!(ped.state, PedState::Fleeing | PedState::Cowering));
        assert!(ped.velocity.x < 0.0 || ped.state == PedState::Cowering);
        for _ in 0..400 {
            ped.update(0.05, 10.0, None, &[], &cfg, &mut counters);
        }
        assert_eq!(ped.state, PedState::Walking);
        assert!(ped.panic < 0.3);
        assert!(counters.ped_brain_ticks > 0);
    }

    #[test]
    fn statistical_pedestrian_ignores_threats_but_moves() {
        let cfg = CrowdTrafficConfig::default();
        let mut counters = CrowdCostCounters::default();
        let mut ped = Pedestrian::new(1, Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0));
        let threat = Threat {
            position: Vec3::new(1.0, 0.0, 0.0),
            radius: 20.0,
            severity: 1.0,
        };
        for _ in 0..20 {
            ped.update(0.1, 200.0, Some(threat), &[], &cfg, &mut counters);
        }
        assert_eq!(ped.panic, 0.0);
        assert_eq!(ped.state, PedState::Walking);
        assert!(ped.position.x > 0.0, "statistical agents still travel");
        assert!(counters.ped_statistical_ticks > 0);
    }

    #[test]
    fn wanted_escalates_tiers_and_escapes() {
        let mut w = WantedSystem::new();
        assert_eq!(w.commit_crime(1.0, true, Vec3::ZERO), (0, 1));
        assert_eq!(w.tier(), ResponseTier::Patrol);
        assert_eq!(w.commit_crime(2.0, true, Vec3::ZERO), (1, 3));
        assert_eq!(w.tier(), ResponseTier::Roadblocks);
        assert!(w.roadblocks_allowed() && !w.helicopter_allowed());
        assert_eq!(w.desired_pursuers(), 5);
        w.update(10.0, Vec3::ZERO, true);
        assert_eq!(w.stars(), 3, "seen: no decay");
        w.update(10.0, Vec3::new(10.0, 0.0, 0.0), false);
        assert_eq!(w.stars(), 3, "inside search radius: no decay");
        let mut escaped = false;
        for _ in 0..200 {
            if w.update(1.0, Vec3::new(5000.0, 0.0, 0.0), false) {
                escaped = true;
                break;
            }
        }
        assert!(escaped && w.stars() == 0 && w.tier() == ResponseTier::None);
    }

    #[test]
    fn unwitnessed_crime_less_heat_radius_grows() {
        let mut w = WantedSystem::new();
        w.commit_crime(2.0, false, Vec3::ZERO);
        assert!(w.heat < 1.0 && !w.seen);
        let r1 = w.search_radius();
        w.update(20.0, Vec3::new(10.0, 0.0, 0.0), false);
        assert!(w.search_radius() > r1);
        w.commit_crime(10.0, true, Vec3::ZERO);
        assert_eq!(w.stars(), 5);
        assert_eq!(w.tier(), ResponseTier::Maximum);
        assert!(w.helicopter_allowed());
    }

    #[test]
    fn pursuit_steering_intercepts_and_clamps() {
        let accel = pursuit_steering(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 50.0),
            Vec3::new(10.0, 0.0, 0.0),
            30.0,
            8.0,
        );
        assert!(accel.length() <= 8.0 + 1e-4);
        assert!(accel.x > 0.0 && accel.z > 0.0, "leads target {accel:?}");
        let close = pursuit_steering(
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 25.0),
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(0.0, 0.0, 5.0),
            30.0,
            100.0,
        );
        assert!(close.z < 0.0, "brakes to match speed {close:?}");
    }
}
