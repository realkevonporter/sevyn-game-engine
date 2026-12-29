//! Networking logic layer: client prediction + server
//! reconciliation (input ring), snapshot delta codec, interest
//! management grid, dedicated-server tick + authority validation,
//! and the NAT-traversal / relay session state machine.
//!
//! Ported/adapted from the gameplay-tools-net draft
//! `networking.rs` into engine conventions (`crate::math3`).
//! Sockets stay with the host: `net.rs` owns UDP/TCP transport
//! and its packet codec; everything here is deterministic state
//! machinery over bytes/inputs the host moves, unit-testable
//! without a network. NAT/relay here is the decision + session
//! FSM only — candidate gathering, hole-punch probes and relay
//! allocation are host/transport actions driven by its state,
//! and no relay infrastructure is implied to exist.
//!
//! Adaptive knobs (`NetConfig`) trade snapshot cadence, interest
//! radius and entity budget against measured RTT/loss;
//! `NetCostCounters` counts bytes/entities/replays actually spent.

use crate::math3::{clamp, Vec3};
use crate::net::NetEntity;
use std::collections::{BTreeMap, BTreeSet, HashMap};

fn horizontal(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z)
}

// ------------------------------------------------------------ adaptive knobs

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetConfig {
    pub tick_rate_hz: f32,
    pub snapshot_every_ticks: u64,
    pub max_catchup_ticks: u32,
    /// Input ring capacity (ticks of unacked input retained).
    pub input_ring_capacity: usize,
    pub interest_radius: f32,
    pub interest_exit_radius: f32, // > enter radius: hysteresis
    pub entity_budget_per_client: usize,
    pub interest_cell_size: f32,
    /// Encode deltas vs the acked base; off = full snapshots.
    pub delta_enabled: bool,
    /// Visual correction smoothing rate (1/s exponential decay).
    pub correction_decay_per_sec: f32,
}

impl Default for NetConfig {
    fn default() -> Self {
        Self::for_tier(2)
    }
}

impl NetConfig {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            0 => Self {
                tick_rate_hz: 30.0,
                snapshot_every_ticks: 3, // 10 Hz snapshots
                max_catchup_ticks: 4,
                input_ring_capacity: 64,
                interest_radius: 90.0,
                interest_exit_radius: 115.0,
                entity_budget_per_client: 64,
                interest_cell_size: 45.0,
                delta_enabled: true,
                correction_decay_per_sec: 10.0,
            },
            1 => Self {
                tick_rate_hz: 45.0,
                snapshot_every_ticks: 3, // 15 Hz
                max_catchup_ticks: 5,
                input_ring_capacity: 96,
                interest_radius: 140.0,
                interest_exit_radius: 175.0,
                entity_budget_per_client: 128,
                interest_cell_size: 50.0,
                delta_enabled: true,
                correction_decay_per_sec: 10.0,
            },
            _ => Self {
                tick_rate_hz: 60.0,
                snapshot_every_ticks: 3, // 20 Hz, matches net::SNAPSHOT_HZ
                max_catchup_ticks: 5,
                input_ring_capacity: 128,
                interest_radius: 200.0,
                interest_exit_radius: 250.0,
                entity_budget_per_client: 256,
                interest_cell_size: 50.0,
                delta_enabled: true,
                correction_decay_per_sec: 10.0,
            },
        }
    }
    pub fn tick_dt(&self) -> f32 {
        1.0 / self.tick_rate_hz.max(1.0)
    }
    pub fn snapshot_hz(&self) -> f32 {
        self.tick_rate_hz / self.snapshot_every_ticks.max(1) as f32
    }
    /// Adapt to measured link quality: high RTT/loss cuts snapshot
    /// rate, interest radius and entity budget (less to lose, less
    /// to reconcile); a clean link restores toward the tier seed
    /// values passed in `ceiling`. Returns true if anything changed.
    pub fn adapt_to_link(&mut self, rtt_ms: f32, loss_fraction: f32, ceiling: &NetConfig) -> bool {
        let before = *self;
        let bad =
            clamp((rtt_ms - 80.0) / 220.0, 0.0, 1.0).max(clamp(loss_fraction / 0.08, 0.0, 1.0));
        self.snapshot_every_ticks = if bad > 0.66 {
            ceiling.snapshot_every_ticks * 3
        } else if bad > 0.33 {
            ceiling.snapshot_every_ticks * 2
        } else {
            ceiling.snapshot_every_ticks
        };
        self.interest_radius = ceiling.interest_radius * (1.0 - 0.45 * bad);
        self.interest_exit_radius = self.interest_radius * 1.25;
        self.entity_budget_per_client =
            ((ceiling.entity_budget_per_client as f32) * (1.0 - 0.5 * bad)).round() as usize;
        *self != before
    }
}

/// Counted networking work/bytes, for budgets and benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetCostCounters {
    pub predicted_inputs: u64,
    pub reconciliations: u64,
    pub replayed_inputs: u64,
    pub inputs_dropped_ring_full: u64,
    pub snapshots_encoded: u64,
    pub snapshots_decoded: u64,
    pub bytes_encoded: u64,
    pub bytes_decoded: u64,
    pub entities_encoded: u64,
    pub interest_queries: u64,
    pub interest_candidates_scanned: u64,
    pub inputs_validated: u64,
    pub inputs_rejected: u64,
    pub server_ticks: u64,
    pub dropped_ticks: u64,
}

impl NetCostCounters {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

// ------------------------------------------------- prediction/reconciliation

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputFrame {
    pub tick: u64,
    /// Desired move direction in world space, magnitude <= 1.
    pub move_dir: Vec3,
    pub buttons: u32,
    pub yaw: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KinematicState {
    pub position: Vec3,
    pub velocity: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MovementParams {
    pub accel: f32,
    pub max_speed: f32,
    pub friction: f32,
}
impl Default for MovementParams {
    fn default() -> Self {
        Self {
            accel: 40.0,
            max_speed: 8.0,
            friction: 8.0,
        }
    }
}

/// The shared deterministic movement step client and server both
/// run. Same inputs -> same state is what makes reconciliation
/// converge to ~zero correction on a clean link.
pub fn simulate(state: &mut KinematicState, input: &InputFrame, dt: f32, p: &MovementParams) {
    let dir = horizontal(input.move_dir);
    let mag = dir.length().min(1.0);
    let dir = if mag > 1e-6 {
        dir.normalized() * mag
    } else {
        Vec3::ZERO
    };
    state.velocity = state.velocity + dir * p.accel * dt;
    if mag < 0.01 {
        let damp = (-p.friction * dt).exp();
        state.velocity = state.velocity * damp;
    }
    let speed = horizontal(state.velocity).length();
    if speed > p.max_speed && speed > 1e-6 {
        let scaled = horizontal(state.velocity) * (p.max_speed / speed);
        state.velocity.x = scaled.x;
        state.velocity.z = scaled.z;
    }
    state.position = state.position + state.velocity * dt;
}

/// Fixed-capacity ring of unacked inputs, indexed by tick.
/// Pushing past capacity overwrites the oldest input (counted as
/// dropped — the server presumably never acked it; reconciliation
/// resyncs from authoritative state regardless).
#[derive(Clone, Debug)]
pub struct InputRing {
    slots: Vec<Option<InputFrame>>,
    head: usize, // next write position
    len: usize,
}

impl InputRing {
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: vec![None; capacity.max(1)],
            head: 0,
            len: 0,
        }
    }
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Push an input; returns the overwritten input if the ring
    /// was full and it evicted the oldest entry.
    pub fn push(&mut self, input: InputFrame) -> Option<InputFrame> {
        let evicted = if self.len == self.slots.len() {
            self.slots[self.head]
        } else {
            self.len += 1;
            None
        };
        self.slots[self.head] = Some(input);
        self.head = (self.head + 1) % self.slots.len();
        evicted
    }
    fn oldest_index(&self) -> usize {
        (self.head + self.slots.len() - self.len) % self.slots.len()
    }
    /// Inputs in tick order (oldest first).
    pub fn iter(&self) -> impl Iterator<Item = InputFrame> + '_ {
        let start = self.oldest_index();
        let cap = self.slots.len();
        (0..self.len).filter_map(move |i| self.slots[(start + i) % cap])
    }
    pub fn get(&self, tick: u64) -> Option<InputFrame> {
        self.iter().find(|i| i.tick == tick)
    }
    pub fn newest_tick(&self) -> Option<u64> {
        self.iter().last().map(|i| i.tick)
    }
    /// Drop every input with tick <= `ack_tick`. Returns count.
    pub fn prune_acked(&mut self, ack_tick: u64) -> usize {
        let keep: Vec<InputFrame> = self.iter().filter(|i| i.tick > ack_tick).collect();
        let removed = self.len - keep.len();
        self.slots.iter_mut().for_each(|s| *s = None);
        self.head = 0;
        self.len = 0;
        for input in keep {
            self.push(input);
        }
        removed
    }
    pub fn clear(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = None);
        self.head = 0;
        self.len = 0;
    }
}

#[derive(Clone, Debug)]
pub struct ClientPrediction {
    pub state: KinematicState,
    pub pending: InputRing,
    pub last_acked_tick: u64,
    pub dt: f32,
    pub movement: MovementParams,
    pub correction_decay_per_sec: f32,
    /// Smoothed visual offset so corrections glide, not snap.
    pub visual_offset: Vec3,
    /// Last correction magnitude (m) — prediction-quality metric.
    pub last_correction: f32,
}

impl ClientPrediction {
    pub fn new(cfg: &NetConfig) -> Self {
        Self {
            state: KinematicState::default(),
            pending: InputRing::new(cfg.input_ring_capacity),
            last_acked_tick: 0,
            dt: cfg.tick_dt(),
            movement: MovementParams::default(),
            correction_decay_per_sec: cfg.correction_decay_per_sec,
            visual_offset: Vec3::ZERO,
            last_correction: 0.0,
        }
    }
    /// Apply a local input immediately (prediction) and ring it
    /// for replay after the next authoritative snapshot.
    pub fn apply_local_input(&mut self, input: InputFrame, counters: &mut NetCostCounters) {
        simulate(&mut self.state, &input, self.dt, &self.movement);
        if self.pending.push(input).is_some() {
            counters.inputs_dropped_ring_full += 1;
        }
        counters.predicted_inputs += 1;
    }
    /// Authoritative state arrived acking inputs up to `ack_tick`:
    /// rewind to it, drop acked inputs, replay the rest. Returns
    /// correction magnitude (m) predicted-vs-reconciled.
    pub fn reconcile(
        &mut self,
        server_state: KinematicState,
        ack_tick: u64,
        counters: &mut NetCostCounters,
    ) -> f32 {
        let predicted = self.state.position;
        self.last_acked_tick = self.last_acked_tick.max(ack_tick);
        self.pending.prune_acked(ack_tick);
        self.state = server_state;
        let replay: Vec<InputFrame> = self.pending.iter().collect();
        for input in &replay {
            simulate(&mut self.state, input, self.dt, &self.movement);
        }
        counters.reconciliations += 1;
        counters.replayed_inputs += replay.len() as u64;
        let correction = predicted.distance(self.state.position);
        self.last_correction = correction;
        // Keep the rendered position continuous; offset decays.
        self.visual_offset = self.visual_offset + (predicted - self.state.position);
        correction
    }
    pub fn render_position(&self) -> Vec3 {
        self.state.position + self.visual_offset
    }
    pub fn decay_visual_offset(&mut self, dt: f32) {
        let f = (-self.correction_decay_per_sec * dt.max(0.0)).exp();
        self.visual_offset = self.visual_offset * f;
        if self.visual_offset.length() < 0.001 {
            self.visual_offset = Vec3::ZERO;
        }
    }
}

// ------------------------------------------------------- snapshot delta codec

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntityState {
    pub id: u32,
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,
    pub health: f32, // 0..1
}

impl EntityState {
    /// Bridge to the transport entity in `net.rs` (host sends
    /// these in snapshot packets; velocity/health ride `custom`).
    pub fn to_net_entity(&self, kind: u16) -> NetEntity {
        NetEntity {
            id: self.id,
            kind,
            pos: self.position.to_array(),
            rot_y: self.yaw,
            custom: [
                self.velocity.x,
                self.velocity.y,
                self.velocity.z,
                self.health,
            ],
        }
    }
    pub fn from_net_entity(e: &NetEntity) -> Self {
        Self {
            id: e.id,
            position: Vec3::from_array(e.pos),
            velocity: Vec3::new(e.custom[0], e.custom[1], e.custom[2]),
            yaw: e.rot_y,
            health: e.custom[3],
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub tick: u64,
    pub entities: BTreeMap<u32, EntityState>,
}
impl Snapshot {
    pub fn new(tick: u64) -> Self {
        Self {
            tick,
            entities: BTreeMap::new(),
        }
    }
    pub fn insert(&mut self, e: EntityState) {
        self.entities.insert(e.id, e);
    }
    /// Keep only `ids` (interest-filtered view for one client).
    pub fn filtered(&self, ids: &[u32]) -> Snapshot {
        let keep: BTreeSet<u32> = ids.iter().copied().collect();
        Snapshot {
            tick: self.tick,
            entities: self
                .entities
                .iter()
                .filter(|(id, _)| keep.contains(id))
                .map(|(id, e)| (*id, *e))
                .collect(),
        }
    }
    /// Interpolated entity between two snapshots (remote-entity
    /// smoothing; yaw takes the shortest arc).
    pub fn interpolated_entity(
        &self,
        newer: &Snapshot,
        id: u32,
        alpha: f32,
    ) -> Option<EntityState> {
        let a = self.entities.get(&id)?;
        let b = newer.entities.get(&id).unwrap_or(a);
        let t = clamp(alpha, 0.0, 1.0);
        Some(EntityState {
            id,
            position: a.position.lerp(b.position, t),
            velocity: a.velocity.lerp(b.velocity, t),
            yaw: a.yaw + crate::math3::angle_delta(a.yaw, b.yaw) * t,
            health: a.health + (b.health - a.health) * t,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SnapshotDelta {
    pub base_tick: u64,
    pub tick: u64,
    pub changed: Vec<EntityState>,
    pub removed: Vec<u32>,
}

pub fn delta_encode(base: &Snapshot, current: &Snapshot) -> SnapshotDelta {
    let mut delta = SnapshotDelta {
        base_tick: base.tick,
        tick: current.tick,
        changed: Vec::new(),
        removed: Vec::new(),
    };
    for (id, e) in &current.entities {
        match base.entities.get(id) {
            Some(old) if old == e => {}
            _ => delta.changed.push(*e),
        }
    }
    for id in base.entities.keys() {
        if !current.entities.contains_key(id) {
            delta.removed.push(*id);
        }
    }
    delta
}

/// None = wrong base; caller must request a full snapshot.
pub fn delta_apply(base: &Snapshot, delta: &SnapshotDelta) -> Option<Snapshot> {
    if delta.base_tick != base.tick {
        return None;
    }
    let mut out = Snapshot {
        tick: delta.tick,
        entities: base.entities.clone(),
    };
    for id in &delta.removed {
        out.entities.remove(id);
    }
    for e in &delta.changed {
        out.entities.insert(e.id, *e);
    }
    Some(out)
}

// Byte encoding: header (tick, base_tick), removals, then changed
// entities with a changed-field mask vs base. Positions quantised
// to centimetres as zigzag-varint deltas from base, velocity cm/s,
// yaw 1/256 turn, health u8. Still entities cost ~3 bytes.
const MASK_POS: u8 = 1;
const MASK_VEL: u8 = 2;
const MASK_YAW: u8 = 4;
const MASK_HP: u8 = 8;

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}
fn get_varint(data: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0;
    loop {
        let b = *data.get(*pos)?;
        *pos += 1;
        result |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some(result);
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
}
fn quant_cm(v: f32) -> i64 {
    (v * 100.0).round() as i64
}
fn dequant_cm(v: i64) -> f32 {
    v as f32 / 100.0
}
fn put_zigzag(out: &mut Vec<u8>, v: i64) {
    put_varint(out, ((v << 1) ^ (v >> 63)) as u64);
}
fn get_zigzag(data: &[u8], pos: &mut usize) -> Option<i64> {
    let v = get_varint(data, pos)?;
    Some(((v >> 1) as i64) ^ -((v & 1) as i64))
}

/// Encode `current` as a delta against `base` (None = full).
pub fn encode_snapshot(
    base: Option<&Snapshot>,
    current: &Snapshot,
    counters: &mut NetCostCounters,
) -> Vec<u8> {
    let mut out = Vec::new();
    put_varint(&mut out, current.tick);
    put_varint(&mut out, base.map(|b| b.tick).unwrap_or(0));
    let empty = Snapshot::default();
    let base = base.unwrap_or(&empty);
    let delta = delta_encode(base, current);
    put_varint(&mut out, delta.removed.len() as u64);
    for id in &delta.removed {
        put_varint(&mut out, *id as u64);
    }
    put_varint(&mut out, delta.changed.len() as u64);
    for e in &delta.changed {
        put_varint(&mut out, e.id as u64);
        let old = base.entities.get(&e.id);
        let mut mask = 0u8;
        if old.map_or(true, |o| o.position != e.position) {
            mask |= MASK_POS;
        }
        if old.map_or(true, |o| o.velocity != e.velocity) {
            mask |= MASK_VEL;
        }
        if old.map_or(true, |o| o.yaw != e.yaw) {
            mask |= MASK_YAW;
        }
        if old.map_or(true, |o| o.health != e.health) {
            mask |= MASK_HP;
        }
        out.push(mask);
        if mask & MASK_POS != 0 {
            let bp = old.map(|o| o.position).unwrap_or_default();
            put_zigzag(&mut out, quant_cm(e.position.x - bp.x));
            put_zigzag(&mut out, quant_cm(e.position.y - bp.y));
            put_zigzag(&mut out, quant_cm(e.position.z - bp.z));
        }
        if mask & MASK_VEL != 0 {
            put_zigzag(&mut out, quant_cm(e.velocity.x));
            put_zigzag(&mut out, quant_cm(e.velocity.y));
            put_zigzag(&mut out, quant_cm(e.velocity.z));
        }
        if mask & MASK_YAW != 0 {
            let turns = e.yaw / std::f32::consts::TAU;
            out.push((turns.rem_euclid(1.0) * 256.0) as u8);
        }
        if mask & MASK_HP != 0 {
            out.push((clamp(e.health, 0.0, 1.0) * 255.0).round() as u8);
        }
    }
    counters.snapshots_encoded += 1;
    counters.bytes_encoded += out.len() as u64;
    counters.entities_encoded += delta.changed.len() as u64;
    out
}

/// Decode; None on truncation/corruption or base-tick mismatch
/// (caller requests a full snapshot). Never panics on bad bytes.
pub fn decode_snapshot(
    base: Option<&Snapshot>,
    data: &[u8],
    counters: &mut NetCostCounters,
) -> Option<Snapshot> {
    let mut pos = 0usize;
    let tick = get_varint(data, &mut pos)?;
    let base_tick = get_varint(data, &mut pos)?;
    if let Some(b) = base {
        if b.tick != base_tick {
            return None;
        }
    } else if base_tick != 0 {
        return None; // delta without its base
    }
    let empty = Snapshot::default();
    let base = base.unwrap_or(&empty);
    let mut out = Snapshot {
        tick,
        entities: base.entities.clone(),
    };
    let removed = get_varint(data, &mut pos)?;
    if removed > 1_000_000 {
        return None;
    }
    for _ in 0..removed {
        let id = get_varint(data, &mut pos)? as u32;
        out.entities.remove(&id);
    }
    let changed = get_varint(data, &mut pos)?;
    if changed > 1_000_000 {
        return None;
    }
    for _ in 0..changed {
        let id = get_varint(data, &mut pos)? as u32;
        let mask = *data.get(pos)?;
        pos += 1;
        let old = base.entities.get(&id).copied();
        let mut e = old.unwrap_or(EntityState {
            id,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            yaw: 0.0,
            health: 1.0,
        });
        e.id = id;
        if mask & MASK_POS != 0 {
            let bp = old.map(|o| o.position).unwrap_or_default();
            e.position = Vec3::new(
                bp.x + dequant_cm(get_zigzag(data, &mut pos)?),
                bp.y + dequant_cm(get_zigzag(data, &mut pos)?),
                bp.z + dequant_cm(get_zigzag(data, &mut pos)?),
            );
        }
        if mask & MASK_VEL != 0 {
            e.velocity = Vec3::new(
                dequant_cm(get_zigzag(data, &mut pos)?),
                dequant_cm(get_zigzag(data, &mut pos)?),
                dequant_cm(get_zigzag(data, &mut pos)?),
            );
        }
        if mask & MASK_YAW != 0 {
            let b = *data.get(pos)?;
            pos += 1;
            e.yaw = b as f32 / 256.0 * std::f32::consts::TAU;
        }
        if mask & MASK_HP != 0 {
            let b = *data.get(pos)?;
            pos += 1;
            e.health = b as f32 / 255.0;
        }
        out.entities.insert(id, e);
    }
    counters.snapshots_decoded += 1;
    counters.bytes_decoded += data.len() as u64;
    Some(out)
}

// --------------------------------------------------------- interest management

/// Uniform grid over XZ. Relevance = within radius, scored by
/// importance/(1+distance), capped by a per-client entity budget.
#[derive(Clone, Debug)]
pub struct InterestGrid {
    pub cell_size: f32,
    cells: HashMap<(i32, i32), Vec<u32>>,
    positions: HashMap<u32, Vec3>,
    importance: HashMap<u32, f32>,
}

impl InterestGrid {
    pub fn new(cell_size: f32) -> Self {
        Self {
            cell_size: cell_size.max(1.0),
            cells: HashMap::new(),
            positions: HashMap::new(),
            importance: HashMap::new(),
        }
    }
    fn cell_of(&self, p: Vec3) -> (i32, i32) {
        (
            (p.x / self.cell_size).floor() as i32,
            (p.z / self.cell_size).floor() as i32,
        )
    }
    pub fn insert(&mut self, id: u32, position: Vec3, importance: f32) {
        self.remove(id);
        let cell = self.cell_of(position);
        self.cells.entry(cell).or_default().push(id);
        self.positions.insert(id, position);
        self.importance.insert(id, importance);
    }
    pub fn remove(&mut self, id: u32) {
        if let Some(p) = self.positions.remove(&id) {
            let cell = self.cell_of(p);
            if let Some(ids) = self.cells.get_mut(&cell) {
                ids.retain(|i| *i != id);
            }
        }
        self.importance.remove(&id);
    }
    pub fn len(&self) -> usize {
        self.positions.len()
    }
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
    pub fn position(&self, id: u32) -> Option<Vec3> {
        self.positions.get(&id).copied()
    }

    /// Relevant ids for an observer, best first, at most `budget`.
    pub fn relevant(
        &self,
        observer: Vec3,
        radius: f32,
        budget: usize,
        counters: &mut NetCostCounters,
    ) -> Vec<u32> {
        counters.interest_queries += 1;
        let min = self.cell_of(observer - Vec3::new(radius, 0.0, radius));
        let max = self.cell_of(observer + Vec3::new(radius, 0.0, radius));
        let mut scored: Vec<(u32, f32)> = Vec::new();
        for cx in min.0..=max.0 {
            for cz in min.1..=max.1 {
                if let Some(ids) = self.cells.get(&(cx, cz)) {
                    for id in ids {
                        counters.interest_candidates_scanned += 1;
                        if let Some(p) = self.positions.get(id) {
                            let d = p.distance(observer);
                            if d <= radius {
                                let imp = self.importance.get(id).copied().unwrap_or(1.0);
                                scored.push((*id, imp / (1.0 + d)));
                            }
                        }
                    }
                }
            }
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scored.truncate(budget);
        scored.into_iter().map(|(id, _)| id).collect()
    }
}

/// Per-client interest set with enter/exit hysteresis: entities
/// enter at `interest_radius`, leave only past the larger exit
/// radius, so boundary entities don't spawn/despawn-thrash.
#[derive(Clone, Debug, Default)]
pub struct InterestTracker {
    pub known: BTreeSet<u32>,
}
impl InterestTracker {
    pub fn new() -> Self {
        Self::default()
    }
    /// Returns (entered, left, relevant-now best-first).
    pub fn update(
        &mut self,
        grid: &InterestGrid,
        observer: Vec3,
        cfg: &NetConfig,
        counters: &mut NetCostCounters,
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let relevant = grid.relevant(
            observer,
            cfg.interest_radius,
            cfg.entity_budget_per_client,
            counters,
        );
        let relevant_set: BTreeSet<u32> = relevant.iter().copied().collect();
        let entered: Vec<u32> = relevant
            .iter()
            .copied()
            .filter(|id| !self.known.contains(id))
            .collect();
        // Known entities survive until past the exit radius (or gone).
        let mut left = Vec::new();
        let mut next_known = relevant_set;
        for id in &self.known {
            if next_known.contains(id) {
                continue;
            }
            match grid.position(*id) {
                Some(p) if p.distance(observer) <= cfg.interest_exit_radius => {
                    next_known.insert(*id); // hysteresis band: keep
                }
                _ => left.push(*id),
            }
        }
        self.known = next_known;
        (entered, left, relevant)
    }
}

// ------------------------------------------------------------ NAT / relay FSM

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NatType {
    Open,
    Cone,
    Symmetric,
    Unknown,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateKind {
    Host,
    ServerReflexive,
    Relay,
}
impl CandidateKind {
    /// Direct host > reflexive (hole-punched) > relay (costs
    /// bandwidth, adds latency — fallback, not default).
    pub fn preference(self) -> u32 {
        match self {
            Self::Host => 3,
            Self::ServerReflexive => 2,
            Self::Relay => 1,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub kind: CandidateKind,
    pub rtt_ms: f32,
}

/// Best viable path. Both peers symmetric NAT => direct hole
/// punching is not viable; go straight to relay instead of
/// burning the probe timeout.
pub fn choose_path(
    local_nat: NatType,
    remote_nat: NatType,
    candidates: &[Candidate],
) -> Option<Candidate> {
    let direct_viable = !(local_nat == NatType::Symmetric && remote_nat == NatType::Symmetric);
    candidates
        .iter()
        .copied()
        .filter(|c| direct_viable || c.kind == CandidateKind::Relay)
        .max_by(|a, b| {
            a.kind.preference().cmp(&b.kind.preference()).then(
                b.rtt_ms
                    .partial_cmp(&a.rtt_ms)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
        })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionState {
    Idle,
    GatheringCandidates,
    ProbingDirect,
    DirectConnected,
    AllocatingRelay,
    RelayConnected,
    Failed,
    Closed,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionEvent {
    Start,
    CandidatesReady,
    DirectProbeSucceeded,
    DirectProbeFailed,
    RelayAllocated,
    RelayFailed,
    /// Any authenticated traffic / keepalive response received.
    TrafficReceived,
    Disconnect,
    Reset,
}

/// NAT traversal / relay session FSM. The host performs the
/// actions each state implies (gather candidates via STUN-like
/// reflexive lookup, send hole-punch probes, request a relay
/// allocation, send keepalives); this machine owns the decisions,
/// retries with backoff, and consent-freshness expiry.
#[derive(Clone, Debug)]
pub struct NatSession {
    pub state: SessionState,
    pub local_nat: NatType,
    pub remote_nat: NatType,
    pub probe_attempts: u32,
    pub max_probe_attempts: u32,
    pub relay_attempts: u32,
    pub max_relay_attempts: u32,
    pub state_time: f32,
    pub probe_timeout: f32,
    pub gather_timeout: f32,
    /// Connected sessions with no traffic for this long are dead
    /// (consent freshness); host should send keepalives well
    /// inside it.
    pub consent_timeout: f32,
    pub time_since_traffic: f32,
}

impl NatSession {
    pub fn new(local_nat: NatType, remote_nat: NatType) -> Self {
        Self {
            state: SessionState::Idle,
            local_nat,
            remote_nat,
            probe_attempts: 0,
            max_probe_attempts: 3,
            relay_attempts: 0,
            max_relay_attempts: 2,
            state_time: 0.0,
            probe_timeout: 2.0,
            gather_timeout: 5.0,
            consent_timeout: 30.0,
            time_since_traffic: 0.0,
        }
    }
    pub fn is_connected(&self) -> bool {
        matches!(
            self.state,
            SessionState::DirectConnected | SessionState::RelayConnected
        )
    }
    pub fn via_relay(&self) -> bool {
        self.state == SessionState::RelayConnected
    }
    /// Backoff before the next probe/relay retry (exponential,
    /// capped) — host schedules its next attempt after this.
    pub fn retry_backoff(&self) -> f32 {
        let attempts = match self.state {
            SessionState::AllocatingRelay => self.relay_attempts,
            _ => self.probe_attempts,
        };
        (0.25 * 2f32.powi(attempts.min(5) as i32)).min(8.0)
    }
    fn go(&mut self, state: SessionState) {
        self.state = state;
        self.state_time = 0.0;
        if matches!(
            state,
            SessionState::DirectConnected | SessionState::RelayConnected
        ) {
            self.time_since_traffic = 0.0;
        }
    }
    pub fn handle(&mut self, event: SessionEvent) {
        use SessionEvent as E;
        use SessionState as S;
        match (self.state, event) {
            (_, E::Disconnect) => self.go(S::Closed),
            (_, E::Reset) => {
                self.probe_attempts = 0;
                self.relay_attempts = 0;
                self.go(S::Idle);
            }
            (_, E::TrafficReceived) if self.is_connected() => {
                self.time_since_traffic = 0.0;
            }
            (S::Idle, E::Start) => self.go(S::GatheringCandidates),
            (S::GatheringCandidates, E::CandidatesReady) => {
                if self.local_nat == NatType::Symmetric && self.remote_nat == NatType::Symmetric {
                    self.go(S::AllocatingRelay); // skip doomed probing
                } else {
                    self.probe_attempts = 0;
                    self.go(S::ProbingDirect);
                }
            }
            (S::ProbingDirect, E::DirectProbeSucceeded) => self.go(S::DirectConnected),
            (S::ProbingDirect, E::DirectProbeFailed) => {
                self.probe_attempts += 1;
                if self.probe_attempts >= self.max_probe_attempts {
                    self.go(S::AllocatingRelay);
                } else {
                    self.state_time = 0.0; // retry probe
                }
            }
            (S::AllocatingRelay, E::RelayAllocated) => self.go(S::RelayConnected),
            (S::AllocatingRelay, E::RelayFailed) => {
                self.relay_attempts += 1;
                if self.relay_attempts >= self.max_relay_attempts {
                    self.go(S::Failed);
                } else {
                    self.state_time = 0.0; // retry allocation
                }
            }
            _ => {} // invalid transitions ignored, never panic
        }
    }
    /// Timeouts: silent probe = failed probe; silent gathering
    /// falls back to relay; silent connected session expires.
    pub fn update(&mut self, dt: f32) {
        let dt = dt.max(0.0);
        self.state_time += dt;
        match self.state {
            SessionState::ProbingDirect if self.state_time >= self.probe_timeout => {
                self.handle(SessionEvent::DirectProbeFailed);
            }
            SessionState::GatheringCandidates if self.state_time >= self.gather_timeout => {
                self.go(SessionState::AllocatingRelay);
            }
            SessionState::DirectConnected | SessionState::RelayConnected => {
                self.time_since_traffic += dt;
                if self.time_since_traffic >= self.consent_timeout {
                    self.go(SessionState::Failed);
                }
            }
            _ => {}
        }
    }
}

// ------------------------------------------- dedicated server tick + authority

/// Fixed-timestep server loop: accumulator, bounded catch-up
/// (spiral-of-death protection with declared dropped time),
/// snapshot cadence.
#[derive(Clone, Debug)]
pub struct ServerTickLoop {
    pub tick_rate_hz: f32,
    pub max_catchup_ticks: u32,
    pub snapshot_every_ticks: u64,
    accumulator: f32,
    pub tick: u64,
    pub dropped_seconds: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TickAdvance {
    pub ticks_to_run: u32,
    /// Render interpolation alpha in [0,1).
    pub alpha: f32,
    pub dropped_seconds: f32,
}
impl ServerTickLoop {
    pub fn new(cfg: &NetConfig) -> Self {
        Self {
            tick_rate_hz: cfg.tick_rate_hz,
            max_catchup_ticks: cfg.max_catchup_ticks,
            snapshot_every_ticks: cfg.snapshot_every_ticks,
            accumulator: 0.0,
            tick: 0,
            dropped_seconds: 0.0,
        }
    }
    pub fn tick_dt(&self) -> f32 {
        1.0 / self.tick_rate_hz.max(1.0)
    }
    pub fn advance(&mut self, frame_dt: f32, counters: &mut NetCostCounters) -> TickAdvance {
        self.accumulator += frame_dt.max(0.0);
        let dt = self.tick_dt();
        let mut ticks = 0u32;
        while self.accumulator >= dt && ticks < self.max_catchup_ticks {
            self.accumulator -= dt;
            ticks += 1;
            self.tick += 1;
        }
        let mut dropped = 0.0;
        if self.accumulator >= dt {
            dropped = self.accumulator;
            self.dropped_seconds += dropped as f64;
            counters.dropped_ticks += (dropped / dt) as u64;
            self.accumulator = 0.0;
        }
        counters.server_ticks += ticks as u64;
        TickAdvance {
            ticks_to_run: ticks,
            alpha: self.accumulator / dt,
            dropped_seconds: dropped,
        }
    }
    pub fn snapshot_due(&self) -> bool {
        self.snapshot_every_ticks > 0 && self.tick % self.snapshot_every_ticks == 0
    }
    /// Latest input tick a client may target (input-delay budget).
    pub fn input_deadline_tick(&self, lead_ticks: u64) -> u64 {
        self.tick + lead_ticks
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectReason {
    StaleTick,      // already processed / duplicate
    FutureTick,     // beyond the input-delay lead
    MoveTooLarge,   // move_dir magnitude > 1 (+ tolerance)
    NonFinite,      // NaN/inf in input
    IllegalButtons, // bits outside the allowed mask
    TeleportClaim,  // claimed position unreachable at max speed
    RateLimited,    // too many inputs inside one server tick
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputVerdict {
    Accepted,
    Rejected(RejectReason),
}

#[derive(Clone, Copy, Debug)]
pub struct AuthorityConfig {
    pub movement: MovementParams,
    /// How far ahead of the server tick an input may be stamped.
    pub max_input_lead_ticks: u64,
    /// How far behind before an input is stale.
    pub max_input_lag_ticks: u64,
    pub allowed_buttons: u32,
    pub max_inputs_per_tick: u32,
    /// Slack (m) on claimed-position reachability for latency.
    pub teleport_slack_m: f32,
}
impl Default for AuthorityConfig {
    fn default() -> Self {
        Self {
            movement: MovementParams::default(),
            max_input_lead_ticks: 6,
            max_input_lag_ticks: 120,
            allowed_buttons: u32::MAX,
            max_inputs_per_tick: 4,
            teleport_slack_m: 2.0,
        }
    }
}

#[derive(Clone, Debug)]
struct ClientAuthority {
    state: KinematicState,
    last_input_tick: Option<u64>,
    inputs_this_tick: u32,
    last_seen_server_tick: u64,
    rejected: u64,
}

/// Dedicated-server authority: owns each client's true state,
/// validates inputs before simulating them, and never trusts a
/// client-claimed position. The host feeds validated inputs and
/// reads back authoritative state for snapshots/reconciliation.
#[derive(Clone, Debug)]
pub struct ServerAuthority {
    pub config: AuthorityConfig,
    pub tick_loop: ServerTickLoop,
    clients: HashMap<u32, ClientAuthority>,
}

impl ServerAuthority {
    pub fn new(cfg: &NetConfig, config: AuthorityConfig) -> Self {
        Self {
            config,
            tick_loop: ServerTickLoop::new(cfg),
            clients: HashMap::new(),
        }
    }
    pub fn add_client(&mut self, id: u32, spawn: Vec3) {
        self.clients.insert(
            id,
            ClientAuthority {
                state: KinematicState {
                    position: spawn,
                    velocity: Vec3::ZERO,
                },
                last_input_tick: None,
                inputs_this_tick: 0,
                last_seen_server_tick: self.tick_loop.tick,
                rejected: 0,
            },
        );
    }
    pub fn remove_client(&mut self, id: u32) {
        self.clients.remove(&id);
    }
    pub fn client_state(&self, id: u32) -> Option<KinematicState> {
        self.clients.get(&id).map(|c| c.state)
    }
    pub fn client_rejections(&self, id: u32) -> u64 {
        self.clients.get(&id).map(|c| c.rejected).unwrap_or(0)
    }
    /// Validate one input without applying it.
    pub fn validate_input(
        &self,
        client: u32,
        input: &InputFrame,
        claimed_position: Option<Vec3>,
    ) -> InputVerdict {
        let Some(c) = self.clients.get(&client) else {
            return InputVerdict::Rejected(RejectReason::StaleTick);
        };
        if !input.move_dir.x.is_finite()
            || !input.move_dir.y.is_finite()
            || !input.move_dir.z.is_finite()
            || !input.yaw.is_finite()
        {
            return InputVerdict::Rejected(RejectReason::NonFinite);
        }
        if input.buttons & !self.config.allowed_buttons != 0 {
            return InputVerdict::Rejected(RejectReason::IllegalButtons);
        }
        if horizontal(input.move_dir).length() > 1.001 {
            return InputVerdict::Rejected(RejectReason::MoveTooLarge);
        }
        let server_tick = self.tick_loop.tick;
        if input.tick > server_tick + self.config.max_input_lead_ticks {
            return InputVerdict::Rejected(RejectReason::FutureTick);
        }
        if input.tick + self.config.max_input_lag_ticks < server_tick {
            return InputVerdict::Rejected(RejectReason::StaleTick);
        }
        if c.last_input_tick.map_or(false, |last| input.tick <= last) {
            return InputVerdict::Rejected(RejectReason::StaleTick);
        }
        if c.last_seen_server_tick == server_tick
            && c.inputs_this_tick >= self.config.max_inputs_per_tick
        {
            return InputVerdict::Rejected(RejectReason::RateLimited);
        }
        if let Some(claimed) = claimed_position {
            // Reachable envelope since the last accepted input.
            let ticks = c
                .last_input_tick
                .map(|last| input.tick.saturating_sub(last))
                .unwrap_or(1)
                .max(1);
            let max_dist = self.config.movement.max_speed * ticks as f32 * self.tick_loop.tick_dt()
                + self.config.teleport_slack_m;
            if claimed.distance(c.state.position) > max_dist {
                return InputVerdict::Rejected(RejectReason::TeleportClaim);
            }
        }
        InputVerdict::Accepted
    }
    /// Validate + simulate one input authoritatively. On accept,
    /// returns the ack tick to send back for reconciliation.
    pub fn apply_input(
        &mut self,
        client: u32,
        input: &InputFrame,
        claimed_position: Option<Vec3>,
        counters: &mut NetCostCounters,
    ) -> InputVerdict {
        counters.inputs_validated += 1;
        let verdict = self.validate_input(client, input, claimed_position);
        match verdict {
            InputVerdict::Rejected(_) => {
                counters.inputs_rejected += 1;
                if let Some(c) = self.clients.get_mut(&client) {
                    c.rejected += 1;
                }
            }
            InputVerdict::Accepted => {
                let dt = self.tick_loop.tick_dt();
                let movement = self.config.movement;
                let server_tick = self.tick_loop.tick;
                if let Some(c) = self.clients.get_mut(&client) {
                    if c.last_seen_server_tick != server_tick {
                        c.last_seen_server_tick = server_tick;
                        c.inputs_this_tick = 0;
                    }
                    c.inputs_this_tick += 1;
                    // Clamp magnitude defensively even post-validation.
                    let mut clamped = *input;
                    let mag = horizontal(clamped.move_dir).length();
                    if mag > 1.0 {
                        clamped.move_dir = clamped.move_dir * (1.0 / mag);
                    }
                    simulate(&mut c.state, &clamped, dt, &movement);
                    c.last_input_tick = Some(input.tick);
                }
            }
        }
        verdict
    }
    /// Authoritative snapshot of all clients (host interest-filters
    /// and delta-encodes per client from here).
    pub fn snapshot(&self) -> Snapshot {
        let mut snap = Snapshot::new(self.tick_loop.tick);
        for (id, c) in &self.clients {
            snap.insert(EntityState {
                id: *id,
                position: c.state.position,
                velocity: c.state.velocity,
                yaw: 0.0,
                health: 1.0,
            });
        }
        snap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> NetConfig {
        NetConfig::default()
    }
    fn input(tick: u64, x: f32) -> InputFrame {
        InputFrame {
            tick,
            move_dir: Vec3::new(x, 0.0, 0.0),
            buttons: 0,
            yaw: 0.0,
        }
    }

    #[test]
    fn prediction_matches_server_when_inputs_agree() {
        let mut counters = NetCostCounters::default();
        let mut client = ClientPrediction::new(&cfg());
        let mut server = KinematicState::default();
        for t in 1..=30 {
            let inp = input(t, 1.0);
            client.apply_local_input(inp, &mut counters);
            simulate(&mut server, &inp, client.dt, &client.movement);
        }
        let mut server_at_20 = KinematicState::default();
        for t in 1..=20 {
            simulate(
                &mut server_at_20,
                &input(t, 1.0),
                client.dt,
                &client.movement,
            );
        }
        let correction = client.reconcile(server_at_20, 20, &mut counters);
        assert!(correction < 1e-4, "deterministic sim, got {correction}");
        assert_eq!(client.pending.len(), 10);
        assert!(client.state.position.distance(server.position) < 1e-4);
        assert_eq!(counters.replayed_inputs, 10);
    }

    #[test]
    fn reconciliation_corrects_divergence_and_smooths() {
        let mut counters = NetCostCounters::default();
        let mut client = ClientPrediction::new(&cfg());
        for t in 1..=10 {
            client.apply_local_input(input(t, 1.0), &mut counters);
        }
        let server = KinematicState {
            position: Vec3::new(0.2, 0.0, 0.0),
            velocity: Vec3::ZERO,
        };
        let correction = client.reconcile(server, 10, &mut counters);
        assert!(correction > 0.1);
        assert_eq!(client.state.position.x, 0.2);
        assert!(client.render_position().x > 0.2, "glides, not snaps");
        for _ in 0..60 {
            client.decay_visual_offset(client.dt);
        }
        assert!(client.visual_offset.length() < 0.01);
    }

    #[test]
    fn input_ring_wraps_prunes_and_counts_drops() {
        let mut ring = InputRing::new(4);
        for t in 1..=6 {
            ring.push(input(t, 0.0));
        }
        assert_eq!(ring.len(), 4);
        assert_eq!(
            ring.iter().map(|i| i.tick).collect::<Vec<_>>(),
            vec![3, 4, 5, 6]
        );
        assert_eq!(ring.get(5).unwrap().tick, 5);
        assert!(ring.get(2).is_none());
        assert_eq!(ring.prune_acked(4), 2);
        assert_eq!(ring.iter().map(|i| i.tick).collect::<Vec<_>>(), vec![5, 6]);
        assert_eq!(ring.newest_tick(), Some(6));

        let mut counters = NetCostCounters::default();
        let mut client = ClientPrediction::new(&NetConfig {
            input_ring_capacity: 8,
            ..cfg()
        });
        for t in 1..=100 {
            client.apply_local_input(input(t, 0.0), &mut counters);
        }
        assert_eq!(client.pending.len(), 8);
        assert_eq!(counters.inputs_dropped_ring_full, 92);
    }

    fn snap(tick: u64, entities: &[(u32, f32)]) -> Snapshot {
        let mut s = Snapshot::new(tick);
        for (id, x) in entities {
            s.insert(EntityState {
                id: *id,
                position: Vec3::new(*x, 0.0, 0.0),
                velocity: Vec3::ZERO,
                yaw: 0.0,
                health: 1.0,
            });
        }
        s
    }

    #[test]
    fn delta_roundtrip_and_wrong_base_rejected() {
        let base = snap(1, &[(1, 0.0), (2, 5.0), (3, 9.0)]);
        let current = snap(2, &[(1, 0.5), (3, 9.0), (4, 2.0)]);
        let delta = delta_encode(&base, &current);
        assert_eq!(delta.changed.len(), 2);
        assert_eq!(delta.removed, vec![2]);
        let applied = delta_apply(&base, &delta).unwrap();
        assert_eq!(applied.entities.len(), 3);
        assert_eq!(applied.entities[&1].position.x, 0.5);
        assert!(delta_apply(&snap(99, &[]), &delta).is_none());
        // Interest-filtered view keeps only listed ids.
        assert_eq!(current.filtered(&[1, 4]).entities.len(), 2);
    }

    #[test]
    fn snapshot_bytes_roundtrip_delta_smaller_base_checked() {
        let mut counters = NetCostCounters::default();
        let base = snap(1, &[(1, 10.0), (2, 20.0), (3, 30.0), (4, 40.0), (5, 50.0)]);
        let mut current = base.clone();
        current.tick = 2;
        current.entities.get_mut(&3).unwrap().position.x = 30.25;
        current.entities.get_mut(&3).unwrap().health = 0.5;
        let full = encode_snapshot(None, &current, &mut counters);
        let delta = encode_snapshot(Some(&base), &current, &mut counters);
        assert!(
            delta.len() < full.len(),
            "delta {} !< full {}",
            delta.len(),
            full.len()
        );
        let decoded = decode_snapshot(Some(&base), &delta, &mut counters).unwrap();
        assert_eq!(decoded.tick, 2);
        assert!((decoded.entities[&3].position.x - 30.25).abs() < 0.01);
        assert!((decoded.entities[&3].health - 0.5).abs() < 0.01);
        assert_eq!(decoded.entities[&1].position.x, 10.0);
        assert_eq!(
            decode_snapshot(None, &full, &mut counters)
                .unwrap()
                .entities
                .len(),
            5
        );
        // Wrong/missing base and truncation: None, never panic.
        assert!(decode_snapshot(Some(&snap(77, &[])), &delta, &mut counters).is_none());
        assert!(decode_snapshot(None, &delta, &mut counters).is_none());
        assert!(decode_snapshot(None, &[], &mut counters).is_none());
        assert!(decode_snapshot(None, &[0xff], &mut counters).is_none());
        assert!(counters.bytes_encoded > 0 && counters.snapshots_decoded >= 2);
    }

    #[test]
    fn snapshot_interpolation_and_net_entity_bridge() {
        let a = snap(1, &[(1, 0.0)]);
        let mut b = snap(2, &[(1, 10.0)]);
        b.entities.get_mut(&1).unwrap().yaw = std::f32::consts::PI;
        let mid = a.interpolated_entity(&b, 1, 0.5).unwrap();
        assert!((mid.position.x - 5.0).abs() < 1e-6);
        assert!((mid.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        let e = EntityState {
            id: 9,
            position: Vec3::new(1.0, 2.0, 3.0),
            velocity: Vec3::new(0.5, 0.0, 0.0),
            yaw: 1.0,
            health: 0.75,
        };
        assert_eq!(EntityState::from_net_entity(&e.to_net_entity(3)), e);
    }

    #[test]
    fn interest_grid_radius_budget_importance() {
        let mut counters = NetCostCounters::default();
        let mut grid = InterestGrid::new(50.0);
        grid.insert(1, Vec3::new(10.0, 0.0, 0.0), 1.0);
        grid.insert(2, Vec3::new(30.0, 0.0, 0.0), 1.0);
        grid.insert(3, Vec3::new(500.0, 0.0, 0.0), 100.0);
        grid.insert(4, Vec3::new(80.0, 0.0, 0.0), 50.0);
        let rel = grid.relevant(Vec3::ZERO, 100.0, 10, &mut counters);
        assert!(!rel.contains(&3));
        assert_eq!(rel[0], 4, "important outranks near props");
        assert_eq!(grid.relevant(Vec3::ZERO, 100.0, 2, &mut counters).len(), 2);
        grid.remove(4);
        assert_eq!(grid.relevant(Vec3::ZERO, 100.0, 10, &mut counters)[0], 1);
        grid.insert(1, Vec3::new(1000.0, 0.0, 0.0), 1.0);
        assert!(!grid
            .relevant(Vec3::ZERO, 100.0, 10, &mut counters)
            .contains(&1));
        assert!(counters.interest_candidates_scanned > 0);
    }

    #[test]
    fn interest_tracker_hysteresis() {
        let mut counters = NetCostCounters::default();
        let config = NetConfig {
            interest_radius: 100.0,
            interest_exit_radius: 130.0,
            ..cfg()
        };
        let mut grid = InterestGrid::new(50.0);
        grid.insert(1, Vec3::new(50.0, 0.0, 0.0), 1.0);
        let mut tracker = InterestTracker::new();
        let (entered, left, _) = tracker.update(&grid, Vec3::ZERO, &config, &mut counters);
        assert_eq!(entered, vec![1]);
        assert!(left.is_empty());
        // Move into the hysteresis band: still known, not left.
        grid.insert(1, Vec3::new(120.0, 0.0, 0.0), 1.0);
        let (entered, left, _) = tracker.update(&grid, Vec3::ZERO, &config, &mut counters);
        assert!(entered.is_empty() && left.is_empty());
        assert!(tracker.known.contains(&1));
        // Past exit radius: leaves.
        grid.insert(1, Vec3::new(200.0, 0.0, 0.0), 1.0);
        let (_, left, _) = tracker.update(&grid, Vec3::ZERO, &config, &mut counters);
        assert_eq!(left, vec![1]);
    }

    #[test]
    fn nat_path_choice_prefers_direct_except_symmetric_pair() {
        let candidates = vec![
            Candidate {
                kind: CandidateKind::Relay,
                rtt_ms: 40.0,
            },
            Candidate {
                kind: CandidateKind::ServerReflexive,
                rtt_ms: 25.0,
            },
            Candidate {
                kind: CandidateKind::Host,
                rtt_ms: 5.0,
            },
        ];
        assert_eq!(
            choose_path(NatType::Cone, NatType::Cone, &candidates)
                .unwrap()
                .kind,
            CandidateKind::Host
        );
        assert_eq!(
            choose_path(NatType::Symmetric, NatType::Symmetric, &candidates)
                .unwrap()
                .kind,
            CandidateKind::Relay
        );
        assert!(choose_path(
            NatType::Symmetric,
            NatType::Symmetric,
            &[Candidate {
                kind: CandidateKind::Host,
                rtt_ms: 1.0
            }]
        )
        .is_none());
    }

    #[test]
    fn nat_session_direct_then_relay_fallback() {
        let mut s = NatSession::new(NatType::Cone, NatType::Cone);
        s.handle(SessionEvent::Start);
        s.handle(SessionEvent::CandidatesReady);
        assert_eq!(s.state, SessionState::ProbingDirect);
        for _ in 0..3 {
            s.update(2.0); // probe timeouts exhaust attempts
        }
        assert_eq!(s.state, SessionState::AllocatingRelay);
        s.handle(SessionEvent::RelayAllocated);
        assert!(s.is_connected() && s.via_relay());
        s.handle(SessionEvent::Disconnect);
        assert_eq!(s.state, SessionState::Closed);
    }

    #[test]
    fn nat_session_symmetric_skips_probing_relay_retries() {
        let mut s = NatSession::new(NatType::Symmetric, NatType::Symmetric);
        s.handle(SessionEvent::Start);
        s.handle(SessionEvent::CandidatesReady);
        assert_eq!(s.state, SessionState::AllocatingRelay);
        s.handle(SessionEvent::RelayFailed); // one retry left
        assert_eq!(s.state, SessionState::AllocatingRelay);
        assert!(s.retry_backoff() > 0.25);
        s.handle(SessionEvent::RelayFailed);
        assert_eq!(s.state, SessionState::Failed);
        s.handle(SessionEvent::Reset);
        assert_eq!(s.state, SessionState::Idle);
        // Gathering timeout also falls back to relay.
        s.handle(SessionEvent::Start);
        s.update(5.0);
        assert_eq!(s.state, SessionState::AllocatingRelay);
    }

    #[test]
    fn nat_session_direct_success_and_consent_expiry() {
        let mut s = NatSession::new(NatType::Open, NatType::Cone);
        s.handle(SessionEvent::Start);
        s.handle(SessionEvent::CandidatesReady);
        s.handle(SessionEvent::DirectProbeSucceeded);
        assert!(s.is_connected() && !s.via_relay());
        s.update(20.0);
        assert!(s.is_connected());
        s.handle(SessionEvent::TrafficReceived); // keepalive refreshes consent
        s.update(20.0);
        assert!(s.is_connected());
        s.update(11.0); // 31 s silent > 30 s consent timeout
        assert_eq!(s.state, SessionState::Failed);
    }

    #[test]
    fn server_tick_loop_accumulates_and_bounds_catchup() {
        let mut counters = NetCostCounters::default();
        let mut server = ServerTickLoop::new(&cfg());
        let adv = server.advance(1.0 / 60.0, &mut counters);
        assert_eq!(adv.ticks_to_run, 1);
        assert!(adv.alpha < 0.01);
        let adv = server.advance(1.0 / 120.0, &mut counters);
        assert_eq!(adv.ticks_to_run, 0);
        assert!((adv.alpha - 0.5).abs() < 0.01);
        let adv = server.advance(1.0, &mut counters);
        assert_eq!(adv.ticks_to_run, 5);
        assert!(adv.dropped_seconds > 0.8 && server.dropped_seconds > 0.8);
        assert!(counters.dropped_ticks > 0);
    }

    #[test]
    fn server_snapshot_cadence_and_deadline() {
        let mut counters = NetCostCounters::default();
        let mut server = ServerTickLoop::new(&cfg());
        for _ in 0..3 {
            server.advance(1.0 / 60.0, &mut counters);
        }
        assert_eq!(server.tick, 3);
        assert!(server.snapshot_due());
        server.advance(1.0 / 60.0, &mut counters);
        assert!(!server.snapshot_due());
        assert_eq!(server.input_deadline_tick(2), 6);
        assert!((cfg().snapshot_hz() - 20.0).abs() < 0.01);
    }

    #[test]
    fn authority_accepts_valid_and_simulates() {
        let mut counters = NetCostCounters::default();
        let mut auth = ServerAuthority::new(&cfg(), AuthorityConfig::default());
        auth.add_client(1, Vec3::ZERO);
        auth.tick_loop.advance(1.0 / 60.0, &mut counters); // tick 1
        let verdict = auth.apply_input(1, &input(1, 1.0), None, &mut counters);
        assert_eq!(verdict, InputVerdict::Accepted);
        assert!(auth.client_state(1).unwrap().position.x > 0.0);
        assert_eq!(auth.snapshot().entities.len(), 1);
        assert_eq!(counters.inputs_rejected, 0);
    }

    #[test]
    fn authority_rejects_cheats_and_bad_ticks() {
        let mut counters = NetCostCounters::default();
        let config = AuthorityConfig {
            allowed_buttons: 0b1111,
            ..AuthorityConfig::default()
        };
        let mut auth = ServerAuthority::new(&cfg(), config);
        auth.add_client(1, Vec3::ZERO);
        auth.tick_loop.advance(1.0 / 60.0, &mut counters);
        // Speed-hack move magnitude.
        assert_eq!(
            auth.apply_input(1, &input(1, 3.0), None, &mut counters),
            InputVerdict::Rejected(RejectReason::MoveTooLarge)
        );
        // Future tick beyond lead.
        assert_eq!(
            auth.apply_input(1, &input(999, 1.0), None, &mut counters),
            InputVerdict::Rejected(RejectReason::FutureTick)
        );
        // Illegal buttons.
        let mut bad = input(1, 1.0);
        bad.buttons = 1 << 20;
        assert_eq!(
            auth.apply_input(1, &bad, None, &mut counters),
            InputVerdict::Rejected(RejectReason::IllegalButtons)
        );
        // NaN.
        let mut nan = input(1, f32::NAN);
        nan.move_dir = Vec3::new(f32::NAN, 0.0, 0.0);
        assert_eq!(
            auth.apply_input(1, &nan, None, &mut counters),
            InputVerdict::Rejected(RejectReason::NonFinite)
        );
        // Teleport claim.
        assert_eq!(
            auth.apply_input(
                1,
                &input(1, 1.0),
                Some(Vec3::new(500.0, 0.0, 0.0)),
                &mut counters
            ),
            InputVerdict::Rejected(RejectReason::TeleportClaim)
        );
        // Valid, then duplicate/stale replay of the same tick.
        assert_eq!(
            auth.apply_input(1, &input(1, 1.0), None, &mut counters),
            InputVerdict::Accepted
        );
        assert_eq!(
            auth.apply_input(1, &input(1, 1.0), None, &mut counters),
            InputVerdict::Rejected(RejectReason::StaleTick)
        );
        assert_eq!(auth.client_rejections(1), 6);
        assert_eq!(counters.inputs_rejected, 6);
        // Authoritative state only moved by the one accepted input.
        assert!(auth.client_state(1).unwrap().position.x < 0.1);
    }

    #[test]
    fn authority_rate_limits_input_flood() {
        let mut counters = NetCostCounters::default();
        let config = AuthorityConfig {
            max_inputs_per_tick: 2,
            max_input_lead_ticks: 100,
            ..AuthorityConfig::default()
        };
        let mut auth = ServerAuthority::new(&cfg(), config);
        auth.add_client(1, Vec3::ZERO);
        auth.tick_loop.advance(1.0 / 60.0, &mut counters);
        assert_eq!(
            auth.apply_input(1, &input(1, 0.0), None, &mut counters),
            InputVerdict::Accepted
        );
        assert_eq!(
            auth.apply_input(1, &input(2, 0.0), None, &mut counters),
            InputVerdict::Accepted
        );
        assert_eq!(
            auth.apply_input(1, &input(3, 0.0), None, &mut counters),
            InputVerdict::Rejected(RejectReason::RateLimited)
        );
        // Next server tick resets the allowance.
        auth.tick_loop.advance(1.0 / 60.0, &mut counters);
        assert_eq!(
            auth.apply_input(1, &input(3, 0.0), None, &mut counters),
            InputVerdict::Accepted
        );
    }

    #[test]
    fn config_adapts_to_bad_link_and_recovers() {
        let ceiling = NetConfig::for_tier(2);
        let mut config = ceiling;
        assert!(!config.adapt_to_link(30.0, 0.0, &ceiling));
        assert!(config.adapt_to_link(300.0, 0.08, &ceiling));
        assert!(config.snapshot_every_ticks > ceiling.snapshot_every_ticks);
        assert!(config.interest_radius < ceiling.interest_radius);
        assert!(config.entity_budget_per_client < ceiling.entity_budget_per_client);
        assert!(config.interest_exit_radius > config.interest_radius);
        assert!(config.adapt_to_link(20.0, 0.0, &ceiling));
        assert_eq!(config, ceiling, "clean link restores tier seed");
        assert!(NetConfig::for_tier(0).snapshot_hz() < NetConfig::for_tier(2).snapshot_hz());
    }
}

// ------------------------------------------------- relay transport (Wave A)
// The NatSession FSM above now has a real transport behind its
// relay states: net_relay::RelayClient (registration + address
// learning, forwarding, keepalive/RTT, punch attempts with relay
// fallback) and net_relay::RelayServer (standalone service shape).
//
// FLAGGED DECISIONS before any internet exposure (Kevon):
// - Crypto/auth: session id is a bearer token; payloads are NOT
//   encrypted. Wrap Data payloads with DTLS-equivalent encryption
//   + Sevyn ID identity before hosting publicly. LAN/loopback and
//   in-memory transports are the proven scope today.
// - Hosting: relay needs a public UDP host + abuse/rate policy
//   (token-bucket limiter exists in net_relay; capacity/cost is a
//   hosting decision, not code).
// - Reliability/fragmentation layer sits above Data payloads
//   (snapshot delta codec in this module is the payload shape).

pub struct RelayTransport {
    pub session: NatSession,
    pub client: crate::net_relay::RelayClient,
    relay_event_sent: bool,
    inbox: Vec<(u32, Vec<u8>)>,
}

impl RelayTransport {
    pub fn new(session: NatSession, client: crate::net_relay::RelayClient) -> Self {
        Self { session, client, relay_event_sent: false, inbox: Vec::new() }
    }

    /// Drive registration + FSM transitions for one tick. When the
    /// FSM reaches AllocatingRelay, register with the relay; when
    /// the client reports Registered, feed RelayAllocated back.
    pub fn tick(&mut self, now_ms: u64, punch_target: Option<u32>) -> std::io::Result<()> {
        use crate::net_relay::ClientState;
        if self.session.state == SessionState::AllocatingRelay
            && self.client.state == ClientState::Unregistered
        {
            self.client.register()?;
        }
        self.client.tick(now_ms, punch_target)?;
        // Registration acks are processed by poll; buffer any data
        // that arrives in the same tick for poll_snapshots.
        self.inbox.extend(self.client.poll(now_ms));
        if self.session.state == SessionState::AllocatingRelay
            && self.client.state == ClientState::Registered
            && !self.relay_event_sent
        {
            self.session.handle(SessionEvent::RelayAllocated);
            self.relay_event_sent = true;
        }
        Ok(())
    }

    /// Send a snapshot payload to a peer. Refuses until the FSM is
    /// RelayConnected — no silent send on an unallocated path.
    pub fn send_snapshot(&mut self, dst_peer: u32, payload: &[u8]) -> std::io::Result<()> {
        if !self.session.via_relay() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotConnected,
                "relay transport: session not RelayConnected",
            ));
        }
        self.client.send_data(dst_peer, payload)
    }

    pub fn poll_snapshots(&mut self, now_ms: u64) -> Vec<(u32, Vec<u8>)> {
        let mut received = std::mem::take(&mut self.inbox);
        received.extend(self.client.poll(now_ms));
        if !received.is_empty() && self.session.is_connected() {
            self.session.handle(SessionEvent::TrafficReceived);
        }
        received
    }
}

#[cfg(test)]
mod wave_a_relay_tests {
    use super::*;
    use crate::net_relay::{MemoryNetwork, RelayClient, RelayConfig, RelayServer};
    use crate::tier_cost::Tier;
    use std::net::SocketAddr;

    #[test]
    fn fsm_allocating_relay_registers_and_forwards_over_memory_transport() {
        let network = MemoryNetwork::new();
        let config = RelayConfig::for_tier(Tier::High);
        let mut server = RelayServer::bind_memory(&network, config);
        let relay_addr: SocketAddr = server.local_addr().unwrap();
        // Symmetric/symmetric skips probing straight to relay.
        let mut session = NatSession::new(NatType::Symmetric, NatType::Symmetric);
        session.handle(SessionEvent::Start);
        session.handle(SessionEvent::CandidatesReady);
        assert_eq!(session.state, SessionState::AllocatingRelay);
        let client_a = RelayClient::new_memory(&network, relay_addr, 1, 42, config);
        let mut transport_a = RelayTransport::new(session, client_a);
        let mut client_b = RelayClient::new_memory(&network, relay_addr, 2, 42, config);
        client_b.register().unwrap();
        // Send before allocation is refused.
        assert!(transport_a.send_snapshot(2, b"early").is_err());
        for now in (0..2000).step_by(50) {
            server.poll(now);
            transport_a.tick(now, None).unwrap();
            client_b.tick(now, None).unwrap();
            client_b.poll(now);
            if transport_a.session.via_relay()
                && client_b.state == crate::net_relay::ClientState::Registered
            {
                break;
            }
        }
        assert!(transport_a.session.via_relay(), "{:?}", transport_a.session.state);
        transport_a.send_snapshot(2, b"snapshot-bytes").unwrap();
        let mut received = Vec::new();
        for now in (2000..4000).step_by(50) {
            server.poll(now);
            received.extend(client_b.poll(now));
            if !received.is_empty() {
                break;
            }
        }
        assert_eq!(received, vec![(1, b"snapshot-bytes".to_vec())]);
    }
}
