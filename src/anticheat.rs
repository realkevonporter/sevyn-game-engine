//! Wave B production integration (2026-12-29): ported from
//! realkevonporter/sevyn-anticheat dc61ab0389 (server-side, no kernel/DRM). Standalone crate remains the
//! reference; this is the engine call path.
//
//! Sevyn Anti-Cheat & Online — first real increment: the verification core.
//!
//! The pitch is no kernel driver and no DRM (docs/SPEC.md). What replaces
//! them is making cheating *provable* instead of trying to make the client
//! trustworthy:
//!
//! - [`Sim`]: a deterministic fixed-point simulation (i64 millimetres,
//!   integer math only — bit-identical on every platform, which float sims
//!   are not). Server and client run the same sim from the same inputs.
//! - Server-authoritative validation ([`validate_input`]): the server
//!   accepts only inputs, never positions. Speed, teleport, fire-rate and
//!   input-rate violations are rejected with named reasons.
//! - [`Replay`]: every tick's state is folded into a SHA-256 hash chain.
//!   A replay is inputs + chain; verification re-simulates and compares.
//!   Tampering with any input or state breaks the chain at that tick —
//!   deterministically, which is what makes ban appeals with replay
//!   evidence possible: the player sees exactly what the server saw.
//! - [`BehaviorAnalyzer`]: statistical detection over aim/reaction samples
//!   (snap-angle velocity, reaction-time floor) with published thresholds.
//! - Signed-build manifest verification ([`verify_build_manifest`]): file
//!   hashes checked against a manifest; a modified client binary is named.
//!
//! Honest limits: no identity/lobby/matchmaking/voice services here yet
//! (Sevyn ID + self-hostable services are the spec's next layer), no
//! cheat-intelligence network effect (EAC sees 200+ games of samples — the
//! trailing axis), and behavioral thresholds are starting values that need
//! real match data to tune. DMA/AI-aimbot arms race is permanent
//! operations, not a feature. Nothing here runs in Ring 0, ever.

pub mod online {
    // Round 2: replay forensics + online services core (ratings,
    // matchmaking, session tokens, leaderboards, report triage).
    //
    // Design stance, same as round 1: server-side, deterministic, appealable.
    // No kernel driver, no client trust. Session tokens are HMAC-SHA256 over
    // our own SHA-256 (constant-time compare); ratings are Glicko-style
    // (rating + deviation, so new players move fast and veterans are stable);
    // matchmaking widens its rating window the longer a player waits, which
    // is the honest queue-time/fairness tradeoff made explicit.

    use crate::sha256::sha256;
    fn to_hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }
    use super::{PlayerInput, Replay};

    // ------------------------------------------------------------ replay forensics
    #[derive(Clone, Debug, PartialEq)]
    pub struct ReplayDiff {
        /// First tick where inputs differ, if any.
        pub first_input_divergence: Option<u64>,
        /// First tick where hash chains differ, if any.
        pub first_chain_divergence: Option<u64>,
        pub ticks_compared: usize,
        pub inputs_differing: usize,
    }

    /// Compare two replays of (allegedly) the same match: where did they
    /// diverge, in inputs and in state chain? The appeal/forensics tool.
    pub fn diff_replays(a: &Replay, b: &Replay) -> ReplayDiff {
        let ticks = a.inputs.len().min(b.inputs.len());
        let mut first_input = None;
        let mut differing = 0usize;
        for t in 0..ticks {
            if a.inputs[t] != b.inputs[t] {
                if first_input.is_none() {
                    first_input = Some(t as u64);
                }
                differing += a.inputs[t]
                    .iter()
                    .zip(b.inputs[t].iter())
                    .filter(|(x, y)| x != y)
                    .count();
            }
        }
        let first_chain = (0..ticks)
            .find(|&t| a.chain[t] != b.chain[t])
            .map(|t| t as u64);
        ReplayDiff {
            first_input_divergence: first_input,
            first_chain_divergence: first_chain,
            ticks_compared: ticks,
            inputs_differing: differing,
        }
    }

    /// Input-stream statistics a reviewer checks first: impossible-input rate
    /// (full-deflection snap reversals), fire-rate, idle fraction.
    #[derive(Clone, Debug, Default)]
    pub struct InputStats {
        pub ticks: usize,
        pub fire_ticks: usize,
        pub idle_ticks: usize,
        pub snap_reversals: usize,
    }

    pub fn input_stats(inputs: &[Vec<PlayerInput>], player: usize) -> InputStats {
        let mut stats = InputStats {
            ticks: inputs.len(),
            ..Default::default()
        };
        let mut prev: Option<PlayerInput> = None;
        for tick in inputs {
            let Some(&input) = tick.get(player) else {
                continue;
            };
            if input.fire {
                stats.fire_ticks += 1;
            }
            if input.move_x == 0 && input.move_z == 0 && !input.fire && !input.jump {
                stats.idle_ticks += 1;
            }
            if let Some(p) = prev {
                // Yaw snap > 90 degrees in one tick while firing: inhuman.
                if input.fire && (input.yaw_mdeg - p.yaw_mdeg).abs() > 90_000 {
                    stats.snap_reversals += 1;
                }
            }
            prev = Some(input);
        }
        stats
    }

    // ------------------------------------------------------------ ratings (Glicko-style)
    #[derive(Clone, Copy, Debug)]
    pub struct Rating {
        pub rating: f64,
        /// Rating deviation: uncertainty. New players start high.
        pub deviation: f64,
        pub games: u32,
    }

    impl Default for Rating {
        fn default() -> Self {
            Rating {
                rating: 1500.0,
                deviation: 350.0,
                games: 0,
            }
        }
    }

    impl Rating {
        /// Conservative skill estimate used for matchmaking/leaderboards.
        pub fn conservative(&self) -> f64 {
            self.rating - 2.0 * self.deviation
        }
        fn g(deviation: f64) -> f64 {
            let q = std::f64::consts::LN_10 / 400.0;
            1.0 / (1.0 + 3.0 * q * q * deviation * deviation / std::f64::consts::PI.powi(2)).sqrt()
        }
        /// Expected score vs an opponent (0..1).
        pub fn expected(&self, opponent: &Rating) -> f64 {
            1.0 / (1.0
                + 10f64
                    .powf(-Self::g(opponent.deviation) * (self.rating - opponent.rating) / 400.0))
        }
        /// Glicko-1 update for one game. `score` 1 win, 0.5 draw, 0 loss.
        pub fn update(&mut self, opponent: &Rating, score: f64) {
            let q = std::f64::consts::LN_10 / 400.0;
            let g = Self::g(opponent.deviation);
            let e = self.expected(opponent);
            let d2 = 1.0 / (q * q * g * g * e * (1.0 - e));
            let denom = 1.0 / (self.deviation * self.deviation) + 1.0 / d2;
            self.rating += (q / denom) * g * (score - e);
            self.deviation = (1.0 / denom).sqrt().clamp(30.0, 350.0);
            self.games += 1;
        }
        /// Deviation grows while inactive (returning players are uncertain).
        pub fn decay_deviation(&mut self, idle_periods: f64) {
            let c = 34.6; // Glicko constant: ~100 RD over a rating period scale
            self.deviation = (self.deviation.powi(2) + c * c * idle_periods)
                .sqrt()
                .min(350.0);
        }
    }

    // ------------------------------------------------------------ matchmaking
    #[derive(Clone, Debug)]
    pub struct QueueEntry {
        pub player_id: String,
        pub rating: Rating,
        pub queued_at_s: u64,
    }

    #[derive(Clone, Debug)]
    pub struct MatchPair {
        pub a: String,
        pub b: String,
        pub rating_gap: f64,
    }

    /// Rating window grows with wait: 100 + 25/second, capped at 800.
    pub fn rating_window(waited_s: u64) -> f64 {
        (100.0 + 25.0 * waited_s as f64).min(800.0)
    }

    /// Greedy pairing: longest-waiting player first, matched with the closest
    /// rating inside their (wait-widened) window. Unmatched stay queued.
    pub fn matchmake(queue: &[QueueEntry], now_s: u64) -> (Vec<MatchPair>, Vec<String>) {
        let mut remaining: Vec<&QueueEntry> = queue.iter().collect();
        remaining.sort_by_key(|e| e.queued_at_s);
        let mut pairs = Vec::new();
        let mut i = 0;
        while i < remaining.len() {
            let entry = remaining[i];
            let window = rating_window(now_s.saturating_sub(entry.queued_at_s));
            let mut best: Option<(usize, f64)> = None;
            for (j, other) in remaining.iter().enumerate() {
                if j == i {
                    continue;
                }
                let gap = (entry.rating.rating - other.rating.rating).abs();
                if gap <= window && best.is_none_or(|(_, g)| gap < g) {
                    best = Some((j, gap));
                }
            }
            match best {
                Some((j, gap)) => {
                    let other = remaining[j];
                    pairs.push(MatchPair {
                        a: entry.player_id.clone(),
                        b: other.player_id.clone(),
                        rating_gap: gap,
                    });
                    // Remove higher index first.
                    let (hi, lo) = if j > i { (j, i) } else { (i, j) };
                    remaining.remove(hi);
                    remaining.remove(lo);
                }
                None => i += 1,
            }
        }
        (
            pairs,
            remaining.iter().map(|e| e.player_id.clone()).collect(),
        )
    }

    // ------------------------------------------------------------ session tokens
    /// HMAC-SHA256 (RFC 2104) over the in-crate SHA-256.
    pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
        let mut key_block = [0u8; 64];
        if key.len() > 64 {
            key_block[..32].copy_from_slice(&sha256(key));
        } else {
            key_block[..key.len()].copy_from_slice(key);
        }
        let inner: Vec<u8> = key_block
            .iter()
            .map(|b| b ^ 0x36)
            .chain(message.iter().copied())
            .collect();
        let outer: Vec<u8> = key_block
            .iter()
            .map(|b| b ^ 0x5c)
            .chain(sha256(&inner).iter().copied())
            .collect();
        sha256(&outer)
    }

    /// Issue a session token: `player_id.expiry_unix.hmac_hex`.
    /// The server secret never leaves the server; clients only carry this.
    pub fn issue_token(secret: &[u8], player_id: &str, expiry_unix: u64) -> String {
        let payload = format!("{player_id}.{expiry_unix}");
        format!(
            "{payload}.{}",
            to_hex(&hmac_sha256(secret, payload.as_bytes()))
        )
    }

    pub fn verify_token(secret: &[u8], token: &str, now_unix: u64) -> Result<String, String> {
        let parts: Vec<&str> = token.rsplitn(2, '.').collect();
        if parts.len() != 2 {
            return Err("malformed token".into());
        }
        let (signature, payload) = (parts[0], parts[1]);
        let expected = to_hex(&hmac_sha256(secret, payload.as_bytes()));
        // Constant-time compare.
        let (a, b) = (signature.as_bytes(), expected.as_bytes());
        if a.len() != b.len() {
            return Err("bad signature".into());
        }
        let mut diff = 0u8;
        for i in 0..a.len() {
            diff |= a[i] ^ b[i];
        }
        if diff != 0 {
            return Err("bad signature".into());
        }
        let (player, expiry) = payload.rsplit_once('.').ok_or("malformed payload")?;
        let expiry: u64 = expiry.parse().map_err(|_| "bad expiry")?;
        if now_unix > expiry {
            return Err("token expired".into());
        }
        Ok(player.to_string())
    }

    // ------------------------------------------------------------ leaderboard + reports
    #[derive(Clone, Debug, Default)]
    pub struct Leaderboard {
        pub season: u32,
        entries: Vec<(String, Rating)>,
    }

    impl Leaderboard {
        pub fn new(season: u32) -> Self {
            Leaderboard {
                season,
                entries: Vec::new(),
            }
        }
        pub fn record(&mut self, player_id: &str, rating: Rating) {
            if let Some(e) = self.entries.iter_mut().find(|(id, _)| id == player_id) {
                e.1 = rating;
            } else {
                self.entries.push((player_id.to_string(), rating));
            }
        }
        /// Top N by conservative rating (uncertain newcomers don't top boards).
        pub fn top(&self, n: usize) -> Vec<(String, f64)> {
            let mut sorted: Vec<(String, f64)> = self
                .entries
                .iter()
                .map(|(id, r)| (id.clone(), r.conservative()))
                .collect();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            sorted.truncate(n);
            sorted
        }
        pub fn rank_of(&self, player_id: &str) -> Option<usize> {
            self.top(self.entries.len())
                .iter()
                .position(|(id, _)| id == player_id)
                .map(|i| i + 1)
        }
    }

    #[derive(Clone, Debug)]
    pub struct PlayerReport {
        pub reporter: String,
        pub accused: String,
        pub category: String, // "aimbot" | "wallhack" | "griefing" | other
        pub replay_tick: Option<u64>,
        pub reporter_trust: f64, // 0..1, from past report accuracy
    }

    /// Triage score: category severity x reporter trust x evidence bonus.
    /// Higher = review first. Deterministic and explainable to moderators.
    pub fn triage_score(report: &PlayerReport) -> f64 {
        let severity = match report.category.as_str() {
            "aimbot" | "wallhack" => 3.0,
            "speedhack" => 2.5,
            "griefing" => 1.0,
            _ => 0.5,
        };
        let evidence = if report.replay_tick.is_some() {
            1.5
        } else {
            1.0
        };
        severity * report.reporter_trust.clamp(0.0, 1.0) * evidence
    }

    pub fn triage_queue(reports: &[PlayerReport]) -> Vec<(String, f64)> {
        let mut scored: Vec<(String, f64)> = reports
            .iter()
            .map(|r| (r.accused.clone(), triage_score(r)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn inputs(ticks: usize, fire_from: Option<usize>) -> Vec<Vec<PlayerInput>> {
            (0..ticks)
                .map(|t| {
                    vec![PlayerInput {
                        move_x: 500,
                        move_z: 0,
                        yaw_mdeg: t as i32 * 100,
                        pitch_mdeg: 0,
                        fire: fire_from.is_some_and(|f| t >= f),
                        jump: false,
                    }]
                })
                .collect()
        }

        #[test]
        fn replay_diff_pinpoints_divergence() {
            let a = Replay::record(1, inputs(100, None));
            let mut tampered = inputs(100, None);
            tampered[42][0].move_x = -500;
            let b = Replay::record(1, tampered);
            let diff = diff_replays(&a, &b);
            assert_eq!(diff.first_input_divergence, Some(42));
            assert_eq!(diff.first_chain_divergence, Some(42));
            assert_eq!(diff.inputs_differing, 1);
            let same = diff_replays(&a, &a);
            assert_eq!(same.first_input_divergence, None);
        }

        #[test]
        fn ratings_move_and_deviation_shrinks() {
            let mut newbie = Rating::default();
            let veteran = Rating {
                rating: 2000.0,
                deviation: 60.0,
                games: 200,
            };
            assert!(newbie.expected(&veteran) < 0.1);
            let before = newbie.rating;
            newbie.update(&veteran, 1.0); // upset win
            eprintln!(
                "upset: {before:.0} -> {:.0}, RD {:.0}",
                newbie.rating, newbie.deviation
            );
            assert!(newbie.rating > before + 50.0);
            assert!(newbie.deviation < 350.0);
            // Even match, expected result: small move.
            let mut a = Rating {
                rating: 1600.0,
                deviation: 80.0,
                games: 50,
            };
            let b = Rating {
                rating: 1600.0,
                deviation: 80.0,
                games: 50,
            };
            a.update(&b, 1.0);
            assert!(a.rating > 1600.0 && a.rating < 1650.0);
            let mut idle = Rating {
                rating: 1600.0,
                deviation: 60.0,
                games: 50,
            };
            idle.decay_deviation(10.0);
            assert!(idle.deviation > 60.0);
        }

        #[test]
        fn matchmaking_pairs_close_ratings_and_widens() {
            let entry = |id: &str, rating: f64, at: u64| QueueEntry {
                player_id: id.into(),
                rating: Rating {
                    rating,
                    deviation: 80.0,
                    games: 50,
                },
                queued_at_s: at,
            };
            let queue = vec![
                entry("a", 1500.0, 0),
                entry("b", 1520.0, 5),
                entry("c", 2400.0, 0),
            ];
            let (pairs, waiting) = matchmake(&queue, 10);
            assert_eq!(pairs.len(), 1);
            assert_eq!(waiting, vec!["c".to_string()]);
            // After a long wait the window widens enough to match c with someone.
            let queue2 = vec![entry("c", 2400.0, 0), entry("d", 1800.0, 0)];
            let (pairs2, _) = matchmake(&queue2, 60);
            assert_eq!(pairs2.len(), 1);
            assert_eq!(rating_window(0), 100.0);
            assert_eq!(rating_window(10_000), 800.0);
        }

        #[test]
        fn session_tokens_verify_expire_and_reject_tamper() {
            // RFC 4231 test case 1 for HMAC-SHA-256.
            let mac = hmac_sha256(&[0x0b; 20], b"Hi There");
            assert_eq!(
                to_hex(&mac),
                "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
            );
            let token = issue_token(b"server-secret", "kevon", 2_000_000_000);
            assert_eq!(
                verify_token(b"server-secret", &token, 1_900_000_000).unwrap(),
                "kevon"
            );
            assert!(verify_token(b"server-secret", &token, 2_100_000_000).is_err());
            assert!(verify_token(b"wrong-secret", &token, 1_900_000_000).is_err());
            let tampered = token.replacen("kevon", "admin", 1);
            assert!(verify_token(b"server-secret", &tampered, 1_900_000_000).is_err());
        }

        #[test]
        fn leaderboard_and_triage() {
            let mut board = Leaderboard::new(3);
            board.record(
                "vet",
                Rating {
                    rating: 2100.0,
                    deviation: 50.0,
                    games: 300,
                },
            );
            board.record(
                "newbie",
                Rating {
                    rating: 2200.0,
                    deviation: 340.0,
                    games: 2,
                },
            );
            board.record(
                "mid",
                Rating {
                    rating: 1700.0,
                    deviation: 70.0,
                    games: 80,
                },
            );
            let top = board.top(3);
            assert_eq!(
                top[0].0, "vet",
                "conservative rating keeps uncertain newbie off top"
            );
            assert_eq!(board.rank_of("mid"), Some(2));
            let reports = vec![
                PlayerReport {
                    reporter: "r1".into(),
                    accused: "griefer".into(),
                    category: "griefing".into(),
                    replay_tick: None,
                    reporter_trust: 0.9,
                },
                PlayerReport {
                    reporter: "r2".into(),
                    accused: "aimer".into(),
                    category: "aimbot".into(),
                    replay_tick: Some(1234),
                    reporter_trust: 0.8,
                },
            ];
            let queue = triage_queue(&reports);
            assert_eq!(queue[0].0, "aimer");
            assert!(queue[0].1 > queue[1].1);
        }

        #[test]
        fn input_stats_flags_snaps() {
            let mut stream = inputs(60, Some(10));
            stream[30][0].yaw_mdeg += 180_000; // snap while firing
            let stats = input_stats(&stream, 0);
            assert_eq!(stats.fire_ticks, 50);
            assert!(stats.snap_reversals >= 1);
        }
    }
}

use crate::sha256::sha256;

/// Fixed-point scale: positions in millimetres, velocities mm/tick.
pub const TICK_RATE: u32 = 60;
pub const MAX_SPEED_MM_PER_TICK: i64 = 120; // 7.2 m/s sprint at 60Hz
pub const WORLD_BOUND_MM: i64 = 500_000; // 500 m half-extent

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlayerInput {
    /// Desired move direction, milli-units (-1000..=1000 per axis).
    pub move_x: i32,
    pub move_z: i32,
    /// Aim yaw/pitch in millidegrees.
    pub yaw_mdeg: i32,
    pub pitch_mdeg: i32,
    pub fire: bool,
    pub jump: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlayerState {
    pub x_mm: i64,
    pub y_mm: i64,
    pub z_mm: i64,
    pub vy_mm_per_tick: i64,
    pub yaw_mdeg: i32,
    pub pitch_mdeg: i32,
    pub shots_fired: u32,
    pub last_shot_tick: u64,
}

/// Deterministic simulation. Integer math only: same inputs -> same state
/// on every platform, forever. This is the property replay verification
/// stands on.
pub struct Sim {
    pub players: Vec<PlayerState>,
    pub tick: u64,
}

impl Sim {
    pub fn new(player_count: usize) -> Self {
        Sim {
            players: vec![PlayerState::default(); player_count],
            tick: 0,
        }
    }

    pub fn step(&mut self, inputs: &[PlayerInput]) {
        assert_eq!(inputs.len(), self.players.len());
        for (state, input) in self.players.iter_mut().zip(inputs.iter()) {
            // Normalize move vector in integer space (approx: clamp length).
            let mut mx = input.move_x.clamp(-1000, 1000) as i64;
            let mut mz = input.move_z.clamp(-1000, 1000) as i64;
            let len_sq = mx * mx + mz * mz;
            if len_sq > 1_000_000 {
                // Integer sqrt approximation via f64 would break cross-
                // platform determinism guarantees we want to *prove*, so
                // use integer Newton iteration.
                let len = isqrt(len_sq as u64) as i64;
                mx = mx * 1000 / len;
                mz = mz * 1000 / len;
            }
            state.x_mm = (state.x_mm + mx * MAX_SPEED_MM_PER_TICK / 1000)
                .clamp(-WORLD_BOUND_MM, WORLD_BOUND_MM);
            state.z_mm = (state.z_mm + mz * MAX_SPEED_MM_PER_TICK / 1000)
                .clamp(-WORLD_BOUND_MM, WORLD_BOUND_MM);
            // Gravity + jump (integer).
            if input.jump && state.y_mm == 0 {
                state.vy_mm_per_tick = 90;
            }
            state.vy_mm_per_tick -= 5; // ~ gravity per tick
            state.y_mm += state.vy_mm_per_tick;
            if state.y_mm <= 0 {
                state.y_mm = 0;
                state.vy_mm_per_tick = 0;
            }
            state.yaw_mdeg = input.yaw_mdeg;
            state.pitch_mdeg = input.pitch_mdeg.clamp(-89_000, 89_000);
            if input.fire {
                state.shots_fired += 1;
                state.last_shot_tick = self.tick;
            }
        }
        self.tick += 1;
    }

    /// Canonical state bytes for hashing.
    pub fn state_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.players.len() * 48);
        out.extend_from_slice(&self.tick.to_le_bytes());
        for p in &self.players {
            out.extend_from_slice(&p.x_mm.to_le_bytes());
            out.extend_from_slice(&p.y_mm.to_le_bytes());
            out.extend_from_slice(&p.z_mm.to_le_bytes());
            out.extend_from_slice(&p.vy_mm_per_tick.to_le_bytes());
            out.extend_from_slice(&p.yaw_mdeg.to_le_bytes());
            out.extend_from_slice(&p.pitch_mdeg.to_le_bytes());
            out.extend_from_slice(&p.shots_fired.to_le_bytes());
        }
        out
    }
}

fn isqrt(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut x = n;
    let mut y = (x + 1) / 2;
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    x
}

// ------------------------------------------------- server-side validation

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Violation {
    /// Move vector beyond physical limits (speedhack attempt).
    ImpossibleMoveVector { magnitude_milli: i64 },
    /// Firing faster than the weapon allows.
    FireRateExceeded {
        ticks_since_last: u64,
        min_ticks: u64,
    },
    /// Aim snapped faster than a human hand (per-tick delta cap; the
    /// statistical layer handles subtler cases).
    ImpossibleAimSnap { delta_mdeg: i32 },
    /// Input claimed for a tick the server has already passed / far future.
    TickOutOfWindow { claimed: u64, server_tick: u64 },
}

pub struct ValidationRules {
    pub min_ticks_between_shots: u64,
    pub max_aim_delta_mdeg_per_tick: i32,
    pub tick_window: u64,
}

impl Default for ValidationRules {
    fn default() -> Self {
        ValidationRules {
            min_ticks_between_shots: 6,          // 10 shots/sec max
            max_aim_delta_mdeg_per_tick: 45_000, // 45°/tick = 2700°/s
            tick_window: 30,
        }
    }
}

/// Validate one player's input against server state. The server simulates
/// from inputs only — a client claiming a position is simply not a message
/// type that exists.
pub fn validate_input(
    state: &PlayerState,
    input: &PlayerInput,
    claimed_tick: u64,
    server_tick: u64,
    rules: &ValidationRules,
) -> Result<(), Violation> {
    if claimed_tick > server_tick + rules.tick_window
        || claimed_tick + rules.tick_window < server_tick
    {
        return Err(Violation::TickOutOfWindow {
            claimed: claimed_tick,
            server_tick,
        });
    }
    let magnitude = isqrt(
        (input.move_x as i64 * input.move_x as i64 + input.move_z as i64 * input.move_z as i64)
            as u64,
    ) as i64;
    // Small tolerance for analog-stick rounding.
    if magnitude > 1010 {
        return Err(Violation::ImpossibleMoveVector {
            magnitude_milli: magnitude,
        });
    }
    let yaw_delta = (input.yaw_mdeg - state.yaw_mdeg).abs();
    let pitch_delta = (input.pitch_mdeg - state.pitch_mdeg).abs();
    let delta = yaw_delta.max(pitch_delta);
    if delta > rules.max_aim_delta_mdeg_per_tick && server_tick > 0 {
        return Err(Violation::ImpossibleAimSnap { delta_mdeg: delta });
    }
    if input.fire && state.shots_fired > 0 {
        let since = server_tick.saturating_sub(state.last_shot_tick);
        if since < rules.min_ticks_between_shots {
            return Err(Violation::FireRateExceeded {
                ticks_since_last: since,
                min_ticks: rules.min_ticks_between_shots,
            });
        }
    }
    Ok(())
}

// ------------------------------------------------------------------- replay

/// A replay: initial player count, per-tick inputs, and the SHA-256 hash
/// chain over states. Verification re-simulates from inputs and compares
/// every link.
#[derive(Clone, Debug)]
pub struct Replay {
    pub player_count: usize,
    pub inputs: Vec<Vec<PlayerInput>>,
    /// chain[t] = SHA256(chain[t-1] || state_bytes after tick t)
    pub chain: Vec<[u8; 32]>,
}

impl Replay {
    /// Record a match from an input stream.
    pub fn record(player_count: usize, inputs: Vec<Vec<PlayerInput>>) -> Replay {
        let mut sim = Sim::new(player_count);
        let mut chain = Vec::with_capacity(inputs.len());
        let mut prev = [0u8; 32];
        for tick_inputs in &inputs {
            sim.step(tick_inputs);
            let mut buf = prev.to_vec();
            buf.extend_from_slice(&sim.state_bytes());
            prev = sha256(&buf);
            chain.push(prev);
        }
        Replay {
            player_count,
            inputs,
            chain,
        }
    }

    /// Verify by re-simulation. Ok(()) if every link matches; Err(tick) at
    /// the first tick where the chain diverges — the exact moment of
    /// tampering, shown to the player in an appeal.
    pub fn verify(&self) -> Result<(), u64> {
        if self.inputs.len() != self.chain.len() {
            return Err(self.inputs.len().min(self.chain.len()) as u64);
        }
        let mut sim = Sim::new(self.player_count);
        let mut prev = [0u8; 32];
        for (t, tick_inputs) in self.inputs.iter().enumerate() {
            if tick_inputs.len() != self.player_count {
                return Err(t as u64);
            }
            sim.step(tick_inputs);
            let mut buf = prev.to_vec();
            buf.extend_from_slice(&sim.state_bytes());
            prev = sha256(&buf);
            if prev != self.chain[t] {
                return Err(t as u64);
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------- behavioral analysis

#[derive(Clone, Copy, Debug)]
pub struct AimSample {
    pub tick: u64,
    pub yaw_mdeg: i32,
    pub pitch_mdeg: i32,
    pub fired: bool,
    /// Ticks between target becoming visible and the shot (server-measured).
    pub reaction_ticks: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct BehaviorReport {
    pub samples: usize,
    pub max_aim_velocity_deg_per_sec: f64,
    pub snap_shots: usize,         // shots within 1 tick of a >15° snap
    pub subhuman_reactions: usize, // reactions < 100ms (6 ticks @60Hz)
    pub flagged: bool,
    pub reasons: Vec<String>,
}

/// Statistical detection with published thresholds. Starting values — real
/// match data tunes these; the point is the pipeline is transparent and
/// every flag carries its evidence.
pub struct BehaviorAnalyzer {
    pub snap_threshold_deg: f64,
    pub snap_shot_limit: usize,
    pub reaction_floor_ticks: u32,
    pub reaction_limit: usize,
}

impl Default for BehaviorAnalyzer {
    fn default() -> Self {
        BehaviorAnalyzer {
            snap_threshold_deg: 15.0,
            snap_shot_limit: 3,
            reaction_floor_ticks: 6, // 100 ms — below reliable human reaction
            reaction_limit: 3,
        }
    }
}

impl BehaviorAnalyzer {
    pub fn analyze(&self, samples: &[AimSample]) -> BehaviorReport {
        let mut report = BehaviorReport {
            samples: samples.len(),
            ..Default::default()
        };
        for pair in samples.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let dt_ticks = b.tick.saturating_sub(a.tick).max(1) as f64;
            let dyaw = (b.yaw_mdeg - a.yaw_mdeg) as f64 / 1000.0;
            let dpitch = (b.pitch_mdeg - a.pitch_mdeg) as f64 / 1000.0;
            let angle = (dyaw * dyaw + dpitch * dpitch).sqrt();
            let velocity = angle / dt_ticks * TICK_RATE as f64;
            if velocity > report.max_aim_velocity_deg_per_sec {
                report.max_aim_velocity_deg_per_sec = velocity;
            }
            if b.fired && angle > self.snap_threshold_deg && dt_ticks <= 1.0 {
                report.snap_shots += 1;
            }
        }
        for s in samples {
            if let Some(r) = s.reaction_ticks {
                if r < self.reaction_floor_ticks {
                    report.subhuman_reactions += 1;
                }
            }
        }
        if report.snap_shots >= self.snap_shot_limit {
            report.flagged = true;
            report.reasons.push(format!(
                "{} snap shots (>{}° in one tick, limit {})",
                report.snap_shots, self.snap_threshold_deg, self.snap_shot_limit
            ));
        }
        if report.subhuman_reactions >= self.reaction_limit {
            report.flagged = true;
            report.reasons.push(format!(
                "{} sub-{}ms reactions (limit {})",
                report.subhuman_reactions,
                self.reaction_floor_ticks * 1000 / TICK_RATE,
                self.reaction_limit
            ));
        }
        report
    }
}

// ------------------------------------------------------------ build manifest

/// Verify files against a signed-build manifest: lines of
/// `<sha256-hex>  <path>`. Returns the list of mismatched/missing paths.
/// (Signature over the manifest itself is Sevyn ID's job; this is the
/// hash-checking core.)
pub fn verify_build_manifest(
    manifest: &str,
    read_file: &dyn Fn(&str) -> Option<Vec<u8>>,
) -> Vec<String> {
    let mut bad = Vec::new();
    for line in manifest.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((expected_hex, path)) = line.split_once("  ") else {
            bad.push(format!("malformed manifest line: {line}"));
            continue;
        };
        match read_file(path.trim()) {
            Some(bytes) => {
                if crate::sha256::sha256_hex(&bytes) != expected_hex.trim() {
                    bad.push(path.trim().to_string());
                }
            }
            None => bad.push(format!("{} (missing)", path.trim())),
        }
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scripted_inputs(ticks: usize, players: usize) -> Vec<Vec<PlayerInput>> {
        (0..ticks)
            .map(|t| {
                (0..players)
                    .map(|p| PlayerInput {
                        move_x: if (t / 30 + p) % 2 == 0 { 700 } else { -700 },
                        move_z: 500,
                        yaw_mdeg: (t as i32 * 100 + p as i32 * 1000) % 360_000,
                        pitch_mdeg: 0,
                        fire: t % 10 == 0,
                        jump: t == 50,
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn honest_replay_verifies() {
        let replay = Replay::record(4, scripted_inputs(600, 4));
        assert_eq!(replay.verify(), Ok(()));
    }

    #[test]
    fn tampered_input_fails_at_exact_tick() {
        let mut replay = Replay::record(2, scripted_inputs(300, 2));
        replay.inputs[150][0].move_x = -1000; // rewrite history
        assert_eq!(replay.verify(), Err(150));
    }

    #[test]
    fn tampered_chain_fails() {
        let mut replay = Replay::record(2, scripted_inputs(100, 2));
        replay.chain[42][0] ^= 0xff;
        assert_eq!(replay.verify(), Err(42));
    }

    #[test]
    fn sim_is_deterministic() {
        let inputs = scripted_inputs(600, 4);
        let run = || {
            let mut sim = Sim::new(4);
            for tick in &inputs {
                sim.step(tick);
            }
            sim.state_bytes()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn validation_catches_speedhack_firerate_and_snap() {
        let rules = ValidationRules::default();
        let mut state = PlayerState::default();
        // Speedhack: move vector magnitude 2000 milli.
        let speed = PlayerInput {
            move_x: 2000,
            ..Default::default()
        };
        assert!(matches!(
            validate_input(&state, &speed, 10, 10, &rules),
            Err(Violation::ImpossibleMoveVector { .. })
        ));
        // Legit input passes.
        let legit = PlayerInput {
            move_x: 707,
            move_z: 707,
            yaw_mdeg: 5_000,
            ..Default::default()
        };
        assert!(validate_input(&state, &legit, 10, 10, &rules).is_ok());
        // Fire rate.
        state.shots_fired = 1;
        state.last_shot_tick = 100;
        state.yaw_mdeg = 5_000;
        let firing = PlayerInput {
            yaw_mdeg: 5_000,
            fire: true,
            ..Default::default()
        };
        assert!(matches!(
            validate_input(&state, &firing, 102, 102, &rules),
            Err(Violation::FireRateExceeded { .. })
        ));
        assert!(validate_input(&state, &firing, 110, 110, &rules).is_ok());
        // Aim snap 90° in one tick.
        let snap = PlayerInput {
            yaw_mdeg: 95_000,
            ..Default::default()
        };
        assert!(matches!(
            validate_input(&state, &snap, 110, 110, &rules),
            Err(Violation::ImpossibleAimSnap { .. })
        ));
        // Tick window.
        assert!(matches!(
            validate_input(&state, &legit, 10_000, 110, &rules),
            Err(Violation::TickOutOfWindow { .. })
        ));
    }

    #[test]
    fn behavioral_flags_aimbot_not_human() {
        let analyzer = BehaviorAnalyzer::default();
        // Aimbot: instant 40° snaps onto targets, fires same tick,
        // 2-tick reactions.
        let mut bot = Vec::new();
        for i in 0..10u64 {
            bot.push(AimSample {
                tick: i * 30,
                yaw_mdeg: 0,
                pitch_mdeg: 0,
                fired: false,
                reaction_ticks: None,
            });
            bot.push(AimSample {
                tick: i * 30 + 1,
                yaw_mdeg: 40_000,
                pitch_mdeg: 5_000,
                fired: true,
                reaction_ticks: Some(2),
            });
        }
        let report = analyzer.analyze(&bot);
        assert!(report.flagged, "aimbot not flagged: {report:?}");
        assert!(!report.reasons.is_empty());

        // Human: smooth tracking, ~250ms reactions.
        let human: Vec<AimSample> = (0..300u64)
            .map(|t| AimSample {
                tick: t,
                yaw_mdeg: (t as i32) * 300, // 18°/s tracking
                pitch_mdeg: ((t as f64 * 0.1).sin() * 2000.0) as i32,
                fired: t % 60 == 0,
                reaction_ticks: if t % 60 == 0 { Some(15) } else { None },
            })
            .collect();
        let report = analyzer.analyze(&human);
        assert!(!report.flagged, "human flagged: {report:?}");
    }

    #[test]
    fn build_manifest_verification() {
        let files: std::collections::HashMap<&str, Vec<u8>> = [
            ("bin/game", b"binary-v1".to_vec()),
            ("data/pak", b"assets".to_vec()),
        ]
        .into_iter()
        .collect();
        let manifest = format!(
            "{}  bin/game\n{}  data/pak\n",
            crate::sha256::sha256_hex(b"binary-v1"),
            crate::sha256::sha256_hex(b"assets")
        );
        let read = |p: &str| files.get(p).cloned();
        assert!(verify_build_manifest(&manifest, &read).is_empty());
        // Modified binary is named.
        let tampered = |p: &str| {
            if p == "bin/game" {
                Some(b"binary-HACKED".to_vec())
            } else {
                files.get(p).cloned()
            }
        };
        assert_eq!(
            verify_build_manifest(&manifest, &tampered),
            vec!["bin/game".to_string()]
        );
    }
}

// ------------------------------------------------- engine integration
/// Convert an engine net input frame to the fixed-point anti-cheat
/// input. This is the server call path: `net_prediction` moves
/// inputs, this module decides whether they were legal and records
/// the hash-chained replay a ban appeal is judged against.
/// Better axis vs kernel anti-cheat: zero Ring-0 code, replay
/// evidence is inspectable by the player. Trailing axis: no
/// cheat-intelligence network effect (permanent operations).
pub fn from_net_input(frame: &crate::net_prediction::InputFrame) -> PlayerInput {
    PlayerInput {
        move_x: (frame.move_dir.x.clamp(-1.0, 1.0) * 1000.0) as i32,
        move_z: (frame.move_dir.z.clamp(-1.0, 1.0) * 1000.0) as i32,
        yaw_mdeg: (frame.yaw.to_degrees() * 1000.0) as i32,
        pitch_mdeg: 0,
        fire: frame.buttons & 1 != 0,
        jump: frame.buttons & 2 != 0,
    }
}

/// Record + verify a single-player match from engine input frames.
/// Returns the replay; verification failure names the first bad tick.
pub fn record_engine_match(frames: &[crate::net_prediction::InputFrame]) -> Replay {
    Replay::record(1, frames.iter().map(|f| vec![from_net_input(f)]).collect())
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::math3::Vec3;
    use crate::net_prediction::InputFrame;

    #[test]
    fn engine_frames_record_and_tamper_breaks_chain() {
        let frames: Vec<InputFrame> = (0..120u64)
            .map(|tick| InputFrame {
                tick,
                move_dir: Vec3::new(0.0, 0.0, 1.0),
                buttons: 0,
                yaw: 0.5,
            })
            .collect();
        let replay = record_engine_match(&frames);
        assert!(replay.verify().is_ok(), "{:?}", replay.verify());
        let mut tampered = replay.clone();
        tampered.inputs[60][0].move_x = 1000;
        assert!(
            tampered.verify().is_err(),
            "tampered input must break chain"
        );
    }
}
