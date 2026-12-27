//! Local avoidance (Step 6): RVO-style reciprocal velocity obstacles.
//! Each agent picks, from candidate velocities around its preferred velocity,
//! the one minimizing penalty = deviation from preferred + time-to-collision
//! cost against neighbors' velocity obstacles (half-responsibility: the
//! obstacle is built on relative velocity, the RVO reciprocity assumption).

use crate::math3::Vec2;

#[derive(Clone, Copy, Debug)]
pub struct Agent {
    pub pos: Vec2,
    pub vel: Vec2,
    pub radius: f32,
    pub max_speed: f32,
    pub pref_vel: Vec2,
}

/// Time to collision if `agent` moves at `vel` and `other` keeps its velocity,
/// assuming combined radius. None = no collision course. (Velocity-obstacle
/// membership test via ray vs expanded disc in relative-velocity space.)
pub fn time_to_collision(agent: &Agent, vel: Vec2, other: &Agent) -> Option<f32> {
    let rel_pos = other.pos - agent.pos;
    let rel_vel = vel - other.vel;
    let r = agent.radius + other.radius;
    let dist_sq = rel_pos.length_sq();
    if dist_sq <= r * r { return Some(0.0); } // already overlapping
    // Solve |rel_pos - rel_vel*t|^2 = r^2 for smallest positive t.
    let a = rel_vel.length_sq();
    if a < 1e-10 { return None; }
    let b = -2.0 * rel_pos.dot(rel_vel);
    let c = dist_sq - r * r;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 { return None; }
    let t = (-b - disc.sqrt()) / (2.0 * a);
    if t > 0.0 { Some(t) } else { None }
}

/// Choose a new velocity for `agent` given neighbors. Candidates: preferred
/// velocity plus a ring/grid of speeds and headings (deterministic sampling —
/// same inputs, same output, which the deterministic sim requires).
/// Penalty: |v - pref| + w / ttc for the worst neighbor within horizon.
pub fn choose_velocity(agent: &Agent, neighbors: &[Agent], time_horizon: f32) -> Vec2 {
    let mut best = agent.pref_vel;
    let mut best_penalty = f32::INFINITY;
    // Candidate set: pref, scaled prefs, and heading/speed samples.
    let mut candidates = vec![agent.pref_vel, Vec2::ZERO];
    let pref_dir = agent.pref_vel.normalized();
    let pref_speed = agent.pref_vel.length().min(agent.max_speed);
    for &speed_frac in &[1.0f32, 0.75, 0.5, 0.25] {
        for step in -8..=8i32 {
            let ang = step as f32 * (std::f32::consts::PI / 12.0); // 15° steps, ±120°
            let (s, c) = ang.sin_cos();
            let dir = Vec2::new(pref_dir.x * c - pref_dir.y * s, pref_dir.x * s + pref_dir.y * c);
            candidates.push(dir * (agent.max_speed * speed_frac));
        }
        candidates.push(pref_dir * (pref_speed * speed_frac));
    }
    for cand in candidates {
        if cand.length() > agent.max_speed + 1e-6 { continue; }
        let mut penalty = cand.distance(agent.pref_vel);
        for other in neighbors {
            if let Some(ttc) = time_to_collision(agent, cand, other) {
                if ttc < time_horizon {
                    // Reciprocal: assume other also avoids; cost rises
                    // sharply as collision becomes imminent.
                    penalty += (time_horizon - ttc) / (ttc + 0.05);
                }
            }
        }
        if penalty < best_penalty - 1e-9 {
            best_penalty = penalty;
            best = cand;
        }
    }
    best
}

/// Step a crowd: every agent chooses against the same snapshot (reciprocity),
/// then all integrate. Returns new positions/velocities in `agents`.
pub fn step_crowd(agents: &mut [Agent], dt: f32, neighbor_dist: f32, time_horizon: f32) {
    let snapshot: Vec<Agent> = agents.to_vec();
    let mut new_vels = Vec::with_capacity(agents.len());
    for (i, agent) in snapshot.iter().enumerate() {
        let neighbors: Vec<Agent> = snapshot.iter().enumerate()
            .filter(|(j, o)| *j != i && agent.pos.distance(o.pos) < neighbor_dist)
            .map(|(_, o)| *o).collect();
        new_vels.push(choose_velocity(agent, &neighbors, time_horizon));
    }
    for (agent, vel) in agents.iter_mut().zip(new_vels) {
        agent.vel = vel;
        agent.pos = agent.pos + vel * dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn agent(x: f32, y: f32, vx: f32, vy: f32) -> Agent {
        Agent { pos: Vec2::new(x, y), vel: Vec2::new(vx, vy), radius: 0.35,
                max_speed: 1.5, pref_vel: Vec2::new(vx, vy) }
    }
    #[test] fn ttc_head_on_and_miss() {
        let a = agent(0., 0., 1., 0.);
        let b = agent(4., 0., -1., 0.);
        let ttc = time_to_collision(&a, a.vel, &b).unwrap();
        // Closing 2 m/s, gap 4 - 0.7 = 3.3 -> 1.65 s.
        assert!((ttc - 1.65).abs() < 0.01, "{ttc}");
        let c = agent(4., 3., -1., 0.);
        assert!(time_to_collision(&a, a.vel, &c).is_none());
    }
    #[test] fn no_neighbors_keeps_preferred() {
        let a = agent(0., 0., 1., 0.);
        assert_eq!(choose_velocity(&a, &[], 2.0), a.pref_vel);
    }
    #[test] fn head_on_agents_avoid_and_pass() {
        let mut agents = vec![agent(-3., 0., 1.2, 0.), agent(3., 0., -1.2, 0.)];
        let mut min_dist = f32::MAX;
        for _ in 0..600 {
            // Refresh preferred velocities toward goals past each other.
            agents[0].pref_vel = Vec2::new(1.2, 0.);
            agents[1].pref_vel = Vec2::new(-1.2, 0.);
            step_crowd(&mut agents, 1.0 / 60.0, 5.0, 2.0);
            min_dist = min_dist.min(agents[0].pos.distance(agents[1].pos));
            if agents[0].pos.x > 3.0 && agents[1].pos.x < -3.0 { break; }
        }
        assert!(agents[0].pos.x > 2.0 && agents[1].pos.x < -2.0,
                "agents passed each other: {:?} {:?}", agents[0].pos, agents[1].pos);
        assert!(min_dist > 0.55, "no deep overlap, min_dist {min_dist}");
    }
    #[test] fn stationary_blocker_is_routed_around() {
        let mut agents = vec![agent(-3., 0., 1.2, 0.), agent(0., 0., 0., 0.)];
        agents[1].pref_vel = Vec2::ZERO; agents[1].max_speed = 0.0;
        for _ in 0..600 {
            agents[0].pref_vel = Vec2::new(1.2, 0.);
            step_crowd(&mut agents, 1.0 / 60.0, 5.0, 2.0);
            if agents[0].pos.x > 2.0 { break; }
        }
        assert!(agents[0].pos.x > 2.0, "got past blocker: {:?}", agents[0].pos);
    }
}
