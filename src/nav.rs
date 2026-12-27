//! Agent world (increment 2): navmesh pathfinding + RVO
//! avoidance + behavior trees + perception, wired as one
//! deterministic fixed-step system. Each agent perceives
//! stimuli, its behavior tree decides a goal, A*+funnel
//! routes it over the navmesh, RVO picks collision-free
//! velocities. This is the system games tick (TS mirror:
//! AgentWorld in ts/engine.ts); the pieces live in
//! navmesh.rs / avoidance.rs / behavior.rs / perception.rs.

use crate::avoidance::{step_crowd, Agent as RvoAgent};
use crate::behavior::{tick, Blackboard, LeafHandler, Node, Status, TreeState, Value};
use crate::math3::{Vec2, Vec3};
use crate::navmesh::NavMesh;
use crate::perception::{hearing_strength, sight_strength, PerceptionMemory, SightConfig, StimulusKind};

/// One simulated agent. Positions are navmesh-plane Vec2
/// (x, z in world); y is the caller's ground height.
pub struct Agent {
    pub pos: Vec2,
    pub vel: Vec2,
    pub radius: f32,
    pub max_speed: f32,
    pub facing_yaw: f32,
    pub goal: Option<Vec2>,
    pub path: Vec<Vec2>,
    pub path_cursor: usize,
    pub perception: PerceptionMemory,
    pub blackboard: Blackboard,
    pub tree_state: TreeState,
    /// Set by the behavior handler each tick: where the tree
    /// wants to go (None = hold position).
    pub desired_goal: Option<Vec2>,
}

impl Agent {
    pub fn new(pos: Vec2, radius: f32, max_speed: f32) -> Self {
        Agent {
            pos,
            vel: Vec2::ZERO,
            radius,
            max_speed,
            facing_yaw: 0.0,
            goal: None,
            path: Vec::new(),
            path_cursor: 0,
            perception: PerceptionMemory::new(),
            blackboard: Blackboard::default(),
            tree_state: TreeState::default(),
            desired_goal: None,
        }
    }
}

/// A stimulus source in the world (a player, a noise).
#[derive(Clone, Copy, Debug)]
pub struct StimulusSource {
    pub pos: Vec3,
    /// Hearing radius at full loudness; 0 = silent.
    pub loudness_radius: f32,
    pub visible: bool,
}

pub struct AgentWorld {
    pub nav: NavMesh,
    pub agents: Vec<Agent>,
    pub sight: SightConfig,
    /// RVO neighbour distance / time horizon.
    pub neighbor_dist: f32,
    pub time_horizon: f32,
    /// Repath when the goal moved more than this.
    pub repath_distance: f32,
    pub time: f32,
}

impl AgentWorld {
    pub fn new(nav: NavMesh) -> Self {
        AgentWorld {
            nav,
            agents: Vec::new(),
            sight: SightConfig::default(),
            neighbor_dist: 6.0,
            time_horizon: 2.0,
            repath_distance: 1.0,
            time: 0.0,
        }
    }

    pub fn add_agent(&mut self, agent: Agent) -> usize {
        self.agents.push(agent);
        self.agents.len() - 1
    }

    /// One fixed step: perceive -> behavior -> path -> RVO ->
    /// integrate. `tree` is shared data; `handler` supplies
    /// leaf actions/conditions per agent (blackboard carries
    /// alert_level / last_known_x / last_known_z, written
    /// here before the tick; the handler sets desired_goal
    /// via the agent index it is handed... handlers are
    /// stateless w.r.t. agents, so the goal is read back
    /// from blackboard keys goal_x/goal_z when present).
    pub fn step<H: LeafHandler>(
        &mut self,
        dt: f32,
        sources: &[StimulusSource],
        tree: &Node,
        handler: &mut H,
    ) {
        self.time += dt;
        // Perceive + decide + (re)path.
        for agent in self.agents.iter_mut() {
            let eye = Vec3::new(agent.pos.x, 1.7, agent.pos.y);
            for src in sources {
                if src.visible {
                    let s = sight_strength(eye, agent.facing_yaw, src.pos, &self.sight, true);
                    if s > 0.0 {
                        agent.perception.perceive(StimulusKind::Sight, src.pos, s);
                    }
                }
                if src.loudness_radius > 0.0 {
                    let d = eye.distance(src.pos);
                    let s = hearing_strength(d, src.loudness_radius, 1.0);
                    if s > 0.0 {
                        agent.perception.perceive(StimulusKind::Sound, src.pos, s);
                    }
                }
            }
            agent.perception.update(dt);
            agent.blackboard.set("alert_level", Value::Float(agent.perception.alert_level()));
            if let Some(p) = agent.perception.last_known_position() {
                agent.blackboard.set("last_known_x", Value::Float(p.x));
                agent.blackboard.set("last_known_z", Value::Float(p.z));
            }
            let _status: Status = tick(tree, &mut agent.tree_state, &mut agent.blackboard, handler, dt);
            if let (Some(Value::Float(gx)), Some(Value::Float(gz))) = (
                agent.blackboard.get("goal_x").cloned(),
                agent.blackboard.get("goal_z").cloned(),
            ) {
                agent.desired_goal = Some(Vec2::new(gx, gz));
            }
            let want = agent.desired_goal;
            let need_path = match (want, agent.goal) {
                (Some(w), Some(g)) => w.distance(g) > self.repath_distance || agent.path.is_empty(),
                (Some(_), None) => true,
                (None, _) => false,
            };
            if need_path {
                if let Some(w) = want {
                    agent.goal = Some(w);
                    agent.path = self.nav.find_path(agent.pos, w).unwrap_or_default();
                    agent.path_cursor = 0;
                }
            }
            if want.is_none() {
                agent.goal = None;
                agent.path.clear();
            }
        }
        // Preferred velocity toward the current waypoint.
        let mut rvo: Vec<RvoAgent> = self
            .agents
            .iter()
            .map(|a| {
                let mut pref = Vec2::ZERO;
                if let Some(&wp) = a.path.get(a.path_cursor) {
                    let to = wp - a.pos;
                    if to.length() > 0.05 {
                        pref = to.normalized() * a.max_speed;
                    }
                }
                RvoAgent {
                    pos: a.pos,
                    vel: a.vel,
                    pref_vel: pref,
                    radius: a.radius,
                    max_speed: a.max_speed,
                }
            })
            .collect();
        step_crowd(&mut rvo, dt, self.neighbor_dist, self.time_horizon);
        for (agent, r) in self.agents.iter_mut().zip(rvo.iter()) {
            agent.pos = r.pos;
            agent.vel = r.vel;
            if r.vel.length() > 0.05 {
                agent.facing_yaw = r.vel.x.atan2(r.vel.y);
            }
            // Advance waypoint cursor.
            while let Some(&wp) = agent.path.get(agent.path_cursor) {
                if agent.pos.distance(wp) < (agent.radius * 1.5).max(0.3) {
                    agent.path_cursor += 1;
                } else {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::behavior::Node;

    struct Chase;
    impl LeafHandler for Chase {
        fn action(&mut self, name: &str, bb: &mut Blackboard, _dt: f32) -> Status {
            match name {
                "chase" => {
                    let x = bb.get_float("last_known_x");
                    let z = bb.get_float("last_known_z");
                    bb.set("goal_x", Value::Float(x));
                    bb.set("goal_z", Value::Float(z));
                    Status::Success
                }
                _ => Status::Failure,
            }
        }
        fn condition(&mut self, name: &str, bb: &mut Blackboard) -> bool {
            match name {
                "alerted" => bb.get_float("alert_level") > 0.2,
                _ => false,
            }
        }
    }

    fn open_nav() -> NavMesh {
        // Two quads side by side covering x -10..10, z -10..10.
        NavMesh::from_polygons(vec![
            vec![
                Vec2::new(-10.0, -10.0),
                Vec2::new(0.0, -10.0),
                Vec2::new(0.0, 10.0),
                Vec2::new(-10.0, 10.0),
            ],
            vec![
                Vec2::new(0.0, -10.0),
                Vec2::new(10.0, -10.0),
                Vec2::new(10.0, 10.0),
                Vec2::new(0.0, 10.0),
            ],
        ])
    }

    #[test]
    fn agent_perceives_chases_and_arrives() {
        let mut world = AgentWorld::new(open_nav());
        world.add_agent(Agent::new(Vec2::new(-8.0, 0.0), 0.4, 3.0));
        world.agents[0].facing_yaw = std::f32::consts::FRAC_PI_2; // face +x
        let tree = Node::Sequence(vec![
            Node::Condition("alerted".into()),
            Node::Action("chase".into()),
        ]);
        let sources = [StimulusSource {
            pos: Vec3::new(6.0, 1.7, 0.0),
            loudness_radius: 0.0,
            visible: true,
        }];
        let mut handler = Chase;
        for _ in 0..600 {
            world.step(1.0 / 60.0, &sources, &tree, &mut handler);
        }
        let a = &world.agents[0];
        assert!(a.pos.distance(Vec2::new(6.0, 0.0)) < 1.5, "pos {:?}", a.pos);
    }

    #[test]
    fn crowd_avoids_head_on_collision() {
        let mut world = AgentWorld::new(open_nav());
        world.add_agent(Agent::new(Vec2::new(-6.0, 0.0), 0.4, 2.5));
        world.add_agent(Agent::new(Vec2::new(6.0, 0.0), 0.4, 2.5));
        // Static goals via blackboard (tree does nothing).
        world.agents[0].desired_goal = Some(Vec2::new(6.0, 0.0));
        world.agents[1].desired_goal = Some(Vec2::new(-6.0, 0.0));
        world.agents[0].blackboard.set("goal_x", Value::Float(6.0));
        world.agents[0].blackboard.set("goal_z", Value::Float(0.0));
        world.agents[1].blackboard.set("goal_x", Value::Float(-6.0));
        world.agents[1].blackboard.set("goal_z", Value::Float(0.0));
        let tree = Node::Action("noop".into());
        let mut handler = Chase;
        let mut min_dist = f32::INFINITY;
        for _ in 0..600 {
            world.step(1.0 / 60.0, &[], &tree, &mut handler);
            let d = world.agents[0].pos.distance(world.agents[1].pos);
            min_dist = min_dist.min(d);
        }
        assert!(min_dist > 0.5, "agents overlapped: min_dist {min_dist}");
        assert!(world.agents[0].pos.x > 3.0, "agent 0 did not cross: {:?}", world.agents[0].pos);
        assert!(world.agents[1].pos.x < -3.0, "agent 1 did not cross: {:?}", world.agents[1].pos);
    }
}
