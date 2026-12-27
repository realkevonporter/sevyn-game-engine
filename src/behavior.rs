//! Behavior trees (Step 6): sequence/selector/parallel/decorators,
//! blackboard, tick semantics. Actions/conditions are named leaves resolved
//! by the game through a handler trait — the tree itself is data, so it can
//! be authored in Sevyn Code / by the agent and serialized in cook.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status { Success, Failure, Running }

#[derive(Clone, Debug, PartialEq)]
pub enum Value { Bool(bool), Float(f32), Int(i64), Str(String) }

#[derive(Clone, Debug, Default)]
pub struct Blackboard { values: HashMap<String, Value> }
impl Blackboard {
    pub fn set(&mut self, key: &str, v: Value) { self.values.insert(key.into(), v); }
    pub fn get(&self, key: &str) -> Option<&Value> { self.values.get(key) }
    pub fn get_bool(&self, key: &str) -> bool {
        matches!(self.values.get(key), Some(Value::Bool(true)))
    }
    pub fn get_float(&self, key: &str) -> f32 {
        match self.values.get(key) { Some(Value::Float(f)) => *f, _ => 0.0 }
    }
    pub fn remove(&mut self, key: &str) { self.values.remove(key); }
}

#[derive(Clone, Debug)]
pub enum Node {
    /// Run children in order; fail on first failure, succeed when all succeed.
    /// Memory: resumes at the running child next tick.
    Sequence(Vec<Node>),
    /// Reactive sequence: re-evaluates from the first child every tick
    /// (for guard conditions that must hold continuously).
    ReactiveSequence(Vec<Node>),
    /// Try children in order; succeed on first success.
    Selector(Vec<Node>),
    /// Tick all children; policy decides success/failure thresholds.
    Parallel { children: Vec<Node>, success_threshold: usize, failure_threshold: usize },
    /// Invert success/failure (Running passes through).
    Inverter(Box<Node>),
    /// Always succeed (unless Running).
    Succeeder(Box<Node>),
    /// Repeat child N times (None = forever, until it fails).
    Repeater { child: Box<Node>, count: Option<u32> },
    /// Gate: only tick child if blackboard bool key is true.
    BlackboardGate { key: String, child: Box<Node> },
    /// Named leaf: game logic via handler.
    Action(String),
    Condition(String),
}

/// Game-side leaf execution. `dt` seconds since last tick.
pub trait LeafHandler {
    fn action(&mut self, name: &str, bb: &mut Blackboard, dt: f32) -> Status;
    fn condition(&mut self, name: &str, bb: &mut Blackboard) -> bool;
}

/// Runtime state parallel to the (immutable) tree definition: memory-sequence
/// child indices and repeater counts, keyed by node path.
#[derive(Default)]
pub struct TreeState { memory: HashMap<Vec<usize>, usize>, counts: HashMap<Vec<usize>, u32> }
impl TreeState {
    pub fn reset(&mut self) { self.memory.clear(); self.counts.clear(); }
}

pub fn tick<H: LeafHandler>(
    node: &Node, state: &mut TreeState, bb: &mut Blackboard, handler: &mut H, dt: f32,
) -> Status {
    tick_at(node, state, bb, handler, dt, &mut Vec::new())
}

fn tick_at<H: LeafHandler>(
    node: &Node, state: &mut TreeState, bb: &mut Blackboard, handler: &mut H, dt: f32,
    path: &mut Vec<usize>,
) -> Status {
    match node {
        Node::Action(name) => handler.action(name, bb, dt),
        Node::Condition(name) => if handler.condition(name, bb) { Status::Success } else { Status::Failure },
        Node::Sequence(children) => {
            let start = state.memory.get(path).copied().unwrap_or(0);
            for (i, child) in children.iter().enumerate().skip(start) {
                path.push(i);
                let s = tick_at(child, state, bb, handler, dt, path);
                path.pop();
                match s {
                    Status::Success => continue,
                    Status::Running => { state.memory.insert(path.clone(), i); return Status::Running; }
                    Status::Failure => { state.memory.remove(path); return Status::Failure; }
                }
            }
            state.memory.remove(path);
            Status::Success
        }
        Node::ReactiveSequence(children) => {
            for (i, child) in children.iter().enumerate() {
                path.push(i);
                let s = tick_at(child, state, bb, handler, dt, path);
                path.pop();
                if s != Status::Success { return s; }
            }
            Status::Success
        }
        Node::Selector(children) => {
            for (i, child) in children.iter().enumerate() {
                path.push(i);
                let s = tick_at(child, state, bb, handler, dt, path);
                path.pop();
                if s != Status::Failure { return s; }
            }
            Status::Failure
        }
        Node::Parallel { children, success_threshold, failure_threshold } => {
            let (mut ok, mut fail) = (0usize, 0usize);
            for (i, child) in children.iter().enumerate() {
                path.push(i);
                let s = tick_at(child, state, bb, handler, dt, path);
                path.pop();
                match s { Status::Success => ok += 1, Status::Failure => fail += 1, Status::Running => {} }
            }
            if ok >= *success_threshold { Status::Success }
            else if fail >= *failure_threshold { Status::Failure }
            else { Status::Running }
        }
        Node::Inverter(child) => match tick_at(child, state, bb, handler, dt, path) {
            Status::Success => Status::Failure,
            Status::Failure => Status::Success,
            Status::Running => Status::Running,
        },
        Node::Succeeder(child) => match tick_at(child, state, bb, handler, dt, path) {
            Status::Running => Status::Running,
            _ => Status::Success,
        },
        Node::Repeater { child, count } => {
            let done = state.counts.get(path).copied().unwrap_or(0);
            if let Some(max) = count { if done >= *max { return Status::Success; } }
            match tick_at(child, state, bb, handler, dt, path) {
                Status::Success => {
                    let done = done + 1;
                    if count.map(|max| done >= max).unwrap_or(false) {
                        state.counts.remove(path);
                        Status::Success
                    } else {
                        state.counts.insert(path.clone(), done);
                        Status::Running
                    }
                }
                other => { state.counts.remove(path); other }
            }
        }
        Node::BlackboardGate { key, child } => {
            if bb.get_bool(key) { tick_at(child, state, bb, handler, dt, path) }
            else { Status::Failure }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Handler { log: Vec<String>, running_left: HashMap<String, u32>, conds: HashMap<String, bool> }
    impl Handler {
        fn new() -> Self { Self { log: vec![], running_left: HashMap::new(), conds: HashMap::new() } }
    }
    impl LeafHandler for Handler {
        fn action(&mut self, name: &str, _bb: &mut Blackboard, _dt: f32) -> Status {
            self.log.push(name.into());
            if name == "fail" { return Status::Failure; }
            let left = self.running_left.entry(name.into()).or_insert(0);
            if *left > 0 { *left -= 1; return Status::Running; }
            Status::Success
        }
        fn condition(&mut self, name: &str, _bb: &mut Blackboard) -> bool {
            self.conds.get(name).copied().unwrap_or(false)
        }
    }
    #[test] fn sequence_memory_resumes() {
        let tree = Node::Sequence(vec![Node::Action("a".into()), Node::Action("b".into())]);
        let mut h = Handler::new(); h.running_left.insert("b".into(), 2);
        let mut st = TreeState::default(); let mut bb = Blackboard::default();
        assert_eq!(tick(&tree, &mut st, &mut bb, &mut h, 0.1), Status::Running);
        assert_eq!(tick(&tree, &mut st, &mut bb, &mut h, 0.1), Status::Running);
        assert_eq!(tick(&tree, &mut st, &mut bb, &mut h, 0.1), Status::Success);
        // "a" ran once (memory), "b" three times.
        assert_eq!(h.log.iter().filter(|n| *n == "a").count(), 1);
        assert_eq!(h.log.iter().filter(|n| *n == "b").count(), 3);
    }
    #[test] fn selector_and_decorators() {
        let tree = Node::Selector(vec![
            Node::Sequence(vec![Node::Condition("sees_player".into()), Node::Action("chase".into())]),
            Node::Action("patrol".into()),
        ]);
        let mut h = Handler::new();
        let mut st = TreeState::default(); let mut bb = Blackboard::default();
        assert_eq!(tick(&tree, &mut st, &mut bb, &mut h, 0.1), Status::Success);
        assert_eq!(h.log, vec!["patrol"]);
        h.conds.insert("sees_player".into(), true); h.log.clear();
        assert_eq!(tick(&tree, &mut st, &mut bb, &mut h, 0.1), Status::Success);
        assert_eq!(h.log, vec!["chase"]);
        let inv = Node::Inverter(Box::new(Node::Action("fail".into())));
        assert_eq!(tick(&inv, &mut st, &mut bb, &mut h, 0.1), Status::Success);
        let suc = Node::Succeeder(Box::new(Node::Action("fail".into())));
        assert_eq!(tick(&suc, &mut st, &mut bb, &mut h, 0.1), Status::Success);
    }
    #[test] fn parallel_thresholds_and_gate_and_repeater() {
        let tree = Node::Parallel {
            children: vec![Node::Action("a".into()), Node::Action("fail".into()), Node::Action("b".into())],
            success_threshold: 2, failure_threshold: 2,
        };
        let mut h = Handler::new();
        let mut st = TreeState::default(); let mut bb = Blackboard::default();
        assert_eq!(tick(&tree, &mut st, &mut bb, &mut h, 0.1), Status::Success);
        let gated = Node::BlackboardGate { key: "alert".into(), child: Box::new(Node::Action("a".into())) };
        assert_eq!(tick(&gated, &mut st, &mut bb, &mut h, 0.1), Status::Failure);
        bb.set("alert", Value::Bool(true));
        assert_eq!(tick(&gated, &mut st, &mut bb, &mut h, 0.1), Status::Success);
        let rep = Node::Repeater { child: Box::new(Node::Action("a".into())), count: Some(3) };
        assert_eq!(tick(&rep, &mut st, &mut bb, &mut h, 0.1), Status::Running);
        assert_eq!(tick(&rep, &mut st, &mut bb, &mut h, 0.1), Status::Running);
        assert_eq!(tick(&rep, &mut st, &mut bb, &mut h, 0.1), Status::Success);
    }
    #[test] fn reactive_sequence_rechecks_guard() {
        let tree = Node::ReactiveSequence(vec![
            Node::Condition("has_ammo".into()), Node::Action("shoot".into())]);
        let mut h = Handler::new(); h.conds.insert("has_ammo".into(), true);
        h.running_left.insert("shoot".into(), 5);
        let mut st = TreeState::default(); let mut bb = Blackboard::default();
        assert_eq!(tick(&tree, &mut st, &mut bb, &mut h, 0.1), Status::Running);
        h.conds.insert("has_ammo".into(), false);
        assert_eq!(tick(&tree, &mut st, &mut bb, &mut h, 0.1), Status::Failure);
    }
}
