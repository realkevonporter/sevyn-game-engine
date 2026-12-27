//! Visual shader/material graph: typed node graph, validation
//! (arity, type checking with scalar broadcast, cycle
//! detection, identifier/parameter checks), topological
//! compilation to real WGSL for the engine's PBR material
//! inputs (engine track D).
//!
//! Ported from `gameplay-tools-net/src/shader_graph.rs` and
//! extended for the engine: world-normal / view-dir /
//! world-position inputs, Fresnel, trig/abs/floor/fract/
//! sqrt/negate, vec append, vec2/vec4 parameters, dead-node
//! elimination at codegen, a full-module emitter (parameter
//! uniform + texture/sampler bindings) alongside the bare
//! `evaluate_surface` function, and CPU constant folding for
//! editor previews.
//!
//! Graphs are plain data — Sevyn Code and the agent both
//! author them. Codegen produces a `PbrSurface` with the
//! same fields the hand-written material path consumes
//! (base_color / metallic / roughness / tangent-space
//! normal / emissive / alpha, matching `mesh::DrawMesh`'s
//! PBR factors), so graph materials shade through the same
//! GGX path in the wgpu backend, not a divergent one.
//! Roughness is clamped to [0.04, 1] and metallic/alpha to
//! [0, 1] in the emitted code, matching the backend.

use std::collections::{BTreeMap, BTreeSet};

pub type NodeId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortType {
    Scalar,
    Vec2,
    Vec3,
    Vec4,
}

impl PortType {
    pub fn components(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 => 4,
        }
    }
    pub fn wgsl(self) -> &'static str {
        match self {
            Self::Scalar => "f32",
            Self::Vec2 => "vec2<f32>",
            Self::Vec3 => "vec3<f32>",
            Self::Vec4 => "vec4<f32>",
        }
    }
    /// Binary-op result: scalar broadcasts, equal widths
    /// combine, mismatched widths are a type error.
    pub fn combine(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Scalar, t) | (t, Self::Scalar) => Some(t),
            (a, b) if a == b => Some(a),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum NodeKind {
    Constant(f32),
    ConstantVec2([f32; 2]),
    ConstantVec3([f32; 3]),
    ConstantVec4([f32; 4]),
    /// Exposed material parameters (instance-tunable).
    Parameter {
        name: String,
        default: f32,
    },
    ParameterVec2 {
        name: String,
        default: [f32; 2],
    },
    ParameterVec3 {
        name: String,
        default: [f32; 3],
    },
    ParameterVec4 {
        name: String,
        default: [f32; 4],
    },
    Uv,
    Time,
    /// Interpolated world-space normal (normalized in codegen
    /// only when fed through Normalize; raw here).
    WorldNormal,
    /// Normalized direction from surface to camera.
    ViewDir,
    WorldPosition,
    /// textureSample(tex_<name>, sampler_<name>, uv) -> vec4.
    /// Optional input 0: uv override (vec2).
    TextureSample {
        name: String,
    },
    Add,
    Subtract,
    Multiply,
    Divide,
    Pow,
    Min,
    Max,
    /// mix(a, b, t)
    Mix,
    /// clamp(x, lo, hi), scalar bounds broadcast.
    Clamp,
    Saturate,
    Normalize,
    Length,
    Dot,
    Sin,
    Cos,
    Abs,
    Floor,
    Fract,
    Sqrt,
    Negate,
    /// (scalar, scalar) -> vec2; (x3) -> vec3; (x4) -> vec4.
    AppendVec2,
    AppendVec3,
    AppendVec4,
    /// pow(1 - saturate(dot(normal, view)), power):
    /// inputs normal vec3, view vec3, power scalar.
    Fresnel,
    /// Component swizzle, e.g. "rgb", "x", "yz".
    Swizzle(String),
    /// Tangent-space normal unpack: rgb 0..1 -> -1..1, normalized.
    NormalUnpack,
    /// Terminal PBR surface. Inputs: base_color vec3,
    /// metallic scalar, roughness scalar, normal vec3,
    /// emissive vec3, alpha scalar. Missing inputs use
    /// defaults (white, 0, 0.5, +Z, black, 1).
    PbrOutput,
}

impl NodeKind {
    pub fn arity(&self) -> (usize, usize) {
        match self {
            Self::Constant(_)
            | Self::ConstantVec2(_)
            | Self::ConstantVec3(_)
            | Self::ConstantVec4(_)
            | Self::Parameter { .. }
            | Self::ParameterVec2 { .. }
            | Self::ParameterVec3 { .. }
            | Self::ParameterVec4 { .. }
            | Self::Uv
            | Self::Time
            | Self::WorldNormal
            | Self::ViewDir
            | Self::WorldPosition => (0, 0),
            Self::TextureSample { .. } => (0, 1),
            Self::Saturate
            | Self::Normalize
            | Self::Length
            | Self::Sin
            | Self::Cos
            | Self::Abs
            | Self::Floor
            | Self::Fract
            | Self::Sqrt
            | Self::Negate
            | Self::Swizzle(_)
            | Self::NormalUnpack => (1, 1),
            Self::Add
            | Self::Subtract
            | Self::Multiply
            | Self::Divide
            | Self::Pow
            | Self::Min
            | Self::Max
            | Self::Dot
            | Self::AppendVec2 => (2, 2),
            Self::Mix | Self::Clamp | Self::AppendVec3 | Self::Fresnel => (3, 3),
            Self::AppendVec4 => (4, 4),
            Self::PbrOutput => (0, 6),
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            Self::Constant(_) => "Constant",
            Self::ConstantVec2(_) => "ConstantVec2",
            Self::ConstantVec3(_) => "ConstantVec3",
            Self::ConstantVec4(_) => "ConstantVec4",
            Self::Parameter { .. } => "Parameter",
            Self::ParameterVec2 { .. } => "ParameterVec2",
            Self::ParameterVec3 { .. } => "ParameterVec3",
            Self::ParameterVec4 { .. } => "ParameterVec4",
            Self::Uv => "Uv",
            Self::Time => "Time",
            Self::WorldNormal => "WorldNormal",
            Self::ViewDir => "ViewDir",
            Self::WorldPosition => "WorldPosition",
            Self::TextureSample { .. } => "TextureSample",
            Self::Add => "Add",
            Self::Subtract => "Subtract",
            Self::Multiply => "Multiply",
            Self::Divide => "Divide",
            Self::Pow => "Pow",
            Self::Min => "Min",
            Self::Max => "Max",
            Self::Mix => "Mix",
            Self::Clamp => "Clamp",
            Self::Saturate => "Saturate",
            Self::Normalize => "Normalize",
            Self::Length => "Length",
            Self::Dot => "Dot",
            Self::Sin => "Sin",
            Self::Cos => "Cos",
            Self::Abs => "Abs",
            Self::Floor => "Floor",
            Self::Fract => "Fract",
            Self::Sqrt => "Sqrt",
            Self::Negate => "Negate",
            Self::AppendVec2 => "AppendVec2",
            Self::AppendVec3 => "AppendVec3",
            Self::AppendVec4 => "AppendVec4",
            Self::Fresnel => "Fresnel",
            Self::Swizzle(_) => "Swizzle",
            Self::NormalUnpack => "NormalUnpack",
            Self::PbrOutput => "PbrOutput",
        }
    }
    fn parameter(&self) -> Option<(&str, PortType)> {
        match self {
            Self::Parameter { name, .. } => Some((name, PortType::Scalar)),
            Self::ParameterVec2 { name, .. } => Some((name, PortType::Vec2)),
            Self::ParameterVec3 { name, .. } => Some((name, PortType::Vec3)),
            Self::ParameterVec4 { name, .. } => Some((name, PortType::Vec4)),
            _ => None,
        }
    }
    fn constants_finite(&self) -> bool {
        match self {
            Self::Constant(v) => v.is_finite(),
            Self::ConstantVec2(v) => v.iter().all(|c| c.is_finite()),
            Self::ConstantVec3(v) => v.iter().all(|c| c.is_finite()),
            Self::ConstantVec4(v) => v.iter().all(|c| c.is_finite()),
            Self::Parameter { default, .. } => default.is_finite(),
            Self::ParameterVec2 { default, .. } => default.iter().all(|c| c.is_finite()),
            Self::ParameterVec3 { default, .. } => default.iter().all(|c| c.is_finite()),
            Self::ParameterVec4 { default, .. } => default.iter().all(|c| c.is_finite()),
            _ => true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub id: NodeId,
    pub kind: NodeKind,
    /// Input node ids in port order; None = unconnected.
    pub inputs: Vec<Option<NodeId>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GraphError {
    DuplicateNode(NodeId),
    UnknownInput { node: NodeId, input: NodeId },
    MissingInput { node: NodeId, port: usize },
    TooManyInputs { node: NodeId },
    Cycle(Vec<NodeId>),
    TypeMismatch { node: NodeId, message: String },
    NoOutput,
    MultipleOutputs,
    InvalidSwizzle { node: NodeId, pattern: String },
    InvalidName { node: NodeId, name: String },
    DuplicateParameter { name: String },
    NonFiniteConstant { node: NodeId },
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateNode(id) => write!(f, "duplicate node id {id}"),
            Self::UnknownInput { node, input } => {
                write!(f, "node {node} references unknown input {input}")
            }
            Self::MissingInput { node, port } => {
                write!(f, "node {node} input port {port} is unconnected")
            }
            Self::TooManyInputs { node } => write!(f, "node {node} has too many inputs"),
            Self::Cycle(path) => write!(f, "cycle in graph: {path:?}"),
            Self::TypeMismatch { node, message } => write!(f, "node {node}: {message}"),
            Self::NoOutput => write!(f, "graph has no PbrOutput node"),
            Self::MultipleOutputs => write!(f, "graph has multiple PbrOutput nodes"),
            Self::InvalidSwizzle { node, pattern } => {
                write!(f, "node {node}: invalid swizzle '{pattern}'")
            }
            Self::InvalidName { node, name } => {
                write!(f, "node {node}: '{name}' is not a valid WGSL identifier")
            }
            Self::DuplicateParameter { name } => {
                write!(f, "parameter '{name}' declared more than once")
            }
            Self::NonFiniteConstant { node } => {
                write!(f, "node {node}: constant/default is not finite")
            }
        }
    }
}
impl std::error::Error for GraphError {}

/// WGSL identifiers the graph may emit for parameters and
/// textures: `[A-Za-z_][A-Za-z0-9_]*`, not a reserved word.
pub fn valid_wgsl_ident(name: &str) -> bool {
    const RESERVED: &[&str] = &[
        "fn",
        "let",
        "var",
        "const",
        "struct",
        "return",
        "if",
        "else",
        "for",
        "while",
        "loop",
        "break",
        "continue",
        "switch",
        "case",
        "default",
        "true",
        "false",
        "params",
        "uv",
        "time",
        "surface",
        "world_normal",
        "view_dir",
        "world_position",
    ];
    !name.is_empty()
        && name.len() <= 64
        && !RESERVED.contains(&name)
        && name
            .chars()
            .next()
            .map(|c| c.is_ascii_alphabetic() || c == '_')
            .unwrap_or(false)
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[derive(Clone, Debug, Default)]
pub struct ShaderGraph {
    pub nodes: BTreeMap<NodeId, Node>,
    next_id: NodeId,
}

impl ShaderGraph {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(&mut self, kind: NodeKind, inputs: Vec<Option<NodeId>>) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        self.nodes.insert(id, Node { id, kind, inputs });
        id
    }
    pub fn add_with_id(&mut self, node: Node) -> Result<(), GraphError> {
        if self.nodes.contains_key(&node.id) {
            return Err(GraphError::DuplicateNode(node.id));
        }
        self.next_id = self.next_id.max(node.id + 1);
        self.nodes.insert(node.id, node);
        Ok(())
    }
    /// Connect `input` to `node`'s port, growing the port
    /// list with unconnected slots as needed.
    pub fn connect(&mut self, node: NodeId, port: usize, input: Option<NodeId>) -> bool {
        match self.nodes.get_mut(&node) {
            Some(n) => {
                if n.inputs.len() <= port {
                    n.inputs.resize(port + 1, None);
                }
                n.inputs[port] = input;
                true
            }
            None => false,
        }
    }
    pub fn remove(&mut self, id: NodeId) -> bool {
        let removed = self.nodes.remove(&id).is_some();
        if removed {
            for node in self.nodes.values_mut() {
                for input in node.inputs.iter_mut() {
                    if *input == Some(id) {
                        *input = None;
                    }
                }
            }
        }
        removed
    }
    pub fn output_node(&self) -> Option<NodeId> {
        self.nodes
            .values()
            .find(|n| matches!(n.kind, NodeKind::PbrOutput))
            .map(|n| n.id)
    }
    /// Nodes reachable from the output (codegen emits only
    /// these; the rest are editor dead weight).
    pub fn reachable_nodes(&self) -> BTreeSet<NodeId> {
        let mut seen = BTreeSet::new();
        if let Some(out) = self.output_node() {
            let mut stack = vec![out];
            while let Some(id) = stack.pop() {
                if seen.insert(id) {
                    if let Some(n) = self.nodes.get(&id) {
                        stack.extend(n.inputs.iter().flatten().copied());
                    }
                }
            }
        }
        seen
    }
    pub fn unreachable_nodes(&self) -> Vec<NodeId> {
        let reachable = self.reachable_nodes();
        self.nodes
            .keys()
            .filter(|id| !reachable.contains(id))
            .copied()
            .collect()
    }

    /// Full validation; on success returns the inferred
    /// output type of every node.
    pub fn validate(&self) -> Result<BTreeMap<NodeId, PortType>, GraphError> {
        let outputs: Vec<NodeId> = self
            .nodes
            .values()
            .filter(|n| matches!(n.kind, NodeKind::PbrOutput))
            .map(|n| n.id)
            .collect();
        if outputs.is_empty() {
            return Err(GraphError::NoOutput);
        }
        if outputs.len() > 1 {
            return Err(GraphError::MultipleOutputs);
        }
        let mut parameters: BTreeSet<&str> = BTreeSet::new();
        for node in self.nodes.values() {
            let (min, max) = node.kind.arity();
            if node.inputs.len() > max {
                return Err(GraphError::TooManyInputs { node: node.id });
            }
            for (port, input) in node.inputs.iter().enumerate() {
                match input {
                    Some(id) if !self.nodes.contains_key(id) => {
                        return Err(GraphError::UnknownInput {
                            node: node.id,
                            input: *id,
                        });
                    }
                    None if port < min => {
                        return Err(GraphError::MissingInput {
                            node: node.id,
                            port,
                        });
                    }
                    _ => {}
                }
            }
            if node.inputs.len() < min {
                return Err(GraphError::MissingInput {
                    node: node.id,
                    port: node.inputs.len(),
                });
            }
            if !node.kind.constants_finite() {
                return Err(GraphError::NonFiniteConstant { node: node.id });
            }
            if let NodeKind::Swizzle(pattern) = &node.kind {
                let valid = !pattern.is_empty()
                    && pattern.len() <= 4
                    && pattern.chars().all(|c| "xyzwrgba".contains(c));
                if !valid {
                    return Err(GraphError::InvalidSwizzle {
                        node: node.id,
                        pattern: pattern.clone(),
                    });
                }
            }
            if let Some((name, _)) = node.kind.parameter() {
                if !valid_wgsl_ident(name) {
                    return Err(GraphError::InvalidName {
                        node: node.id,
                        name: name.to_string(),
                    });
                }
                if !parameters.insert(name) {
                    return Err(GraphError::DuplicateParameter {
                        name: name.to_string(),
                    });
                }
            }
            if let NodeKind::TextureSample { name } = &node.kind {
                if !valid_wgsl_ident(name) {
                    return Err(GraphError::InvalidName {
                        node: node.id,
                        name: name.clone(),
                    });
                }
            }
        }
        let order = self.topological_order()?;
        let mut types: BTreeMap<NodeId, PortType> = BTreeMap::new();
        for id in order {
            let node = &self.nodes[&id];
            let input_types: Vec<Option<PortType>> = node
                .inputs
                .iter()
                .map(|i| i.and_then(|id| types.get(&id).copied()))
                .collect();
            let ty = self.infer_type(node, &input_types)?;
            types.insert(id, ty);
        }
        Ok(types)
    }

    fn infer_type(&self, node: &Node, inputs: &[Option<PortType>]) -> Result<PortType, GraphError> {
        let mismatch = |message: String| GraphError::TypeMismatch {
            node: node.id,
            message,
        };
        let need = |port: usize| -> Result<PortType, GraphError> {
            inputs
                .get(port)
                .copied()
                .flatten()
                .ok_or(GraphError::MissingInput {
                    node: node.id,
                    port,
                })
        };
        Ok(match &node.kind {
            NodeKind::Constant(_) | NodeKind::Parameter { .. } | NodeKind::Time => PortType::Scalar,
            NodeKind::ConstantVec2(_) | NodeKind::ParameterVec2 { .. } | NodeKind::Uv => {
                PortType::Vec2
            }
            NodeKind::ConstantVec3(_)
            | NodeKind::ParameterVec3 { .. }
            | NodeKind::WorldNormal
            | NodeKind::ViewDir
            | NodeKind::WorldPosition => PortType::Vec3,
            NodeKind::ConstantVec4(_) | NodeKind::ParameterVec4 { .. } => PortType::Vec4,
            NodeKind::TextureSample { .. } => {
                if let Some(Some(uv_ty)) = inputs.first() {
                    if *uv_ty != PortType::Vec2 {
                        return Err(mismatch(format!(
                            "TextureSample uv override needs Vec2, got {uv_ty:?}"
                        )));
                    }
                }
                PortType::Vec4
            }
            NodeKind::Add
            | NodeKind::Subtract
            | NodeKind::Multiply
            | NodeKind::Divide
            | NodeKind::Pow
            | NodeKind::Min
            | NodeKind::Max => {
                let (a, b) = (need(0)?, need(1)?);
                a.combine(b).ok_or_else(|| {
                    mismatch(format!(
                        "{} cannot combine {a:?} and {b:?}",
                        node.kind.label()
                    ))
                })?
            }
            NodeKind::Mix => {
                let (a, b, t) = (need(0)?, need(1)?, need(2)?);
                let ab = a
                    .combine(b)
                    .ok_or_else(|| mismatch(format!("Mix cannot combine {a:?} and {b:?}")))?;
                if t != PortType::Scalar && t != ab {
                    return Err(mismatch(format!(
                        "Mix factor must be scalar or {ab:?}, got {t:?}"
                    )));
                }
                ab
            }
            NodeKind::Clamp => {
                let x = need(0)?;
                for port in 1..=2 {
                    let bound = need(port)?;
                    if bound != PortType::Scalar && bound != x {
                        return Err(mismatch(format!(
                            "Clamp bound must be scalar or {x:?}, got {bound:?}"
                        )));
                    }
                }
                x
            }
            NodeKind::Saturate
            | NodeKind::Sin
            | NodeKind::Cos
            | NodeKind::Abs
            | NodeKind::Floor
            | NodeKind::Fract
            | NodeKind::Sqrt
            | NodeKind::Negate => need(0)?,
            NodeKind::Normalize => {
                let t = need(0)?;
                if t == PortType::Scalar {
                    return Err(mismatch("Normalize needs a vector".into()));
                }
                t
            }
            NodeKind::Length => {
                need(0)?;
                PortType::Scalar
            }
            NodeKind::Dot => {
                let (a, b) = (need(0)?, need(1)?);
                if a != b || a == PortType::Scalar {
                    return Err(mismatch(format!(
                        "Dot needs equal vectors, got {a:?} and {b:?}"
                    )));
                }
                PortType::Scalar
            }
            NodeKind::AppendVec2 | NodeKind::AppendVec3 | NodeKind::AppendVec4 => {
                let count = node.kind.arity().0;
                for port in 0..count {
                    if need(port)? != PortType::Scalar {
                        return Err(mismatch(format!(
                            "{} input {port} must be scalar",
                            node.kind.label()
                        )));
                    }
                }
                match count {
                    2 => PortType::Vec2,
                    3 => PortType::Vec3,
                    _ => PortType::Vec4,
                }
            }
            NodeKind::Fresnel => {
                for port in 0..2 {
                    if need(port)? != PortType::Vec3 {
                        return Err(mismatch(format!("Fresnel input {port} must be Vec3")));
                    }
                }
                if need(2)? != PortType::Scalar {
                    return Err(mismatch("Fresnel power must be scalar".into()));
                }
                PortType::Scalar
            }
            NodeKind::Swizzle(pattern) => {
                let t = need(0)?;
                let max_index = pattern
                    .chars()
                    .map(|c| match c {
                        'x' | 'r' => 0,
                        'y' | 'g' => 1,
                        'z' | 'b' => 2,
                        _ => 3,
                    })
                    .max()
                    .unwrap_or(0);
                if max_index >= t.components() {
                    return Err(mismatch(format!(
                        "swizzle '{pattern}' exceeds {t:?} components"
                    )));
                }
                match pattern.len() {
                    1 => PortType::Scalar,
                    2 => PortType::Vec2,
                    3 => PortType::Vec3,
                    _ => PortType::Vec4,
                }
            }
            NodeKind::NormalUnpack => {
                let t = need(0)?;
                if t != PortType::Vec3 {
                    return Err(mismatch(format!("NormalUnpack needs Vec3, got {t:?}")));
                }
                PortType::Vec3
            }
            NodeKind::PbrOutput => {
                let expected = [
                    PortType::Vec3,
                    PortType::Scalar,
                    PortType::Scalar,
                    PortType::Vec3,
                    PortType::Vec3,
                    PortType::Scalar,
                ];
                let names = [
                    "base_color",
                    "metallic",
                    "roughness",
                    "normal",
                    "emissive",
                    "alpha",
                ];
                for (port, (want, name)) in expected.iter().zip(names).enumerate() {
                    if let Some(Some(got)) = inputs.get(port) {
                        if got != want {
                            return Err(mismatch(format!(
                                "PbrOutput {name} needs {want:?}, got {got:?}"
                            )));
                        }
                    }
                }
                PortType::Vec4 // surface marker; codegen handles it
            }
        })
    }

    /// Dependencies-first order; cycles report their path.
    pub fn topological_order(&self) -> Result<Vec<NodeId>, GraphError> {
        #[derive(Clone, Copy, PartialEq)]
        enum Mark {
            Visiting,
            Done,
        }
        fn visit(
            graph: &ShaderGraph,
            id: NodeId,
            marks: &mut BTreeMap<NodeId, Mark>,
            stack: &mut Vec<NodeId>,
            order: &mut Vec<NodeId>,
        ) -> Result<(), GraphError> {
            match marks.get(&id) {
                Some(Mark::Done) => return Ok(()),
                Some(Mark::Visiting) => {
                    let start = stack.iter().position(|n| *n == id).unwrap_or(0);
                    let mut cycle = stack[start..].to_vec();
                    cycle.push(id);
                    return Err(GraphError::Cycle(cycle));
                }
                None => {}
            }
            marks.insert(id, Mark::Visiting);
            stack.push(id);
            if let Some(node) = graph.nodes.get(&id) {
                for input in node.inputs.iter().flatten() {
                    visit(graph, *input, marks, stack, order)?;
                }
            }
            stack.pop();
            marks.insert(id, Mark::Done);
            order.push(id);
            Ok(())
        }
        let mut marks = BTreeMap::new();
        let mut order = Vec::new();
        for id in self.nodes.keys() {
            visit(self, *id, &mut marks, &mut Vec::new(), &mut order)?;
        }
        Ok(order)
    }

    /// CPU constant folding: value of a node whose subgraph
    /// is entirely constants (editor preview / dead-parameter
    /// detection). `None` for anything parameter-, texture-,
    /// uv- or time-dependent. Components beyond the type's
    /// width are 0.
    pub fn try_eval_constant(&self, id: NodeId) -> Option<([f32; 4], PortType)> {
        fn eval(graph: &ShaderGraph, id: NodeId, depth: usize) -> Option<([f32; 4], PortType)> {
            if depth > 256 {
                return None;
            }
            let node = graph.nodes.get(&id)?;
            let input = |port: usize| -> Option<([f32; 4], PortType)> {
                eval(graph, node.inputs.get(port).copied().flatten()?, depth + 1)
            };
            let broadcast = |v: [f32; 4], ty: PortType, width: usize| -> [f32; 4] {
                if ty == PortType::Scalar {
                    [v[0]; 4]
                } else {
                    let mut out = v;
                    for c in out.iter_mut().skip(width) {
                        *c = 0.0;
                    }
                    out
                }
            };
            Some(match &node.kind {
                NodeKind::Constant(v) => ([*v, 0.0, 0.0, 0.0], PortType::Scalar),
                NodeKind::ConstantVec2(v) => ([v[0], v[1], 0.0, 0.0], PortType::Vec2),
                NodeKind::ConstantVec3(v) => ([v[0], v[1], v[2], 0.0], PortType::Vec3),
                NodeKind::ConstantVec4(v) => (*v, PortType::Vec4),
                NodeKind::Add
                | NodeKind::Subtract
                | NodeKind::Multiply
                | NodeKind::Divide
                | NodeKind::Min
                | NodeKind::Max
                | NodeKind::Pow => {
                    let (a, ta) = input(0)?;
                    let (b, tb) = input(1)?;
                    let ty = ta.combine(tb)?;
                    let width = ty.components();
                    let (a, b) = (broadcast(a, ta, width), broadcast(b, tb, width));
                    let mut out = [0.0; 4];
                    for i in 0..width {
                        out[i] = match node.kind {
                            NodeKind::Add => a[i] + b[i],
                            NodeKind::Subtract => a[i] - b[i],
                            NodeKind::Multiply => a[i] * b[i],
                            NodeKind::Divide => a[i] / b[i],
                            NodeKind::Min => a[i].min(b[i]),
                            NodeKind::Max => a[i].max(b[i]),
                            _ => a[i].powf(b[i]),
                        };
                    }
                    (out, ty)
                }
                NodeKind::Saturate | NodeKind::Abs | NodeKind::Negate => {
                    let (mut v, ty) = input(0)?;
                    for c in v.iter_mut().take(ty.components()) {
                        *c = match node.kind {
                            NodeKind::Saturate => c.clamp(0.0, 1.0),
                            NodeKind::Abs => c.abs(),
                            _ => -*c,
                        };
                    }
                    (v, ty)
                }
                NodeKind::Swizzle(pattern) => {
                    let (v, _) = input(0)?;
                    let mut out = [0.0; 4];
                    for (i, c) in pattern.chars().enumerate() {
                        out[i] = v[match c {
                            'x' | 'r' => 0,
                            'y' | 'g' => 1,
                            'z' | 'b' => 2,
                            _ => 3,
                        }];
                    }
                    let ty = match pattern.len() {
                        1 => PortType::Scalar,
                        2 => PortType::Vec2,
                        3 => PortType::Vec3,
                        _ => PortType::Vec4,
                    };
                    (out, ty)
                }
                NodeKind::AppendVec2 | NodeKind::AppendVec3 | NodeKind::AppendVec4 => {
                    let count = node.kind.arity().0;
                    let mut out = [0.0; 4];
                    for port in 0..count {
                        out[port] = input(port)?.0[0];
                    }
                    let ty = match count {
                        2 => PortType::Vec2,
                        3 => PortType::Vec3,
                        _ => PortType::Vec4,
                    };
                    (out, ty)
                }
                _ => return None,
            })
        }
        eval(self, id, 0)
    }

    /// Compile to a WGSL `evaluate_surface` function. Only
    /// nodes reachable from the PBR output are emitted.
    /// `params.<name>`, `tex_<name>` and `sampler_<name>`
    /// are read from module scope — declare them with
    /// [`Self::compile_module`] or by hand.
    pub fn compile_wgsl(&self) -> Result<String, GraphError> {
        let types = self.validate()?;
        let reachable = self.reachable_nodes();
        let order: Vec<NodeId> = self
            .topological_order()?
            .into_iter()
            .filter(|id| reachable.contains(id))
            .collect();
        let mut out = String::new();
        out.push_str("// Generated by Sevyn shader graph compiler. Do not edit.\n");
        out.push_str(
            "struct PbrSurface {\n    base_color: vec3<f32>,\n    metallic: f32,\n    roughness: f32,\n    normal: vec3<f32>,\n    emissive: vec3<f32>,\n    alpha: f32,\n}\n\n",
        );
        out.push_str(
            "fn evaluate_surface(uv: vec2<f32>, time: f32, world_normal: vec3<f32>, view_dir: vec3<f32>, world_position: vec3<f32>) -> PbrSurface {\n",
        );
        let var = |id: NodeId| format!("n{id}");
        for id in &order {
            let node = &self.nodes[id];
            if matches!(node.kind, NodeKind::PbrOutput) {
                continue;
            }
            let arg = |port: usize| -> String {
                node.inputs
                    .get(port)
                    .copied()
                    .flatten()
                    .map(var)
                    .unwrap_or_else(|| "0.0".to_string())
            };
            let expr = match &node.kind {
                NodeKind::Constant(v) => fmt_f32(*v),
                NodeKind::ConstantVec2(v) => {
                    format!("vec2<f32>({}, {})", fmt_f32(v[0]), fmt_f32(v[1]))
                }
                NodeKind::ConstantVec3(v) => format!(
                    "vec3<f32>({}, {}, {})",
                    fmt_f32(v[0]),
                    fmt_f32(v[1]),
                    fmt_f32(v[2])
                ),
                NodeKind::ConstantVec4(v) => format!(
                    "vec4<f32>({}, {}, {}, {})",
                    fmt_f32(v[0]),
                    fmt_f32(v[1]),
                    fmt_f32(v[2]),
                    fmt_f32(v[3])
                ),
                NodeKind::Parameter { name, .. }
                | NodeKind::ParameterVec2 { name, .. }
                | NodeKind::ParameterVec3 { name, .. }
                | NodeKind::ParameterVec4 { name, .. } => format!("params.{name}"),
                NodeKind::Uv => "uv".to_string(),
                NodeKind::Time => "time".to_string(),
                NodeKind::WorldNormal => "world_normal".to_string(),
                NodeKind::ViewDir => "view_dir".to_string(),
                NodeKind::WorldPosition => "world_position".to_string(),
                NodeKind::TextureSample { name } => {
                    let uv_expr = node
                        .inputs
                        .first()
                        .copied()
                        .flatten()
                        .map(var)
                        .unwrap_or_else(|| "uv".to_string());
                    format!("textureSample(tex_{name}, sampler_{name}, {uv_expr})")
                }
                NodeKind::Add => format!("({} + {})", arg(0), arg(1)),
                NodeKind::Subtract => format!("({} - {})", arg(0), arg(1)),
                NodeKind::Multiply => format!("({} * {})", arg(0), arg(1)),
                NodeKind::Divide => format!("({} / {})", arg(0), arg(1)),
                NodeKind::Pow => format!("pow({}, {})", arg(0), arg(1)),
                NodeKind::Min => format!("min({}, {})", arg(0), arg(1)),
                NodeKind::Max => format!("max({}, {})", arg(0), arg(1)),
                NodeKind::Mix => format!("mix({}, {}, {})", arg(0), arg(1), arg(2)),
                NodeKind::Clamp => format!("clamp({}, {}, {})", arg(0), arg(1), arg(2)),
                NodeKind::Saturate => {
                    let t = types[id];
                    if t == PortType::Scalar {
                        format!("clamp({}, 0.0, 1.0)", arg(0))
                    } else {
                        format!("clamp({}, {}(0.0), {}(1.0))", arg(0), t.wgsl(), t.wgsl())
                    }
                }
                NodeKind::Normalize => format!("normalize({})", arg(0)),
                NodeKind::Length => format!("length({})", arg(0)),
                NodeKind::Dot => format!("dot({}, {})", arg(0), arg(1)),
                NodeKind::Sin => format!("sin({})", arg(0)),
                NodeKind::Cos => format!("cos({})", arg(0)),
                NodeKind::Abs => format!("abs({})", arg(0)),
                NodeKind::Floor => format!("floor({})", arg(0)),
                NodeKind::Fract => format!("fract({})", arg(0)),
                NodeKind::Sqrt => format!("sqrt(max({}, 0.0))", arg(0)),
                NodeKind::Negate => format!("(-{})", arg(0)),
                NodeKind::AppendVec2 => format!("vec2<f32>({}, {})", arg(0), arg(1)),
                NodeKind::AppendVec3 => {
                    format!("vec3<f32>({}, {}, {})", arg(0), arg(1), arg(2))
                }
                NodeKind::AppendVec4 => {
                    format!("vec4<f32>({}, {}, {}, {})", arg(0), arg(1), arg(2), arg(3))
                }
                NodeKind::Fresnel => format!(
                    "pow(1.0 - clamp(dot(normalize({}), normalize({})), 0.0, 1.0), {})",
                    arg(0),
                    arg(1),
                    arg(2)
                ),
                NodeKind::Swizzle(pattern) => {
                    let translated: String = pattern
                        .chars()
                        .map(|c| match c {
                            'r' => 'x',
                            'g' => 'y',
                            'b' => 'z',
                            'a' => 'w',
                            c => c,
                        })
                        .collect();
                    format!("{}.{}", arg(0), translated)
                }
                NodeKind::NormalUnpack => format!("normalize({} * 2.0 - 1.0)", arg(0)),
                NodeKind::PbrOutput => unreachable!(),
            };
            out.push_str(&format!(
                "    let {}: {} = {};\n",
                var(*id),
                types[id].wgsl(),
                expr
            ));
        }
        let output = &self.nodes[&self.output_node().unwrap()];
        let field = |port: usize, default: &str| -> String {
            output
                .inputs
                .get(port)
                .copied()
                .flatten()
                .map(var)
                .unwrap_or_else(|| default.to_string())
        };
        out.push_str("    var surface: PbrSurface;\n");
        out.push_str(&format!(
            "    surface.base_color = {};\n",
            field(0, "vec3<f32>(1.0)")
        ));
        out.push_str(&format!(
            "    surface.metallic = clamp({}, 0.0, 1.0);\n",
            field(1, "0.0")
        ));
        out.push_str(&format!(
            "    surface.roughness = clamp({}, 0.04, 1.0);\n",
            field(2, "0.5")
        ));
        out.push_str(&format!(
            "    surface.normal = {};\n",
            field(3, "vec3<f32>(0.0, 0.0, 1.0)")
        ));
        out.push_str(&format!(
            "    surface.emissive = {};\n",
            field(4, "vec3<f32>(0.0)")
        ));
        out.push_str(&format!(
            "    surface.alpha = clamp({}, 0.0, 1.0);\n",
            field(5, "1.0")
        ));
        out.push_str("    return surface;\n}\n");
        Ok(out)
    }

    /// Full WGSL module: parameter uniform struct + texture/
    /// sampler bindings in `group`, then `evaluate_surface`.
    /// Binding layout: 0 = params uniform, then per texture
    /// (sorted by name) texture, sampler pairs from 1.
    /// [`Self::binding_layout`] returns the same mapping for
    /// the host-side bind group builder.
    pub fn compile_module(&self, group: u32) -> Result<String, GraphError> {
        let body = self.compile_wgsl()?;
        let mut out = String::new();
        out.push_str("// Generated by Sevyn shader graph compiler. Do not edit.\n");
        out.push_str("struct MaterialParams {\n");
        let params = self.parameters();
        if params.is_empty() {
            out.push_str("    _pad: f32,\n");
        } else {
            for (name, ty, _) in &params {
                out.push_str(&format!("    {name}: {},\n", ty.wgsl()));
            }
        }
        out.push_str("}\n");
        out.push_str(&format!(
            "@group({group}) @binding(0) var<uniform> params: MaterialParams;\n"
        ));
        for (i, name) in self.required_textures().iter().enumerate() {
            out.push_str(&format!(
                "@group({group}) @binding({}) var tex_{name}: texture_2d<f32>;\n",
                1 + i * 2
            ));
            out.push_str(&format!(
                "@group({group}) @binding({}) var sampler_{name}: sampler;\n",
                2 + i * 2
            ));
        }
        out.push('\n');
        // Strip the body's own generated header line.
        out.push_str(body.splitn(2, '\n').nth(1).unwrap_or(&body));
        Ok(out)
    }

    /// (binding, kind, name) rows matching `compile_module`.
    pub fn binding_layout(&self) -> Vec<(u32, &'static str, String)> {
        let mut rows = vec![(0, "uniform", "params".to_string())];
        for (i, name) in self.required_textures().iter().enumerate() {
            rows.push((1 + (i as u32) * 2, "texture", name.clone()));
            rows.push((2 + (i as u32) * 2, "sampler", name.clone()));
        }
        rows
    }

    pub fn required_textures(&self) -> Vec<String> {
        let reachable = self.reachable_nodes();
        let mut names: Vec<String> = self
            .nodes
            .values()
            .filter(|n| reachable.contains(&n.id))
            .filter_map(|n| match &n.kind {
                NodeKind::TextureSample { name } => Some(name.clone()),
                _ => None,
            })
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// Reachable parameters: (name, type, WGSL default
    /// literal), sorted by name for a stable uniform layout.
    pub fn parameters(&self) -> Vec<(String, PortType, String)> {
        let reachable = self.reachable_nodes();
        let mut params: Vec<(String, PortType, String)> = self
            .nodes
            .values()
            .filter(|n| reachable.contains(&n.id))
            .filter_map(|n| match &n.kind {
                NodeKind::Parameter { name, default } => {
                    Some((name.clone(), PortType::Scalar, fmt_f32(*default)))
                }
                NodeKind::ParameterVec2 { name, default } => Some((
                    name.clone(),
                    PortType::Vec2,
                    format!(
                        "vec2<f32>({}, {})",
                        fmt_f32(default[0]),
                        fmt_f32(default[1])
                    ),
                )),
                NodeKind::ParameterVec3 { name, default } => Some((
                    name.clone(),
                    PortType::Vec3,
                    format!(
                        "vec3<f32>({}, {}, {})",
                        fmt_f32(default[0]),
                        fmt_f32(default[1]),
                        fmt_f32(default[2])
                    ),
                )),
                NodeKind::ParameterVec4 { name, default } => Some((
                    name.clone(),
                    PortType::Vec4,
                    format!(
                        "vec4<f32>({}, {}, {}, {})",
                        fmt_f32(default[0]),
                        fmt_f32(default[1]),
                        fmt_f32(default[2]),
                        fmt_f32(default[3])
                    ),
                )),
                _ => None,
            })
            .collect();
        params.sort_by(|a, b| a.0.cmp(&b.0));
        params
    }
}

fn fmt_f32(v: f32) -> String {
    if v == v.trunc() && v.is_finite() && v.abs() < 1e15 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn car_paint() -> ShaderGraph {
        let mut g = ShaderGraph::new();
        let tex = g.add(
            NodeKind::TextureSample {
                name: "albedo".into(),
            },
            vec![],
        );
        let albedo = g.add(NodeKind::Swizzle("rgb".into()), vec![Some(tex)]);
        let tint = g.add(
            NodeKind::ParameterVec3 {
                name: "tint".into(),
                default: [0.8, 0.1, 0.1],
            },
            vec![],
        );
        let base = g.add(NodeKind::Multiply, vec![Some(albedo), Some(tint)]);
        let rough = g.add(
            NodeKind::Parameter {
                name: "roughness".into(),
                default: 0.35,
            },
            vec![],
        );
        let metal = g.add(NodeKind::Constant(0.9), vec![]);
        g.add(
            NodeKind::PbrOutput,
            vec![Some(base), Some(metal), Some(rough), None, None, None],
        );
        g
    }

    #[test]
    fn valid_graph_compiles_to_wgsl() {
        let g = car_paint();
        let wgsl = g.compile_wgsl().unwrap();
        assert!(wgsl.contains("textureSample(tex_albedo, sampler_albedo, uv)"));
        assert!(wgsl.contains("params.tint"));
        assert!(wgsl.contains("surface.base_color ="));
        assert!(wgsl.contains("surface.roughness = clamp("));
        assert!(wgsl.contains("vec3<f32>(0.0, 0.0, 1.0)"), "default normal");
        assert_eq!(g.required_textures(), vec!["albedo".to_string()]);
        assert_eq!(g.parameters().len(), 2);
    }

    #[test]
    fn compile_module_declares_bindings() {
        let g = car_paint();
        let module = g.compile_module(2).unwrap();
        assert!(module.contains("struct MaterialParams"));
        assert!(module.contains("roughness: f32"));
        assert!(module.contains("tint: vec3<f32>"));
        assert!(module.contains("@group(2) @binding(0) var<uniform> params"));
        assert!(module.contains("@group(2) @binding(1) var tex_albedo"));
        assert!(module.contains("@group(2) @binding(2) var sampler_albedo"));
        assert!(module.contains("fn evaluate_surface"));
        assert_eq!(
            g.binding_layout(),
            vec![
                (0, "uniform", "params".to_string()),
                (1, "texture", "albedo".to_string()),
                (2, "sampler", "albedo".to_string()),
            ]
        );
    }

    #[test]
    fn scalar_broadcast_ok_vec_mismatch_fails() {
        let mut g = ShaderGraph::new();
        let v3 = g.add(NodeKind::ConstantVec3([1.0, 0.0, 0.0]), vec![]);
        let s = g.add(NodeKind::Constant(2.0), vec![]);
        let scaled = g.add(NodeKind::Multiply, vec![Some(v3), Some(s)]);
        g.add(
            NodeKind::PbrOutput,
            vec![Some(scaled), None, None, None, None, None],
        );
        assert!(g.validate().is_ok());

        let mut bad = ShaderGraph::new();
        let v3 = bad.add(NodeKind::ConstantVec3([1.0, 0.0, 0.0]), vec![]);
        let v2 = bad.add(NodeKind::ConstantVec2([1.0, 0.0]), vec![]);
        let sum = bad.add(NodeKind::Add, vec![Some(v3), Some(v2)]);
        bad.add(
            NodeKind::PbrOutput,
            vec![Some(sum), None, None, None, None, None],
        );
        assert!(matches!(
            bad.validate(),
            Err(GraphError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn cycle_detected_with_path() {
        let mut g = ShaderGraph::new();
        g.add_with_id(Node {
            id: 0,
            kind: NodeKind::Saturate,
            inputs: vec![Some(1)],
        })
        .unwrap();
        g.add_with_id(Node {
            id: 1,
            kind: NodeKind::Saturate,
            inputs: vec![Some(0)],
        })
        .unwrap();
        g.add(NodeKind::PbrOutput, vec![None; 6]);
        match g.validate() {
            Err(GraphError::Cycle(path)) => assert!(path.len() >= 3),
            other => panic!("expected cycle, got {other:?}"),
        }
    }

    #[test]
    fn missing_output_input_and_unknown_errors() {
        let mut g = ShaderGraph::new();
        g.add(NodeKind::Constant(1.0), vec![]);
        assert_eq!(g.validate(), Err(GraphError::NoOutput));

        let mut g2 = ShaderGraph::new();
        let a = g2.add(NodeKind::Constant(1.0), vec![]);
        let sum = g2.add(NodeKind::Add, vec![Some(a), None]);
        g2.add(
            NodeKind::PbrOutput,
            vec![None, Some(sum), None, None, None, None],
        );
        assert!(matches!(
            g2.validate(),
            Err(GraphError::MissingInput { .. })
        ));

        let mut g3 = ShaderGraph::new();
        let sum = g3.add(NodeKind::Add, vec![Some(42), Some(43)]);
        g3.add(
            NodeKind::PbrOutput,
            vec![None, Some(sum), None, None, None, None],
        );
        assert!(matches!(
            g3.validate(),
            Err(GraphError::UnknownInput { .. })
        ));
    }

    #[test]
    fn pbr_port_types_and_swizzle_enforced() {
        let mut g = ShaderGraph::new();
        let v4 = g.add(NodeKind::ConstantVec4([1.0; 4]), vec![]);
        g.add(
            NodeKind::PbrOutput,
            vec![Some(v4), None, None, None, None, None],
        );
        assert!(matches!(g.validate(), Err(GraphError::TypeMismatch { .. })));

        let mut bad = ShaderGraph::new();
        let v2 = bad.add(NodeKind::ConstantVec2([0.0, 0.0]), vec![]);
        let sw = bad.add(NodeKind::Swizzle("z".into()), vec![Some(v2)]);
        bad.add(
            NodeKind::PbrOutput,
            vec![None, Some(sw), None, None, None, None],
        );
        assert!(bad.validate().is_err());
    }

    #[test]
    fn normal_unpack_and_fresnel_compile() {
        let mut g = ShaderGraph::new();
        let tex = g.add(
            NodeKind::TextureSample {
                name: "normal_map".into(),
            },
            vec![],
        );
        let rgb = g.add(NodeKind::Swizzle("rgb".into()), vec![Some(tex)]);
        let n = g.add(NodeKind::NormalUnpack, vec![Some(rgb)]);
        let wn = g.add(NodeKind::WorldNormal, vec![]);
        let vd = g.add(NodeKind::ViewDir, vec![]);
        let power = g.add(NodeKind::Constant(5.0), vec![]);
        let fresnel = g.add(NodeKind::Fresnel, vec![Some(wn), Some(vd), Some(power)]);
        let emissive = g.add(
            NodeKind::AppendVec3,
            vec![Some(fresnel), Some(fresnel), Some(fresnel)],
        );
        g.add(
            NodeKind::PbrOutput,
            vec![None, None, None, Some(n), Some(emissive), None],
        );
        let wgsl = g.compile_wgsl().unwrap();
        assert!(wgsl.contains(".xyz"), "rgba -> xyzw: {wgsl}");
        assert!(wgsl.contains("normalize("));
        assert!(wgsl.contains("pow(1.0 - clamp(dot("));
        assert!(wgsl.contains("surface.emissive ="));
    }

    #[test]
    fn dead_nodes_eliminated_from_codegen() {
        let mut g = car_paint();
        let orphan = g.add(
            NodeKind::TextureSample {
                name: "unused_tex".into(),
            },
            vec![],
        );
        assert_eq!(g.unreachable_nodes(), vec![orphan]);
        let wgsl = g.compile_wgsl().unwrap();
        assert!(!wgsl.contains("unused_tex"));
        assert_eq!(g.required_textures(), vec!["albedo".to_string()]);
    }

    #[test]
    fn invalid_names_duplicate_params_nonfinite_rejected() {
        let mut g = ShaderGraph::new();
        let p = g.add(
            NodeKind::Parameter {
                name: "not a name!".into(),
                default: 0.5,
            },
            vec![],
        );
        g.add(
            NodeKind::PbrOutput,
            vec![None, Some(p), None, None, None, None],
        );
        assert!(matches!(g.validate(), Err(GraphError::InvalidName { .. })));

        let mut g2 = ShaderGraph::new();
        let a = g2.add(
            NodeKind::Parameter {
                name: "rough".into(),
                default: 0.5,
            },
            vec![],
        );
        let b = g2.add(
            NodeKind::ParameterVec3 {
                name: "rough".into(),
                default: [0.0; 3],
            },
            vec![],
        );
        let _ = b;
        g2.add(
            NodeKind::PbrOutput,
            vec![None, Some(a), None, None, None, None],
        );
        assert!(matches!(
            g2.validate(),
            Err(GraphError::DuplicateParameter { .. })
        ));

        let mut g3 = ShaderGraph::new();
        let c = g3.add(NodeKind::Constant(f32::INFINITY), vec![]);
        g3.add(
            NodeKind::PbrOutput,
            vec![None, Some(c), None, None, None, None],
        );
        assert!(matches!(
            g3.validate(),
            Err(GraphError::NonFiniteConstant { .. })
        ));
        assert!(!valid_wgsl_ident("fn"));
        assert!(valid_wgsl_ident("roughness_2"));
    }

    #[test]
    fn constant_folding() {
        let mut g = ShaderGraph::new();
        let a = g.add(NodeKind::ConstantVec3([1.0, 2.0, 3.0]), vec![]);
        let b = g.add(NodeKind::Constant(2.0), vec![]);
        let scaled = g.add(NodeKind::Multiply, vec![Some(a), Some(b)]);
        let (value, ty) = g.try_eval_constant(scaled).unwrap();
        assert_eq!(ty, PortType::Vec3);
        assert_eq!(value, [2.0, 4.0, 6.0, 0.0]);
        let p = g.add(
            NodeKind::Parameter {
                name: "x".into(),
                default: 1.0,
            },
            vec![],
        );
        assert!(g.try_eval_constant(p).is_none());
        let tex = g.add(NodeKind::TextureSample { name: "t".into() }, vec![]);
        assert!(g.try_eval_constant(tex).is_none());
    }

    #[test]
    fn connect_and_remove_helpers() {
        let mut g = ShaderGraph::new();
        let a = g.add(NodeKind::Constant(0.5), vec![]);
        let out = g.add(NodeKind::PbrOutput, vec![]);
        assert!(g.connect(out, 1, Some(a)));
        assert!(g.validate().is_ok());
        assert!(g.remove(a));
        assert_eq!(g.nodes[&out].inputs[1], None);
        assert!(!g.remove(999));
    }

    #[test]
    fn topological_order_dependencies_first() {
        let g = car_paint();
        let order = g.topological_order().unwrap();
        let pos = |id: NodeId| order.iter().position(|n| *n == id).unwrap();
        assert!(pos(0) < pos(1) && pos(1) < pos(3) && pos(3) < pos(6));
    }

    #[test]
    fn time_uv_animation_graph() {
        // Scrolling emissive stripes: fract(uv.x * 8 + time).
        let mut g = ShaderGraph::new();
        let uv = g.add(NodeKind::Uv, vec![]);
        let u = g.add(NodeKind::Swizzle("x".into()), vec![Some(uv)]);
        let scale = g.add(NodeKind::Constant(8.0), vec![]);
        let scaled = g.add(NodeKind::Multiply, vec![Some(u), Some(scale)]);
        let time = g.add(NodeKind::Time, vec![]);
        let phase = g.add(NodeKind::Add, vec![Some(scaled), Some(time)]);
        let stripes = g.add(NodeKind::Fract, vec![Some(phase)]);
        let emissive = g.add(
            NodeKind::AppendVec3,
            vec![Some(stripes), Some(stripes), Some(stripes)],
        );
        g.add(
            NodeKind::PbrOutput,
            vec![None, None, None, None, Some(emissive), None],
        );
        let wgsl = g.compile_wgsl().unwrap();
        assert!(wgsl.contains("fract("));
        assert!(wgsl.contains("time"));
    }
}
