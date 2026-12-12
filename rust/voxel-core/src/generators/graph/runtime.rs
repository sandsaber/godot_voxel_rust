//! Graph topology + AST-walker interpreter for the procedural-graph runtime.
//!
//! A [`Graph`] owns its nodes; each node has a [`NodeKind`] describing what
//! it computes, plus input ports referencing upstream nodes by id. The
//! interpreter walks the graph in topological order, evaluating every node
//! over a Y-slice of voxels at a time and storing the resulting f32 buffer
//! back on the node for downstream consumption.
//!
//! This module is intentionally engine-agnostic and `VoxelBuffer`-free; the
//! [`super::generator_graph::GraphGenerator`] adapter wires it into the
//! [`crate::generators::base::VoxelGenerator`] trait.

use crate::generators::graph::sphere_heightmap::ImageRangeGrid;
use std::collections::HashMap;

/// Identifies a node inside a [`Graph`]. The caller picks ids; they need not
/// be dense or contiguous, but must be unique within a graph.
pub type GraphNodeId = u32;

/// A typed port on a node. `node` is the upstream producer; `output` selects
/// which of that producer's outputs to read (output 0 for single-output nodes,
/// outputs 0/1/2/3 for multi-output nodes like Normalize3D).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphPort {
    pub node: GraphNodeId,
    pub output: u8,
}

impl GraphPort {
    pub fn new(node: GraphNodeId) -> Self {
        Self { node, output: 0 }
    }

    pub fn with_output(node: GraphNodeId, output: u8) -> Self {
        Self { node, output }
    }
}

/// Optional parameter value attached to a node (e.g. the constant value of a
/// `Constant` node, the remap range of a `Remap` node).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GraphParam {
    /// Single f32 constant.
    F(f32),
    /// Two-component range (used by Remap: `(from_start, from_end)`).
    RangeFrom(f32, f32),
    /// Two-component range (used by Remap: `(to_start, to_end)`).
    RangeTo(f32, f32),
}

/// What a node computes. Variants bundle parameters and a fixed-size list of
/// input ports (matching the C++ `NodeType` port counts). Inputs that aren't
/// connected default to `0.0` at execution time.
//
// Manual `Debug` because `FastNoiseLite`/`Arc<Curve>` don't implement it;
// manual (skipped) `PartialEq` for the same reason — node identity is
// established by `GraphNode::id`, not by structural equality.
#[derive(Clone)]
pub enum NodeKind {
    /// World X coordinate of the voxel (block-relative, scaled by LOD).
    InputX,
    /// World Y coordinate.
    InputY,
    /// World Z coordinate.
    InputZ,
    /// Signed distance already stored at the voxel, for a graph used as a
    /// brush over existing terrain. Matches upstream `NODE_INPUT_SDF`. It is
    /// `0.0` when the graph generates.
    InputSdf,
    /// Constant value. Carries the value as a parameter.
    Constant(f32),
    /// `a + b`.
    Add {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
    },
    /// `a - b`.
    Subtract {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
    },
    /// `a * b`.
    Multiply {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
    },
    /// `a / b`.
    Divide {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
    },
    /// `sin(a)`.
    Sin { a: Option<GraphPort> },
    /// `cos(a)`.
    Cos { a: Option<GraphPort> },
    /// `abs(a)`.
    Abs { a: Option<GraphPort> },
    /// `sqrt(a)`.
    Sqrt { a: Option<GraphPort> },
    /// `min(a, b)`.
    Min {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
    },
    /// `max(a, b)`.
    Max {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
    },
    /// Remap `a` from `[from_start, from_end]` to `[to_start, to_end]`.
    Remap {
        a: Option<GraphPort>,
        from_start: f32,
        from_end: f32,
        to_start: f32,
        to_end: f32,
    },
    /// `floor(a)`.
    Floor { a: Option<GraphPort> },
    /// `fract(a)` (returns the fractional part).
    Fract { a: Option<GraphPort> },
    /// Euclidean distance between two 2D points: `sqrt((x1-x0)² + (y1-y0)²)`.
    /// Matches C++ `NODE_DISTANCE_2D`.
    Distance2D {
        x0: Option<GraphPort>,
        y0: Option<GraphPort>,
        x1: Option<GraphPort>,
        y1: Option<GraphPort>,
    },
    /// Euclidean distance between two 3D points:
    /// `sqrt((x1-x0)² + (y1-y0)² + (z1-z0)²)`. Matches C++ `NODE_DISTANCE_3D`.
    Distance3D {
        x0: Option<GraphPort>,
        y0: Option<GraphPort>,
        z0: Option<GraphPort>,
        x1: Option<GraphPort>,
        y1: Option<GraphPort>,
        z1: Option<GraphPort>,
    },
    /// Normalize a 3D direction `(x, y, z)` to unit length.
    Normalize3D {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
    },
    /// `pow(a, b)`.
    Pow {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
    },
    /// `mix(a, b, t)` = `a*(1-t) + b*t`.
    Mix {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
        t: Option<GraphPort>,
    },
    /// `clamp(a, min_v, max_v)`. `min_v` and `max_v` are inputs (the C++
    /// `NODE_CLAMP` variant — `NODE_CLAMP_C` takes them as constants).
    Clamp {
        a: Option<GraphPort>,
        min_v: Option<GraphPort>,
        max_v: Option<GraphPort>,
    },
    /// Look up `a` in a baked curve mapping `[0,1] → height`. The curve is
    /// shared (immutable) so multiple `Curve` nodes can refer to the same
    /// data without cloning the samples.
    Curve {
        a: Option<GraphPort>,
        curve: std::sync::Arc<crate::generators::simple::Curve>,
    },
    /// `fastnoise-lite` 2D noise. The seed/frequency/noise-type live on the
    /// `NoiseConfig` (Clone-able); the runtime builds a fresh sampler per
    /// `generate` call (the upstream crate's `FastNoiseLite` is not `Clone`).
    Noise2D {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        noise: crate::generators::simple::NoiseConfig,
    },
    /// `fastnoise-lite` 3D noise.
    Noise3D {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
        noise: crate::generators::simple::NoiseConfig,
    },
    /// Upstream `FastNoiseGradient2D`: where the domain warp `warp` moves
    /// `(x, y)`, along `axis`. Upstream's node has one output per axis; the
    /// port has one node per output.
    NoiseGradient2D {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        axis: WarpAxis,
        warp: Box<crate::generators::noise::WarpConfig>,
    },
    /// Upstream `FastNoiseGradient3D`: where the domain warp `warp` moves
    /// `(x, y, z)`, along `axis`.
    NoiseGradient3D {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
        axis: WarpAxis,
        warp: Box<crate::generators::noise::WarpConfig>,
    },
    /// Upstream `Spots2D`: 1 within `radius` of the spot of the cell `(x, y)`
    /// is in, 0 elsewhere. The grid is `spot`'s. An unconnected `radius`
    /// reads 5, the port's default.
    Spot2D {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        radius: Option<GraphPort>,
        spot: crate::generators::spot_noise::SpotNoise,
    },
    /// Upstream `Spots3D`, in the cell `(x, y, z)`. An unconnected `radius`
    /// reads 5.
    Spot3D {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
        radius: Option<GraphPort>,
        spot: crate::generators::spot_noise::SpotNoise,
    },
    /// SDF of an axis-aligned plane at `height`. Equivalent to `y - height`.
    SdfPlane {
        y: Option<GraphPort>,
        height: Option<GraphPort>,
    },
    /// SDF of an axis-aligned box centred at the origin with half-extents
    /// `(size_x, size_y, size_z)`. Inputs are world X/Y/Z.
    SdfBox {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
        size_x: f32,
        size_y: f32,
        size_z: f32,
    },
    /// SDF of a sphere centred at the origin with the given `radius`.
    SdfSphere {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
        radius: Option<GraphPort>,
    },
    /// SDF of a torus in the XZ plane with major radius `r1` and minor
    /// radius `r2`.
    SdfTorus {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
        r1: f32,
        r2: f32,
    },
    /// Hard SDF union: `min(a, b)`.
    SdfUnion {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
    },
    /// Hard SDF subtraction: `max(a, -b)`.
    SdfSubtract {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
    },
    /// Polynomial smooth union with the given `smoothness` (0 = hard union).
    SdfSmoothUnion {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
        smoothness: f32,
    },
    /// Polynomial smooth subtraction with the given `smoothness`.
    SdfSmoothSubtract {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
        smoothness: f32,
    },
    /// Output sink: writes its single input into the SDF channel of the
    /// destination `VoxelBuffer`. Treated as a leaf in topological order.
    OutputSdf { a: Option<GraphPort> },
    /// Writes its single input, rounded, into the Type channel. Upstream
    /// `NODE_OUTPUT_TYPE`.
    OutputType { a: Option<GraphPort> },
    /// Writes its single input into the Indices channel as the voxel's only
    /// texture. Upstream `NODE_OUTPUT_SINGLE_TEXTURE`.
    OutputSingleTexture { a: Option<GraphPort> },
    /// Writes its single input as the weight of texture `layer`. Upstream
    /// `NODE_OUTPUT_WEIGHT`.
    OutputWeight { a: Option<GraphPort>, layer: u8 },
    /// Sample a 2D image at `(x, y)` with bilinear interpolation.
    Image2D {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        image: std::sync::Arc<crate::generators::graph::image::Image2D>,
    },
    /// Evaluate a parsed expression with `x`/`y`/`z` bound to the three ports.
    Expression {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
        expr: std::sync::Arc<crate::generators::graph::expression_node::ExpressionNode>,
    },
    /// `snapped(x, step)`: with a nonzero `step`, `floor(x / step + 0.5) *
    /// step`, else `x`. Upstream `NODE_STEPIFY`.
    Stepify {
        x: Option<GraphPort>,
        step: Option<GraphPort>,
    },
    /// `x - length * floor(x / length)`, and `0.0` when `length` is zero.
    /// Upstream `NODE_WRAP`.
    Wrap {
        x: Option<GraphPort>,
        length: Option<GraphPort>,
    },
    /// `t < threshold ? a : b`. Upstream `NODE_SELECT`.
    Select {
        a: Option<GraphPort>,
        b: Option<GraphPort>,
        t: Option<GraphPort>,
        threshold: f32,
    },
    /// `x` to a constant positive integer power, by multiplication.
    /// Upstream `NODE_POWI`.
    Powi { x: Option<GraphPort>, power: u32 },
    /// Godot's `smoothstep(edge0, edge1, x)`: `edge0` itself where the two
    /// edges are equal to within epsilon. Upstream `NODE_SMOOTHSTEP`.
    Smoothstep {
        x: Option<GraphPort>,
        edge0: f32,
        edge1: f32,
    },
    /// One of the four outputs of upstream `NODE_NORMALIZE_3D`: a component
    /// of the unit vector, or the length it divides by. `0.0` where the
    /// length is zero, as [`NodeKind::Normalize3D`] gives.
    VectorComponent {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
        component: VectorComponent,
    },
    /// A sample of an image in pixel coordinates, repeated past its edges.
    /// Upstream `NODE_IMAGE_2D`.
    ImageRepeat {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        image: std::sync::Arc<crate::generators::graph::image::Image2D>,
        filter: ImageFilter,
    },
    /// The signed distance to a sphere whose surface a heightmap lifts, read
    /// in panoramic projection. Upstream `NODE_SDF_SPHERE_HEIGHTMAP`.
    SphereHeightmap {
        x: Option<GraphPort>,
        y: Option<GraphPort>,
        z: Option<GraphPort>,
        heightmap: std::sync::Arc<crate::generators::graph::sphere_heightmap::SphereHeightmap>,
    },
    /// An expression with as many inputs as it has variables, each named.
    /// Upstream `NODE_EXPRESSION`, whose inputs a script names.
    ExpressionInputs {
        inputs: Vec<Option<GraphPort>>,
        expr: std::sync::Arc<crate::generators::graph::expression_node::ExpressionNode>,
    },
}

/// What [`NodeKind::VectorComponent`] answers of a vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorComponent {
    X,
    Y,
    Z,
    Length,
}

/// How [`NodeKind::ImageRepeat`] samples between pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFilter {
    Nearest,
    Bilinear,
}

impl NodeKind {
    /// Returns the input ports this node reads from, in declaration order.
    /// Used by the interpreter to schedule upstream evaluations.
    pub fn inputs(&self) -> Vec<Option<GraphPort>> {
        match self {
            NodeKind::InputX
            | NodeKind::InputY
            | NodeKind::InputZ
            | NodeKind::InputSdf
            | NodeKind::Constant(_) => Vec::new(),
            NodeKind::Add { a, b }
            | NodeKind::Subtract { a, b }
            | NodeKind::Multiply { a, b }
            | NodeKind::Divide { a, b }
            | NodeKind::Min { a, b }
            | NodeKind::Max { a, b } => vec![*a, *b],
            NodeKind::Sin { a }
            | NodeKind::Cos { a }
            | NodeKind::Abs { a }
            | NodeKind::Sqrt { a }
            | NodeKind::Floor { a }
            | NodeKind::Fract { a } => vec![*a],
            NodeKind::Remap { a, .. } => vec![*a],
            NodeKind::Pow { a, b } => vec![*a, *b],
            NodeKind::Distance2D { x0, y0, x1, y1, .. } => vec![*x0, *y0, *x1, *y1],
            NodeKind::Distance3D {
                x0,
                y0,
                z0,
                x1,
                y1,
                z1,
            } => vec![*x0, *y0, *z0, *x1, *y1, *z1],
            NodeKind::Normalize3D { x, y, z } => vec![*x, *y, *z],
            NodeKind::Mix { a, b, t } => vec![*a, *b, *t],
            NodeKind::Clamp { a, min_v, max_v } => vec![*a, *min_v, *max_v],
            NodeKind::Curve { a, .. } => vec![*a],
            NodeKind::Noise2D { x, y, .. } => vec![*x, *y],
            NodeKind::Noise3D { x, y, z, .. } => vec![*x, *y, *z],
            NodeKind::NoiseGradient2D { x, y, .. } => vec![*x, *y],
            NodeKind::NoiseGradient3D { x, y, z, .. } => vec![*x, *y, *z],
            NodeKind::Spot2D { x, y, radius, .. } => vec![*x, *y, *radius],
            NodeKind::Spot3D {
                x, y, z, radius, ..
            } => vec![*x, *y, *z, *radius],
            NodeKind::SdfPlane { y, height } => vec![*y, *height],
            NodeKind::SdfBox { x, y, z, .. } => vec![*x, *y, *z],
            NodeKind::SdfSphere { x, y, z, radius } => vec![*x, *y, *z, *radius],
            NodeKind::SdfTorus { x, y, z, .. } => vec![*x, *y, *z],
            NodeKind::SdfUnion { a, b }
            | NodeKind::SdfSubtract { a, b }
            | NodeKind::SdfSmoothUnion { a, b, .. }
            | NodeKind::SdfSmoothSubtract { a, b, .. } => vec![*a, *b],
            NodeKind::OutputSdf { a }
            | NodeKind::OutputType { a }
            | NodeKind::OutputSingleTexture { a }
            | NodeKind::OutputWeight { a, .. } => vec![*a],
            NodeKind::Image2D { x, y, .. } => vec![*x, *y],
            NodeKind::Expression { x, y, z, .. } => vec![*x, *y, *z],
            NodeKind::Stepify { x, step } => vec![*x, *step],
            NodeKind::Wrap { x, length } => vec![*x, *length],
            NodeKind::Select { a, b, t, .. } => vec![*a, *b, *t],
            NodeKind::Powi { x, .. } => vec![*x],
            NodeKind::Smoothstep { x, .. } => vec![*x],
            NodeKind::VectorComponent { x, y, z, .. } => vec![*x, *y, *z],
            NodeKind::ImageRepeat { x, y, .. } => vec![*x, *y],
            NodeKind::SphereHeightmap { x, y, z, .. } => vec![*x, *y, *z],
            NodeKind::ExpressionInputs { inputs, .. } => inputs.clone(),
        }
    }

    /// Which output this node is, if it is one: an output sink has no
    /// downstream consumer in the graph itself; the runtime materialises its
    /// result into a channel.
    pub fn output_kind(&self) -> Option<GraphOutput> {
        match self {
            NodeKind::OutputSdf { .. } => Some(GraphOutput::Sdf),
            NodeKind::OutputType { .. } => Some(GraphOutput::Type),
            NodeKind::OutputSingleTexture { .. } => Some(GraphOutput::SingleTexture),
            NodeKind::OutputWeight { layer, .. } => Some(GraphOutput::Weight(*layer)),
            _ => None,
        }
    }

    /// `true` if this node is an output sink.
    pub fn is_output(&self) -> bool {
        self.output_kind().is_some()
    }
}

/// A node in the graph. Identity is established by `id`; `kind` is opaque
/// for comparison purposes (it carries non-`PartialEq` payloads like
/// `FastNoiseLite`).
#[derive(Clone)]
pub struct GraphNode {
    pub id: GraphNodeId,
    pub kind: NodeKind,
}

impl std::fmt::Debug for GraphNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphNode")
            .field("id", &self.id)
            .field("kind", &std::any::type_name::<NodeKind>())
            .finish()
    }
}

impl GraphNode {
    pub fn new(id: GraphNodeId, kind: NodeKind) -> Self {
        Self { id, kind }
    }
}

/// Where the runtime writes the result of an output node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphOutput {
    /// The output node's result goes to the SDF channel.
    Sdf,
    /// It goes, rounded, to the Type channel. Upstream `NODE_OUTPUT_TYPE`.
    Type,
    /// It goes to the Indices channel as the voxel's only texture. Upstream
    /// `NODE_OUTPUT_SINGLE_TEXTURE`.
    SingleTexture,
    /// It is the weight of texture `layer`, one of the four a voxel blends.
    /// Upstream `NODE_OUTPUT_WEIGHT`.
    Weight(u8),
}

/// A procedural voxel graph. Built incrementally via [`Graph::add_node`].
/// The graph owns no execution state — pass it to [`Graph::generate`] with a
/// per-thread scratch to evaluate.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    nodes: Vec<GraphNode>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, node: GraphNode) {
        // Defensive: detect duplicate ids so the interpreter's HashMap doesn't
        // silently shadow one. The C++ graph uses a map keyed by id; we keep a
        // Vec but check uniqueness on insert.
        debug_assert!(
            !self.nodes.iter().any(|n| n.id == node.id),
            "duplicate graph node id {:?}",
            node.id
        );
        self.nodes.push(node);
    }

    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    /// Convenience: add a node by kind, picking the next free id.
    pub fn push(&mut self, kind: NodeKind) -> GraphNodeId {
        let id = self.nodes.iter().map(|n| n.id + 1).max().unwrap_or(0);
        self.add_node(GraphNode::new(id, kind));
        id
    }

    /// Remove every node. Used by the Godot `clear_graph` binding.
    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    /// Returns the ids in topological order (producers before consumers).
    /// The output nodes come last. Returns an error if the graph contains a
    /// cycle or a dangling port reference.
    pub fn topological_order(&self) -> Result<Vec<GraphNodeId>, TopoError> {
        use std::collections::{HashMap, HashSet};

        let by_id: HashMap<GraphNodeId, &GraphNode> =
            self.nodes.iter().map(|n| (n.id, n)).collect();

        let mut visited: HashSet<GraphNodeId> = HashSet::new();
        let mut on_stack: HashSet<GraphNodeId> = HashSet::new();
        let mut order: Vec<GraphNodeId> = Vec::with_capacity(self.nodes.len());

        fn visit(
            id: GraphNodeId,
            by_id: &HashMap<GraphNodeId, &GraphNode>,
            visited: &mut HashSet<GraphNodeId>,
            on_stack: &mut HashSet<GraphNodeId>,
            order: &mut Vec<GraphNodeId>,
        ) -> Result<(), TopoError> {
            if visited.contains(&id) {
                return Ok(());
            }
            if on_stack.contains(&id) {
                return Err(TopoError::Cycle);
            }
            on_stack.insert(id);
            let node = by_id.get(&id).ok_or(TopoError::DanglingPort(id))?;
            for input in node.kind.inputs().into_iter().flatten() {
                visit(input.node, by_id, visited, on_stack, order)?;
            }
            on_stack.remove(&id);
            visited.insert(id);
            order.push(id);
            Ok(())
        }

        // Visit output nodes last so the order ends with them.
        let mut output_ids: Vec<GraphNodeId> = Vec::new();
        for node in &self.nodes {
            if node.kind.is_output() {
                output_ids.push(node.id);
            } else {
                visit(node.id, &by_id, &mut visited, &mut on_stack, &mut order)?;
            }
        }
        for id in output_ids {
            visit(id, &by_id, &mut visited, &mut on_stack, &mut order)?;
        }
        Ok(order)
    }

    /// Evaluate the graph for one Y-slice of voxels. Writes the result of
    /// every output node into the corresponding `outputs` slot; the caller
    /// copies those slices into a `VoxelBuffer` channel.
    ///
    /// `inputs.x`, `inputs.y`, `inputs.z` carry the world-space coordinates
    /// of each voxel in the slice. `slice_size` is `width * depth` (X × Z).
    pub fn generate(
        &self,
        inputs: &GraphInputs<'_>,
        slice_size: usize,
        scratch: &mut GraphScratch,
        outputs: &mut Vec<(GraphOutput, Vec<f32>)>,
    ) -> Result<(), TopoError> {
        let order = self.topological_order()?;
        scratch.clear();
        outputs.clear();

        for id in order {
            let node = self
                .nodes
                .iter()
                .find(|n| n.id == id)
                .expect("topological order contains a node id that is not in the graph");
            match &node.kind {
                NodeKind::InputX => scratch.put(id, inputs.x.to_vec()),
                NodeKind::InputY => scratch.put(id, vec![inputs.y; slice_size]),
                NodeKind::InputZ => scratch.put(id, inputs.z.to_vec()),
                NodeKind::InputSdf => scratch.put(id, vec![0.0; slice_size]),
                NodeKind::Constant(v) => scratch.put(id, vec![*v; slice_size]),
                NodeKind::Add { a, b } => {
                    let r = binop(scratch, a, b, slice_size, |x, y| x + y);
                    scratch.put(id, r);
                }
                NodeKind::Subtract { a, b } => {
                    let r = binop(scratch, a, b, slice_size, |x, y| x - y);
                    scratch.put(id, r);
                }
                NodeKind::Multiply { a, b } => {
                    let r = binop(scratch, a, b, slice_size, |x, y| x * y);
                    scratch.put(id, r);
                }
                NodeKind::Divide { a, b } => {
                    // C++ parity: exact-zero test (not epsilon), default denominator is 1.
                    let r = binop(scratch, a, b, slice_size, |x, y| {
                        if y == 0.0 {
                            0.0
                        } else {
                            x / y
                        }
                    });
                    scratch.put(id, r);
                }
                NodeKind::Sin { a } => {
                    let r = monop(scratch, a, slice_size, f32::sin);
                    scratch.put(id, r);
                }
                NodeKind::Cos { a } => {
                    let r = monop(scratch, a, slice_size, f32::cos);
                    scratch.put(id, r);
                }
                NodeKind::Abs { a } => {
                    let r = monop(scratch, a, slice_size, f32::abs);
                    scratch.put(id, r);
                }
                NodeKind::Sqrt { a } => {
                    let r = monop(scratch, a, slice_size, |v| v.max(0.0).sqrt());
                    scratch.put(id, r);
                }
                NodeKind::Min { a, b } => {
                    let r = binop(scratch, a, b, slice_size, f32::min);
                    scratch.put(id, r);
                }
                NodeKind::Max { a, b } => {
                    let r = binop(scratch, a, b, slice_size, f32::max);
                    scratch.put(id, r);
                }
                NodeKind::Remap {
                    a,
                    from_start,
                    from_end,
                    to_start,
                    to_end,
                } => {
                    let from_start = *from_start;
                    let from_end = *from_end;
                    let to_start = *to_start;
                    let to_end = *to_end;
                    let from_span = from_end - from_start;
                    let to_span = to_end - to_start;
                    // C++ parity: pure linear remap (a*x + b), NO clamp.
                    let r = monop(scratch, a, slice_size, |v| {
                        if from_span.abs() <= f32::EPSILON {
                            0.0
                        } else {
                            let t = (v - from_start) / from_span;
                            to_start + t * to_span
                        }
                    });
                    scratch.put(id, r);
                }
                NodeKind::Floor { a } => {
                    let r = monop(scratch, a, slice_size, f32::floor);
                    scratch.put(id, r);
                }
                NodeKind::Fract { a } => {
                    let r = monop(scratch, a, slice_size, |v| v - v.floor());
                    scratch.put(id, r);
                }
                NodeKind::Pow { a, b } => {
                    let r = binop(scratch, a, b, slice_size, f32::powf);
                    scratch.put(id, r);
                }
                NodeKind::Distance2D { x0, y0, x1, y1, .. } => {
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            let dx = value_at(scratch, x1, i, 0.0) - value_at(scratch, x0, i, 0.0);
                            let dy = value_at(scratch, y1, i, 0.0) - value_at(scratch, y0, i, 0.0);
                            (dx * dx + dy * dy).sqrt()
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::Distance3D {
                    x0,
                    y0,
                    z0,
                    x1,
                    y1,
                    z1,
                } => {
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            let dx = value_at(scratch, x1, i, 0.0) - value_at(scratch, x0, i, 0.0);
                            let dy = value_at(scratch, y1, i, 0.0) - value_at(scratch, y0, i, 0.0);
                            let dz = value_at(scratch, z1, i, 0.0) - value_at(scratch, z0, i, 0.0);
                            (dx * dx + dy * dy + dz * dz).sqrt()
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::Normalize3D { x, y, z } => {
                    // GRAPH-2 parity: C++ produces 4 outputs (nx, ny, nz, len).
                    // We compute all four; downstream nodes select via
                    // GraphPort.output (0=nx, 1=ny, 2=nz, 3=len).
                    // For backward compat, output 0 stores nx (the first
                    // normalized component).
                    let mut nx = Vec::with_capacity(slice_size);
                    let mut ny = Vec::with_capacity(slice_size);
                    let mut nz = Vec::with_capacity(slice_size);
                    let mut len_v = Vec::with_capacity(slice_size);
                    for i in 0..slice_size {
                        let xv = value_at(scratch, x, i, 0.0);
                        let yv = value_at(scratch, y, i, 0.0);
                        let zv = value_at(scratch, z, i, 0.0);
                        let len = (xv * xv + yv * yv + zv * zv).sqrt();
                        if len > 0.0 {
                            nx.push(xv / len);
                            ny.push(yv / len);
                            nz.push(zv / len);
                        } else {
                            nx.push(0.0);
                            ny.push(0.0);
                            nz.push(0.0);
                        }
                        len_v.push(len);
                    }
                    scratch.put(id, nx);
                    // Store extra outputs via named convention:
                    // node_id + (output_index << 24) as synthetic keys.
                    scratch.put(GraphNodeId::wrapping_add(id, 1 << 24), ny);
                    scratch.put(GraphNodeId::wrapping_add(id, 2 << 24), nz);
                    scratch.put(GraphNodeId::wrapping_add(id, 3 << 24), len_v);
                }
                NodeKind::Mix { a, b, t } => {
                    let r = ternary(scratch, a, b, t, slice_size, |a, b, t| {
                        crate::math::funcs::lerp_f32(a, b, t)
                    });
                    scratch.put(id, r);
                }
                NodeKind::Clamp { a, min_v, max_v } => {
                    let r = ternary(scratch, a, min_v, max_v, slice_size, |v, lo, hi| {
                        v.clamp(lo.min(hi), lo.max(hi))
                    });
                    scratch.put(id, r);
                }
                NodeKind::Curve { a, curve } => {
                    let curve = curve.clone();
                    let r = monop(scratch, a, slice_size, move |v| curve.sample(v));
                    scratch.put(id, r);
                }
                NodeKind::Noise2D { x, y, noise } => {
                    let noise = noise.sampler();
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            noise.get_noise_2d(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::Noise3D { x, y, z, noise } => {
                    let noise = noise.sampler();
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            noise.get_noise_3d(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                                value_at(scratch, z, i, 0.0),
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::NoiseGradient2D { x, y, axis, warp } => {
                    let warp = warp.build();
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            let (wx, wy) = warp.domain_warp_2d(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                            );
                            match axis {
                                WarpAxis::X => wx,
                                WarpAxis::Y => wy,
                                WarpAxis::Z => 0.0,
                            }
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::NoiseGradient3D {
                    x,
                    y,
                    z,
                    axis,
                    warp,
                } => {
                    let warp = warp.build();
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            let (wx, wy, wz) = warp.domain_warp_3d(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                                value_at(scratch, z, i, 0.0),
                            );
                            match axis {
                                WarpAxis::X => wx,
                                WarpAxis::Y => wy,
                                WarpAxis::Z => wz,
                            }
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::Spot2D { x, y, radius, spot } => {
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            spot.noise_2d(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                                value_at(scratch, radius, i, 5.0),
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::Spot3D {
                    x,
                    y,
                    z,
                    radius,
                    spot,
                } => {
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            spot.noise_3d(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                                value_at(scratch, z, i, 0.0),
                                value_at(scratch, radius, i, 5.0),
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::SdfPlane { y, height } => {
                    let r = binop(scratch, y, height, slice_size, |y, h| y - h);
                    scratch.put(id, r);
                }
                NodeKind::SdfBox {
                    x,
                    y,
                    z,
                    size_x,
                    size_y,
                    size_z,
                } => {
                    let size = crate::math::Vector3f::new(*size_x, *size_y, *size_z);
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            crate::math::sdf::sdf_box(
                                crate::math::Vector3f::new(
                                    value_at(scratch, x, i, 0.0),
                                    value_at(scratch, y, i, 0.0),
                                    value_at(scratch, z, i, 0.0),
                                ),
                                size,
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::SdfSphere { x, y, z, radius } => {
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            let radius = value_at(scratch, radius, i, 1.0);
                            let pos = crate::math::Vector3f::new(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                                value_at(scratch, z, i, 0.0),
                            );
                            crate::math::sdf::sdf_sphere(pos, crate::math::Vector3f::zero(), radius)
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::SdfTorus { x, y, z, r1, r2 } => {
                    let r1 = *r1;
                    let r2 = *r2;
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            crate::math::sdf::sdf_torus(
                                crate::math::Vector3f::new(
                                    value_at(scratch, x, i, 0.0),
                                    value_at(scratch, y, i, 0.0),
                                    value_at(scratch, z, i, 0.0),
                                ),
                                r1,
                                r2,
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::SdfUnion { a, b } => {
                    let r = binop(scratch, a, b, slice_size, crate::math::sdf::sdf_union);
                    scratch.put(id, r);
                }
                NodeKind::SdfSubtract { a, b } => {
                    let r = binop(scratch, a, b, slice_size, crate::math::sdf::sdf_subtract);
                    scratch.put(id, r);
                }
                NodeKind::SdfSmoothUnion { a, b, smoothness } => {
                    let s = *smoothness;
                    let r = binop(scratch, a, b, slice_size, move |a, b| {
                        if s > 1e-4 {
                            crate::math::sdf::sdf_smooth_union(a, b, s)
                        } else {
                            crate::math::sdf::sdf_union(a, b)
                        }
                    });
                    scratch.put(id, r);
                }
                NodeKind::SdfSmoothSubtract { a, b, smoothness } => {
                    let s = *smoothness;
                    let r = binop(scratch, a, b, slice_size, move |a, b| {
                        if s > 1e-4 {
                            crate::math::sdf::sdf_smooth_subtract(a, b, s)
                        } else {
                            crate::math::sdf::sdf_subtract(a, b)
                        }
                    });
                    scratch.put(id, r);
                }
                NodeKind::Image2D { x, y, image } => {
                    let image = image.clone();
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            image.sample_bilinear(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::Expression { x, y, z, expr } => {
                    let xs: Vec<f32> = (0..slice_size)
                        .map(|i| value_at(scratch, x, i, 0.0))
                        .collect();
                    let ys: Vec<f32> = (0..slice_size)
                        .map(|i| value_at(scratch, y, i, 0.0))
                        .collect();
                    let zs: Vec<f32> = (0..slice_size)
                        .map(|i| value_at(scratch, z, i, 0.0))
                        .collect();
                    scratch.put(id, expr.evaluate_slice(&[&xs, &ys, &zs]));
                }
                NodeKind::Stepify { x, step } => {
                    let r = binop(scratch, x, step, slice_size, crate::math::funcs::snappedf);
                    scratch.put(id, r);
                }
                NodeKind::Wrap { x, length } => {
                    let r = binop(
                        scratch,
                        x,
                        length,
                        slice_size,
                        crate::math::funcs::wrapf_f32,
                    );
                    scratch.put(id, r);
                }
                NodeKind::Select { a, b, t, threshold } => {
                    let threshold = *threshold;
                    let r = ternary(scratch, a, b, t, slice_size, |a, b, t| {
                        if t < threshold {
                            a
                        } else {
                            b
                        }
                    });
                    scratch.put(id, r);
                }
                NodeKind::Powi { x, power } => {
                    let r = monop(scratch, x, slice_size, |v| power_of(v, *power));
                    scratch.put(id, r);
                }
                NodeKind::Smoothstep { x, edge0, edge1 } => {
                    let r = monop(scratch, x, slice_size, |v| {
                        crate::math::funcs::smoothstep_f32(*edge0, *edge1, v)
                    });
                    scratch.put(id, r);
                }
                NodeKind::VectorComponent { x, y, z, component } => {
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            component_of(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                                value_at(scratch, z, i, 0.0),
                                *component,
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::ImageRepeat {
                    x,
                    y,
                    image,
                    filter,
                } => {
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            sample_image(
                                image,
                                *filter,
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::SphereHeightmap { x, y, z, heightmap } => {
                    let r: Vec<f32> = (0..slice_size)
                        .map(|i| {
                            heightmap.sdf(
                                value_at(scratch, x, i, 0.0),
                                value_at(scratch, y, i, 0.0),
                                value_at(scratch, z, i, 0.0),
                            )
                        })
                        .collect();
                    scratch.put(id, r);
                }
                NodeKind::ExpressionInputs { inputs, expr } => {
                    let slices: Vec<Vec<f32>> = inputs
                        .iter()
                        .map(|port| {
                            (0..slice_size)
                                .map(|i| value_at(scratch, port, i, 0.0))
                                .collect()
                        })
                        .collect();
                    let refs: Vec<&[f32]> = slices.iter().map(|s| s.as_slice()).collect();
                    scratch.put(id, expr.evaluate_slice(&refs));
                }
                NodeKind::OutputSdf { a }
                | NodeKind::OutputType { a }
                | NodeKind::OutputSingleTexture { a }
                | NodeKind::OutputWeight { a, .. } => {
                    let r = monop(scratch, a, slice_size, |v| v);
                    outputs.push((node.kind.output_kind().expect("an output"), r));
                }
            }
        }

        Ok(())
    }
}

/// Convert a possibly-negative script port id into a [`GraphPort`].
/// Negative ids mean "unconnected" and become `None`.
pub fn optional_graph_port(id: i64) -> Option<GraphPort> {
    u32::try_from(id).ok().map(GraphPort::new)
}

/// The interval a spots node's radius covers: what feeds it, else the
/// default of the port, 5.
fn spot_radius_range<'a>(
    radius: &Option<GraphPort>,
    ranges: &'a [crate::math::Interval],
    resolve: impl Fn(&'a [crate::math::Interval], &Option<GraphPort>) -> crate::math::Interval,
) -> crate::math::Interval {
    if radius.is_some() {
        resolve(ranges, radius)
    } else {
        crate::math::Interval::single(5.0)
    }
}

/// Build a [`NodeKind`] from the compact Godot `add_node(kind, a, b, c, d, value)`
/// contract documented in `doc/source/generators.md`.
pub fn node_kind_from_spec(
    kind: &str,
    a: i64,
    b: i64,
    c: i64,
    d: i64,
    value: f32,
    value2: f32,
) -> Option<NodeKind> {
    node_kind_from_spec_with_ints(kind, a, b, c, d, value, value2, &[])
}

/// [`node_kind_from_spec`] with the integers the compact interchange writes
/// as `"ints"`: the seed of a spots node, which is `42` when there is none.
#[allow(clippy::too_many_arguments)]
pub fn node_kind_from_spec_with_ints(
    kind: &str,
    a: i64,
    b: i64,
    c: i64,
    d: i64,
    value: f32,
    value2: f32,
    ints: &[i64],
) -> Option<NodeKind> {
    node_kind_from_spec_full(kind, a, b, c, d, value, value2, ints, &[])
}

/// [`node_kind_from_spec_with_ints`] with the numbers the compact interchange
/// writes as `"floats"`: the settings of a domain warp that are not whole.
#[allow(clippy::too_many_arguments)]
pub fn node_kind_from_spec_full(
    kind: &str,
    a: i64,
    b: i64,
    c: i64,
    d: i64,
    value: f32,
    value2: f32,
    ints: &[i64],
    floats: &[f32],
) -> Option<NodeKind> {
    let pa = optional_graph_port(a);
    let pb = optional_graph_port(b);
    let pc = optional_graph_port(c);
    let pd = optional_graph_port(d);
    Some(match kind {
        "InputX" => NodeKind::InputX,
        "InputY" => NodeKind::InputY,
        "InputZ" => NodeKind::InputZ,
        "InputSdf" => NodeKind::InputSdf,
        "Constant" => NodeKind::Constant(value),
        "Add" => NodeKind::Add { a: pa, b: pb },
        "Subtract" => NodeKind::Subtract { a: pa, b: pb },
        "Multiply" => NodeKind::Multiply { a: pa, b: pb },
        "Divide" => NodeKind::Divide { a: pa, b: pb },
        "Min" => NodeKind::Min { a: pa, b: pb },
        "Max" => NodeKind::Max { a: pa, b: pb },
        "Sin" => NodeKind::Sin { a: pa },
        "Cos" => NodeKind::Cos { a: pa },
        "Abs" => NodeKind::Abs { a: pa },
        "Sqrt" => NodeKind::Sqrt { a: pa },
        "Floor" => NodeKind::Floor { a: pa },
        "Fract" => NodeKind::Fract { a: pa },
        "Pow" => NodeKind::Pow { a: pa, b: pb },
        "Mix" => NodeKind::Mix {
            a: pa,
            b: pb,
            t: pc,
        },
        "Clamp" => NodeKind::Clamp {
            a: pa,
            min_v: pb,
            max_v: pc,
        },
        "SdfPlane" => NodeKind::SdfPlane { y: pa, height: pb },
        "SdfSphere" => NodeKind::SdfSphere {
            x: pa,
            y: pb,
            z: pc,
            radius: pd,
        },
        "SdfBox" => NodeKind::SdfBox {
            x: pa,
            y: pb,
            z: pc,
            size_x: value,
            size_y: value,
            size_z: value,
        },
        "SdfUnion" => NodeKind::SdfUnion { a: pa, b: pb },
        "SdfSubtract" => NodeKind::SdfSubtract { a: pa, b: pb },
        "SdfSmoothUnion" => NodeKind::SdfSmoothUnion {
            a: pa,
            b: pb,
            smoothness: value,
        },
        "SdfSmoothSubtract" => NodeKind::SdfSmoothSubtract {
            a: pa,
            b: pb,
            smoothness: value,
        },
        "Noise2D" => NodeKind::Noise2D {
            x: pa,
            y: pb,
            noise: crate::generators::simple::NoiseConfig::default(),
        },
        "Noise3D" => NodeKind::Noise3D {
            x: pa,
            y: pb,
            z: pc,
            noise: crate::generators::simple::NoiseConfig::default(),
        },
        "NoiseGradient2D" => {
            let (axis, warp) = warp_from_spec(ints, floats)?;
            NodeKind::NoiseGradient2D {
                x: pa,
                y: pb,
                axis,
                warp: Box::new(warp),
            }
        }
        "NoiseGradient3D" => {
            let (axis, warp) = warp_from_spec(ints, floats)?;
            NodeKind::NoiseGradient3D {
                x: pa,
                y: pb,
                z: pc,
                axis,
                warp: Box::new(warp),
            }
        }
        // `value` is the cell size and `value2` the jitter.
        "Spots2D" => NodeKind::Spot2D {
            x: pa,
            y: pb,
            radius: pc,
            spot: spot_from_spec(ints, value, value2)?,
        },
        "Spots3D" => NodeKind::Spot3D {
            x: pa,
            y: pb,
            z: pc,
            radius: pd,
            spot: spot_from_spec(ints, value, value2)?,
        },
        "OutputSdf" => NodeKind::OutputSdf { a: pa },
        "OutputType" => NodeKind::OutputType { a: pa },
        "OutputSingleTexture" => NodeKind::OutputSingleTexture { a: pa },
        // `value` is the layer. One a voxel has no slot for is not a node.
        "OutputWeight" => {
            let layer = value as i64;
            if !(0..16).contains(&layer) {
                return None;
            }
            NodeKind::OutputWeight {
                a: pa,
                layer: layer as u8,
            }
        }
        // Image2D round-trip: the pixel data is lost (only ports and a 1×1
        // fill survive the compact spec) — same limitation as Expression's
        // text field being carried separately via `expr`.
        "Image2D" => NodeKind::Image2D {
            x: pa,
            y: pb,
            image: std::sync::Arc::new(crate::generators::graph::image::Image2D::new_filled(
                1, 1, value,
            )),
        },
        // `value` is the radius and `value2` the factor. The image is lost,
        // as an `ImageRepeat`'s is: the sphere is left.
        "SphereHeightmap" => NodeKind::SphereHeightmap {
            x: pa,
            y: pb,
            z: pc,
            heightmap: std::sync::Arc::new(
                crate::generators::graph::sphere_heightmap::SphereHeightmap::plain(value, value2),
            ),
        },
        "Stepify" => NodeKind::Stepify { x: pa, step: pb },
        "Wrap" => NodeKind::Wrap { x: pa, length: pb },
        "Select" => NodeKind::Select {
            a: pa,
            b: pb,
            t: pc,
            threshold: value,
        },
        "Powi" => NodeKind::Powi {
            x: pa,
            power: value.max(0.0) as u32,
        },
        "NormalizeX" => NodeKind::VectorComponent {
            x: pa,
            y: pb,
            z: pc,
            component: VectorComponent::X,
        },
        "NormalizeY" => NodeKind::VectorComponent {
            x: pa,
            y: pb,
            z: pc,
            component: VectorComponent::Y,
        },
        "NormalizeZ" => NodeKind::VectorComponent {
            x: pa,
            y: pb,
            z: pc,
            component: VectorComponent::Z,
        },
        "Length3D" => NodeKind::VectorComponent {
            x: pa,
            y: pb,
            z: pc,
            component: VectorComponent::Length,
        },
        // `value` fills a 1×1 image; `value2` is the filter (0 nearest, 1 bilinear).
        "ImageRepeat" => NodeKind::ImageRepeat {
            x: pa,
            y: pb,
            image: std::sync::Arc::new(crate::generators::graph::image::Image2D::new_filled(
                1, 1, value,
            )),
            filter: if value2 == 1.0 {
                ImageFilter::Bilinear
            } else {
                ImageFilter::Nearest
            },
        },
        "Smoothstep" => NodeKind::Smoothstep {
            x: pa,
            edge0: value,
            edge1: value2,
        },
        _ => return None,
    })
}

/// The parameters of a spots node read back from a compact spec. The seed is
/// the first integer, `value` the cell size and `value2` the jitter. A node
/// with neither value is what `add_node` makes, with upstream's defaults;
/// written out, both are read as they are, a jitter of zero included. A
/// refused value gives no node.
fn spot_from_spec(
    ints: &[i64],
    value: f32,
    value2: f32,
) -> Option<crate::generators::spot_noise::SpotNoise> {
    let seed = i32::try_from(ints.first().copied().unwrap_or(42)).unwrap_or(42);
    let (cell_size, jitter) = if value == 0.0 && value2 == 0.0 {
        (32.0, 0.9)
    } else {
        (value, value2)
    };
    crate::generators::spot_noise::SpotNoise::new(seed, cell_size, jitter).ok()
}

/// The expression node of a compact-spec entry: `expr` over the named
/// variables, each bound to the node `ports` gives it (`-1` for none).
pub fn expression_inputs_from_spec(
    expr: &str,
    names: &[String],
    ports: &[i64],
) -> Result<NodeKind, String> {
    if names.len() != ports.len() {
        return Err("an expression needs as many variable names as input ports".into());
    }
    if let Some(name) = names
        .iter()
        .find(|name| !super::expression_node::is_valid_identifier(name))
    {
        return Err(format!("'{name}' is not a valid identifier"));
    }
    let variables: Vec<(&str, usize)> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let parsed = crate::generators::graph::expression_node::ExpressionNode::new(expr, &variables)?;
    Ok(NodeKind::ExpressionInputs {
        inputs: ports.iter().map(|p| optional_graph_port(*p)).collect(),
        expr: std::sync::Arc::new(parsed),
    })
}

/// Compact interchange fields for one graph node.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeSpec {
    pub kind: String,
    pub a: i64,
    pub b: i64,
    pub c: i64,
    pub d: i64,
    pub value: f32,
    pub expr: Option<String>,
    /// Names of the variables of an expression, when they are not `x`, `y`
    /// and `z`, and its input ports, when they are more than four.
    pub vars: Vec<String>,
    pub ports: Vec<i64>,
    /// A second value, for the kinds that carry two: the upper edge of a
    /// smoothstep.
    pub value2: f32,
    /// Integers a kind carries besides its values: the seed of a spots node,
    /// or the axis and the settings of a domain warp.
    pub ints: Vec<i64>,
    /// Numbers a kind carries besides its values: the settings of a domain
    /// warp that are not whole.
    pub floats: Vec<f32>,
}

/// Which axis of a domain warp's displacement a gradient node gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WarpAxis {
    #[default]
    X,
    Y,
    Z,
}

/// A domain warp as the compact spec keeps it: its axis and whole settings in
/// `ints`, the others in `floats`. A setting left unset is written as the
/// library's own default, which is what the warp used anyway.
fn warp_to_spec(
    axis: WarpAxis,
    warp: &crate::generators::noise::WarpConfig,
) -> (Vec<i64>, Vec<f32>) {
    use fastnoise_lite::{DomainWarpType, FastNoiseLite, FractalType, RotationType3D};
    let library = FastNoiseLite::default();
    let ints = vec![
        axis as i64,
        match warp.noise_type.unwrap_or(library.domain_warp_type) {
            DomainWarpType::OpenSimplex2 => 0,
            DomainWarpType::OpenSimplex2Reduced => 1,
            DomainWarpType::BasicGrid => 2,
        },
        i64::from(warp.seed.unwrap_or(library.seed)),
        match warp.fractal_type.unwrap_or(library.fractal_type) {
            FractalType::None => 0,
            FractalType::FBm => 1,
            FractalType::Ridged => 2,
            FractalType::PingPong => 3,
            FractalType::DomainWarpProgressive => 4,
            FractalType::DomainWarpIndependent => 5,
        },
        i64::from(warp.fractal_octaves.unwrap_or(library.octaves)),
        match warp.rotation_type_3d.unwrap_or(library.rotation_type_3d) {
            RotationType3D::None => 0,
            RotationType3D::ImproveXYPlanes => 1,
            RotationType3D::ImproveXZPlanes => 2,
        },
    ];
    let floats = vec![
        warp.frequency.unwrap_or(library.frequency),
        warp.amplitude.unwrap_or(library.domain_warp_amp),
        warp.fractal_lacunarity.unwrap_or(library.lacunarity),
        warp.fractal_gain.unwrap_or(library.gain),
    ];
    (ints, floats)
}

/// The domain warp a compact-spec entry keeps, and its axis. `None` when an
/// entry names no setting there is.
fn warp_from_spec(
    ints: &[i64],
    floats: &[f32],
) -> Option<(WarpAxis, crate::generators::noise::WarpConfig)> {
    use fastnoise_lite::{DomainWarpType, FractalType, RotationType3D};
    let int = |index: usize| i32::try_from(ints.get(index).copied()?).ok();
    let float = |index: usize| floats.get(index).copied();
    let axis = match int(0)? {
        0 => WarpAxis::X,
        1 => WarpAxis::Y,
        2 => WarpAxis::Z,
        _ => return None,
    };
    let warp = crate::generators::noise::WarpConfig {
        noise_type: Some(match int(1)? {
            0 => DomainWarpType::OpenSimplex2,
            1 => DomainWarpType::OpenSimplex2Reduced,
            2 => DomainWarpType::BasicGrid,
            _ => return None,
        }),
        seed: int(2),
        fractal_type: Some(match int(3)? {
            0 => FractalType::None,
            1 => FractalType::FBm,
            2 => FractalType::Ridged,
            3 => FractalType::PingPong,
            4 => FractalType::DomainWarpProgressive,
            5 => FractalType::DomainWarpIndependent,
            _ => return None,
        }),
        fractal_octaves: int(4),
        rotation_type_3d: Some(match int(5)? {
            0 => RotationType3D::None,
            1 => RotationType3D::ImproveXYPlanes,
            2 => RotationType3D::ImproveXZPlanes,
            _ => return None,
        }),
        frequency: float(0),
        amplitude: float(1),
        fractal_lacunarity: float(2),
        fractal_gain: float(3),
    };
    Some((axis, warp))
}

fn port_id(port: Option<GraphPort>) -> i64 {
    port.map(|port| i64::from(port.node)).unwrap_or(-1)
}

/// Reverse of [`node_kind_from_spec`] for JSON / visual-editor interchange.
pub fn node_kind_to_spec(kind: &NodeKind) -> NodeSpec {
    let unset = NodeSpec {
        kind: String::new(),
        a: -1,
        b: -1,
        c: -1,
        d: -1,
        value: 0.0,
        expr: None,
        vars: Vec::new(),
        ports: Vec::new(),
        floats: Vec::new(),
        value2: 0.0,
        ints: Vec::new(),
    };
    match kind {
        NodeKind::InputX => NodeSpec {
            kind: "InputX".into(),
            ..unset
        },
        NodeKind::InputY => NodeSpec {
            kind: "InputY".into(),
            ..unset
        },
        NodeKind::InputZ => NodeSpec {
            kind: "InputZ".into(),
            ..unset
        },
        NodeKind::InputSdf => NodeSpec {
            kind: "InputSdf".into(),
            ..unset
        },
        NodeKind::Constant(value) => NodeSpec {
            kind: "Constant".into(),
            value: *value,
            ..unset
        },
        NodeKind::Add { a, b } => NodeSpec {
            kind: "Add".into(),
            a: port_id(*a),
            b: port_id(*b),
            ..unset
        },
        NodeKind::Subtract { a, b } => NodeSpec {
            kind: "Subtract".into(),
            a: port_id(*a),
            b: port_id(*b),
            ..unset
        },
        NodeKind::Multiply { a, b } => NodeSpec {
            kind: "Multiply".into(),
            a: port_id(*a),
            b: port_id(*b),
            ..unset
        },
        NodeKind::Divide { a, b } => NodeSpec {
            kind: "Divide".into(),
            a: port_id(*a),
            b: port_id(*b),
            ..unset
        },
        NodeKind::Min { a, b } => NodeSpec {
            kind: "Min".into(),
            a: port_id(*a),
            b: port_id(*b),
            ..unset
        },
        NodeKind::Max { a, b } => NodeSpec {
            kind: "Max".into(),
            a: port_id(*a),
            b: port_id(*b),
            ..unset
        },
        NodeKind::Sin { a } => NodeSpec {
            kind: "Sin".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::Cos { a } => NodeSpec {
            kind: "Cos".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::Abs { a } => NodeSpec {
            kind: "Abs".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::Sqrt { a } => NodeSpec {
            kind: "Sqrt".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::Floor { a } => NodeSpec {
            kind: "Floor".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::Fract { a } => NodeSpec {
            kind: "Fract".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::Pow { a, b } => NodeSpec {
            kind: "Pow".into(),
            a: port_id(*a),
            b: port_id(*b),
            ..unset
        },
        NodeKind::Mix { a, b, t } => NodeSpec {
            kind: "Mix".into(),
            a: port_id(*a),
            b: port_id(*b),
            c: port_id(*t),
            ..unset
        },
        NodeKind::Clamp { a, min_v, max_v } => NodeSpec {
            kind: "Clamp".into(),
            a: port_id(*a),
            b: port_id(*min_v),
            c: port_id(*max_v),
            ..unset
        },
        NodeKind::SdfPlane { y, height } => NodeSpec {
            kind: "SdfPlane".into(),
            a: port_id(*y),
            b: port_id(*height),
            ..unset
        },
        NodeKind::SdfSphere { x, y, z, radius } => NodeSpec {
            kind: "SdfSphere".into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*z),
            d: port_id(*radius),
            ..unset
        },
        NodeKind::SdfBox {
            x, y, z, size_x, ..
        } => NodeSpec {
            kind: "SdfBox".into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*z),
            value: *size_x,
            ..unset
        },
        NodeKind::SdfUnion { a, b } => NodeSpec {
            kind: "SdfUnion".into(),
            a: port_id(*a),
            b: port_id(*b),
            ..unset
        },
        NodeKind::SdfSubtract { a, b } => NodeSpec {
            kind: "SdfSubtract".into(),
            a: port_id(*a),
            b: port_id(*b),
            ..unset
        },
        NodeKind::SdfSmoothUnion { a, b, smoothness } => NodeSpec {
            kind: "SdfSmoothUnion".into(),
            a: port_id(*a),
            b: port_id(*b),
            value: *smoothness,
            ..unset
        },
        NodeKind::SdfSmoothSubtract { a, b, smoothness } => NodeSpec {
            kind: "SdfSmoothSubtract".into(),
            a: port_id(*a),
            b: port_id(*b),
            value: *smoothness,
            ..unset
        },
        NodeKind::Noise2D { x, y, .. } => NodeSpec {
            kind: "Noise2D".into(),
            a: port_id(*x),
            b: port_id(*y),
            ..unset
        },
        NodeKind::Noise3D { x, y, z, .. } => NodeSpec {
            kind: "Noise3D".into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*z),
            ..unset
        },
        NodeKind::Spot2D { x, y, radius, spot } => NodeSpec {
            kind: "Spots2D".into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*radius),
            value: spot.cell_size(),
            value2: spot.jitter(),
            ints: vec![i64::from(spot.seed())],
            ..unset
        },
        NodeKind::Spot3D {
            x,
            y,
            z,
            radius,
            spot,
        } => NodeSpec {
            kind: "Spots3D".into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*z),
            d: port_id(*radius),
            value: spot.cell_size(),
            value2: spot.jitter(),
            ints: vec![i64::from(spot.seed())],
            ..unset
        },
        NodeKind::NoiseGradient2D { x, y, axis, warp } => {
            let (ints, floats) = warp_to_spec(*axis, warp);
            NodeSpec {
                kind: "NoiseGradient2D".into(),
                a: port_id(*x),
                b: port_id(*y),
                ints,
                floats,
                ..unset
            }
        }
        NodeKind::NoiseGradient3D {
            x,
            y,
            z,
            axis,
            warp,
        } => {
            let (ints, floats) = warp_to_spec(*axis, warp);
            NodeSpec {
                kind: "NoiseGradient3D".into(),
                a: port_id(*x),
                b: port_id(*y),
                c: port_id(*z),
                ints,
                floats,
                ..unset
            }
        }
        NodeKind::OutputSdf { a } => NodeSpec {
            kind: "OutputSdf".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::OutputType { a } => NodeSpec {
            kind: "OutputType".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::OutputSingleTexture { a } => NodeSpec {
            kind: "OutputSingleTexture".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::OutputWeight { a, layer } => NodeSpec {
            kind: "OutputWeight".into(),
            a: port_id(*a),
            value: f32::from(*layer),
            ..unset
        },
        NodeKind::Image2D { x, y, .. } => NodeSpec {
            kind: "Image2D".into(),
            a: port_id(*x),
            b: port_id(*y),
            ..unset
        },
        NodeKind::Expression { x, y, z, expr } => NodeSpec {
            kind: "Expression".into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*z),
            expr: Some(expr.expression_text().to_owned()),
            ..unset
        },
        NodeKind::Remap { a, to_end, .. } => NodeSpec {
            kind: "Remap".into(),
            a: port_id(*a),
            value: *to_end,
            ..unset
        },
        NodeKind::Distance2D { x0, y0, x1, y1 } => NodeSpec {
            kind: "Distance2D".into(),
            a: port_id(*x0),
            b: port_id(*y0),
            c: port_id(*x1),
            d: port_id(*y1),
            ..unset
        },
        NodeKind::Distance3D { x0, y0, z0, .. } => NodeSpec {
            kind: "Distance3D".into(),
            a: port_id(*x0),
            b: port_id(*y0),
            c: port_id(*z0),
            ..unset
        },
        NodeKind::Normalize3D { x, y, z } => NodeSpec {
            kind: "Normalize3D".into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*z),
            ..unset
        },
        NodeKind::SdfTorus { x, y, z, r1, .. } => NodeSpec {
            kind: "SdfTorus".into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*z),
            value: *r1,
            ..unset
        },
        NodeKind::Curve { a, .. } => NodeSpec {
            kind: "Curve".into(),
            a: port_id(*a),
            ..unset
        },
        NodeKind::Stepify { x, step } => NodeSpec {
            kind: "Stepify".into(),
            a: port_id(*x),
            b: port_id(*step),
            ..unset
        },
        NodeKind::Wrap { x, length } => NodeSpec {
            kind: "Wrap".into(),
            a: port_id(*x),
            b: port_id(*length),
            ..unset
        },
        NodeKind::Select { a, b, t, threshold } => NodeSpec {
            kind: "Select".into(),
            a: port_id(*a),
            b: port_id(*b),
            c: port_id(*t),
            value: *threshold,
            ..unset
        },
        NodeKind::Powi { x, power } => NodeSpec {
            kind: "Powi".into(),
            a: port_id(*x),
            value: *power as f32,
            ..unset
        },
        NodeKind::VectorComponent { x, y, z, component } => NodeSpec {
            kind: match component {
                VectorComponent::X => "NormalizeX",
                VectorComponent::Y => "NormalizeY",
                VectorComponent::Z => "NormalizeZ",
                VectorComponent::Length => "Length3D",
            }
            .into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*z),
            ..unset
        },
        NodeKind::ImageRepeat {
            x,
            y,
            image,
            filter,
        } => {
            // The compact spec keeps one value: the image's, when its pixels
            // are all the same.
            let (min, max) = image.value_range();
            NodeSpec {
                kind: "ImageRepeat".into(),
                a: port_id(*x),
                b: port_id(*y),
                value: if min == max { min } else { 0.0 },
                value2: f32::from(u8::from(matches!(filter, ImageFilter::Bilinear))),
                ..unset
            }
        }
        NodeKind::SphereHeightmap { x, y, z, heightmap } => NodeSpec {
            kind: "SphereHeightmap".into(),
            a: port_id(*x),
            b: port_id(*y),
            c: port_id(*z),
            value: heightmap.radius(),
            value2: heightmap.factor(),
            ..unset
        },
        NodeKind::Smoothstep { x, edge0, edge1 } => NodeSpec {
            kind: "Smoothstep".into(),
            a: port_id(*x),
            value: *edge0,
            value2: *edge1,
            ..unset
        },
        NodeKind::ExpressionInputs { inputs, expr } => {
            let ports: Vec<i64> = inputs.iter().map(|p| port_id(*p)).collect();
            let names: Vec<String> = expr.variable_names().map(str::to_owned).collect();
            // The form every reader of it knows: three inputs named `x`, `y`, `z`.
            let standard = ports.len() == 3 && names.iter().map(String::as_str).eq(["x", "y", "z"]);
            NodeSpec {
                kind: "Expression".into(),
                a: ports.first().copied().unwrap_or(-1),
                b: ports.get(1).copied().unwrap_or(-1),
                c: ports.get(2).copied().unwrap_or(-1),
                d: ports.get(3).copied().unwrap_or(-1),
                expr: Some(expr.expression_text().to_owned()),
                vars: if standard { Vec::new() } else { names },
                ports: if standard { Vec::new() } else { ports },
                ..unset
            }
        }
    }
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

/// Serialize a graph to the compact interchange consumed by `set_graph_json`.
pub fn graph_to_json(graph: &Graph) -> String {
    let mut out = String::from("{\"nodes\":[");
    for (index, node) in graph.nodes().iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let spec = node_kind_to_spec(&node.kind);
        out.push_str("{\"id\":");
        out.push_str(&node.id.to_string());
        out.push_str(",\"kind\":\"");
        out.push_str(&spec.kind);
        out.push('"');
        if spec.a >= 0 {
            out.push_str(",\"a\":");
            out.push_str(&spec.a.to_string());
        }
        if spec.b >= 0 {
            out.push_str(",\"b\":");
            out.push_str(&spec.b.to_string());
        }
        if spec.c >= 0 {
            out.push_str(",\"c\":");
            out.push_str(&spec.c.to_string());
        }
        if spec.d >= 0 {
            out.push_str(",\"d\":");
            out.push_str(&spec.d.to_string());
        }
        if spec.value != 0.0 {
            out.push_str(",\"value\":");
            out.push_str(&spec.value.to_string());
        }
        if let Some(expr) = spec.expr.as_ref() {
            out.push_str(",\"expr\":\"");
            out.push_str(&json_escape(expr));
            out.push('"');
        }
        // A spots node takes a jitter of zero, which it writes too: left
        // out it would read as the default.
        if spec.value2 != 0.0 || matches!(spec.kind.as_str(), "Spots2D" | "Spots3D") {
            out.push_str(",\"value2\":");
            out.push_str(&spec.value2.to_string());
        }
        if !spec.ints.is_empty() {
            out.push_str(",\"ints\":[");
            out.push_str(
                &spec
                    .ints
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            );
            out.push(']');
        }
        if !spec.floats.is_empty() {
            out.push_str(",\"floats\":[");
            out.push_str(
                &spec
                    .floats
                    .iter()
                    .map(f32::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            );
            out.push(']');
        }
        if !spec.ports.is_empty() {
            out.push_str(",\"ports\":[");
            out.push_str(
                &spec
                    .ports
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            );
            out.push(']');
        }
        if !spec.vars.is_empty() {
            out.push_str(",\"vars\":[");
            for (index, name) in spec.vars.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push('"');
                out.push_str(&json_escape(name));
                out.push('"');
            }
            out.push(']');
        }
        out.push('}');
    }
    out.push_str("]}");
    out
}

/// Compiled, analysis-cached form of a [`Graph`] (audit §9.6-C1).
///
/// `Graph` is a mutable, user-facing construction surface; `CompiledGraph` is
/// the immutable, analysed form an executor consumes. Building it once (in
/// `GraphGenerator::new` or lazily on first `generate_block`) eliminates the
/// per-Y-slice overhead of recomputing the topological order, resolving sparse
/// node ids by linear scan, and classifying which nodes are Y-independent.
///
/// The XZ-prefix classification mirrors C++ `move_outer_group_operations_up`
/// (`voxel_graph_compiler.cpp:1478`): nodes reachable from `{InputX, InputZ}`
/// only — never touching `InputY` — form the *outer group* and are placed first
/// in `nodes`. `xz_prefix_len` is the count of such nodes; the executor caches
/// their outputs across Y-slices (only the inner tail re-runs per slice).
#[derive(Debug, Clone)]
pub struct CompiledGraph {
    /// Nodes in topological order (inputs before consumers, outputs last),
    /// with outer-group (XZ-only) nodes placed before inner-group nodes.
    nodes: Vec<GraphNode>,
    /// Sparse `GraphNodeId` → dense index into `nodes`. Replaces the per-node
    /// `Vec::iter().find` the lazy path paid per slice.
    id_to_index: HashMap<GraphNodeId, usize>,
    /// Number of leading nodes in `nodes` that are Y-independent (outer group).
    /// Slices `[0, xz_prefix_len)` may be cached across Y-slices; the tail
    /// `[xz_prefix_len, len)` depends on `InputY` and re-runs every slice.
    xz_prefix_len: usize,
    /// For each node of `nodes`, the range grid of the image an `ImageRepeat`
    /// node reads: what the image gives over an area of it, found without a
    /// sample per pixel.
    image_ranges: Vec<Option<std::sync::Arc<ImageRangeGrid>>>,
    /// The output nodes, in the order of `nodes`: which output each is, and
    /// its index there.
    outputs: Vec<(GraphOutput, usize)>,
}

impl CompiledGraph {
    /// Analyse `graph` into a compiled form. Performs the topological sort and
    /// XZ-prefix classification once. Returns the same `TopoError` the lazy
    /// `Graph::topological_order` does on cycles / dangling ports.
    pub fn compile(graph: &Graph) -> Result<Self, TopoError> {
        let order = graph.topological_order()?;
        let by_id: HashMap<GraphNodeId, &GraphNode> =
            graph.nodes.iter().map(|n| (n.id, n)).collect();
        let mut nodes: Vec<GraphNode> = Vec::with_capacity(order.len());
        let mut id_to_index: HashMap<GraphNodeId, usize> = HashMap::with_capacity(order.len());
        for id in &order {
            let node = *by_id
                .get(id)
                .expect("topological_order returned an id not in the graph");
            id_to_index.insert(*id, nodes.len());
            nodes.push(node.clone());
        }
        // Forward-propagate Y-dependence from InputY seeds through the topo
        // order. A node is inner-group iff it IS InputY or any Y-dependent
        // input feeds it. The topo property (producers before consumers)
        // guarantees inputs are already classified when their consumers run.
        let mut depends_on_y = vec![false; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            // An SDF input varies with Y too, as a brush's does.
            let self_y = matches!(node.kind, NodeKind::InputY | NodeKind::InputSdf);
            let any_input_y = node.kind.inputs().into_iter().flatten().any(|port| {
                let src = *id_to_index.get(&port.node).unwrap_or(&usize::MAX);
                *depends_on_y.get(src).unwrap_or(&false)
            });
            depends_on_y[i] = self_y || any_input_y;
        }
        // `xz_prefix_len` = index of the first Y-dependent node. Everything
        // before it is outer-group (XZ-only); the tail re-runs every slice.
        let xz_prefix_len = depends_on_y.iter().position(|&y| y).unwrap_or(nodes.len());
        let image_ranges = nodes
            .iter()
            .map(|node| match &node.kind {
                NodeKind::ImageRepeat { image, .. } => {
                    let mut grid = ImageRangeGrid::default();
                    grid.generate(image);
                    Some(std::sync::Arc::new(grid))
                }
                _ => None,
            })
            .collect();
        let outputs = nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| node.kind.output_kind().map(|kind| (kind, i)))
            .collect();
        Ok(Self {
            nodes,
            id_to_index,
            xz_prefix_len,
            image_ranges,
            outputs,
        })
    }

    /// The output nodes of the graph, in topological order: which output
    /// each is, and its index in `nodes`.
    pub fn outputs(&self) -> &[(GraphOutput, usize)] {
        &self.outputs
    }

    /// Number of leading nodes that are Y-independent (the XZ-only prefix).
    /// The executor may cache their outputs across Y-slices.
    #[inline]
    pub fn xz_prefix_len(&self) -> usize {
        self.xz_prefix_len
    }

    /// Total node count.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True if there are no nodes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Dense index for a sparse `GraphNodeId`. Used by the executor to resolve
    /// input ports without a per-element `HashMap` lookup.
    #[inline]
    pub fn index_of(&self, id: GraphNodeId) -> Option<usize> {
        self.id_to_index.get(&id).copied()
    }

    /// The nodes in topological order (outer-group first).
    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    /// Propagate input intervals through the compiled topological order to
    /// estimate the output-SDF range over a bounding box (audit §9.6-C3).
    ///
    /// The returned interval holds every value the graph gives over the box. If
    /// it does not straddle zero, the entire block is uniform (fully-solid
    /// when `max < 0`, fully-air when `min > 0`) and `generate_block` can fill
    /// it without per-voxel evaluation — the same mechanism the C++ VM uses to
    /// skip interior/air blocks. A kind with no analysis gives the whole
    /// range, `[-∞,+∞]`, so a graph that reads one just loses the optimisation
    /// without producing wrong results.
    ///
    /// `x`/`y`/`z` are the world-coordinate intervals spanned by the block.
    pub fn analyze_range(
        &self,
        x: crate::math::Interval,
        y: crate::math::Interval,
        z: crate::math::Interval,
    ) -> crate::math::Interval {
        let ranges = self.propagate(x, y, z);
        self.outputs
            .iter()
            .find(|(kind, _)| *kind == GraphOutput::Sdf)
            .map(|(_, i)| ranges[*i])
            .unwrap_or(crate::math::Interval::infinity())
    }

    /// The range of every output over the box, in the order of
    /// [`Self::outputs`].
    pub fn analyze_outputs(
        &self,
        x: crate::math::Interval,
        y: crate::math::Interval,
        z: crate::math::Interval,
    ) -> Vec<(GraphOutput, crate::math::Interval)> {
        let ranges = self.propagate(x, y, z);
        self.outputs
            .iter()
            .map(|(kind, i)| (*kind, ranges[*i]))
            .collect()
    }

    /// The range of every node over the box, in the order of `nodes`.
    fn propagate(
        &self,
        x: crate::math::Interval,
        y: crate::math::Interval,
        z: crate::math::Interval,
    ) -> Vec<crate::math::Interval> {
        use crate::math::interval as iv;
        let mut ranges: Vec<crate::math::Interval> =
            vec![iv::Interval::infinity(); self.nodes.len()];
        let inf = iv::Interval::infinity();
        let resolve =
            |ranges: &[crate::math::Interval], port: &Option<GraphPort>| -> crate::math::Interval {
                match port {
                    Some(p) => ranges
                        .get(self.id_to_index.get(&p.node).copied().unwrap_or(usize::MAX))
                        .copied()
                        .unwrap_or(inf),
                    None => iv::Interval::single(0.0),
                }
            };
        for (i, node) in self.nodes.iter().enumerate() {
            let r = match &node.kind {
                NodeKind::InputX => x,
                NodeKind::InputY => y,
                NodeKind::InputZ => z,
                NodeKind::InputSdf => iv::Interval::single(0.0),
                NodeKind::Constant(v) => iv::Interval::single(*v),
                // Easy binary ops (interval arithmetic available).
                NodeKind::Add { a, b } => resolve(&ranges, a) + resolve(&ranges, b),
                NodeKind::Subtract { a, b } => resolve(&ranges, a) - resolve(&ranges, b),
                NodeKind::Multiply { a, b } => resolve(&ranges, a) * resolve(&ranges, b),
                NodeKind::Divide { a, b } => resolve(&ranges, a) / resolve(&ranges, b),
                NodeKind::Min { a, b } => {
                    iv::min_interval(resolve(&ranges, a), resolve(&ranges, b))
                }
                NodeKind::Max { a, b } => {
                    iv::max_interval(resolve(&ranges, a), resolve(&ranges, b))
                }
                // Hard / non-monotone — conservative full range.
                NodeKind::Pow { .. } => inf,
                NodeKind::Sin { a } => iv::sin(resolve(&ranges, a)),
                NodeKind::Cos { a } => iv::cos(resolve(&ranges, a)),
                NodeKind::Abs { a } => iv::abs(resolve(&ranges, a)),
                NodeKind::Sqrt { a } => iv::sqrt(resolve(&ranges, a)),
                NodeKind::Floor { a } => iv::floor(resolve(&ranges, a)),
                NodeKind::Fract { a } => resolve(&ranges, a) - iv::floor(resolve(&ranges, a)),
                NodeKind::Remap {
                    a,
                    from_start,
                    from_end,
                    to_start,
                    to_end,
                } => {
                    // A span that is zero to within epsilon gives zero.
                    if (from_end - from_start).abs() <= f32::EPSILON {
                        iv::Interval::single(0.0)
                    } else {
                        let fs = iv::Interval::single(*from_start);
                        let fe = iv::Interval::single(*from_end);
                        let ts = iv::Interval::single(*to_start);
                        let te = iv::Interval::single(*to_end);
                        iv::lerp(ts, te, (resolve(&ranges, a) - fs) / (fe - fs))
                    }
                }
                NodeKind::Distance2D { x0, y0, x1, y1, .. } => iv::get_length2(
                    resolve(&ranges, x1) - resolve(&ranges, x0),
                    resolve(&ranges, y1) - resolve(&ranges, y0),
                ),
                NodeKind::Distance3D {
                    x0,
                    y0,
                    z0,
                    x1,
                    y1,
                    z1,
                } => iv::get_length3(
                    resolve(&ranges, x1) - resolve(&ranges, x0),
                    resolve(&ranges, y1) - resolve(&ranges, y0),
                    resolve(&ranges, z1) - resolve(&ranges, z0),
                ),
                NodeKind::Normalize3D { .. } => inf,
                NodeKind::Mix { a, b, t } => iv::lerp(
                    resolve(&ranges, a),
                    resolve(&ranges, b),
                    resolve(&ranges, t),
                ),
                NodeKind::Clamp { a, min_v, max_v } => iv::clamp(
                    resolve(&ranges, a),
                    resolve(&ranges, min_v),
                    resolve(&ranges, max_v),
                ),
                // What the curve gives over the span of its input.
                NodeKind::Curve { a, curve } => {
                    let span = resolve(&ranges, a);
                    let (least, greatest) = curve.range(span.min, span.max);
                    iv::Interval::new(least, greatest)
                }
                // What the noise gives over the box, its warp and fractal
                // included (whole for 3D OpenSimplex2, which has seams).
                NodeKind::Noise2D { x, y, noise } => {
                    noise.range_2d(resolve(&ranges, x), resolve(&ranges, y))
                }
                NodeKind::Noise3D { x, y, z, noise } => noise.range_3d(
                    resolve(&ranges, x),
                    resolve(&ranges, y),
                    resolve(&ranges, z),
                ),
                // Where the warp moves the box, along the node's axis.
                NodeKind::NoiseGradient2D { x, y, axis, warp } => {
                    let moved = warp.range_2d(resolve(&ranges, x), resolve(&ranges, y));
                    match axis {
                        WarpAxis::X => moved.x,
                        WarpAxis::Y => moved.y,
                        WarpAxis::Z => iv::Interval::single(0.0),
                    }
                }
                NodeKind::NoiseGradient3D {
                    x,
                    y,
                    z,
                    axis,
                    warp,
                } => {
                    let moved = warp.range_3d(
                        resolve(&ranges, x),
                        resolve(&ranges, y),
                        resolve(&ranges, z),
                    );
                    match axis {
                        WarpAxis::X => moved.x,
                        WarpAxis::Y => moved.y,
                        WarpAxis::Z => moved.z,
                    }
                }
                NodeKind::Spot2D { x, y, radius, spot } => spot.range_2d(
                    crate::math::interval::Interval2 {
                        x: resolve(&ranges, x),
                        y: resolve(&ranges, y),
                    },
                    spot_radius_range(radius, &ranges, resolve),
                ),
                NodeKind::Spot3D {
                    x,
                    y,
                    z,
                    radius,
                    spot,
                } => spot.range_3d(
                    crate::math::interval::Interval3 {
                        x: resolve(&ranges, x),
                        y: resolve(&ranges, y),
                        z: resolve(&ranges, z),
                    },
                    spot_radius_range(radius, &ranges, resolve),
                ),
                NodeKind::SphereHeightmap { x, y, z, heightmap } => heightmap.range(
                    resolve(&ranges, x),
                    resolve(&ranges, y),
                    resolve(&ranges, z),
                ),
                NodeKind::Image2D { .. } | NodeKind::Expression { .. } => inf,
                // SDF nodes: easy ones compose from interval primitives.
                NodeKind::SdfPlane { y, height } => resolve(&ranges, y) - resolve(&ranges, height),
                NodeKind::SdfBox {
                    x,
                    y,
                    z,
                    size_x,
                    size_y,
                    size_z,
                } => crate::math::sdf::sdf_box_interval(
                    resolve(&ranges, x),
                    resolve(&ranges, y),
                    resolve(&ranges, z),
                    iv::Interval::single(*size_x),
                    iv::Interval::single(*size_y),
                    iv::Interval::single(*size_z),
                ),
                NodeKind::SdfTorus { x, y, z, r1, r2 } => crate::math::sdf::sdf_torus_interval(
                    resolve(&ranges, x),
                    resolve(&ranges, y),
                    resolve(&ranges, z),
                    iv::Interval::single(*r1),
                    iv::Interval::single(*r2),
                ),
                NodeKind::SdfSphere { x, y, z, radius } => {
                    let radius = if radius.is_some() {
                        resolve(&ranges, radius)
                    } else {
                        iv::Interval::single(1.0)
                    };
                    iv::get_length3(
                        resolve(&ranges, x),
                        resolve(&ranges, y),
                        resolve(&ranges, z),
                    ) - radius
                }
                NodeKind::SdfUnion { a, b } => {
                    iv::min_interval(resolve(&ranges, a), resolve(&ranges, b))
                }
                NodeKind::SdfSubtract { a, b } => {
                    iv::max_interval(resolve(&ranges, a), -resolve(&ranges, b))
                }
                // The blends are the hard operation less (union) or more
                // (subtract) than `s * h * (1 - h)`, a quarter of the
                // smoothness at the most. Upstream takes four corners and the
                // diagonal instead, which it marks untested; this holds always.
                NodeKind::SdfSmoothUnion { a, b, smoothness } => {
                    let (a, b) = (resolve(&ranges, a), resolve(&ranges, b));
                    if *smoothness > 1e-4 {
                        iv::Interval::new(a.min.min(b.min) - *smoothness * 0.25, a.max.max(b.max))
                    } else {
                        iv::min_interval(a, b)
                    }
                }
                NodeKind::SdfSmoothSubtract { a, b, smoothness } => {
                    let (a, b) = (resolve(&ranges, a), resolve(&ranges, b));
                    if *smoothness > 1e-4 {
                        iv::Interval::new(a.min.min(-b.max), a.max.max(-b.min) + *smoothness * 0.25)
                    } else {
                        iv::max_interval(a, -b)
                    }
                }
                NodeKind::Stepify { x, step } => {
                    iv::snapped(resolve(&ranges, x), resolve(&ranges, step))
                }
                NodeKind::Wrap { x, length } => {
                    iv::wrapf(resolve(&ranges, x), resolve(&ranges, length))
                }
                NodeKind::Select { a, b, t, threshold } => {
                    let (a, b) = (resolve(&ranges, a), resolve(&ranges, b));
                    let tested = resolve(&ranges, t);
                    if tested.min >= *threshold {
                        b
                    } else if tested.max < *threshold {
                        a
                    } else {
                        iv::Interval::union(a, b)
                    }
                }
                NodeKind::Powi { x, power } => iv::powi(resolve(&ranges, x), *power as i32),
                NodeKind::Smoothstep { x, edge0, edge1 } => {
                    iv::smoothstep(*edge0, *edge1, resolve(&ranges, x))
                }
                NodeKind::VectorComponent { x, y, z, component } => match component {
                    VectorComponent::Length => iv::get_length3(
                        resolve(&ranges, x),
                        resolve(&ranges, y),
                        resolve(&ranges, z),
                    ),
                    // A unit vector's components, when the length is not zero.
                    _ => iv::Interval::new(-1.0, 1.0),
                },
                NodeKind::ImageRepeat { x, y, filter, .. } => {
                    // What the image gives over the area the inputs reach. A
                    // bilinear sample also reads the pixel past the area.
                    let reach = |range: crate::math::Interval| {
                        if *filter == ImageFilter::Bilinear {
                            crate::math::Interval::new(range.min, range.max + 1.0)
                        } else {
                            range
                        }
                    };
                    match self.image_ranges.get(i).and_then(Option::as_deref) {
                        Some(grid) => grid
                            .range_repeat(reach(resolve(&ranges, x)), reach(resolve(&ranges, y))),
                        None => inf,
                    }
                }
                NodeKind::ExpressionInputs { .. } => inf,
                // Output passes through its input interval.
                NodeKind::OutputSdf { a }
                | NodeKind::OutputType { a }
                | NodeKind::OutputSingleTexture { a }
                | NodeKind::OutputWeight { a, .. } => resolve(&ranges, a),
            };
            ranges[i] = r;
        }
        ranges
    }

    ///
    /// Mirrors [`Graph::generate`] semantics (same per-node math + edge cases)
    /// but resolves ports by dense index, stores intermediates in a dense
    /// `Vec<Vec<f32>>`, preserves buffer capacity across slices, and — when
    /// `xz_prefix_cached` is true — skips re-evaluating the Y-independent
    /// prefix (their buffers persist from the previous slice).
    pub fn generate_slice(
        &self,
        inputs: &GraphInputs,
        slice_size: usize,
        scratch: &mut CompiledScratch,
        outputs: &mut Vec<(GraphOutput, Vec<f32>)>,
        xz_prefix_cached: bool,
    ) {
        self.run_slice(inputs, slice_size, scratch, outputs, xz_prefix_cached, None);
    }

    /// [`Self::generate_slice`](Self::generate_slice) where the voxels also
    /// carry a signed distance the graph reads: every `InputSdf` node returns
    /// it, as when the graph is a brush over existing terrain. `sdf_input`
    /// holds one value per voxel. Nothing is cached across slices, since the
    /// input varies with Y.
    pub fn generate_slice_with_sdf_input(
        &self,
        inputs: &GraphInputs,
        sdf_input: &[f32],
        slice_size: usize,
        scratch: &mut CompiledScratch,
        outputs: &mut Vec<(GraphOutput, Vec<f32>)>,
    ) {
        debug_assert_eq!(sdf_input.len(), slice_size);
        self.run_slice(inputs, slice_size, scratch, outputs, false, Some(sdf_input));
    }

    fn run_slice(
        &self,
        inputs: &GraphInputs,
        slice_size: usize,
        scratch: &mut CompiledScratch,
        outputs: &mut Vec<(GraphOutput, Vec<f32>)>,
        xz_prefix_cached: bool,
        sdf_input: Option<&[f32]>,
    ) {
        let start = if xz_prefix_cached {
            self.xz_prefix_len
        } else {
            0
        };
        if scratch.buffers.len() < self.nodes.len() {
            scratch.buffers.resize(self.nodes.len(), Vec::new());
        }
        // Clear only the inner-tail buffers; prefix is reused when cached.
        for buf in &mut scratch.buffers[start..] {
            buf.clear();
        }
        outputs.clear();
        for (i, node) in self.nodes.iter().enumerate() {
            if i < start {
                continue;
            }
            if let Some(sdf_input) = sdf_input {
                if matches!(node.kind, NodeKind::InputSdf) {
                    scratch.set(i, sdf_input.to_vec());
                    continue;
                }
            }
            self.eval_node(node, i, inputs, slice_size, scratch);
        }
        // Collect outputs from any OutputSdf node — its buffer persists in
        // scratch (across the XZ-prefix cache boundary too), so this works
        // whether or not the node was re-evaluated this slice.
        for (kind, i) in &self.outputs {
            if let Some(buf) = scratch.buffers.get(*i) {
                if !buf.is_empty() {
                    // Clone to detach from scratch (caller owns the output).
                    outputs.push((*kind, buf.clone()));
                }
            }
        }
    }

    fn eval_node(
        &self,
        node: &GraphNode,
        node_index: usize,
        inputs: &GraphInputs,
        slice_size: usize,
        scratch: &mut CompiledScratch,
    ) {
        let kind = &node.kind;
        match kind {
            NodeKind::InputX => scratch.set(node_index, inputs.x.to_vec()),
            NodeKind::InputY => scratch.set(node_index, vec![inputs.y; slice_size]),
            NodeKind::InputZ => scratch.set(node_index, inputs.z.to_vec()),
            NodeKind::InputSdf => scratch.set(node_index, vec![0.0; slice_size]),
            NodeKind::Constant(v) => scratch.set(node_index, vec![*v; slice_size]),
            NodeKind::Add { a, b } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i) + self.val(scratch, b, i))
                    .collect(),
            ),
            NodeKind::Subtract { a, b } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i) - self.val(scratch, b, i))
                    .collect(),
            ),
            NodeKind::Multiply { a, b } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i) * self.val(scratch, b, i))
                    .collect(),
            ),
            NodeKind::Divide { a, b } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        // C++ parity: exact-zero test, not epsilon.
                        let denom = self.val(scratch, b, i);
                        if denom == 0.0 {
                            0.0
                        } else {
                            self.val(scratch, a, i) / denom
                        }
                    })
                    .collect(),
            ),
            NodeKind::Min { a, b } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).min(self.val(scratch, b, i)))
                    .collect(),
            ),
            NodeKind::Max { a, b } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).max(self.val(scratch, b, i)))
                    .collect(),
            ),
            NodeKind::Pow { a, b } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).powf(self.val(scratch, b, i)))
                    .collect(),
            ),
            NodeKind::Sin { a } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).sin())
                    .collect(),
            ),
            NodeKind::Cos { a } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).cos())
                    .collect(),
            ),
            NodeKind::Abs { a } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).abs())
                    .collect(),
            ),
            NodeKind::Sqrt { a } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).max(0.0).sqrt())
                    .collect(),
            ),
            NodeKind::Floor { a } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).floor())
                    .collect(),
            ),
            NodeKind::Fract { a } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| crate::math::funcs::fract_f32(self.val(scratch, a, i)))
                    .collect(),
            ),
            NodeKind::Remap {
                a,
                from_start,
                from_end,
                to_start,
                to_end,
            } => {
                let (fs, fe, ts, te) = (*from_start, *from_end, *to_start, *to_end);
                let from_span = fe - fs;
                let to_span = te - ts;
                scratch.set(
                    node_index,
                    (0..slice_size)
                        .map(|i| {
                            // C++ parity: pure linear remap (no clamp).
                            if from_span.abs() <= f32::EPSILON {
                                0.0
                            } else {
                                let v = self.val(scratch, a, i);
                                ts + (v - fs) / from_span * to_span
                            }
                        })
                        .collect(),
                );
            }
            NodeKind::Distance2D { x0, y0, x1, y1, .. } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        let dx = self.val(scratch, x1, i) - self.val(scratch, x0, i);
                        let dy = self.val(scratch, y1, i) - self.val(scratch, y0, i);
                        (dx * dx + dy * dy).sqrt()
                    })
                    .collect(),
            ),
            NodeKind::Distance3D {
                x0,
                y0,
                z0,
                x1,
                y1,
                z1,
            } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        let dx = self.val(scratch, x1, i) - self.val(scratch, x0, i);
                        let dy = self.val(scratch, y1, i) - self.val(scratch, y0, i);
                        let dz = self.val(scratch, z1, i) - self.val(scratch, z0, i);
                        (dx * dx + dy * dy + dz * dz).sqrt()
                    })
                    .collect(),
            ),
            NodeKind::Normalize3D { x, y, z } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        let dx = self.val(scratch, x, i);
                        let dy = self.val(scratch, y, i);
                        let dz = self.val(scratch, z, i);
                        let len = (dx * dx + dy * dy + dz * dz).sqrt();
                        if len < 1e-12 {
                            0.0
                        } else {
                            dx / len
                        }
                    })
                    .collect(),
            ),
            NodeKind::Mix { a, b, t } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        let av = self.val(scratch, a, i);
                        let bv = self.val(scratch, b, i);
                        let tv = self.val(scratch, t, i);
                        crate::math::funcs::lerp_f32(av, bv, tv)
                    })
                    .collect(),
            ),
            NodeKind::Clamp { a, min_v, max_v } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        let v = self.val(scratch, a, i);
                        let lo = self.val(scratch, min_v, i);
                        let hi = self.val(scratch, max_v, i);
                        v.clamp(lo.min(hi), lo.max(hi))
                    })
                    .collect(),
            ),
            NodeKind::Curve { a, curve } => {
                let curve = curve.clone();
                scratch.set(
                    node_index,
                    (0..slice_size)
                        .map(|i| curve.sample(self.val(scratch, a, i)))
                        .collect(),
                );
            }
            NodeKind::Noise2D { x, y, noise } => {
                let noise = noise.sampler();
                scratch.set(
                    node_index,
                    (0..slice_size)
                        .map(|i| {
                            noise.get_noise_2d(self.val(scratch, x, i), self.val(scratch, y, i))
                        })
                        .collect(),
                );
            }
            NodeKind::Noise3D { x, y, z, noise } => {
                let noise = noise.sampler();
                scratch.set(
                    node_index,
                    (0..slice_size)
                        .map(|i| {
                            noise.get_noise_3d(
                                self.val(scratch, x, i),
                                self.val(scratch, y, i),
                                self.val(scratch, z, i),
                            )
                        })
                        .collect(),
                );
            }
            NodeKind::NoiseGradient2D { x, y, axis, warp } => {
                let warp = warp.build();
                scratch.set(
                    node_index,
                    (0..slice_size)
                        .map(|i| {
                            let (wx, wy) = warp
                                .domain_warp_2d(self.val(scratch, x, i), self.val(scratch, y, i));
                            match axis {
                                WarpAxis::X => wx,
                                WarpAxis::Y => wy,
                                WarpAxis::Z => 0.0,
                            }
                        })
                        .collect(),
                )
            }
            NodeKind::NoiseGradient3D {
                x,
                y,
                z,
                axis,
                warp,
            } => {
                let warp = warp.build();
                scratch.set(
                    node_index,
                    (0..slice_size)
                        .map(|i| {
                            let (wx, wy, wz) = warp.domain_warp_3d(
                                self.val(scratch, x, i),
                                self.val(scratch, y, i),
                                self.val(scratch, z, i),
                            );
                            match axis {
                                WarpAxis::X => wx,
                                WarpAxis::Y => wy,
                                WarpAxis::Z => wz,
                            }
                        })
                        .collect(),
                )
            }
            NodeKind::Spot2D { x, y, radius, spot } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        spot.noise_2d(
                            self.val(scratch, x, i),
                            self.val(scratch, y, i),
                            self.val_or(scratch, radius, i, 5.0),
                        )
                    })
                    .collect(),
            ),
            NodeKind::Spot3D {
                x,
                y,
                z,
                radius,
                spot,
            } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        spot.noise_3d(
                            self.val(scratch, x, i),
                            self.val(scratch, y, i),
                            self.val(scratch, z, i),
                            self.val_or(scratch, radius, i, 5.0),
                        )
                    })
                    .collect(),
            ),
            NodeKind::SdfPlane { y, height } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, y, i) - self.val(scratch, height, i))
                    .collect(),
            ),
            NodeKind::SdfBox {
                x,
                y,
                z,
                size_x,
                size_y,
                size_z,
            } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        crate::math::sdf::sdf_box(
                            crate::math::Vector3f::new(
                                self.val(scratch, x, i),
                                self.val(scratch, y, i),
                                self.val(scratch, z, i),
                            ),
                            crate::math::Vector3f::new(*size_x, *size_y, *size_z),
                        )
                    })
                    .collect(),
            ),
            NodeKind::SdfSphere { x, y, z, radius } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        let dx = self.val(scratch, x, i);
                        let dy = self.val(scratch, y, i);
                        let dz = self.val(scratch, z, i);
                        // An unconnected radius is 1, the node's default.
                        let r = if radius.is_some() {
                            self.val(scratch, radius, i)
                        } else {
                            1.0
                        };
                        (dx * dx + dy * dy + dz * dz).sqrt() - r
                    })
                    .collect(),
            ),
            NodeKind::SdfTorus { x, y, z, r1, r2 } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        let dx = self.val(scratch, x, i);
                        let dy = self.val(scratch, y, i);
                        let dz = self.val(scratch, z, i);
                        let qx = (dx * dx + dz * dz).sqrt() - r1;
                        let qy = dy;
                        (qx * qx + qy * qy).sqrt() - r2
                    })
                    .collect(),
            ),
            NodeKind::SdfUnion { a, b } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).min(self.val(scratch, b, i)))
                    .collect(),
            ),
            NodeKind::SdfSubtract { a, b } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| self.val(scratch, a, i).max(-self.val(scratch, b, i)))
                    .collect(),
            ),
            NodeKind::SdfSmoothUnion { a, b, smoothness } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        let av = self.val(scratch, a, i);
                        let bv = self.val(scratch, b, i);
                        let s = *smoothness;
                        if s > 1e-4 {
                            crate::math::sdf::sdf_smooth_union(av, bv, s)
                        } else {
                            crate::math::sdf::sdf_union(av, bv)
                        }
                    })
                    .collect(),
            ),
            NodeKind::SdfSmoothSubtract { a, b, smoothness } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        let av = self.val(scratch, a, i);
                        let bv = self.val(scratch, b, i);
                        let s = *smoothness;
                        if s > 1e-4 {
                            crate::math::sdf::sdf_smooth_subtract(av, bv, s)
                        } else {
                            crate::math::sdf::sdf_subtract(av, bv)
                        }
                    })
                    .collect(),
            ),
            NodeKind::Image2D { x, y, image } => {
                let image = image.clone();
                scratch.set(
                    node_index,
                    (0..slice_size)
                        .map(|i| {
                            image.sample_bilinear(self.val(scratch, x, i), self.val(scratch, y, i))
                        })
                        .collect(),
                );
            }
            NodeKind::Expression { x, y, z, expr } => {
                let xs: Vec<f32> = (0..slice_size).map(|i| self.val(scratch, x, i)).collect();
                let ys: Vec<f32> = (0..slice_size).map(|i| self.val(scratch, y, i)).collect();
                let zs: Vec<f32> = (0..slice_size).map(|i| self.val(scratch, z, i)).collect();
                scratch.set(node_index, expr.evaluate_slice(&[&xs, &ys, &zs]));
            }
            NodeKind::Stepify { x, step } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        crate::math::funcs::snappedf(
                            self.val(scratch, x, i),
                            self.val(scratch, step, i),
                        )
                    })
                    .collect(),
            ),
            NodeKind::Wrap { x, length } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        crate::math::funcs::wrapf_f32(
                            self.val(scratch, x, i),
                            self.val(scratch, length, i),
                        )
                    })
                    .collect(),
            ),
            NodeKind::Select { a, b, t, threshold } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        if self.val(scratch, t, i) < *threshold {
                            self.val(scratch, a, i)
                        } else {
                            self.val(scratch, b, i)
                        }
                    })
                    .collect(),
            ),
            NodeKind::Powi { x, power } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| power_of(self.val(scratch, x, i), *power))
                    .collect(),
            ),
            NodeKind::Smoothstep { x, edge0, edge1 } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        crate::math::funcs::smoothstep_f32(*edge0, *edge1, self.val(scratch, x, i))
                    })
                    .collect(),
            ),
            NodeKind::VectorComponent { x, y, z, component } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        component_of(
                            self.val(scratch, x, i),
                            self.val(scratch, y, i),
                            self.val(scratch, z, i),
                            *component,
                        )
                    })
                    .collect(),
            ),
            NodeKind::ImageRepeat {
                x,
                y,
                image,
                filter,
            } => {
                let image = image.clone();
                scratch.set(
                    node_index,
                    (0..slice_size)
                        .map(|i| {
                            sample_image(
                                &image,
                                *filter,
                                self.val(scratch, x, i),
                                self.val(scratch, y, i),
                            )
                        })
                        .collect(),
                );
            }
            NodeKind::SphereHeightmap { x, y, z, heightmap } => scratch.set(
                node_index,
                (0..slice_size)
                    .map(|i| {
                        heightmap.sdf(
                            self.val(scratch, x, i),
                            self.val(scratch, y, i),
                            self.val(scratch, z, i),
                        )
                    })
                    .collect(),
            ),
            NodeKind::ExpressionInputs { inputs, expr } => {
                let slices: Vec<Vec<f32>> = inputs
                    .iter()
                    .map(|port| {
                        (0..slice_size)
                            .map(|i| self.val(scratch, port, i))
                            .collect()
                    })
                    .collect();
                let refs: Vec<&[f32]> = slices.iter().map(|s| s.as_slice()).collect();
                scratch.set(node_index, expr.evaluate_slice(&refs));
            }
            NodeKind::OutputSdf { a }
            | NodeKind::OutputType { a }
            | NodeKind::OutputSingleTexture { a }
            | NodeKind::OutputWeight { a, .. } => {
                let data: Vec<f32> = (0..slice_size).map(|i| self.val(scratch, a, i)).collect();
                scratch.set(node_index, data);
            }
        }
    }

    /// Read an input port value at element `idx` from the dense scratch.
    /// Unconnected ports return 0.0 (matching `Graph::generate`'s `value_at`).
    #[inline]
    /// [`Self::val`] where a port nothing is connected to reads `default`.
    fn val_or(
        &self,
        scratch: &CompiledScratch,
        port: &Option<GraphPort>,
        idx: usize,
        default: f32,
    ) -> f32 {
        if port.is_some() {
            self.val(scratch, port, idx)
        } else {
            default
        }
    }

    fn val(&self, scratch: &CompiledScratch, port: &Option<GraphPort>, idx: usize) -> f32 {
        match port {
            Some(p) if p.output == 0 => self
                .id_to_index
                .get(&p.node)
                .copied()
                .and_then(|i| scratch.buffers.get(i).and_then(|b| b.get(idx)))
                .copied()
                .unwrap_or(0.0),
            // GRAPH-2: multi-output (Normalize3D ny/nz/len) not yet supported
            // in the compiled path — falls back to 0.0. Full support requires
            // extending CompiledScratch to hold extra buffers per node.
            _ => 0.0,
        }
    }
}

/// Dense scratch buffers for [`CompiledGraph::generate_slice`] (audit §9.6-C1).
///
/// Replaces [`GraphScratch`] (a `HashMap<GraphNodeId, Vec<f32>>`) with a
/// `Vec<Vec<f32>>` indexed by dense topological position. The buffers persist
/// across slices (only length is cleared, not capacity), so allocation
/// amortises — unlike `GraphScratch::clear`, which drops every buffer.
#[derive(Debug, Default)]
pub struct CompiledScratch {
    buffers: Vec<Vec<f32>>,
}

impl CompiledScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Store a node's output at its dense index (grows the vector if needed).
    fn set(&mut self, index: usize, data: Vec<f32>) {
        if index >= self.buffers.len() {
            self.buffers.resize(index + 1, Vec::new());
        }
        self.buffers[index] = data;
    }
}

/// Per-thread execution scratch. Stores the f32 slice produced for every
/// node id during a single `generate` call. Reused across calls to avoid
/// reallocation; cleared at the start of each call.
#[derive(Debug, Default)]
pub struct GraphScratch {
    buffers: std::collections::HashMap<GraphNodeId, Vec<f32>>,
}

impl GraphScratch {
    pub fn new() -> Self {
        Self::default()
    }

    fn clear(&mut self) {
        self.buffers.clear();
    }

    fn put(&mut self, id: GraphNodeId, data: Vec<f32>) {
        self.buffers.insert(id, data);
    }

    /// Returns the f32 slice produced by `id`, or `None` if the node hasn't
    /// been evaluated yet. Used internally by the binop/monop helpers.
    fn get(&self, id: GraphNodeId) -> Option<&[f32]> {
        self.buffers.get(&id).map(Vec::as_slice)
    }
}

/// Inputs bound by the caller for one `generate` invocation. `x` and `z`
/// carry per-voxel coordinates for the slice; `y` is the constant slice Y.
#[derive(Debug, Clone, Copy)]
pub struct GraphInputs<'a> {
    pub x: &'a [f32],
    pub y: f32,
    pub z: &'a [f32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopoError {
    Cycle,
    DanglingPort(GraphNodeId),
}

fn binop(
    scratch: &GraphScratch,
    a: &Option<GraphPort>,
    b: &Option<GraphPort>,
    slice_size: usize,
    f: impl Fn(f32, f32) -> f32,
) -> Vec<f32> {
    (0..slice_size)
        .map(|i| f(value_at(scratch, a, i, 0.0), value_at(scratch, b, i, 0.0)))
        .collect()
}

/// `x` to a positive integer power, by multiplication: `1` when it is `0`.
fn power_of(x: f32, power: u32) -> f32 {
    crate::math::funcs::powi_multiplied(x, power)
}

/// One component of the normalized `(x, y, z)`, or the length: `0.0` for the
/// components where that length is zero.
fn component_of(x: f32, y: f32, z: f32, component: VectorComponent) -> f32 {
    let length = (x * x + y * y + z * z).sqrt();
    match component {
        VectorComponent::Length => length,
        VectorComponent::X => {
            if length > 0.0 {
                x / length
            } else {
                0.0
            }
        }
        VectorComponent::Y => {
            if length > 0.0 {
                y / length
            } else {
                0.0
            }
        }
        VectorComponent::Z => {
            if length > 0.0 {
                z / length
            } else {
                0.0
            }
        }
    }
}

fn sample_image(
    image: &crate::generators::graph::image::Image2D,
    filter: ImageFilter,
    x: f32,
    y: f32,
) -> f32 {
    match filter {
        ImageFilter::Nearest => image.sample_repeat_nearest(x, y),
        ImageFilter::Bilinear => image.sample_repeat_bilinear(x, y),
    }
}

fn monop(
    scratch: &GraphScratch,
    a: &Option<GraphPort>,
    slice_size: usize,
    f: impl Fn(f32) -> f32,
) -> Vec<f32> {
    (0..slice_size)
        .map(|i| f(value_at(scratch, a, i, 0.0)))
        .collect()
}

fn ternary(
    scratch: &GraphScratch,
    a: &Option<GraphPort>,
    b: &Option<GraphPort>,
    c: &Option<GraphPort>,
    slice_size: usize,
    f: impl Fn(f32, f32, f32) -> f32,
) -> Vec<f32> {
    (0..slice_size)
        .map(|i| {
            f(
                value_at(scratch, a, i, 0.0),
                value_at(scratch, b, i, 0.0),
                value_at(scratch, c, i, 0.0),
            )
        })
        .collect()
}

fn value_at(
    scratch: &GraphScratch,
    port: &Option<GraphPort>,
    index: usize,
    default_value: f32,
) -> f32 {
    port.as_ref()
        .and_then(|p| {
            // GRAPH-2: multi-output nodes (Normalize3D) store extra outputs
            // under synthetic keys (node_id + output_index << 24).
            let key = if p.output == 0 {
                p.node
            } else {
                GraphNodeId::wrapping_add(p.node, (p.output as u32) << 24)
            };
            scratch.get(key)
        })
        .and_then(|values| values.get(index))
        .copied()
        .unwrap_or(default_value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x_inputs(slice_size: usize) -> Vec<f32> {
        (0..slice_size).map(|i| i as f32).collect()
    }

    // ---- C1: CompiledGraph tests (audit §9.6-C1) ----

    #[test]
    fn expression_and_image2d_nodes_evaluate() {
        use crate::generators::graph::expression_node::ExpressionNode;
        use crate::generators::graph::image::Image2D;

        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let expr = ExpressionNode::new("x * 2", &[("x", 0), ("y", 1), ("z", 2)]).unwrap();
        let e = g.push(NodeKind::Expression {
            x: Some(GraphPort::new(x)),
            y: None,
            z: None,
            expr: std::sync::Arc::new(expr),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(e)),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile expression");
        let xs = [3.0f32];
        let zs = [0.0f32];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &zs,
        };
        let mut scratch = CompiledScratch::new();
        let mut out = Vec::new();
        compiled.generate_slice(&inputs, 1, &mut scratch, &mut out, false);
        let sdf = out
            .into_iter()
            .find(|(k, _)| *k == GraphOutput::Sdf)
            .and_then(|(_, v)| v.into_iter().next())
            .unwrap();
        assert!((sdf - 6.0).abs() < 1e-5, "expression x*2 at x=3, got {sdf}");

        let mut g2 = Graph::new();
        let ix = g2.push(NodeKind::InputX);
        let iy = g2.push(NodeKind::InputY);
        let img = Image2D::from_data(2, 2, vec![0.0, 1.0, 2.0, 3.0]);
        let sample = g2.push(NodeKind::Image2D {
            x: Some(GraphPort::new(ix)),
            y: Some(GraphPort::new(iy)),
            image: std::sync::Arc::new(img),
        });
        g2.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(sample)),
        });
        assert!(CompiledGraph::compile(&g2).is_ok());
    }

    #[test]
    fn graph_to_json_round_trips_through_from_spec() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let c = graph.push(NodeKind::Constant(2.5));
        graph.push(NodeKind::Add {
            a: Some(GraphPort::new(x)),
            b: Some(GraphPort::new(c)),
        });
        let json = graph_to_json(&graph);
        assert!(json.contains("\"kind\":\"InputX\""));
        assert!(json.contains("\"kind\":\"Constant\""));
        assert!(json.contains("\"value\":2.5"));
        assert!(json.contains("\"kind\":\"Add\""));
    }

    #[test]
    fn node_kind_from_spec_builds_documented_kinds() {
        assert!(matches!(
            node_kind_from_spec("InputX", -1, -1, -1, -1, 0.0, 0.0),
            Some(NodeKind::InputX)
        ));
        assert!(matches!(
            node_kind_from_spec("Constant", -1, -1, -1, -1, 4.5, 0.0),
            Some(NodeKind::Constant(v)) if v == 4.5
        ));
        assert!(matches!(
            node_kind_from_spec("SdfSphere", 0, 1, 2, 3, 0.0, 0.0),
            Some(NodeKind::SdfSphere { .. })
        ));
        assert!(matches!(
            node_kind_from_spec("OutputSdf", 4, -1, -1, -1, 0.0, 0.0),
            Some(NodeKind::OutputSdf { .. })
        ));
        assert!(node_kind_from_spec("NotANode", -1, -1, -1, -1, 0.0, 0.0).is_none());
    }

    #[test]
    fn compiled_graph_topological_order_matches_lazy() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let c = g.push(NodeKind::Constant(3.0));
        let mul = g.push(NodeKind::Multiply {
            a: Some(GraphPort { node: x, output: 0 }),
            b: Some(GraphPort { node: c, output: 0 }),
        });
        let _out = g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: mul,
                output: 0,
            }),
        });
        let lazy = g.topological_order().expect("lazy topo");
        let compiled = CompiledGraph::compile(&g).expect("compile");
        assert_eq!(
            compiled.nodes().iter().map(|n| n.id).collect::<Vec<_>>(),
            lazy
        );
    }

    #[test]
    fn compiled_graph_classifies_xz_only_prefix() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let z = g.push(NodeKind::InputZ);
        let mul = g.push(NodeKind::Multiply {
            a: Some(GraphPort { node: x, output: 0 }),
            b: Some(GraphPort { node: z, output: 0 }),
        });
        let _out = g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: mul,
                output: 0,
            }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        // Pure-XZ graph: every node is Y-independent.
        assert_eq!(compiled.xz_prefix_len(), 4);
    }

    #[test]
    fn compiled_graph_xz_prefix_excludes_y_dependent_nodes() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let y = g.push(NodeKind::InputY);
        let add = g.push(NodeKind::Add {
            a: Some(GraphPort { node: x, output: 0 }),
            b: Some(GraphPort { node: y, output: 0 }),
        });
        let _out = g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: add,
                output: 0,
            }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        // InputX is outer; InputY, Add, OutputSdf are inner.
        assert_eq!(compiled.xz_prefix_len(), 1);
    }

    #[test]
    fn compiled_graph_xz_prefix_is_one_for_constant_plus_y() {
        let mut g = Graph::new();
        let c = g.push(NodeKind::Constant(2.0));
        let y = g.push(NodeKind::InputY);
        let add = g.push(NodeKind::Add {
            a: Some(GraphPort { node: c, output: 0 }),
            b: Some(GraphPort { node: y, output: 0 }),
        });
        let _out = g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: add,
                output: 0,
            }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        // Constant is XZ-only; Add depends on InputY → inner.
        assert_eq!(compiled.xz_prefix_len(), 1);
    }

    #[test]
    fn compiled_graph_id_to_index_resolves_dense() {
        let mut g = Graph::new();
        g.add_node(GraphNode {
            id: 100,
            kind: NodeKind::InputX,
        });
        g.add_node(GraphNode {
            id: 200,
            kind: NodeKind::InputZ,
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        assert_eq!(compiled.index_of(100), Some(0));
        assert_eq!(compiled.index_of(200), Some(1));
        assert_eq!(compiled.index_of(999), None);
    }

    #[test]
    fn compiled_graph_cycle_returns_error() {
        let mut g = Graph::new();
        let a = g.push(NodeKind::Add { a: None, b: None });
        g.add_node(GraphNode {
            id: 2,
            kind: NodeKind::Add {
                a: Some(GraphPort { node: a, output: 0 }),
                b: Some(GraphPort { node: 2, output: 0 }),
            },
        });
        assert!(CompiledGraph::compile(&g).is_err());
    }

    // ---- C1 step 2: generate_slice + dense scratch parity tests ----

    /// Run both lazy `Graph::generate` and compiled `generate_slice` over the
    /// same single-slice inputs; return both SDF outputs for comparison.
    fn lazy_and_compiled_sdf(
        graph: &Graph,
        inputs: &GraphInputs,
        slice_size: usize,
    ) -> (Option<Vec<f32>>, Option<Vec<f32>>) {
        let mut lazy_scratch = GraphScratch::new();
        let mut lazy_out = Vec::new();
        let _ = graph.generate(inputs, slice_size, &mut lazy_scratch, &mut lazy_out);
        let lazy_sdf = lazy_out
            .into_iter()
            .find(|(k, _)| *k == GraphOutput::Sdf)
            .map(|(_, v)| v);
        let compiled = CompiledGraph::compile(graph).expect("compile");
        let mut cscratch = CompiledScratch::new();
        let mut cout = Vec::new();
        compiled.generate_slice(inputs, slice_size, &mut cscratch, &mut cout, false);
        let compiled_sdf = cout
            .into_iter()
            .find(|(k, _)| *k == GraphOutput::Sdf)
            .map(|(_, v)| v);
        (lazy_sdf, compiled_sdf)
    }

    #[test]
    fn compiled_generate_matches_lazy_for_multiply() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let c = g.push(NodeKind::Constant(3.0));
        let mul = g.push(NodeKind::Multiply {
            a: Some(GraphPort { node: x, output: 0 }),
            b: Some(GraphPort { node: c, output: 0 }),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: mul,
                output: 0,
            }),
        });
        let xs = x_inputs(4);
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let (lazy, compiled) = lazy_and_compiled_sdf(&g, &inputs, 4);
        assert_eq!(lazy.as_deref(), compiled.as_deref());
        assert_eq!(compiled.as_deref(), Some(&[0.0f32, 3.0, 6.0, 9.0][..]));
    }

    #[test]
    fn compiled_generate_matches_lazy_for_sin() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let sin = g.push(NodeKind::Sin {
            a: Some(GraphPort { node: x, output: 0 }),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: sin,
                output: 0,
            }),
        });
        let xs = x_inputs(3);
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let (lazy, compiled) = lazy_and_compiled_sdf(&g, &inputs, 3);
        assert_eq!(lazy.as_deref(), compiled.as_deref());
    }

    #[test]
    fn compiled_generate_matches_lazy_for_sdf_sphere_with_y() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let y = g.push(NodeKind::InputY);
        let z = g.push(NodeKind::InputZ);
        let r = g.push(NodeKind::Constant(2.0));
        let sph = g.push(NodeKind::SdfSphere {
            x: Some(GraphPort { node: x, output: 0 }),
            y: Some(GraphPort { node: y, output: 0 }),
            z: Some(GraphPort { node: z, output: 0 }),
            radius: Some(GraphPort { node: r, output: 0 }),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: sph,
                output: 0,
            }),
        });
        let xs = [1.0f32, 0.0, 0.0];
        let zs = [0.0f32, 0.0, 0.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &zs,
        };
        let (lazy, compiled) = lazy_and_compiled_sdf(&g, &inputs, 3);
        assert_eq!(lazy.as_deref(), compiled.as_deref());
    }

    #[test]
    fn compiled_generate_divide_by_zero_outputs_zero() {
        let mut g = Graph::new();
        let a = g.push(NodeKind::Constant(4.0));
        let b = g.push(NodeKind::Constant(0.0));
        let div = g.push(NodeKind::Divide {
            a: Some(GraphPort { node: a, output: 0 }),
            b: Some(GraphPort { node: b, output: 0 }),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: div,
                output: 0,
            }),
        });
        let xs = x_inputs(2);
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let (_, compiled) = lazy_and_compiled_sdf(&g, &inputs, 2);
        assert_eq!(compiled.as_deref(), Some(&[0.0f32, 0.0][..]));
    }

    #[test]
    fn compiled_generate_sqrt_clamps_negative_to_zero() {
        let mut g = Graph::new();
        let a = g.push(NodeKind::Constant(-4.0));
        let sq = g.push(NodeKind::Sqrt {
            a: Some(GraphPort { node: a, output: 0 }),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: sq,
                output: 0,
            }),
        });
        let xs = x_inputs(2);
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let (_, compiled) = lazy_and_compiled_sdf(&g, &inputs, 2);
        assert_eq!(compiled.as_deref(), Some(&[0.0f32, 0.0][..]));
    }

    #[test]
    fn compiled_generate_xz_prefix_cached_matches_full_eval() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let z = g.push(NodeKind::InputZ);
        let mul = g.push(NodeKind::Multiply {
            a: Some(GraphPort { node: x, output: 0 }),
            b: Some(GraphPort { node: z, output: 0 }),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: mul,
                output: 0,
            }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        assert_eq!(compiled.xz_prefix_len(), 4, "pure-XZ graph");
        let xs = x_inputs(4);
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = CompiledScratch::new();
        let mut out_full = Vec::new();
        compiled.generate_slice(&inputs, 4, &mut scratch, &mut out_full, false);
        let sdf_full = out_full
            .iter()
            .find(|(k, _)| *k == GraphOutput::Sdf)
            .map(|(_, v)| v.clone());
        let mut out_cached = Vec::new();
        compiled.generate_slice(&inputs, 4, &mut scratch, &mut out_cached, true);
        let sdf_cached = out_cached
            .iter()
            .find(|(k, _)| *k == GraphOutput::Sdf)
            .map(|(_, v)| v.clone());
        assert_eq!(sdf_full.as_deref(), sdf_cached.as_deref());
        assert_eq!(sdf_cached.as_deref(), Some(&[0.0f32, 1.0, 4.0, 9.0][..]));
    }

    #[test]
    fn compiled_scratch_preserves_capacity_across_slices() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort { node: x, output: 0 }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        let xs = x_inputs(8);
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = CompiledScratch::new();
        let mut out = Vec::new();
        compiled.generate_slice(&inputs, 8, &mut scratch, &mut out, false);
        let cap_after_first = scratch.buffers[0].capacity();
        assert!(cap_after_first >= 8);
        compiled.generate_slice(&inputs, 8, &mut scratch, &mut out, false);
        assert!(scratch.buffers[0].capacity() >= cap_after_first);
    }

    // ---- C3: analyze_range tests (audit §9.6-C3) ----

    use crate::math::Interval;

    #[test]
    fn analyze_range_constant_graph_returns_constant_interval() {
        // Constant(2.0) → OutputSdf. Range = [2, 2], straddles zero? No (min>0 → air).
        let mut g = Graph::new();
        let c = g.push(NodeKind::Constant(2.0));
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort { node: c, output: 0 }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        let r = compiled.analyze_range(
            Interval::infinity(),
            Interval::infinity(),
            Interval::infinity(),
        );
        assert!(r.is_single_value());
        assert_eq!(r.min, 2.0);
        assert!(r.min > 0.0, "constant 2.0 → fully air");
    }

    #[test]
    fn analyze_range_sdf_plane_far_above_is_solid() {
        // SdfPlane(y, height=5): SDF = y - 5. If y range is [0,1], SDF = [-5,-4] → solid.
        let mut g = Graph::new();
        let y = g.push(NodeKind::InputY);
        let h = g.push(NodeKind::Constant(5.0));
        let plane = g.push(NodeKind::SdfPlane {
            y: Some(GraphPort { node: y, output: 0 }),
            height: Some(GraphPort { node: h, output: 0 }),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: plane,
                output: 0,
            }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        let r = compiled.analyze_range(
            Interval::infinity(),
            Interval::new(0.0, 1.0),
            Interval::infinity(),
        );
        assert!(
            r.max < 0.0,
            "y-[0,1] h=5 → SDF [-5,-4] → fully solid; got {r:?}"
        );
    }

    #[test]
    fn analyze_range_sdf_plane_straddling_zero_needs_per_voxel_eval() {
        // SdfPlane(y, height=5): SDF = y - 5. If y range is [3,7], SDF = [-2,2] → straddles zero.
        let mut g = Graph::new();
        let y = g.push(NodeKind::InputY);
        let h = g.push(NodeKind::Constant(5.0));
        let plane = g.push(NodeKind::SdfPlane {
            y: Some(GraphPort { node: y, output: 0 }),
            height: Some(GraphPort { node: h, output: 0 }),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: plane,
                output: 0,
            }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        let r = compiled.analyze_range(
            Interval::infinity(),
            Interval::new(3.0, 7.0),
            Interval::infinity(),
        );
        assert!(
            r.min < 0.0 && r.max > 0.0,
            "y-[3,7] h=5 → SDF [-2,2] → straddles; got {r:?}"
        );
    }

    #[test]
    fn analyze_range_noise_node_falls_back_to_infinity() {
        // The whole range for a noise that gets none: 3D OpenSimplex2 has
        // seams, so its range is never narrower. The graph must NOT be culled.
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let y = g.push(NodeKind::InputY);
        let z = g.push(NodeKind::InputZ);
        let noise = g.push(NodeKind::Noise3D {
            x: Some(GraphPort { node: x, output: 0 }),
            y: Some(GraphPort { node: y, output: 0 }),
            z: Some(GraphPort { node: z, output: 0 }),
            noise: crate::generators::simple::NoiseConfig::default(),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: noise,
                output: 0,
            }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        let r = compiled.analyze_range(
            Interval::new(0.0, 1.0),
            Interval::new(2.0, 3.0),
            Interval::new(4.0, 5.0),
        );
        assert_eq!(
            r,
            Interval::new(-1.0, 1.0),
            "3D OpenSimplex2 has no slope: {r:?}"
        );
    }

    /// What a noise node says over a box holds every value it gives in the
    /// box, in 2D and in 3D, for each kind of noise.
    #[test]
    fn analyze_range_noise_node_holds_what_it_gives() {
        use fastnoise_lite::{FractalType, NoiseType};
        let kinds = [
            NoiseType::OpenSimplex2,
            NoiseType::OpenSimplex2S,
            NoiseType::Cellular,
            NoiseType::Perlin,
            NoiseType::ValueCubic,
            NoiseType::Value,
        ];
        let mut checked_narrow = false;
        for kind in kinds {
            for three_d in [false, true] {
                let config = crate::generators::simple::NoiseConfig {
                    seed: Some(77),
                    frequency: Some(0.02),
                    noise_type: Some(kind),
                    fractal_type: Some(FractalType::FBm),
                    fractal_octaves: Some(3),
                    ..Default::default()
                };
                let mut g = Graph::new();
                let x = g.push(NodeKind::InputX);
                let y = g.push(NodeKind::InputY);
                let noise = if three_d {
                    let z = g.push(NodeKind::InputZ);
                    g.push(NodeKind::Noise3D {
                        x: Some(GraphPort { node: x, output: 0 }),
                        y: Some(GraphPort { node: y, output: 0 }),
                        z: Some(GraphPort { node: z, output: 0 }),
                        noise: config.clone(),
                    })
                } else {
                    g.push(NodeKind::Noise2D {
                        x: Some(GraphPort { node: x, output: 0 }),
                        y: Some(GraphPort { node: y, output: 0 }),
                        noise: config.clone(),
                    })
                };
                g.push(NodeKind::OutputSdf {
                    a: Some(GraphPort {
                        node: noise,
                        output: 0,
                    }),
                });
                let compiled = CompiledGraph::compile(&g).expect("compile");
                let sampler = config.sampler();
                for index in 0..24 {
                    let (ox, oy, oz) = (
                        index as f32 * 137.9 - 1600.0,
                        index as f32 * 71.3 - 800.0,
                        index as f32 * 243.7 - 2700.0,
                    );
                    let size = 4.0 + (index % 5) as f32 * 9.0;
                    let (bx, by, bz) = (
                        Interval::new(ox, ox + size),
                        Interval::new(oy, oy + size * 0.75),
                        Interval::new(oz, oz + size * 0.5),
                    );
                    let r = compiled.analyze_range(bx, by, bz);
                    for i in 0..5 {
                        for j in 0..5 {
                            for k in 0..5 {
                                let (px, py, pz) = (
                                    bx.min + bx.length() * i as f32 / 4.0,
                                    by.min + by.length() * j as f32 / 4.0,
                                    bz.min + bz.length() * k as f32 / 4.0,
                                );
                                let value = if three_d {
                                    sampler.get_noise_3d(px, py, pz)
                                } else {
                                    sampler.get_noise_2d(px, py)
                                };
                                assert!(
                                    r.contains_value(value),
                                    "{kind:?} 3D={three_d} at ({px}, {py}, {pz}): {value} outside {r:?}"
                                );
                            }
                        }
                    }
                    if r.length() < 1.5 {
                        checked_narrow = true;
                    }
                }
            }
        }
        assert!(checked_narrow, "no noise ever got a narrow range");
    }

    #[test]
    fn analyze_range_noise2d_node_gives_a_range() {
        // A noise node over a box gets what the noise gives there, not a
        // fallback: every value in the box lies in the range, and for a block
        // of terrain at a low frequency it is narrower than the whole range.
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let y = g.push(NodeKind::InputY);
        let _noise = g.push(NodeKind::Noise2D {
            x: Some(GraphPort { node: x, output: 0 }),
            y: Some(GraphPort { node: y, output: 0 }),
            noise: crate::generators::simple::NoiseConfig {
                frequency: Some(0.004),
                ..Default::default()
            },
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: _noise,
                output: 0,
            }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        let config = crate::generators::simple::NoiseConfig {
            frequency: Some(0.004),
            ..Default::default()
        };
        let sampler = config.sampler();
        for index in 0..40 {
            let (ox, oy) = (index as f32 * 311.7, index as f32 * 97.3 - 2000.0);
            let (bx, by) = (Interval::new(ox, ox + 32.0), Interval::new(oy, oy + 32.0));
            let r = compiled.analyze_range(bx, by, Interval::infinity());
            assert!(r.length() < 1.8, "narrower than the whole range: {r:?}");
            for i in 0..5 {
                for j in 0..5 {
                    let (px, py) = (
                        bx.min + bx.length() * i as f32 / 4.0,
                        by.min + by.length() * j as f32 / 4.0,
                    );
                    let value = sampler.get_noise_2d(px, py);
                    assert!(
                        r.contains_value(value),
                        "at ({px}, {py}): {value} outside {r:?}"
                    );
                }
            }
        }
        // A box without an end is the whole range, not a narrower one.
        let endless = compiled.analyze_range(
            Interval::infinity(),
            Interval::single(3.0),
            Interval::infinity(),
        );
        assert_eq!(endless, Interval::new(-1.0, 1.0));
    }

    #[test]
    fn analyze_range_add_of_two_constants() {
        // Constant(3) + Constant(4) = [7,7] → air.
        let mut g = Graph::new();
        let a = g.push(NodeKind::Constant(3.0));
        let b = g.push(NodeKind::Constant(4.0));
        let add = g.push(NodeKind::Add {
            a: Some(GraphPort { node: a, output: 0 }),
            b: Some(GraphPort { node: b, output: 0 }),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort {
                node: add,
                output: 0,
            }),
        });
        let compiled = CompiledGraph::compile(&g).expect("compile");
        let r = compiled.analyze_range(
            Interval::infinity(),
            Interval::infinity(),
            Interval::infinity(),
        );
        assert!(r.is_single_value());
        assert_eq!(r.min, 7.0);
    }

    fn smooth_subtract_graph(a: f32, b: f32, smoothness: f32) -> (f32, f32) {
        let mut graph = Graph::new();
        let a = graph.push(NodeKind::Constant(a));
        let b = graph.push(NodeKind::Constant(b));
        let subtract = graph.push(NodeKind::SdfSmoothSubtract {
            a: Some(GraphPort::new(a)),
            b: Some(GraphPort::new(b)),
            smoothness,
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(subtract)),
        });

        let coordinates = vec![0.0];
        let inputs = GraphInputs {
            x: &coordinates,
            y: 0.0,
            z: &coordinates,
        };
        let (lazy, compiled) = lazy_and_compiled_sdf(&graph, &inputs, 1);
        (
            lazy.expect("lazy SDF output")[0],
            compiled.expect("compiled SDF output")[0],
        )
    }

    #[test]
    fn smooth_subtract_node_matches_cpp_operand_order() {
        let (lazy, compiled) = smooth_subtract_graph(-0.2, 0.4, 1.0);
        assert!((lazy - -0.04).abs() < 1e-5);
        assert!((compiled - -0.04).abs() < 1e-5);
    }

    #[test]
    fn smooth_subtract_node_uses_hard_subtract_at_zero_smoothness() {
        let expected = crate::math::sdf::sdf_subtract(-0.2, 0.4);
        let (lazy, compiled) = smooth_subtract_graph(-0.2, 0.4, 0.0);
        assert!((lazy - expected).abs() < 1e-5);
        assert!((compiled - expected).abs() < 1e-5);
    }

    #[test]
    fn topological_order_places_outputs_last() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let c = graph.push(NodeKind::Constant(2.0));
        let mul = graph.push(NodeKind::Multiply {
            a: Some(GraphPort::new(x)),
            b: Some(GraphPort::new(c)),
        });
        let out = graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(mul)),
        });

        let order = graph.topological_order().unwrap();
        assert_eq!(order.last(), Some(&out));
        // The two producers come before the multiply.
        let pos_mul = order.iter().position(|i| *i == mul).unwrap();
        let pos_x = order.iter().position(|i| *i == x).unwrap();
        let pos_c = order.iter().position(|i| *i == c).unwrap();
        assert!(pos_x < pos_mul);
        assert!(pos_c < pos_mul);
    }

    #[test]
    fn multiply_input_x_by_constant_evaluates_correctly() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let c = graph.push(NodeKind::Constant(3.0));
        let mul = graph.push(NodeKind::Multiply {
            a: Some(GraphPort::new(x)),
            b: Some(GraphPort::new(c)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(mul)),
        });

        let slice = 4;
        let xs = x_inputs(slice);
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, slice, &mut scratch, &mut outputs)
            .unwrap();

        assert_eq!(outputs.len(), 1);
        let (out_kind, data) = &outputs[0];
        assert_eq!(*out_kind, GraphOutput::Sdf);
        assert_eq!(data, &vec![0.0, 3.0, 6.0, 9.0]);
    }

    #[test]
    fn sin_of_input_x_evaluates_correctly() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let sin = graph.push(NodeKind::Sin {
            a: Some(GraphPort::new(x)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(sin)),
        });

        let slice = 3;
        let xs = x_inputs(slice);
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, slice, &mut scratch, &mut outputs)
            .unwrap();

        let (_, data) = &outputs[0];
        for (i, v) in data.iter().enumerate() {
            assert!((v - (i as f32).sin()).abs() < 1e-5, "sin mismatch at {i}");
        }
    }

    #[test]
    fn remap_matches_cpp_pure_linear_no_clamp() {
        // GRAPH-2 parity: C++ remap is pure linear (a*x + b), no clamp.
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let remap = graph.push(NodeKind::Remap {
            a: Some(GraphPort::new(x)),
            from_start: 0.0,
            from_end: 2.0,
            to_start: 10.0,
            to_end: 20.0,
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(remap)),
        });

        // 0 -> 10, 1 -> 15, 2 -> 20, 5 -> 35 (extrapolation, no clamp).
        let xs = vec![0.0, 1.0, 2.0, 5.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 4, &mut scratch, &mut outputs)
            .unwrap();

        let (_, data) = &outputs[0];
        assert!((data[0] - 10.0).abs() < 1e-5);
        assert!((data[1] - 15.0).abs() < 1e-5);
        assert!((data[2] - 20.0).abs() < 1e-5);
        assert!(
            (data[3] - 35.0).abs() < 1e-5,
            "extrapolation should NOT clamp: {}",
            data[3]
        );
    }

    #[test]
    fn cycle_in_the_graph_returns_an_error() {
        let mut graph = Graph::new();
        // Two nodes feeding each other. The GraphPort indirection doesn't
        // require the producer to exist, so we can construct a pure cycle
        // directly via NodeKind::Add references.
        let a = graph.push(NodeKind::Add {
            a: Some(GraphPort::new(1)),
            b: None,
        });
        let _ = a;
        // Build an actual self-cycle: a -> b -> a.
        let mut cycle_graph = Graph::new();
        cycle_graph.add_node(GraphNode::new(
            1,
            NodeKind::Add {
                a: Some(GraphPort::new(2)),
                b: None,
            },
        ));
        cycle_graph.add_node(GraphNode::new(
            2,
            NodeKind::Add {
                a: Some(GraphPort::new(1)),
                b: None,
            },
        ));
        let result = cycle_graph.topological_order();
        assert_eq!(result.unwrap_err(), TopoError::Cycle);
    }

    #[test]
    fn unconnected_input_defaults_to_zero() {
        let mut graph = Graph::new();
        // Add with both inputs unconnected — equivalent to 0 + 0.
        let add = graph.push(NodeKind::Add { a: None, b: None });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(add)),
        });

        let xs = vec![0.0; 2];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 2, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert_eq!(data, &vec![0.0, 0.0]);
    }

    #[test]
    fn unconnected_inputs_default_to_zero_for_large_slices() {
        let mut graph = Graph::new();
        let add = graph.push(NodeKind::Add { a: None, b: None });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(add)),
        });

        let xs = vec![0.0; 4097];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 4097, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert_eq!(data.len(), 4097);
        assert!(data.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn node_kind_inputs_lists_consumer_ports_in_order() {
        let kind = NodeKind::Add {
            a: Some(GraphPort::new(1)),
            b: Some(GraphPort::new(2)),
        };
        let inputs = kind.inputs();
        assert_eq!(inputs.len(), 2);
        assert_eq!(inputs[0].unwrap().node, 1);
        assert_eq!(inputs[1].unwrap().node, 2);
    }

    #[test]
    fn graph_node_id_can_be_user_supplied() {
        let mut graph = Graph::new();
        graph.add_node(GraphNode::new(100, NodeKind::Constant(1.0)));
        graph.add_node(GraphNode::new(200, NodeKind::Constant(2.0)));
        assert_eq!(graph.nodes().len(), 2);
        let order = graph.topological_order().unwrap();
        assert!(order.contains(&100));
        assert!(order.contains(&200));
    }

    #[test]
    fn slice_z_coordinates_round_trip_through_input_z() {
        let mut graph = Graph::new();
        let z = graph.push(NodeKind::InputZ);
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(z)),
        });

        let zs = vec![10.0, 20.0, 30.0];
        let inputs = GraphInputs {
            x: &zs,
            y: 0.0,
            z: &zs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 3, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert_eq!(data, &zs);
    }

    #[test]
    fn sdf_sphere_at_origin_returns_radius_minus_distance() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let y = graph.push(NodeKind::InputY);
        let z = graph.push(NodeKind::InputZ);
        let r = graph.push(NodeKind::Constant(2.0));
        let sphere = graph.push(NodeKind::SdfSphere {
            x: Some(GraphPort::new(x)),
            y: Some(GraphPort::new(y)),
            z: Some(GraphPort::new(z)),
            radius: Some(GraphPort::new(r)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(sphere)),
        });

        // Voxel at (1,0,0): distance 1, radius 2, SDF = 1 - 2 = -1 (inside).
        let xs = vec![1.0];
        let zs = vec![0.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &zs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 1, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert!((data[0] - (-1.0)).abs() < 1e-5, "got {}", data[0]);
    }

    #[test]
    fn sdf_sphere_unconnected_radius_defaults_to_one() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let y = graph.push(NodeKind::InputY);
        let z = graph.push(NodeKind::InputZ);
        let sphere = graph.push(NodeKind::SdfSphere {
            x: Some(GraphPort::new(x)),
            y: Some(GraphPort::new(y)),
            z: Some(GraphPort::new(z)),
            radius: None,
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(sphere)),
        });

        let xs = vec![0.0];
        let zs = vec![0.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &zs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 1, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert!((data[0] - (-1.0)).abs() < 1e-5, "got {}", data[0]);
    }

    #[test]
    fn divide_by_zero_outputs_zero() {
        let mut graph = Graph::new();
        let a = graph.push(NodeKind::Constant(4.0));
        let b = graph.push(NodeKind::Constant(0.0));
        let div = graph.push(NodeKind::Divide {
            a: Some(GraphPort::new(a)),
            b: Some(GraphPort::new(b)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(div)),
        });

        let xs = vec![0.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 1, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert_eq!(data[0], 0.0);
    }

    #[test]
    fn sqrt_clamps_negative_inputs_to_zero() {
        let mut graph = Graph::new();
        let c = graph.push(NodeKind::Constant(-4.0));
        let sqrt = graph.push(NodeKind::Sqrt {
            a: Some(GraphPort::new(c)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(sqrt)),
        });

        let xs = vec![0.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 1, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert_eq!(data[0], 0.0);
    }

    #[test]
    fn sdf_plane_returns_y_minus_height() {
        let mut graph = Graph::new();
        let y = graph.push(NodeKind::InputY);
        let h = graph.push(NodeKind::Constant(5.0));
        let plane = graph.push(NodeKind::SdfPlane {
            y: Some(GraphPort::new(y)),
            height: Some(GraphPort::new(h)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(plane)),
        });

        let xs = vec![0.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 7.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 1, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        // 7 - 5 = 2 (above the plane).
        assert!((data[0] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn sdf_smooth_union_with_zero_smoothness_matches_hard_union() {
        let mut graph = Graph::new();
        let a = graph.push(NodeKind::Constant(-3.0));
        let b = graph.push(NodeKind::Constant(-1.0));
        let union = graph.push(NodeKind::SdfSmoothUnion {
            a: Some(GraphPort::new(a)),
            b: Some(GraphPort::new(b)),
            smoothness: 0.0,
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(union)),
        });

        let xs = vec![0.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 1, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        // min(-3, -1) = -3.
        assert!((data[0] - (-3.0)).abs() < 1e-5, "got {}", data[0]);
    }

    #[test]
    fn curve_node_samples_baked_lookup_table() {
        use crate::generators::simple::Curve;
        // Identity-ish curve with two points: 0->0, 1->10.
        let curve = std::sync::Arc::new(Curve::from_points(vec![0.0, 10.0]));
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let curve_node = graph.push(NodeKind::Curve {
            a: Some(GraphPort::new(x)),
            curve,
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(curve_node)),
        });

        let xs = vec![0.0, 0.5, 1.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 3, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert!((data[0] - 0.0).abs() < 1e-5);
        assert!((data[1] - 5.0).abs() < 1e-5);
        assert!((data[2] - 10.0).abs() < 1e-5);
    }

    #[test]
    fn noise_2d_node_returns_deterministic_output_for_same_seed() {
        use crate::generators::simple::NoiseConfig;

        let run = || -> Vec<f32> {
            let noise = NoiseConfig {
                seed: Some(42),
                frequency: Some(0.1),
                noise_type: Some(fastnoise_lite::NoiseType::Value),
                ..NoiseConfig::default()
            };
            let mut graph = Graph::new();
            let x = graph.push(NodeKind::InputX);
            let y = graph.push(NodeKind::InputY);
            let n = graph.push(NodeKind::Noise2D {
                x: Some(GraphPort::new(x)),
                y: Some(GraphPort::new(y)),
                noise,
            });
            graph.push(NodeKind::OutputSdf {
                a: Some(GraphPort::new(n)),
            });
            let xs = vec![1.0, 2.0, 3.0];
            let inputs = GraphInputs {
                x: &xs,
                y: 0.0,
                z: &xs,
            };
            let mut scratch = GraphScratch::new();
            let mut outputs = Vec::new();
            graph
                .generate(&inputs, 3, &mut scratch, &mut outputs)
                .unwrap();
            outputs[0].1.clone()
        };

        let first = run();
        let second = run();
        assert_eq!(
            first, second,
            "noise must be deterministic for the same seed"
        );
        assert!(
            first.iter().any(|v| *v != 0.0),
            "noise must produce non-zero values somewhere"
        );
    }

    #[test]
    fn clamp_node_clamps_to_input_range() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let lo = graph.push(NodeKind::Constant(2.0));
        let hi = graph.push(NodeKind::Constant(4.0));
        let clamp = graph.push(NodeKind::Clamp {
            a: Some(GraphPort::new(x)),
            min_v: Some(GraphPort::new(lo)),
            max_v: Some(GraphPort::new(hi)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(clamp)),
        });

        let xs = vec![1.0, 3.0, 5.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 3, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert!((data[0] - 2.0).abs() < 1e-5);
        assert!((data[1] - 3.0).abs() < 1e-5);
        assert!((data[2] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn clamp_node_accepts_reversed_bounds() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let lo = graph.push(NodeKind::Constant(4.0));
        let hi = graph.push(NodeKind::Constant(2.0));
        let clamp = graph.push(NodeKind::Clamp {
            a: Some(GraphPort::new(x)),
            min_v: Some(GraphPort::new(lo)),
            max_v: Some(GraphPort::new(hi)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(clamp)),
        });

        let xs = vec![1.0, 3.0, 5.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 3, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert_eq!(data, &vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn mix_node_interpolates_by_t() {
        let mut graph = Graph::new();
        let a = graph.push(NodeKind::Constant(0.0));
        let b = graph.push(NodeKind::Constant(10.0));
        let t = graph.push(NodeKind::Constant(0.25));
        let mix = graph.push(NodeKind::Mix {
            a: Some(GraphPort::new(a)),
            b: Some(GraphPort::new(b)),
            t: Some(GraphPort::new(t)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(mix)),
        });

        let xs = vec![0.0; 1];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 1, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        // mix(0, 10, 0.25) = 0*0.75 + 10*0.25 = 2.5.
        assert!((data[0] - 2.5).abs() < 1e-5);
    }

    #[test]
    fn distance_3d_node_computes_distance_between_two_points() {
        // GRAPH-2 parity: C++ Distance3D takes 6 inputs (two points).
        let mut graph = Graph::new();
        let x0 = graph.push(NodeKind::Constant(0.0));
        let y0 = graph.push(NodeKind::Constant(0.0));
        let z0 = graph.push(NodeKind::Constant(0.0));
        let x1 = graph.push(NodeKind::Constant(3.0));
        let y1 = graph.push(NodeKind::Constant(4.0));
        let z1 = graph.push(NodeKind::Constant(3.0));
        let d = graph.push(NodeKind::Distance3D {
            x0: Some(GraphPort::new(x0)),
            y0: Some(GraphPort::new(y0)),
            z0: Some(GraphPort::new(z0)),
            x1: Some(GraphPort::new(x1)),
            y1: Some(GraphPort::new(y1)),
            z1: Some(GraphPort::new(z1)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(d)),
        });

        let xs = vec![0.0];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 1, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        // Distance from (0,0,0) to (3,4,3): sqrt(9+16+9) = sqrt(34) ≈ 5.83.
        assert!((data[0] - 34.0f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn floor_and_fract_split_a_value() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let floor = graph.push(NodeKind::Floor {
            a: Some(GraphPort::new(x)),
        });
        let _fract = graph.push(NodeKind::Fract {
            a: Some(GraphPort::new(x)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(floor)),
        });

        let xs = vec![-1.5, 0.7, 2.9];
        let inputs = GraphInputs {
            x: &xs,
            y: 0.0,
            z: &xs,
        };
        let mut scratch = GraphScratch::new();
        let mut outputs = Vec::new();
        graph
            .generate(&inputs, 3, &mut scratch, &mut outputs)
            .unwrap();
        let (_, data) = &outputs[0];
        assert!((data[0] - (-2.0)).abs() < 1e-5);
        assert!((data[1] - 0.0).abs() < 1e-5);
        assert!((data[2] - 2.0).abs() < 1e-5);
    }
}

#[cfg(test)]
mod typed_kind_tests {
    use super::*;
    use crate::generators::graph::expression_node::ExpressionNode;
    use crate::generators::graph::image::Image2D;
    use crate::generators::spot_noise::SpotNoise;

    fn outputs_of(graph: &Graph, x: f32, y: f32, z: f32, legacy: bool) -> Vec<f32> {
        let xs = [x];
        let zs = [z];
        let inputs = GraphInputs { x: &xs, y, z: &zs };
        let mut out = Vec::new();
        if legacy {
            let mut scratch = GraphScratch::new();
            graph.generate(&inputs, 1, &mut scratch, &mut out).unwrap();
        } else {
            let compiled = CompiledGraph::compile(graph).unwrap();
            let mut scratch = CompiledScratch::new();
            compiled.generate_slice(&inputs, 1, &mut scratch, &mut out, false);
        }
        out.into_iter().flat_map(|(_, values)| values).collect()
    }

    /// One graph with every kind the typed function lowers to, read by both
    /// the interpreter and the compiled form.
    #[test]
    fn the_typed_kinds_read_the_same_interpreted_and_compiled() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let y = g.push(NodeKind::InputY);
        let z = g.push(NodeKind::InputZ);
        let step = g.push(NodeKind::Constant(2.0));
        let length = g.push(NodeKind::Constant(5.0));
        let stepified = g.push(NodeKind::Stepify {
            x: Some(GraphPort::new(x)),
            step: Some(GraphPort::new(step)),
        });
        let wrapped = g.push(NodeKind::Wrap {
            x: Some(GraphPort::new(x)),
            length: Some(GraphPort::new(length)),
        });
        let selected = g.push(NodeKind::Select {
            a: Some(GraphPort::new(stepified)),
            b: Some(GraphPort::new(wrapped)),
            t: Some(GraphPort::new(y)),
            threshold: 2.5,
        });
        let cubed = g.push(NodeKind::Powi {
            x: Some(GraphPort::new(selected)),
            power: 3,
        });
        let smoothed = g.push(NodeKind::Smoothstep {
            x: Some(GraphPort::new(y)),
            edge0: 1.0,
            edge1: 3.0,
        });
        let unit = g.push(NodeKind::VectorComponent {
            x: Some(GraphPort::new(x)),
            y: Some(GraphPort::new(y)),
            z: Some(GraphPort::new(z)),
            component: VectorComponent::Length,
        });
        let image = g.push(NodeKind::ImageRepeat {
            x: Some(GraphPort::new(x)),
            y: Some(GraphPort::new(z)),
            image: std::sync::Arc::new(Image2D::from_data(2, 2, vec![0.0, 1.0, 2.0, 3.0])),
            filter: ImageFilter::Bilinear,
        });
        let spot_radius = g.push(NodeKind::Constant(6.0));
        let spot2 = g.push(NodeKind::Spot2D {
            x: Some(GraphPort::new(x)),
            y: Some(GraphPort::new(z)),
            radius: Some(GraphPort::new(spot_radius)),
            spot: SpotNoise::new(1337, 8.0, 0.9).unwrap(),
        });
        let spot3 = g.push(NodeKind::Spot3D {
            x: Some(GraphPort::new(x)),
            y: Some(GraphPort::new(y)),
            z: Some(GraphPort::new(z)),
            radius: Some(GraphPort::new(spot_radius)),
            spot: SpotNoise::new(42, 10.0, 0.9).unwrap(),
        });
        let named = g.push(NodeKind::ExpressionInputs {
            inputs: vec![
                Some(GraphPort::new(cubed)),
                Some(GraphPort::new(smoothed)),
                Some(GraphPort::new(unit)),
                Some(GraphPort::new(image)),
                Some(GraphPort::new(spot2)),
                Some(GraphPort::new(spot3)),
            ],
            expr: std::sync::Arc::new(
                ExpressionNode::new(
                    "a + b + c + d + e + f",
                    &[("a", 0), ("b", 1), ("c", 2), ("d", 3), ("e", 4), ("f", 5)],
                )
                .unwrap(),
            ),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(named)),
        });
        for (x, y, z) in [(7.3, 2.0, 0.5), (-1.2, 4.0, 3.3), (0.0, 0.0, 0.0)] {
            let expected = crate::math::funcs::snappedf(x, 2.0);
            let picked = if y < 2.5 {
                expected
            } else {
                crate::math::funcs::wrapf_f32(x, 5.0)
            };
            let expected = picked * picked * picked
                + crate::math::funcs::smoothstep_f32(1.0, 3.0, y)
                + (x * x + y * y + z * z).sqrt()
                + image_sample(x, z);
            // The spots read their radius from a port.
            let expected = expected
                + crate::generators::spot_noise::spot_noise_2d(x, z, 8.0, 6.0, 0.9, 1337)
                + crate::generators::spot_noise::spot_noise_3d(x, y, z, 10.0, 6.0, 0.9, 42);
            let legacy = outputs_of(&g, x, y, z, true);
            let compiled = outputs_of(&g, x, y, z, false);
            assert_eq!(legacy.len(), 1);
            assert!(
                (legacy[0] - expected).abs() < 1e-4,
                "{legacy:?} vs {expected}"
            );
            assert!(
                (compiled[0] - legacy[0]).abs() < 1e-5,
                "{compiled:?} vs {legacy:?}"
            );
        }
    }

    fn image_sample(x: f32, z: f32) -> f32 {
        Image2D::from_data(2, 2, vec![0.0, 1.0, 2.0, 3.0]).sample_repeat_bilinear(x, z)
    }

    /// A graph of one spots node, fed by the coordinates and a radius of 6.
    fn spots_graph(three_d: bool, spot: SpotNoise) -> Graph {
        let mut g = Graph::new();
        let x = GraphPort::new(g.push(NodeKind::InputX));
        let y = GraphPort::new(g.push(NodeKind::InputY));
        let z = GraphPort::new(g.push(NodeKind::InputZ));
        let radius = GraphPort::new(g.push(NodeKind::Constant(6.0)));
        let kind = if three_d {
            NodeKind::Spot3D {
                x: Some(x),
                y: Some(y),
                z: Some(z),
                radius: Some(radius),
                spot,
            }
        } else {
            NodeKind::Spot2D {
                x: Some(x),
                y: Some(z),
                radius: Some(radius),
                spot,
            }
        };
        let node = g.push(kind);
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(node)),
        });
        g
    }

    /// A spots node reads 1 at the spot of a cell and 0 away from it, from the
    /// interpreter, the compiled form and the range analysis alike.
    #[test]
    fn spots_read_the_same_interpreted_compiled_and_ranged() {
        use crate::generators::spot_noise::{spot_center_2d, spot_center_3d, SpotGridConfig};
        use crate::math::interval::Interval;

        // Cells of 16: a spot is at least 0.8 inside its cell on one side,
        // so 5 from its center is inside the cell and outside nothing, while
        // 7 is still inside the cell and outside the spot.
        let two = SpotNoise::new(1337, 16.0, 0.9).unwrap();
        let three = SpotNoise::new(42, 16.0, 0.9).unwrap();
        let config = SpotGridConfig {
            cell_size: 16.0,
            jitter: 0.9,
            spot_radius: 0.0,
            seed: 1337,
        };
        let (cx, cz) = spot_center_2d(config, 3, -4);
        let (dx, dy, dz) = spot_center_3d(SpotGridConfig { seed: 42, ..config }, -2, 5, 7);
        // Towards the side of the cell the spot is farthest from its border.
        let away = |center: f32, origin: f32| {
            if center - origin < 8.0 {
                7.0
            } else {
                -7.0
            }
        };
        let (g2, g3) = (spots_graph(false, two), spots_graph(true, three));
        for legacy in [true, false] {
            assert_eq!(outputs_of(&g2, cx, 0.0, cz, legacy), [1.0]);
            assert_eq!(
                outputs_of(&g2, cx + away(cx, 48.0) / 7.0 * 5.0, 0.0, cz, legacy),
                [1.0]
            );
            assert_eq!(outputs_of(&g2, cx + away(cx, 48.0), 0.0, cz, legacy), [0.0]);
            assert_eq!(
                outputs_of(&g2, cx, 0.0, cz + away(cz, -64.0), legacy),
                [0.0]
            );
            assert_eq!(outputs_of(&g3, dx, dy, dz, legacy), [1.0]);
            assert_eq!(
                outputs_of(&g3, dx, dy + away(dy, 80.0) / 7.0 * 5.0, dz, legacy),
                [1.0]
            );
            assert_eq!(outputs_of(&g3, dx, dy + away(dy, 80.0), dz, legacy), [0.0]);
        }
        // The range follows: a box on the spot can hold a 1, a box inside the
        // cell and outside every spot is all 0.
        let compiled = CompiledGraph::compile(&g2).unwrap();
        let on_spot = compiled.analyze_range(
            Interval::new(cx - 1.0, cx + 1.0),
            Interval::single(0.0),
            Interval::new(cz - 1.0, cz + 1.0),
        );
        assert_eq!(on_spot, Interval::new(0.0, 1.0));
        let off_spot = compiled.analyze_range(
            Interval::new(cx + away(cx, 48.0) - 0.5, cx + away(cx, 48.0) + 0.5),
            Interval::single(0.0),
            Interval::new(cz - 0.5, cz + 0.5),
        );
        assert_eq!(off_spot, Interval::single(0.0));
        // An unconnected radius is the port's default, 5.
        let mut loose = Graph::new();
        let x = loose.push(NodeKind::InputX);
        let z = loose.push(NodeKind::InputZ);
        let node = loose.push(NodeKind::Spot2D {
            x: Some(GraphPort::new(x)),
            y: Some(GraphPort::new(z)),
            radius: None,
            spot: two,
        });
        loose.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(node)),
        });
        for legacy in [true, false] {
            for (px, pz) in [(cx, cz), (cx + 3.0, cz), (cx, cz + 4.0)] {
                assert_eq!(
                    outputs_of(&loose, px, 0.0, pz, legacy),
                    [two.noise_2d(px, pz, 5.0)]
                );
            }
        }
    }

    #[test]
    fn the_compact_spec_of_a_spots_node_keeps_its_parameters() {
        let spot = SpotNoise::new(7, 16.0, 0.5).unwrap();
        let mut graph = Graph::new();
        graph.push(NodeKind::Spot2D {
            x: None,
            y: None,
            radius: None,
            spot,
        });
        // The seed is a list of integers; a jitter of zero survives too,
        // since unset means the default.
        assert!(
            graph_to_json(&graph).contains("\"value\":16,\"value2\":0.5,\"ints\":[7]"),
            "{}",
            graph_to_json(&graph)
        );
        // A jitter of zero is written too.
        graph.push(NodeKind::Spot3D {
            x: None,
            y: None,
            z: None,
            radius: None,
            spot: SpotNoise::new(-3, 4.0, 0.0).unwrap(),
        });
        let text = graph_to_json(&graph);
        assert!(
            text.contains("\"kind\":\"Spots3D\",\"value\":4,\"value2\":0,\"ints\":[-3]"),
            "{text}"
        );
        // A cell size of zero next to a jitter set is no node either.
        assert!(node_kind_from_spec_with_ints("Spots2D", -1, -1, -1, -1, 0.0, 0.5, &[]).is_none());
        // Left out, the parameters are upstream's defaults, which `add_node`
        // gives the node; a refused cell size gives none.
        let rebuilt =
            node_kind_from_spec_with_ints("Spots3D", -1, -1, -1, -1, 0.0, 0.0, &[]).unwrap();
        assert!(matches!(
            rebuilt,
            NodeKind::Spot3D { spot, .. } if spot == SpotNoise::new(42, 32.0, 0.9).unwrap()
        ));
        let refused = node_kind_from_spec_with_ints("Spots2D", -1, -1, -1, -1, -4.0, 0.9, &[7]);
        assert!(refused.is_none());
        // A seed out of range falls back to the default.
        let rebuilt =
            node_kind_from_spec_with_ints("Spots2D", -1, -1, -1, -1, 16.0, 0.5, &[1 << 40])
                .unwrap();
        assert!(matches!(
            rebuilt,
            NodeKind::Spot2D { spot, .. } if spot.seed() == 42
        ));
    }

    #[test]
    fn the_compact_spec_carries_two_values_and_named_expression_inputs() {
        let expr = std::sync::Arc::new(
            ExpressionNode::new("u * v + w", &[("u", 0), ("v", 1), ("w", 2)]).unwrap(),
        );
        let kinds = vec![
            NodeKind::Smoothstep {
                x: Some(GraphPort::new(3)),
                edge0: 1.5,
                edge1: 4.25,
            },
            NodeKind::ImageRepeat {
                x: Some(GraphPort::new(1)),
                y: Some(GraphPort::with_output(2, 1)),
                image: std::sync::Arc::new(Image2D::new_filled(3, 3, 0.5)),
                filter: ImageFilter::Bilinear,
            },
            NodeKind::ExpressionInputs {
                inputs: vec![Some(GraphPort::new(1)), None, Some(GraphPort::new(4))],
                expr: expr.clone(),
            },
            NodeKind::VectorComponent {
                x: Some(GraphPort::new(1)),
                y: None,
                z: None,
                component: VectorComponent::Z,
            },
            NodeKind::Powi {
                x: Some(GraphPort::new(1)),
                power: 7,
            },
            NodeKind::Spot2D {
                x: Some(GraphPort::new(1)),
                y: None,
                radius: Some(GraphPort::new(2)),
                spot: SpotNoise::new(7, 16.0, 0.5).unwrap(),
            },
            NodeKind::Spot3D {
                x: None,
                y: Some(GraphPort::new(1)),
                z: Some(GraphPort::new(2)),
                radius: Some(GraphPort::new(3)),
                spot: SpotNoise::new(-3, 4.0, 0.0).unwrap(),
            },
        ];
        for kind in &kinds {
            let spec = node_kind_to_spec(kind);
            let rebuilt = match spec.kind.as_str() {
                "Smoothstep" => {
                    node_kind_from_spec(&spec.kind, spec.a, -1, -1, -1, spec.value, spec.value2)
                }
                "ImageRepeat" => {
                    node_kind_from_spec(&spec.kind, spec.a, spec.b, -1, -1, spec.value, spec.value2)
                }
                "Powi" => node_kind_from_spec(&spec.kind, spec.a, -1, -1, -1, spec.value, 0.0),
                "Spots2D" | "Spots3D" => node_kind_from_spec_with_ints(
                    &spec.kind,
                    spec.a,
                    spec.b,
                    spec.c,
                    spec.d,
                    spec.value,
                    spec.value2,
                    &spec.ints,
                ),
                "NormalizeZ" => {
                    node_kind_from_spec(&spec.kind, spec.a, spec.b, spec.c, -1, 0.0, 0.0)
                }
                "Expression" => expression_inputs_from_spec(
                    spec.expr.as_deref().unwrap(),
                    &spec.vars,
                    &spec.ports,
                )
                .ok(),
                other => panic!("unexpected kind {other}"),
            }
            .unwrap();
            let again = node_kind_to_spec(&rebuilt);
            assert_eq!(again.kind, spec.kind);
            assert_eq!(again.value, spec.value, "{}", spec.kind);
            assert_eq!(again.value2, spec.value2, "{}", spec.kind);
            assert_eq!(again.expr, spec.expr, "{}", spec.kind);
            assert_eq!(again.vars, spec.vars, "{}", spec.kind);
            assert_eq!(again.ports, spec.ports, "{}", spec.kind);
            assert_eq!(again.a, spec.a, "{}", spec.kind);
            assert_eq!(again.ints, spec.ints, "{}", spec.kind);
        }
        // A smoothstep keeps both edges, an image its fill and filter.
        let smooth = node_kind_to_spec(&kinds[0]);
        assert!(matches!(
            node_kind_from_spec(
                "Smoothstep",
                smooth.a,
                -1,
                -1,
                -1,
                smooth.value,
                smooth.value2
            ),
            Some(NodeKind::Smoothstep {
                edge0: 1.5,
                edge1: 4.25,
                ..
            })
        ));
        let image = node_kind_to_spec(&kinds[1]);
        assert_eq!((image.value, image.value2), (0.5, 1.0));
        let json = graph_to_json(&{
            let mut g = Graph::new();
            g.push(kinds[0].clone());
            g
        });
        assert_eq!(
            json,
            "{\"nodes\":[{\"id\":0,\"kind\":\"Smoothstep\",\"a\":3,\"value\":1.5,\"value2\":4.25}]}"
        );
    }
}

/// Every kind of node on its own, for the tests that read it in both forms
/// and that hold its range to what it gives.
#[cfg(test)]
mod kind_cases {
    use super::*;
    use crate::generators::graph::expression_node::ExpressionNode;
    use crate::generators::graph::image::Image2D;
    use crate::generators::noise::WarpConfig;
    use crate::generators::simple::{Curve, NoiseConfig};
    use crate::generators::spot_noise::SpotNoise;

    /// A graph of one node of `build`, whose ports may read X, Y, Z and
    /// three constants (0.75, -2.5 and 0.5), answering what the node gives.
    pub(super) fn one(build: impl FnOnce(&[GraphNodeId; 6]) -> NodeKind) -> Graph {
        let mut g = Graph::new();
        let sources = [
            g.push(NodeKind::InputX),
            g.push(NodeKind::InputY),
            g.push(NodeKind::InputZ),
            g.push(NodeKind::Constant(0.75)),
            g.push(NodeKind::Constant(-2.5)),
            g.push(NodeKind::Constant(0.5)),
        ];
        let node = g.push(build(&sources));
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(node)),
        });
        g
    }

    /// Every kind of node on its own, by name.
    pub(super) fn cases() -> Vec<(&'static str, Graph)> {
        let port = |node: &GraphNodeId| Some(GraphPort::new(*node));
        let noise = |frequency: f32| NoiseConfig {
            seed: Some(3),
            frequency: Some(frequency),
            ..NoiseConfig::default()
        };
        let warp = || Box::new(WarpConfig::default());
        let picture = || {
            std::sync::Arc::new(Image2D::from_data(
                4,
                3,
                (0..12).map(|i| i as f32 * 0.1).collect(),
            ))
        };
        let planet = || {
            std::sync::Arc::new(
                crate::generators::graph::sphere_heightmap::SphereHeightmap::new(
                    picture(),
                    100.0,
                    20.0,
                )
                .expect("a 4×3 image"),
            )
        };
        vec![
            (
                "Add",
                one(|s| NodeKind::Add {
                    a: port(&s[0]),
                    b: port(&s[1]),
                }),
            ),
            (
                "Subtract",
                one(|s| NodeKind::Subtract {
                    a: port(&s[0]),
                    b: port(&s[1]),
                }),
            ),
            (
                "Multiply",
                one(|s| NodeKind::Multiply {
                    a: port(&s[0]),
                    b: port(&s[1]),
                }),
            ),
            (
                "Divide",
                one(|s| NodeKind::Divide {
                    a: port(&s[0]),
                    b: port(&s[1]),
                }),
            ),
            ("Sin", one(|s| NodeKind::Sin { a: port(&s[0]) })),
            ("Cos", one(|s| NodeKind::Cos { a: port(&s[0]) })),
            ("Abs", one(|s| NodeKind::Abs { a: port(&s[0]) })),
            ("Sqrt", one(|s| NodeKind::Sqrt { a: port(&s[0]) })),
            ("Floor", one(|s| NodeKind::Floor { a: port(&s[0]) })),
            ("Fract", one(|s| NodeKind::Fract { a: port(&s[0]) })),
            (
                "Min",
                one(|s| NodeKind::Min {
                    a: port(&s[0]),
                    b: port(&s[1]),
                }),
            ),
            (
                "Max",
                one(|s| NodeKind::Max {
                    a: port(&s[0]),
                    b: port(&s[1]),
                }),
            ),
            (
                "Remap",
                one(|s| NodeKind::Remap {
                    a: port(&s[0]),
                    from_start: -1.0,
                    from_end: 1.0,
                    to_start: 0.0,
                    to_end: 10.0,
                }),
            ),
            (
                "Distance2D",
                one(|s| NodeKind::Distance2D {
                    x0: port(&s[0]),
                    y0: port(&s[1]),
                    x1: port(&s[3]),
                    y1: port(&s[4]),
                }),
            ),
            (
                "Distance3D",
                one(|s| NodeKind::Distance3D {
                    x0: port(&s[0]),
                    y0: port(&s[1]),
                    z0: port(&s[2]),
                    x1: port(&s[3]),
                    y1: port(&s[4]),
                    z1: port(&s[5]),
                }),
            ),
            (
                "Normalize3D",
                one(|s| NodeKind::Normalize3D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                }),
            ),
            (
                "Pow",
                one(|s| NodeKind::Pow {
                    a: port(&s[0]),
                    b: port(&s[3]),
                }),
            ),
            (
                "Mix",
                one(|s| NodeKind::Mix {
                    a: port(&s[0]),
                    b: port(&s[1]),
                    t: port(&s[5]),
                }),
            ),
            (
                "Clamp",
                one(|s| NodeKind::Clamp {
                    a: port(&s[0]),
                    min_v: port(&s[4]),
                    max_v: port(&s[3]),
                }),
            ),
            (
                "Curve",
                one(|s| NodeKind::Curve {
                    a: port(&s[0]),
                    curve: std::sync::Arc::new(Curve::from_points(vec![0.0, 10.0, 5.0])),
                }),
            ),
            (
                "Noise2D",
                one(|s| NodeKind::Noise2D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    noise: noise(0.05),
                }),
            ),
            (
                "Noise3D",
                one(|s| NodeKind::Noise3D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    noise: noise(0.05),
                }),
            ),
            (
                "Noise2DFast",
                one(|s| NodeKind::Noise2D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    noise: noise(0.7),
                }),
            ),
            (
                "Noise3DFast",
                one(|s| NodeKind::Noise3D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    noise: noise(0.7),
                }),
            ),
            (
                "NoiseGradient2D",
                one(|s| NodeKind::NoiseGradient2D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    axis: WarpAxis::X,
                    warp: warp(),
                }),
            ),
            (
                "NoiseGradient3D",
                one(|s| NodeKind::NoiseGradient3D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    axis: WarpAxis::Z,
                    warp: warp(),
                }),
            ),
            (
                "Spot2D",
                one(|s| NodeKind::Spot2D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    radius: port(&s[3]),
                    spot: SpotNoise::new(7, 8.0, 0.9).unwrap(),
                }),
            ),
            (
                "Spot3D",
                one(|s| NodeKind::Spot3D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    radius: None,
                    spot: SpotNoise::new(7, 8.0, 0.9).unwrap(),
                }),
            ),
            (
                "SdfPlane",
                one(|s| NodeKind::SdfPlane {
                    y: port(&s[1]),
                    height: port(&s[5]),
                }),
            ),
            (
                "SdfBox",
                one(|s| NodeKind::SdfBox {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    size_x: 3.0,
                    size_y: 1.5,
                    size_z: 2.0,
                }),
            ),
            (
                "SdfSphere",
                one(|s| NodeKind::SdfSphere {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    radius: Some(GraphPort::new(s[4])),
                }),
            ),
            (
                "SdfTorus",
                one(|s| NodeKind::SdfTorus {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    r1: 4.0,
                    r2: 1.0,
                }),
            ),
            (
                "SdfUnion",
                one(|s| NodeKind::SdfUnion {
                    a: port(&s[0]),
                    b: port(&s[1]),
                }),
            ),
            (
                "SdfSubtract",
                one(|s| NodeKind::SdfSubtract {
                    a: port(&s[0]),
                    b: port(&s[1]),
                }),
            ),
            (
                "SdfSmoothUnion",
                one(|s| NodeKind::SdfSmoothUnion {
                    a: port(&s[0]),
                    b: port(&s[1]),
                    smoothness: 2.0,
                }),
            ),
            (
                "SdfSmoothSubtract",
                one(|s| NodeKind::SdfSmoothSubtract {
                    a: port(&s[0]),
                    b: port(&s[1]),
                    smoothness: 2.0,
                }),
            ),
            (
                "Image2D",
                one(|s| NodeKind::Image2D {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    image: picture(),
                }),
            ),
            (
                "Expression",
                one(|s| NodeKind::Expression {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    expr: std::sync::Arc::new(
                        ExpressionNode::new("x + y * z", &[("x", 0), ("y", 1), ("z", 2)]).unwrap(),
                    ),
                }),
            ),
            (
                "Stepify",
                one(|s| NodeKind::Stepify {
                    x: port(&s[0]),
                    step: port(&s[3]),
                }),
            ),
            (
                "Wrap",
                one(|s| NodeKind::Wrap {
                    x: port(&s[0]),
                    length: port(&s[3]),
                }),
            ),
            (
                "Select",
                one(|s| NodeKind::Select {
                    a: port(&s[0]),
                    b: port(&s[1]),
                    t: port(&s[2]),
                    threshold: 0.5,
                }),
            ),
            (
                "Powi",
                one(|s| NodeKind::Powi {
                    x: port(&s[0]),
                    power: 3,
                }),
            ),
            (
                "Smoothstep",
                one(|s| NodeKind::Smoothstep {
                    x: port(&s[0]),
                    edge0: -1.0,
                    edge1: 2.0,
                }),
            ),
            (
                "VectorComponent",
                one(|s| NodeKind::VectorComponent {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    component: VectorComponent::X,
                }),
            ),
            (
                "ImageRepeat",
                one(|s| NodeKind::ImageRepeat {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    image: picture(),
                    filter: ImageFilter::Bilinear,
                }),
            ),
            (
                "OutputType",
                one(|s| NodeKind::OutputType { a: port(&s[1]) }),
            ),
            (
                "OutputSingleTexture",
                one(|s| NodeKind::OutputSingleTexture { a: port(&s[5]) }),
            ),
            (
                "OutputWeight",
                one(|s| NodeKind::OutputWeight {
                    a: port(&s[2]),
                    layer: 3,
                }),
            ),
            (
                "ImageRepeatNearest",
                one(|s| NodeKind::ImageRepeat {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    image: picture(),
                    filter: ImageFilter::Nearest,
                }),
            ),
            (
                "SphereHeightmap",
                one(|s| NodeKind::SphereHeightmap {
                    x: port(&s[0]),
                    y: port(&s[1]),
                    z: port(&s[2]),
                    heightmap: planet(),
                }),
            ),
            // A span that is zero to within epsilon gives zero, as does a step
            // or a length that is zero.
            (
                "RemapNoSpan",
                one(|s| NodeKind::Remap {
                    a: port(&s[0]),
                    from_start: 0.0,
                    from_end: 1e-7,
                    to_start: -3.0,
                    to_end: 30.0,
                }),
            ),
            (
                "StepifyNoStep",
                one(|s| NodeKind::Stepify {
                    x: port(&s[0]),
                    step: None,
                }),
            ),
            (
                "StepifyBackwards",
                one(|s| NodeKind::Stepify {
                    x: port(&s[0]),
                    step: port(&s[4]),
                }),
            ),
            (
                "WrapNoLength",
                one(|s| NodeKind::Wrap {
                    x: port(&s[0]),
                    length: None,
                }),
            ),
            (
                "PowiEven",
                one(|s| NodeKind::Powi {
                    x: port(&s[0]),
                    power: 4,
                }),
            ),
            (
                "PowiNone",
                one(|s| NodeKind::Powi {
                    x: port(&s[0]),
                    power: 0,
                }),
            ),
            (
                "SdfSmoothUnionNone",
                one(|s| NodeKind::SdfSmoothUnion {
                    a: port(&s[0]),
                    b: port(&s[1]),
                    smoothness: 0.0,
                }),
            ),
            (
                "SdfSmoothSubtractNone",
                one(|s| NodeKind::SdfSmoothSubtract {
                    a: port(&s[0]),
                    b: port(&s[1]),
                    smoothness: 0.0,
                }),
            ),
            // Select of a tested value that is one number, below and above the threshold.
            (
                "SelectBelow",
                one(|s| NodeKind::Select {
                    a: port(&s[0]),
                    b: port(&s[1]),
                    t: port(&s[5]),
                    threshold: 0.75,
                }),
            ),
            (
                "SelectAbove",
                one(|s| NodeKind::Select {
                    a: port(&s[0]),
                    b: port(&s[1]),
                    t: port(&s[3]),
                    threshold: 0.75,
                }),
            ),
            (
                "ExpressionInputs",
                one(|s| NodeKind::ExpressionInputs {
                    inputs: vec![port(&s[0]), port(&s[1])],
                    expr: std::sync::Arc::new(
                        ExpressionNode::new("a - b", &[("a", 0), ("b", 1)]).unwrap(),
                    ),
                }),
            ),
        ]
    }

    /// What the compiled form gives at one point.
    pub(super) fn compiled_at(graph: &Graph, x: f32, y: f32, z: f32) -> f32 {
        let compiled = CompiledGraph::compile(graph).expect("compile");
        compiled_point(&compiled, x, y, z)
    }

    /// What a compiled graph gives at one point.
    pub(super) fn compiled_point(compiled: &CompiledGraph, x: f32, y: f32, z: f32) -> f32 {
        let xs = [x];
        let zs = [z];
        let inputs = GraphInputs { x: &xs, y, z: &zs };
        let mut scratch = CompiledScratch::new();
        let mut outputs = Vec::new();
        compiled.generate_slice(&inputs, 1, &mut scratch, &mut outputs, false);
        outputs[0].1[0]
    }
}

/// Every kind of node on its own, read by the interpreter and by the compiled
/// form at the same points.
#[cfg(test)]
mod kind_parity_tests {
    use super::kind_cases::{cases, compiled_at, one};
    use super::*;

    /// The SDF each form gives over the points: all their X and Z at each of
    /// their Y.
    fn both(graph: &Graph, points: &[(f32, f32, f32)]) -> (Vec<f32>, Vec<f32>) {
        let xs: Vec<f32> = points.iter().map(|point| point.0).collect();
        let zs: Vec<f32> = points.iter().map(|point| point.2).collect();
        let compiled = CompiledGraph::compile(graph).expect("compile");
        let (mut lazy, mut fast) = (Vec::new(), Vec::new());
        for &(_, y, _) in points {
            let inputs = GraphInputs { x: &xs, y, z: &zs };
            let mut scratch = GraphScratch::new();
            let mut outputs = Vec::new();
            graph
                .generate(&inputs, points.len(), &mut scratch, &mut outputs)
                .expect("generate");
            lazy.extend(outputs[0].1.iter().copied());
            let mut scratch = CompiledScratch::new();
            compiled.generate_slice(&inputs, points.len(), &mut scratch, &mut outputs, false);
            fast.extend(outputs[0].1.iter().copied());
        }
        (lazy, fast)
    }

    /// A terrain runs the compiled form. For four kinds it gave something else
    /// than the interpreter, which matches upstream: Fract of a negative
    /// value, SdfBox past an edge, SdfSphere of a radius that is not
    /// positive, and SdfSmoothUnion wherever its blend reaches.
    #[test]
    fn every_kind_reads_the_same_interpreted_and_compiled() {
        let mut points = Vec::new();
        for x in [-9.25f32, -3.5, -0.75, 0.0, 0.125, 2.5, 7.0] {
            for y in [-4.5f32, -0.5, 0.0, 1.25, 6.0] {
                for z in [-2.25f32, -0.5, 0.5, 3.75] {
                    points.push((x, y, z));
                }
            }
        }
        let mut differing = Vec::new();
        let cases = cases();
        for (name, graph) in &cases {
            let (lazy, fast) = both(graph, &points);
            let worst = lazy
                .iter()
                .zip(&fast)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if worst > 0.0 {
                differing.push((name, worst));
            }
        }
        assert!(differing.is_empty(), "{differing:?}");
    }

    /// The same four, at the values upstream gives.
    #[test]
    fn four_kinds_give_upstream_values_in_the_compiled_form() {
        // Fract is the part after the floor: 0.75 of -3.25, where Rust's
        // `fract` gives the part cut off by the truncation, -0.25.
        let fract = one(|s| NodeKind::Fract {
            a: Some(GraphPort::new(s[0])),
        });
        assert_eq!(compiled_at(&fract, -3.25, 0.0, 0.0), 0.75);
        assert_eq!(compiled_at(&fract, -0.25, 0.0, 0.0), 0.75);

        // SdfBox is the Euclidean distance to the box. It was the greatest
        // gap along one axis: 1 past the edge at (4, 2.5, 0) of a box of
        // half-extents (3, 1.5, 2), where the edge is sqrt(2) away.
        let the_box = one(|s| NodeKind::SdfBox {
            x: Some(GraphPort::new(s[0])),
            y: Some(GraphPort::new(s[1])),
            z: Some(GraphPort::new(s[2])),
            size_x: 3.0,
            size_y: 1.5,
            size_z: 2.0,
        });
        assert_eq!(compiled_at(&the_box, 0.0, 0.0, 0.0), -1.5);
        assert_eq!(compiled_at(&the_box, 4.0, 0.0, 0.0), 1.0);
        assert!((compiled_at(&the_box, 4.0, 2.5, 0.0) - 2.0f32.sqrt()).abs() < 1e-6);
        assert!((compiled_at(&the_box, 4.0, 2.5, 3.0) - 3.0f32.sqrt()).abs() < 1e-6);

        // SdfSphere takes its radius as it is: a negative one is a sphere
        // every point is outside of. It was clamped to a hair above zero.
        let inside_out = one(|s| NodeKind::SdfSphere {
            x: Some(GraphPort::new(s[0])),
            y: Some(GraphPort::new(s[1])),
            z: Some(GraphPort::new(s[2])),
            radius: Some(GraphPort::new(s[4])),
        });
        assert_eq!(compiled_at(&inside_out, 0.0, 0.0, 0.0), 2.5);
        assert!((compiled_at(&inside_out, 3.0, 4.0, 0.0) - 7.5).abs() < 1e-5);

        // SdfSmoothUnion is upstream's polynomial blend: `lerp(b, a, h)` less
        // `s * h * (1 - h)`. Of 1 and 0 with a smoothness of 1 that is 0,
        // where another blend gave -0.25. A smoothness that is not above 1e-4
        // is the hard union, a negative one too.
        let union_of = |smoothness: f32| {
            one(move |s| NodeKind::SdfSmoothUnion {
                a: Some(GraphPort::new(s[0])),
                b: Some(GraphPort::new(s[1])),
                smoothness,
            })
        };
        assert_eq!(compiled_at(&union_of(1.0), 1.0, 0.0, 0.0), 0.0);
        for smoothness in [-1.0f32, 0.0, 1e-5] {
            assert_eq!(compiled_at(&union_of(smoothness), 1.0, 0.0, 0.0), 0.0);
        }
        // Where the blend reaches, it is less than both: `h` is 0.375 of 1
        // and 0.75 with a smoothness of 1.
        assert!((compiled_at(&union_of(1.0), 1.0, 0.75, 0.0) - 0.609_375).abs() < 1e-6);
    }
}

/// The range the analysis gives over a box of positions has to hold every
/// value the graph gives in that box: a block is filled without sampling where
/// the range lies on one side of the iso-surface, so a range too narrow opens
/// a hole.
#[cfg(test)]
mod range_soundness_tests {
    use super::kind_cases::{cases, compiled_point, one};
    use super::*;
    use crate::math::Interval;

    /// A small random generator, so a failure repeats.
    struct Random(u64);

    impl Random {
        fn unit(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }

        /// Within `[-reach, reach]`.
        fn signed(&mut self, reach: f32) -> f32 {
            (self.unit() * 2.0 - 1.0) * reach
        }

        /// How far a box reaches from its middle: a hair, a voxel, a block, or
        /// more than the world; nothing at all one time in ten.
        fn reach(&mut self) -> f32 {
            if self.unit() < 0.1 {
                return 0.0;
            }
            let magnitude = (self.unit() * 7.5).floor() - 4.0;
            10.0f32.powf(magnitude) * (1.0 + self.unit())
        }
    }

    /// Holds what `graph` gives, and says how many of its ranges were finite.
    fn holds(name: &str, graph: &Graph, seed: u64, failures: &mut Vec<String>) -> usize {
        let compiled = CompiledGraph::compile(graph).expect("compile");
        let mut random = Random(seed);
        let (mut finite, mut samples) = (0, 0);
        for _ in 0..120 {
            let (cx, cy, cz) = (
                random.signed(300.0),
                random.signed(300.0),
                random.signed(300.0),
            );
            let (rx, ry, rz) = (random.reach(), random.reach(), random.reach());
            let box_x = Interval::new(cx - rx, cx + rx);
            let box_y = Interval::new(cy - ry, cy + ry);
            let box_z = Interval::new(cz - rz, cz + rz);
            let range = compiled.analyze_range(box_x, box_y, box_z);
            if !range.min.is_finite() && !range.max.is_finite() {
                continue;
            }
            finite += 1;
            for _ in 0..24 {
                let x = cx + random.signed(rx);
                let y = cy + random.signed(ry);
                let z = cz + random.signed(rz);
                let value = compiled_point(&compiled, x, y, z);
                if value.is_nan() {
                    continue;
                }
                samples += 1;
                // The analysis and the evaluation may sum the same terms in
                // another order: a few last bits are not a hole.
                let slack = 1e-5
                    * range
                        .min
                        .abs()
                        .max(range.max.abs())
                        .max(value.abs())
                        .max(1.0);
                if value < range.min - slack || value > range.max + slack {
                    failures.push(format!(
                        "{name}: {value} at ({x}, {y}, {z}) in ({box_x:?}, {box_y:?}, {box_z:?}), range {range:?}"
                    ));
                }
            }
        }
        let _ = samples;
        finite
    }

    #[test]
    fn the_range_of_every_kind_holds_what_it_gives() {
        let mut failures = Vec::new();
        let mut whole = Vec::new();
        let cases = cases();
        for (name, graph) in &cases {
            for seed in [1u64, 0x1234_5678_9abc_def0] {
                let finite = holds(name, graph, seed, &mut failures);
                if finite == 0 {
                    whole.push(*name);
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
        // The kinds whose range is always the whole one: they have no analysis,
        // and say so.
        whole.sort_unstable();
        whole.dedup();
        assert_eq!(
            whole,
            [
                "Expression",
                "ExpressionInputs",
                "Image2D",
                "Normalize3D",
                "Pow"
            ]
        );
    }

    /// Every output of a graph is written in both forms, in the order of
    /// the graph, and each has the range of what feeds it.
    #[test]
    fn every_output_is_written_in_both_forms() {
        let mut g = Graph::new();
        let x = g.push(NodeKind::InputX);
        let y = g.push(NodeKind::InputY);
        let z = g.push(NodeKind::InputZ);
        let c = g.push(NodeKind::Constant(0.5));
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(x)),
        });
        g.push(NodeKind::OutputType {
            a: Some(GraphPort::new(y)),
        });
        g.push(NodeKind::OutputSingleTexture {
            a: Some(GraphPort::new(c)),
        });
        g.push(NodeKind::OutputWeight {
            a: Some(GraphPort::new(z)),
            layer: 2,
        });
        let compiled = CompiledGraph::compile(&g).unwrap();
        let kinds = |outputs: &Vec<(GraphOutput, Vec<f32>)>| {
            outputs.iter().map(|(kind, _)| *kind).collect::<Vec<_>>()
        };
        assert_eq!(
            kinds(
                &compiled
                    .outputs()
                    .iter()
                    .map(|(kind, _)| (*kind, Vec::new()))
                    .collect()
            ),
            [
                GraphOutput::Sdf,
                GraphOutput::Type,
                GraphOutput::SingleTexture,
                GraphOutput::Weight(2)
            ]
        );
        let (xs, zs) = (vec![1.0, 2.0], vec![3.0, 4.0]);
        let inputs = GraphInputs {
            x: &xs,
            y: 5.0,
            z: &zs,
        };
        let mut outputs = Vec::new();
        g.generate(&inputs, 2, &mut GraphScratch::new(), &mut outputs)
            .unwrap();
        let mut compiled_outputs = Vec::new();
        compiled.generate_slice(
            &inputs,
            2,
            &mut CompiledScratch::new(),
            &mut compiled_outputs,
            false,
        );
        let expected = [
            (GraphOutput::Sdf, vec![1.0, 2.0]),
            (GraphOutput::Type, vec![5.0, 5.0]),
            (GraphOutput::SingleTexture, vec![0.5, 0.5]),
            (GraphOutput::Weight(2), vec![3.0, 4.0]),
        ];
        assert_eq!(outputs, expected);
        assert_eq!(compiled_outputs, expected);
        let (rx, ry, rz) = (
            Interval::new(1.0, 2.0),
            Interval::single(5.0),
            Interval::new(3.0, 4.0),
        );
        assert_eq!(
            compiled.analyze_outputs(rx, ry, rz),
            [
                (GraphOutput::Sdf, rx),
                (GraphOutput::Type, ry),
                (GraphOutput::SingleTexture, Interval::single(0.5)),
                (GraphOutput::Weight(2), rz),
            ]
        );
        assert_eq!(compiled.analyze_range(rx, ry, rz), rx);
        // The compact spec carries an output's layer, and refuses a layer a
        // voxel has no slot for.
        let (a, b) = (GraphPort::new(1), GraphPort::new(2));
        let spec = node_kind_to_spec(&NodeKind::OutputWeight {
            a: Some(a),
            layer: 13,
        });
        assert_eq!((spec.kind.as_str(), spec.value), ("OutputWeight", 13.0));
        assert!(matches!(
            node_kind_from_spec(&spec.kind, 1, -1, -1, -1, spec.value, 0.0),
            Some(NodeKind::OutputWeight {
                a: Some(port),
                layer: 13
            }) if port == a
        ));
        assert!(node_kind_from_spec("OutputWeight", 1, -1, -1, -1, 16.0, 0.0).is_none());
        let spec = node_kind_to_spec(&NodeKind::OutputSingleTexture { a: Some(b) });
        assert!(matches!(
            node_kind_from_spec(&spec.kind, 2, -1, -1, -1, 0.0, 0.0),
            Some(NodeKind::OutputSingleTexture { a: Some(port) }) if port == b
        ));
    }

    /// An image node gives over an area what its pixels hold there, and no
    /// more: a heightmap block over one flat part of an image is filled
    /// without a sample, where the whole image's range would have it sampled.
    #[test]
    fn an_image_node_has_the_range_of_the_area_it_reads() {
        use crate::generators::graph::image::Image2D;
        let image = Image2D::from_data(
            64,
            64,
            (0..64 * 64)
                .map(|i| if i % 64 < 32 { 3.0 } else { 9.0 })
                .collect(),
        );
        for filter in [ImageFilter::Nearest, ImageFilter::Bilinear] {
            let image = std::sync::Arc::new(image.clone());
            let compiled = CompiledGraph::compile(&one(|s| NodeKind::ImageRepeat {
                x: Some(GraphPort::new(s[0])),
                y: Some(GraphPort::new(s[1])),
                image,
                filter,
            }))
            .unwrap();
            let at = |from: f32, to: f32| {
                compiled.analyze_range(
                    Interval::new(from, to),
                    Interval::single(5.0),
                    Interval::single(0.0),
                )
            };
            assert!(at(2.0, 10.0).is_single_value(), "{filter:?}");
            assert!(
                at(2.0, 10.0).contains_value(3.0),
                "{filter:?}: the left half"
            );
            assert!(
                at(40.0, 48.0).contains_value(9.0),
                "{filter:?}: the right half"
            );
            assert_eq!(at(30.0, 34.0), Interval::new(3.0, 9.0), "{filter:?}");
        }

        // Ground at the image's height: the SDF is `y - image`. Over the left
        // half of the image, at ground level, the whole block is matter. The
        // image's whole range would not say so.
        let image = std::sync::Arc::new(Image2D::from_data(
            64,
            64,
            (0..64 * 64)
                .map(|i| if i % 64 < 32 { 18.0 } else { -20.0 })
                .collect(),
        ));
        let ground = CompiledGraph::compile(&{
            let mut g = Graph::new();
            let x = g.push(NodeKind::InputX);
            let z = g.push(NodeKind::InputZ);
            let y = g.push(NodeKind::InputY);
            let image = g.push(NodeKind::ImageRepeat {
                x: Some(GraphPort::new(x)),
                y: Some(GraphPort::new(z)),
                image,
                filter: ImageFilter::Nearest,
            });
            let below = g.push(NodeKind::Subtract {
                a: Some(GraphPort::new(y)),
                b: Some(GraphPort::new(image)),
            });
            g.push(NodeKind::OutputSdf {
                a: Some(GraphPort::new(below)),
            });
            g
        })
        .unwrap();
        let flat = ground.analyze_range(
            Interval::new(0.0, 16.0),
            Interval::new(0.0, 16.0),
            Interval::new(0.0, 16.0),
        );
        // The block's interval reaches one past its last voxel: to 16.
        assert_eq!(flat, Interval::new(-18.0, -2.0));
        assert!(flat.max < 0.0, "{flat:?}");
    }

    /// A block has a range on one side of the iso-surface when it lies
    /// entirely inside or outside a box, or in the hole of a torus: the
    /// generator can then fill it without sampling.
    #[test]
    fn a_box_and_a_torus_have_a_range_over_a_block() {
        let the_box = CompiledGraph::compile(&one(|s| NodeKind::SdfBox {
            x: Some(GraphPort::new(s[0])),
            y: Some(GraphPort::new(s[1])),
            z: Some(GraphPort::new(s[2])),
            size_x: 3.0,
            size_y: 1.5,
            size_z: 2.0,
        }))
        .unwrap();
        let block = Interval::new(-1.0, 1.0);
        let inside = the_box.analyze_range(block, block, block);
        assert!(inside.max < 0.0, "{inside:?}");
        let outside = the_box.analyze_range(Interval::new(10.0, 12.0), block, block);
        assert!(outside.min > 0.0, "{outside:?}");
        assert!(outside.contains_value(compiled_point(&the_box, 11.0, 0.5, 0.0)));

        let torus = CompiledGraph::compile(&one(|s| NodeKind::SdfTorus {
            x: Some(GraphPort::new(s[0])),
            y: Some(GraphPort::new(s[1])),
            z: Some(GraphPort::new(s[2])),
            r1: 4.0,
            r2: 1.0,
        }))
        .unwrap();
        let hole = Interval::new(-0.5, 0.5);
        let in_the_hole = torus.analyze_range(hole, hole, hole);
        assert!(in_the_hole.min > 2.0, "{in_the_hole:?}");
    }

    /// Select gives the range of the input its tested value picks, when the
    /// value lies on one side of the threshold over the whole block.
    #[test]
    fn select_takes_the_range_of_the_input_the_tested_value_picks() {
        // What is tested: a constant of 0.5, a constant of 0.75, or Z. The
        // node takes `a` where the value is below the threshold.
        let (x, y, z) = (
            Interval::new(2.0, 3.0),
            Interval::new(-8.0, -6.0),
            Interval::new(-3.0, -2.0),
        );
        for (tested, expected) in [(5usize, x), (3, y), (2, x)] {
            let select = CompiledGraph::compile(&one(move |s| NodeKind::Select {
                a: Some(GraphPort::new(s[0])),
                b: Some(GraphPort::new(s[1])),
                t: Some(GraphPort::new(s[tested])),
                threshold: 0.75,
            }))
            .unwrap();
            assert_eq!(select.analyze_range(x, y, z), expected, "tested {tested}");
        }
    }

    /// A box that reaches past every number has a range that does too: it is
    /// never one side of the iso-surface alone.
    #[test]
    fn an_endless_box_never_lies_on_one_side_alone() {
        let graph = one(|s| NodeKind::SdfSphere {
            x: Some(GraphPort::new(s[0])),
            y: Some(GraphPort::new(s[1])),
            z: Some(GraphPort::new(s[2])),
            radius: None,
        });
        let compiled = CompiledGraph::compile(&graph).unwrap();
        let whole = Interval::infinity();
        // The sphere has a radius of 1, so its distance is at least -1; a
        // half-line that keeps one away from it makes it 0.
        for (x, y, z, least) in [
            (whole, Interval::single(0.0), Interval::single(0.0), -1.0),
            (Interval::single(0.0), whole, Interval::single(0.0), -1.0),
            (Interval::single(0.0), Interval::single(0.0), whole, -1.0),
            (
                Interval::new(0.0, f32::INFINITY),
                Interval::single(1.0),
                Interval::single(0.0),
                0.0,
            ),
            (
                Interval::single(0.0),
                Interval::new(f32::NEG_INFINITY, 0.0),
                Interval::single(0.0),
                -1.0,
            ),
        ] {
            let range = compiled.analyze_range(x, y, z);
            assert!(
                (range.min - least).abs() < 1e-6 && range.max == f32::INFINITY,
                "{range:?}, least {least}"
            );
        }
    }
}
