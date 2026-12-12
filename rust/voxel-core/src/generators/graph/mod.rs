//! `generators::graph` — runtime for the voxel procedural-graph generator.
//!
//! Engine-agnostic port of `generators/graph/` minus the Godot editor/GUI,
//! GPU shader emission, and (for now) range analysis. The runtime takes a
//! user-built [`Graph`] of typed nodes (inputs, math ops, outputs) and
//! executes it inside a [`VoxelGenerator`] to fill a [`VoxelBuffer`] block.
//!
//! ## Approach
//!
//! The C++ implementation compiles the graph into a flat `Vec<uint16_t>`
//! bytecode VM. This Rust port uses a simpler **AST walker**: each
//! [`GraphNode`] carries an `Op` enum whose variants bundle parameters and
//! references to upstream node ids; execution walks the graph in
//! topological order, writing f32 slices into a per-thread scratch. The
//! walker is fast enough for headless use and tests, and the bytecode VM
//! can be layered in later as an optimisation without changing the
//! user-facing `Graph` API.
//!
//! ## Status
//!
//! Node set includes math/SDF/noise, `Curve`, `Image2D`, and `Expression`.
//! Range analysis is still conservative for hard nodes.

pub mod expression_node;
pub mod function;
pub mod generator_graph;
pub mod image;
pub mod runtime;
pub mod sphere_bake;

pub use function::{
    auto_connect_of_port, is_valid_identifier, lower, lower_everything, node_input_autoconnect,
    node_input_count, node_input_name, node_matches_port, node_output_count, node_output_name,
    node_type, node_type_id_from_name, AutoConnect, Category, FunctionError, FunctionNode,
    FunctionResolver, GraphFunction, IoPort, NodeTypeSpec, ParamDefault, ParamSpec, ParamType,
    ParamValue, PortSpec, NODE_TYPE_COUNT, NULL_NODE_ID,
};
pub use generator_graph::{GraphGenerator, GraphGeneratorSettings};
pub use runtime::{
    expression_inputs_from_spec, graph_to_json, node_kind_from_spec, node_kind_from_spec_full,
    node_kind_from_spec_with_ints, node_kind_to_spec, optional_graph_port, CompiledGraph,
    CompiledScratch, Graph, GraphInputs, GraphNode, GraphNodeId, GraphOutput, GraphParam,
    GraphPort, GraphScratch, ImageFilter, NodeKind, NodeSpec, TopoError, VectorComponent,
};
pub use sphere_bake::{
    bake_sphere_bumpmap, bake_sphere_normalmap, panorama_direction, SphereBakeError,
};
