//! The graph a script edits, as upstream's `VoxelGraphFunction` holds it:
//! typed nodes, connections between their ports, a parameter list per node,
//! and function nodes that stand for other functions.
//!
//! The runtime in [`super::runtime`] evaluates a [`Graph`] of [`NodeKind`]s,
//! each carrying its own input ports. This module holds the editable form and
//! [`lower`]s it into that runtime graph: a function node is expanded where it
//! stands, a relay disappears, an input left unconnected takes its node's
//! default, and an input with an auto-connect hint takes the coordinate it
//! names.
//!
//! The node types are upstream's, in its order, with its names, ports and
//! parameter defaults, and every one of them lowers to what the runtime
//! computes.

use crate::generators::graph::generator_graph::MAX_WEIGHT_OUTPUTS;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use super::expression_node::ExpressionNode;
use super::image::Image2D;
use super::runtime::{Graph, GraphNodeId, GraphPort, ImageFilter, NodeKind, VectorComponent};
use crate::generators::graph::runtime::WarpAxis;
use crate::generators::simple::{Curve, NoiseConfig};
use crate::generators::spot_noise::SpotNoise;

/// One past the last node type: upstream's `NODE_TYPE_COUNT`.
pub const NODE_TYPE_COUNT: u32 = 59;
/// The id of no node: upstream's `ProgramGraph::NULL_ID`.
pub const NULL_NODE_ID: u32 = 0;
/// How deep function nodes may nest before a function counts as calling
/// itself. Upstream's default for that check.
pub const MAX_FUNCTION_DEPTH: u32 = 16;

pub const NODE_CONSTANT: u32 = 0;
pub const NODE_INPUT_X: u32 = 1;
pub const NODE_INPUT_Y: u32 = 2;
pub const NODE_INPUT_Z: u32 = 3;
pub const NODE_OUTPUT_SDF: u32 = 4;
pub const NODE_ADD: u32 = 5;
pub const NODE_SUBTRACT: u32 = 6;
pub const NODE_MULTIPLY: u32 = 7;
pub const NODE_DIVIDE: u32 = 8;
pub const NODE_SIN: u32 = 9;
pub const NODE_FLOOR: u32 = 10;
pub const NODE_ABS: u32 = 11;
pub const NODE_SQRT: u32 = 12;
pub const NODE_FRACT: u32 = 13;
pub const NODE_STEPIFY: u32 = 14;
pub const NODE_WRAP: u32 = 15;
pub const NODE_MIN: u32 = 16;
pub const NODE_MAX: u32 = 17;
pub const NODE_DISTANCE_2D: u32 = 18;
pub const NODE_DISTANCE_3D: u32 = 19;
pub const NODE_CLAMP: u32 = 20;
pub const NODE_CLAMP_C: u32 = 21;
pub const NODE_MIX: u32 = 22;
pub const NODE_REMAP: u32 = 23;
pub const NODE_SMOOTHSTEP: u32 = 24;
pub const NODE_CURVE: u32 = 25;
pub const NODE_SELECT: u32 = 26;
pub const NODE_NOISE_2D: u32 = 27;
pub const NODE_NOISE_3D: u32 = 28;
pub const NODE_IMAGE_2D: u32 = 29;
pub const NODE_SDF_PLANE: u32 = 30;
pub const NODE_SDF_BOX: u32 = 31;
pub const NODE_SDF_SPHERE: u32 = 32;
pub const NODE_SDF_TORUS: u32 = 33;
pub const NODE_SDF_PREVIEW: u32 = 34;
pub const NODE_SDF_SPHERE_HEIGHTMAP: u32 = 35;
pub const NODE_SDF_SMOOTH_UNION: u32 = 36;
pub const NODE_SDF_SMOOTH_SUBTRACT: u32 = 37;
pub const NODE_NORMALIZE_3D: u32 = 38;
pub const NODE_FAST_NOISE_2D: u32 = 39;
pub const NODE_FAST_NOISE_3D: u32 = 40;
pub const NODE_FAST_NOISE_GRADIENT_2D: u32 = 41;
pub const NODE_FAST_NOISE_GRADIENT_3D: u32 = 42;
pub const NODE_OUTPUT_WEIGHT: u32 = 43;
pub const NODE_OUTPUT_TYPE: u32 = 44;
pub const NODE_OUTPUT_SINGLE_TEXTURE: u32 = 45;
pub const NODE_EXPRESSION: u32 = 46;
pub const NODE_POWI: u32 = 47;
pub const NODE_POW: u32 = 48;
pub const NODE_INPUT_SDF: u32 = 49;
pub const NODE_COMMENT: u32 = 50;
pub const NODE_FUNCTION: u32 = 51;
pub const NODE_CUSTOM_INPUT: u32 = 52;
pub const NODE_CUSTOM_OUTPUT: u32 = 53;
pub const NODE_RELAY: u32 = 54;
pub const NODE_SPOTS_2D: u32 = 55;
pub const NODE_SPOTS_3D: u32 = 56;
pub const NODE_FAST_NOISE_2_2D: u32 = 57;
pub const NODE_FAST_NOISE_2_3D: u32 = 58;

// ---------------------------------------------------------------------------
// Node types
// ---------------------------------------------------------------------------

/// What a node type is for. Upstream's `Category`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    Input,
    Output,
    Math,
    Convert,
    Generate,
    Sdf,
    Debug,
    Functions,
    Relay,
    Constant,
}

/// Which coordinate an input takes when it is left unconnected on a node
/// that auto-connects its inputs. Upstream's `AutoConnect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoConnect {
    None,
    X,
    Y,
    Z,
}

impl AutoConnect {
    /// The input node type an auto-connect picks, if it picks one.
    pub fn node_type(self) -> Option<u32> {
        match self {
            AutoConnect::None => None,
            AutoConnect::X => Some(NODE_INPUT_X),
            AutoConnect::Y => Some(NODE_INPUT_Y),
            AutoConnect::Z => Some(NODE_INPUT_Z),
        }
    }
}

/// An input port of a node type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortSpec {
    pub name: &'static str,
    /// The value the port takes when nothing is connected to it and the node
    /// sets no other default.
    pub default: f32,
    pub auto_connect: AutoConnect,
}

const fn input(name: &'static str) -> PortSpec {
    PortSpec {
        name,
        default: 0.0,
        auto_connect: AutoConnect::None,
    }
}

const fn input_default(name: &'static str, default: f32) -> PortSpec {
    PortSpec {
        name,
        default,
        auto_connect: AutoConnect::None,
    }
}

const fn input_auto(name: &'static str, auto_connect: AutoConnect) -> PortSpec {
    PortSpec {
        name,
        default: 0.0,
        auto_connect,
    }
}

/// The kind of value a parameter holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamType {
    Float,
    Int,
    Text,
    Resource {
        /// The class upstream names for the parameter.
        class: &'static str,
    },
}

/// The value a parameter starts with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamDefault {
    /// Nothing: a resource the node is created without.
    Nil,
    Float(f32),
    Int(i64),
    Text(&'static str),
    /// A resource the host makes an instance of: a curve, a noise.
    Instance,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamSpec {
    pub name: &'static str,
    pub ty: ParamType,
    pub default: ParamDefault,
    pub hidden: bool,
}

const fn param(name: &'static str, ty: ParamType, default: ParamDefault) -> ParamSpec {
    ParamSpec {
        name,
        ty,
        default,
        hidden: false,
    }
}

const fn resource(name: &'static str, class: &'static str, default: ParamDefault) -> ParamSpec {
    ParamSpec {
        name,
        ty: ParamType::Resource { class },
        default,
        hidden: false,
    }
}

/// One node type.
#[derive(Debug, PartialEq)]
pub struct NodeTypeSpec {
    pub name: &'static str,
    pub category: Category,
    pub inputs: &'static [PortSpec],
    pub outputs: &'static [&'static str],
    pub params: &'static [ParamSpec],
}

const fn node_type_spec(
    name: &'static str,
    category: Category,
    inputs: &'static [PortSpec],
    outputs: &'static [&'static str],
    params: &'static [ParamSpec],
) -> NodeTypeSpec {
    NodeTypeSpec {
        name,
        category,
        inputs,
        outputs,
        params,
    }
}

/// Upstream's node types, indexed by type id.
static NODE_TYPES: [NodeTypeSpec; NODE_TYPE_COUNT as usize] = [
    node_type_spec(
        "Constant",
        Category::Constant,
        &[],
        &["value"],
        &[param("value", ParamType::Float, ParamDefault::Float(0.0))],
    ),
    node_type_spec("InputX", Category::Input, &[], &["x"], &[]),
    node_type_spec("InputY", Category::Input, &[], &["y"], &[]),
    node_type_spec("InputZ", Category::Input, &[], &["z"], &[]),
    node_type_spec(
        "OutputSDF",
        Category::Output,
        &[input_auto("sdf", AutoConnect::Y)],
        &["_out"],
        &[],
    ),
    node_type_spec(
        "Add",
        Category::Math,
        &[input("a"), input("b")],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Subtract",
        Category::Math,
        &[input("a"), input("b")],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Multiply",
        Category::Math,
        &[input("a"), input("b")],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Divide",
        Category::Math,
        &[input("a"), input_default("b", 1.0)],
        &["out"],
        &[],
    ),
    node_type_spec("Sin", Category::Convert, &[input("x")], &["out"], &[]),
    node_type_spec("Floor", Category::Convert, &[input("x")], &["out"], &[]),
    node_type_spec("Abs", Category::Convert, &[input("x")], &["out"], &[]),
    node_type_spec("Sqrt", Category::Convert, &[input("x")], &["out"], &[]),
    node_type_spec("Fract", Category::Convert, &[input("x")], &["out"], &[]),
    node_type_spec(
        "Stepify",
        Category::Convert,
        &[input("x"), input_default("step", 1.0)],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Wrap",
        Category::Math,
        &[input("x"), input_default("length", 1.0)],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Min",
        Category::Math,
        &[input("a"), input("b")],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Max",
        Category::Math,
        &[input("a"), input("b")],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Distance2D",
        Category::Math,
        &[
            input("x0"),
            input("y0"),
            input_auto("x1", AutoConnect::X),
            input_auto("y1", AutoConnect::Z),
        ],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Distance3D",
        Category::Math,
        &[
            input("x0"),
            input("y0"),
            input("z0"),
            input_auto("x1", AutoConnect::X),
            input_auto("y1", AutoConnect::Y),
            input_auto("z1", AutoConnect::Z),
        ],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Clamp",
        Category::Convert,
        &[
            input("x"),
            input_default("min", -1.0),
            input_default("max", 1.0),
        ],
        &["out"],
        &[],
    ),
    node_type_spec(
        "ClampC",
        Category::Convert,
        &[input("x")],
        &["out"],
        &[
            param("min", ParamType::Float, ParamDefault::Float(-1.0)),
            param("max", ParamType::Float, ParamDefault::Float(1.0)),
        ],
    ),
    node_type_spec(
        "Mix",
        Category::Convert,
        &[input("a"), input("b"), input("ratio")],
        &["out"],
        &[],
    ),
    node_type_spec(
        "Remap",
        Category::Convert,
        &[input("x")],
        &["out"],
        &[
            param("min0", ParamType::Float, ParamDefault::Float(-1.0)),
            param("max0", ParamType::Float, ParamDefault::Float(1.0)),
            param("min1", ParamType::Float, ParamDefault::Float(-1.0)),
            param("max1", ParamType::Float, ParamDefault::Float(1.0)),
        ],
    ),
    node_type_spec(
        "Smoothstep",
        Category::Convert,
        &[input("x")],
        &["out"],
        &[
            param("edge0", ParamType::Float, ParamDefault::Float(0.0)),
            param("edge1", ParamType::Float, ParamDefault::Float(1.0)),
        ],
    ),
    node_type_spec(
        "Curve",
        Category::Convert,
        &[input("x")],
        &["out"],
        &[resource("curve", "Curve", ParamDefault::Instance)],
    ),
    node_type_spec(
        "Select",
        Category::Convert,
        &[input("a"), input("b"), input("t")],
        &["out"],
        &[param(
            "threshold",
            ParamType::Float,
            ParamDefault::Float(0.0),
        )],
    ),
    node_type_spec(
        "Noise2D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Z),
        ],
        &["out"],
        &[resource("noise", "Noise", ParamDefault::Instance)],
    ),
    node_type_spec(
        "Noise3D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Y),
            input_auto("z", AutoConnect::Z),
        ],
        &["out"],
        &[resource("noise", "Noise", ParamDefault::Instance)],
    ),
    node_type_spec(
        "Image",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Z),
        ],
        &["out"],
        &[
            resource("image", "Image", ParamDefault::Nil),
            param("filter", ParamType::Int, ParamDefault::Int(0)),
        ],
    ),
    node_type_spec(
        "SdfPlane",
        Category::Sdf,
        &[input_auto("y", AutoConnect::Y), input("height")],
        &["sdf"],
        &[],
    ),
    node_type_spec(
        "SdfBox",
        Category::Sdf,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Y),
            input_auto("z", AutoConnect::Z),
        ],
        &["sdf"],
        &[
            param("size_x", ParamType::Float, ParamDefault::Float(10.0)),
            param("size_y", ParamType::Float, ParamDefault::Float(10.0)),
            param("size_z", ParamType::Float, ParamDefault::Float(10.0)),
        ],
    ),
    node_type_spec(
        "SdfSphere",
        Category::Sdf,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Y),
            input_auto("z", AutoConnect::Z),
            input_default("radius", 1.0),
        ],
        &["sdf"],
        &[],
    ),
    node_type_spec(
        "SdfTorus",
        Category::Sdf,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Y),
            input_auto("z", AutoConnect::Z),
        ],
        &["sdf"],
        &[
            param("radius1", ParamType::Float, ParamDefault::Float(16.0)),
            param("radius2", ParamType::Float, ParamDefault::Float(4.0)),
        ],
    ),
    node_type_spec(
        "SdfPreview",
        Category::Debug,
        &[input("value")],
        &[],
        &[
            param("min_value", ParamType::Float, ParamDefault::Float(-1.0)),
            param("max_value", ParamType::Float, ParamDefault::Float(1.0)),
            param(
                "fraction_period",
                ParamType::Float,
                ParamDefault::Float(10.0),
            ),
            param("mode", ParamType::Int, ParamDefault::Int(0)),
        ],
    ),
    node_type_spec(
        "SdfSphereHeightmap",
        Category::Sdf,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Y),
            input_auto("z", AutoConnect::Z),
        ],
        &["sdf"],
        &[
            resource("image", "Image", ParamDefault::Nil),
            param("radius", ParamType::Float, ParamDefault::Float(10.0)),
            param("factor", ParamType::Float, ParamDefault::Float(1.0)),
        ],
    ),
    node_type_spec(
        "SdfSmoothUnion",
        Category::Sdf,
        &[input("a"), input("b")],
        &["sdf"],
        &[param(
            "smoothness",
            ParamType::Float,
            ParamDefault::Float(0.0),
        )],
    ),
    node_type_spec(
        "SdfSmoothSubtract",
        Category::Sdf,
        &[input("a"), input("b")],
        &["sdf"],
        &[param(
            "smoothness",
            ParamType::Float,
            ParamDefault::Float(0.0),
        )],
    ),
    node_type_spec(
        "Normalize",
        Category::Math,
        &[
            input_default("x", 1.0),
            input_default("y", 1.0),
            input_default("z", 1.0),
        ],
        &["nx", "ny", "nz", "len"],
        &[],
    ),
    node_type_spec(
        "FastNoise2D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Z),
        ],
        &["out"],
        &[resource(
            "noise",
            "ZN_FastNoiseLite",
            ParamDefault::Instance,
        )],
    ),
    node_type_spec(
        "FastNoise3D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Y),
            input_auto("z", AutoConnect::Z),
        ],
        &["out"],
        &[resource(
            "noise",
            "ZN_FastNoiseLite",
            ParamDefault::Instance,
        )],
    ),
    node_type_spec(
        "FastNoiseGradient2D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Z),
        ],
        &["out_x", "out_y"],
        &[resource(
            "noise",
            "ZN_FastNoiseLiteGradient",
            ParamDefault::Instance,
        )],
    ),
    node_type_spec(
        "FastNoiseGradient3D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Y),
            input_auto("z", AutoConnect::Z),
        ],
        &["out_x", "out_y", "out_z"],
        &[resource(
            "noise",
            "ZN_FastNoiseLiteGradient",
            ParamDefault::Instance,
        )],
    ),
    node_type_spec(
        "OutputWeight",
        Category::Output,
        &[input("weight")],
        &["_out"],
        &[param("layer", ParamType::Int, ParamDefault::Int(0))],
    ),
    node_type_spec(
        "OutputType",
        Category::Output,
        &[input("type")],
        &["_out"],
        &[],
    ),
    node_type_spec(
        "OutputSingleTexture",
        Category::Output,
        &[input("index")],
        &["_out"],
        &[],
    ),
    node_type_spec(
        "Expression",
        Category::Math,
        &[],
        &["out"],
        &[param(
            "expression",
            ParamType::Text,
            ParamDefault::Text("0"),
        )],
    ),
    node_type_spec(
        "Powi",
        Category::Math,
        &[input("x")],
        &["out"],
        &[param("power", ParamType::Int, ParamDefault::Int(2))],
    ),
    node_type_spec(
        "Pow",
        Category::Math,
        &[input("x"), input_default("p", 2.0)],
        &["out"],
        &[],
    ),
    node_type_spec("InputSDF", Category::Input, &[], &["sdf"], &[]),
    node_type_spec(
        "Comment",
        Category::Debug,
        &[],
        &[],
        &[param("text", ParamType::Text, ParamDefault::Text(""))],
    ),
    NodeTypeSpec {
        name: "Function",
        category: Category::Functions,
        inputs: &[],
        outputs: &[],
        params: &[ParamSpec {
            name: "_function",
            ty: ParamType::Resource {
                class: "VoxelGraphFunction",
            },
            default: ParamDefault::Nil,
            hidden: true,
        }],
    },
    node_type_spec("CustomInput", Category::Input, &[], &["value"], &[]),
    node_type_spec(
        "CustomOutput",
        Category::Output,
        &[input("value")],
        &["_out"],
        &[],
    ),
    node_type_spec("Relay", Category::Relay, &[input("in")], &["out"], &[]),
    node_type_spec(
        "Spots2D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Z),
            input_default("spot_radius", 5.0),
        ],
        &["out"],
        &[
            param("seed", ParamType::Int, ParamDefault::Int(42)),
            param("cell_size", ParamType::Float, ParamDefault::Float(32.0)),
            param("jitter", ParamType::Float, ParamDefault::Float(0.9)),
        ],
    ),
    node_type_spec(
        "Spots3D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Y),
            input_auto("z", AutoConnect::Z),
            input_default("spot_radius", 5.0),
        ],
        &["out"],
        &[
            param("seed", ParamType::Int, ParamDefault::Int(42)),
            param("cell_size", ParamType::Float, ParamDefault::Float(32.0)),
            param("jitter", ParamType::Float, ParamDefault::Float(0.9)),
        ],
    ),
    node_type_spec(
        "FastNoise2_2D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Z),
        ],
        &["out"],
        &[resource("noise", "FastNoise2", ParamDefault::Instance)],
    ),
    node_type_spec(
        "FastNoise2_3D",
        Category::Generate,
        &[
            input_auto("x", AutoConnect::X),
            input_auto("y", AutoConnect::Y),
            input_auto("z", AutoConnect::Z),
        ],
        &["out"],
        &[resource("noise", "FastNoise2", ParamDefault::Instance)],
    ),
];

/// The node type with this id.
pub fn node_type(type_id: u32) -> Option<&'static NodeTypeSpec> {
    NODE_TYPES.get(type_id as usize)
}

/// The id of the node type upstream names `name`.
pub fn node_type_id_from_name(name: &str) -> Option<u32> {
    NODE_TYPES
        .iter()
        .position(|spec| spec.name == name)
        .map(|index| index as u32)
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// What a parameter holds.
#[derive(Clone, Debug)]
pub enum ParamValue {
    Nil,
    Float(f32),
    Int(i64),
    Text(String),
    Curve(Arc<Curve>),
    Noise(Arc<NoiseConfig>),
    /// The domain warp of a gradient node, upstream's `ZN_FastNoiseLiteGradient`.
    Warp(Arc<crate::generators::noise::WarpConfig>),
    Image(Arc<Image2D>),
    /// A function node's function, by the handle the host resolves through
    /// [`FunctionResolver`].
    Function(u64),
}

impl PartialEq for ParamValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (ParamValue::Nil, ParamValue::Nil) => true,
            (ParamValue::Float(a), ParamValue::Float(b)) => a.to_bits() == b.to_bits(),
            (ParamValue::Int(a), ParamValue::Int(b)) => a == b,
            (ParamValue::Text(a), ParamValue::Text(b)) => a == b,
            (ParamValue::Curve(a), ParamValue::Curve(b)) => Arc::ptr_eq(a, b),
            (ParamValue::Noise(a), ParamValue::Noise(b)) => Arc::ptr_eq(a, b) || a == b,
            (ParamValue::Warp(a), ParamValue::Warp(b)) => Arc::ptr_eq(a, b) || a == b,
            (ParamValue::Image(a), ParamValue::Image(b)) => Arc::ptr_eq(a, b),
            (ParamValue::Function(a), ParamValue::Function(b)) => a == b,
            _ => false,
        }
    }
}

/// One input or output of a function: which node type it stands for, how it
/// is named when several of them share a type, and what it is called.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IoPort {
    pub type_id: u32,
    pub name: String,
    /// Which of several ports of one type this is: the layer of an
    /// `OutputWeight`.
    pub sub_index: u32,
}

impl IoPort {
    pub fn new(type_id: u32, name: impl Into<String>, sub_index: u32) -> Self {
        Self {
            type_id,
            name: name.into(),
            sub_index,
        }
    }

    /// Whether the port is a `CustomInput` or `CustomOutput`, which a name
    /// alone tells apart.
    pub fn is_custom(&self) -> bool {
        self.type_id == NODE_CUSTOM_INPUT || self.type_id == NODE_CUSTOM_OUTPUT
    }

    /// Whether two ports stand for the same thing: a custom port by name,
    /// any other by type and index.
    pub fn same(&self, other: &IoPort) -> bool {
        if self.is_custom() {
            self.name == other.name
        } else {
            self.type_id == other.type_id && self.sub_index == other.sub_index
        }
    }
}

/// The auto-connect hint a function's input definition gives the input of a
/// function node that stands for it.
pub fn auto_connect_of_port(port: &IoPort) -> AutoConnect {
    if port.is_custom() {
        return AutoConnect::None;
    }
    match port.type_id {
        NODE_INPUT_X => AutoConnect::X,
        NODE_INPUT_Y => AutoConnect::Y,
        NODE_INPUT_Z => AutoConnect::Z,
        _ => AutoConnect::None,
    }
}

/// A node of the editable graph.
#[derive(Clone, Debug)]
pub struct FunctionNode {
    pub id: u32,
    pub type_id: u32,
    pub gui_position: [f32; 2],
    pub gui_size: [f32; 2],
    pub name: String,
    pub params: Vec<ParamValue>,
    /// The value each input takes when nothing is connected to it.
    pub default_inputs: Vec<f32>,
    /// Whether an unconnected input with an auto-connect hint takes the
    /// coordinate it names.
    pub autoconnect: bool,
    /// The names of the inputs a node adds to its type's: the variables of an
    /// expression, the inputs of a function.
    pub input_names: Vec<String>,
    /// The auto-connect hints of a function node's inputs.
    pub input_autoconnect: Vec<AutoConnect>,
    /// The names of a function node's outputs.
    pub output_names: Vec<String>,
    /// When the node came from the port's first graph model, whose ids name a
    /// node and not one of its outputs: the output its id stood for.
    pub legacy_output: u32,
}

impl FunctionNode {
    fn new(id: u32, type_id: u32, spec: &NodeTypeSpec, position: [f32; 2]) -> Self {
        Self {
            id,
            type_id,
            gui_position: position,
            gui_size: [0.0, 0.0],
            name: String::new(),
            params: spec
                .params
                .iter()
                .map(|param| match param.default {
                    ParamDefault::Float(value) => ParamValue::Float(value),
                    ParamDefault::Int(value) => ParamValue::Int(value),
                    ParamDefault::Text(value) => ParamValue::Text(value.to_owned()),
                    ParamDefault::Nil | ParamDefault::Instance => ParamValue::Nil,
                })
                .collect(),
            default_inputs: spec.inputs.iter().map(|port| port.default).collect(),
            autoconnect: spec
                .inputs
                .iter()
                .any(|port| port.auto_connect != AutoConnect::None),
            input_names: Vec::new(),
            input_autoconnect: Vec::new(),
            output_names: Vec::new(),
            legacy_output: 0,
        }
    }
}

/// A wire from one node's output to another node's input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Connection {
    pub src_node: u32,
    pub src_port: u32,
    pub dst_node: u32,
    pub dst_port: u32,
}

/// An error about a graph: what went wrong, and the node it is about when it
/// is about one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionError {
    pub node_id: Option<u32>,
    pub message: String,
}

impl FunctionError {
    pub fn new(node_id: Option<u32>, message: impl Into<String>) -> Self {
        Self {
            node_id,
            message: message.into(),
        }
    }
}

impl fmt::Display for FunctionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.node_id {
            Some(node_id) => write!(f, "node {}: {}", node_id, self.message),
            None => f.write_str(&self.message),
        }
    }
}

/// Where a function node finds the function it stands for. The host gives each
/// function a handle; [`lower`] asks for a snapshot of one by that handle.
pub trait FunctionResolver {
    fn resolve(&self, handle: u64) -> Option<Arc<GraphFunction>>;
}

/// A resolver that knows no function, for graphs without function nodes.
pub struct NoFunctions;

impl FunctionResolver for NoFunctions {
    fn resolve(&self, _handle: u64) -> Option<Arc<GraphFunction>> {
        None
    }
}

/// The editable graph: nodes in id order, the wires between them, and the
/// inputs and outputs the function has when another graph calls it.
#[derive(Clone, Debug, Default)]
pub struct GraphFunction {
    nodes: Vec<FunctionNode>,
    connections: Vec<Connection>,
    /// The id the next node without an explicit id takes. Upstream's ids
    /// start at 1, since 0 is no node.
    next_node_id: u32,
    inputs: Vec<IoPort>,
    outputs: Vec<IoPort>,
}

/// How many inputs a node has: its type's, or the ones it names.
pub fn node_input_count(node: &FunctionNode) -> usize {
    if matches!(node.type_id, NODE_EXPRESSION | NODE_FUNCTION) {
        node.input_names.len()
    } else {
        node_type(node.type_id).map_or(0, |spec| spec.inputs.len())
    }
}

/// How many outputs a node has: its type's, or the ones it names.
pub fn node_output_count(node: &FunctionNode) -> usize {
    if node.type_id == NODE_FUNCTION {
        node.output_names.len()
    } else {
        node_type(node.type_id).map_or(0, |spec| spec.outputs.len())
    }
}

/// The name of one of a node's inputs.
pub fn node_input_name(node: &FunctionNode, index: usize) -> Option<&str> {
    if matches!(node.type_id, NODE_EXPRESSION | NODE_FUNCTION) {
        node.input_names.get(index).map(String::as_str)
    } else {
        node_type(node.type_id)
            .and_then(|spec| spec.inputs.get(index))
            .map(|port| port.name)
    }
}

/// The name of one of a node's outputs.
pub fn node_output_name(node: &FunctionNode, index: usize) -> Option<&str> {
    if node.type_id == NODE_FUNCTION {
        node.output_names.get(index).map(String::as_str)
    } else {
        node_type(node.type_id)
            .and_then(|spec| spec.outputs.get(index))
            .copied()
    }
}

/// The auto-connect hint of one of a node's inputs.
pub fn node_input_autoconnect(node: &FunctionNode, index: usize) -> AutoConnect {
    match node.type_id {
        NODE_FUNCTION => node
            .input_autoconnect
            .get(index)
            .copied()
            .unwrap_or(AutoConnect::None),
        NODE_EXPRESSION => AutoConnect::None,
        _ => node_type(node.type_id)
            .and_then(|spec| spec.inputs.get(index))
            .map_or(AutoConnect::None, |port| port.auto_connect),
    }
}

/// Whether a node is the one an input or output definition stands for.
pub fn node_matches_port(node: &FunctionNode, port: &IoPort) -> bool {
    if node.type_id != port.type_id {
        return false;
    }
    if port.is_custom() {
        return port.name == node.name;
    }
    if node.type_id == NODE_OUTPUT_WEIGHT {
        return match node.params.first() {
            Some(ParamValue::Int(layer)) => *layer == i64::from(port.sub_index),
            _ => port.sub_index == 0,
        };
    }
    true
}

pub use super::expression_node::is_valid_identifier;

fn new_function_node(id: u32, type_id: u32, position: [f32; 2]) -> FunctionNode {
    match node_type(type_id) {
        Some(spec) => FunctionNode::new(id, type_id, spec, position),
        None => FunctionNode {
            id,
            type_id,
            gui_position: position,
            gui_size: [0.0, 0.0],
            name: String::new(),
            params: Vec::new(),
            default_inputs: Vec::new(),
            autoconnect: false,
            input_names: Vec::new(),
            input_autoconnect: Vec::new(),
            output_names: Vec::new(),
            legacy_output: 0,
        },
    }
}

/// The input or output a node of an input or output type stands for.
fn port_of_node(node: &FunctionNode) -> Option<IoPort> {
    let spec = node_type(node.type_id)?;
    match node.type_id {
        NODE_CUSTOM_INPUT | NODE_CUSTOM_OUTPUT => {
            Some(IoPort::new(node.type_id, node.name.clone(), 0))
        }
        NODE_OUTPUT_WEIGHT => {
            let layer = match node.params.first() {
                Some(ParamValue::Int(layer)) => *layer,
                _ => 0,
            };
            let output = *spec.outputs.first()?;
            Some(IoPort::new(
                node.type_id,
                format!("{output}_{layer}"),
                layer.max(0) as u32,
            ))
        }
        _ if spec.category == Category::Input => {
            Some(IoPort::new(node.type_id, *spec.outputs.first()?, 0))
        }
        _ if spec.category == Category::Output => {
            Some(IoPort::new(node.type_id, spec.inputs.first()?.name, 0))
        }
        _ => None,
    }
}

/// Sort as upstream picks definitions: the typed ports first, by type and
/// index, then the custom ones by name.
fn compare_ports(a: &IoPort, b: &IoPort) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a.is_custom(), b.is_custom()) {
        (true, true) => a.name.cmp(&b.name),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => (a.type_id, a.sub_index).cmp(&(b.type_id, b.sub_index)),
    }
}

impl GraphFunction {
    pub fn new() -> Self {
        Self {
            next_node_id: 1,
            ..Default::default()
        }
    }

    /// Remove every node and wire. The input and output definitions stay.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.connections.clear();
        self.next_node_id = 1;
    }

    pub fn nodes(&self) -> &[FunctionNode] {
        &self.nodes
    }

    pub fn node(&self, id: u32) -> Option<&FunctionNode> {
        self.position(id).ok().map(|index| &self.nodes[index])
    }

    /// The node with this id, to change it.
    pub fn node_mut(&mut self, id: u32) -> Option<&mut FunctionNode> {
        let index = self.position(id).ok()?;
        self.nodes.get_mut(index)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// The id every node would take next when given none.
    pub fn next_node_id(&self) -> u32 {
        self.next_node_id
    }

    pub fn connections(&self) -> &[Connection] {
        &self.connections
    }

    /// The wire that feeds one input of a node, if any.
    pub fn connection_to(&self, node_id: u32, input_index: u32) -> Option<Connection> {
        self.connections
            .iter()
            .copied()
            .find(|c| c.dst_node == node_id && c.dst_port == input_index)
    }

    pub fn input_definitions(&self) -> &[IoPort] {
        &self.inputs
    }

    pub fn output_definitions(&self) -> &[IoPort] {
        &self.outputs
    }

    /// Set the inputs the function has when another graph calls it. Each must
    /// be of an input type, and no two may stand for the same thing.
    pub fn set_input_definitions(&mut self, ports: Vec<IoPort>) -> Result<(), FunctionError> {
        Self::validate_definitions(&ports, Category::Input)?;
        self.inputs = ports;
        Ok(())
    }

    /// Set the outputs the function has when another graph calls it. Each
    /// must be of an output type, and no two may stand for the same thing.
    pub fn set_output_definitions(&mut self, ports: Vec<IoPort>) -> Result<(), FunctionError> {
        Self::validate_definitions(&ports, Category::Output)?;
        self.outputs = ports;
        Ok(())
    }

    fn validate_definitions(ports: &[IoPort], category: Category) -> Result<(), FunctionError> {
        for (index, port) in ports.iter().enumerate() {
            let right_type = node_type(port.type_id)
                .map(|spec| spec.category == category)
                .unwrap_or(false);
            if !right_type {
                return Err(FunctionError::new(
                    None,
                    format!(
                        "{} is not an {} type",
                        port.type_id,
                        category_name(category)
                    ),
                ));
            }
            if ports[..index].iter().any(|other| port.same(other)) {
                return Err(FunctionError::new(
                    None,
                    format!(
                        "Two {} definitions stand for the same port",
                        category_name(category)
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Choose the inputs and outputs from what the graph uses: every input
    /// and output node in it, and every coordinate an auto-connecting input
    /// would take.
    pub fn auto_pick_inputs_and_outputs(&mut self) {
        let mut inputs: Vec<IoPort> = Vec::new();
        let mut outputs: Vec<IoPort> = Vec::new();
        for node in &self.nodes {
            let Some(spec) = node_type(node.type_id) else {
                continue;
            };
            if matches!(spec.category, Category::Input | Category::Output) {
                let ports = if spec.category == Category::Input {
                    &mut inputs
                } else {
                    &mut outputs
                };
                if let Some(port) = port_of_node(node) {
                    if !ports.iter().any(|other| port.same(other)) {
                        ports.push(port);
                    }
                }
                continue;
            }
            if !node.autoconnect {
                continue;
            }
            for index in 0..node_input_count(node) {
                if self.connection_to(node.id, index as u32).is_some() {
                    continue;
                }
                let Some(axis) = node_input_autoconnect(node, index).node_type() else {
                    continue;
                };
                let name = match axis {
                    NODE_INPUT_X => "x",
                    NODE_INPUT_Y => "y",
                    _ => "z",
                };
                let port = IoPort::new(axis, name, 0);
                if !inputs.iter().any(|other| port.same(other)) {
                    inputs.push(port);
                }
            }
        }
        inputs.sort_by(compare_ports);
        outputs.sort_by(compare_ports);
        self.inputs = inputs;
        self.outputs = outputs;
    }

    fn position(&self, id: u32) -> Result<usize, usize> {
        self.nodes.binary_search_by_key(&id, |node| node.id)
    }

    /// Put a node in the graph, under `requested_id` or the next free one.
    fn insert_node(
        &mut self,
        mut node: FunctionNode,
        requested_id: u32,
    ) -> Result<u32, FunctionError> {
        let id = if requested_id == NULL_NODE_ID {
            self.next_node_id
        } else {
            if self.position(requested_id).is_ok() {
                return Err(FunctionError::new(
                    Some(requested_id),
                    "A node with this ID already exists",
                ));
            }
            requested_id
        };
        if id == u32::MAX {
            return Err(FunctionError::new(None, "No node ID is left"));
        }
        self.next_node_id = self.next_node_id.max(id + 1);
        node.id = id;
        match self.position(id) {
            Ok(_) => Err(FunctionError::new(
                Some(id),
                "A node with this ID already exists",
            )),
            Err(index) => {
                self.nodes.insert(index, node);
                Ok(id)
            }
        }
    }

    /// Add a node of the type `type_id` at `position`. `id` 0 picks the next
    /// free id; another must be free.
    pub fn create_node(
        &mut self,
        type_id: u32,
        position: [f32; 2],
        id: u32,
    ) -> Result<u32, FunctionError> {
        if node_type(type_id).is_none() {
            return Err(FunctionError::new(
                None,
                format!("{type_id} is not a node type"),
            ));
        }
        let mut node = new_function_node(id, type_id, position);
        // A custom input or output that has a definition takes its name.
        if matches!(node.type_id, NODE_CUSTOM_INPUT | NODE_CUSTOM_OUTPUT) {
            let definitions = if node.type_id == NODE_CUSTOM_INPUT {
                &self.inputs
            } else {
                &self.outputs
            };
            if let Some(port) = definitions.iter().find(|port| port.is_custom()) {
                node.name = port.name.clone();
            }
        }
        self.insert_node(node, id)
    }

    /// Whether a node calling the function `handle` stands for may be added,
    /// and that function as the node will see it. The call is refused when it
    /// is the function `self_handle` stands for, or when that function
    /// already calls it, however deep. Nothing is changed, so a caller may
    /// run this before it locks the function, and read the others meanwhile.
    pub fn prepare_function_node(
        &self,
        self_handle: Option<u64>,
        handle: u64,
        resolver: &dyn FunctionResolver,
    ) -> Result<Arc<GraphFunction>, FunctionError> {
        if Some(handle) == self_handle {
            return Err(FunctionError::new(None, "Cannot add function to itself"));
        }
        let function = resolve_function(handle, resolver)
            .ok_or_else(|| FunctionError::new(None, "Cannot add null function"))?;
        if self_handle
            .is_some_and(|own| function.contains_reference_to(own, resolver, MAX_FUNCTION_DEPTH))
        {
            return Err(FunctionError::new(
                None,
                "Cannot add function indirectly referencing itself",
            ));
        }
        Ok(function)
    }

    /// Add a node calling the function `prepare_function_node` answered for.
    /// No other function is read here.
    pub fn add_function_node(
        &mut self,
        function: Arc<GraphFunction>,
        handle: u64,
        position: [f32; 2],
        id: u32,
    ) -> Result<u32, FunctionError> {
        let id = self.create_node(NODE_FUNCTION, position, id)?;
        let node = self.node_mut(id).ok_or_else(|| {
            FunctionError::new(Some(id), "No node was found with the specified ID")
        })?;
        setup_function(node, &function, handle);
        Ok(id)
    }

    /// Add a node that calls the function `handle` stands for: the two steps
    /// above, one after the other.
    pub fn create_function_node(
        &mut self,
        self_handle: Option<u64>,
        handle: u64,
        position: [f32; 2],
        id: u32,
        resolver: &dyn FunctionResolver,
    ) -> Result<u32, FunctionError> {
        let function = self.prepare_function_node(self_handle, handle, resolver)?;
        self.add_function_node(function, handle, position, id)
    }

    /// Make a function node call the function `resolve_function` answered for.
    /// No other function is read here. A call that would make a cycle is
    /// refused when the graph is lowered, not here.
    pub fn set_node_function(
        &mut self,
        node_id: u32,
        function: Arc<GraphFunction>,
        handle: u64,
    ) -> Result<(), FunctionError> {
        let node = self.node(node_id).ok_or_else(|| missing_node(node_id))?;
        if node.type_id != NODE_FUNCTION {
            return Err(FunctionError::new(
                Some(node_id),
                "The node is not a Function node",
            ));
        }
        // The same function again leaves the ports and defaults as they are.
        if node.params.first() == Some(&ParamValue::Function(handle)) {
            return Ok(());
        }
        if let Some(node) = self.node_mut(node_id) {
            setup_function(node, &function, handle);
        }
        Ok(())
    }

    /// Whether one of this function's nodes calls `target`, or calls a
    /// function that does, down to `max_recursion` levels.
    pub fn contains_reference_to(
        &self,
        target: u64,
        resolver: &dyn FunctionResolver,
        max_recursion: u32,
    ) -> bool {
        if max_recursion == 0 {
            return true;
        }
        for node in &self.nodes {
            if node.type_id != NODE_FUNCTION {
                continue;
            }
            let ParamValue::Function(handle) = node.params[0] else {
                continue;
            };
            let Some(function) = resolver.resolve(handle) else {
                continue;
            };
            if handle == target
                || function.contains_reference_to(target, resolver, max_recursion - 1)
            {
                return true;
            }
        }
        false
    }

    /// Remove a node and every wire that reached it or left it.
    pub fn remove_node(&mut self, node_id: u32) -> Result<(), FunctionError> {
        let index = self.position(node_id).map_err(|_| missing_node(node_id))?;
        self.nodes.remove(index);
        self.connections
            .retain(|c| c.src_node != node_id && c.dst_node != node_id);
        Ok(())
    }

    pub fn has_node(&self, node_id: u32) -> bool {
        self.node(node_id).is_some()
    }

    /// Whether a node has an output port with this index.
    pub fn is_output_port_valid(&self, node_id: u32, port_index: u32) -> bool {
        self.node(node_id)
            .is_some_and(|node| (port_index as usize) < node_output_count(node))
    }

    /// Whether a node has an input port with this index.
    pub fn is_input_port_valid(&self, node_id: u32, port_index: u32) -> bool {
        self.node(node_id)
            .is_some_and(|node| (port_index as usize) < node_input_count(node))
    }

    /// Whether a path of wires leads from one node to another.
    fn has_path(&self, from: u32, to: u32) -> bool {
        let mut to_visit = vec![from];
        let mut visited: Vec<u32> = Vec::new();
        while let Some(node_id) = to_visit.pop() {
            if visited.contains(&node_id) {
                continue;
            }
            visited.push(node_id);
            for connection in &self.connections {
                if connection.src_node != node_id {
                    continue;
                }
                if connection.dst_node == to {
                    return true;
                }
                if !visited.contains(&connection.dst_node) {
                    to_visit.push(connection.dst_node);
                }
            }
        }
        false
    }

    /// Whether a wire can go from one node's output to another node's input:
    /// no such wire yet, no node into itself, no loop, the input still free,
    /// and not out of an output node.
    pub fn can_connect(&self, src_node: u32, src_port: u32, dst_node: u32, dst_port: u32) -> bool {
        self.check_connection(src_node, src_port, dst_node, dst_port)
            .is_ok()
    }

    fn check_connection(
        &self,
        src_node: u32,
        src_port: u32,
        dst_node: u32,
        dst_port: u32,
    ) -> Result<(), FunctionError> {
        if !self.is_output_port_valid(src_node, src_port) {
            return Err(FunctionError::new(
                Some(src_node),
                "Source port doesn't exist",
            ));
        }
        if !self.is_input_port_valid(dst_node, dst_port) {
            return Err(FunctionError::new(
                Some(dst_node),
                "Destination port doesn't exist",
            ));
        }
        let is_output = |node_id: u32| {
            self.node(node_id).is_some_and(|node| {
                node_type(node.type_id).is_some_and(|spec| spec.category == Category::Output)
            })
        };
        if is_output(src_node) {
            return Err(FunctionError::new(
                Some(src_node),
                "An output node cannot be connected from",
            ));
        }
        if self.connections.contains(&Connection {
            src_node,
            src_port,
            dst_node,
            dst_port,
        }) {
            return Err(FunctionError::new(
                None,
                "These ports are already connected",
            ));
        }
        if src_node == dst_node {
            return Err(FunctionError::new(
                Some(src_node),
                "A node cannot be connected to itself",
            ));
        }
        if self.has_path(dst_node, src_node) {
            return Err(FunctionError::new(
                Some(src_node),
                "This connection would create a cycle",
            ));
        }
        if self.connection_to(dst_node, dst_port).is_some() {
            return Err(FunctionError::new(
                Some(dst_node),
                "The destination node's port is already connected",
            ));
        }
        Ok(())
    }

    /// Wire one node's output to another node's input.
    pub fn add_connection(
        &mut self,
        src_node: u32,
        src_port: u32,
        dst_node: u32,
        dst_port: u32,
    ) -> Result<(), FunctionError> {
        self.check_connection(src_node, src_port, dst_node, dst_port)?;
        self.connections.push(Connection {
            src_node,
            src_port,
            dst_node,
            dst_port,
        });
        Ok(())
    }

    /// Remove the wire from one node's output to another node's input.
    pub fn remove_connection(
        &mut self,
        src_node: u32,
        src_port: u32,
        dst_node: u32,
        dst_port: u32,
    ) -> Result<(), FunctionError> {
        if !self.is_output_port_valid(src_node, src_port) {
            return Err(FunctionError::new(
                Some(src_node),
                "Source port doesn't exist",
            ));
        }
        if !self.is_input_port_valid(dst_node, dst_port) {
            return Err(FunctionError::new(
                Some(dst_node),
                "Destination port doesn't exist",
            ));
        }
        let connection = Connection {
            src_node,
            src_port,
            dst_node,
            dst_port,
        };
        let index = self
            .connections
            .iter()
            .position(|c| *c == connection)
            .ok_or_else(|| FunctionError::new(None, "These ports are not connected"))?;
        self.connections.remove(index);
        Ok(())
    }

    /// The node with this name, or 0 when none has it.
    pub fn find_node_by_name(&self, name: &str) -> u32 {
        self.nodes
            .iter()
            .find(|node| node.name == name)
            .map_or(NULL_NODE_ID, |node| node.id)
    }

    /// Name a node. Answers whether the name changed.
    pub fn set_node_name(&mut self, node_id: u32, name: String) -> Result<bool, FunctionError> {
        let node = self
            .node_mut(node_id)
            .ok_or_else(|| missing_node(node_id))?;
        if node.name == name {
            return Ok(false);
        }
        node.name = name;
        Ok(true)
    }

    /// The index of a node's parameter with this name.
    pub fn param_index(&self, node_id: u32, name: &str) -> Option<usize> {
        let node = self.node(node_id)?;
        node_type(node.type_id)?
            .params
            .iter()
            .position(|param| param.name == name)
    }

    /// The index of a node's input with this name.
    pub fn input_index(&self, node_id: u32, name: &str) -> Option<usize> {
        let node = self.node(node_id)?;
        (0..node_input_count(node)).find(|&index| node_input_name(node, index) == Some(name))
    }

    /// The index of a node's output with this name.
    pub fn output_index(&self, node_id: u32, name: &str) -> Option<usize> {
        let node = self.node(node_id)?;
        (0..node_output_count(node)).find(|&index| node_output_name(node, index) == Some(name))
    }

    /// Set one of a node's parameters. The value must fit the parameter: a
    /// number for a number, a text for a text, the right resource for one. A
    /// function node's function must be a function.
    pub fn set_node_param(
        &mut self,
        node_id: u32,
        index: usize,
        value: ParamValue,
        resolver: &dyn FunctionResolver,
    ) -> Result<(), FunctionError> {
        let node = self.node(node_id).ok_or_else(|| missing_node(node_id))?;
        if index >= node.params.len() {
            return Err(FunctionError::new(
                Some(node_id),
                "The node has no parameter with this index",
            ));
        }
        if node.params[index] == value {
            return Ok(());
        }
        if node.type_id == NODE_FUNCTION && index == 0 {
            let ParamValue::Function(handle) = value else {
                return Err(FunctionError::new(
                    Some(node_id),
                    "A Function node with a null VoxelGraphFunction reference is not allowed",
                ));
            };
            let function = resolve_function(handle, resolver)
                .ok_or_else(|| FunctionError::new(Some(node_id), "Function resource is invalid"))?;
            if let Some(node) = self.node_mut(node_id) {
                setup_function(node, &function, handle);
            }
            return Ok(());
        }
        let param = node_type(node.type_id).and_then(|spec| spec.params.get(index));
        let Some(param) = param else {
            return Err(FunctionError::new(
                Some(node_id),
                "The node has no parameter with this index",
            ));
        };
        let value = coerce_param(value, param.ty).ok_or_else(|| {
            FunctionError::new(
                Some(node_id),
                format!("The parameter {} takes another kind of value", param.name),
            )
        })?;
        if let Some(node) = self.node_mut(node_id) {
            node.params[index] = value;
        }
        Ok(())
    }

    /// Set one of a node's parameters, by the parameter's name.
    pub fn set_node_param_by_name(
        &mut self,
        node_id: u32,
        name: &str,
        value: ParamValue,
        resolver: &dyn FunctionResolver,
    ) -> Result<(), FunctionError> {
        let index = self.param_index(node_id, name).ok_or_else(|| {
            FunctionError::new(
                Some(node_id),
                format!("The node has no parameter named '{name}'"),
            )
        })?;
        self.set_node_param(node_id, index, value, resolver)
    }

    /// Name the inputs of an expression node. Each name must be an
    /// identifier, no two the same, and nothing may be connected to the node.
    pub fn set_expression_node_inputs(
        &mut self,
        node_id: u32,
        names: Vec<String>,
    ) -> Result<(), FunctionError> {
        let node = self.node(node_id).ok_or_else(|| missing_node(node_id))?;
        if node.type_id != NODE_EXPRESSION {
            return Err(FunctionError::new(
                Some(node_id),
                "The node is not an Expression",
            ));
        }
        for (index, name) in names.iter().enumerate() {
            if !is_valid_identifier(name) {
                return Err(FunctionError::new(
                    Some(node_id),
                    format!("'{name}' is not a valid identifier"),
                ));
            }
            if names[..index].contains(name) {
                return Err(FunctionError::new(
                    Some(node_id),
                    format!("'{name}' names two inputs"),
                ));
            }
        }
        if self.connections.iter().any(|c| c.dst_node == node_id) {
            return Err(FunctionError::new(
                Some(node_id),
                "Cannot change input ports if connections exist, disconnect them first.",
            ));
        }
        if let Some(node) = self.node_mut(node_id) {
            node.default_inputs = vec![0.0; names.len()];
            node.input_names = names;
        }
        Ok(())
    }

    /// Set the value one of a node's inputs takes when nothing is connected
    /// to it.
    pub fn set_node_default_input(
        &mut self,
        node_id: u32,
        index: usize,
        value: f32,
    ) -> Result<(), FunctionError> {
        let node = self
            .node_mut(node_id)
            .ok_or_else(|| missing_node(node_id))?;
        let slot = node.default_inputs.get_mut(index).ok_or_else(|| {
            FunctionError::new(Some(node_id), "The node has no input with this index")
        })?;
        *slot = value;
        Ok(())
    }

    /// Set the value one of a node's inputs takes when nothing is connected
    /// to it, by the input's name.
    pub fn set_node_default_input_by_name(
        &mut self,
        node_id: u32,
        name: &str,
        value: f32,
    ) -> Result<(), FunctionError> {
        let index = self.input_index(node_id, name).ok_or_else(|| {
            FunctionError::new(
                Some(node_id),
                format!("The node has no input named '{name}'"),
            )
        })?;
        self.set_node_default_input(node_id, index, value)
    }

    /// Set whether an unconnected input with an auto-connect hint takes the
    /// coordinate it names.
    pub fn set_node_default_inputs_autoconnect(
        &mut self,
        node_id: u32,
        enabled: bool,
    ) -> Result<(), FunctionError> {
        let node = self
            .node_mut(node_id)
            .ok_or_else(|| missing_node(node_id))?;
        node.autoconnect = enabled;
        Ok(())
    }

    pub fn set_node_gui_position(
        &mut self,
        node_id: u32,
        position: [f32; 2],
    ) -> Result<(), FunctionError> {
        let node = self
            .node_mut(node_id)
            .ok_or_else(|| missing_node(node_id))?;
        node.gui_position = position;
        Ok(())
    }

    pub fn set_node_gui_size(&mut self, node_id: u32, size: [f32; 2]) -> Result<(), FunctionError> {
        let node = self
            .node_mut(node_id)
            .ok_or_else(|| missing_node(node_id))?;
        node.gui_size = size;
        Ok(())
    }

    /// Bring every function node's ports in line with the function it calls,
    /// for the functions whose definitions changed since. Wires to ports that
    /// no longer exist go.
    pub fn update_function_nodes(&mut self, resolver: &dyn FunctionResolver) {
        let ids: Vec<u32> = self
            .nodes
            .iter()
            .filter(|node| node.type_id == NODE_FUNCTION)
            .map(|node| node.id)
            .collect();
        for id in ids {
            let Some(node) = self.node(id) else {
                continue;
            };
            let ParamValue::Function(handle) = node.params[0] else {
                continue;
            };
            let Some(function) = resolver.resolve(handle).map(with_definitions) else {
                continue;
            };
            let input_count = function.inputs.len();
            let output_count = function.outputs.len();
            let stale = node.input_names.len() != input_count
                || node
                    .input_names
                    .iter()
                    .zip(&function.inputs)
                    .any(|(name, port)| *name != port.name)
                || node.output_names.len() != output_count;
            if !stale {
                continue;
            }
            self.connections.retain(|c| {
                (c.dst_node != id || (c.dst_port as usize) < input_count)
                    && (c.src_node != id || (c.src_port as usize) < output_count)
            });
            if let Some(node) = self.node_mut(id) {
                node.default_inputs.resize(input_count, 0.0);
                node.input_names = function
                    .inputs
                    .iter()
                    .map(|port| port.name.clone())
                    .collect();
                node.input_autoconnect = function.inputs.iter().map(auto_connect_of_port).collect();
                node.output_names = function
                    .outputs
                    .iter()
                    .map(|port| port.name.clone())
                    .collect();
            }
        }
    }

    /// Copy every node of `source` into this function, with its wires, moved
    /// by `gui_offset`. With `dst_node_ids`: as many as `source` has nodes,
    /// none twice, none taken here. Without: the nodes take the next free ids.
    pub fn paste_graph_with_pre_generated_ids(
        &mut self,
        source: &GraphFunction,
        dst_node_ids: &[u32],
        gui_offset: [f32; 2],
    ) -> Result<(), FunctionError> {
        if !dst_node_ids.is_empty() {
            if dst_node_ids.len() != source.nodes.len() {
                return Err(FunctionError::new(
                    None,
                    "The destination needs one node ID per node of the graph",
                ));
            }
            for (index, id) in dst_node_ids.iter().enumerate() {
                if dst_node_ids[..index].contains(id) {
                    return Err(FunctionError::new(Some(*id), "A node ID is given twice"));
                }
                if self.has_node(*id) {
                    return Err(FunctionError::new(
                        Some(*id),
                        "A node with this ID already exists",
                    ));
                }
            }
        }
        let mut mapping: HashMap<u32, u32> = HashMap::new();
        for (index, node) in source.nodes.iter().enumerate() {
            let mut copy = node.clone();
            copy.gui_position[0] += gui_offset[0];
            copy.gui_position[1] += gui_offset[1];
            let requested = dst_node_ids.get(index).copied().unwrap_or(NULL_NODE_ID);
            let id = self.insert_node(copy, requested)?;
            mapping.insert(node.id, id);
        }
        for connection in &source.connections {
            if let (Some(&src_node), Some(&dst_node)) = (
                mapping.get(&connection.src_node),
                mapping.get(&connection.dst_node),
            ) {
                // A wire to a port that is taken here is left out, as upstream does.
                let _ = self.add_connection(
                    src_node,
                    connection.src_port,
                    dst_node,
                    connection.dst_port,
                );
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // The port's first graph model
    // -----------------------------------------------------------------

    /// Add one node of the port's first graph model, as `add_node` builds it.
    /// The node takes the id after the last one, and its wires go to the nodes
    /// the ports name. Answers the index the node has in that model.
    pub fn push_legacy(&mut self, kind: &NodeKind) -> Result<u32, String> {
        let draft = legacy_draft(kind)?;
        let index = u32::try_from(self.nodes.len()).map_err(|_| "too many nodes")?;
        let id = index
            .checked_add(1)
            .ok_or_else(|| "too many nodes".to_owned())?;
        let mut node = new_function_node(id, draft.type_id, [0.0; 2]);
        node.params = draft.params;
        node.input_names = draft.input_names;
        // The first model defaults every input to zero but a sphere's radius.
        node.default_inputs = vec![0.0; draft.inputs.len()];
        if draft.type_id == NODE_SDF_SPHERE {
            if let Some(radius) = node.default_inputs.get_mut(3) {
                *radius = 1.0;
            }
        }
        node.autoconnect = false;
        node.legacy_output = draft.source_output;
        for (input_index, port) in draft.inputs.iter().enumerate() {
            let Some(port) = port else {
                continue;
            };
            if !port
                .node
                .checked_add(1)
                .is_some_and(|src| self.has_node(src))
            {
                return Err(format!(
                    "input {input_index} names a node the graph does not hold"
                ));
            }
        }
        self.insert_node(node, id)
            .map_err(|error| error.to_string())?;
        for (input_index, port) in draft.inputs.iter().enumerate() {
            let Some(port) = port else {
                continue;
            };
            let src_node = port.node + 1;
            let output = self
                .node(src_node)
                .filter(|source| source.type_id == NODE_NORMALIZE_3D)
                .map_or(0, |source| source.legacy_output);
            if let Err(error) = self.add_connection(src_node, output, id, input_index as u32) {
                // The node goes as it came: without its wires.
                self.remove_node(id).map_err(|left| left.to_string())?;
                return Err(error.to_string());
            }
        }
        Ok(index)
    }

    /// The graph a function has in the port's first graph model.
    pub fn from_legacy_graph(graph: &Graph) -> Result<Self, String> {
        // A node keeps what its inputs read there when nothing feeds them.
        let mut function = Self::new();
        for (index, node) in graph.nodes().iter().enumerate() {
            let draft = legacy_draft(&node.kind)?;
            let id = u32::try_from(index)
                .map_err(|_| "too many nodes".to_owned())?
                .checked_add(1)
                .ok_or_else(|| "too many nodes".to_owned())?;
            let mut function_node = new_function_node(id, draft.type_id, [0.0; 2]);
            function_node.params = draft.params;
            function_node.input_names = draft.input_names;
            function_node.default_inputs = (0..draft.inputs.len())
                .map(|index| legacy_default_input(&node.kind, index))
                .collect();
            function_node.autoconnect = false;
            function_node.legacy_output = draft.source_output;
            function
                .insert_node(function_node, id)
                .map_err(|error| error.to_string())?;
        }
        let index_of = |node_id: crate::generators::graph::GraphNodeId| {
            graph
                .nodes()
                .iter()
                .position(|node| node.id == node_id)
                .ok_or_else(|| {
                    format!("a port names node {node_id}, which the graph does not hold")
                })
        };
        for (index, node) in graph.nodes().iter().enumerate() {
            let draft = legacy_draft(&node.kind)?;
            for (input_index, port) in draft.inputs.iter().enumerate() {
                let Some(port) = port else {
                    continue;
                };
                let src = index_of(port.node)? as u32 + 1;
                // A wire reads the output its port names, or the one the
                // source node's kind alone stands for.
                let output = match &graph.nodes()[src as usize - 1].kind {
                    NodeKind::Normalize3D { .. } => u32::from(port.output),
                    _ => function.node(src).map_or(0, |source| source.legacy_output),
                };
                function
                    .add_connection(src, output, index as u32 + 1, input_index as u32)
                    .map_err(|error| error.to_string())?;
            }
        }
        Ok(function)
    }
}

/// What the first graph model reads from an input nothing feeds, where that
/// is not zero: the radius of a sphere, 1, and of a spots node, 5.
fn legacy_default_input(kind: &NodeKind, index: usize) -> f32 {
    match kind {
        NodeKind::SdfSphere { .. } if index == 3 => 1.0,
        NodeKind::Spot2D { .. } if index == 2 => 5.0,
        NodeKind::Spot3D { .. } if index == 3 => 5.0,
        _ => 0.0,
    }
}

fn category_name(category: Category) -> &'static str {
    match category {
        Category::Input => "input",
        Category::Output => "output",
        _ => "node",
    }
}

fn missing_node(node_id: u32) -> FunctionError {
    FunctionError::new(Some(node_id), "No node was found with the specified ID")
}

/// Bring `value` to the parameter's kind: an integer is a float parameter's
/// number too. `None` when it is another kind of value altogether.
fn coerce_param(value: ParamValue, ty: ParamType) -> Option<ParamValue> {
    match (value, ty) {
        (ParamValue::Nil, _) => Some(ParamValue::Nil),
        (ParamValue::Float(value), ParamType::Float) => Some(ParamValue::Float(value)),
        (ParamValue::Int(value), ParamType::Float) => Some(ParamValue::Float(value as f32)),
        (ParamValue::Int(value), ParamType::Int) => Some(ParamValue::Int(value)),
        (ParamValue::Float(value), ParamType::Int) => Some(ParamValue::Int(value as i64)),
        (ParamValue::Text(value), ParamType::Text) => Some(ParamValue::Text(value)),
        (ParamValue::Curve(value), ParamType::Resource { class: "Curve" }) => {
            Some(ParamValue::Curve(value))
        }
        (ParamValue::Noise(value), ParamType::Resource { class }) if class.contains("Noise") => {
            Some(ParamValue::Noise(value))
        }
        (ParamValue::Warp(value), ParamType::Resource { class }) if class.contains("Gradient") => {
            Some(ParamValue::Warp(value))
        }
        (ParamValue::Image(value), ParamType::Resource { class: "Image" }) => {
            Some(ParamValue::Image(value))
        }
        (ParamValue::Function(value), ParamType::Resource { class }) => {
            (class == "VoxelGraphFunction").then_some(ParamValue::Function(value))
        }
        _ => None,
    }
}

/// The function a call sees, as a resolver answers it: with the definitions
/// a call needs.
pub fn resolve_function(
    handle: u64,
    resolver: &dyn FunctionResolver,
) -> Option<Arc<GraphFunction>> {
    resolver.resolve(handle).map(with_definitions)
}

/// The function as a call sees it: the one given, with each of its
/// definitions picked from its graph where the function leaves it empty.
/// Upstream picks both anew at every compile, so a definition can never
/// differ from what the graph has; here one set by hand is kept as it is.
fn with_definitions(function: Arc<GraphFunction>) -> Arc<GraphFunction> {
    if !function.inputs.is_empty() && !function.outputs.is_empty() {
        return function;
    }
    let mut picked = (*function).clone();
    picked.auto_pick_inputs_and_outputs();
    if !function.inputs.is_empty() {
        picked.inputs = function.inputs.clone();
    }
    if !function.outputs.is_empty() {
        picked.outputs = function.outputs.clone();
    }
    Arc::new(picked)
}

/// Make a node call `function`: one parameter, the function; as many inputs
/// and outputs as the function has definitions, named after them.
fn setup_function(node: &mut FunctionNode, function: &GraphFunction, handle: u64) {
    node.params = vec![ParamValue::Function(handle)];
    node.default_inputs = vec![0.0; function.inputs.len()];
    node.input_names = function
        .inputs
        .iter()
        .map(|port| port.name.clone())
        .collect();
    node.input_autoconnect = function.inputs.iter().map(auto_connect_of_port).collect();
    node.output_names = function
        .outputs
        .iter()
        .map(|port| port.name.clone())
        .collect();
    node.autoconnect = true;
}

/// A node of the first graph model, as this one holds it.
struct LegacyDraft {
    type_id: u32,
    params: Vec<ParamValue>,
    input_names: Vec<String>,
    inputs: Vec<Option<GraphPort>>,
    /// The output of this node that its id stands for.
    source_output: u32,
}

fn expression_names(expr: &ExpressionNode) -> Vec<String> {
    expr.variable_names().map(str::to_owned).collect()
}

fn float_param(value: f32) -> ParamValue {
    ParamValue::Float(value)
}

fn int_param(value: i64) -> ParamValue {
    ParamValue::Int(value)
}

/// A spots node's parameters as the function holds them.
fn spot_params(spot: SpotNoise) -> Vec<ParamValue> {
    vec![
        int_param(i64::from(spot.seed())),
        float_param(spot.cell_size()),
        float_param(spot.jitter()),
    ]
}

/// One node of the first graph model as this model holds it.
fn legacy_draft(kind: &NodeKind) -> Result<LegacyDraft, String> {
    let single = |type_id: u32, inputs: Vec<Option<GraphPort>>| LegacyDraft {
        type_id,
        params: Vec::new(),
        input_names: Vec::new(),
        inputs,
        source_output: 0,
    };
    Ok(match kind {
        NodeKind::InputX => single(NODE_INPUT_X, vec![]),
        NodeKind::InputY => single(NODE_INPUT_Y, vec![]),
        NodeKind::InputZ => single(NODE_INPUT_Z, vec![]),
        NodeKind::InputSdf => single(NODE_INPUT_SDF, vec![]),
        NodeKind::Constant(value) => LegacyDraft {
            params: vec![float_param(*value)],
            ..single(NODE_CONSTANT, vec![])
        },
        NodeKind::Add { a, b } => single(NODE_ADD, vec![*a, *b]),
        NodeKind::Subtract { a, b } => single(NODE_SUBTRACT, vec![*a, *b]),
        NodeKind::Multiply { a, b } => single(NODE_MULTIPLY, vec![*a, *b]),
        NodeKind::Divide { a, b } => single(NODE_DIVIDE, vec![*a, *b]),
        NodeKind::Min { a, b } => single(NODE_MIN, vec![*a, *b]),
        NodeKind::Max { a, b } => single(NODE_MAX, vec![*a, *b]),
        NodeKind::Sin { a } => single(NODE_SIN, vec![*a]),
        NodeKind::Cos { a } => {
            // The first model has a cosine node; this one writes it as the
            // expression it is.
            let mut draft = single(NODE_EXPRESSION, vec![*a]);
            draft.params = vec![ParamValue::Text("cos(x)".to_owned())];
            draft.input_names = vec!["x".to_owned()];
            draft
        }
        NodeKind::Abs { a } => single(NODE_ABS, vec![*a]),
        NodeKind::Sqrt { a } => single(NODE_SQRT, vec![*a]),
        NodeKind::Floor { a } => single(NODE_FLOOR, vec![*a]),
        NodeKind::Fract { a } => single(NODE_FRACT, vec![*a]),
        NodeKind::Remap {
            a,
            from_start,
            from_end,
            to_start,
            to_end,
        } => LegacyDraft {
            params: vec![
                float_param(*from_start),
                float_param(*from_end),
                float_param(*to_start),
                float_param(*to_end),
            ],
            ..single(NODE_REMAP, vec![*a])
        },
        NodeKind::Pow { a, b } => single(NODE_POW, vec![*a, *b]),
        NodeKind::Distance2D { x0, y0, x1, y1 } => {
            single(NODE_DISTANCE_2D, vec![*x0, *y0, *x1, *y1])
        }
        NodeKind::Distance3D {
            x0,
            y0,
            z0,
            x1,
            y1,
            z1,
        } => single(NODE_DISTANCE_3D, vec![*x0, *y0, *z0, *x1, *y1, *z1]),
        NodeKind::Mix { a, b, t } => single(NODE_MIX, vec![*a, *b, *t]),
        NodeKind::Clamp { a, min_v, max_v } => single(NODE_CLAMP, vec![*a, *min_v, *max_v]),
        NodeKind::Curve { a, curve } => LegacyDraft {
            params: vec![ParamValue::Curve(curve.clone())],
            ..single(NODE_CURVE, vec![*a])
        },
        NodeKind::Noise2D { x, y, noise } => LegacyDraft {
            params: vec![ParamValue::Noise(Arc::new(noise.clone()))],
            ..single(NODE_NOISE_2D, vec![*x, *y])
        },
        NodeKind::Noise3D { x, y, z, noise } => LegacyDraft {
            params: vec![ParamValue::Noise(Arc::new(noise.clone()))],
            ..single(NODE_NOISE_3D, vec![*x, *y, *z])
        },
        // Upstream's gradient node has one output per axis: every node of the
        // port's becomes a function node on that output.
        NodeKind::NoiseGradient2D { x, y, axis, warp } => LegacyDraft {
            params: vec![ParamValue::Warp(Arc::new((**warp).clone()))],
            source_output: match axis {
                WarpAxis::Y => 1,
                _ => 0,
            },
            ..single(NODE_FAST_NOISE_GRADIENT_2D, vec![*x, *y])
        },
        NodeKind::NoiseGradient3D {
            x,
            y,
            z,
            axis,
            warp,
        } => LegacyDraft {
            params: vec![ParamValue::Warp(Arc::new((**warp).clone()))],
            source_output: match axis {
                WarpAxis::Y => 1,
                WarpAxis::Z => 2,
                _ => 0,
            },
            ..single(NODE_FAST_NOISE_GRADIENT_3D, vec![*x, *y, *z])
        },
        NodeKind::Spot2D { x, y, radius, spot } => LegacyDraft {
            params: spot_params(*spot),
            ..single(NODE_SPOTS_2D, vec![*x, *y, *radius])
        },
        NodeKind::Spot3D {
            x,
            y,
            z,
            radius,
            spot,
        } => LegacyDraft {
            params: spot_params(*spot),
            ..single(NODE_SPOTS_3D, vec![*x, *y, *z, *radius])
        },
        NodeKind::SdfPlane { y, height } => single(NODE_SDF_PLANE, vec![*y, *height]),
        NodeKind::SdfBox {
            x,
            y,
            z,
            size_x,
            size_y,
            size_z,
        } => LegacyDraft {
            params: vec![
                float_param(*size_x),
                float_param(*size_y),
                float_param(*size_z),
            ],
            ..single(NODE_SDF_BOX, vec![*x, *y, *z])
        },
        NodeKind::SdfSphere { x, y, z, radius } => {
            single(NODE_SDF_SPHERE, vec![*x, *y, *z, *radius])
        }
        NodeKind::SdfTorus { x, y, z, r1, r2 } => LegacyDraft {
            params: vec![float_param(*r1), float_param(*r2)],
            ..single(NODE_SDF_TORUS, vec![*x, *y, *z])
        },
        // A hard union is a smooth one without smoothness.
        NodeKind::SdfUnion { a, b } => LegacyDraft {
            params: vec![float_param(0.0)],
            ..single(NODE_SDF_SMOOTH_UNION, vec![*a, *b])
        },
        NodeKind::SdfSubtract { a, b } => LegacyDraft {
            params: vec![float_param(0.0)],
            ..single(NODE_SDF_SMOOTH_SUBTRACT, vec![*a, *b])
        },
        NodeKind::SdfSmoothUnion { a, b, smoothness } => LegacyDraft {
            params: vec![float_param(*smoothness)],
            ..single(NODE_SDF_SMOOTH_UNION, vec![*a, *b])
        },
        NodeKind::SdfSmoothSubtract { a, b, smoothness } => LegacyDraft {
            params: vec![float_param(*smoothness)],
            ..single(NODE_SDF_SMOOTH_SUBTRACT, vec![*a, *b])
        },
        NodeKind::OutputSdf { a } => single(NODE_OUTPUT_SDF, vec![*a]),
        NodeKind::OutputType { a } => single(NODE_OUTPUT_TYPE, vec![*a]),
        NodeKind::OutputSingleTexture { a } => single(NODE_OUTPUT_SINGLE_TEXTURE, vec![*a]),
        NodeKind::OutputWeight { a, layer } => LegacyDraft {
            params: vec![int_param(i64::from(*layer))],
            ..single(NODE_OUTPUT_WEIGHT, vec![*a])
        },
        // The first model clamps its samples at the edges; only images it
        // fills with one value come from it, which read the same either way.
        NodeKind::Image2D { x, y, image } => LegacyDraft {
            params: vec![
                ParamValue::Image(image.clone()),
                int_param(i64::from(ImageFilter::Bilinear as u8)),
            ],
            ..single(NODE_IMAGE_2D, vec![*x, *y])
        },
        NodeKind::ImageRepeat {
            x,
            y,
            image,
            filter,
        } => LegacyDraft {
            params: vec![
                ParamValue::Image(image.clone()),
                int_param(i64::from(matches!(*filter, ImageFilter::Bilinear))),
            ],
            ..single(NODE_IMAGE_2D, vec![*x, *y])
        },
        NodeKind::SphereHeightmap { x, y, z, heightmap } => LegacyDraft {
            params: vec![
                ParamValue::Image(heightmap.shared_image().clone()),
                float_param(heightmap.radius()),
                float_param(heightmap.factor()),
            ],
            ..single(NODE_SDF_SPHERE_HEIGHTMAP, vec![*x, *y, *z])
        },
        NodeKind::Expression { x, y, z, expr } => {
            let mut draft = single(NODE_EXPRESSION, vec![*x, *y, *z]);
            draft.params = vec![ParamValue::Text(expr.expression_text().to_owned())];
            draft.input_names = expression_names(expr);
            draft
        }
        NodeKind::ExpressionInputs { inputs, expr } => {
            let mut draft = single(NODE_EXPRESSION, inputs.clone());
            draft.params = vec![ParamValue::Text(expr.expression_text().to_owned())];
            draft.input_names = expression_names(expr);
            draft
        }
        NodeKind::Stepify { x, step } => single(NODE_STEPIFY, vec![*x, *step]),
        NodeKind::Wrap { x, length } => single(NODE_WRAP, vec![*x, *length]),
        NodeKind::Select { a, b, t, threshold } => LegacyDraft {
            params: vec![float_param(*threshold)],
            ..single(NODE_SELECT, vec![*a, *b, *t])
        },
        NodeKind::Powi { x, power } => LegacyDraft {
            params: vec![int_param(i64::from(*power))],
            ..single(NODE_POWI, vec![*x])
        },
        // The normalization, read by the one component the node answers.
        NodeKind::Normalize3D { x, y, z } => single(NODE_NORMALIZE_3D, vec![*x, *y, *z]),
        NodeKind::VectorComponent { x, y, z, component } => LegacyDraft {
            source_output: match component {
                VectorComponent::X => 0,
                VectorComponent::Y => 1,
                VectorComponent::Z => 2,
                VectorComponent::Length => 3,
            },
            ..single(NODE_NORMALIZE_3D, vec![*x, *y, *z])
        },
        NodeKind::Smoothstep { x, edge0, edge1 } => LegacyDraft {
            params: vec![float_param(*edge0), float_param(*edge1)],
            ..single(NODE_SMOOTHSTEP, vec![*x])
        },
    })
}

// ---------------------------------------------------------------------------
// Lowering
// ---------------------------------------------------------------------------

/// Where an input's value comes from: a node's output, or a value.
#[derive(Clone, Copy, Debug)]
enum Source {
    Port(GraphPort),
    Default(f32),
}

/// One function being lowered: its graph, what its inputs are bound to, and
/// what was made of its nodes so far.
struct Frame<'a> {
    function: &'a GraphFunction,
    /// The top graph, whose input nodes are the coordinates themselves.
    top: bool,
    /// What each input definition of a called function is bound to.
    bindings: Vec<Source>,
    resolved: HashMap<(u32, u32), Option<Source>>,
    /// The coordinate nodes the top graph makes for auto-connects.
    auto_inputs: [Option<Source>; 3],
}

impl<'a> Frame<'a> {
    fn new(function: &'a GraphFunction, bindings: Vec<Source>) -> Self {
        Self {
            function,
            top: false,
            bindings,
            resolved: HashMap::new(),
            auto_inputs: [None; 3],
        }
    }

    /// The index of the input definition that stands for `type_id`, if the
    /// function has one.
    fn definition_of_type(&self, type_id: u32) -> Option<usize> {
        self.function
            .inputs
            .iter()
            .position(|port| port.type_id == type_id)
    }
}

struct Lowering<'a> {
    resolver: &'a dyn FunctionResolver,
    graph: Graph,
    /// One runtime node per distinct constant value.
    constants: HashMap<u32, GraphNodeId>,
    /// The functions being expanded, innermost last.
    stack: Vec<u64>,
}

/// Turn a function into the graph the runtime evaluates: what feeds its SDF
/// output, and nothing else. The definitions of the inputs and outputs are
/// chosen from the graph first, as upstream does when it compiles.
pub fn lower(
    function: &GraphFunction,
    resolver: &dyn FunctionResolver,
) -> Result<Graph, FunctionError> {
    run_lowering(function, resolver, false)
}

/// [`lower`] with every other node too, however nothing reads it: the whole
/// graph as the runtime would hold it. A node that cannot be lowered and that
/// nothing reads is left out, not reported.
pub fn lower_everything(
    function: &GraphFunction,
    resolver: &dyn FunctionResolver,
) -> Result<Graph, FunctionError> {
    run_lowering(function, resolver, true)
}

fn run_lowering(
    function: &GraphFunction,
    resolver: &dyn FunctionResolver,
    eager: bool,
) -> Result<Graph, FunctionError> {
    // The definitions are picked on a copy: the function keeps what it was
    // given, and picks again next time.
    let mut picked = function.clone();
    picked.auto_pick_inputs_and_outputs();
    let mut lowering = Lowering {
        resolver,
        graph: Graph::new(),
        constants: HashMap::new(),
        stack: Vec::new(),
    };
    lowering.lower_top(&picked, eager)?;
    Ok(lowering.graph)
}

impl<'a> Lowering<'a> {
    /// The runtime node that holds `value`.
    fn constant(&mut self, value: f32) -> GraphNodeId {
        if let Some(&id) = self.constants.get(&value.to_bits()) {
            return id;
        }
        let id = self.graph.push(NodeKind::Constant(value));
        self.constants.insert(value.to_bits(), id);
        id
    }

    /// The port an input reads, given where its value comes from. A value
    /// that is the port's own default needs no node.
    fn port(&mut self, source: Source, implicit_default: f32) -> Option<GraphPort> {
        match source {
            Source::Port(port) => Some(port),
            Source::Default(value) if value == implicit_default => None,
            Source::Default(value) => Some(GraphPort::new(self.constant(value))),
        }
    }

    /// The port an input reads. `implicit_default` is what the runtime gives
    /// that port when nothing is connected to it.
    fn take(
        &mut self,
        frame: &mut Frame<'_>,
        node: &FunctionNode,
        index: usize,
        implicit_default: f32,
    ) -> Result<Option<GraphPort>, FunctionError> {
        let source = self.input(frame, node, index)?;
        Ok(self.port(source, implicit_default))
    }

    /// The value that feeds one input of a node: its wire, else the
    /// coordinate it auto-connects to, else its default.
    fn input(
        &mut self,
        frame: &mut Frame<'_>,
        node: &FunctionNode,
        index: usize,
    ) -> Result<Source, FunctionError> {
        let default = match node.default_inputs.get(index) {
            Some(default) => *default,
            None => {
                return Err(FunctionError::new(
                    Some(node.id),
                    "Input port doesn't exist",
                ))
            }
        };
        if let Some(wire) = frame.function.connection_to(node.id, index as u32) {
            return Ok(self
                .resolve(frame, wire.src_node, wire.src_port)?
                .unwrap_or(Source::Default(default)));
        }
        if node.autoconnect {
            let hint = node_input_autoconnect(node, index);
            if let Some(axis) = hint.node_type() {
                if frame.definition_of_type(axis).is_some() {
                    return self.auto_input(frame, axis);
                }
            }
        }
        Ok(Source::Default(default))
    }

    /// The value an auto-connect gives: in the top graph the coordinate
    /// itself; inside a function, what the function's own definition of that
    /// coordinate is bound to, or nothing.
    fn auto_input(&mut self, frame: &mut Frame<'_>, axis: u32) -> Result<Source, FunctionError> {
        if !frame.top {
            // Inside a function: the definition's binding, or zero.
            return Ok(frame
                .definition_of_type(axis)
                .and_then(|index| frame.bindings.get(index).copied())
                .unwrap_or(Source::Default(0.0)));
        }
        let slot = (axis - NODE_INPUT_X) as usize;
        if let Some(cached) = frame.auto_inputs[slot] {
            return Ok(cached);
        }
        // The top graph: a node of that coordinate, made when the graph has none.
        let existing = frame
            .function
            .nodes()
            .iter()
            .find(|node| node.type_id == axis)
            .map(|node| node.id);
        let source = match existing {
            Some(id) => self.resolve(frame, id, 0)?.unwrap_or(Source::Default(0.0)),
            None => {
                let kind = match axis {
                    NODE_INPUT_Y => NodeKind::InputY,
                    NODE_INPUT_Z => NodeKind::InputZ,
                    _ => NodeKind::InputX,
                };
                Source::Port(GraphPort::new(self.graph.push(kind)))
            }
        };
        frame.auto_inputs[slot] = Some(source);
        Ok(source)
    }

    /// Where one output of a node reads from, making the runtime nodes it
    /// needs. `None` when nothing feeds it: a function output that the
    /// function does not give a node.
    fn resolve(
        &mut self,
        frame: &mut Frame<'_>,
        node_id: u32,
        output: u32,
    ) -> Result<Option<Source>, FunctionError> {
        if let Some(resolved) = frame.resolved.get(&(node_id, output)) {
            return Ok(*resolved);
        }
        let function = frame.function;
        let Some(node) = function.node(node_id) else {
            return Err(missing_node(node_id));
        };
        let resolved = self.resolve_node(frame, node, output)?;
        frame.resolved.insert((node_id, output), resolved);
        Ok(resolved)
    }

    fn resolve_node(
        &mut self,
        frame: &mut Frame<'_>,
        node: &FunctionNode,
        output: u32,
    ) -> Result<Option<Source>, FunctionError> {
        let spec = match node_type(node.type_id) {
            Some(spec) => spec,
            None => {
                return Err(FunctionError::new(
                    Some(node.id),
                    format!("{} is not a node type", node.type_id),
                ))
            }
        };
        // A function node's outputs are the called function's; `expand` says
        // whether there is one with this index.
        if node.type_id != NODE_FUNCTION && (output as usize) >= node_output_count(node) {
            return Err(FunctionError::new(
                Some(node.id),
                "Output port doesn't exist",
            ));
        }
        Ok(match node.type_id {
            NODE_INPUT_X | NODE_INPUT_Y | NODE_INPUT_Z | NODE_INPUT_SDF | NODE_CUSTOM_INPUT => {
                if frame.top {
                    let kind = match node.type_id {
                        NODE_INPUT_X => NodeKind::InputX,
                        NODE_INPUT_Y => NodeKind::InputY,
                        NODE_INPUT_Z => NodeKind::InputZ,
                        NODE_INPUT_SDF => NodeKind::InputSdf,
                        // Checked above: the top graph has no custom input.
                        _ => {
                            return Err(FunctionError::new(
                                Some(node.id),
                                "Custom inputs are not allowed in the main graph",
                            ))
                        }
                    };
                    return Ok(Some(Source::Port(GraphPort::new(self.graph.push(kind)))));
                }
                // Inside a function, an input node is one of its definitions.
                let index = if node.type_id == NODE_CUSTOM_INPUT {
                    frame
                        .function
                        .inputs
                        .iter()
                        .position(|port| port.is_custom() && port.name == node.name)
                } else {
                    frame.definition_of_type(node.type_id)
                };
                Some(
                    index
                        .and_then(|index| frame.bindings.get(index).copied())
                        .unwrap_or(Source::Default(0.0)),
                )
            }
            NODE_CONSTANT => {
                let value = param_float(node, 0, 0.0);
                Some(Source::Port(GraphPort::new(self.constant(value))))
            }
            NODE_RELAY => Some(self.input(frame, node, 0)?),
            NODE_FUNCTION => self.expand(frame, node, output)?,
            NODE_EXPRESSION => {
                let text = match node.params.first() {
                    Some(ParamValue::Text(text)) => text.clone(),
                    Some(ParamValue::Nil) | None => "0".to_owned(),
                    Some(_) => {
                        return Err(FunctionError::new(
                            Some(node.id),
                            "The expression must be text",
                        ))
                    }
                };
                let mut inputs = Vec::with_capacity(node.input_names.len());
                for index in 0..node.input_names.len() {
                    inputs.push(self.take(frame, node, index, 0.0)?);
                }
                let variables: Vec<(&str, usize)> = node
                    .input_names
                    .iter()
                    .enumerate()
                    .map(|(index, name)| (name.as_str(), index))
                    .collect();
                let expr = ExpressionNode::new(&text, &variables)
                    .map_err(|message| FunctionError::new(Some(node.id), message))?;
                Some(Source::Port(GraphPort::new(self.graph.push(
                    NodeKind::ExpressionInputs {
                        inputs,
                        expr: Arc::new(expr),
                    },
                ))))
            }
            _ => {
                // One port per input. A default other than the one the runtime
                // gives an unconnected port becomes a constant node.
                macro_rules! take {
                    ($index:expr) => {
                        self.take(frame, node, $index, 0.0)?
                    };
                }
                macro_rules! take_default {
                    ($index:expr, $implicit:expr) => {
                        self.take(frame, node, $index, $implicit)?
                    };
                }
                macro_rules! value {
                    ($index:expr, $default:expr) => {
                        param_float(node, $index, $default)
                    };
                }
                let kind = match node.type_id {
                    NODE_ADD => NodeKind::Add {
                        a: take!(0),
                        b: take!(1),
                    },
                    NODE_SUBTRACT => NodeKind::Subtract {
                        a: take!(0),
                        b: take!(1),
                    },
                    NODE_MULTIPLY => NodeKind::Multiply {
                        a: take!(0),
                        b: take!(1),
                    },
                    NODE_DIVIDE => NodeKind::Divide {
                        a: take!(0),
                        b: take!(1),
                    },
                    NODE_SIN => NodeKind::Sin { a: take!(0) },
                    NODE_FLOOR => NodeKind::Floor { a: take!(0) },
                    NODE_ABS => NodeKind::Abs { a: take!(0) },
                    NODE_SQRT => NodeKind::Sqrt { a: take!(0) },
                    NODE_FRACT => NodeKind::Fract { a: take!(0) },
                    NODE_STEPIFY => NodeKind::Stepify {
                        x: take!(0),
                        step: take!(1),
                    },
                    NODE_WRAP => NodeKind::Wrap {
                        x: take!(0),
                        length: take!(1),
                    },
                    NODE_MIN => NodeKind::Min {
                        a: take!(0),
                        b: take!(1),
                    },
                    NODE_MAX => NodeKind::Max {
                        a: take!(0),
                        b: take!(1),
                    },
                    NODE_POW => NodeKind::Pow {
                        a: take!(0),
                        b: take!(1),
                    },
                    NODE_DISTANCE_2D => NodeKind::Distance2D {
                        x0: take!(0),
                        y0: take!(1),
                        x1: take!(2),
                        y1: take!(3),
                    },
                    NODE_DISTANCE_3D => NodeKind::Distance3D {
                        x0: take!(0),
                        y0: take!(1),
                        z0: take!(2),
                        x1: take!(3),
                        y1: take!(4),
                        z1: take!(5),
                    },
                    // One runtime node per output the graph reads.
                    NODE_NORMALIZE_3D => NodeKind::VectorComponent {
                        x: take!(0),
                        y: take!(1),
                        z: take!(2),
                        component: match output {
                            1 => VectorComponent::Y,
                            2 => VectorComponent::Z,
                            3 => VectorComponent::Length,
                            _ => VectorComponent::X,
                        },
                    },
                    NODE_CLAMP => NodeKind::Clamp {
                        a: take!(0),
                        min_v: take!(1),
                        max_v: take!(2),
                    },
                    NODE_CLAMP_C => {
                        let min_v = self.constant(value!(0, -1.0));
                        let max_v = self.constant(value!(1, 1.0));
                        NodeKind::Clamp {
                            a: take!(0),
                            min_v: Some(GraphPort::new(min_v)),
                            max_v: Some(GraphPort::new(max_v)),
                        }
                    }
                    NODE_MIX => NodeKind::Mix {
                        a: take!(0),
                        b: take!(1),
                        t: take!(2),
                    },
                    NODE_REMAP => NodeKind::Remap {
                        a: take!(0),
                        from_start: value!(0, -1.0),
                        from_end: value!(1, 1.0),
                        to_start: value!(2, -1.0),
                        to_end: value!(3, 1.0),
                    },
                    NODE_SMOOTHSTEP => NodeKind::Smoothstep {
                        x: take!(0),
                        edge0: value!(0, 0.0),
                        edge1: value!(1, 1.0),
                    },
                    NODE_SELECT => NodeKind::Select {
                        a: take!(0),
                        b: take!(1),
                        t: take!(2),
                        threshold: value!(0, 0.0),
                    },
                    NODE_POWI => {
                        let power = param_int(node, 0, 2);
                        if power < 0 {
                            return Err(FunctionError::new(
                                Some(node.id),
                                "Power cannot be negative",
                            ));
                        }
                        NodeKind::Powi {
                            x: take!(0),
                            power: power.min(i64::from(u32::MAX)) as u32,
                        }
                    }
                    NODE_CURVE => NodeKind::Curve {
                        a: take!(0),
                        curve: match node.params.first() {
                            Some(ParamValue::Curve(curve)) => curve.clone(),
                            _ => {
                                return Err(FunctionError::new(
                                    Some(node.id),
                                    "Curve instance is null",
                                ))
                            }
                        },
                    },
                    NODE_NOISE_2D | NODE_FAST_NOISE_2D | NODE_FAST_NOISE_2_2D => {
                        NodeKind::Noise2D {
                            x: take!(0),
                            y: take!(1),
                            noise: noise_of(node)?,
                        }
                    }
                    NODE_NOISE_3D | NODE_FAST_NOISE_3D | NODE_FAST_NOISE_2_3D => {
                        NodeKind::Noise3D {
                            x: take!(0),
                            y: take!(1),
                            z: take!(2),
                            noise: noise_of(node)?,
                        }
                    }
                    // Where the warp moves the position, along the axis the
                    // output is: `out_x`, `out_y` and `out_z`.
                    NODE_FAST_NOISE_GRADIENT_2D => NodeKind::NoiseGradient2D {
                        x: take!(0),
                        y: take!(1),
                        axis: match output {
                            1 => WarpAxis::Y,
                            _ => WarpAxis::X,
                        },
                        warp: Box::new(warp_of(node)?),
                    },
                    NODE_FAST_NOISE_GRADIENT_3D => NodeKind::NoiseGradient3D {
                        x: take!(0),
                        y: take!(1),
                        z: take!(2),
                        axis: match output {
                            1 => WarpAxis::Y,
                            2 => WarpAxis::Z,
                            _ => WarpAxis::X,
                        },
                        warp: Box::new(warp_of(node)?),
                    },
                    // The radius port reads 5 where nothing feeds it.
                    NODE_SPOTS_2D => NodeKind::Spot2D {
                        x: take!(0),
                        y: take!(1),
                        radius: take_default!(2, 5.0),
                        spot: spot_of(node)?,
                    },
                    NODE_SPOTS_3D => NodeKind::Spot3D {
                        x: take!(0),
                        y: take!(1),
                        z: take!(2),
                        radius: take_default!(3, 5.0),
                        spot: spot_of(node)?,
                    },
                    NODE_IMAGE_2D => {
                        let image = match node.params.first() {
                            Some(ParamValue::Image(image)) => image.clone(),
                            _ => {
                                return Err(FunctionError::new(
                                    Some(node.id),
                                    "Image instance is null",
                                ))
                            }
                        };
                        if image.width() == 0 || image.height() == 0 {
                            return Err(FunctionError::new(Some(node.id), "Image is empty"));
                        }
                        NodeKind::ImageRepeat {
                            x: take!(0),
                            y: take!(1),
                            image,
                            filter: if param_int(node, 1, 0) == 1 {
                                ImageFilter::Bilinear
                            } else {
                                ImageFilter::Nearest
                            },
                        }
                    }
                    NODE_SDF_SPHERE_HEIGHTMAP => NodeKind::SphereHeightmap {
                        x: take!(0),
                        y: take!(1),
                        z: take!(2),
                        heightmap: Arc::new(sphere_heightmap_of(node)?),
                    },
                    NODE_SDF_PLANE => NodeKind::SdfPlane {
                        y: take!(0),
                        height: take!(1),
                    },
                    NODE_SDF_BOX => NodeKind::SdfBox {
                        x: take!(0),
                        y: take!(1),
                        z: take!(2),
                        size_x: value!(0, 10.0),
                        size_y: value!(1, 10.0),
                        size_z: value!(2, 10.0),
                    },
                    NODE_SDF_SPHERE => NodeKind::SdfSphere {
                        x: take!(0),
                        y: take!(1),
                        z: take!(2),
                        radius: take_default!(3, 1.0),
                    },
                    NODE_SDF_TORUS => NodeKind::SdfTorus {
                        x: take!(0),
                        y: take!(1),
                        z: take!(2),
                        r1: value!(0, 16.0),
                        r2: value!(1, 4.0),
                    },
                    NODE_SDF_SMOOTH_UNION => NodeKind::SdfSmoothUnion {
                        a: take!(0),
                        b: take!(1),
                        smoothness: value!(0, 0.0),
                    },
                    NODE_SDF_SMOOTH_SUBTRACT => NodeKind::SdfSmoothSubtract {
                        a: take!(0),
                        b: take!(1),
                        smoothness: value!(0, 0.0),
                    },
                    // An output of another kind, a comment, a preview: none of
                    // them gives a value to another node.
                    _ => {
                        return Err(FunctionError::new(
                            Some(node.id),
                            format!("A {} node gives no value to another node", spec.name),
                        ))
                    }
                };
                Some(Source::Port(GraphPort::new(self.graph.push(kind))))
            }
        })
    }

    /// Expand a function node: lower the function it calls, its inputs bound
    /// to what feeds the node, and return one of its outputs.
    fn expand(
        &mut self,
        frame: &mut Frame<'_>,
        node: &FunctionNode,
        output: u32,
    ) -> Result<Option<Source>, FunctionError> {
        let ParamValue::Function(handle) = node.params[0] else {
            return Err(FunctionError::new(
                Some(node.id),
                "Function resource is invalid",
            ));
        };
        if self.stack.contains(&handle) || self.stack.len() >= MAX_FUNCTION_DEPTH as usize {
            return Err(FunctionError::new(
                Some(node.id),
                "A cycle exists in a function, or functions are too deeply nested",
            ));
        }
        // A function that defines neither input nor output chooses both from
        // its graph, as one does when it is compiled on its own.
        let function = self
            .resolver
            .resolve(handle)
            .map(with_definitions)
            .ok_or_else(|| FunctionError::new(Some(node.id), "Function resource is invalid"))?;
        let node_inputs = node_input_count(node);
        let mut bindings = Vec::with_capacity(function.inputs.len());
        for index in 0..function.inputs.len() {
            let binding = if index < node_inputs {
                self.input(frame, node, index)?
            } else {
                // An input the function gained since the node's ports were
                // set: it auto-connects as the node's other inputs do, else
                // it is zero.
                let hint = auto_connect_of_port(&function.inputs[index]).node_type();
                let connects = node.autoconnect
                    && hint.is_some_and(|axis| frame.definition_of_type(axis).is_some());
                if connects {
                    self.auto_input(frame, hint.unwrap_or(NODE_INPUT_X))?
                } else {
                    Source::Default(0.0)
                }
            };
            bindings.push(binding);
        }
        if (output as usize) >= function.outputs.len() {
            return Err(FunctionError::new(
                Some(node.id),
                "Output port doesn't exist",
            ));
        }
        self.stack.push(handle);
        let outputs = self.lower_function(&function, bindings);
        self.stack.pop();
        Ok(outputs?.get(output as usize).copied().flatten())
    }

    /// Lower a called function: what each of its output definitions reads.
    fn lower_function(
        &mut self,
        function: &Arc<GraphFunction>,
        bindings: Vec<Source>,
    ) -> Result<Vec<Option<Source>>, FunctionError> {
        let mut frame = Frame::new(function, bindings);
        let mut outputs = Vec::with_capacity(function.outputs.len());
        for definition in &function.outputs {
            let node = function
                .nodes()
                .iter()
                .find(|node| node_matches_port(node, definition))
                .map(|node| node.id)
                .and_then(|id| function.node(id));
            outputs.push(match node {
                None => None,
                Some(node) => Some(self.input(&mut frame, node, 0)?),
            });
        }
        Ok(outputs)
    }

    /// Lower the top graph: what feeds each of its outputs. With `eager`,
    /// every other node too, and a node that cannot be lowered and feeds
    /// nothing is left out without a word.
    ///
    /// Upstream's rules on the outputs: one SDF output, one type output, and
    /// either weight outputs, each on its own layer of the sixteen, or one
    /// single texture. One of the first two is required. The weight outputs
    /// are lowered by layer, for determinism.
    fn lower_top(&mut self, function: &GraphFunction, eager: bool) -> Result<(), FunctionError> {
        let mut frame = Frame::new(function, Vec::new());
        frame.top = true;
        let (mut sdf, mut type_output, mut single_texture) = (None, None, None);
        let mut weights: Vec<(u8, u32)> = Vec::new();
        for index in 0..function.nodes().len() {
            let node = &function.nodes()[index];
            match node.type_id {
                NODE_OUTPUT_SDF => {
                    if sdf.is_some() {
                        return Err(FunctionError::new(
                            Some(node.id),
                            "Multiple SDF outputs are not supported",
                        ));
                    }
                    sdf = Some(node.id);
                }
                NODE_OUTPUT_TYPE => {
                    if type_output.is_some() {
                        return Err(FunctionError::new(
                            Some(node.id),
                            "Multiple TYPE outputs are not supported",
                        ));
                    }
                    type_output = Some(node.id);
                }
                NODE_OUTPUT_SINGLE_TEXTURE => {
                    if single_texture.is_some() {
                        return Err(FunctionError::new(
                            Some(node.id),
                            "Multiple SINGLE_TEXTURE outputs are not supported",
                        ));
                    }
                    single_texture = Some(node.id);
                }
                NODE_OUTPUT_WEIGHT => {
                    if weights.len() >= MAX_WEIGHT_OUTPUTS {
                        return Err(FunctionError::new(
                            Some(node.id),
                            format!("Cannot use more than {MAX_WEIGHT_OUTPUTS} weight outputs"),
                        ));
                    }
                    let layer = param_int(node, 0, 0);
                    if layer < 0 {
                        return Err(FunctionError::new(
                            Some(node.id),
                            "Cannot use negative layer index in weight output",
                        ));
                    }
                    if layer >= MAX_WEIGHT_OUTPUTS as i64 {
                        return Err(FunctionError::new(
                            Some(node.id),
                            format!("Weight layers cannot exceed {MAX_WEIGHT_OUTPUTS}"),
                        ));
                    }
                    if weights.iter().any(|(used, _)| i64::from(*used) == layer) {
                        return Err(FunctionError::new(
                            Some(node.id),
                            format!(
                                "Only one weight output node can use layer index {layer}, found duplicate"
                            ),
                        ));
                    }
                    weights.push((layer as u8, node.id));
                }
                _ => {}
            }
        }
        if let (Some(node), true) = (single_texture, !weights.is_empty()) {
            return Err(FunctionError::new(
                Some(node),
                "Using both OutputWeight nodes and an OutputSingleTexture node is not allowed",
            ));
        }
        if sdf.is_none() && type_output.is_none() {
            if single_texture.is_some() || !weights.is_empty() {
                return Err(FunctionError::new(
                    None,
                    "An SDF or TYPE output is required for the graph to be valid.",
                ));
            }
            // No output at all: an empty graph, which the host decides on.
            if eager {
                for node in function.nodes() {
                    let _ = self.resolve(&mut frame, node.id, 0);
                }
            }
            return Ok(());
        }
        for (node_id, kind) in [(sdf, 0u8), (type_output, 1), (single_texture, 2)]
            .into_iter()
            .filter_map(|(node_id, kind)| node_id.map(|node_id| (node_id, kind)))
        {
            let node = function.node(node_id).expect("an output of the function");
            let source = self.input(&mut frame, node, 0)?;
            let a = self.port(source, 0.0);
            let output = match kind {
                0 => NodeKind::OutputSdf { a },
                1 => NodeKind::OutputType { a },
                _ => NodeKind::OutputSingleTexture { a },
            };
            self.graph.push(output);
        }
        weights.sort_unstable();
        for (_, node_id) in weights {
            let node = function.node(node_id).expect("an output of the function");
            let source = self.input(&mut frame, node, 0)?;
            let a = self.port(source, 0.0);
            let layer = param_int(node, 0, 0) as u8;
            self.graph.push(NodeKind::OutputWeight { a, layer });
        }
        if eager {
            for node in function.nodes() {
                let outputs = node_output_count(node) as u32;
                // A node nothing reads yet is lowered, once. A node with
                // several outputs that something reads is left as it is: one
                // of its outputs is in the graph already, and its first one
                // would come in a second time, reading nothing.
                if outputs == 0
                    || (0..outputs).any(|output| frame.resolved.contains_key(&(node.id, output)))
                {
                    continue;
                }
                let _ = self.resolve(&mut frame, node.id, 0);
            }
        }
        Ok(())
    }
}

/// A parameter as a number, whatever the node made of it. A node without
/// that many parameters takes the default; one set to nothing is zero, as
/// upstream reads a null variant.
/// The heightmap a `SdfSphereHeightmap` node holds: its image, its radius
/// and its factor, with upstream's messages where the image cannot be read.
fn sphere_heightmap_of(
    node: &FunctionNode,
) -> Result<crate::generators::graph::sphere_heightmap::SphereHeightmap, FunctionError> {
    let image = match node.params.first() {
        Some(ParamValue::Image(image)) => image,
        _ => return Err(FunctionError::new(Some(node.id), "Image instance is null")),
    };
    if image.width() == 0 || image.height() == 0 {
        return Err(FunctionError::new(Some(node.id), "Image is empty"));
    }
    crate::generators::graph::sphere_heightmap::SphereHeightmap::new(
        image.clone(),
        param_float(node, 1, 10.0),
        param_float(node, 2, 1.0),
    )
    .map_err(|_| FunctionError::new(Some(node.id), "Image is empty"))
}

fn param_float(node: &FunctionNode, index: usize, default: f32) -> f32 {
    match node.params.get(index) {
        Some(ParamValue::Float(value)) => *value,
        Some(ParamValue::Int(value)) => *value as f32,
        Some(ParamValue::Nil) => 0.0,
        _ => default,
    }
}

fn param_int(node: &FunctionNode, index: usize, default: i64) -> i64 {
    match node.params.get(index) {
        Some(ParamValue::Int(value)) => *value,
        Some(ParamValue::Float(value)) => *value as i64,
        Some(ParamValue::Nil) => 0,
        _ => default,
    }
}

/// The domain warp of a gradient node, with upstream's message where there is
/// none.
fn warp_of(node: &FunctionNode) -> Result<crate::generators::noise::WarpConfig, FunctionError> {
    match node.params.first() {
        Some(ParamValue::Warp(warp)) => Ok((**warp).clone()),
        _ => Err(FunctionError::new(
            Some(node.id),
            "ZN_FastNoiseLiteGradient instance is null",
        )),
    }
}

fn noise_of(node: &FunctionNode) -> Result<NoiseConfig, FunctionError> {
    match node.params.first() {
        Some(ParamValue::Noise(noise)) => Ok((**noise).clone()),
        _ => Err(FunctionError::new(Some(node.id), "Noise instance is null")),
    }
}

/// The parameters of a spots node, with upstream's checks. A parameter set
/// to nothing reads zero, as upstream reads a null variant, and a seed that
/// does not fit is cut to 32 bits, as upstream's `int32_t` takes it.
fn spot_of(node: &FunctionNode) -> Result<SpotNoise, FunctionError> {
    SpotNoise::new(
        param_int(node, 0, 42) as i32,
        param_float(node, 1, 32.0),
        param_float(node, 2, 0.9),
    )
    .map_err(|message| FunctionError::new(Some(node.id), message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generators::graph::runtime::{
        CompiledGraph, CompiledScratch, GraphInputs, GraphOutput,
    };
    use crate::math::funcs::smoothstep_f32;

    /// The value a graph's SDF output has at one point.
    fn sample(graph: &Graph, x: f32, y: f32, z: f32) -> Option<f32> {
        let compiled = CompiledGraph::compile(graph).ok()?;
        let xs = [x];
        let zs = [z];
        let inputs = GraphInputs { x: &xs, y, z: &zs };
        let mut scratch = CompiledScratch::new();
        let mut out = Vec::new();
        compiled.generate_slice(&inputs, 1, &mut scratch, &mut out, false);
        out.into_iter()
            .find(|(kind, _)| *kind == GraphOutput::Sdf)
            .and_then(|(_, values)| values.into_iter().next())
    }

    fn lowered_sample(
        function: &GraphFunction,
        resolver: &dyn FunctionResolver,
        x: f32,
        y: f32,
        z: f32,
    ) -> f32 {
        sample(
            &lower(function, resolver).expect("the graph lowers"),
            x,
            y,
            z,
        )
        .expect("the graph has an SDF output")
    }

    fn close(actual: f32, expected: f32) -> bool {
        (actual - expected).abs() <= 1e-5 * expected.abs().max(1.0)
    }

    fn constant(function: &mut GraphFunction, value: f32) -> u32 {
        let id = function.create_node(NODE_CONSTANT, [0.0; 2], 0).unwrap();
        function
            .set_node_param(id, 0, ParamValue::Float(value), &NoFunctions)
            .unwrap();
        id
    }

    /// Add an SDF output fed by one output of `source`.
    fn output_from(function: &mut GraphFunction, source: u32, output: u32) -> u32 {
        let id = function.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        function.add_connection(source, output, id, 0).unwrap();
        id
    }

    /// Make `source` the only thing the graph outputs, as graphs with one
    /// output must have it.
    fn output_only(function: &mut GraphFunction, source: u32) -> u32 {
        let outputs: Vec<u32> = function
            .nodes()
            .iter()
            .filter(|node| node.type_id == NODE_OUTPUT_SDF)
            .map(|node| node.id)
            .collect();
        for id in outputs {
            function.remove_node(id).unwrap();
        }
        output_from(function, source, 0)
    }

    /// Functions a function node can call, by handle.
    #[derive(Default)]
    struct Registry {
        functions: HashMap<u64, Arc<GraphFunction>>,
    }

    impl Registry {
        fn add(&mut self, function: GraphFunction) -> u64 {
            let handle = self.functions.len() as u64 + 1;
            self.functions.insert(handle, Arc::new(function));
            handle
        }

        fn replace(&mut self, handle: u64, function: GraphFunction) {
            self.functions.insert(handle, Arc::new(function));
        }
    }

    impl FunctionResolver for Registry {
        fn resolve(&self, handle: u64) -> Option<Arc<GraphFunction>> {
            self.functions.get(&handle).cloned()
        }
    }

    // ---- node types ----

    #[test]
    fn node_types_are_upstreams_in_its_order() {
        assert_eq!(NODE_TYPES.len(), NODE_TYPE_COUNT as usize);
        for (index, spec) in NODE_TYPES.iter().enumerate() {
            assert_eq!(node_type(index as u32), Some(spec));
            assert_eq!(node_type_id_from_name(spec.name), Some(index as u32));
        }
        let mut names: Vec<&str> = NODE_TYPES.iter().map(|spec| spec.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), NODE_TYPES.len(), "two node types share a name");
        assert_eq!(node_type_id_from_name("OutputSDF"), Some(NODE_OUTPUT_SDF));
        assert_eq!(node_type(NODE_CUSTOM_OUTPUT).unwrap().name, "CustomOutput");
        assert!(node_type(NODE_TYPE_COUNT).is_none());
        assert!(node_type_id_from_name("Nope").is_none());
    }

    #[test]
    fn node_types_carry_upstreams_ports_and_defaults() {
        let divide = node_type(NODE_DIVIDE).unwrap();
        assert_eq!(
            divide
                .inputs
                .iter()
                .map(|port| (port.name, port.default))
                .collect::<Vec<_>>(),
            [("a", 0.0), ("b", 1.0)]
        );
        let normalize = node_type(NODE_NORMALIZE_3D).unwrap();
        assert_eq!(normalize.outputs, ["nx", "ny", "nz", "len"]);
        let remap = node_type(NODE_REMAP).unwrap();
        assert_eq!(
            remap
                .params
                .iter()
                .map(|param| param.name)
                .collect::<Vec<_>>(),
            ["min0", "max0", "min1", "max1"]
        );
        assert_eq!(remap.params[1].default, ParamDefault::Float(1.0));
        let sdf_sphere = node_type(NODE_SDF_SPHERE).unwrap();
        assert_eq!(sdf_sphere.inputs[3].name, "radius");
        assert_eq!(sdf_sphere.inputs[3].default, 1.0);
        assert_eq!(sdf_sphere.inputs[0].auto_connect, AutoConnect::X);
        let function = node_type(NODE_FUNCTION).unwrap();
        assert_eq!(function.params[0].name, "_function");
        assert!(function.params[0].hidden);
        let curve = node_type(NODE_CURVE).unwrap();
        assert_eq!(curve.params[0].ty, ParamType::Resource { class: "Curve" });
        assert_eq!(curve.params[0].default, ParamDefault::Instance);
        let image = node_type(NODE_IMAGE_2D).unwrap();
        assert_eq!(image.inputs[1].auto_connect, AutoConnect::Z);
    }

    #[test]
    fn identifiers_follow_the_expression_parsers_rules() {
        for name in ["x", "_value", "height2", "A_b"] {
            assert!(is_valid_identifier(name), "{name}");
        }
        for name in ["", "2x", "a-b", "a b", "é", "x.y"] {
            assert!(!is_valid_identifier(name), "{name}");
        }
    }

    // ---- nodes ----

    #[test]
    fn node_ids_start_at_one_and_explicit_ones_must_be_free() {
        let mut function = GraphFunction::new();
        assert_eq!(function.create_node(NODE_INPUT_X, [1.0, 2.0], 0), Ok(1));
        assert_eq!(function.create_node(NODE_INPUT_Y, [0.0; 2], 0), Ok(2));
        assert_eq!(function.create_node(NODE_INPUT_Z, [0.0; 2], 10), Ok(10));
        // The next generated id follows the highest explicit one.
        assert_eq!(function.create_node(NODE_INPUT_SDF, [0.0; 2], 0), Ok(11));
        assert_eq!(
            function.create_node(NODE_CONSTANT, [0.0; 2], 10),
            Err(FunctionError::new(
                Some(10),
                "A node with this ID already exists"
            ))
        );
        assert_eq!(
            function.create_node(NODE_TYPE_COUNT, [0.0; 2], 0),
            Err(FunctionError::new(None, "59 is not a node type"))
        );
        assert_eq!(
            function
                .nodes()
                .iter()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            [1, 2, 10, 11]
        );
        assert_eq!(function.node(1).unwrap().gui_position, [1.0, 2.0]);
        assert!(function.node(3).is_none());
    }

    #[test]
    fn new_nodes_take_their_types_defaults() {
        let mut function = GraphFunction::new();
        let divide = function.create_node(NODE_DIVIDE, [0.0; 2], 0).unwrap();
        let divide_node = function.node(divide).unwrap();
        assert_eq!(divide_node.default_inputs, [0.0, 1.0]);
        assert!(!divide_node.autoconnect);
        assert!(divide_node.params.is_empty());

        let output = function.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        assert!(function.node(output).unwrap().autoconnect);

        let sphere = function.create_node(NODE_SDF_SPHERE, [0.0; 2], 0).unwrap();
        let sphere_node = function.node(sphere).unwrap();
        assert_eq!(sphere_node.default_inputs, [0.0, 0.0, 0.0, 1.0]);
        assert!(sphere_node.autoconnect);

        let expression = function.create_node(NODE_EXPRESSION, [0.0; 2], 0).unwrap();
        let expression_node = function.node(expression).unwrap();
        assert_eq!(expression_node.params, [ParamValue::Text("0".to_owned())]);
        assert_eq!(node_input_count(expression_node), 0);

        let powi = function.create_node(NODE_POWI, [0.0; 2], 0).unwrap();
        assert_eq!(function.node(powi).unwrap().params, [ParamValue::Int(2)]);

        // A constant's value starts at zero, as upstream's does.
        let constant = function.create_node(NODE_CONSTANT, [0.0; 2], 0).unwrap();
        assert_eq!(
            function.node(constant).unwrap().params,
            [ParamValue::Float(0.0)]
        );
    }

    #[test]
    fn a_custom_input_takes_the_name_of_the_definitions() {
        let mut function = GraphFunction::new();
        function
            .set_input_definitions(vec![
                IoPort::new(NODE_CUSTOM_INPUT, "first", 0),
                IoPort::new(NODE_CUSTOM_INPUT, "second", 0),
            ])
            .unwrap();
        let a = function
            .create_node(NODE_CUSTOM_INPUT, [0.0; 2], 0)
            .unwrap();
        assert_eq!(function.node(a).unwrap().name, "first");
        function
            .set_output_definitions(vec![IoPort::new(NODE_CUSTOM_OUTPUT, "result", 0)])
            .unwrap();
        let b = function
            .create_node(NODE_CUSTOM_OUTPUT, [0.0; 2], 0)
            .unwrap();
        assert_eq!(function.node(b).unwrap().name, "result");
        let c = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        assert_eq!(function.node(c).unwrap().name, "");
    }

    #[test]
    fn definitions_are_checked_before_they_replace_the_old_ones() {
        let mut function = GraphFunction::new();
        function
            .set_input_definitions(vec![IoPort::new(NODE_INPUT_X, "x", 0)])
            .unwrap();
        // An output type among the inputs.
        assert!(function
            .set_input_definitions(vec![IoPort::new(NODE_OUTPUT_SDF, "sdf", 0)])
            .is_err());
        // Two definitions of the same input.
        assert!(function
            .set_input_definitions(vec![
                IoPort::new(NODE_INPUT_X, "x", 0),
                IoPort::new(NODE_INPUT_X, "again", 0),
            ])
            .is_err());
        // A custom input is told apart by its name.
        function
            .set_input_definitions(vec![
                IoPort::new(NODE_INPUT_X, "x", 0),
                IoPort::new(NODE_CUSTOM_INPUT, "a", 0),
                IoPort::new(NODE_CUSTOM_INPUT, "b", 0),
            ])
            .unwrap();
        assert_eq!(function.input_definitions().len(), 3);
        // Weight outputs are told apart by their layer.
        function
            .set_output_definitions(vec![
                IoPort::new(NODE_OUTPUT_WEIGHT, "weight_0", 0),
                IoPort::new(NODE_OUTPUT_WEIGHT, "weight_1", 1),
            ])
            .unwrap();
        assert!(function
            .set_output_definitions(vec![
                IoPort::new(NODE_OUTPUT_WEIGHT, "weight_0", 0),
                IoPort::new(NODE_OUTPUT_WEIGHT, "same", 0),
            ])
            .is_err());
    }

    // ---- connections ----

    #[test]
    fn connections_follow_upstreams_rules() {
        let mut function = GraphFunction::new();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let y = function.create_node(NODE_INPUT_Y, [0.0; 2], 0).unwrap();
        let add = function.create_node(NODE_ADD, [0.0; 2], 0).unwrap();
        let output = function.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        let comment = function.create_node(NODE_COMMENT, [0.0; 2], 0).unwrap();

        assert!(function.can_connect(x, 0, add, 0));
        assert!(
            !function.can_connect(x, 0, add, 2),
            "the input does not exist"
        );
        assert!(
            !function.can_connect(x, 1, add, 0),
            "the output does not exist"
        );
        assert!(
            !function.can_connect(comment, 0, add, 0),
            "a comment has no output"
        );
        // An output node gives no value to another node.
        assert!(!function.can_connect(output, 0, add, 0));
        // No node into itself.
        assert!(!function.can_connect(add, 0, add, 1));

        function.add_connection(x, 0, add, 0).unwrap();
        assert!(
            !function.can_connect(x, 0, add, 0),
            "the wire already exists"
        );
        assert!(!function.can_connect(y, 0, add, 0), "the input is taken");
        assert!(
            function.can_connect(x, 0, add, 1),
            "one output feeds many inputs"
        );

        // A loop: `add` cannot feed itself, nor a node that feeds it.
        assert!(!function.can_connect(add, 0, add, 1));
        let twice = function.create_node(NODE_MULTIPLY, [0.0; 2], 0).unwrap();
        function.add_connection(add, 0, twice, 0).unwrap();
        assert!(!function.can_connect(twice, 0, add, 1));
        assert_eq!(
            function.add_connection(twice, 0, add, 1).unwrap_err(),
            FunctionError::new(Some(twice), "This connection would create a cycle")
        );

        // A wire that is not there cannot be removed.
        function.remove_connection(x, 0, twice, 1).unwrap_err();
        function.remove_connection(x, 0, add, 0).unwrap();
        assert!(function.connection_to(add, 0).is_none());
        assert!(
            function.can_connect(y, 0, add, 0),
            "the input is free again"
        );

        // Removing a node takes its wires along.
        function.add_connection(y, 0, add, 0).unwrap();
        assert_eq!(function.connections().len(), 2);
        function.remove_node(add).unwrap();
        assert!(function.connections().is_empty());
        assert_eq!(
            function.remove_node(add).unwrap_err(),
            FunctionError::new(Some(add), "No node was found with the specified ID")
        );
    }

    #[test]
    fn connections_answer_which_port_they_name() {
        let mut function = GraphFunction::new();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let add = function.create_node(NODE_ADD, [0.0; 2], 0).unwrap();
        assert_eq!(function.input_index(add, "b"), Some(1));
        assert_eq!(function.input_index(add, "nope"), None);
        assert_eq!(function.output_index(x, "x"), Some(0));
        function.add_connection(x, 0, add, 1).unwrap();
        assert_eq!(
            function.connection_to(add, 1),
            Some(Connection {
                src_node: x,
                src_port: 0,
                dst_node: add,
                dst_port: 1,
            })
        );
        assert!(function.is_output_port_valid(x, 0));
        assert!(!function.is_output_port_valid(x, 1));
        assert!(function.is_input_port_valid(add, 1));
        assert!(!function.is_input_port_valid(add, 2));
    }

    // ---- names, parameters, defaults ----

    #[test]
    fn names_gui_and_defaults_belong_to_a_node() {
        let mut function = GraphFunction::new();
        let add = function.create_node(NODE_ADD, [3.0, 4.0], 0).unwrap();
        assert_eq!(function.set_node_name(add, "sum".to_owned()), Ok(true));
        assert_eq!(
            function.set_node_name(add, "sum".to_owned()),
            Ok(false),
            "the same name again"
        );
        assert_eq!(function.find_node_by_name("sum"), add);
        assert_eq!(function.find_node_by_name("other"), NULL_NODE_ID);
        assert_eq!(function.node(add).unwrap().name, "sum");
        assert_eq!(
            function
                .set_node_name(99, "x".to_owned())
                .unwrap_err()
                .node_id,
            Some(99)
        );

        function.set_node_gui_position(add, [10.0, 20.0]).unwrap();
        function.set_node_gui_size(add, [200.0, 100.0]).unwrap();
        assert_eq!(function.node(add).unwrap().gui_position, [10.0, 20.0]);
        assert_eq!(function.node(add).unwrap().gui_size, [200.0, 100.0]);

        assert_eq!(function.set_node_default_input(add, 1, 7.5), Ok(()));
        assert_eq!(function.node(add).unwrap().default_inputs, [0.0, 7.5]);
        assert_eq!(
            function.set_node_default_input_by_name(add, "a", -2.0),
            Ok(())
        );
        assert!(function
            .set_node_default_input_by_name(add, "nope", 1.0)
            .is_err());
        assert!(function.set_node_default_input(add, 5, 1.0).is_err());
        assert_eq!(function.node(add).unwrap().default_inputs, [-2.0, 7.5]);

        assert!(
            !function.node(add).unwrap().autoconnect,
            "an Add has no input that auto-connects"
        );
        function
            .set_node_default_inputs_autoconnect(add, true)
            .unwrap();
        assert!(function.node(add).unwrap().autoconnect);
    }

    #[test]
    fn parameters_are_set_by_index_or_by_name_and_must_fit() {
        let mut function = GraphFunction::new();
        let constant = function.create_node(NODE_CONSTANT, [0.0; 2], 0).unwrap();
        assert_eq!(function.param_index(constant, "value"), Some(0));
        function
            .set_node_param(constant, 0, ParamValue::Float(3.5), &NoFunctions)
            .unwrap();
        assert_eq!(
            function.node(constant).unwrap().params,
            [ParamValue::Float(3.5)]
        );
        // An integer is a float parameter's number too.
        function
            .set_node_param_by_name(constant, "value", ParamValue::Int(4), &NoFunctions)
            .unwrap();
        assert_eq!(
            function.node(constant).unwrap().params,
            [ParamValue::Float(4.0)]
        );
        // A text is not.
        assert!(function
            .set_node_param(constant, 0, ParamValue::Text("4".to_owned()), &NoFunctions)
            .is_err());
        // The wrong resource is not.
        assert!(function
            .set_node_param(constant, 0, ParamValue::Noise(Arc::default()), &NoFunctions)
            .is_err());
        assert!(function
            .set_node_param(constant, 1, ParamValue::Nil, &NoFunctions)
            .is_err());
        assert!(function
            .set_node_param_by_name(constant, "nope", ParamValue::Nil, &NoFunctions)
            .is_err());

        let smoothstep = function.create_node(NODE_SMOOTHSTEP, [0.0; 2], 0).unwrap();
        function
            .set_node_param_by_name(smoothstep, "edge1", ParamValue::Float(9.0), &NoFunctions)
            .unwrap();
        assert_eq!(
            function.node(smoothstep).unwrap().params,
            [ParamValue::Float(0.0), ParamValue::Float(9.0)]
        );
    }

    // ---- lowering: coordinates and defaults ----

    #[test]
    fn an_output_left_unconnected_takes_y_once_the_graph_has_y() {
        // The output's input names y. It takes it only when y is one of the
        // graph's inputs, which it is once a node reads it.
        let mut function = GraphFunction::new();
        let output = function.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        assert_eq!(lowered_sample(&function, &NoFunctions, 3.0, 5.0, 7.0), 0.0);
        let y = function.create_node(NODE_INPUT_Y, [0.0; 2], 0).unwrap();
        assert_eq!(lowered_sample(&function, &NoFunctions, 3.0, 5.0, 7.0), 5.0);
        function
            .set_node_default_inputs_autoconnect(output, false)
            .unwrap();
        assert_eq!(lowered_sample(&function, &NoFunctions, 3.0, 5.0, 7.0), 0.0);
        assert_eq!(y, 2);
    }

    #[test]
    fn inputs_auto_connect_to_the_coordinate_they_name() {
        // A sphere at the origin: its inputs name x, y and z.
        let mut function = GraphFunction::new();
        let sphere = function.create_node(NODE_SDF_SPHERE, [0.0; 2], 0).unwrap();
        output_from(&mut function, sphere, 0);
        assert!(close(
            lowered_sample(&function, &NoFunctions, 0.0, 0.0, 0.0),
            -1.0
        ));
        assert!(close(
            lowered_sample(&function, &NoFunctions, 3.0, 0.0, 0.0),
            2.0
        ));

        // The distance from (x0, y0) to (x, z).
        let mut function = GraphFunction::new();
        let x0 = constant(&mut function, 3.0);
        let y0 = constant(&mut function, 0.0);
        let distance = function.create_node(NODE_DISTANCE_2D, [0.0; 2], 0).unwrap();
        function.add_connection(x0, 0, distance, 0).unwrap();
        function.add_connection(y0, 0, distance, 1).unwrap();
        output_from(&mut function, distance, 0);
        assert!(close(
            lowered_sample(&function, &NoFunctions, 0.0, 0.0, 4.0),
            5.0
        ));
        // Auto-connect off: the inputs take their defaults.
        function
            .set_node_default_inputs_autoconnect(distance, false)
            .unwrap();
        assert!(close(
            lowered_sample(&function, &NoFunctions, 0.0, 0.0, 4.0),
            3.0
        ));
        // A default set on the node wins over the type's.
        function.set_node_default_input(distance, 2, -3.0).unwrap();
        function.set_node_default_input(distance, 3, -4.0).unwrap();
        assert!(close(
            lowered_sample(&function, &NoFunctions, 0.0, 0.0, 4.0),
            52f32.sqrt()
        ));
    }

    #[test]
    fn an_unconnected_input_takes_its_nodes_default() {
        let mut function = GraphFunction::new();
        let ten = constant(&mut function, 10.0);
        let divide = function.create_node(NODE_DIVIDE, [0.0; 2], 0).unwrap();
        function.add_connection(ten, 0, divide, 0).unwrap();
        output_from(&mut function, divide, 0);
        // Upstream's default denominator is 1.
        assert!(close(
            lowered_sample(&function, &NoFunctions, 0.0, 0.0, 0.0),
            10.0
        ));
        function.set_node_default_input(divide, 1, 4.0).unwrap();
        assert!(close(
            lowered_sample(&function, &NoFunctions, 0.0, 0.0, 0.0),
            2.5
        ));

        // A clamp's defaults are -1 and 1.
        function.remove_node(3).unwrap();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let clamp = function.create_node(NODE_CLAMP, [0.0; 2], 0).unwrap();
        function.add_connection(x, 0, clamp, 0).unwrap();
        output_from(&mut function, clamp, 0);
        assert_eq!(lowered_sample(&function, &NoFunctions, 5.0, 0.0, 0.0), 1.0);
        assert_eq!(lowered_sample(&function, &NoFunctions, 0.5, 0.0, 0.0), 0.5);
        assert_eq!(
            lowered_sample(&function, &NoFunctions, -5.0, 0.0, 0.0),
            -1.0
        );
    }

    #[test]
    fn a_relay_passes_its_input_through() {
        let mut function = GraphFunction::new();
        let two = constant(&mut function, 2.0);
        let relay = function.create_node(NODE_RELAY, [0.0; 2], 0).unwrap();
        function.add_connection(two, 0, relay, 0).unwrap();
        let add = function.create_node(NODE_ADD, [0.0; 2], 0).unwrap();
        function.add_connection(relay, 0, add, 0).unwrap();
        function.add_connection(relay, 0, add, 1).unwrap();
        output_from(&mut function, add, 0);
        assert_eq!(lowered_sample(&function, &NoFunctions, 0.0, 0.0, 0.0), 4.0);
        // A relay nothing feeds gives its default.
        function.remove_connection(two, 0, relay, 0).unwrap();
        function.set_node_default_input(relay, 0, 6.0).unwrap();
        assert_eq!(lowered_sample(&function, &NoFunctions, 0.0, 0.0, 0.0), 12.0);
    }

    #[test]
    fn what_feeds_nothing_is_lowered_only_on_request() {
        let mut function = GraphFunction::new();
        let two = constant(&mut function, 2.0);
        let _dead = constant(&mut function, 7.0);
        let output = output_from(&mut function, two, 0);
        // A node that cannot be lowered and feeds nothing is no error: here
        // a curve node without a curve.
        let curve = function.create_node(NODE_CURVE, [0.0; 2], 0).unwrap();
        assert_eq!(lower(&function, &NoFunctions).unwrap().nodes().len(), 2);
        // The whole graph lowers the dead constant and leaves out what it
        // cannot lower.
        let everything = lower_everything(&function, &NoFunctions).unwrap();
        assert_eq!(everything.nodes().len(), 3);
        assert!(everything.nodes().iter().all(|node| node.id != curve));
        // Wired to the output, it is reported, with its node.
        function.remove_node(output).unwrap();
        output_from(&mut function, curve, 0);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(curve), "Curve instance is null")
        );
    }

    #[test]
    fn fastnoise2_nodes_lower_to_the_noise_of_their_resource() {
        use crate::generators::fast_noise2::{Remap, Terrace};
        // The newer pair takes the `FastNoise2` resource; `FastNoise2D` and
        // `FastNoise3D` are upstream's older nodes, which take the port's noise.
        use fastnoise_lite::{CellularReturnType, FractalType, NoiseType};
        let mut function = GraphFunction::new();
        let two = function
            .create_node(NODE_FAST_NOISE_2_2D, [0.0; 2], 0)
            .unwrap();
        output_only(&mut function, two);
        // Without a resource, upstream's message, with the node.
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(two), "Noise instance is null")
        );
        let config = NoiseConfig {
            seed: Some(5),
            frequency: Some(0.02),
            noise_type: Some(NoiseType::Cellular),
            cellular_return_type: Some(CellularReturnType::Distance2Mul),
            fractal_type: Some(FractalType::Ridged),
            fractal_octaves: Some(2),
            terrace: Some(Terrace {
                multiplier: 8.0,
                smoothness: 0.4,
            }),
            remap: Some(Remap {
                in_min: -1.0,
                in_max: 1.0,
                out_min: 0.0,
                out_max: 40.0,
            }),
            ..NoiseConfig::default()
        };
        function
            .set_node_param(
                two,
                0,
                ParamValue::Noise(Arc::new(config.clone())),
                &NoFunctions,
            )
            .unwrap();
        let sampler = config.sampler();
        let points = [(0.0, 0.0), (16.0, 16.0), (100.0, 3.0), (-70.0, 12.0)];
        for (x, z) in points {
            assert_eq!(
                lowered_sample(&function, &NoFunctions, x, 0.0, z),
                sampler.get_noise_2d(x, z),
                "at {x}, {z}"
            );
        }
        // A legacy round trip keeps the resource's noise.
        let legacy =
            GraphFunction::from_legacy_graph(&lower(&function, &NoFunctions).unwrap()).unwrap();
        assert_eq!(
            lowered_sample(&legacy, &NoFunctions, 3.0, 0.0, 4.0),
            sampler.get_noise_2d(3.0, 4.0)
        );
        // 3D takes the three coordinates.
        let three = function
            .create_node(NODE_FAST_NOISE_2_3D, [0.0; 2], 0)
            .unwrap();
        output_only(&mut function, three);
        function
            .set_node_param(
                three,
                0,
                ParamValue::Noise(Arc::new(config.clone())),
                &NoFunctions,
            )
            .unwrap();
        for (x, y, z) in [(3.0, 4.0, 5.0), (-20.0, 33.0, 1.0)] {
            assert_eq!(
                lowered_sample(&function, &NoFunctions, x, y, z),
                sampler.get_noise_3d(x, y, z)
            );
        }
    }

    #[test]
    fn gradient_nodes_give_where_the_warp_moves_the_position() {
        use crate::generators::noise::WarpConfig;
        let mut function = GraphFunction::new();
        let two = function
            .create_node(NODE_FAST_NOISE_GRADIENT_2D, [0.0; 2], 0)
            .unwrap();
        output_only(&mut function, two);
        // Without a warp, upstream's message, with the node.
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(two), "ZN_FastNoiseLiteGradient instance is null")
        );
        let warp = WarpConfig {
            noise_type: Some(fastnoise_lite::DomainWarpType::OpenSimplex2),
            seed: Some(7),
            frequency: Some(0.05),
            amplitude: Some(30.0),
            fractal_type: Some(fastnoise_lite::FractalType::DomainWarpProgressive),
            fractal_octaves: Some(3),
            ..WarpConfig::default()
        };
        function
            .set_node_param(
                two,
                0,
                ParamValue::Warp(Arc::new(warp.clone())),
                &NoFunctions,
            )
            .unwrap();
        let built = warp.build();
        // Left alone the node takes x and z.
        assert_eq!(
            node_input_autoconnect(function.node(two).unwrap(), 1),
            AutoConnect::Z
        );
        for (output, of_axis) in [(0u32, 0usize), (1, 1)] {
            function
                .remove_node(
                    function
                        .nodes()
                        .iter()
                        .find(|node| node.type_id == NODE_OUTPUT_SDF)
                        .unwrap()
                        .id,
                )
                .unwrap();
            output_from(&mut function, two, output);
            for (x, z) in [(0.0, 0.0), (16.0, 16.0), (100.0, 3.0), (-70.0, 12.0)] {
                let (wx, wy) = built.domain_warp_2d(x, z);
                let expected = [wx, wy][of_axis];
                assert_eq!(
                    lowered_sample(&function, &NoFunctions, x, 0.0, z),
                    expected,
                    "out {} at {x}, {z}",
                    ['x', 'y'][of_axis]
                );
                // What the warp moves a position by is never more than its
                // amplitude, so each output lies within it of its input.
                assert!((expected - [x, z][of_axis]).abs() <= 30.0);
            }
            // A legacy round trip keeps the warp and the output.
            let legacy =
                GraphFunction::from_legacy_graph(&lower(&function, &NoFunctions).unwrap()).unwrap();
            assert_eq!(
                legacy
                    .nodes()
                    .iter()
                    .filter(|node| node.type_id == NODE_FAST_NOISE_GRADIENT_2D)
                    .count(),
                1,
                "the node comes back as one gradient node: {:?}",
                legacy.nodes()
            );
            let (wx, wy) = built.domain_warp_2d(5.0, -3.0);
            assert_eq!(
                lowered_sample(&legacy, &NoFunctions, 5.0, 0.0, -3.0),
                [wx, wy][of_axis]
            );
        }
        // 3D gives the three axes.
        let three = function
            .create_node(NODE_FAST_NOISE_GRADIENT_3D, [0.0; 2], 0)
            .unwrap();
        function
            .set_node_param(
                three,
                0,
                ParamValue::Warp(Arc::new(warp.clone())),
                &NoFunctions,
            )
            .unwrap();
        for output in 0..3u32 {
            function
                .remove_node(
                    function
                        .nodes()
                        .iter()
                        .find(|node| node.type_id == NODE_OUTPUT_SDF)
                        .unwrap()
                        .id,
                )
                .unwrap();
            output_from(&mut function, three, output);
            let (wx, wy, wz) = built.domain_warp_3d(3.0, 4.0, 5.0);
            assert_eq!(
                lowered_sample(&function, &NoFunctions, 3.0, 4.0, 5.0),
                [wx, wy, wz][output as usize]
            );
        }
    }

    #[test]
    fn spots_lower_with_their_parameters_and_upstreams_checks() {
        use crate::generators::spot_noise::{spot_center_2d, SpotGridConfig};
        let mut function = GraphFunction::new();
        let two = function.create_node(NODE_SPOTS_2D, [0.0; 2], 0).unwrap();
        output_only(&mut function, two);
        // Left alone, a spots node has upstream's defaults, takes x and z,
        // and its radius port reads 5 where nothing feeds it.
        let defaults = SpotNoise::new(42, 32.0, 0.9).unwrap();
        let (cx, cz) = spot_center_2d(
            SpotGridConfig {
                cell_size: 32.0,
                jitter: 0.9,
                spot_radius: 0.0,
                seed: 42,
            },
            2,
            -3,
        );
        let points = [
            (0.0, 0.0),
            (16.0, 16.0),
            (100.0, 3.0),
            (-70.0, 12.0),
            (cx, cz),
        ];
        for (x, z) in points {
            assert_eq!(
                lowered_sample(&function, &NoFunctions, x, 0.0, z),
                defaults.noise_2d(x, z, 5.0),
                "at {x}, {z}"
            );
        }
        assert_eq!(lowered_sample(&function, &NoFunctions, cx, 0.0, cz), 1.0);
        // The radius is an input: what feeds it is the radius.
        let nine = constant(&mut function, 9.0);
        function.add_connection(nine, 0, two, 2).unwrap();
        for (x, z) in points {
            assert_eq!(
                lowered_sample(&function, &NoFunctions, x, 0.0, z),
                defaults.noise_2d(x, z, 9.0),
                "at {x}, {z}"
            );
        }
        // The parameters are read where they are: seed, cell size, jitter.
        function
            .set_node_param(two, 0, ParamValue::Int(7), &NoFunctions)
            .unwrap();
        function
            .set_node_param(two, 1, ParamValue::Float(16.0), &NoFunctions)
            .unwrap();
        function
            .set_node_param(two, 2, ParamValue::Float(0.0), &NoFunctions)
            .unwrap();
        let small = SpotNoise::new(7, 16.0, 0.0).unwrap();
        for (x, z) in points {
            assert_eq!(
                lowered_sample(&function, &NoFunctions, x, 0.0, z),
                small.noise_2d(x, z, 9.0),
                "at {x}, {z}"
            );
        }
        // 3D takes the three coordinates.
        let three = function.create_node(NODE_SPOTS_3D, [0.0; 2], 0).unwrap();
        output_only(&mut function, three);
        function
            .set_node_param(three, 1, ParamValue::Float(10.0), &NoFunctions)
            .unwrap();
        let ten = SpotNoise::new(42, 10.0, 0.9).unwrap();
        for (x, y, z) in [(3.0, 4.0, 5.0), (-20.0, 33.0, 1.0), (0.25, 0.5, 0.75)] {
            assert_eq!(
                lowered_sample(&function, &NoFunctions, x, y, z),
                ten.noise_3d(x, y, z, 5.0)
            );
        }
        // Upstream's checks, each reported with the node that failed. The
        // jitter comes first, as upstream checks it.
        for (jitter, cell_size, message) in [
            (
                ParamValue::Float(-0.5),
                ParamValue::Float(10.0),
                "Jitter cannot be negative",
            ),
            (
                ParamValue::Float(1.5),
                ParamValue::Float(-1.0),
                "Jitter must be between 0 and 1",
            ),
            (
                ParamValue::Float(0.9),
                ParamValue::Float(-1.0),
                "Cell size cannot be negative",
            ),
            (
                ParamValue::Float(0.9),
                ParamValue::Float(0.0),
                "Cell size is too small",
            ),
            (
                ParamValue::Float(0.9),
                ParamValue::Nil,
                "Cell size is too small",
            ),
            (
                ParamValue::Nil,
                ParamValue::Float(0.005),
                "Cell size is too small",
            ),
        ] {
            function
                .set_node_param(three, 1, cell_size, &NoFunctions)
                .unwrap();
            function
                .set_node_param(three, 2, jitter, &NoFunctions)
                .unwrap();
            assert_eq!(
                lower(&function, &NoFunctions).unwrap_err(),
                FunctionError::new(Some(three), message)
            );
        }
    }

    #[test]
    fn two_sdf_outputs_do_not_lower() {
        let mut function = GraphFunction::new();
        function.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        let second = function.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(second), "Multiple SDF outputs are not supported")
        );
        // An output of another kind is lowered beside the SDF one: here a
        // weight of layer 0, which nothing feeds. A comment and a preview
        // are not outputs.
        function.remove_node(second).unwrap();
        function
            .create_node(NODE_OUTPUT_WEIGHT, [0.0; 2], 0)
            .unwrap();
        function.create_node(NODE_COMMENT, [0.0; 2], 0).unwrap();
        function.create_node(NODE_SDF_PREVIEW, [0.0; 2], 0).unwrap();
        let lowered = lower(&function, &NoFunctions).unwrap();
        assert_eq!(lowered.nodes().len(), 2);
        assert_eq!(
            lowered
                .nodes()
                .iter()
                .filter_map(|node| node.kind.output_kind())
                .collect::<Vec<_>>(),
            [GraphOutput::Sdf, GraphOutput::Weight(0)]
        );
    }

    #[test]
    fn outputs_follow_upstreams_rules() {
        let single = |function: &mut GraphFunction, type_id: u32| {
            function.create_node(type_id, [0.0; 2], 0).unwrap()
        };
        let weight = |function: &mut GraphFunction, layer: i64| {
            let id = function
                .create_node(NODE_OUTPUT_WEIGHT, [0.0; 2], 0)
                .unwrap();
            function
                .set_node_param(id, 0, ParamValue::Int(layer), &NoFunctions)
                .unwrap();
            id
        };

        // One type output, and one single texture. Upstream reports the
        // second single texture with the type's message; the port says which.
        let mut function = GraphFunction::new();
        single(&mut function, NODE_OUTPUT_SDF);
        let first_type = single(&mut function, NODE_OUTPUT_TYPE);
        let second_type = single(&mut function, NODE_OUTPUT_TYPE);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(second_type), "Multiple TYPE outputs are not supported")
        );
        function.remove_node(first_type).unwrap();
        function.remove_node(second_type).unwrap();
        let first_single = single(&mut function, NODE_OUTPUT_SINGLE_TEXTURE);
        let second_single = single(&mut function, NODE_OUTPUT_SINGLE_TEXTURE);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(
                Some(second_single),
                "Multiple SINGLE_TEXTURE outputs are not supported"
            )
        );
        function.remove_node(second_single).unwrap();

        // A single texture and weight outputs cannot both be.
        let weight_three = weight(&mut function, 3);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(
                Some(first_single),
                "Using both OutputWeight nodes and an OutputSingleTexture node is not allowed"
            )
        );
        function.remove_node(first_single).unwrap();

        // Each weight on its own layer, among sixteen.
        function.remove_node(weight_three).unwrap();
        let negative = weight(&mut function, -1);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(
                Some(negative),
                "Cannot use negative layer index in weight output"
            )
        );
        function.remove_node(negative).unwrap();
        let past = weight(&mut function, 16);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(past), "Weight layers cannot exceed 16")
        );
        function.remove_node(past).unwrap();
        let first = weight(&mut function, 3);
        let second = weight(&mut function, 3);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(
                Some(second),
                "Only one weight output node can use layer index 3, found duplicate"
            )
        );
        function.remove_node(first).unwrap();
        function.remove_node(second).unwrap();
        for layer in 0..16 {
            weight(&mut function, layer);
        }
        let too_many = weight(&mut function, 7);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(too_many), "Cannot use more than 16 weight outputs")
        );
    }

    #[test]
    fn the_other_outputs_lower_by_what_feeds_them() {
        use crate::generators::graph::GraphOutput;
        // Weights by layer, whatever order they come in; a type output and a
        // single texture read what feeds them.
        let mut function = GraphFunction::new();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let y = function.create_node(NODE_INPUT_Y, [0.0; 2], 0).unwrap();
        let constant = constant(&mut function, 4.5);
        let mut weight_ids = Vec::new();
        for (layer, source) in [(9, x), (2, y), (5, constant)] {
            let id = function
                .create_node(NODE_OUTPUT_WEIGHT, [0.0; 2], 0)
                .unwrap();
            function
                .set_node_param(id, 0, ParamValue::Int(layer), &NoFunctions)
                .unwrap();
            function.add_connection(source, 0, id, 0).unwrap();
            weight_ids.push((layer, id));
        }
        let kind = function.create_node(NODE_OUTPUT_TYPE, [0.0; 2], 0).unwrap();
        function.add_connection(y, 0, kind, 0).unwrap();
        let sdf = function.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        function.add_connection(x, 0, sdf, 0).unwrap();
        let lowered = lower(&function, &NoFunctions).unwrap();
        let outputs = lowered
            .nodes()
            .iter()
            .filter_map(|node| node.kind.output_kind())
            .collect::<Vec<_>>();
        assert_eq!(
            outputs,
            [
                GraphOutput::Sdf,
                GraphOutput::Type,
                GraphOutput::Weight(2),
                GraphOutput::Weight(5),
                GraphOutput::Weight(9)
            ]
        );
        for (_, id) in weight_ids {
            function.remove_node(id).unwrap();
        }
        let texture = function
            .create_node(NODE_OUTPUT_SINGLE_TEXTURE, [0.0; 2], 0)
            .unwrap();
        function.add_connection(constant, 0, texture, 0).unwrap();
        assert_eq!(
            lower(&function, &NoFunctions)
                .unwrap()
                .nodes()
                .iter()
                .filter_map(|node| node.kind.output_kind())
                .collect::<Vec<_>>(),
            [
                GraphOutput::Sdf,
                GraphOutput::Type,
                GraphOutput::SingleTexture
            ]
        );

        // An SDF or a type output is required.
        function.remove_node(sdf).unwrap();
        function.remove_node(kind).unwrap();
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(
                None,
                "An SDF or TYPE output is required for the graph to be valid."
            )
        );
        function.remove_node(texture).unwrap();
        let id = function
            .create_node(NODE_OUTPUT_WEIGHT, [0.0; 2], 0)
            .unwrap();
        function.add_connection(constant, 0, id, 0).unwrap();
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(
                None,
                "An SDF or TYPE output is required for the graph to be valid."
            )
        );
        // A type output alone is a graph.
        let kind = function.create_node(NODE_OUTPUT_TYPE, [0.0; 2], 0).unwrap();
        function.add_connection(x, 0, kind, 0).unwrap();
        let lowered = lower(&function, &NoFunctions).unwrap();
        assert_eq!(
            lowered
                .nodes()
                .iter()
                .filter_map(|node| node.kind.output_kind())
                .collect::<Vec<_>>(),
            [GraphOutput::Type, GraphOutput::Weight(0)]
        );
        // What it gives: the type is x, the weight is the constant.
        let compiled = CompiledGraph::compile(&lowered).unwrap();
        let (xs, zs) = ([7.0], [0.0]);
        let mut out = Vec::new();
        compiled.generate_slice(
            &GraphInputs {
                x: &xs,
                y: 0.0,
                z: &zs,
            },
            1,
            &mut CompiledScratch::new(),
            &mut out,
            false,
        );
        assert_eq!(
            out,
            [
                (GraphOutput::Type, vec![7.0]),
                (GraphOutput::Weight(0), vec![4.5])
            ]
        );
        // With no output at all, the graph lowers to nothing.
        function.remove_node(kind).unwrap();
        function.remove_node(id).unwrap();
        assert!(lower(&function, &NoFunctions).unwrap().nodes().is_empty());
    }

    #[test]
    fn a_custom_input_is_for_a_called_function() {
        let mut function = GraphFunction::new();
        let input = function
            .create_node(NODE_CUSTOM_INPUT, [0.0; 2], 0)
            .unwrap();
        function.set_node_name(input, "height".to_owned()).unwrap();
        let relay = function.create_node(NODE_RELAY, [0.0; 2], 0).unwrap();
        function.add_connection(input, 0, relay, 0).unwrap();
        output_from(&mut function, relay, 0);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(
                Some(input),
                "Custom inputs are not allowed in the main graph"
            )
        );
    }

    // ---- lowering: expressions ----

    #[test]
    fn an_expression_reads_the_inputs_it_names() {
        let mut function = GraphFunction::new();
        let expression = function.create_node(NODE_EXPRESSION, [0.0; 2], 0).unwrap();
        function
            .set_expression_node_inputs(expression, vec!["a".to_owned(), "b".to_owned()])
            .unwrap();
        function
            .set_node_param(
                expression,
                0,
                ParamValue::Text("a * b + 1".to_owned()),
                &NoFunctions,
            )
            .unwrap();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let three = constant(&mut function, 3.0);
        assert_eq!(function.input_index(expression, "b"), Some(1));
        function.add_connection(x, 0, expression, 0).unwrap();
        function.add_connection(three, 0, expression, 1).unwrap();
        output_from(&mut function, expression, 0);
        assert!(close(
            lowered_sample(&function, &NoFunctions, 2.0, 0.0, 0.0),
            7.0
        ));
    }

    #[test]
    fn expression_inputs_are_named_by_the_rules() {
        let mut function = GraphFunction::new();
        let expression = function.create_node(NODE_EXPRESSION, [0.0; 2], 0).unwrap();
        let add = function.create_node(NODE_ADD, [0.0; 2], 0).unwrap();
        fn bad(function: &mut GraphFunction, node: u32, names: &[&str]) -> FunctionError {
            function
                .set_expression_node_inputs(
                    node,
                    names.iter().map(|name| name.to_string()).collect(),
                )
                .unwrap_err()
        }
        assert_eq!(
            bad(&mut function, expression, &["ok", "2nd"]).message,
            "'2nd' is not a valid identifier"
        );
        assert_eq!(
            bad(&mut function, expression, &["same", "same"]).message,
            "'same' names two inputs"
        );
        assert_eq!(
            bad(&mut function, add, &["a"]),
            FunctionError::new(Some(add), "The node is not an Expression")
        );
        function
            .set_expression_node_inputs(expression, vec!["a".to_owned()])
            .unwrap();
        function.add_connection(add, 0, expression, 0).unwrap();
        assert_eq!(
            bad(&mut function, expression, &["b"]).message,
            "Cannot change input ports if connections exist, disconnect them first."
        );
        // The input names count as inputs for wires and defaults.
        assert_eq!(node_input_count(function.node(expression).unwrap()), 1);
        assert!(!function.is_input_port_valid(expression, 1));
    }

    #[test]
    fn a_broken_expression_names_its_node() {
        let mut function = GraphFunction::new();
        let expression = function.create_node(NODE_EXPRESSION, [0.0; 2], 0).unwrap();
        function
            .set_node_param(
                expression,
                0,
                ParamValue::Text("x +".to_owned()),
                &NoFunctions,
            )
            .unwrap();
        output_from(&mut function, expression, 0);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err().node_id,
            Some(expression)
        );
        // Without a parameter the expression is zero.
        function
            .set_node_param(expression, 0, ParamValue::Nil, &NoFunctions)
            .unwrap();
        assert_eq!(lowered_sample(&function, &NoFunctions, 9.0, 9.0, 9.0), 0.0);
    }

    // ---- lowering: the math nodes ----

    #[test]
    fn the_math_nodes_compute_what_upstreams_do() {
        let mut function = GraphFunction::new();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let with = |function: &mut GraphFunction, kind: u32, param: Option<(usize, ParamValue)>| {
            let node = function.create_node(kind, [0.0; 2], 0).unwrap();
            function.add_connection(x, 0, node, 0).unwrap();
            if let Some((index, value)) = param {
                function
                    .set_node_param(node, index, value, &NoFunctions)
                    .unwrap();
            }
            node
        };
        let stepify = with(&mut function, NODE_STEPIFY, None);
        function.set_node_default_input(stepify, 1, 2.0).unwrap();
        output_only(&mut function, stepify);
        assert_eq!(lowered_sample(&function, &NoFunctions, 3.3, 0.0, 0.0), 4.0);
        assert_eq!(lowered_sample(&function, &NoFunctions, -0.4, 0.0, 0.0), 0.0);

        let wrap = with(&mut function, NODE_WRAP, None);
        function.set_node_default_input(wrap, 1, 5.0).unwrap();
        output_only(&mut function, wrap);
        assert_eq!(lowered_sample(&function, &NoFunctions, 7.0, 0.0, 0.0), 2.0);
        assert_eq!(lowered_sample(&function, &NoFunctions, -1.0, 0.0, 0.0), 4.0);

        let powi = with(&mut function, NODE_POWI, Some((0, ParamValue::Int(3))));
        output_only(&mut function, powi);
        assert_eq!(lowered_sample(&function, &NoFunctions, 2.0, 0.0, 0.0), 8.0);
        function
            .set_node_param(powi, 0, ParamValue::Int(0), &NoFunctions)
            .unwrap();
        assert_eq!(lowered_sample(&function, &NoFunctions, 2.0, 0.0, 0.0), 1.0);
        function
            .set_node_param(powi, 0, ParamValue::Int(-1), &NoFunctions)
            .unwrap();
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err().message,
            "Power cannot be negative"
        );

        let pow = with(&mut function, NODE_POW, None);
        output_only(&mut function, pow);
        assert_eq!(lowered_sample(&function, &NoFunctions, 3.0, 0.0, 0.0), 9.0);

        let select = function.create_node(NODE_SELECT, [0.0; 2], 0).unwrap();
        let one = constant(&mut function, 1.0);
        let two = constant(&mut function, 2.0);
        function.add_connection(one, 0, select, 0).unwrap();
        function.add_connection(two, 0, select, 1).unwrap();
        function.add_connection(x, 0, select, 2).unwrap();
        function
            .set_node_param(select, 0, ParamValue::Float(1.5), &NoFunctions)
            .unwrap();
        output_only(&mut function, select);
        assert_eq!(lowered_sample(&function, &NoFunctions, 1.0, 0.0, 0.0), 1.0);
        assert_eq!(lowered_sample(&function, &NoFunctions, 2.0, 0.0, 0.0), 2.0);
        assert_eq!(lowered_sample(&function, &NoFunctions, 1.5, 0.0, 0.0), 2.0);

        let clamp_c = with(&mut function, NODE_CLAMP_C, None);
        function
            .set_node_param_by_name(clamp_c, "min", ParamValue::Float(2.0), &NoFunctions)
            .unwrap();
        function
            .set_node_param_by_name(clamp_c, "max", ParamValue::Float(3.0), &NoFunctions)
            .unwrap();
        output_only(&mut function, clamp_c);
        assert_eq!(lowered_sample(&function, &NoFunctions, 10.0, 0.0, 0.0), 3.0);
        assert_eq!(
            lowered_sample(&function, &NoFunctions, -10.0, 0.0, 0.0),
            2.0
        );
        assert_eq!(lowered_sample(&function, &NoFunctions, 2.5, 0.0, 0.0), 2.5);

        let remap = with(&mut function, NODE_REMAP, None);
        function
            .set_node_param_by_name(remap, "max1", ParamValue::Float(9.0), &NoFunctions)
            .unwrap();
        output_only(&mut function, remap);
        assert_eq!(lowered_sample(&function, &NoFunctions, 0.0, 0.0, 0.0), 4.0);
        assert_eq!(lowered_sample(&function, &NoFunctions, 1.0, 0.0, 0.0), 9.0);

        let mix = function.create_node(NODE_MIX, [0.0; 2], 0).unwrap();
        function.add_connection(one, 0, mix, 0).unwrap();
        function.add_connection(two, 0, mix, 1).unwrap();
        function.add_connection(x, 0, mix, 2).unwrap();
        output_only(&mut function, mix);
        assert_eq!(
            lowered_sample(&function, &NoFunctions, 0.25, 0.0, 0.0),
            1.25
        );
    }

    #[test]
    fn smoothstep_is_the_math_helpers() {
        let mut function = GraphFunction::new();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let smoothstep = function.create_node(NODE_SMOOTHSTEP, [0.0; 2], 0).unwrap();
        function.add_connection(x, 0, smoothstep, 0).unwrap();
        function
            .set_node_param_by_name(smoothstep, "edge0", ParamValue::Float(1.0), &NoFunctions)
            .unwrap();
        function
            .set_node_param_by_name(smoothstep, "edge1", ParamValue::Float(3.0), &NoFunctions)
            .unwrap();
        output_from(&mut function, smoothstep, 0);
        for at in [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.75, 3.0, 4.0] {
            assert_eq!(
                lowered_sample(&function, &NoFunctions, at, 0.0, 0.0),
                smoothstep_f32(1.0, 3.0, at),
                "at {at}"
            );
        }
        // Edges that are equal give the first, not a division by zero.
        function
            .set_node_param_by_name(smoothstep, "edge1", ParamValue::Float(1.0), &NoFunctions)
            .unwrap();
        assert_eq!(lowered_sample(&function, &NoFunctions, 50.0, 0.0, 0.0), 1.0);
    }

    #[test]
    fn normalize_gives_four_outputs() {
        let mut function = GraphFunction::new();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let y = function.create_node(NODE_INPUT_Y, [0.0; 2], 0).unwrap();
        let z = function.create_node(NODE_INPUT_Z, [0.0; 2], 0).unwrap();
        let normalize = function
            .create_node(NODE_NORMALIZE_3D, [0.0; 2], 0)
            .unwrap();
        function.add_connection(x, 0, normalize, 0).unwrap();
        function.add_connection(y, 0, normalize, 1).unwrap();
        function.add_connection(z, 0, normalize, 2).unwrap();
        assert_eq!(
            (0..4)
                .map(|index| node_output_name(function.node(normalize).unwrap(), index))
                .collect::<Vec<_>>(),
            [Some("nx"), Some("ny"), Some("nz"), Some("len")]
        );
        output_from(&mut function, normalize, 3);
        assert!(close(
            lowered_sample(&function, &NoFunctions, 3.0, 0.0, 4.0),
            5.0
        ));
        let first_output = 5;
        function.remove_node(first_output).unwrap();
        let second_output = output_from(&mut function, normalize, 1);
        assert_eq!(second_output, 6);
        let unit_y = 1.0 / 2f32.sqrt();
        assert!(close(
            lowered_sample(&function, &NoFunctions, 3.0, 3.0, 0.0),
            unit_y
        ));
        // Two nodes read the same vector: one normalization, two components.
        let graph = lower(&function, &NoFunctions).unwrap();
        assert_eq!(graph.nodes().len(), 5);
        function.remove_node(second_output).unwrap();
        // Where the length is zero the components are zero, not NaN.
        output_from(&mut function, normalize, 0);
        assert_eq!(lowered_sample(&function, &NoFunctions, 0.0, 0.0, 0.0), 0.0);
    }

    #[test]
    fn resources_a_node_needs_report_their_node_when_missing() {
        let mut function = GraphFunction::new();
        let curve = function.create_node(NODE_CURVE, [0.0; 2], 0).unwrap();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        function.add_connection(x, 0, curve, 0).unwrap();
        output_from(&mut function, curve, 0);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(curve), "Curve instance is null")
        );
        function
            .set_node_param(
                curve,
                0,
                ParamValue::Curve(Arc::new(Curve::identity(16))),
                &NoFunctions,
            )
            .unwrap();
        assert!(close(
            lowered_sample(&function, &NoFunctions, 0.25, 0.0, 0.0),
            0.25
        ));

        function.remove_node(3).unwrap();
        let noise = function
            .create_node(NODE_FAST_NOISE_3D, [0.0; 2], 0)
            .unwrap();
        assert_eq!(
            function.set_node_param(noise, 0, ParamValue::Noise(Arc::default()), &NoFunctions),
            Ok(())
        );
        function.remove_node(2).unwrap();
        output_from(&mut function, noise, 0);
        let first = lowered_sample(&function, &NoFunctions, 1.5, 2.5, 3.5);
        let second = lowered_sample(&function, &NoFunctions, 1.5, 2.5, 3.5);
        assert!(first.is_finite() && first == second, "{first} and {second}");
    }

    #[test]
    fn an_image_reads_in_pixel_coordinates_repeated_past_its_edges() {
        let mut function = GraphFunction::new();
        let image = function.create_node(NODE_IMAGE_2D, [0.0; 2], 0).unwrap();
        function
            .set_node_param(
                image,
                0,
                ParamValue::Image(Arc::new(Image2D::from_data(2, 2, vec![0.0, 1.0, 2.0, 3.0]))),
                &NoFunctions,
            )
            .unwrap();
        let x = function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        function.add_connection(x, 0, image, 0).unwrap();
        // `y` is left to auto-connect: the coordinate z.
        output_from(&mut function, image, 0);
        fn at(function: &GraphFunction, x: f32, z: f32) -> f32 {
            lowered_sample(function, &NoFunctions, x, 0.0, z)
        }
        assert_eq!(at(&function, 1.0, 0.0), 1.0);
        assert_eq!(at(&function, 0.0, 1.0), 2.0);
        assert_eq!(at(&function, 2.0, 0.0), 0.0, "repeated past the right edge");
        assert_eq!(
            at(&function, -1.0, -1.0),
            3.0,
            "and past the left and top ones"
        );
        function
            .set_node_param_by_name(image, "filter", ParamValue::Int(1), &NoFunctions)
            .unwrap();
        assert_eq!(at(&function, 0.5, 0.0), 0.5);
        assert_eq!(at(&function, 1.5, 0.5), 1.5);
        // An empty image is refused, as upstream does.
        function
            .set_node_param(
                image,
                0,
                ParamValue::Image(Arc::new(Image2D::new_filled(0, 0, 0.0))),
                &NoFunctions,
            )
            .unwrap();
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(image), "Image is empty")
        );
    }

    #[test]
    fn a_sphere_heightmap_lifts_the_sphere_by_the_image() {
        let mut function = GraphFunction::new();
        let planet = function
            .create_node(NODE_SDF_SPHERE_HEIGHTMAP, [0.0; 2], 0)
            .unwrap();
        // The coordinates are left to auto-connect.
        output_from(&mut function, planet, 0);
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(planet), "Image instance is null")
        );
        // A 2×2 image. A point on the +x axis looks at its lower right pixel,
        // and one on the +z axis halfway between the two of its bottom row.
        function
            .set_node_param(
                planet,
                0,
                ParamValue::Image(Arc::new(Image2D::from_data(
                    2,
                    2,
                    vec![0.0, 0.5, 0.25, 1.0],
                ))),
                &NoFunctions,
            )
            .unwrap();
        // Upstream's distance adds 0.0001 to the length.
        let at = |function: &GraphFunction, x: f32, y: f32, z: f32| {
            (
                lowered_sample(function, &NoFunctions, x, y, z),
                (x * x + y * y + z * z).sqrt() + 0.0001,
            )
        };
        // Radius 10 and factor 1, by default. Two from the surface is within
        // reach of a heightmap that spans one.
        let (value, distance) = at(&function, 12.0, 0.0, 0.0);
        assert_eq!(value, distance - 10.0 - 1.0);
        let (value, distance) = at(&function, 0.0, 0.0, 12.0);
        assert_eq!(value, distance - 10.0 - 0.625);
        // `radius` and `factor` are the second and the third parameter.
        function
            .set_node_param(planet, 2, ParamValue::Float(4.0), &NoFunctions)
            .unwrap();
        let (value, distance) = at(&function, 12.0, 0.0, 0.0);
        assert_eq!(value, distance - 10.0 - 4.0);
        function
            .set_node_param(planet, 1, ParamValue::Int(20), &NoFunctions)
            .unwrap();
        // Eight inside a sphere of 20: out of the heightmap's reach, which
        // spans 4 and a margin, so the sphere's own distance.
        let (value, distance) = at(&function, 12.0, 0.0, 0.0);
        assert_eq!(value, distance - 20.0);
        // An empty image is refused, with upstream's message for the node
        // that reads it the first time.
        function
            .set_node_param(
                planet,
                0,
                ParamValue::Image(Arc::new(Image2D::new_filled(0, 0, 0.0))),
                &NoFunctions,
            )
            .unwrap();
        assert_eq!(
            lower(&function, &NoFunctions).unwrap_err(),
            FunctionError::new(Some(planet), "Image is empty")
        );
    }

    // ---- lowering: functions ----

    #[test]
    fn a_function_node_expands_where_it_stands() {
        let mut registry = Registry::default();
        let mut inner = GraphFunction::new();
        inner
            .set_input_definitions(vec![IoPort::new(NODE_CUSTOM_INPUT, "height", 0)])
            .unwrap();
        inner
            .set_output_definitions(vec![IoPort::new(NODE_CUSTOM_OUTPUT, "double", 0)])
            .unwrap();
        let height = inner.create_node(NODE_CUSTOM_INPUT, [0.0; 2], 0).unwrap();
        let twice = inner.create_node(NODE_ADD, [0.0; 2], 0).unwrap();
        let out = inner.create_node(NODE_CUSTOM_OUTPUT, [0.0; 2], 0).unwrap();
        inner.add_connection(height, 0, twice, 0).unwrap();
        inner.add_connection(height, 0, twice, 1).unwrap();
        inner.add_connection(twice, 0, out, 0).unwrap();
        let inner_handle = registry.add(inner);

        let mut main = GraphFunction::new();
        let seven = constant(&mut main, 7.0);
        let call = main
            .create_function_node(Some(99), inner_handle, [0.0; 2], 0, &registry)
            .unwrap();
        let call_node = main.node(call).unwrap();
        assert_eq!(call_node.params, [ParamValue::Function(inner_handle)]);
        assert_eq!(node_input_name(call_node, 0), Some("height"));
        assert_eq!(node_output_name(call_node, 0), Some("double"));
        assert_eq!(node_input_count(call_node), 1);
        assert!(call_node.autoconnect);
        assert_eq!(main.input_index(call, "height"), Some(0));
        assert_eq!(main.output_index(call, "double"), Some(0));
        assert_eq!(main.param_index(call, "_function"), Some(0));
        output_from(&mut main, call, 0);
        // An input of the call that nothing feeds is zero inside.
        assert_eq!(lowered_sample(&main, &registry, 0.0, 0.0, 0.0), 0.0);
        // Its default goes in.
        main.set_node_default_input_by_name(call, "height", 5.0)
            .unwrap();
        assert_eq!(lowered_sample(&main, &registry, 0.0, 0.0, 0.0), 10.0);
        // And a wire.
        main.add_connection(seven, 0, call, 0).unwrap();
        assert_eq!(lowered_sample(&main, &registry, 0.0, 0.0, 0.0), 14.0);
    }

    #[test]
    fn a_functions_inputs_are_what_feeds_the_call() {
        let mut registry = Registry::default();
        // A function that defines nothing: its definitions come from its graph.
        let mut inner = GraphFunction::new();
        let x = inner.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let square = inner.create_node(NODE_MULTIPLY, [0.0; 2], 0).unwrap();
        let out = inner.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        inner.add_connection(x, 0, square, 0).unwrap();
        inner.add_connection(x, 0, square, 1).unwrap();
        inner.add_connection(square, 0, out, 0).unwrap();
        let inner_handle = registry.add(inner);

        let mut main = GraphFunction::new();
        let z = main.create_node(NODE_INPUT_Z, [0.0; 2], 0).unwrap();
        let call = main
            .create_function_node(None, inner_handle, [0.0; 2], 0, &registry)
            .unwrap();
        assert_eq!(node_input_name(main.node(call).unwrap(), 0), Some("x"));
        assert_eq!(node_output_name(main.node(call).unwrap(), 0), Some("sdf"));
        main.add_connection(z, 0, call, 0).unwrap();
        output_from(&mut main, call, 0);
        assert_eq!(lowered_sample(&main, &registry, 1.0, 2.0, 3.0), 9.0);
        // Left alone, the call's input names x: it auto-connects to x.
        main.remove_connection(z, 0, call, 0).unwrap();
        assert_eq!(lowered_sample(&main, &registry, 4.0, 2.0, 3.0), 16.0);
        // An output the call does not have.
        assert!(lower(&main, &registry).is_ok());
        main.remove_node(3).unwrap();
        assert_eq!(
            main.add_connection(call, 1, 3, 0).unwrap_err().message,
            "Source port doesn't exist"
        );
    }

    #[test]
    fn inside_a_function_an_input_node_is_the_functions_own() {
        let mut registry = Registry::default();
        // Inside, `sdf` auto-connects to y: the function's own y, or zero.
        let mut inner = GraphFunction::new();
        inner.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        let inner_handle = registry.add(inner);

        let mut main = GraphFunction::new();
        let call = main
            .create_function_node(None, inner_handle, [0.0; 2], 0, &registry)
            .unwrap();
        // The call has no input for y: the function does not define one.
        assert_eq!(node_input_count(main.node(call).unwrap()), 0);
        assert_eq!(node_output_count(main.node(call).unwrap()), 1);
        output_from(&mut main, call, 0);
        assert_eq!(lowered_sample(&main, &registry, 0.0, 9.0, 0.0), 0.0);

        // A function that defines y gives it to the call, which auto-connects to y.
        let mut with_y = GraphFunction::new();
        let y = with_y.create_node(NODE_INPUT_Y, [0.0; 2], 0).unwrap();
        let out = with_y.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        with_y.add_connection(y, 0, out, 0).unwrap();
        with_y.auto_pick_inputs_and_outputs();
        let with_y_handle = registry.add(with_y);
        let mut main = GraphFunction::new();
        let call = main
            .create_function_node(None, with_y_handle, [0.0; 2], 0, &registry)
            .unwrap();
        assert_eq!(node_input_name(main.node(call).unwrap(), 0), Some("y"));
        assert_eq!(
            node_input_autoconnect(main.node(call).unwrap(), 0),
            AutoConnect::Y
        );
        output_from(&mut main, call, 0);
        assert_eq!(lowered_sample(&main, &registry, 0.0, 9.0, 0.0), 9.0);
    }

    #[test]
    fn functions_nest_and_cannot_call_themselves() {
        let mut registry = Registry::default();
        // `square`: x squared.
        let mut square = GraphFunction::new();
        let x = square.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let product = square.create_node(NODE_MULTIPLY, [0.0; 2], 0).unwrap();
        let out = square.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        square.add_connection(x, 0, product, 0).unwrap();
        square.add_connection(x, 0, product, 1).unwrap();
        square.add_connection(product, 0, out, 0).unwrap();
        let square_handle = registry.add(square);

        // `fourth`: square, squared.
        let mut fourth = GraphFunction::new();
        let first = fourth
            .create_function_node(None, square_handle, [0.0; 2], 0, &registry)
            .unwrap();
        let second = fourth
            .create_function_node(None, square_handle, [0.0; 2], 0, &registry)
            .unwrap();
        let out = fourth.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        fourth.add_connection(first, 0, second, 0).unwrap();
        fourth.add_connection(second, 0, out, 0).unwrap();
        let fourth_handle = registry.add(fourth);

        let mut main = GraphFunction::new();
        let call = main
            .create_function_node(None, fourth_handle, [0.0; 2], 0, &registry)
            .unwrap();
        output_from(&mut main, call, 0);
        assert_eq!(lowered_sample(&main, &registry, 3.0, 0.0, 0.0), 81.0);

        // No function calls itself.
        assert_eq!(
            main.create_function_node(Some(fourth_handle), fourth_handle, [0.0; 2], 0, &registry),
            Err(FunctionError::new(None, "Cannot add function to itself"))
        );
        // A function that is not there is not added.
        assert_eq!(
            main.create_function_node(None, 0, [0.0; 2], 0, &registry),
            Err(FunctionError::new(None, "Cannot add null function"))
        );
        // `square` calls nothing yet: a fourth power that calls it would make
        // a cycle, and is refused.
        let mut back = GraphFunction::new();
        assert_eq!(
            back.create_function_node(Some(square_handle), fourth_handle, [0.0; 2], 0, &registry),
            Err(FunctionError::new(
                None,
                "Cannot add function indirectly referencing itself"
            ))
        );
        assert!(main.contains_reference_to(square_handle, &registry, MAX_FUNCTION_DEPTH));
        assert!(!back.contains_reference_to(square_handle, &registry, MAX_FUNCTION_DEPTH));
        // Too deep is the same as a cycle.
        assert!(main.contains_reference_to(1234, &registry, 0));
    }

    #[test]
    fn a_cycle_made_behind_the_calls_back_is_caught_when_lowering() {
        let mut registry = Registry::default();
        let mut outer = GraphFunction::new();
        // The inner function outputs zero for now.
        let mut inner = GraphFunction::new();
        inner.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        let inner_handle = registry.add(inner);
        let call = outer
            .create_function_node(None, inner_handle, [0.0; 2], 0, &registry)
            .unwrap();
        let out = outer.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        outer.add_connection(call, 0, out, 0).unwrap();
        let outer_handle = registry.add(outer.clone());
        assert_eq!(lowered_sample(&outer, &registry, 0.0, 0.0, 0.0), 0.0);

        // Now the inner function calls the outer one. Nothing refused that:
        // lowering meets the cycle.
        let mut inner = GraphFunction::new();
        let back_call = inner
            .create_function_node(None, outer_handle, [0.0; 2], 0, &registry)
            .unwrap();
        let inner_out = inner.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        inner.add_connection(back_call, 0, inner_out, 0).unwrap();
        registry.replace(inner_handle, inner);
        assert_eq!(
            lower(&outer, &registry).unwrap_err().node_id,
            Some(call),
            "the error names the node whose function calls back"
        );
    }

    #[test]
    fn a_function_whose_definitions_changed_keeps_its_calls_workable() {
        let mut registry = Registry::default();
        let mut inner = GraphFunction::new();
        inner
            .set_input_definitions(vec![IoPort::new(NODE_CUSTOM_INPUT, "a", 0)])
            .unwrap();
        inner
            .set_output_definitions(vec![IoPort::new(NODE_OUTPUT_SDF, "sdf", 0)])
            .unwrap();
        let a = inner.create_node(NODE_CUSTOM_INPUT, [0.0; 2], 0).unwrap();
        let out = inner.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        inner.add_connection(a, 0, out, 0).unwrap();
        let handle = registry.add(inner);

        let mut main = GraphFunction::new();
        let one = constant(&mut main, 1.0);
        let two = constant(&mut main, 2.0);
        let call = main
            .create_function_node(None, handle, [0.0; 2], 0, &registry)
            .unwrap();
        main.add_connection(one, 0, call, 0).unwrap();
        output_from(&mut main, call, 0);
        assert_eq!(lowered_sample(&main, &registry, 0.0, 0.0, 0.0), 1.0);

        // The function loses its input and gains an output.
        let mut inner = GraphFunction::new();
        inner
            .set_output_definitions(vec![
                IoPort::new(NODE_OUTPUT_SDF, "sdf", 0),
                IoPort::new(NODE_OUTPUT_WEIGHT, "weight_0", 0),
            ])
            .unwrap();
        let constant = inner.create_node(NODE_CONSTANT, [0.0; 2], 0).unwrap();
        inner
            .set_node_param(constant, 0, ParamValue::Float(8.0), &NoFunctions)
            .unwrap();
        let out = inner.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        inner.add_connection(constant, 0, out, 0).unwrap();
        registry.replace(handle, inner);

        // Before the call is brought up to date, the wire to its lost input
        // is dropped, and the function's new input, if any, is zero.
        assert_eq!(lowered_sample(&main, &registry, 0.0, 0.0, 0.0), 8.0);
        // Brought up to date: the call has no input and two outputs.
        main.update_function_nodes(&registry);
        let call_node = main.node(call).unwrap();
        assert_eq!(node_input_count(call_node), 0);
        assert_eq!(node_output_count(call_node), 2);
        assert!(main.connection_to(call, 0).is_none());
        assert_eq!(lowered_sample(&main, &registry, 0.0, 0.0, 0.0), 8.0);
        assert!(!main.can_connect(two, 0, call, 0));
        let _ = two;
        // A function's parameter cannot be anything but a function.
        assert!(main
            .set_node_param(call, 0, ParamValue::Nil, &registry)
            .is_err());
    }

    #[test]
    fn a_definition_left_empty_is_picked_from_the_graph_and_the_other_stays() {
        let mut registry = Registry::default();
        let mut inner = GraphFunction::new();
        inner
            .set_input_definitions(vec![IoPort::new(NODE_CUSTOM_INPUT, "a", 0)])
            .unwrap();
        let a = inner.create_node(NODE_CUSTOM_INPUT, [0.0; 2], 0).unwrap();
        let out = inner.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        inner.add_connection(a, 0, out, 0).unwrap();
        let handle = registry.add(inner);

        // The outputs are not defined: a call takes the one the graph has.
        let mut main = GraphFunction::new();
        let one = constant(&mut main, 1.0);
        let call = main
            .create_function_node(None, handle, [0.0; 2], 0, &registry)
            .unwrap();
        let call_node = main.node(call).unwrap();
        assert_eq!(node_input_count(call_node), 1);
        assert_eq!(node_output_count(call_node), 1);
        assert_eq!(node_output_name(call_node, 0), Some("sdf"));
        main.add_connection(one, 0, call, 0).unwrap();
        output_from(&mut main, call, 0);
        assert_eq!(lowered_sample(&main, &registry, 0.0, 0.0, 0.0), 1.0);

        // The other way round: inputs are picked where the function reads x.
        let mut reads_x = GraphFunction::new();
        reads_x
            .set_output_definitions(vec![IoPort::new(NODE_OUTPUT_SDF, "sdf", 0)])
            .unwrap();
        let x = reads_x.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        let out = reads_x.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        reads_x.add_connection(x, 0, out, 0).unwrap();
        let handle = registry.add(reads_x);
        // Another caller: a graph has one SDF output.
        let mut other = GraphFunction::new();
        let call = other
            .create_function_node(None, handle, [0.0; 2], 0, &registry)
            .unwrap();
        let call_node = other.node(call).unwrap();
        assert_eq!(node_input_count(call_node), 1);
        assert_eq!(node_input_name(call_node, 0), Some("x"));
        let five = constant(&mut other, 5.0);
        other.add_connection(five, 0, call, 0).unwrap();
        output_from(&mut other, call, 0);
        assert_eq!(lowered_sample(&other, &registry, 0.0, 0.0, 0.0), 5.0);
    }

    #[test]
    fn a_call_is_checked_before_it_is_added_and_no_other_function_is_read_to_add_it() {
        let mut registry = Registry::default();
        let mut inner = GraphFunction::new();
        inner
            .set_output_definitions(vec![IoPort::new(NODE_OUTPUT_SDF, "sdf", 0)])
            .unwrap();
        let constant = inner.create_node(NODE_CONSTANT, [0.0; 2], 0).unwrap();
        inner
            .set_node_param(constant, 0, ParamValue::Float(8.0), &NoFunctions)
            .unwrap();
        let out = inner.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        inner.add_connection(constant, 0, out, 0).unwrap();
        let handle = registry.add(inner.clone());

        // Checked apart, with no lock to matter here, then added with no
        // resolver at all.
        let mut main = GraphFunction::new();
        let prepared = main.prepare_function_node(None, handle, &registry).unwrap();
        assert_eq!(prepared.outputs.len(), 1);
        let call = main
            .add_function_node(prepared, handle, [3.0, 4.0], 7)
            .unwrap();
        assert_eq!(call, 7);
        let node = main.node(call).unwrap();
        assert_eq!(node.gui_position, [3.0, 4.0]);
        assert_eq!(node_output_count(node), 1);
        output_from(&mut main, call, 0);
        assert_eq!(lowered_sample(&main, &registry, 0.0, 0.0, 0.0), 8.0);

        // The same function set again leaves the ports alone.
        main.set_node_function(call, resolve_function(handle, &registry).unwrap(), handle)
            .unwrap();
        assert_eq!(node_output_count(main.node(call).unwrap()), 1);
        assert_eq!(lowered_sample(&main, &registry, 0.0, 0.0, 0.0), 8.0);
        // Another node is not made a call.
        assert!(main
            .set_node_function(call, resolve_function(handle, &registry).unwrap(), handle)
            .is_ok());
        let plain = main.create_node(NODE_COMMENT, [0.0; 2], 0).unwrap();
        assert!(main
            .set_node_function(plain, resolve_function(handle, &registry).unwrap(), handle)
            .is_err());

        // Refused before anything is added: a function calling itself.
        assert!(inner
            .prepare_function_node(Some(handle), handle, &registry)
            .is_err());
        assert_eq!(inner.node_count(), 2);
    }

    // ---- definitions, paste ----

    #[test]
    fn definitions_are_picked_from_what_the_graph_uses_in_upstreams_order() {
        let mut function = GraphFunction::new();
        let b = function
            .create_node(NODE_CUSTOM_INPUT, [0.0; 2], 0)
            .unwrap();
        function.set_node_name(b, "b".to_owned()).unwrap();
        function.create_node(NODE_INPUT_Z, [0.0; 2], 0).unwrap();
        let a = function
            .create_node(NODE_CUSTOM_INPUT, [0.0; 2], 0)
            .unwrap();
        function.set_node_name(a, "a".to_owned()).unwrap();
        function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        function.create_node(NODE_OUTPUT_SDF, [0.0; 2], 0).unwrap();
        let weight = function
            .create_node(NODE_OUTPUT_WEIGHT, [0.0; 2], 0)
            .unwrap();
        function
            .set_node_param(weight, 0, ParamValue::Int(3), &NoFunctions)
            .unwrap();
        // A second input of a type already there changes nothing.
        function.create_node(NODE_INPUT_X, [0.0; 2], 0).unwrap();
        // An auto-connecting input that nothing feeds names a coordinate.
        let noise = function.create_node(NODE_NOISE_2D, [0.0; 2], 0).unwrap();
        assert_eq!(
            node_input_autoconnect(function.node(noise).unwrap(), 1),
            AutoConnect::Z
        );

        function.auto_pick_inputs_and_outputs();
        fn names(ports: &[IoPort]) -> Vec<(u32, String, u32)> {
            ports
                .iter()
                .map(|port| (port.type_id, port.name.clone(), port.sub_index))
                .collect()
        }
        fn text(items: &[(u32, &str, u32)]) -> Vec<(u32, String, u32)> {
            items
                .iter()
                .map(|(type_id, name, sub_index)| (*type_id, (*name).to_owned(), *sub_index))
                .collect()
        }
        assert_eq!(
            names(function.input_definitions()),
            text(&[
                (NODE_INPUT_X, "x", 0),
                (NODE_INPUT_Z, "z", 0),
                (NODE_CUSTOM_INPUT, "a", 0),
                (NODE_CUSTOM_INPUT, "b", 0),
            ])
        );
        // A weight output is named after its output port and its layer.
        assert_eq!(
            names(function.output_definitions()),
            text(&[
                (NODE_OUTPUT_SDF, "sdf", 0),
                (NODE_OUTPUT_WEIGHT, "_out_3", 3),
            ])
        );
        // Lowering picks on a copy: the function keeps the definitions it has.
        function.set_input_definitions(Vec::new()).unwrap();
        lower(&function, &NoFunctions).unwrap();
        assert!(function.input_definitions().is_empty());
    }

    #[test]
    fn paste_copies_nodes_and_wires() {
        let mut source = GraphFunction::new();
        let x = source.create_node(NODE_INPUT_X, [1.0, 1.0], 0).unwrap();
        let twice = source.create_node(NODE_MULTIPLY, [2.0, 2.0], 0).unwrap();
        source.add_connection(x, 0, twice, 0).unwrap();
        source.add_connection(x, 0, twice, 1).unwrap();
        source.set_node_name(twice, "twice".to_owned()).unwrap();
        source.set_node_gui_size(twice, [50.0, 40.0]).unwrap();

        let mut target = GraphFunction::new();
        target.create_node(NODE_INPUT_Y, [0.0; 2], 0).unwrap();
        target
            .paste_graph_with_pre_generated_ids(&source, &[], [10.0, 20.0])
            .unwrap();
        assert_eq!(
            target
                .nodes()
                .iter()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert_eq!(target.node(3).unwrap().gui_position, [12.0, 22.0]);
        assert_eq!(target.node(3).unwrap().name, "twice");
        assert_eq!(target.node(3).unwrap().gui_size, [50.0, 40.0]);
        assert_eq!(
            target.connections(),
            [
                Connection {
                    src_node: 2,
                    src_port: 0,
                    dst_node: 3,
                    dst_port: 0
                },
                Connection {
                    src_node: 2,
                    src_port: 0,
                    dst_node: 3,
                    dst_port: 1
                },
            ]
        );
        // The resources are shared, not copied.
        assert_eq!(target.node(3).unwrap().params, twice_params(&source, twice));

        // With ids of its own: one per node, none twice, none taken.
        let mut other = GraphFunction::new();
        other
            .paste_graph_with_pre_generated_ids(&source, &[7, 5], [0.0; 2])
            .unwrap();
        assert_eq!(
            other.nodes().iter().map(|node| node.id).collect::<Vec<_>>(),
            [5, 7]
        );
        assert_eq!(other.connection_to(5, 0).unwrap().src_node, 7);
        assert_eq!(
            other
                .paste_graph_with_pre_generated_ids(&source, &[7, 5], [0.0; 2])
                .unwrap_err(),
            FunctionError::new(Some(7), "A node with this ID already exists")
        );
        assert_eq!(
            other
                .paste_graph_with_pre_generated_ids(&source, &[9, 9], [0.0; 2])
                .unwrap_err(),
            FunctionError::new(Some(9), "A node ID is given twice")
        );
        assert_eq!(
            other
                .paste_graph_with_pre_generated_ids(&source, &[9], [0.0; 2])
                .unwrap_err(),
            FunctionError::new(
                None,
                "The destination needs one node ID per node of the graph"
            )
        );
    }

    fn twice_params(source: &GraphFunction, id: u32) -> Vec<ParamValue> {
        source.node(id).unwrap().params.clone()
    }

    // ---- the port's first graph model ----

    #[test]
    fn a_legacy_graph_lowers_to_what_it_was() {
        let mut legacy = Graph::new();
        let x = legacy.push(NodeKind::InputX);
        let c = legacy.push(NodeKind::Constant(2.5));
        let add = legacy.push(NodeKind::Add {
            a: Some(GraphPort::new(x)),
            b: Some(GraphPort::new(c)),
        });
        let y = legacy.push(NodeKind::InputY);
        let z = legacy.push(NodeKind::InputZ);
        let expression = legacy.push(NodeKind::Expression {
            x: Some(GraphPort::new(add)),
            y: Some(GraphPort::new(y)),
            z: Some(GraphPort::new(z)),
            expr: Arc::new(
                ExpressionNode::new("x + y * z", &[("x", 0), ("y", 1), ("z", 2)]).unwrap(),
            ),
        });
        let sphere = legacy.push(NodeKind::SdfSphere {
            x: Some(GraphPort::new(x)),
            y: Some(GraphPort::new(y)),
            z: Some(GraphPort::new(z)),
            radius: None,
        });
        let union = legacy.push(NodeKind::SdfUnion {
            a: Some(GraphPort::new(expression)),
            b: Some(GraphPort::new(sphere)),
        });
        legacy.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(union)),
        });

        let function = GraphFunction::from_legacy_graph(&legacy).unwrap();
        assert_eq!(function.node_count(), legacy.nodes().len());
        // No legacy node auto-connects, and every default is zero but a radius.
        assert!(function.nodes().iter().all(|node| !node.autoconnect));
        assert_eq!(
            function.node(7).unwrap().type_id, // the sphere
            NODE_SDF_SPHERE
        );
        assert_eq!(
            function.node(7).unwrap().default_inputs,
            [0.0, 0.0, 0.0, 1.0]
        );
        for (x, y, z) in [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0), (-4.0, 0.5, 2.0)] {
            let expected = sample(&legacy, x, y, z).unwrap();
            let actual = sample(&lower(&function, &NoFunctions).unwrap(), x, y, z).unwrap();
            assert_eq!(actual, expected, "at ({x}, {y}, {z})");
        }
        // The whole graph, as the runtime holds it, is the graph it came from.
        // A hard union is written by the node it is: a smooth one without
        // smoothness.
        let everything = lower_everything(&function, &NoFunctions).unwrap();
        assert_eq!(
            crate::generators::graph::graph_to_json(&everything),
            crate::generators::graph::graph_to_json(&legacy)
                .replace("\"kind\":\"SdfUnion\"", "\"kind\":\"SdfSmoothUnion\"")
        );
    }

    #[test]
    fn legacy_defaults_stay_zero_as_they_were() {
        // The first model divided by zero as zero; the typed one by default 1.
        let mut legacy = Graph::new();
        let ten = legacy.push(NodeKind::Constant(10.0));
        let divide = legacy.push(NodeKind::Divide {
            a: Some(GraphPort::new(ten)),
            b: None,
        });
        legacy.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(divide)),
        });
        let function = GraphFunction::from_legacy_graph(&legacy).unwrap();
        assert_eq!(sample(&legacy, 0.0, 0.0, 0.0), Some(0.0));
        assert_eq!(lowered_sample(&function, &NoFunctions, 0.0, 0.0, 0.0), 0.0);
    }

    #[test]
    fn push_legacy_matches_the_index_the_first_model_gave() {
        let mut function = GraphFunction::new();
        let sdf = function.push_legacy(&NodeKind::InputSdf).unwrap();
        let x = function.push_legacy(&NodeKind::InputX).unwrap();
        let y = function.push_legacy(&NodeKind::InputY).unwrap();
        let z = function.push_legacy(&NodeKind::InputZ).unwrap();
        let one = function.push_legacy(&NodeKind::Constant(1.0)).unwrap();
        let sphere = function
            .push_legacy(&NodeKind::SdfSphere {
                x: Some(GraphPort::new(x)),
                y: Some(GraphPort::new(y)),
                z: Some(GraphPort::new(z)),
                radius: Some(GraphPort::new(one)),
            })
            .unwrap();
        let union = function
            .push_legacy(&NodeKind::Min {
                a: Some(GraphPort::new(sdf)),
                b: Some(GraphPort::new(sphere)),
            })
            .unwrap();
        let output = function
            .push_legacy(&NodeKind::OutputSdf {
                a: Some(GraphPort::new(union)),
            })
            .unwrap();
        assert_eq!(
            [sdf, x, y, z, one, sphere, union, output],
            [0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(function.node_count(), 8);
        assert_eq!(function.connections().len(), 7);
        assert_eq!(
            function.connection_to(8, 0).unwrap(),
            Connection {
                src_node: 7,
                src_port: 0,
                dst_node: 8,
                dst_port: 0,
            }
        );
        let graph = lower(&function, &NoFunctions).unwrap();
        // The brush a tool uses: a unit sphere added to what is there.
        assert!(close(sample(&graph, 0.0, 0.0, 0.0).unwrap(), -1.0));
        // A port that names a node the graph does not hold is refused.
        function
            .push_legacy(&NodeKind::Sin {
                a: Some(GraphPort::new(99)),
            })
            .unwrap_err();
        assert_eq!(function.node_count(), 8);
    }

    #[test]
    fn a_legacy_component_feeds_what_reads_it() {
        let mut legacy = Graph::new();
        let x = legacy.push(NodeKind::InputX);
        let y = legacy.push(NodeKind::InputY);
        let z = legacy.push(NodeKind::InputZ);
        let ny = legacy.push(NodeKind::VectorComponent {
            x: Some(GraphPort::new(x)),
            y: Some(GraphPort::new(y)),
            z: Some(GraphPort::new(z)),
            component: VectorComponent::Y,
        });
        let twice = legacy.push(NodeKind::Multiply {
            a: Some(GraphPort::new(ny)),
            b: Some(GraphPort::new(ny)),
        });
        legacy.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(twice)),
        });
        assert_eq!(legacy.nodes().len(), 6);
        let function = GraphFunction::from_legacy_graph(&legacy).unwrap();
        // The normalization is one node; what reads it takes y from it.
        assert_eq!(function.node(4).unwrap().type_id, NODE_NORMALIZE_3D);
        assert_eq!(function.connection_to(5, 0).unwrap().src_port, 1);
        let expected = sample(&legacy, 3.0, 4.0, 0.0).unwrap();
        assert!(close(expected, 0.64));
        assert_eq!(
            lowered_sample(&function, &NoFunctions, 3.0, 4.0, 0.0),
            expected
        );

        // One node at a time, as `add_node` adds them.
        let mut piecewise = GraphFunction::new();
        piecewise.push_legacy(&NodeKind::InputX).unwrap();
        piecewise.push_legacy(&NodeKind::InputY).unwrap();
        piecewise.push_legacy(&NodeKind::InputZ).unwrap();
        piecewise
            .push_legacy(&NodeKind::VectorComponent {
                x: Some(GraphPort::new(0)),
                y: Some(GraphPort::new(1)),
                z: Some(GraphPort::new(2)),
                component: VectorComponent::Y,
            })
            .unwrap();
        piecewise
            .push_legacy(&NodeKind::Multiply {
                a: Some(GraphPort::new(3)),
                b: Some(GraphPort::new(3)),
            })
            .unwrap();
        piecewise
            .push_legacy(&NodeKind::OutputSdf {
                a: Some(GraphPort::new(4)),
            })
            .unwrap();
        assert_eq!(piecewise.connections(), function.connections());
        assert_eq!(
            lowered_sample(&piecewise, &NoFunctions, 3.0, 4.0, 0.0),
            expected
        );
    }

    #[test]
    fn a_legacy_image_and_expression_survive_the_round_trip() {
        let mut legacy = Graph::new();
        let x = legacy.push(NodeKind::InputX);
        let image = legacy.push(NodeKind::Image2D {
            x: Some(GraphPort::new(x)),
            y: None,
            image: Arc::new(Image2D::new_filled(4, 4, 0.75)),
        });
        let scaled = legacy.push(NodeKind::Multiply {
            a: Some(GraphPort::new(image)),
            b: Some(GraphPort::new(x)),
        });
        legacy.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(scaled)),
        });
        let function = GraphFunction::from_legacy_graph(&legacy).unwrap();
        let node = function.node(2).unwrap();
        assert_eq!(node.type_id, NODE_IMAGE_2D);
        assert_eq!(node.params[1], ParamValue::Int(1));
        assert_eq!(lowered_sample(&function, &NoFunctions, 4.0, 0.0, 0.0), 3.0);
        // The cosine node is written as the expression it is.
        let mut cos = Graph::new();
        let x = cos.push(NodeKind::InputX);
        cos.push(NodeKind::Cos {
            a: Some(GraphPort::new(x)),
        });
        cos.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(1)),
        });
        let function = GraphFunction::from_legacy_graph(&cos).unwrap();
        assert_eq!(function.node(2).unwrap().type_id, NODE_EXPRESSION);
        assert_eq!(function.node(2).unwrap().input_names, ["x"]);
        assert_eq!(
            function.node(2).unwrap().params,
            [ParamValue::Text("cos(x)".to_owned())]
        );
        let lowered = lower(&function, &NoFunctions).unwrap();
        assert_eq!(sample(&lowered, 0.0, 0.0, 0.0), sample(&cos, 0.0, 0.0, 0.0));
    }
}
