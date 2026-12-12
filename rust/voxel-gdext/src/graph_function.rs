//! `VoxelGraphFunction`: the graph a script edits, node by node and wire by
//! wire. The graph itself is `voxel_core::generators::graph::function`; this
//! file turns what Godot passes into it, and reports what it refuses.

use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use godot::classes::image::Format as ImageFormat;
use godot::classes::{Curve, IResource, Image, Resource};
use godot::obj::InstanceId;
use godot::prelude::*;

use voxel_core::generators::graph::function::{
    self as core, FunctionNode, FunctionResolver, GraphFunction, IoPort, ParamSpec, ParamType,
    ParamValue,
};
use voxel_core::generators::graph::image::Image2D;
use voxel_core::generators::graph::{
    CompiledGraph, CompiledScratch, Graph, GraphInputs, GraphOutput, NodeKind,
};

/// Finds the function a node calls, by the id of its resource.
pub(crate) struct FunctionsById {
    /// The function being edited. Its state is locked by the caller, so a
    /// snapshot of it answers for its id.
    edited: Option<(u64, Arc<GraphFunction>)>,
    /// Functions already read, answered without binding them.
    read: HashMap<u64, Arc<GraphFunction>>,
    /// Whether a function not read yet is taken from its resource. Only where
    /// no lock of a function is held: two functions each reading the other
    /// under their own lock would wait forever.
    binds: bool,
}

impl FunctionsById {
    /// `function` answers for `handle`; every other function is read from its
    /// resource when first asked. No lock of a function may be held for
    /// writing while this is asked.
    pub(crate) fn with_edited(function: &GraphFunction, handle: u64) -> Self {
        Self {
            edited: Some((handle, Arc::new(function.clone()))),
            read: HashMap::new(),
            binds: true,
        }
    }

    /// Only the functions in `read`. It never binds, so a caller may hold the
    /// lock of a function while this answers for another.
    pub(crate) fn frozen(read: HashMap<u64, Arc<GraphFunction>>) -> Self {
        Self {
            edited: None,
            read,
            binds: false,
        }
    }

    /// Every function from its resource.
    fn binding() -> Self {
        Self {
            edited: None,
            read: HashMap::new(),
            binds: true,
        }
    }
}

impl FunctionResolver for FunctionsById {
    fn resolve(&self, handle: u64) -> Option<Arc<GraphFunction>> {
        if let Some((edited_handle, snapshot)) = &self.edited {
            if *edited_handle == handle {
                return Some(snapshot.clone());
            }
        }
        if let Some(function) = self.read.get(&handle) {
            return Some(function.clone());
        }
        if !self.binds {
            return None;
        }
        let id = InstanceId::try_from_i64(handle as i64)?;
        // A reference for as long as the snapshot is taken.
        let resource = Gd::<VoxelGraphFunctionGD>::try_from_instance_id(id).ok()?;
        let snapshot = resource.bind().read().function.clone();
        Some(Arc::new(snapshot))
    }
}

/// Every function the nodes of `function` call, and those call in turn, each
/// read on its own: no lock is held while another is taken.
fn functions_called_by(function: &GraphFunction) -> HashMap<u64, Arc<GraphFunction>> {
    fn called(function: &GraphFunction) -> impl Iterator<Item = u64> + '_ {
        function.nodes().iter().filter_map(|node| {
            match (node.type_id == core::NODE_FUNCTION, node.params.first()) {
                (true, Some(ParamValue::Function(handle))) => Some(*handle),
                _ => None,
            }
        })
    }
    let resolver = FunctionsById::binding();
    let mut read: HashMap<u64, Arc<GraphFunction>> = HashMap::new();
    let mut pending: Vec<u64> = called(function).collect();
    while let Some(handle) = pending.pop() {
        if read.contains_key(&handle) {
            continue;
        }
        let Some(called_function) = resolver.resolve(handle) else {
            continue;
        };
        pending.extend(called(&called_function));
        read.insert(handle, called_function);
    }
    read
}

fn handle_of(function: &Gd<VoxelGraphFunctionGD>) -> u64 {
    function.instance_id().to_i64() as u64
}

fn report(method: &str, error: &core::FunctionError) {
    godot_error!("VoxelGraphFunction.{method}: {error}");
}

/// Set one entry of a dictionary of variants.
fn set_field(dictionary: &mut VarDictionary, key: &str, value: impl ToGodot) {
    dictionary.set(key, &value.to_variant());
}

fn missing_node(method: &str, node_id: i64) {
    report(
        method,
        &core::FunctionError::new(
            u32::try_from(node_id).ok(),
            "No node was found with the specified ID",
        ),
    );
}

/// The graph's SDF output at one point, or `None` when it lowers to nothing
/// that outputs.
pub(crate) fn sample_sdf(graph: &Graph, x: f32, y: f32, z: f32) -> Option<f32> {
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

/// The value a parameter takes from a script: what the core keeps, and the
/// resource as Godot has it, when it is one. As upstream, a number is read
/// wherever one is asked for, whether the script passed a float, an integer
/// or a bool, and a parameter set to nothing stays so until the graph reads
/// it, where it is zero. What is not the kind the parameter takes is refused
/// and reported, where upstream keeps it and reads zero.
fn param_from_variant(
    param: &ParamSpec,
    value: &Variant,
) -> Result<(ParamValue, Option<Variant>), String> {
    if value.is_nil() {
        return Ok((ParamValue::Nil, None));
    }
    Ok(match param.ty {
        ParamType::Float => (
            ParamValue::Float(number_of(value).ok_or("the parameter takes a number")? as f32),
            None,
        ),
        ParamType::Int => (
            ParamValue::Int(integer_of(value).ok_or("the parameter takes an integer")?),
            None,
        ),
        ParamType::Text => {
            let value = value
                .try_to::<GString>()
                .map_err(|_| "the parameter takes text".to_owned())?;
            (ParamValue::Text(value.to_string()), None)
        }
        ParamType::Resource { class } => {
            let resource = value
                .try_to::<Gd<Resource>>()
                .map_err(|_| "the parameter takes a resource".to_owned())?;
            let core_value = match class {
                "Curve" => ParamValue::Curve(Arc::new(
                    crate::generators::core_curve_from_resource(&resource)
                        .ok_or_else(|| "the parameter takes a Curve or a ZN_Curve".to_owned())?,
                )),
                "Image" => {
                    let image = resource
                        .clone()
                        .try_cast::<Image>()
                        .map_err(|_| "the parameter takes an Image".to_owned())?;
                    ParamValue::Image(Arc::new(core_image(&image)?))
                }
                "VoxelGraphFunction" => {
                    let function = resource
                        .clone()
                        .try_cast::<VoxelGraphFunctionGD>()
                        .map_err(|_| "the parameter takes a VoxelGraphFunction".to_owned())?;
                    ParamValue::Function(handle_of(&function))
                }
                _ if crate::generators::is_gradient_resource(&resource) => {
                    ParamValue::Warp(Arc::new(
                        crate::generators::warp_config_from_resource(&resource).ok_or_else(
                            || "the parameter takes a ZN_FastNoiseLiteGradient".to_owned(),
                        )?,
                    ))
                }
                _ => ParamValue::Noise(Arc::new(
                    crate::generators::noise_config_from_resource(&resource)
                        .ok_or_else(|| "the parameter takes a noise resource".to_owned())?,
                )),
            };
            (core_value, Some(value.clone()))
        }
    })
}

/// A variant as a number: a float, an integer or a bool, as Godot reads one.
fn number_of(value: &Variant) -> Option<f64> {
    match value.get_type() {
        VariantType::FLOAT => value.try_to::<f64>().ok(),
        VariantType::INT => value.try_to::<i64>().ok().map(|value| value as f64),
        VariantType::BOOL => value.try_to::<bool>().ok().map(f64::from),
        _ => None,
    }
}

/// The same as an integer: a float is cut off, as Godot does.
fn integer_of(value: &Variant) -> Option<i64> {
    match value.get_type() {
        VariantType::INT => value.try_to::<i64>().ok(),
        VariantType::FLOAT => value.try_to::<f64>().ok().map(|value| value as i64),
        VariantType::BOOL => value.try_to::<bool>().ok().map(i64::from),
        _ => None,
    }
}

/// An image as the core reads it: the red of every pixel.
fn core_image(image: &Gd<Image>) -> Result<Image2D, String> {
    if image.is_compressed() {
        return Err("the Image has a compressed format, which is not supported".to_owned());
    }
    let (width, height) = (image.get_width(), image.get_height());
    if width <= 0 || height <= 0 {
        return Err("the Image is empty".to_owned());
    }
    if i64::from(width) * i64::from(height) > crate::resources3::MAX_GENERATED_IMAGE_PIXELS {
        return Err(format!(
            "the Image has more than {} pixels",
            crate::resources3::MAX_GENERATED_IMAGE_PIXELS
        ));
    }
    let mut data = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            data.push(image.get_pixel(x, y).r);
        }
    }
    Ok(Image2D::from_data(width as u32, height as u32, data))
}

/// The Godot resources set as node parameters, by node and parameter.
type NodeResources = HashMap<(u32, usize), Variant>;

/// A resource as Godot has it, made from what the core keeps: for a node the
/// port's first model brought, which holds a curve, a noise or an image no
/// script ever handed over.
fn resource_from_core(value: &ParamValue) -> Option<Variant> {
    match value {
        ParamValue::Curve(curve) => {
            // The curve as the core reads it, sampled point by point.
            const POINTS: usize = 33;
            let mut resource = Curve::new_gd();
            for index in 0..POINTS {
                let t = index as f32 / (POINTS - 1) as f32;
                resource.add_point(Vector2::new(t, curve.sample(t)));
            }
            for index in 0..POINTS as i32 {
                resource.set_point_right_mode(index, godot::classes::curve::TangentMode::LINEAR);
                resource.set_point_left_mode(index, godot::classes::curve::TangentMode::LINEAR);
            }
            Some(resource.to_variant())
        }
        // The first model's noise has the sampler's own settings.
        ParamValue::Noise(_) => Some(crate::resources3::FastNoiseLiteGD::new_gd().to_variant()),
        ParamValue::Warp(warp) => {
            Some(crate::resources3::FastNoiseLiteGradientGD::from_warp(warp).to_variant())
        }
        ParamValue::Image(image) => {
            let mut bytes = Vec::with_capacity((image.width() * image.height()) as usize * 4);
            for y in 0..image.height() {
                for x in 0..image.width() {
                    bytes.extend_from_slice(&image.get_pixel(x, y).to_le_bytes());
                }
            }
            Image::create_from_data(
                i32::try_from(image.width()).ok()?,
                i32::try_from(image.height()).ok()?,
                false,
                ImageFormat::RF,
                &PackedByteArray::from(bytes.as_slice()),
            )
            .map(|image| image.to_variant())
        }
        _ => None,
    }
}

/// What a function holds.
struct FunctionState {
    /// The graph: its nodes, wires, parameters and definitions.
    function: GraphFunction,
    /// The Godot resources set as node parameters, by node and parameter:
    /// what `get_node_param` hands back and `graph_data` saves.
    resources: NodeResources,
    /// The generator whose main function this is, when one has it: it hears
    /// of a node renamed here.
    owner: Option<InstanceId>,
}

/// A function of the voxel graph: typed nodes, wires between their ports, a
/// parameter list per node, and function nodes that call other functions.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelGraphFunction)]
pub struct VoxelGraphFunctionGD {
    base: Base<Resource>,
    /// Behind a lock, so that every method takes a shared reference. Godot
    /// then lets a handler of `node_name_changed` read the function and its
    /// generator while the rename is announced; with the method holding a
    /// mutable reference, each such call fails, and in a build with the script
    /// callbacks each one waits for it forever. No lock is held while Godot
    /// is called back into.
    state: RwLock<FunctionState>,
    /// Upstream's `graph_data`: the whole graph, saved with the scene and
    /// never shown.
    #[export]
    #[var(usage_flags = [STORAGE], get = _get_graph_data, set = _set_graph_data)]
    graph_data: PhantomVar<VarDictionary>,
    /// Upstream's `input_definitions`: `[name, type name, sub_index]` for each
    /// input the function has when another graph calls it.
    #[export]
    #[var(get = _get_input_definitions, set = _set_input_definitions)]
    input_definitions: PhantomVar<VarArray>,
    /// Upstream's `output_definitions`, in the same form.
    #[export]
    #[var(get = _get_output_definitions, set = _set_output_definitions)]
    output_definitions: PhantomVar<VarArray>,
}

#[godot_api]
impl IResource for VoxelGraphFunctionGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            state: RwLock::new(FunctionState {
                function: GraphFunction::new(),
                resources: HashMap::new(),
                owner: None,
            }),
            graph_data: PhantomVar::default(),
            input_definitions: PhantomVar::default(),
            output_definitions: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelGraphFunctionGD {
    // Upstream's node type ids, in its order.
    #[constant]
    const NODE_CONSTANT: i64 = core::NODE_CONSTANT as i64;
    #[constant]
    const NODE_INPUT_X: i64 = core::NODE_INPUT_X as i64;
    #[constant]
    const NODE_INPUT_Y: i64 = core::NODE_INPUT_Y as i64;
    #[constant]
    const NODE_INPUT_Z: i64 = core::NODE_INPUT_Z as i64;
    #[constant]
    const NODE_OUTPUT_SDF: i64 = core::NODE_OUTPUT_SDF as i64;
    #[constant]
    const NODE_ADD: i64 = core::NODE_ADD as i64;
    #[constant]
    const NODE_SUBTRACT: i64 = core::NODE_SUBTRACT as i64;
    #[constant]
    const NODE_MULTIPLY: i64 = core::NODE_MULTIPLY as i64;
    #[constant]
    const NODE_DIVIDE: i64 = core::NODE_DIVIDE as i64;
    #[constant]
    const NODE_SIN: i64 = core::NODE_SIN as i64;
    #[constant]
    const NODE_FLOOR: i64 = core::NODE_FLOOR as i64;
    #[constant]
    const NODE_ABS: i64 = core::NODE_ABS as i64;
    #[constant]
    const NODE_SQRT: i64 = core::NODE_SQRT as i64;
    #[constant]
    const NODE_FRACT: i64 = core::NODE_FRACT as i64;
    #[constant]
    const NODE_STEPIFY: i64 = core::NODE_STEPIFY as i64;
    #[constant]
    const NODE_WRAP: i64 = core::NODE_WRAP as i64;
    #[constant]
    const NODE_MIN: i64 = core::NODE_MIN as i64;
    #[constant]
    const NODE_MAX: i64 = core::NODE_MAX as i64;
    #[constant]
    const NODE_DISTANCE_2D: i64 = core::NODE_DISTANCE_2D as i64;
    #[constant]
    const NODE_DISTANCE_3D: i64 = core::NODE_DISTANCE_3D as i64;
    #[constant]
    const NODE_CLAMP: i64 = core::NODE_CLAMP as i64;
    /// In upstream's enum of node types, which its binding leaves out. Bound
    /// here, so that a script can name every type the generator computes.
    #[constant]
    const NODE_CLAMP_C: i64 = core::NODE_CLAMP_C as i64;
    #[constant]
    const NODE_MIX: i64 = core::NODE_MIX as i64;
    #[constant]
    const NODE_REMAP: i64 = core::NODE_REMAP as i64;
    #[constant]
    const NODE_SMOOTHSTEP: i64 = core::NODE_SMOOTHSTEP as i64;
    #[constant]
    const NODE_CURVE: i64 = core::NODE_CURVE as i64;
    #[constant]
    const NODE_SELECT: i64 = core::NODE_SELECT as i64;
    #[constant]
    const NODE_NOISE_2D: i64 = core::NODE_NOISE_2D as i64;
    #[constant]
    const NODE_NOISE_3D: i64 = core::NODE_NOISE_3D as i64;
    #[constant]
    const NODE_IMAGE_2D: i64 = core::NODE_IMAGE_2D as i64;
    #[constant]
    const NODE_SDF_PLANE: i64 = core::NODE_SDF_PLANE as i64;
    #[constant]
    const NODE_SDF_BOX: i64 = core::NODE_SDF_BOX as i64;
    #[constant]
    const NODE_SDF_SPHERE: i64 = core::NODE_SDF_SPHERE as i64;
    #[constant]
    const NODE_SDF_TORUS: i64 = core::NODE_SDF_TORUS as i64;
    #[constant]
    const NODE_SDF_PREVIEW: i64 = core::NODE_SDF_PREVIEW as i64;
    #[constant]
    const NODE_SDF_SPHERE_HEIGHTMAP: i64 = core::NODE_SDF_SPHERE_HEIGHTMAP as i64;
    #[constant]
    const NODE_SDF_SMOOTH_UNION: i64 = core::NODE_SDF_SMOOTH_UNION as i64;
    #[constant]
    const NODE_SDF_SMOOTH_SUBTRACT: i64 = core::NODE_SDF_SMOOTH_SUBTRACT as i64;
    #[constant]
    const NODE_NORMALIZE_3D: i64 = core::NODE_NORMALIZE_3D as i64;
    #[constant]
    const NODE_FAST_NOISE_2D: i64 = core::NODE_FAST_NOISE_2D as i64;
    #[constant]
    const NODE_FAST_NOISE_3D: i64 = core::NODE_FAST_NOISE_3D as i64;
    #[constant]
    const NODE_FAST_NOISE_GRADIENT_2D: i64 = core::NODE_FAST_NOISE_GRADIENT_2D as i64;
    #[constant]
    const NODE_FAST_NOISE_GRADIENT_3D: i64 = core::NODE_FAST_NOISE_GRADIENT_3D as i64;
    #[constant]
    const NODE_OUTPUT_WEIGHT: i64 = core::NODE_OUTPUT_WEIGHT as i64;
    /// In upstream's enum of node types, which its binding leaves out: the
    /// output that sets the type of each voxel. Bound here, so that a script
    /// can name every type the generator computes.
    #[constant]
    const NODE_OUTPUT_TYPE: i64 = core::NODE_OUTPUT_TYPE as i64;
    #[constant]
    const NODE_OUTPUT_SINGLE_TEXTURE: i64 = core::NODE_OUTPUT_SINGLE_TEXTURE as i64;
    #[constant]
    const NODE_EXPRESSION: i64 = core::NODE_EXPRESSION as i64;
    #[constant]
    const NODE_POWI: i64 = core::NODE_POWI as i64;
    #[constant]
    const NODE_POW: i64 = core::NODE_POW as i64;
    #[constant]
    const NODE_INPUT_SDF: i64 = core::NODE_INPUT_SDF as i64;
    #[constant]
    const NODE_COMMENT: i64 = core::NODE_COMMENT as i64;
    #[constant]
    const NODE_FUNCTION: i64 = core::NODE_FUNCTION as i64;
    #[constant]
    const NODE_CUSTOM_INPUT: i64 = core::NODE_CUSTOM_INPUT as i64;
    #[constant]
    const NODE_CUSTOM_OUTPUT: i64 = core::NODE_CUSTOM_OUTPUT as i64;
    #[constant]
    const NODE_RELAY: i64 = core::NODE_RELAY as i64;
    #[constant]
    const NODE_SPOTS_2D: i64 = core::NODE_SPOTS_2D as i64;
    #[constant]
    const NODE_SPOTS_3D: i64 = core::NODE_SPOTS_3D as i64;
    #[constant]
    const NODE_FAST_NOISE_2_2D: i64 = core::NODE_FAST_NOISE_2_2D as i64;
    #[constant]
    const NODE_FAST_NOISE_2_3D: i64 = core::NODE_FAST_NOISE_2_3D as i64;
    #[constant]
    const NODE_TYPE_COUNT: i64 = core::NODE_TYPE_COUNT as i64;

    /// A node was renamed: its id.
    #[signal]
    fn node_name_changed(node_id: i64);

    /// The function was compiled, well or not.
    #[signal]
    fn compiled();

    /// Remove every node and wire. The input and output definitions stay.
    #[func]
    fn clear(&self) {
        self.clear_graph();
    }

    /// Add a node of the type `type_id` at `position`, with the id `id` or,
    /// when that is 0, the next free one. Answers the node's id, or 0.
    #[func]
    fn create_node(&self, type_id: i64, position: Vector2, id: i64) -> i64 {
        let (Ok(type_id), Ok(id)) = (u32::try_from(type_id), u32::try_from(id)) else {
            godot_error!(
                "VoxelGraphFunction.create_node: the type id and the id must not be negative"
            );
            return 0;
        };
        let created = self
            .write()
            .function
            .create_node(type_id, [position.x, position.y], id);
        match created {
            Ok(id) => {
                self.give_default_resources(id);
                self.notify_changed();
                i64::from(id)
            }
            Err(error) => {
                report("create_node", &error);
                0
            }
        }
    }

    /// Add a node that calls `function`. Refused for a function that calls
    /// this one back, at any depth. Answers the node's id, or 0.
    #[func]
    fn create_function_node(
        &self,
        function: Option<Gd<VoxelGraphFunctionGD>>,
        position: Vector2,
        id: i64,
    ) -> i64 {
        let Some(function) = function else {
            godot_error!("VoxelGraphFunction.create_function_node: Cannot add null function");
            return 0;
        };
        let Ok(id) = u32::try_from(id) else {
            godot_error!("VoxelGraphFunction.create_function_node: the id must not be negative");
            return 0;
        };
        let handle = handle_of(&function);
        // The functions the call may come back through are read with no lock
        // held: none is held while another function's is taken.
        let prepared = {
            let function = self.read().function.clone();
            let resolver = FunctionsById::with_edited(&function, self.handle());
            function.prepare_function_node(Some(self.handle()), handle, &resolver)
        };
        let created = match prepared {
            Ok(function) => self.write().function.add_function_node(
                function,
                handle,
                [position.x, position.y],
                id,
            ),
            Err(error) => {
                report("create_function_node", &error);
                return 0;
            }
        };
        match created {
            Ok(id) => {
                self.write()
                    .resources
                    .insert((id, 0), function.to_variant());
                self.notify_changed();
                i64::from(id)
            }
            Err(error) => {
                report("create_function_node", &error);
                0
            }
        }
    }

    /// Remove a node, with every wire that reached it or left it.
    #[func]
    fn remove_node(&self, node_id: i64) {
        let Ok(node_id) = u32::try_from(node_id) else {
            missing_node("remove_node", node_id);
            return;
        };
        let removed = self.write().function.remove_node(node_id);
        match removed {
            Ok(()) => {
                self.write().resources.retain(|(id, _), _| *id != node_id);
                self.notify_changed();
            }
            Err(error) => report("remove_node", &error),
        }
    }

    /// Whether a wire can go from one node's output to another node's input.
    #[func]
    fn can_connect(
        &self,
        src_node_id: i64,
        src_port_index: i64,
        dst_node_id: i64,
        dst_port_index: i64,
    ) -> bool {
        let (Ok(src_node_id), Ok(src_port_index), Ok(dst_node_id), Ok(dst_port_index)) = (
            u32::try_from(src_node_id),
            u32::try_from(src_port_index),
            u32::try_from(dst_node_id),
            u32::try_from(dst_port_index),
        ) else {
            return false;
        };
        self.refresh_function_node(src_node_id);
        self.refresh_function_node(dst_node_id);
        self.read()
            .function
            .can_connect(src_node_id, src_port_index, dst_node_id, dst_port_index)
    }

    /// Wire one node's output to another node's input.
    #[func]
    fn add_connection(
        &self,
        src_node_id: i64,
        src_port_index: i64,
        dst_node_id: i64,
        dst_port_index: i64,
    ) {
        if self
            .wire(
                "add_connection",
                src_node_id,
                src_port_index,
                dst_node_id,
                dst_port_index,
            )
            .is_err()
        {
            return;
        }
        self.notify_changed();
    }

    /// Remove the wire from one node's output to another node's input.
    #[func]
    fn remove_connection(
        &self,
        src_node_id: i64,
        src_port_index: i64,
        dst_node_id: i64,
        dst_port_index: i64,
    ) {
        let (src_node_id, dst_node_id) = (
            wire_part("remove_connection", "source node", src_node_id),
            wire_part("remove_connection", "destination node", dst_node_id),
        );
        self.refresh_function_node(src_node_id);
        self.refresh_function_node(dst_node_id);
        let removed = self.write().function.remove_connection(
            src_node_id,
            wire_part("remove_connection", "source port", src_port_index),
            dst_node_id,
            wire_part("remove_connection", "destination port", dst_port_index),
        );
        if let Err(error) = removed {
            report("remove_connection", &error);
            return;
        }
        self.notify_changed();
    }

    /// The wires, each `{src_node_id, src_port_index, dst_node_id, dst_port_index}`.
    #[func]
    fn get_connections(&self) -> VarArray {
        let state = self.read();
        VarArray::from_iter(state.function.connections().iter().map(|wire| {
            let mut entry = VarDictionary::new();
            set_field(&mut entry, "src_node_id", i64::from(wire.src_node));
            set_field(&mut entry, "src_port_index", i64::from(wire.src_port));
            set_field(&mut entry, "dst_node_id", i64::from(wire.dst_node));
            set_field(&mut entry, "dst_port_index", i64::from(wire.dst_port));
            entry.to_variant()
        }))
    }

    /// The ids of every node.
    #[func]
    fn get_node_ids(&self) -> PackedInt32Array {
        let state = self.read();
        let ids: Vec<i32> = state
            .function
            .nodes()
            .iter()
            .map(|node| node.id as i32)
            .collect();
        PackedInt32Array::from(ids.as_slice())
    }

    /// The node with this name, or 0 when none has it.
    #[func]
    fn find_node_by_name(&self, name: StringName) -> i64 {
        i64::from(self.read().function.find_node_by_name(&name.to_string()))
    }

    /// The type of a node, or `NODE_TYPE_COUNT` when there is no such node.
    #[func]
    fn get_node_type_id(&self, node_id: i64) -> i64 {
        let state = self.read();
        match self.node(&state, "get_node_type_id", node_id) {
            Some(node) => i64::from(node.type_id),
            None => core::NODE_TYPE_COUNT as i64,
        }
    }

    /// A parameter of a node: a number, a text, or the resource it holds.
    #[func]
    fn get_node_param(&self, node_id: i64, param_index: i64) -> Variant {
        let state = self.read();
        let Some(node) = self.node(&state, "get_node_param", node_id) else {
            return Variant::nil();
        };
        let Ok(index) = usize::try_from(param_index) else {
            godot_error!(
                "VoxelGraphFunction.get_node_param: the node has no parameter {param_index}"
            );
            return Variant::nil();
        };
        if index >= node.params.len() {
            godot_error!(
                "VoxelGraphFunction.get_node_param: the node has no parameter {param_index}"
            );
            return Variant::nil();
        }
        self.param_variant(&state, node, index)
    }

    /// Set a parameter of a node.
    #[func]
    fn set_node_param(&self, node_id: i64, param_index: i64, value: Variant) {
        if self
            .set_param("set_node_param", node_id, param_index, value)
            .is_err()
        {
            return;
        }
        self.notify_changed();
    }

    /// Set a parameter of a node, by the parameter's name.
    #[func]
    fn set_node_param_by_name(&self, node_id: i64, param_name: GString, value: Variant) {
        let Some(index) =
            self.param_index("set_node_param_by_name", node_id, &param_name.to_string())
        else {
            return;
        };
        if self
            .set_param("set_node_param_by_name", node_id, index as i64, value)
            .is_err()
        {
            return;
        }
        self.notify_changed();
    }

    /// Set a parameter of a node to nothing.
    #[func]
    fn set_node_param_null(&self, node_id: i64, param_index: i64) {
        self.set_node_param(node_id, param_index, Variant::nil());
    }

    /// The value one of a node's inputs takes when nothing is connected to it.
    #[func]
    fn get_node_default_input(&self, node_id: i64, input_index: i64) -> Variant {
        let Some(id) = self.node_id("get_node_default_input", node_id) else {
            return Variant::nil();
        };
        self.refresh_function_node(id);
        let state = self.read();
        let Some(node) = state.function.node(id) else {
            return Variant::nil();
        };
        let Ok(index) = usize::try_from(input_index) else {
            godot_error!(
                "VoxelGraphFunction.get_node_default_input: the node has no input {input_index}"
            );
            return Variant::nil();
        };
        match node.default_inputs.get(index) {
            Some(value) => value.to_variant(),
            None => {
                godot_error!("VoxelGraphFunction.get_node_default_input: the node has no input {input_index}");
                Variant::nil()
            }
        }
    }

    /// Set the value one of a node's inputs takes when nothing is connected
    /// to it.
    #[func]
    fn set_node_default_input(&self, node_id: i64, input_index: i64, value: Variant) {
        let value = number_or_default(value);
        let (Ok(id), Ok(index)) = (u32::try_from(node_id), usize::try_from(input_index)) else {
            missing_node("set_node_default_input", node_id);
            return;
        };
        self.refresh_function_node(id);
        if self
            .write()
            .function
            .set_node_default_input(id, index, value)
            .is_err()
        {
            missing_node("set_node_default_input", node_id);
            return;
        }
        self.notify_changed();
    }

    /// The same, by the input's name.
    #[func]
    fn set_node_default_input_by_name(&self, node_id: i64, input_name: GString, value: Variant) {
        let value = number_or_default(value);
        let Ok(node_id) = u32::try_from(node_id) else {
            missing_node("set_node_default_input_by_name", node_id);
            return;
        };
        self.refresh_function_node(node_id);
        let set = self.write().function.set_node_default_input_by_name(
            node_id,
            &input_name.to_string(),
            value,
        );
        match set {
            Ok(()) => self.notify_changed(),
            Err(error) => report("set_node_default_input_by_name", &error),
        }
    }

    /// Whether an unconnected input of a node with an auto-connect hint takes
    /// the coordinate it names.
    #[func]
    fn get_node_default_inputs_autoconnect(&self, node_id: i64) -> bool {
        let state = self.read();
        match self.node(&state, "get_node_default_inputs_autoconnect", node_id) {
            Some(node) => node.autoconnect,
            None => false,
        }
    }

    /// Set whether an unconnected input of a node with an auto-connect hint
    /// takes the coordinate it names.
    #[func]
    fn set_node_default_inputs_autoconnect(&self, node_id: i64, enabled: bool) {
        let Ok(node_id) = u32::try_from(node_id) else {
            missing_node("set_node_default_inputs_autoconnect", node_id);
            return;
        };
        let set = self
            .write()
            .function
            .set_node_default_inputs_autoconnect(node_id, enabled);
        match set {
            Ok(()) => self.notify_changed(),
            Err(error) => report("set_node_default_inputs_autoconnect", &error),
        }
    }

    /// The index of the input of a node with this name, or -1. A function
    /// node's inputs are named as the function it calls names them, and are
    /// brought in line with it first.
    #[func]
    fn get_node_input_index(&self, node_id: i64, input_name: GString) -> i64 {
        let Some(node_id) = self.node_id("get_node_input_index", node_id) else {
            return -1;
        };
        self.refresh_function_node(node_id);
        index_or_none(
            self.read()
                .function
                .input_index(node_id, &input_name.to_string()),
        )
    }

    /// The index of the output of a node with this name, or -1.
    #[func]
    fn get_node_output_index(&self, node_id: i64, output_name: GString) -> i64 {
        let Some(node_id) = self.node_id("get_node_output_index", node_id) else {
            return -1;
        };
        self.refresh_function_node(node_id);
        index_or_none(
            self.read()
                .function
                .output_index(node_id, &output_name.to_string()),
        )
    }

    /// Where a node sits in the editor.
    #[func]
    fn get_node_gui_position(&self, node_id: i64) -> Vector2 {
        let state = self.read();
        match self.node(&state, "get_node_gui_position", node_id) {
            Some(node) => Vector2::new(node.gui_position[0], node.gui_position[1]),
            None => Vector2::ZERO,
        }
    }

    #[func]
    fn set_node_gui_position(&self, node_id: i64, position: Vector2) {
        let Ok(node_id) = u32::try_from(node_id) else {
            missing_node("set_node_gui_position", node_id);
            return;
        };
        let moved = self
            .write()
            .function
            .set_node_gui_position(node_id, [position.x, position.y]);
        match moved {
            Ok(()) => self.notify_changed(),
            Err(error) => report("set_node_gui_position", &error),
        }
    }

    /// How large a node is drawn in the editor.
    #[func]
    fn get_node_gui_size(&self, node_id: i64) -> Vector2 {
        let state = self.read();
        match self.node(&state, "get_node_gui_size", node_id) {
            Some(node) => Vector2::new(node.gui_size[0], node.gui_size[1]),
            None => Vector2::ZERO,
        }
    }

    #[func]
    fn set_node_gui_size(&self, node_id: i64, size: Vector2) {
        let Ok(node_id) = u32::try_from(node_id) else {
            missing_node("set_node_gui_size", node_id);
            return;
        };
        let resized = self
            .write()
            .function
            .set_node_gui_size(node_id, [size.x, size.y]);
        match resized {
            Ok(()) => self.notify_changed(),
            Err(error) => report("set_node_gui_size", &error),
        }
    }

    /// The name of a node.
    #[func]
    fn get_node_name(&self, node_id: i64) -> StringName {
        let state = self.read();
        match self.node(&state, "get_node_name", node_id) {
            Some(node) => StringName::from(node.name.as_str()),
            None => StringName::from(""),
        }
    }

    /// Name a node. A custom input or output is known by its name.
    #[func]
    fn set_node_name(&self, node_id: i64, name: StringName) {
        let Ok(node_id) = u32::try_from(node_id) else {
            missing_node("set_node_name", node_id);
            return;
        };
        let renamed = {
            let mut state = self.write();
            match state.function.set_node_name(node_id, name.to_string()) {
                Ok(renamed) => (renamed, state.owner),
                Err(error) => {
                    report("set_node_name", &error);
                    return;
                }
            }
        };
        self.notify_changed();
        // Said with no lock held: a handler may read this function, and the
        // generator it is the main function of.
        if !renamed.0 {
            return;
        }
        self.to_gd()
            .signals()
            .node_name_changed()
            .emit(i64::from(node_id));
        if let Some(owner) = renamed.1 {
            if let Ok(owner) =
                Gd::<crate::voxel_buffer::VoxelGeneratorGraphGD>::try_from_instance_id(owner)
            {
                owner.bind().emit_node_name_changed(i64::from(node_id));
            }
        }
    }

    /// Name the inputs of an expression node. Each name must be an identifier,
    /// no two the same, and nothing may be connected to the node.
    #[func]
    fn set_expression_node_inputs(&self, node_id: i64, names: PackedStringArray) {
        let Ok(node_id) = u32::try_from(node_id) else {
            missing_node("set_expression_node_inputs", node_id);
            return;
        };
        let names: Vec<String> = names
            .as_slice()
            .iter()
            .map(|name| name.to_string())
            .collect();
        let set = self
            .write()
            .function
            .set_expression_node_inputs(node_id, names);
        match set {
            Ok(()) => self.notify_changed(),
            Err(error) => report("set_expression_node_inputs", &error),
        }
    }

    /// How many node types there are: one past the last type id.
    #[func]
    fn get_node_type_count(&self) -> i64 {
        core::NODE_TYPE_COUNT as i64
    }

    /// What a node type is: `{name, inputs: [{name}], outputs: [{name}],
    /// params: [{name, type, class_name, default_value}]}`.
    #[func]
    fn get_node_type_info(&self, type_id: i64) -> VarDictionary {
        let Ok(type_id) = u32::try_from(type_id) else {
            godot_error!("VoxelGraphFunction.get_node_type_info: {type_id} is not a node type");
            return VarDictionary::new();
        };
        let Some(spec) = core::node_type(type_id) else {
            godot_error!("VoxelGraphFunction.get_node_type_info: {type_id} is not a node type");
            return VarDictionary::new();
        };
        let mut info = VarDictionary::new();
        set_field(&mut info, "name", spec.name.to_godot());
        set_field(
            &mut info,
            "inputs",
            VarArray::from_iter(spec.inputs.iter().map(|port| {
                let mut entry = VarDictionary::new();
                set_field(&mut entry, "name", port.name.to_godot());
                entry.to_variant()
            })),
        );
        set_field(
            &mut info,
            "outputs",
            VarArray::from_iter(spec.outputs.iter().map(|name| {
                let mut entry = VarDictionary::new();
                set_field(&mut entry, "name", name.to_godot());
                entry.to_variant()
            })),
        );
        set_field(
            &mut info,
            "params",
            VarArray::from_iter(spec.params.iter().map(|param| {
                let mut entry = VarDictionary::new();
                set_field(&mut entry, "name", param.name.to_godot());
                set_field(&mut entry, "type", param_type_id(param.ty));
                set_field(
                    &mut entry,
                    "class_name",
                    param_class_name(param.ty).to_godot(),
                );
                set_field(&mut entry, "default_value", param_default(param));
                entry.to_variant()
            })),
        );
        info
    }

    /// Copy every node of `graph` into this function, with its wires, moved
    /// by `gui_offset`. `node_ids` gives the ids the copies take, one per
    /// node; empty, they take the next free ids.
    #[func]
    fn paste_graph_with_pre_generated_ids(
        &self,
        graph: Gd<VoxelGraphFunctionGD>,
        node_ids: PackedInt32Array,
        gui_offset: Vector2,
    ) {
        // Read the source whole, before this function is locked: the source
        // may be this function.
        let (source_function, source_resources) = {
            let source = graph.bind();
            let state = source.read();
            (state.function.clone(), state.resources.clone())
        };
        let ids: Vec<u32> = node_ids.as_slice().iter().map(|&id| id as u32).collect();
        let first_free = {
            let mut state = self.write();
            let first_free = state.function.next_node_id();
            let pasted = state.function.paste_graph_with_pre_generated_ids(
                &source_function,
                &ids,
                [gui_offset.x, gui_offset.y],
            );
            match pasted {
                Ok(()) => first_free,
                Err(error) => {
                    report("paste_graph_with_pre_generated_ids", &error);
                    return;
                }
            }
        };
        // The copies' resources go along: a curve, a noise, an image, or the
        // function a node calls.
        {
            let mut state = self.write();
            let mut generated = first_free;
            for (index, node) in source_function.nodes().iter().enumerate() {
                let copy = match ids.get(index) {
                    Some(&id) => id,
                    None => {
                        let id = generated;
                        generated += 1;
                        id
                    }
                };
                for param_index in 0..node.params.len() {
                    if let Some(value) = source_resources.get(&(node.id, param_index)) {
                        state.resources.insert((copy, param_index), value.clone());
                    }
                }
            }
        }
        self.notify_changed();
    }

    /// Lower this function to what the runtime evaluates and sample its SDF
    /// output at `(x, y, z)`. `NaN` when it does not lower or outputs nothing.
    /// Emits `compiled`.
    #[func]
    fn compile_and_sample(&self, x: f32, y: f32, z: f32) -> f32 {
        self.to_gd().signals().compiled().emit();
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            godot_error!("VoxelGraphFunction.compile_and_sample: coordinates must be finite");
            return f32::NAN;
        }
        self.lowered(false)
            .and_then(|graph| {
                sample_sdf(&graph, x, y, z).ok_or_else(|| {
                    core::FunctionError::new(None, "The function has no SDF output".to_owned())
                })
            })
            .unwrap_or_else(|error| {
                report("compile_and_sample", &error);
                f32::NAN
            })
    }

    // -----------------------------------------------------------------
    // Properties
    // -----------------------------------------------------------------

    /// The whole graph, as upstream saves it.
    #[func]
    fn _get_graph_data(&self) -> VarDictionary {
        self.graph_data()
    }

    /// Replace the graph with the one `data` holds. When the data cannot be
    /// read, what it had of the graph is left out and the function ends empty.
    #[func]
    fn _set_graph_data(&self, data: VarDictionary) {
        self.load_graph_data_or_clear(&data);
    }

    /// `[name, type name, sub_index]` for each input the function has when
    /// another graph calls it.
    #[func]
    fn _get_input_definitions(&self) -> VarArray {
        io_definitions(self.read().function.input_definitions())
    }

    #[func]
    fn _set_input_definitions(&self, data: VarArray) {
        match parse_io_definitions(&data) {
            Ok(ports) => {
                let error = self.write().function.set_input_definitions(ports).err();
                self.notify_changed();
                if let Some(error) = error {
                    report("_set_input_definitions", &error);
                }
            }
            Err(error) => godot_error!("VoxelGraphFunction._set_input_definitions: {error}"),
        }
    }

    #[func]
    fn _get_output_definitions(&self) -> VarArray {
        io_definitions(self.read().function.output_definitions())
    }

    #[func]
    fn _set_output_definitions(&self, data: VarArray) {
        match parse_io_definitions(&data) {
            Ok(ports) => {
                let error = self.write().function.set_output_definitions(ports).err();
                self.notify_changed();
                if let Some(error) = error {
                    report("_set_output_definitions", &error);
                }
            }
            Err(error) => godot_error!("VoxelGraphFunction._set_output_definitions: {error}"),
        }
    }
}

impl VoxelGraphFunctionGD {
    /// The function's state, for reading or for writing. A thread that
    /// panicked with the lock held is no reason to lock the graph for good.
    fn read(&self) -> RwLockReadGuard<'_, FunctionState> {
        self.state.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, FunctionState> {
        self.state.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Say the resource changed. Sent through the handle, like the signals:
    /// `emit_changed` needs a mutable reference to the function, which no
    /// method here has.
    fn notify_changed(&self) {
        let mut resource = self.to_gd().upcast::<Resource>();
        resource.emit_signal("changed", &[]);
    }

    /// Remove every node and wire.
    pub(crate) fn clear_graph(&self) {
        {
            let mut state = self.write();
            state.function.clear();
            state.resources.clear();
        }
        self.notify_changed();
    }

    fn handle(&self) -> u64 {
        self.base().instance_id().to_i64() as u64
    }

    /// Note the generator this is the main function of, which then hears of
    /// a node renamed here.
    pub(crate) fn set_owner(&self, owner: &Gd<crate::voxel_buffer::VoxelGeneratorGraphGD>) {
        self.write().owner = Some(owner.instance_id());
    }

    pub(crate) fn node_count(&self) -> usize {
        self.read().function.node_count()
    }

    /// Add one node of the port's first model of the graph, as
    /// `VoxelGeneratorGraph.add_node` builds it. Answers the index the node
    /// has in that model.
    pub(crate) fn push_legacy(&self, kind: &NodeKind) -> Result<u32, String> {
        let index = self.write().function.push_legacy(kind);
        if index.is_ok() {
            self.notify_changed();
        }
        index
    }

    /// Make this function hold `function` instead of its graph.
    pub(crate) fn replace_with(&self, function: GraphFunction) {
        let mut state = self.write();
        state.function = function;
        state.resources.clear();
        drop(state);
        self.notify_changed();
    }

    /// Read upstream's `graph_data`; when it cannot be read, the function
    /// ends empty, as upstream's does.
    pub(crate) fn load_graph_data_or_clear(&self, data: &VarDictionary) {
        if !self.load_graph_data(data) {
            let mut state = self.write();
            state.function.clear();
            state.resources.clear();
        }
        self.notify_changed();
    }

    /// Give every node the resources its type starts with, where the core
    /// holds none: a curve, a noise.
    pub(crate) fn give_default_resources(&self, node_id: u32) {
        let missing: Vec<ParamType> = {
            let state = self.read();
            let Some(node) = state.function.node(node_id) else {
                return;
            };
            let Some(spec) = core::node_type(node.type_id) else {
                return;
            };
            spec.params
                .iter()
                .enumerate()
                .filter(|(index, param)| {
                    param.default == core::ParamDefault::Instance
                        && node.params.get(*index) == Some(&ParamValue::Nil)
                })
                .map(|(_, param)| param.ty)
                .collect()
        };
        for ty in missing {
            match ty {
                // Upstream's gradient node takes its own resource.
                ParamType::Resource {
                    class: "ZN_FastNoiseLiteGradient",
                } => {
                    let resource =
                        crate::resources3::FastNoiseLiteGradientGD::new_gd().to_variant();
                    let value = resource.try_to::<Gd<Resource>>().ok().and_then(|resource| {
                        crate::generators::warp_config_from_resource(&resource)
                    });
                    if let Some(value) = value {
                        self.set_resource(node_id, 0, ParamValue::Warp(Arc::new(value)), resource);
                    }
                }
                ParamType::Resource {
                    class: "FastNoise2",
                } => {
                    let resource = crate::resources3::FastNoise2GD::new_gd().to_variant();
                    let value = resource.try_to::<Gd<Resource>>().ok().and_then(|resource| {
                        crate::generators::noise_config_from_resource(&resource)
                    });
                    if let Some(value) = value {
                        self.set_resource(node_id, 0, ParamValue::Noise(Arc::new(value)), resource);
                    }
                }
                ParamType::Resource { class: "Curve" } => {
                    let (value, resource) = linear_curve();
                    self.set_resource(node_id, 0, value, resource);
                }
                ParamType::Resource { class } => {
                    let resource: Variant = if class == "FastNoise2" {
                        crate::resources3::FastNoise2GD::new_gd().to_variant()
                    } else if class == "ZN_FastNoiseLite" {
                        crate::resources3::FastNoiseLiteGD::new_gd().to_variant()
                    } else {
                        godot::classes::FastNoiseLite::new_gd().to_variant()
                    };
                    let value = resource.try_to::<Gd<Resource>>().ok().and_then(|resource| {
                        crate::generators::noise_config_from_resource(&resource)
                    });
                    if let Some(value) = value {
                        self.set_resource(node_id, 0, ParamValue::Noise(Arc::new(value)), resource);
                    }
                }
                _ => {}
            }
        }
    }

    fn set_resource(&self, node_id: u32, index: usize, value: ParamValue, resource: Variant) {
        let mut state = self.write();
        if let Some(param) = state
            .function
            .node_mut(node_id)
            .and_then(|node| node.params.get_mut(index))
        {
            *param = value;
            state.resources.insert((node_id, index), resource);
        }
    }

    /// The graph as the runtime evaluates it: what feeds its SDF outputs, or
    /// with `eager` every node that can be lowered.
    pub(crate) fn lowered(&self, eager: bool) -> Result<Arc<Graph>, core::FunctionError> {
        let mut function = self.read().function.clone();
        // No lock is held from here on: the functions this one calls are read
        // through their resources, and may in turn call this one.
        let resolver = FunctionsById::with_edited(&function, self.handle());
        function.update_function_nodes(&resolver);
        let graph = if eager {
            core::lower_everything(&function, &resolver)?
        } else {
            core::lower(&function, &resolver)?
        };
        Ok(Arc::new(graph))
    }

    /// Bring a function node's ports in line with the function it calls. A
    /// node that is not there, or not a call, is left alone.
    fn refresh_function_node(&self, node_id: u32) {
        // The functions the calls name are read first: the lock of this
        // function is then held alone.
        let frozen = {
            let state = self.read();
            FunctionsById::frozen(functions_called_by(&state.function))
        };
        let mut state = self.write();
        if state
            .function
            .node(node_id)
            .is_some_and(|node| node.type_id == core::NODE_FUNCTION)
        {
            state.function.update_function_nodes(&frozen);
        }
    }

    /// The node an id names, or none: with an error saying so.
    fn node<'a>(
        &self,
        state: &'a FunctionState,
        method: &str,
        node_id: i64,
    ) -> Option<&'a FunctionNode> {
        let node = u32::try_from(node_id)
            .ok()
            .and_then(|id| state.function.node(id));
        if node.is_none() {
            missing_node(method, node_id);
        }
        node
    }

    fn node_id(&self, method: &str, node_id: i64) -> Option<u32> {
        self.node(&self.read(), method, node_id).map(|node| node.id)
    }

    fn param_index(&self, method: &str, node_id: i64, name: &str) -> Option<usize> {
        let state = self.read();
        let node_id = self.node(&state, method, node_id)?.id;
        let index = state.function.param_index(node_id, name);
        if index.is_none() {
            godot_error!("VoxelGraphFunction.{method}: the node has no parameter named '{name}'");
        }
        index
    }

    fn wire(
        &self,
        method: &str,
        src_node_id: i64,
        src_port_index: i64,
        dst_node_id: i64,
        dst_port_index: i64,
    ) -> Result<(), core::FunctionError> {
        let wire = (
            wire_part(method, "source node", src_node_id),
            wire_part(method, "source port", src_port_index),
            wire_part(method, "destination node", dst_node_id),
            wire_part(method, "destination port", dst_port_index),
        );
        self.refresh_function_node(wire.0);
        self.refresh_function_node(wire.2);
        let result = self
            .write()
            .function
            .add_connection(wire.0, wire.1, wire.2, wire.3);
        if let Err(error) = &result {
            report(method, error);
        }
        result
    }

    fn set_param(
        &self,
        method: &str,
        node_id: i64,
        param_index: i64,
        value: Variant,
    ) -> Result<(), ()> {
        let (node_id, type_id) = {
            let state = self.read();
            let node = self.node(&state, method, node_id).ok_or(())?;
            (node.id, node.type_id)
        };
        let index = usize::try_from(param_index).map_err(|_| {
            godot_error!("VoxelGraphFunction.{method}: the node has no parameter {param_index}")
        })?;
        let param = core::node_type(type_id)
            .and_then(|spec| spec.params.get(index))
            .ok_or_else(|| {
                godot_error!("VoxelGraphFunction.{method}: the node has no parameter {param_index}")
            })?;
        let (core_value, resource) = param_from_variant(param, &value)
            .map_err(|error| godot_error!("VoxelGraphFunction.{method}: {error}"))?;
        let is_object = matches!(value.get_type(), VariantType::OBJECT);
        // The function a node will call is read before the lock is taken: no
        // lock of this function is held while another's is. Anything else
        // resolves nothing, and the core refuses a call set to no function.
        let called = if type_id == core::NODE_FUNCTION && index == 0 {
            match core_value {
                ParamValue::Function(handle) => {
                    let resolver = FunctionsById::with_edited(&self.read().function, self.handle());
                    core::resolve_function(handle, &resolver).map(|function| (function, handle))
                }
                _ => None,
            }
        } else {
            None
        };
        let set = {
            let mut state = self.write();
            match &called {
                Some((function, handle)) => {
                    state
                        .function
                        .set_node_function(node_id, function.clone(), *handle)
                }
                None => {
                    state
                        .function
                        .set_node_param(node_id, index, core_value, &core::NoFunctions)
                }
            }
        };
        set.map_err(|error| report(method, &error))?;
        match resource {
            Some(resource) => {
                self.write().resources.insert((node_id, index), resource);
            }
            // Set to nothing, or to a resource of another class.
            None if is_object => {
                self.write().resources.remove(&(node_id, index));
            }
            None => {}
        }
        Ok(())
    }

    /// A parameter as Godot has it: the resource a script set, else one made
    /// from what the core keeps.
    fn param_variant(&self, state: &FunctionState, node: &FunctionNode, index: usize) -> Variant {
        let param = &node.params[index];
        match param {
            ParamValue::Nil => Variant::nil(),
            ParamValue::Float(value) => value.to_variant(),
            ParamValue::Int(value) => value.to_variant(),
            ParamValue::Text(value) => value.to_godot().to_variant(),
            resource @ (ParamValue::Curve(_)
            | ParamValue::Noise(_)
            | ParamValue::Warp(_)
            | ParamValue::Image(_)
            | ParamValue::Function(_)) => state
                .resources
                .get(&(node.id, index))
                .cloned()
                .or_else(|| resource_from_core(resource))
                .unwrap_or_else(|| {
                    report(
                        "get_node_param",
                        &core::FunctionError::new(
                            Some(node.id),
                            "The resource of the parameter is gone",
                        ),
                    );
                    Variant::nil()
                }),
        }
    }

    /// Upstream's `graph_data`.
    pub(crate) fn graph_data(&self) -> VarDictionary {
        let state = self.read();
        let mut data = VarDictionary::new();
        set_field(&mut data, "version", 2_i64);
        let mut nodes = VarDictionary::new();
        for node in state.function.nodes() {
            let Some(spec) = core::node_type(node.type_id) else {
                continue;
            };
            let mut entry = VarDictionary::new();
            set_field(&mut entry, "type", spec.name.to_godot());
            set_field(
                &mut entry,
                "gui_position",
                Vector2::new(node.gui_position[0], node.gui_position[1]),
            );
            if node.gui_size != [0.0, 0.0] {
                set_field(
                    &mut entry,
                    "gui_size",
                    Vector2::new(node.gui_size[0], node.gui_size[1]),
                );
            }
            if !node.name.is_empty() {
                set_field(&mut entry, "name", node.name.to_godot());
            }
            for index in 0..spec.params.len() {
                set_field(
                    &mut entry,
                    spec.params[index].name,
                    self.param_variant(&state, node, index),
                );
            }
            set_field(&mut entry, "auto_connect", node.autoconnect);
            // A function node's inputs have no type to name them: all of them
            // go in. Any other node's only when nothing is connected.
            let all_inputs = node.type_id == core::NODE_FUNCTION;
            for index in 0..core::node_input_count(node) {
                let (Some(name), Some(default)) = (
                    core::node_input_name(node, index),
                    node.default_inputs.get(index),
                ) else {
                    continue;
                };
                if !all_inputs
                    && state
                        .function
                        .connection_to(node.id, index as u32)
                        .is_some()
                {
                    continue;
                }
                set_field(&mut entry, name, *default);
            }
            if node.type_id == core::NODE_EXPRESSION {
                let mut dynamic = VarArray::new();
                for (index, name) in node.input_names.iter().enumerate() {
                    let mut pair = VarArray::new();
                    pair.push(&name.to_godot().to_variant());
                    pair.push(&node.default_inputs[index].to_variant());
                    dynamic.push(&pair.to_variant());
                }
                if !dynamic.is_empty() {
                    set_field(&mut entry, "dynamic_inputs", dynamic);
                }
            }
            set_field(&mut nodes, &node.id.to_string(), entry);
        }
        set_field(&mut data, "nodes", nodes);
        let mut connections = VarArray::new();
        for wire in state.function.connections() {
            let mut quad = VarArray::new();
            for value in [wire.src_node, wire.src_port, wire.dst_node, wire.dst_port] {
                quad.push(&i64::from(value).to_variant());
            }
            connections.push(&quad.to_variant());
        }
        set_field(&mut data, "connections", connections);
        data
    }

    /// Read a graph from upstream's `graph_data`. Builds it all before
    /// touching what the function has: when the data cannot be read, nothing
    /// of it is kept.
    pub(crate) fn load_graph_data(&self, data: &VarDictionary) -> bool {
        let resolver = FunctionsById::with_edited(&self.read().function, self.handle());
        match parse_graph_data(data, &resolver) {
            Ok((function, resources)) => {
                let mut state = self.write();
                state.function = function;
                state.resources = resources;
                true
            }
            Err(error) => {
                godot_error!("VoxelGraphFunction.graph_data: {error}");
                false
            }
        }
    }
}

fn index_or_none(index: Option<usize>) -> i64 {
    index
        .and_then(|index| i64::try_from(index).ok())
        .unwrap_or(-1)
}

fn wire_part(method: &str, what: &str, value: i64) -> u32 {
    u32::try_from(value).unwrap_or_else(|_| {
        godot_error!("VoxelGraphFunction.{method}: the {what} index must not be negative");
        u32::MAX
    })
}

/// A default input as a number: a float or an int. Anything else is 0.
fn number_or_default(value: Variant) -> f32 {
    value
        .try_to::<f32>()
        .or_else(|_| value.try_to::<i64>().map(|value| value as f32))
        .unwrap_or(0.0)
}

fn param_type_id(ty: ParamType) -> i64 {
    match ty {
        ParamType::Float => i64::from(VariantType::FLOAT.ord()),
        ParamType::Int => i64::from(VariantType::INT.ord()),
        ParamType::Text => i64::from(VariantType::STRING.ord()),
        ParamType::Resource { .. } => i64::from(VariantType::OBJECT.ord()),
    }
}

fn param_class_name(ty: ParamType) -> &'static str {
    match ty {
        ParamType::Resource { class } => class,
        _ => "",
    }
}

/// A parameter's default as `get_node_type_info` reports it: a number, a
/// text, or nothing for a resource.
fn param_default(param: &ParamSpec) -> Variant {
    match param.default {
        core::ParamDefault::Float(value) => value.to_variant(),
        core::ParamDefault::Int(value) => value.to_variant(),
        core::ParamDefault::Text(value) => value.to_godot().to_variant(),
        core::ParamDefault::Nil | core::ParamDefault::Instance => Variant::nil(),
    }
}

/// Upstream's default curve: a straight line from (0, 0) to (1, 1).
fn linear_curve() -> (ParamValue, Variant) {
    let mut resource = Curve::new_gd();
    resource.add_point(Vector2::new(0.0, 0.0));
    resource.add_point(Vector2::new(1.0, 1.0));
    resource.set_point_right_mode(0, godot::classes::curve::TangentMode::LINEAR);
    resource.set_point_left_mode(1, godot::classes::curve::TangentMode::LINEAR);
    let value = crate::generators::core_curve_from_resource(&resource.clone().upcast())
        .map(Arc::new)
        .map(ParamValue::Curve)
        .unwrap_or(ParamValue::Nil);
    (value, resource.to_variant())
}

fn io_definitions(ports: &[IoPort]) -> VarArray {
    VarArray::from_iter(ports.iter().map(|port| {
        let mut entry = VarArray::new();
        entry.push(&port.name.to_godot().to_variant());
        entry.push(
            &core::node_type(port.type_id)
                .map_or(GString::new(), |spec| spec.name.to_godot())
                .to_variant(),
        );
        entry.push(&i64::from(port.sub_index).to_variant());
        entry.to_variant()
    }))
}

fn parse_io_definitions(data: &VarArray) -> Result<Vec<IoPort>, String> {
    let mut ports = Vec::new();
    for item in data.iter_shared() {
        let entry = item
            .try_to::<VarArray>()
            .map_err(|_| "each definition is [name, type name, sub_index]".to_owned())?;
        if entry.len() < 2 || entry.len() > 3 {
            return Err("each definition is [name, type name, sub_index]".to_owned());
        }
        let name = entry
            .at(0)
            .try_to::<GString>()
            .map_err(|_| "a definition's name is text".to_owned())?;
        let type_name = entry
            .at(1)
            .try_to::<GString>()
            .map_err(|_| "a definition's type is text".to_owned())?;
        let type_id = core::node_type_id_from_name(&type_name.to_string())
            .ok_or_else(|| format!("'{type_name}' is not a node type"))?;
        let sub_index = match entry.len() {
            3 => usize::try_from(
                entry
                    .at(2)
                    .try_to::<i64>()
                    .map_err(|_| "sub_index is an integer".to_owned())?,
            )
            .map_err(|_| "sub_index must not be negative".to_owned())?,
            _ => 0,
        };
        ports.push(IoPort::new(type_id, name.to_string(), sub_index as u32));
    }
    Ok(ports)
}

/// Read upstream's `graph_data` into a function and its resources. A node
/// may call a function, which `resolver` finds.
fn parse_graph_data(
    data: &VarDictionary,
    resolver: &FunctionsById,
) -> Result<(GraphFunction, NodeResources), String> {
    let nodes = data
        .get("nodes")
        .ok_or("the data has no nodes")?
        .try_to::<VarDictionary>()
        .map_err(|_| "`nodes` is a dictionary".to_owned())?;
    let connections = data
        .get("connections")
        .ok_or("the data has no connections")?
        .try_to::<VarArray>()
        .map_err(|_| "`connections` is an array".to_owned())?;

    let mut function = GraphFunction::new();
    let mut resources = HashMap::new();
    for (key, entry) in nodes.iter_shared() {
        let id_text = key
            .try_to::<GString>()
            .map_err(|_| "a node is keyed by its id".to_owned())?
            .to_string();
        let id: i64 = id_text
            .trim()
            .parse()
            .map_err(|_| format!("'{id_text}' is not a node id"))?;
        if id < 0 {
            return Err(format!("'{id_text}' is not a node id"));
        }
        let entry = entry
            .try_to::<VarDictionary>()
            .map_err(|_| "a node is a dictionary".to_owned())?;
        if entry.is_empty() {
            return Err(format!("node {id} is empty"));
        }
        let type_name = entry
            .get_or_nil("type")
            .try_to::<GString>()
            .map_err(|_| "a node has a `type`".to_owned())?
            .to_string();
        let type_id = core::node_type_id_from_name(&type_name)
            .ok_or_else(|| format!("'{type_name}' is not a node type"))?;
        let position = entry
            .get_or_nil("gui_position")
            .try_to::<Vector2>()
            .unwrap_or(Vector2::ZERO);
        let node_id = function
            .create_node(type_id, [position.x, position.y], id as u32)
            .map_err(|error| error.to_string())?;

        if let Some(name) = entry.get("name").filter(|value| !value.is_nil()) {
            let name = name
                .try_to::<GString>()
                .map_err(|_| "a node's `name` is text".to_owned())?
                .to_string();
            function
                .set_node_name(node_id, name)
                .map_err(|error| error.to_string())?;
        }
        let size = entry
            .get_or_nil("gui_size")
            .try_to::<Vector2>()
            .unwrap_or(Vector2::ZERO);
        function
            .set_node_gui_size(node_id, [size.x, size.y])
            .map_err(|error| error.to_string())?;
        if let Some(value) = entry.get("auto_connect").filter(|value| !value.is_nil()) {
            let enabled = value
                .try_to::<bool>()
                .map_err(|_| "`auto_connect` is true or false".to_owned())?;
            function
                .set_node_default_inputs_autoconnect(node_id, enabled)
                .map_err(|error| error.to_string())?;
        }

        // A function node's ports come from the function it calls.
        let is_function = type_id == core::NODE_FUNCTION;
        if is_function {
            let param = core::node_type(type_id)
                .and_then(|spec| spec.params.first())
                .ok_or("a Function node has a parameter")?;
            let value = entry.get_or_nil(param.name);
            if value.is_nil() {
                return Err("A Function node has no function".to_owned());
            }
            let (core_value, resource) = param_from_variant(param, &value)
                .map_err(|error| format!("node {node_id}: {error}"))?;
            function
                .set_node_param(node_id, 0, core_value, resolver)
                .map_err(|error| error.to_string())?;
            resources.insert((node_id, 0), resource.unwrap_or(value));
        }

        // An expression's inputs are named in its data.
        if type_id == core::NODE_EXPRESSION {
            let dynamic = entry
                .get_or_nil("dynamic_inputs")
                .try_to::<VarArray>()
                .unwrap_or_default();
            let mut names = Vec::new();
            for item in dynamic.iter_shared() {
                let pair = item
                    .try_to::<VarArray>()
                    .map_err(|_| "`dynamic_inputs` holds [name, default]".to_owned())?;
                if pair.len() != 2 {
                    return Err("`dynamic_inputs` holds [name, default]".to_owned());
                }
                names.push(
                    pair.at(0)
                        .try_to::<GString>()
                        .map_err(|_| "an input's name is text".to_owned())?
                        .to_string(),
                );
            }
            function
                .set_expression_node_inputs(node_id, names)
                .map_err(|error| error.to_string())?;
            for (index, item) in dynamic.iter_shared().enumerate() {
                let value = item
                    .try_to::<VarArray>()
                    .map_err(|_| "`dynamic_inputs` holds [name, default]".to_owned())?
                    .at(1);
                function
                    .set_node_default_input(node_id, index, number_or_default(value))
                    .map_err(|error| error.to_string())?;
            }
        }

        // Parameters and the defaults of unconnected inputs, both by name.
        let Some(node) = function.node(node_id) else {
            continue;
        };
        let spec = core::node_type(type_id).ok_or("a node has a known type")?;
        let input_count = core::node_input_count(node);
        let input_names: Vec<String> = (0..input_count)
            .filter_map(|index| core::node_input_name(node, index))
            .map(str::to_owned)
            .collect();
        for (key, value) in entry.iter_shared() {
            let key = key
                .try_to::<GString>()
                .map_err(|_| "a node's keys are text".to_owned())?
                .to_string();
            if matches!(
                key.as_str(),
                "type" | "gui_position" | "gui_size" | "name" | "auto_connect" | "dynamic_inputs"
            ) {
                continue;
            }
            if let Some(param) = spec.params.iter().find(|param| param.name == key) {
                let index = function
                    .param_index(node_id, &key)
                    .ok_or("a parameter of the node's type")?;
                // The function a node calls is already set.
                if !(is_function && index == 0) {
                    let (core_value, resource) = param_from_variant(param, &value)
                        .map_err(|error| format!("node {node_id}: {error}"))?;
                    function
                        .set_node_param(node_id, index, core_value, resolver)
                        .map_err(|error| error.to_string())?;
                    if let Some(resource) = resource {
                        resources.insert((node_id, index), resource);
                    }
                }
                continue;
            }
            if let Some(index) = input_names.iter().position(|name| *name == key) {
                function
                    .set_node_default_input(node_id, index, number_or_default(value))
                    .map_err(|error| error.to_string())?;
            }
        }
    }

    for item in connections.iter_shared() {
        let quad = item.try_to::<VarArray>().map_err(|_| {
            "a connection is [source node, source port, destination node, destination port]"
                .to_owned()
        })?;
        if quad.len() != 4 {
            return Err(
                "a connection is [source node, source port, destination node, destination port]"
                    .to_owned(),
            );
        }
        let mut parts = [0_u32; 4];
        for (index, part) in parts.iter_mut().enumerate() {
            let value = quad
                .at(index)
                .try_to::<i64>()
                .map_err(|_| "a connection holds integers".to_owned())?;
            *part = u32::try_from(value).map_err(|_| {
                "a connection holds node and port ids, which are not negative".to_owned()
            })?;
        }
        // A wire to a port that is not there is left out.
        let _ = function.add_connection(parts[0], parts[1], parts[2], parts[3]);
    }
    Ok((function, resources))
}
