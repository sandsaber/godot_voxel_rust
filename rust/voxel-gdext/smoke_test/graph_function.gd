extends Node3D
## A graph built the way upstream's `VoxelGraphFunction` builds one: typed
## nodes, wires between their ports, parameters, and function nodes that call
## other functions. The generator generates from that graph, the graph saves
## with its resource, and the port's first model of a graph still works on the
## same nodes.
## Exits with code 0 on success, 1 on any failure.

const DIRECTORY := "user://graph_function/"
## Frames a terrain gets to load the area around its viewer.
const SETTLE_FRAMES := 30
const SETTLE_ROUNDS := 20

var failures := 0


func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("  PASS: ", msg)
	else:
		print("  FAIL: ", msg)
		failures += 1


func _near(a: float, b: float, eps := 1e-4) -> bool:
	return absf(a - b) <= eps


## The `name` of every entry of an array of `{name: …}`.
func _names(entries: Variant) -> PackedStringArray:
	var out: PackedStringArray = []
	for entry in entries:
		out.append(str(entry.get("name")))
	return out


func _ready() -> void:
	print("=== voxel-gdext graph function test ===")
	node_types()
	nodes_and_wires()
	parameters()
	resources()
	sphere_heightmap()
	other_outputs()
	noise_nodes()
	function_nodes()
	graph_data_round_trips()
	block_clipping()
	await terrain_generates_from_the_graph()
	await tuning_holds_for_the_terrain()
	await blocky_terrain_from_a_graph()
	first_model()
	var left := DirAccess.get_files_at(DIRECTORY)
	for file in left:
		DirAccess.remove_absolute(DIRECTORY + file)
	print("=== result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)


## What the node types are, as upstream lists them.
func node_types() -> void:
	var function := VoxelGraphFunction.new()
	_ok(function.get_node_type_count() == 59, "59 node types are listed")
	_ok(
		function.NODE_CONSTANT == 0
		and function.NODE_OUTPUT_SDF == 4
		and function.NODE_INPUT_SDF == 49
		and function.NODE_FUNCTION == 51
		and function.NODE_FAST_NOISE_2_3D == 58
		and function.NODE_TYPE_COUNT == 59,
		"the node type ids are upstream's"
	)
	var sphere: Dictionary = function.get_node_type_info(function.NODE_SDF_SPHERE)
	_ok(sphere.get("name") == "SdfSphere", "a type is known by its name")
	_ok(
		_names(sphere.get("inputs")) == PackedStringArray(["x", "y", "z", "radius"]),
		"a sphere takes x, y, z and a radius"
	)
	_ok(_names(sphere.get("outputs")) == PackedStringArray(["sdf"]), "and gives an sdf")
	var curve: Array = function.get_node_type_info(function.NODE_CURVE).get("params")
	_ok(
		curve.size() == 1
		and curve[0].get("name") == "curve"
		and int(curve[0].get("type")) == TYPE_OBJECT
		and curve[0].get("class_name") == "Curve"
		and curve[0].get("default_value") == null,
		"a curve node takes a Curve resource, which it makes an instance of"
	)
	var remap: Array = function.get_node_type_info(function.NODE_REMAP).get("params")
	_ok(
		remap.size() == 4
		and is_equal_approx(remap[0].get("default_value"), -1.0)
		and is_equal_approx(remap[1].get("default_value"), 1.0)
		and is_equal_approx(remap[2].get("default_value"), -1.0)
		and is_equal_approx(remap[3].get("default_value"), 1.0),
		"a remap starts from -1..1 to -1..1"
	)
	var call: Array = function.get_node_type_info(function.NODE_FUNCTION).get("params")
	_ok(
		call.size() == 1
		and call[0].get("name") == "_function"
		and call[0].get("class_name") == "VoxelGraphFunction",
		"a function node takes a VoxelGraphFunction"
	)
	_ok(function.get_node_type_info(12345).is_empty(), "there is no type past the last")


## Nodes, their names and places, and the rules of wires.
func nodes_and_wires() -> void:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	_ok(function != null and function.get_class() == "VoxelGraphFunction", "a generator has a main function")
	_ok(generator.get_main_function() == function, "and hands out the same one every time")
	_ok(function.get_node_ids() == PackedInt32Array(), "which starts empty")

	var x: int = function.create_node(function.NODE_INPUT_X, Vector2(10, 20), 0)
	var y: int = function.create_node(function.NODE_INPUT_Y, Vector2.ZERO, 0)
	var z: int = function.create_node(function.NODE_INPUT_Z, Vector2.ZERO, 0)
	var sphere: int = function.create_node(function.NODE_SDF_SPHERE, Vector2(40, 20), 0)
	_ok(x == 1 and y == 2 and z == 3 and sphere == 4, "node ids start at 1 (%d, %d, %d, %d)" % [x, y, z, sphere])
	_ok(function.get_node_ids() == PackedInt32Array([1, 2, 3, 4]), "the ids of every node")
	_ok(
		function.get_node_type_id(sphere) == function.NODE_SDF_SPHERE
		and function.get_node_type_id(999) == function.NODE_TYPE_COUNT,
		"a node's type, and none for a node that is not there"
	)
	_ok(function.get_node_gui_position(x) == Vector2(10, 20), "a node sits where it was put")
	function.set_node_gui_position(x, Vector2(1, 2))
	function.set_node_gui_size(x, Vector2(80, 60))
	_ok(
		function.get_node_gui_position(x) == Vector2(1, 2) and function.get_node_gui_size(x) == Vector2(80, 60),
		"and is moved and sized"
	)

	# A handler of either signal may read the function and the generator
	# while the rename is announced.
	var renamed: Array = []
	var function_renamed := func(node_id: int) -> void: renamed.append(String(function.get_node_name(node_id)))
	function.node_name_changed.connect(function_renamed)
	var generator_renamed: Array = []
	var generator_renamed_handler := func(node_id: int) -> void: generator_renamed.append([generator.get_node_count(), String(function.get_node_name(node_id))])
	generator.node_name_changed.connect(generator_renamed_handler)
	function.set_node_name(sphere, "ball")
	_ok(
		function.get_node_name(sphere) == "ball"
		and function.find_node_by_name("ball") == sphere
		and function.find_node_by_name("nope") == 0,
		"a node is named, and found by its name"
	)
	_ok(renamed == ["ball"], "naming a node emits node_name_changed, whose handler may read the name")
	_ok(generator_renamed == [[4, "ball"]], "and the generator whose main function it is says so too, and may be read")
	function.set_node_name(sphere, "ball")
	_ok(renamed.size() == 1, "the same name again emits nothing")

	_ok(function.get_node_default_inputs_autoconnect(sphere), "the inputs of a sphere auto-connect")
	_ok(not function.get_node_default_inputs_autoconnect(x), "an input node has none to connect")

	_ok(function.can_connect(x, 0, sphere, 0), "x can feed a sphere")
	_ok(not function.can_connect(sphere, 0, sphere, 0), "no node feeds itself")
	_ok(
		not function.can_connect(x, 1, sphere, 0) and not function.can_connect(x, 0, sphere, 4),
		"nor does a port that is not there"
	)
	function.add_connection(x, 0, sphere, 0)
	_ok(not function.can_connect(x, 0, sphere, 0), "a wire does not go in twice")
	_ok(not function.can_connect(y, 0, sphere, 0), "and an input takes one wire")
	_ok(function.can_connect(y, 0, sphere, 1), "while one output feeds many")

	var first: int = function.create_node(function.NODE_ADD, Vector2.ZERO, 0)
	var second: int = function.create_node(function.NODE_ADD, Vector2.ZERO, 0)
	function.add_connection(first, 0, second, 0)
	_ok(not function.can_connect(second, 0, first, 0), "a wire cannot make a loop")
	_ok(not function.can_connect(second, 0, second, 1), "not even inside one node")
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	_ok(not function.can_connect(output, 0, second, 1), "an output node gives no value to another node")

	var wires: Array = function.get_connections()
	_ok(wires.size() == 2, "the wires are listed (%d)" % wires.size())
	var wire: Dictionary = wires[0]
	_ok(
		int(wire.get("src_node_id")) == x
		and int(wire.get("src_port_index")) == 0
		and int(wire.get("dst_node_id")) == sphere
		and int(wire.get("dst_port_index")) == 0,
		"each by its two ends"
	)
	function.remove_connection(first, 0, second, 0)
	_ok(function.get_connections().size() == 1 and function.can_connect(first, 0, second, 0), "a wire can be taken out")
	function.add_connection(y, 0, second, 1)
	function.remove_node(second)
	var left: Array = function.get_connections()
	_ok(
		left.size() == 1 and int(left[0].get("src_node_id")) == x and int(left[0].get("dst_node_id")) == sphere,
		"a removed node takes its wires along"
	)
	function.remove_node(999)
	_ok(
		function.get_node_ids() == PackedInt32Array([1, 2, 3, 4, 5, 7]),
		"and one that is not there changes nothing (%s)" % str(function.get_node_ids())
	)

	# What the graph makes.
	var compiled: Array = []
	var compiled_handler := func() -> void: compiled.append(function.get_node_ids().size())
	function.compiled.connect(compiled_handler)
	function.add_connection(sphere, 0, output, 0)
	var report: Dictionary = generator.compile()
	_ok(report.get("success") == true and int(report.get("node_id")) == -1, "the graph compiles")
	_ok(_near(generator.compile_and_sample(3.0, 0.0, 0.0), 2.0), "wired to x: a unit sphere at the origin")
	function.remove_connection(x, 0, sphere, 0)
	# Nothing feeds the sphere now: its inputs take the coordinates they name.
	_ok(_near(generator.compile_and_sample(3.0, 0.0, 0.0), 2.0), "a unit sphere at the origin, with inputs that auto-connect")
	_ok(_near(function.compile_and_sample(0.0, 4.0, 0.0), 3.0), "the function samples on its own")
	_ok(compiled == [6], "which emits compiled, whose handler may read the function")
	function.set_node_default_input(sphere, 3, 5.0)
	_ok(
		is_equal_approx(function.get_node_default_input(sphere, 3), 5.0)
		and _near(generator.compile_and_sample(3.0, 0.0, 0.0), -2.0),
		"a default input is read in place of a wire"
	)
	function.set_node_default_input_by_name(sphere, "radius", 2.0)
	_ok(_near(generator.compile_and_sample(3.0, 0.0, 0.0), 1.0), "and is set by the input's name")
	function.set_node_default_inputs_autoconnect(sphere, false)
	_ok(_near(generator.compile_and_sample(3.0, 0.0, 0.0), -2.0), "with auto-connect off, x is zero")
	# A handler that captures nothing comes off and leaves nothing behind: the
	# port lets go of the function the moment a script drops it, compiled or not.
	# A lambda that captures the function it listens to would keep it alive for
	# good, as it would a class Godot defines, so the three above come off too.
	var plain_generator := VoxelGeneratorGraph.new()
	var plain_function: VoxelGraphFunction = plain_generator.get_main_function()
	var plain_handler := func() -> void: pass
	plain_function.compiled.connect(plain_handler)
	plain_function.compile_and_sample(1.0, 2.0, 3.0)
	var plain_ref: WeakRef = weakref(plain_function)
	plain_function = null
	plain_generator = null
	_ok(plain_ref.get_ref() == null, "a function is released the moment a script drops it")
	function.node_name_changed.disconnect(function_renamed)
	generator.node_name_changed.disconnect(generator_renamed_handler)
	function.compiled.disconnect(compiled_handler)


## Parameters: expressions with named inputs, numbers, and what is refused.
func parameters() -> void:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var expression: int = function.create_node(function.NODE_EXPRESSION, Vector2.ZERO, 0)
	_ok(function.get_node_input_index(expression, "a") == -1, "an expression starts without inputs")
	function.set_expression_node_inputs(expression, PackedStringArray(["a", "b"]))
	_ok(
		function.get_node_input_index(expression, "a") == 0
		and function.get_node_input_index(expression, "b") == 1
		and function.get_node_output_index(expression, "out") == 0
		and function.get_node_output_index(expression, "nope") == -1,
		"its inputs are the names it was given"
	)
	function.set_node_param(expression, 0, "a * b + 1")
	_ok(function.get_node_param(expression, 0) == "a * b + 1", "a parameter is set by index")
	function.set_node_param_by_name(expression, "expression", "a * b + 2")
	_ok(function.get_node_param(expression, 0) == "a * b + 2", "and by name")
	var three: int = function.create_node(function.NODE_CONSTANT, Vector2.ZERO, 0)
	var four: int = function.create_node(function.NODE_CONSTANT, Vector2.ZERO, 0)
	function.set_node_param(three, 0, 3)
	function.set_node_param_by_name(four, "value", 4.0)
	_ok(
		is_equal_approx(function.get_node_param(three, 0), 3.0)
		and is_equal_approx(function.get_node_param(four, 0), 4.0),
		"a constant's value, an integer or a float"
	)
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	function.add_connection(three, 0, expression, 0)
	function.add_connection(four, 0, expression, 1)
	function.add_connection(expression, 0, output, 0)
	function.set_node_param_null(three, 0)
	_ok(function.get_node_param(three, 0) == null, "a parameter can be set to nothing")
	_ok(_near(generator.compile_and_sample(0.0, 0.0, 0.0), 2.0), "and reads as zero where a number belongs")
	function.set_node_param(three, 0, 3)
	function.set_node_param(three, 0, "three")
	_ok(
		is_equal_approx(function.get_node_param(three, 0), 3.0)
		and _near(generator.compile_and_sample(0.0, 0.0, 0.0), 14.0),
		"and keeps its value when given another kind"
	)
	_ok(_near(generator.compile_and_sample(0.0, 0.0, 0.0), 14.0), "the expression reads its inputs: 3 * 4 + 2")
	function.set_node_param_by_name(four, "value", true)
	_ok(_near(generator.compile_and_sample(0.0, 0.0, 0.0), 5.0), "a bool where a number belongs is read as 0 or 1")
	function.set_node_param_by_name(four, "value", 4.0)

	# A name that is no identifier, or two of the same, change nothing.
	var loose: int = function.create_node(function.NODE_EXPRESSION, Vector2.ZERO, 0)
	function.set_expression_node_inputs(loose, PackedStringArray(["not ok"]))
	_ok(function.get_node_input_index(loose, "not ok") == -1, "an input's name must be an identifier")
	function.set_expression_node_inputs(loose, PackedStringArray(["same", "same"]))
	_ok(function.get_node_input_index(loose, "same") == -1, "and no two are the same")
	function.set_expression_node_inputs(expression, PackedStringArray(["c"]))
	_ok(
		function.get_node_input_index(expression, "a") == 0 and function.get_node_input_index(expression, "c") == -1,
		"the inputs of a wired expression stay as they are"
	)

	# An expression that does not parse names its node.
	function.set_node_param_by_name(expression, "expression", "a +* b")
	var report: Dictionary = generator.compile()
	_ok(
		report.get("success") == false and int(report.get("node_id")) == expression and not str(report.get("message")).is_empty(),
		"an expression that does not parse fails the graph, naming its node"
	)
	# Two SDF outputs do not lower either.
	function.set_node_param_by_name(expression, "expression", "a * b + 2")
	function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	_ok(generator.compile().get("success") == false, "two SDF outputs do not lower")
	_ok(is_nan(generator.compile_and_sample(0.0, 0.0, 0.0)), "and sample nothing")


## A curve, a noise and an image as parameters.
func resources() -> void:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var x: int = function.create_node(function.NODE_INPUT_X, Vector2.ZERO, 0)
	var curve_node: int = function.create_node(function.NODE_CURVE, Vector2.ZERO, 0)
	var default_curve: Variant = function.get_node_param(curve_node, 0)
	_ok(default_curve is Curve, "a curve node starts with a curve")
	function.add_connection(x, 0, curve_node, 0)
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	function.add_connection(curve_node, 0, output, 0)
	_ok(_near(generator.compile_and_sample(0.25, 0.0, 0.0), 0.25), "the curve it starts with is a straight line")
	var curve := Curve.new()
	curve.add_point(Vector2(0, 1))
	curve.add_point(Vector2(1, 0))
	curve.set_point_right_mode(0, Curve.TANGENT_LINEAR)
	curve.set_point_left_mode(1, Curve.TANGENT_LINEAR)
	function.set_node_param(curve_node, 0, curve)
	_ok(function.get_node_param(curve_node, 0) == curve, "the curve a script set is the one it reads back")
	_ok(_near(generator.compile_and_sample(0.25, 0.0, 0.0), 0.75), "and the one the graph reads")
	function.set_node_param_null(curve_node, 0)
	_ok(
		function.get_node_param(curve_node, 0) == null and generator.compile().get("success") == false,
		"without a curve the graph does not lower"
	)
	function.set_node_param(curve_node, 0, curve)

	var noise_node: int = function.create_node(function.NODE_FAST_NOISE_3D, Vector2.ZERO, 0)
	var noise: Variant = function.get_node_param(noise_node, 0)
	_ok(noise is Resource and noise.has_method("get_seed"), "a noise node starts with a noise resource")
	var fast := FastNoiseLite.new()
	fast.seed = 7
	fast.frequency = 0.05
	function.set_node_param_by_name(noise_node, "noise", fast)
	function.remove_connection(curve_node, 0, output, 0)
	function.add_connection(noise_node, 0, output, 0)
	var value: float = generator.compile_and_sample(1.5, 2.5, 3.5)
	_ok(
		value == value and absf(value) <= 1.0 and is_equal_approx(value, generator.compile_and_sample(1.5, 2.5, 3.5)),
		"a noise node reads the noise it is given (%f)" % value
	)

	var image_node: int = function.create_node(function.NODE_IMAGE_2D, Vector2.ZERO, 0)
	var image := Image.create(2, 2, false, Image.FORMAT_RF)
	image.set_pixel(0, 0, Color(0, 0, 0))
	image.set_pixel(1, 0, Color(1, 1, 1))
	image.set_pixel(0, 1, Color(2, 2, 2))
	image.set_pixel(1, 1, Color(3, 3, 3))
	function.set_node_param(image_node, 0, image)
	_ok(function.get_node_param(image_node, 0) == image, "an image node holds the image it was given")
	function.remove_connection(noise_node, 0, output, 0)
	function.add_connection(image_node, 0, output, 0)
	# The image's inputs name x and z, and connect to them.
	_ok(
		_near(generator.compile_and_sample(1.0, 0.0, 0.0), 1.0)
		and _near(generator.compile_and_sample(0.0, 0.0, 1.0), 2.0)
		and _near(generator.compile_and_sample(2.0, 0.0, 0.0), 0.0)
		and _near(generator.compile_and_sample(-1.0, 0.0, -1.0), 3.0),
		"an image is read in pixels, repeated past its edges"
	)
	function.set_node_param_by_name(image_node, "filter", 1)
	_ok(
		_near(generator.compile_and_sample(0.5, 0.0, 0.0), 0.5)
		and _near(generator.compile_and_sample(1.5, 0.0, 0.5), 1.5),
		"filtered between pixels with the filter set to 1"
	)
	# Another kind of resource where an image belongs is refused.
	function.set_node_param(image_node, 0, curve)
	_ok(function.get_node_param(image_node, 0) == image, "an image node keeps its image when given a curve")


## The node that lifts a sphere by a heightmap, in panoramic projection: the
## last node type the port listed without computing it. And the range an
## image node gives over an area of its image.
func sphere_heightmap() -> void:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var info: Dictionary = function.get_node_type_info(function.NODE_SDF_SPHERE_HEIGHTMAP)
	var params: Array = info.get("params")
	_ok(
		info.get("name") == "SdfSphereHeightmap"
		and _names(info.get("inputs")) == PackedStringArray(["x", "y", "z"])
		and _names(params) == PackedStringArray(["image", "radius", "factor"]),
		"the sphere heightmap takes x, y, z, an image, a radius and a factor"
	)
	# No image, a radius of 10 and a factor of 1: upstream's defaults.
	_ok(
		params[0].get("default_value") == null
		and is_equal_approx(params[1].get("default_value"), 10.0)
		and is_equal_approx(params[2].get("default_value"), 1.0),
		"with upstream's defaults"
	)
	var planet: int = function.create_node(function.NODE_SDF_SPHERE_HEIGHTMAP, Vector2.ZERO, 0)
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	function.add_connection(planet, 0, output, 0)
	var report: Dictionary = generator.compile()
	_ok(
		report.get("success") == false
		and int(report.get("node_id")) == planet
		and str(report.get("message")) == "Image instance is null",
		"without an image the graph does not lower, and says which node (%s)" % str(report)
	)

	# A 2×2 image. A point on the +x axis looks at its lower right pixel, and
	# one on the +z axis halfway between the two of its bottom row.
	var image := Image.create(2, 2, false, Image.FORMAT_RF)
	image.set_pixel(0, 0, Color(0, 0, 0))
	image.set_pixel(1, 0, Color(0.5, 0.5, 0.5))
	image.set_pixel(0, 1, Color(0.25, 0.25, 0.25))
	image.set_pixel(1, 1, Color(1, 1, 1))
	function.set_node_param(planet, 0, image)
	_ok(generator.compile().get("success") == true, "with one it does")
	# The distance adds 0.0001, as upstream's does.
	var along_x: float = generator.compile_and_sample(12.0, 0.0, 0.0)
	var along_z: float = generator.compile_and_sample(0.0, 0.0, 12.0)
	_ok(
		_near(along_x, 1.0001, 1e-5) and _near(along_z, 1.3751, 1e-5),
		"the sphere's distance less what the image holds where the point looks (%f, %f)" % [along_x, along_z]
	)

	# In a block of a sphere of 60: the lifted surface is sampled, and a block
	# within the planet, or away from it, is filled without a sample. The
	# voxel at x = 60 is on the sphere: lifted by the pixel it looks at.
	function.set_node_param_by_name(planet, "radius", 60.0)
	var surface: float = _block_value(generator, Vector3i(12, 0, 0), Vector3i(48, 0, 0))
	var within: float = _block_value(generator, Vector3i(0, 0, 0), Vector3i(-8, -8, -8))
	var away: float = _block_value(generator, Vector3i(0, 0, 0), Vector3i(80, 80, 80))
	_ok(
		_near(surface, -0.9999, 1e-5) and _near(within, -100.0) and _near(away, 100.0),
		"a planet in blocks: its surface, its inside, the space around it (%f, %f, %f)"
		% [surface, within, away]
	)

	# The factor scales the lift.
	function.set_node_param_by_name(planet, "radius", 10.0)
	function.set_node_param_by_name(planet, "factor", 4.0)
	var lifted: float = generator.compile_and_sample(12.0, 0.0, 0.0)
	_ok(_near(lifted, -1.9999, 1e-5), "the factor scales the lift (%f)" % lifted)
	# Eight inside a sphere of 20: out of the heightmap's reach, which spans
	# four and a margin. The sphere's own distance.
	function.set_node_param_by_name(planet, "radius", 20.0)
	var bare: float = generator.compile_and_sample(12.0, 0.0, 0.0)
	_ok(_near(bare, -7.9999, 1e-5), "far from what the image can reach, the sphere alone (%f)" % bare)
	# Another kind of resource where an image belongs is refused.
	var curve := Curve.new()
	function.set_node_param(planet, 0, curve)
	_ok(function.get_node_param(planet, 0) == image, "the node keeps its image when given a curve")

	# The port's first model knows the kind too: its one value is the radius,
	# and with no image the node is the sphere.
	var first_model: RefCounted = ClassDB.instantiate("VoxelGeneratorGraph")
	var px: int = first_model.add_node("InputX", -1, -1, -1, -1, 0.0)
	var py: int = first_model.add_node("InputY", -1, -1, -1, -1, 0.0)
	var pz: int = first_model.add_node("InputZ", -1, -1, -1, -1, 0.0)
	var ball: int = first_model.add_node("SphereHeightmap", px, py, pz, -1, 30.0)
	first_model.add_node("OutputSdf", ball, -1, -1, -1, 0.0)
	var plain: float = first_model.compile_and_sample(40.0, 0.0, 0.0)
	_ok(_near(plain, 10.0001, 1e-4), "the first model's SphereHeightmap is the sphere of its value (%f)" % plain)

	# An image node's range over an area is what its pixels hold there.
	var areas := VoxelGeneratorGraph.new()
	var areas_function: VoxelGraphFunction = areas.get_main_function()
	var wide := Image.create(64, 64, false, Image.FORMAT_RF)
	wide.fill(Color(3, 3, 3))
	wide.fill_rect(Rect2i(32, 0, 32, 64), Color(9, 9, 9))
	var lookup: int = areas_function.create_node(areas_function.NODE_IMAGE_2D, Vector2.ZERO, 0)
	areas_function.set_node_param(lookup, 0, wide)
	var areas_output: int = areas_function.create_node(areas_function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	areas_function.add_connection(lookup, 0, areas_output, 0)
	# Unconnected, the image's inputs are x and z.
	_ok(
		areas.debug_analyze_range(Vector3(2, 5, 0), Vector3(10, 5, 0)) == Vector2(3, 3)
		and areas.debug_analyze_range(Vector3(40, 5, 0), Vector3(48, 5, 0)) == Vector2(9, 9)
		and areas.debug_analyze_range(Vector3(30, 5, 0), Vector3(34, 5, 0)) == Vector2(3, 9),
		"an image node's range over an area is what its pixels hold there"
	)
	_ok(
		_near(areas.compile_and_sample(5.0, 0.0, 5.0), 3.0)
		and _near(areas.compile_and_sample(44.0, 0.0, 5.0), 9.0),
		"which is what it reads there"
	)


## The node that gives a source: a constant, or the world x.
func _source(function: VoxelGraphFunction, what: String) -> int:
	if what == "x":
		return function.create_node(function.NODE_INPUT_X, Vector2.ZERO, 0)
	var constant: int = function.create_node(function.NODE_CONSTANT, Vector2.ZERO, 0)
	function.set_node_param(constant, 0, what.to_float())
	return constant


## A generator over ground at `y = 10`, with an SDF output unless the last
## argument is false, a type output reading `kind`, a single texture reading
## `texture`, and weight outputs reading each `layer, source` of `weights`.
## An empty string leaves that output out.
func _ground_generator(kind: String, texture: String, weights: Array, with_sdf: bool = true) -> VoxelGeneratorGraph:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var y: int = function.create_node(function.NODE_INPUT_Y, Vector2.ZERO, 0)
	var ground: int = function.create_node(function.NODE_SDF_PLANE, Vector2.ZERO, 0)
	function.set_node_default_input(ground, 1, 10.0)
	function.add_connection(y, 0, ground, 0)
	if with_sdf:
		var sdf: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
		function.add_connection(ground, 0, sdf, 0)
	if kind != "":
		var type_node: int = function.create_node(function.NODE_OUTPUT_TYPE, Vector2.ZERO, 0)
		function.add_connection(_source(function, kind), 0, type_node, 0)
	if texture != "":
		var texture_node: int = function.create_node(function.NODE_OUTPUT_SINGLE_TEXTURE, Vector2.ZERO, 0)
		function.add_connection(_source(function, texture), 0, texture_node, 0)
	for entry in weights:
		var weight_node: int = function.create_node(function.NODE_OUTPUT_WEIGHT, Vector2.ZERO, 0)
		function.set_node_param_by_name(weight_node, "layer", int(entry[0]))
		function.add_connection(_source(function, entry[1]), 0, weight_node, 0)
	return generator


## A 16³ block with every channel a graph can write: the SDF in 32 bits, the
## rest in 16. Generated at `origin`.
func _every_channel_block(generator: VoxelGeneratorGraph, origin: Vector3i) -> VoxelBuffer:
	var buffer := VoxelBuffer.new()
	buffer.create(16, 16, 16)
	buffer.set_channel_depth(VoxelBuffer.CHANNEL_SDF, VoxelBuffer.DEPTH_32_BIT)
	for channel in [VoxelBuffer.CHANNEL_TYPE, VoxelBuffer.CHANNEL_INDICES, VoxelBuffer.CHANNEL_WEIGHTS]:
		buffer.set_channel_depth(channel, VoxelBuffer.DEPTH_16_BIT)
	generator.generate_block(buffer, origin, 0)
	return buffer


## The outputs of a graph other than its SDF: the type of each voxel, its
## single texture, or the weights of its textures. Upstream's rules on them,
## and what they write into a block.
func other_outputs() -> void:
	var types := VoxelGraphFunction.new()
	var info: Dictionary = types.get_node_type_info(types.NODE_OUTPUT_TYPE)
	_ok(
		info.get("name") == "OutputType" and _names(info.get("inputs")) == PackedStringArray(["type"]),
		"an OutputType node takes a type"
	)
	info = types.get_node_type_info(types.NODE_OUTPUT_SINGLE_TEXTURE)
	_ok(
		info.get("name") == "OutputSingleTexture" and _names(info.get("inputs")) == PackedStringArray(["index"]),
		"an OutputSingleTexture node takes an index"
	)
	info = types.get_node_type_info(types.NODE_OUTPUT_WEIGHT)
	var params: Array = info.get("params")
	_ok(
		info.get("name") == "OutputWeight"
		and _names(info.get("inputs")) == PackedStringArray(["weight"])
		and _names(params) == PackedStringArray(["layer"])
		and params[0].get("default_value") == 0,
		"and an OutputWeight node takes a weight and starts on layer 0"
	)

	# Upstream's rules on the outputs of a graph.
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var first: int = function.create_node(function.NODE_OUTPUT_TYPE, Vector2.ZERO, 0)
	var second: int = function.create_node(function.NODE_OUTPUT_TYPE, Vector2.ZERO, 0)
	var report: Dictionary = generator.compile()
	_ok(
		report.get("success") == false
		and int(report.get("node_id")) == second
		and str(report.get("message")) == "Multiple TYPE outputs are not supported",
		"two type outputs do not lower, and the second is named (%s)" % str(report)
	)
	function.remove_node(second)
	var weight: int = function.create_node(function.NODE_OUTPUT_WEIGHT, Vector2.ZERO, 0)
	function.set_node_param_by_name(weight, "layer", 16)
	report = generator.compile()
	_ok(
		report.get("success") == false
		and int(report.get("node_id")) == weight
		and str(report.get("message")) == "Weight layers cannot exceed 16",
		"nor a weight on a layer past the last (%s)" % str(report)
	)
	function.set_node_param_by_name(weight, "layer", 2)
	_ok(generator.compile().get("success") == true, "a type output with a weight on layer 2 is a graph")
	var texture: int = function.create_node(function.NODE_OUTPUT_SINGLE_TEXTURE, Vector2.ZERO, 0)
	report = generator.compile()
	_ok(
		report.get("success") == false
		and int(report.get("node_id")) == texture
		and str(report.get("message")) == "Using both OutputWeight nodes and an OutputSingleTexture node is not allowed",
		"a single texture and weights cannot both be (%s)" % str(report)
	)
	function.remove_node(weight)
	_ok(generator.compile().get("success") == true, "a single texture with a type output is a graph")
	function.remove_node(first)
	report = generator.compile()
	_ok(
		report.get("success") == false
		and str(report.get("message")) == "An SDF or TYPE output is required for the graph to be valid.",
		"and a graph needs an SDF or a type output (%s)" % str(report)
	)

	var indices := VoxelBuffer.CHANNEL_INDICES
	var weights_channel := VoxelBuffer.CHANNEL_WEIGHTS
	var type_channel := VoxelBuffer.CHANNEL_TYPE
	# The type: one value fills the block, cut off. A varying one is sampled,
	# in a block the SDF fills as air too.
	var buffer := _every_channel_block(_ground_generator("2.7", "", []), Vector3i.ZERO)
	_ok(
		buffer.get_voxel(3, 3, 3, type_channel) == 2 and buffer.get_voxel(15, 0, 7, type_channel) == 2,
		"a type of one value fills the block, cut off (%d)" % buffer.get_voxel(3, 3, 3, type_channel)
	)
	buffer = _every_channel_block(_ground_generator("x", "", []), Vector3i(10, 32, 0))
	var rising := true
	for x in 16:
		if buffer.get_voxel(x, 3, 3, type_channel) != 10 + x:
			rising = false
	_ok(
		rising and is_equal_approx(buffer.get_voxel_f(3, 3, 3, VoxelBuffer.CHANNEL_SDF), 100.0),
		"a type that varies is sampled where the SDF is air alone"
	)

	# A single texture: the index in the first slot in Mixel4, with the whole
	# weight on it; alone in Single mode.
	buffer = _every_channel_block(_ground_generator("", "3", []), Vector3i.ZERO)
	_ok(
		buffer.get_voxel(0, 0, 0, indices) == 0x6543 and buffer.get_voxel(0, 0, 0, weights_channel) == 0x000f,
		"a single texture of 3 fills Mixel4 with it, then 4, 5 and 6, and the whole weight on the first (%d, %d)"
		% [buffer.get_voxel(0, 0, 0, indices), buffer.get_voxel(0, 0, 0, weights_channel)]
	)
	var single := _ground_generator("", "3", [])
	single.set_texture_mode(1)
	buffer = _every_channel_block(single, Vector3i.ZERO)
	_ok(buffer.get_voxel(0, 0, 0, indices) == 3, "and the index alone in Single mode (%d)" % buffer.get_voxel(0, 0, 0, indices))
	single.set_texture_mode(2)
	_ok(single.get_texture_mode() == 1, "a mode that is not one of the two is refused")
	# Where the SDF is air there is nothing to give a texture to.
	buffer = _every_channel_block(_ground_generator("", "x", []), Vector3i(10, 32, 0))
	_ok(
		buffer.get_voxel(0, 0, 0, indices) == buffer.get_voxel(9, 9, 9, indices),
		"and none is written where the SDF is air alone"
	)

	# Weights: two layers in two slots, the rest left to layers nothing
	# writes. In Single mode, the layer of the highest weight.
	buffer = _every_channel_block(_ground_generator("", "", [[3, "1.0"], [7, "0.5"]]), Vector3i.ZERO)
	_ok(
		buffer.get_voxel(0, 0, 0, indices) == 0x4273 and buffer.get_voxel(0, 0, 0, weights_channel) == 0x007f,
		"weights on layers 3 and 7 fill two slots: 3, 7, then 2 and 4, at 15 and 7 (%d, %d)"
		% [buffer.get_voxel(0, 0, 0, indices), buffer.get_voxel(0, 0, 0, weights_channel)]
	)
	single = _ground_generator("", "", [[3, "1.0"], [7, "0.5"]])
	single.set_texture_mode(1)
	buffer = _every_channel_block(single, Vector3i.ZERO)
	_ok(buffer.get_voxel(0, 0, 0, indices) == 3, "in Single mode the layer of the highest weight (%d)" % buffer.get_voxel(0, 0, 0, indices))


## A blocky terrain generated by a graph: the type of each voxel is what its
## OutputType node gives.
func blocky_terrain_from_a_graph() -> void:
	var library = ClassDB.instantiate("VoxelBlockyLibrary")
	var outer: int = int(library.add_solid_model(0.6, 0.4, 0.2))
	var inner: int = int(library.add_solid_model(0.2, 0.8, 0.3))
	library.bake()
	var mesher = ClassDB.instantiate("VoxelMesherBlocky")
	mesher.set_library(library)

	# Within 6 of the origin the inner type, within 16 the outer one, and
	# nothing around: a select gives its first input where the value tested
	# is below its threshold, and its second elsewhere.
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var small: int = function.create_node(function.NODE_SDF_SPHERE, Vector2.ZERO, 0)
	function.set_node_default_input_by_name(small, "radius", 6.0)
	var big: int = function.create_node(function.NODE_SDF_SPHERE, Vector2.ZERO, 0)
	function.set_node_default_input_by_name(big, "radius", 16.0)
	var shell: int = function.create_node(function.NODE_SELECT, Vector2.ZERO, 0)
	function.set_node_default_input(shell, 0, float(outer))
	function.set_node_default_input(shell, 1, 0.0)
	function.add_connection(big, 0, shell, 2)
	var core: int = function.create_node(function.NODE_SELECT, Vector2.ZERO, 0)
	function.set_node_default_input(core, 0, float(inner))
	function.add_connection(small, 0, core, 2)
	function.add_connection(shell, 0, core, 1)
	var output: int = function.create_node(function.NODE_OUTPUT_TYPE, Vector2.ZERO, 0)
	function.add_connection(core, 0, output, 0)
	_ok(
		generator.compile().get("success") == true,
		"a graph with a type output and no SDF output compiles"
	)

	var terrain: Node3D = ClassDB.instantiate("VoxelTerrain")
	terrain.set_mesher(mesher)
	terrain.set_generator(generator)
	var viewer: Node3D = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 32)
	terrain.add_child(viewer)
	add_child(terrain)
	var tool: VoxelToolTerrain = terrain.get_voxel_tool()
	tool.channel = VoxelBuffer.CHANNEL_TYPE
	var loaded: bool = await _area_loaded(tool, Vector3i(3, 0, 0))
	loaded = loaded and await _area_loaded(tool, Vector3i(12, 0, 0))
	loaded = loaded and await _area_loaded(tool, Vector3i(20, 0, 0))
	if loaded:
		var center: int = tool.get_voxel(Vector3i(3, 0, 0))
		var crust: int = tool.get_voxel(Vector3i(12, 0, 0))
		var space: int = tool.get_voxel(Vector3i(20, 0, 0))
		_ok(
			center == inner and crust == outer and space == 0,
			"a blocky terrain takes the type of each voxel from the graph (%d, %d, %d of %d, %d)"
			% [center, crust, space, inner, outer]
		)
		_ok(int(terrain.get_mesh_block_count()) > 0, "and meshes it")
	else:
		_ok(false, "the blocky terrain loads around its viewer")
	terrain.queue_free()
	await get_tree().process_frame


## Function nodes: a call takes the inputs and outputs of the function.
func function_nodes() -> void:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()

	# `inner`: twice its input `height`, out as an SDF and as a custom output.
	var inner := VoxelGraphFunction.new()
	inner.input_definitions = [["height", "CustomInput"], ["scale", "InputX"]]
	_ok(
		inner.input_definitions == [["height", "CustomInput", 0], ["scale", "InputX", 0]],
		"a function declares its inputs, as [name, type, sub_index]"
	)
	var height: int = inner.create_node(inner.NODE_CUSTOM_INPUT, Vector2.ZERO, 0)
	_ok(inner.get_node_name(height) == "height", "a custom input takes the name of the first definition")
	var twice: int = inner.create_node(inner.NODE_ADD, Vector2.ZERO, 0)
	inner.add_connection(height, 0, twice, 0)
	inner.add_connection(height, 0, twice, 1)
	inner.output_definitions = [["sdf", "OutputSDF"], ["double", "CustomOutput"]]
	_ok(inner.output_definitions == [["sdf", "OutputSDF", 0], ["double", "CustomOutput", 0]], "and its outputs")
	var out: int = inner.create_node(inner.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	var double_out: int = inner.create_node(inner.NODE_CUSTOM_OUTPUT, Vector2.ZERO, 0)
	_ok(
		inner.get_node_name(out).is_empty() and inner.get_node_name(double_out) == "double",
		"a custom output takes the name of the first custom definition"
	)
	inner.add_connection(twice, 0, out, 0)
	inner.add_connection(twice, 0, double_out, 0)

	# `quad`: calls `inner` on its own input. It defines no output: the one its
	# graph has is picked.
	var quad := VoxelGraphFunction.new()
	quad.input_definitions = [["height", "CustomInput"]]
	var quad_height: int = quad.create_node(quad.NODE_CUSTOM_INPUT, Vector2.ZERO, 0)
	var call_inner: int = quad.create_function_node(inner, Vector2.ZERO, 0)
	_ok(call_inner != 0, "a function node is added to another function")
	_ok(
		quad.get_node_input_index(call_inner, "height") == 0
		and quad.get_node_input_index(call_inner, "scale") == 1
		and quad.get_node_output_index(call_inner, "sdf") == 0
		and quad.get_node_output_index(call_inner, "double") == 1,
		"the inputs and outputs of a call are the function's, in its order"
	)
	quad.add_connection(quad_height, 0, call_inner, 0)
	var quad_out: int = quad.create_node(quad.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	quad.add_connection(call_inner, 0, quad_out, 0)

	var call: int = function.create_function_node(quad, Vector2.ZERO, 0)
	_ok(call != 0, "and to the main function")
	_ok(
		function.get_node_type_id(call) == function.NODE_FUNCTION and function.get_node_param(call, 0) == quad,
		"a function node holds the function it calls"
	)
	_ok(
		function.get_node_input_index(call, "height") == 0
		and function.get_node_output_index(call, "sdf") == 0
		and function.get_node_output_index(call, "double") == -1,
		"the inputs and outputs of that call are the function's"
	)
	_ok(function.get_node_default_inputs_autoconnect(call), "the inputs of a call auto-connect")
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	function.add_connection(call, 0, output, 0)
	_ok(_near(generator.compile_and_sample(9.0, 9.0, 9.0), 0.0), "an input of a call that nothing feeds is zero inside")
	function.set_node_default_input_by_name(call, "height", 7.0)
	_ok(_near(generator.compile_and_sample(9.0, 9.0, 9.0), 14.0), "a default of the call goes in, through both functions")

	# A function a call points to is followed, without adding it again:
	# `inner` gains an input, and the call in `quad` shows it.
	inner.input_definitions = [["height", "CustomInput"], ["offset", "CustomInput"], ["scale", "InputX"]]
	_ok(
		quad.get_node_input_index(call_inner, "offset") == 1,
		"a call follows the function it calls when that one changes"
	)
	inner.input_definitions = [["height", "CustomInput"], ["scale", "InputX"]]
	_ok(quad.get_node_input_index(call_inner, "scale") == 1 and quad.get_node_input_index(call_inner, "offset") == -1, "and back")

	# No function calls itself, at any depth.
	var before: Array = [inner.get_node_ids(), quad.get_node_ids(), function.get_node_ids()]
	_ok(inner.create_function_node(inner, Vector2.ZERO, 0) == 0, "no function calls itself")
	_ok(inner.create_function_node(quad, Vector2.ZERO, 0) == 0, "nor one that calls it")
	_ok(quad.create_function_node(function, Vector2.ZERO, 0) == 0, "at any depth")
	_ok(function.create_function_node(null, Vector2.ZERO, 0) == 0, "nor one that is not there")
	_ok(
		[inner.get_node_ids(), quad.get_node_ids(), function.get_node_ids()] == before,
		"and none of them leaves a node behind"
	)
	# Through a parameter it can, and then the graph does not lower.
	quad.set_node_param(call_inner, 0, quad)
	_ok(generator.compile().get("success") == false, "a cycle made through a parameter does not lower")
	quad.set_node_param(call_inner, 0, inner)
	_ok(generator.compile().get("success") == true, "and is gone once the parameter is back")

	# A node that cannot be lowered: a gradient node without its resource.
	var loose: int = function.create_node(function.NODE_FAST_NOISE_GRADIENT_2D, Vector2.ZERO, 0)
	function.set_node_param_null(loose, 0)
	function.remove_connection(call, 0, output, 0)
	function.add_connection(loose, 0, output, 0)
	_ok(
		generator.compile().get("success") == false and int(generator.compile().get("node_id")) == loose,
		"a node that cannot be lowered fails the graph, naming its node"
	)
	function.remove_connection(loose, 0, output, 0)
	function.add_connection(call, 0, output, 0)
	_ok(generator.compile().get("success") == true, "taking it out compiles again")
	_ok(function.get_node_ids().has(loose), "though the node is still there, feeding nothing")

	# A paste copies nodes and wires, under given ids or free ones.
	var target := VoxelGraphFunction.new()
	target.paste_graph_with_pre_generated_ids(inner, PackedInt32Array(), Vector2(5, 5))
	_ok(
		target.get_node_ids() == PackedInt32Array([1, 2, 3, 4])
		and target.get_connections().size() == 4
		and target.get_node_gui_position(1) == Vector2(5, 5),
		"a paste copies every node and wire, moved"
	)
	_ok(
		target.get_node_type_id(1) == target.NODE_CUSTOM_INPUT
		and target.get_node_name(1) == "height"
		and target.get_node_type_id(4) == target.NODE_CUSTOM_OUTPUT,
		"the copy is a function of its own"
	)
	target.paste_graph_with_pre_generated_ids(inner, PackedInt32Array([20, 21, 22, 23]), Vector2.ZERO)
	_ok(target.get_node_ids() == PackedInt32Array([1, 2, 3, 4, 20, 21, 22, 23]), "or under the ids it is given")
	target.paste_graph_with_pre_generated_ids(inner, PackedInt32Array([30, 31]), Vector2.ZERO)
	_ok(target.get_node_ids().size() == 8, "with too few ids, nothing is pasted")
	target.paste_graph_with_pre_generated_ids(inner, PackedInt32Array([1, 21, 22, 23]), Vector2.ZERO)
	_ok(target.get_node_ids().size() == 8, "nor with an id a node has here")


## The graph saves with the generator, and loads back the same.
func graph_data_round_trips() -> void:
	DirAccess.make_dir_recursive_absolute(DIRECTORY)
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var inner := VoxelGraphFunction.new()
	inner.input_definitions = [["height", "CustomInput", 0]]
	var height: int = inner.create_node(inner.NODE_CUSTOM_INPUT, Vector2.ZERO, 0)
	var twice: int = inner.create_node(inner.NODE_ADD, Vector2.ZERO, 0)
	inner.add_connection(height, 0, twice, 0)
	inner.add_connection(height, 0, twice, 1)
	var out: int = inner.create_node(inner.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	inner.add_connection(twice, 0, out, 0)
	var x: int = function.create_node(function.NODE_INPUT_X, Vector2.ZERO, 0)
	var call: int = function.create_function_node(inner, Vector2.ZERO, 0)
	function.set_node_name(call, "twice")
	function.set_node_default_input(call, 0, 3.5)
	var smooth: int = function.create_node(function.NODE_SMOOTHSTEP, Vector2.ZERO, 0)
	function.set_node_param_by_name(smooth, "edge0", 2.0)
	function.set_node_param_by_name(smooth, "edge1", 8.0)
	var expression: int = function.create_node(function.NODE_EXPRESSION, Vector2.ZERO, 0)
	function.set_expression_node_inputs(expression, PackedStringArray(["v", "step"]))
	function.set_node_param(expression, 0, "v + step")
	function.add_connection(call, 0, expression, 0)
	function.add_connection(x, 0, smooth, 0)
	function.add_connection(smooth, 0, expression, 1)
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	function.add_connection(expression, 0, output, 0)
	var probes := [Vector3(0.0, 0.0, 0.0), Vector3(5.0, 1.0, -3.0), Vector3(100.0, 0.0, 0.0)]
	var expected: Array = []
	for probe in probes:
		expected.append(generator.compile_and_sample(probe.x, probe.y, probe.z))
	_ok(_near(expected[0], 7.0) and _near(expected[2], 8.0), "7 plus a smooth step from 2 to 8")

	# `graph_data`: the whole graph in a dictionary.
	var data: Dictionary = generator.graph_data
	_ok(int(data.get("version")) == 2, "graph_data is upstream's format")
	var nodes: Dictionary = data.get("nodes")
	_ok(nodes.has(str(call)) and nodes.get(str(call)).get("type") == "Function", "with the call as a Function node")
	_ok(nodes.get(str(smooth)).get("edge1") == 8.0, "a node's parameters")
	_ok(nodes.get(str(expression)).get("dynamic_inputs") == [["v", 0.0], ["step", 0.0]], "an expression's named inputs")
	var copy := VoxelGeneratorGraph.new()
	copy.graph_data = data
	_ok(copy.get_main_function().get_node_ids() == function.get_node_ids(), "another generator takes it, node for node")
	var same := true
	for index in probes.size():
		var probe: Vector3 = probes[index]
		same = same and _near(copy.compile_and_sample(probe.x, probe.y, probe.z), expected[index])
	_ok(same, "and makes the same thing")
	_ok(
		copy.get_main_function().get_node_param(call, 0) is VoxelGraphFunction
		and copy.get_main_function().get_node_name(call) == "twice",
		"with the function it calls, and its node names"
	)

	# A file: the function a node calls goes along as a sub-resource.
	var path := DIRECTORY + "generator.tres"
	var saved := ResourceSaver.save(generator, path)
	var loaded: Resource = load(path) if saved == OK else null
	_ok(loaded != null, "a generator with a graph saves and loads")
	if loaded != null:
		same = true
		for index in probes.size():
			var probe: Vector3 = probes[index]
			same = same and _near(loaded.compile_and_sample(probe.x, probe.y, probe.z), expected[index])
		_ok(same, "and makes the same thing after")
		_ok(
			loaded.get_main_function().get_node_param(call, 0) is VoxelGraphFunction
			and loaded.get_main_function().get_node_param(smooth, 1) == 8.0,
			"with the function it calls and its parameters"
		)
	# A function of its own saves too, with its definitions.
	inner.output_definitions = [["sdf", "OutputSDF", 0]]
	path = DIRECTORY + "function.tres"
	saved = ResourceSaver.save(inner, path)
	var loaded_function: Resource = load(path) if saved == OK else null
	_ok(
		loaded_function != null
		and loaded_function.input_definitions == [["height", "CustomInput", 0]]
		and loaded_function.output_definitions == [["sdf", "OutputSDF", 0]]
		and loaded_function.get_node_ids() == inner.get_node_ids(),
		"a function saves with its definitions"
	)
	# What cannot be read leaves a function empty, as upstream does.
	var broken := VoxelGraphFunction.new()
	broken.create_node(broken.NODE_INPUT_X, Vector2.ZERO, 0)
	broken.graph_data = {"version": 2, "nodes": {"1": {"type": "Nope"}}, "connections": []}
	_ok(broken.get_node_ids() == PackedInt32Array(), "data that cannot be read leaves a function empty")


## What a generator writes at `pos` into a 16³ block of 32-bit SDF at `origin`.
func _block_value(generator: VoxelGeneratorGraph, pos: Vector3i, origin: Vector3i) -> float:
	var buffer := VoxelBuffer.new()
	buffer.create(16, 16, 16)
	buffer.set_channel_depth(VoxelBuffer.CHANNEL_SDF, VoxelBuffer.DEPTH_32_BIT)
	generator.generate_block(buffer, origin, 0)
	return float(buffer.get_voxel_f(pos.x, pos.y, pos.z, VoxelBuffer.CHANNEL_SDF))


## How the performance tuning properties fill a block. The ground lies at
## `y = 10.25`, so the voxel at `y = 12` is 1.75 from it: beyond the default
## threshold, and within two.
func block_clipping() -> void:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var y: int = function.create_node(function.NODE_INPUT_Y, Vector2.ZERO, 0)
	var ground: int = function.create_node(function.NODE_CONSTANT, Vector2.ZERO, 0)
	# A constant's value is its parameter.
	function.set_node_param(ground, 0, 10.25)
	var below: int = function.create_node(function.NODE_SUBTRACT, Vector2.ZERO, 0)
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	function.add_connection(y, 0, below, 0)
	function.add_connection(ground, 0, below, 1)
	function.add_connection(below, 0, output, 0)

	_ok(
		is_equal_approx(generator.get_sdf_clip_threshold(), 1.5)
		and generator.is_using_subdivision()
		and generator.get_subdivision_size() == 16
		and generator.is_using_xz_caching()
		and not generator.is_debug_clipped_blocks(),
		"the performance tuning starts at upstream's defaults"
	)
	var near: float = _block_value(generator, Vector3i(3, 12, 5), Vector3i.ZERO)
	_ok(_near(near, 1.75), "a block the ground crosses is sampled (%f)" % near)
	var above: float = _block_value(generator, Vector3i(3, 12, 5), Vector3i(0, 32, 0))
	var under: float = _block_value(generator, Vector3i(3, 12, 5), Vector3i(0, -32, 0))
	_ok(
		_near(above, 100.0) and _near(under, -100.0),
		"and one entirely beyond the threshold is one value: air, or matter (%f, %f)" % [above, under]
	)

	generator.set_subdivision_size(4)
	near = _block_value(generator, Vector3i(3, 12, 5), Vector3i.ZERO)
	var grounded: float = _block_value(generator, Vector3i(3, 10, 5), Vector3i.ZERO)
	_ok(
		_near(near, 100.0) and _near(grounded, -0.25),
		"a block divided in sections of 4 has its top row filled as air, and the ground's row sampled (%f, %f)"
		% [near, grounded]
	)
	generator.set_use_subdivision(false)
	near = _block_value(generator, Vector3i(3, 12, 5), Vector3i.ZERO)
	_ok(_near(near, 1.75), "and is sampled whole with the subdivision off (%f)" % near)
	generator.set_use_subdivision(true)
	# Any size is taken, as upstream takes it. Only one the block is a
	# multiple of divides it.
	generator.set_subdivision_size(5)
	near = _block_value(generator, Vector3i(3, 12, 5), Vector3i.ZERO)
	_ok(_near(near, 1.75), "a size the block is not a multiple of divides nothing (%f)" % near)
	generator.set_subdivision_size(1)
	near = _block_value(generator, Vector3i(3, 12, 5), Vector3i.ZERO)
	_ok(_near(near, 100.0), "a size of 1 fills every voxel beyond the threshold (%f)" % near)
	generator.set_subdivision_size(0)
	near = _block_value(generator, Vector3i(3, 12, 5), Vector3i.ZERO)
	_ok(_near(near, 1.75), "and a size below 1 divides nothing (%f)" % near)
	generator.set_subdivision_size(4)

	generator.set_sdf_clip_threshold(2.0)
	near = _block_value(generator, Vector3i(3, 12, 5), Vector3i.ZERO)
	_ok(_near(near, 1.75), "a threshold of 2 reaches the voxel (%f)" % near)
	generator.set_sdf_clip_threshold(1.5)
	near = _block_value(generator, Vector3i(3, 12, 5), Vector3i.ZERO)
	_ok(_near(near, 100.0), "and the default does not (%f)" % near)
	_ok(
		is_equal_approx(generator.get_sdf_clip_threshold(), 1.5) and generator.get_subdivision_size() == 4,
		"each property reads back what it was set to"
	)

	# The block starting right above the ground: its nearest voxel is 0.75 away.
	var lowest: float = _block_value(generator, Vector3i(3, 0, 5), Vector3i(0, 11, 0))
	_ok(_near(lowest, 0.75), "which the default threshold leaves sampled (%f)" % lowest)
	generator.set_sdf_clip_threshold(0.0)
	lowest = _block_value(generator, Vector3i(3, 0, 5), Vector3i(0, 11, 0))
	_ok(_near(lowest, 100.0), "a threshold of 0 still fills what is on one side (%f)" % lowest)
	generator.set_sdf_clip_threshold(-3.0)
	_ok(
		is_equal_approx(generator.get_sdf_clip_threshold(), 0.0),
		"a negative threshold is zero, as in upstream"
	)

	generator.set_sdf_clip_threshold(1.5)
	generator.set_debug_clipped_blocks(true)
	above = _block_value(generator, Vector3i(3, 12, 5), Vector3i(0, 32, 0))
	under = _block_value(generator, Vector3i(3, 12, 5), Vector3i(0, -32, 0))
	_ok(
		_near(above, -100.0) and _near(under, 100.0),
		"debug_block_clipping fills them the other way round (%f, %f)" % [above, under]
	)
	generator.set_debug_clipped_blocks(false)
	generator.set_use_xz_caching(false)
	near = _block_value(generator, Vector3i(3, 12, 5), Vector3i.ZERO)
	grounded = _block_value(generator, Vector3i(3, 10, 5), Vector3i.ZERO)
	above = _block_value(generator, Vector3i(3, 12, 5), Vector3i(0, 32, 0))
	_ok(
		_near(near, 100.0) and _near(grounded, -0.25) and _near(above, 100.0),
		"the XZ cache off gives the same block (%f, %f, %f)" % [near, grounded, above]
	)


## A terrain generates what the graph says, through the main function.
func terrain_generates_from_the_graph() -> void:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var sphere: int = function.create_node(function.NODE_SDF_SPHERE, Vector2.ZERO, 0)
	function.set_node_default_input_by_name(sphere, "radius", 8.0)
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	function.add_connection(sphere, 0, output, 0)

	var terrain: Node3D = ClassDB.instantiate("VoxelTerrain")
	terrain.set_generator(generator)
	var viewer: Node3D = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 32)
	terrain.add_child(viewer)
	add_child(terrain)
	var tool: VoxelToolTerrain = terrain.get_voxel_tool()
	tool.channel = VoxelBuffer.CHANNEL_SDF
	var loaded := false
	for round in SETTLE_ROUNDS:
		for frame in SETTLE_FRAMES:
			await get_tree().process_frame
		if tool.is_area_editable(AABB(Vector3(0, 0, 0), Vector3(4, 4, 4))):
			loaded = true
			break
	_ok(loaded, "the terrain loads around its viewer")
	if loaded:
		var inside: float = tool.get_voxel_f(Vector3i(2, 0, 0))
		var outside: float = tool.get_voxel_f(Vector3i(20, 0, 0))
		var edge: float = tool.get_voxel_f(Vector3i(8, 0, 0))
		_ok(
			_near(inside, -6.0, 1e-3) and absf(edge) < 1e-3,
			"the graph a script built shapes the terrain (%f, %f)" % [inside, edge]
		)
		# Twelve from the sphere is beyond the default threshold: the block
		# is not sampled.
		_ok(_near(outside, 100.0, 1e-3), "and one away from the surface holds air alone (%f)" % outside)
	# A graph that does not lower makes nothing, and says which node.
	var broken := VoxelGeneratorGraph.new()
	var broken_function: VoxelGraphFunction = broken.get_main_function()
	var loose: int = broken_function.create_node(broken_function.NODE_FAST_NOISE_GRADIENT_2D, Vector2.ZERO, 0)
	broken_function.set_node_param_null(loose, 0)
	var broken_output: int = broken_function.create_node(broken_function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	broken_function.add_connection(loose, 0, broken_output, 0)
	var broken_terrain: Node3D = ClassDB.instantiate("VoxelTerrain")
	broken_terrain.set_generator(broken)
	add_child(broken_terrain)
	_ok(broken.compile().get("node_id") == loose, "a graph with a node that does not lower names it")
	terrain.queue_free()
	broken_terrain.queue_free()
	await get_tree().process_frame


## Waits for the terrain to hold the block around `pos`.
func _area_loaded(tool: VoxelToolTerrain, pos: Vector3i) -> bool:
	for attempt in SETTLE_ROUNDS:
		for frame in SETTLE_FRAMES:
			await get_tree().process_frame
		if tool.is_area_editable(AABB(pos, Vector3(1, 1, 1))):
			return true
	return false


## A performance property changed while a terrain runs holds for the blocks
## it generates from then on. Ground at `y = 10.25` again; the viewer reaches
## 16 voxels, so each place it moves to loads blocks never generated before.
func tuning_holds_for_the_terrain() -> void:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var y: int = function.create_node(function.NODE_INPUT_Y, Vector2.ZERO, 0)
	var ground: int = function.create_node(function.NODE_CONSTANT, Vector2.ZERO, 0)
	# A constant's value is its parameter.
	function.set_node_param(ground, 0, 10.25)
	var below: int = function.create_node(function.NODE_SUBTRACT, Vector2.ZERO, 0)
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	function.add_connection(y, 0, below, 0)
	function.add_connection(ground, 0, below, 1)
	function.add_connection(below, 0, output, 0)

	var terrain: Node3D = ClassDB.instantiate("VoxelTerrain")
	terrain.set_generator(generator)
	var viewer: Node3D = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 16)
	terrain.add_child(viewer)
	add_child(terrain)
	var tool: VoxelToolTerrain = terrain.get_voxel_tool()
	tool.channel = VoxelBuffer.CHANNEL_SDF

	# `holds` is what the block under the viewer holds at `y = 12`, once it is
	# loaded, or NAN if it never is.
	var holds := func(place: Vector3i) -> float:
		var pos: Vector3i = place + Vector3i(3, 12, 5)
		if not await _area_loaded(tool, pos):
			return NAN
		return float(tool.get_voxel_f(pos))

	var value: float = await holds.call(Vector3i.ZERO)
	_ok(_near(value, 1.75, 1e-3), "the terrain generates what the graph says (%f)" % value)

	generator.set_subdivision_size(4)
	viewer.position = Vector3(48.0, 0.0, 0.0)
	value = await holds.call(Vector3i(48, 0, 0))
	_ok(_near(value, 100.0, 1e-3), "a subdivision size set while it runs fills the new blocks (%f)" % value)

	generator.set_sdf_clip_threshold(10.0)
	viewer.position = Vector3(-48.0, 0.0, 0.0)
	value = await holds.call(Vector3i(-48, 0, 0))
	_ok(_near(value, 1.75, 1e-3), "a threshold set while it runs reaches the new blocks (%f)" % value)

	generator.set_sdf_clip_threshold(1.5)
	generator.set_debug_clipped_blocks(true)
	viewer.position = Vector3(0.0, 0.0, 48.0)
	value = await holds.call(Vector3i(0, 0, 48))
	_ok(
		_near(value, -100.0, 1e-3),
		"and the debug clipping fills them the other way round (%f)" % value
	)

	generator.set_debug_clipped_blocks(false)
	generator.set_use_subdivision(false)
	viewer.position = Vector3(0.0, 0.0, -48.0)
	value = await holds.call(Vector3i(0, 0, -48))
	_ok(_near(value, 1.75, 1e-3), "the subdivision off samples the new blocks whole (%f)" % value)

	generator.set_use_xz_caching(false)
	viewer.position = Vector3(48.0, 0.0, 48.0)
	value = await holds.call(Vector3i(48, 0, 48))
	_ok(_near(value, 1.75, 1e-3), "and the XZ cache off leaves them the same (%f)" % value)

	terrain.queue_free()
	await get_tree().process_frame


## Wire output `out` of `node` to the only SDF output, in place of what fed it.
## `previous` is what fed it, as `[node, output]`; the new one is returned.
func _feed(function: VoxelGraphFunction, output: int, previous: Array, node: int, out: int) -> Array:
	if previous[0] != output:
		function.remove_connection(previous[0], previous[1], output, 0)
	function.add_connection(node, out, output, 0)
	return [node, out]


## Every node type that takes a noise gives what that noise gives: the port's
## own noise with a gradient warping it, Godot's `FastNoiseLite`, the
## `FastNoise2` resource with its terrace and its remap, a gradient on its own,
## and the spots. And a noise node's range over a box is what the noise gives
## there.
func noise_nodes() -> void:
	var generator := VoxelGeneratorGraph.new()
	var function: VoxelGraphFunction = generator.get_main_function()
	var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
	var points := [
		Vector3(1.5, 2.5, 3.5), Vector3(-70.0, 12.0, 0.5), Vector3(100.0, 3.0, -40.0),
		Vector3(0.25, 0.5, 0.75), Vector3(-512.5, 300.0, 7.0),
	]

	var zn := ZN_FastNoiseLite.new()
	zn.seed = 7
	zn.frequency = 0.05
	zn.noise_type = ZN_FastNoiseLite.TYPE_CELLULAR
	zn.fractal_type = ZN_FastNoiseLite.FRACTAL_RIDGED
	var warp := ZN_FastNoiseLiteGradient.new()
	warp.amplitude = 30.0
	zn.warp_noise = warp
	var node: int = function.create_node(function.NODE_FAST_NOISE_3D, Vector2.ZERO, 0)
	function.set_node_param(node, 0, zn)
	var fed: Array = _feed(function, output, [output, 0], node, 0)
	var worst := 0.0
	for point in points:
		worst = maxf(worst, absf(generator.compile_and_sample(point.x, point.y, point.z) - zn.get_noise_3dv(point)))
	_ok(worst <= 1e-6, "a noise node gives its resource's noise, warped by a gradient (%s)" % String.num_scientific(worst))

	var fast := FastNoiseLite.new()
	fast.seed = 11
	fast.frequency = 0.02
	fast.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	fast.fractal_octaves = 5
	fast.fractal_type = FastNoiseLite.FRACTAL_PING_PONG
	node = function.create_node(function.NODE_NOISE_2D, Vector2.ZERO, 0)
	function.set_node_param(node, 0, fast)
	fed = _feed(function, output, fed, node, 0)
	worst = 0.0
	for point in points:
		worst = maxf(worst, absf(generator.compile_and_sample(point.x, point.y, point.z) - fast.get_noise_2d(point.x, point.z)))
	_ok(worst <= 1e-6, "and Godot's FastNoiseLite, sampled in 2D (%s)" % String.num_scientific(worst))

	var fn2 := FastNoise2.new()
	fn2.seed = 3
	fn2.noise_type = FastNoise2.TYPE_CELLULAR
	fn2.cellular_return_type = FastNoise2.CELLULAR_RETURN_INDEX_0_MUL_1
	fn2.set_remap_enabled(true)
	fn2.set_remap_output_min(0.0)
	fn2.set_remap_output_max(40.0)
	fn2.set_terrace_enabled(true)
	fn2.set_terrace_multiplier(8.0)
	fn2.set_terrace_smoothness(0.3)
	node = function.create_node(function.NODE_FAST_NOISE_2_2D, Vector2.ZERO, 0)
	function.set_node_param(node, 0, fn2)
	fed = _feed(function, output, fed, node, 0)
	worst = 0.0
	for point in points:
		worst = maxf(worst, absf(generator.compile_and_sample(point.x, point.y, point.z) - fn2.sample_2d(point.x, point.z)))
	_ok(worst <= 1e-5, "a FastNoise2 node gives its resource's 2D noise, terrace and remap included (%s)" % String.num_scientific(worst))
	node = function.create_node(function.NODE_FAST_NOISE_2_3D, Vector2.ZERO, 0)
	function.set_node_param(node, 0, fn2)
	fed = _feed(function, output, fed, node, 0)
	worst = 0.0
	for point in points:
		worst = maxf(worst, absf(generator.compile_and_sample(point.x, point.y, point.z) - fn2.sample_3d(point.x, point.y, point.z)))
	_ok(worst <= 1e-5, "and its 3D noise (%s)" % String.num_scientific(worst))

	var gradient := ZN_FastNoiseLiteGradient.new()
	gradient.amplitude = 12.0
	gradient.period = 1.0 / 0.03
	node = function.create_node(function.NODE_FAST_NOISE_GRADIENT_2D, Vector2.ZERO, 0)
	function.set_node_param(node, 0, gradient)
	for axis in 2:
		fed = _feed(function, output, fed, node, axis)
		worst = 0.0
		for point in points:
			var moved: Vector2 = gradient.warp_2d(Vector2(point.x, point.z))
			worst = maxf(worst, absf(generator.compile_and_sample(point.x, point.y, point.z) - moved[axis]))
		_ok(worst <= 1e-5, "a 2D gradient node gives where its resource moves the position, out_%s (%s)" % [["x", "y"][axis], String.num_scientific(worst)])
	node = function.create_node(function.NODE_FAST_NOISE_GRADIENT_3D, Vector2.ZERO, 0)
	function.set_node_param(node, 0, gradient)
	for axis in 3:
		fed = _feed(function, output, fed, node, axis)
		worst = 0.0
		for point in points:
			var moved3: Vector3 = gradient.warp_3d(point)
			worst = maxf(worst, absf(generator.compile_and_sample(point.x, point.y, point.z) - moved3[axis]))
		_ok(worst <= 1e-5, "a 3D gradient node gives it too, out_%s (%s)" % [["x", "y", "z"][axis], String.num_scientific(worst)])

	# A spots node starts with upstream's node defaults, which are not the
	# resource's: a seed of 42, and a radius port that reads 5.
	var spots := ZN_SpotNoise.new()
	spots.seed = 42
	spots.spot_radius = 5.0
	node = function.create_node(function.NODE_SPOTS_2D, Vector2.ZERO, 0)
	fed = _feed(function, output, fed, node, 0)
	var some_spot := 0
	var agree := true
	for index in 4000:
		var at := Vector2(index * 3.7 - 7000.0, (index % 97) * 11.3 - 500.0)
		var value: float = generator.compile_and_sample(at.x, 0.0, at.y)
		agree = agree and is_equal_approx(value, spots.get_noise_2dv(at))
		some_spot += int(value)
	_ok(agree and some_spot > 0, "a spots node gives its resource's spots (%d of 4000 inside one)" % some_spot)

	# The port's noise is Godot's noise, setting for setting: every kind and
	# every fractal (Godot's resource starts with two more octaves and another
	# cellular distance, so all of it is set).
	var zn2 := ZN_FastNoiseLite.new()
	var fast2 := FastNoiseLite.new()
	for resource in [zn2, fast2]:
		resource.seed = 21
		resource.frequency = 0.04
		resource.fractal_octaves = 4
		resource.cellular_distance_function = 0
		resource.cellular_return_type = 3
	worst = 0.0
	for kind in 6:
		for fractal in 4:
			zn2.noise_type = kind
			fast2.noise_type = kind
			zn2.fractal_type = fractal
			fast2.fractal_type = fractal
			for index in 400:
				var at := Vector2(index * 13.7 - 2700.0, index * 3.1 - 600.0)
				worst = maxf(worst, absf(zn2.get_noise_2dv(at) - fast2.get_noise_2dv(at)))
				var at3 := Vector3(at.x, index * 0.75, at.y)
				worst = maxf(worst, absf(zn2.get_noise_3dv(at3) - fast2.get_noise_3dv(at3)))
	_ok(worst <= 1e-6, "ZN_FastNoiseLite is Godot's FastNoiseLite, every kind and fractal (%s)" % String.num_scientific(worst))

	# A gradient is Godot's domain warp: where it moves a position is where
	# Godot's noise samples once its own warp is on. Godot's resource seeds its
	# warp with the noise's own seed, so the gradient takes that one too; and a
	# period of 20 is a frequency both hold in the same bits. A gradient starts
	# from the library's lacunarity and gain (2 and 0.5), where Godot's warp
	# starts from a lacunarity of 6, so both are set on Godot's noise.
	# Godot wraps the C++ the port's engine is, so the two move a position to
	# the same bits, in 2D and in 3D. A Godot built for another target may
	# differ in the last bit, so a small tolerance stays.
	worst = 0.0
	var worst_where := "nowhere"
	var plain := FastNoiseLite.new()
	plain.seed = 8
	plain.frequency = 0.02
	plain.noise_type = FastNoiseLite.TYPE_PERLIN
	for warp_type in 3:
		for warp_fractal in 3:
			for octaves in [1, 3, 6]:
				var gradient2 := ZN_FastNoiseLiteGradient.new()
				gradient2.noise_type = warp_type
				gradient2.seed = 8
				gradient2.period = 20.0
				gradient2.amplitude = 25.0
				gradient2.fractal_type = warp_fractal
				gradient2.fractal_octaves = octaves
				var warped := FastNoiseLite.new()
				warped.seed = 8
				warped.frequency = 0.02
				warped.noise_type = FastNoiseLite.TYPE_PERLIN
				warped.domain_warp_enabled = true
				warped.domain_warp_type = warp_type
				warped.domain_warp_frequency = 0.05
				warped.domain_warp_amplitude = 25.0
				warped.domain_warp_fractal_type = warp_fractal
				warped.domain_warp_fractal_octaves = octaves
				warped.domain_warp_fractal_lacunarity = 2.0
				warped.domain_warp_fractal_gain = 0.5
				for index in 400:
					var at := Vector2(index * 7.3 - 1400.0, index * 2.9 - 500.0)
					var moved: Vector2 = gradient2.warp_2d(at)
					var gap: float = absf(warped.get_noise_2dv(at) - plain.get_noise_2dv(moved))
					var at3 := Vector3(at.x, index * 4.1 - 800.0, at.y)
					var moved3: Vector3 = gradient2.warp_3d(at3)
					var gap3: float = absf(warped.get_noise_3dv(at3) - plain.get_noise_3dv(moved3))
					if gap > worst or gap3 > worst:
						worst = maxf(gap, gap3)
						worst_where = "worst at type %d, fractal %d, octaves %d, in %s" % [warp_type, warp_fractal, octaves, "2D" if gap > gap3 else "3D"]
	_ok(worst <= 1e-5, "ZN_FastNoiseLiteGradient moves a position where Godot's domain warp does, every type and fractal, in 2D and in 3D (%s; %s)" % [String.num_scientific(worst), worst_where])

	# Godot's noise with its warp on, on a node: every warp setting of the
	# resource is read, the fractal's lacunarity and gain included, which
	# Godot's resource does not default to the library's values.
	var warped_node := FastNoiseLite.new()
	warped_node.seed = 5
	warped_node.frequency = 0.03
	warped_node.noise_type = FastNoiseLite.TYPE_VALUE
	warped_node.domain_warp_enabled = true
	warped_node.domain_warp_type = FastNoiseLite.DOMAIN_WARP_BASIC_GRID
	warped_node.domain_warp_frequency = 0.07
	warped_node.domain_warp_amplitude = 40.0
	warped_node.domain_warp_fractal_type = FastNoiseLite.DOMAIN_WARP_FRACTAL_INDEPENDENT
	warped_node.domain_warp_fractal_octaves = 4
	warped_node.domain_warp_fractal_lacunarity = 5.5
	warped_node.domain_warp_fractal_gain = 0.45
	node = function.create_node(function.NODE_NOISE_2D, Vector2.ZERO, 0)
	function.set_node_param(node, 0, warped_node)
	fed = _feed(function, output, fed, node, 0)
	worst = 0.0
	for point in points:
		worst = maxf(worst, absf(generator.compile_and_sample(point.x, point.y, point.z) - warped_node.get_noise_2d(point.x, point.z)))
	node = function.create_node(function.NODE_NOISE_3D, Vector2.ZERO, 0)
	function.set_node_param(node, 0, warped_node)
	fed = _feed(function, output, fed, node, 0)
	for point in points:
		worst = maxf(worst, absf(generator.compile_and_sample(point.x, point.y, point.z) - warped_node.get_noise_3d(point.x, point.y, point.z)))
	_ok(worst <= 1e-6, "and with a fractal domain warp on it, 2D and 3D (%s)" % String.num_scientific(worst))

	# A noise node's range over a box is what the noise gives there.
	var tame := FastNoiseLite.new()
	tame.frequency = 0.004
	node = function.create_node(function.NODE_NOISE_2D, Vector2.ZERO, 0)
	function.set_node_param(node, 0, tame)
	fed = _feed(function, output, fed, node, 0)
	var range: Vector2 = generator.debug_analyze_range(Vector3(5000, 0, -3000), Vector3(5032, 0, -2968))
	_ok(
		is_finite(range.x) and is_finite(range.y) and range.y - range.x < 1.9,
		"a noise node's range over a block is narrower than the whole one (%f, %f)" % [range.x, range.y]
	)
	var within := true
	for index in 200:
		var at3 := Vector3(5000.0 + (index % 20) * 1.6, 0.0, -3000.0 + (index / 20) * 3.0)
		var value3: float = tame.get_noise_2d(at3.x, at3.z)
		within = within and value3 >= range.x and value3 <= range.y
	_ok(within, "and every value in the block lies in it")


## The port's first model of a graph edits the same nodes.
func first_model() -> void:
	var generator := VoxelGeneratorGraph.new()
	var sdf: int = generator.add_node("InputSdf", -1, -1, -1, -1, 0.0)
	var x: int = generator.add_node("InputX", -1, -1, -1, -1, 0.0)
	var y: int = generator.add_node("InputY", -1, -1, -1, -1, 0.0)
	var z: int = generator.add_node("InputZ", -1, -1, -1, -1, 0.0)
	var one: int = generator.add_node("Constant", -1, -1, -1, -1, 1.0)
	var sphere: int = generator.add_node("SdfSphere", x, y, z, one, 0.0)
	var union: int = generator.add_node("Min", sdf, sphere, -1, -1, 0.0)
	var output: int = generator.add_node("OutputSdf", union, -1, -1, -1, 0.0)
	_ok([sdf, x, y, z, one, sphere, union, output] == [0, 1, 2, 3, 4, 5, 6, 7], "add_node numbers its nodes from 0")
	_ok(generator.get_graph_node_count() == 8 and generator.get_node_count() == 8, "eight nodes, by either count")
	var function: VoxelGraphFunction = generator.get_main_function()
	_ok(
		function.get_node_ids() == PackedInt32Array([1, 2, 3, 4, 5, 6, 7, 8])
		and function.get_node_type_id(1) == function.NODE_INPUT_SDF
		and function.get_node_type_id(8) == function.NODE_OUTPUT_SDF
		and function.get_connections().size() == 7,
		"which are the nodes of the main function, one id later, with seven wires"
	)
	_ok(
		not function.get_node_default_inputs_autoconnect(6)
		and is_equal_approx(function.get_node_default_input(6, 3), 1.0),
		"with the first model's rules: no auto-connect, a radius of 1"
	)
	_ok(
		_near(generator.compile_and_sample(0.0, 0.0, 0.0), -1.0)
		and _near(generator.compile_and_sample(0.0, 4.0, 0.0), 0.0)
		and _near(generator.compile_and_sample(0.5, 0.0, 0.0), -0.5),
		"the brush: a unit sphere, over what is there, which reads zero"
	)
	# A node of the typed model counts for the first one.
	var typed: int = function.create_node(function.NODE_COMMENT, Vector2.ZERO, 0)
	_ok(typed == 9 and generator.get_graph_node_count() == 9, "a node added either way is one node")
	function.remove_node(typed)
	_ok(generator.get_graph_node_count() == 8, "and taken out the same way")

	var json: String = generator.get_graph_json()
	var loaded := VoxelGeneratorGraph.new()
	loaded.set_graph_json(json)
	_ok(loaded.get_graph_json() == json, "the interchange reads back what it wrote")
	_ok(
		_near(loaded.compile_and_sample(0.0, 0.0, 0.0), -1.0)
		and _near(loaded.compile_and_sample(0.5, 0.0, 0.0), -0.5),
		"and the graph it read makes the same thing"
	)
	var before: int = loaded.get_graph_node_count()
	loaded.set_graph_json("{\"nodes\":[{\"kind\":\"Nope\"}]}")
	_ok(loaded.get_graph_node_count() == before, "one that cannot be read leaves the graph as it was")
	loaded.clear()
	_ok(loaded.get_graph_node_count() == 0 and loaded.get_graph_json() == "{}", "clear empties the graph")
	_ok(loaded.compile_graph(), "an empty graph compiles, to nothing")

	var waves := VoxelGeneratorGraph.new()
	waves.debug_load_waves_preset()
	_ok(waves.get_graph_node_count() == 9, "the waves preset has its nine nodes")
	_ok(
		_near(waves.compile_and_sample(10.0, 0.0, 0.0), sin(0.1 * 10.0) + cos(0.0))
		and _near(waves.compile_and_sample(0.0, 3.0, 40.0), sin(0.0) + cos(0.1 * 40.0)),
		"and makes sin(0.1 x) + cos(0.1 z)"
	)
	# Where cos(0.1 z) is zero, the preset is sin(0.1 x), which turns negative
	# at x = 10π: the ray finds it a stride past that.
	var hit: float = waves.raycast_sdf_approx(Vector3(20, 0, 5.0 * PI), Vector3(50, 0, 5.0 * PI), 0.1)
	_ok(_near(hit, 10.0 * PI - 20.0, 0.2), "a ray finds where the preset turns negative (%f)" % hit)
	_ok(is_nan(VoxelGeneratorGraph.new().compile_and_sample(0.0, 0.0, 0.0)), "an empty graph samples nothing")
