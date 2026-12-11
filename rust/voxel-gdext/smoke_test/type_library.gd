extends Node
## Type library check: blocky types, their attributes and their variants —
## the ids a voxel stores, the lookups by name and by attribute values, the
## rotations baked from the base model, a save and a load, and a terrain
## meshed with the library. Exits with code 0 on success, 1 on any failure.
## (The class was registered with every lookup answering -1 and nothing
## drawn: a library must bake, or say why it does not.)

var failures := 0

## One line of the id map per model of `library_of_types`.
const LINES: PackedStringArray = [
	"air", "stone", "beam[axis=0]", "beam[axis=1]", "beam[axis=2]", "lamp[on=0]", "lamp[on=1]"
]


func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("  PASS: ", msg)
	else:
		print("  FAIL: ", msg)
		failures += 1


func _ready() -> void:
	print("=== voxel-gdext type library test ===")
	await attributes_answer_for_themselves()
	await ids_and_lookups()
	await rotations_and_variants()
	await save_and_load()
	await id_map_text()
	await terrain_meshed_with_types()
	print("=== result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)


func settle(frames: int = 240) -> void:
	for i in frames:
		await get_tree().process_frame


## A bar a voxel long, along Z: turning it shows. A mesh model is drawn
## where its geometry is, so like any such model it is built in the 0..1 box
## of its voxel (a `BoxMesh` alone is centered on the origin, half a voxel
## off).
func bar() -> Resource:
	var box := BoxMesh.new()
	box.size = Vector3(0.25, 0.25, 1.0)
	var arrays: Array = box.get_mesh_arrays()
	var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	for i in vertices.size():
		vertices[i] += Vector3(0.5, 0.5, 0.5)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var model: Resource = VoxelBlockyModelMesh.new()
	model.mesh = mesh
	return model


## The box the vertices of the mesh of one voxel of `value` span.
func one_voxel_mesh(library: Resource, value: int) -> AABB:
	var buffer: VoxelBuffer = VoxelBuffer.new()
	buffer.create(4, 4, 4)
	buffer.set_voxel(value, 2, 2, 2, VoxelBuffer.CHANNEL_TYPE)
	var mesher: Resource = VoxelMesherBlocky.new()
	mesher.library = library
	var mesh: Mesh = mesher.build_mesh(buffer, [], {})
	if mesh == null or mesh.get_surface_count() == 0:
		return AABB()
	var vertices: PackedVector3Array = mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	var box := AABB(vertices[0], Vector3.ZERO)
	for vertex in vertices:
		box = box.expand(vertex)
	return box


## Air, a stone, a bar that may lie along any axis, and a lamp that is on or
## off: four types, seven models.
func library_of_types() -> Resource:
	var library: Resource = VoxelBlockyTypeLibrary.new()
	var air: Resource = VoxelBlockyType.new()
	air.unique_name = &"air"
	var stone: Resource = VoxelBlockyType.new()
	stone.unique_name = &"stone"
	stone.base_model = VoxelBlockyModelCube.new()
	var beam: Resource = VoxelBlockyType.new()
	beam.unique_name = &"beam"
	beam.base_model = bar()
	beam.attributes = [VoxelBlockyAttributeAxis.new()]
	var state: Resource = VoxelBlockyAttributeCustom.new()
	state.attribute_name = &"on"
	state.set_value_name(0, &"off")
	state.set_value_name(1, &"on")
	var lamp: Resource = VoxelBlockyType.new()
	lamp.unique_name = &"lamp"
	lamp.base_model = VoxelBlockyModelCube.new()
	lamp.attributes = [state]
	library.types = [air, stone, beam, lamp]
	return library


# --- The attributes ---------------------------------------------------------------
## The kinds are siblings of `VoxelBlockyAttribute` in this port, so each
## answers the base's questions with upstream's values.
func attributes_answer_for_themselves() -> void:
	print("[attributes]")
	var generic: Resource = VoxelBlockyAttribute.new()
	_ok(
		generic.get_attribute_name() == &"base" and generic.get_value_count() == 1 and generic.get_default_value() == 0 and not generic.is_rotation() and generic.MAX_VALUES == 256,
		"the base: one value, no rotation, as any attribute answers"
	)
	var axis: Resource = VoxelBlockyAttributeAxis.new()
	_ok(axis.get_attribute_name() == &"axis" and axis.get_default_value() == 2, "axis: named axis, Z by default")
	_ok(axis.is_rotation() and axis.get_value_count() == 3 and axis.MAX_VALUES == 256, "axis: a rotation of 3 values")
	_ok(axis.from_vec3(Vector3(1, 5, 0)) == 1, "axis: (1,5,0) is along Y")
	axis.horizontal_only = true
	_ok(axis.from_vec3(Vector3(1, 5, 0)) == 0, "axis: horizontal only ignores Y")
	var rotation: Resource = VoxelBlockyAttributeRotation.new()
	_ok(
		rotation.get_attribute_name() == &"rotation" and rotation.get_value_count() == 24 and rotation.get_default_value() == 0,
		"rotation: 24 values, identity by default"
	)
	# Only the rotations that keep "up" up make a variant, until the roll is
	# enabled: a type with the attribute has that many models, plus air.
	var turning: Resource = VoxelBlockyType.new()
	turning.unique_name = &"turning"
	turning.base_model = bar()
	turning.attributes = [rotation]
	var turned: Resource = VoxelBlockyTypeLibrary.new()
	turned.types = [turning]
	_ok(turned.get_type_count() == 1 and turned._id_map_data.size() == 13, "12 of the 24 rotations are used by default")
	rotation.set_horizontal_roll_enabled(true)
	_ok(turned._id_map_data.size() == 25, "with the roll enabled, a type has all 24 rotations")
	var direction: Resource = VoxelBlockyAttributeDirection.new()
	_ok(
		direction.get_attribute_name() == &"direction" and direction.get_default_value() == 4 and direction.get_value_count() == 6,
		"direction: six sides, -Z by default"
	)
	_ok(
		direction.from_vec3(Vector3(0.2, 0.3, -9.0)) == 4 and direction.from_vec3(Vector3(0, 2, 0)) == 3,
		"direction: from_vec3"
	)
	var custom: Resource = VoxelBlockyAttributeCustom.new()
	_ok(custom.get_value_count() == 2 and not custom.is_rotation(), "custom: two values by default, no rotation")
	custom.attribute_name = &"on"
	custom.set_value_name(1, &"big")
	custom.value_count = 3
	_ok(custom.get_attribute_name() == &"on" and custom.get_value_count() == 3, "custom: named, with 3 values")
	_ok(custom.get("values/1/name") == &"big", "custom: the name of a value is a property")
	custom.value_count = 0
	_ok(custom.get_value_count() == 2, "custom: a value count is at least 2")
	custom.value_count = 1000
	_ok(custom.get_value_count() == 256, "custom: a value count is at most 256")


# --- Ids and lookups --------------------------------------------------------------
func ids_and_lookups() -> void:
	print("[ids and lookups]")
	var library: Resource = library_of_types()
	_ok(library.get_type_count() == 4, "four types")
	_ok(library.get_model_index_default("air") == 0, "air keeps index 0: a voxel nobody wrote into is empty")
	_ok(library.get_model_index_default("stone") == 1, "stone is 1")
	_ok(library.get_model_index_default("beam") == 4, "beam with its default axis is 4")
	_ok(library.get_model_index_default("lamp") == 5, "lamp with its default value is 5")
	_ok(library.get_model_index_default("missing") == -1, "an unknown type is -1")
	_ok(library.get_model_index_single_attribute("beam", 0) == 2, "beam[axis=0]")
	_ok(library.get_model_index_single_attribute("beam", "x") == 2, "beam[axis=x], by the name of the value")
	_ok(library.get_model_index_single_attribute("lamp", true) == 6, "lamp[on=true]")
	_ok(library.get_model_index_with_attributes("lamp", {"on": "on"}) == 6, "lamp[on=on], by the name of the value")
	_ok(library.get_model_index_with_attributes("beam", {"axis": "y"}) == 3, "beam[axis=y], by dictionary")
	_ok(library.get_model_index_with_attributes("beam", {"axis": 1}) == 3, "beam[axis=1], by dictionary")
	var described: Array = library.get_type_name_and_attributes_from_model_index(3)
	_ok(described.size() == 2 and described[0] == &"beam" and described[1] == {"axis": 1}, "index 3 is beam, with axis 1")
	_ok(library.get_type_name_and_attributes_from_model_index(99).is_empty(), "an index out of range tells nothing")
	_ok(library.has_type(1) and not library.has_type(0), "stone bakes to a model, air does not")
	_ok(
		library.get_type_from_name("lamp") != null and library.get_type_from_name("missing") == null,
		"get_type_from_name"
	)
	_ok(library.get_materials().size() >= 1, "the bake indexes a material")
	_ok(
		library.get_type_from_name("beam").get_rotation_attribute() != null and library.get_type_from_name("stone").get_rotation_attribute() == null,
		"the rotation attribute of a type"
	)
	_ok(one_voxel_mesh(library, 0).size == Vector3.ZERO, "air has no geometry")

	# A library with no type called air still keeps 0 empty.
	var solid: Resource = VoxelBlockyTypeLibrary.new()
	var rock: Resource = VoxelBlockyType.new()
	rock.unique_name = &"rock"
	rock.base_model = VoxelBlockyModelCube.new()
	solid.types = [rock]
	_ok(solid.get_model_index_default("rock") == 1, "a library with no air: rock is 1, and 0 stays empty")


# --- Rotations and variants -------------------------------------------------------
func rotations_and_variants() -> void:
	print("[rotations and variants]")
	var library: Resource = library_of_types()
	var along_z := one_voxel_mesh(library, 4)
	var along_x := one_voxel_mesh(library, 2)
	var along_y := one_voxel_mesh(library, 3)
	_ok(along_z.size.is_equal_approx(Vector3(0.25, 0.25, 1)), "the bar is along Z by default")
	_ok(along_x.size.is_equal_approx(Vector3(1, 0.25, 0.25)), "axis=x turns it along X")
	_ok(along_y.size.is_equal_approx(Vector3(0.25, 1, 0.25)), "axis=y turns it along Y")

	# A model of its own for one variant.
	var beam: Resource = library.get_type_from_name("beam")
	var tall: Resource = VoxelBlockyModelCube.new()
	tall.height = 0.75
	beam.set_variant_model([&"axis", 1], tall)
	var own := one_voxel_mesh(library, 3)
	_ok(own.size.is_equal_approx(Vector3(1, 0.75, 1)), "a variant with a model of its own keeps it: %s" % own)
	var data: Array = beam._variant_models_data
	_ok(data.size() == 1 and data[0][0] == [&"axis", 1] and data[0][1] == tall, "the variant is `[key, model]`")
	_ok(
		one_voxel_mesh(library, 2).size.is_equal_approx(Vector3(1, 0.25, 0.25)),
		"the other variants still turn the base model"
	)

	# A direction turns a model to face a side: six values, each a model.
	# A ray straight down the bar hits nothing, so the checks go by the box.
	var facing: Resource = VoxelBlockyTypeLibrary.new()
	var board: Resource = VoxelBlockyType.new()
	board.unique_name = &"board"
	board.base_model = bar()
	board.attributes = [VoxelBlockyAttributeDirection.new()]
	facing.types = [board]
	# Models take slots in the order of the values, -x first: so -z, the
	# default, is the fifth, and +z the last.
	_ok(facing.get_model_index_default("board") == 5, "a type with a direction: its default, -z, is the fifth model")
	_ok(facing.get_model_index_with_attributes("board", {"direction": "+y"}) == 4, "direction +y is the fourth, by the name of the value")
	var up := one_voxel_mesh(facing, 4)
	_ok(up.size.is_equal_approx(Vector3(0.25, 1, 0.25)), "direction=+y stands the bar up: %s" % up)
	_ok(facing.get_type_name_and_attributes_from_model_index(6) == [&"board", {"direction": 5}], "and +z is the last")


# --- Save and load ----------------------------------------------------------------
func save_and_load() -> void:
	print("[save and load]")
	var library: Resource = library_of_types()
	var beam: Resource = library.get_type_from_name("beam")
	var tall: Resource = VoxelBlockyModelCube.new()
	tall.height = 0.75
	beam.set_variant_model([&"axis", 1], tall)
	var path := "user://type_library.tres"
	_ok(ResourceSaver.save(library, path) == OK, "the library saves")
	var loaded: Resource = load(path)
	DirAccess.remove_absolute(path)
	_ok(loaded._id_map_data == PackedStringArray(LINES), "the id map comes back")
	_ok(
		loaded.get_model_index_default("beam") == 4 and loaded.get_model_index_with_attributes("beam", {"axis": "x"}) == 2,
		"the lookups agree after a load"
	)
	var loaded_beam: Resource = loaded.get_type_from_name("beam")
	_ok(
		loaded_beam.get_base_model() != null and loaded_beam.get_attributes().size() == 1,
		"a type keeps its model and its attributes"
	)
	_ok(loaded_beam._variant_models_data.size() == 1, "the variant of a type comes back")
	_ok(
		one_voxel_mesh(loaded, 3).size.is_equal_approx(Vector3(1, 0.75, 1)),
		"the loaded library bakes the same model for the variant"
	)
	_ok(one_voxel_mesh(loaded, 2).size.is_equal_approx(Vector3(1, 0.25, 0.25)), "and the same turn for the others")


# --- The id map as text -----------------------------------------------------------
func id_map_text() -> void:
	print("[id map text]")
	var library: Resource = library_of_types()
	_ok(library._id_map_data == PackedStringArray(LINES), "one line per model: %s" % [library._id_map_data])
	var fresh: Resource = VoxelBlockyTypeLibrary.new()
	var json: String = library.serialize_id_map_to_json()
	_ok(fresh.load_id_map_from_json(json) and fresh._id_map_data == PackedStringArray(LINES), "JSON round trip")
	_ok(not fresh.load_id_map_from_json(json), "a map that is not empty is not overwritten")
	_ok(
		fresh.get_type_name_and_attributes_from_model_index(2) == [&"beam", {"axis": 0}],
		"a loaded map tells what an index is"
	)
	var from_json: Resource = VoxelBlockyTypeLibrary.new()
	_ok(from_json.load_id_map_from_json('{"map": ["stone", null, "beam[axis=1]"]}'), "JSON with a free slot")
	_ok(from_json._id_map_data == PackedStringArray(["stone", "", "beam[axis=1]"]), "null is a free slot")
	_ok(from_json.serialize_id_map_to_string_array() == from_json._id_map_data, "serialize_id_map_to_string_array")
	var bad: Resource = VoxelBlockyTypeLibrary.new()
	_ok(
		not bad.load_id_map_from_string_array(PackedStringArray(["stone[-axis=1]"])),
		"a malformed line is refused"
	)
	_ok(bad._id_map_data.is_empty(), "and leaves no map behind")
	var text: Resource = VoxelBlockyTypeLibrary.new()
	_ok(text.load_id_map_from_string_array(PackedStringArray(["stone", "beam[axis=1]", ""])), "a string array loads")
	_ok(
		text.get_type_name_and_attributes_from_model_index(1) == [&"beam", {"axis": 1}] and text.get_type_name_and_attributes_from_model_index(2).is_empty(),
		"and tells its indices"
	)


# --- A terrain meshed with the library --------------------------------------------
func flat_generator(value: int) -> Resource:
	var generator: Resource = VoxelGeneratorFlat.new()
	generator.channel = VoxelBuffer.CHANNEL_TYPE
	generator.voxel_type = value
	generator.height = 8.0
	return generator


## The highest vertex of the mesh of the block at `block`, or null when it
## has none.
func block_top(terrain: Node3D, block: Vector3i) -> Variant:
	for child in terrain.get_children():
		if child is MeshInstance3D and child.mesh != null and child.mesh.get_surface_count() > 0 and child.position.is_equal_approx(block * 16.0):
			var top := -INF
			for vertex in child.mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]:
				top = maxf(top, vertex.y)
			return top
	return null


func terrain_meshed_with_types() -> void:
	print("[terrain]")
	var library: Resource = library_of_types()
	var mesher: Resource = VoxelMesherBlocky.new()
	mesher.library = library
	var terrain: Node3D = VoxelTerrain.new()
	terrain.mesher = mesher
	terrain.generator = flat_generator(library.get_model_index_default("stone"))
	var viewer: Node3D = VoxelViewer.new()
	viewer.view_distance = 32
	terrain.add_child(viewer)
	add_child(terrain)
	await settle()
	var vertices := 0
	var blocks := 0
	for child in terrain.get_children():
		if child is MeshInstance3D and child.mesh != null and child.mesh.get_surface_count() > 0:
			blocks += 1
			vertices += child.mesh.surface_get_array_len(0)
	_ok(blocks > 0 and vertices > 0, "a terrain meshed with the type library: %d blocks, %d vertices" % [blocks, vertices])
	_ok(is_equal_approx(block_top(terrain, Vector3i.ZERO), 8.0), "its ground reaches y=8")

	# Placing variants: the lamp that is on, and a bar standing up.
	var voxel_tool: VoxelToolTerrain = terrain.get_voxel_tool()
	voxel_tool.set_voxel(Vector3i(1, 9, 1), library.get_model_index_with_attributes("lamp", {"on": 1}))
	voxel_tool.set_voxel(Vector3i(3, 9, 3), library.get_model_index_with_attributes("beam", {"axis": 1}))
	await settle()
	var top: Variant = block_top(terrain, Vector3i.ZERO)
	_ok(is_equal_approx(top, 10.0), "the block now reaches y=10: the lamp and the standing bar: %s" % top)
	# The ray tells the voxel it hit and how far the surface was.
	var hit: VoxelRaycastResult = voxel_tool.raycast(Vector3(1.5, 12.0, 1.5), Vector3.DOWN, 6.0, 0xFFFFFFFF)
	_ok(
		hit != null and hit.position == Vector3i(1, 9, 1) and is_equal_approx(hit.distance, 2.0),
		"the lamp that is on is there to hit: %s" % [hit.position if hit != null else null]
	)

	# Editing a model reaches the next bake of the library. (A terrain reads
	# its mesher when it becomes ready; this one keeps the meshes it built.)
	var ground_model: Resource = library.get_type_from_name("stone").get_base_model()
	ground_model.height = 0.5
	var halved := one_voxel_mesh(library, 1)
	_ok(halved.size.is_equal_approx(Vector3(1, 0.5, 1)), "editing a model reaches the library's next bake: %s" % halved)
	terrain.queue_free()
	await settle(5)
