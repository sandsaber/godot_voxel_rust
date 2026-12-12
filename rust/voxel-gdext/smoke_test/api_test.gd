extends Node
## API test: exercises the voxel-gdext #[func] surface from GDScript.
## Run as a scene so Godot loads the project GDExtension first.
## Exits with code 0 on success, 1 on any failure.

var failures := 0

func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("  PASS: ", msg)
	else:
		print("  FAIL: ", msg)
		failures += 1

func _ready() -> void:
	print("=== voxel-gdext API test ===")

	# 1. Classes are registered under canonical names (matching upstream
	#    godot_voxel C++ names, no GD suffix): VoxelBuffer, VoxelMesherBlocky, etc.
	var classes := [
		"VoxelTerrain", "VoxelViewer",
		"VoxelGeneratorWaves", "VoxelGeneratorFlat",
		"VoxelBuffer", "VoxelMesherBlocky", "VoxelMesherTransvoxel",
		"VoxelStreamMemory", "VoxelColorPalette", "VoxelBoxMover",
		"VoxelGraphFunction", "VoxelInstanceLibraryItem", "VoxelBlockyType",
		"VoxelInstancer",
	]
	var missing := 0
	for c in classes:
		var exists: bool = ClassDB.class_exists(c)
		if not exists:
			missing += 1
			print("  FAIL: ", c, " class NOT registered")
	_ok(missing == 0, "%d/%d expected classes registered" % [classes.size() - missing, classes.size()])

	# 2. Instantiate a terrain and inspect its #[func] API.
	var terrain := ClassDB.instantiate("VoxelTerrain") as Node
	_ok(terrain != null, "VoxelTerrain instantiated")
	if terrain:
		var v: String = terrain.get_version()
		_ok(v.length() > 0, "get_version() returns '%s'" % v)
		_ok(int(terrain.get_lod_count()) >= 1, "get_lod_count() >= 1 (got %d)" % int(terrain.get_lod_count()))

		# 3. Assign a generator resource (wires up the generator property).
		var gen := ClassDB.instantiate("VoxelGeneratorWaves") as Resource
		_ok(gen != null, "VoxelGeneratorWaves instantiated")
		if gen:
			terrain.set_generator(gen)
			var got = terrain.get_generator()
			_ok(got != null, "set_generator/get_generator round-trips resource")

		# 4. Voxel read/write API (edition surface). NOTE: set_voxel_sdf returns
		#    false and get_voxel_sdf returns 0.0 until the terrain's _ready() has
		#    run (which initialises the core). _ready() does NOT fire
		#    synchronously from add_child in a SceneTree --script run (it runs on
		#    the next idle frame, but this script exits in _ready). So here we can
		#    only assert the *honest* not-ready behaviour; the real edit path is
		#    exercised in runtime_scene.tscn, which pumps real frames.
		var set_ok = bool(terrain.set_voxel_sdf(0, 0, 0, -1.0))
		var sdf = float(terrain.get_voxel_sdf(0, 0, 0))
		_ok(set_ok == false and sdf == 0.0,
			"set/get_voxel_sdf correctly report not-ready before _ready (set=%s sdf=%f)" % [set_ok, sdf])
		_ok(
			terrain.has_method("flush_pending_saves")
			and bool(terrain.flush_pending_saves()) == false,
			"flush_pending_saves() is registered and safely reports not-ready"
		)

		# 5. Bounds querying: the node's setting, rounded outwards to whole data
		#    blocks, and at least one data block wide on each axis. It is the
		#    volume the terrain streams within once ready.
		terrain.set_bounds(AABB(Vector3(-10.2, 0.0, 5.7), Vector3(20.4, 30.0, 10.0)))
		var bounds: AABB = terrain.get_bounds()
		_ok(
			bounds.position == Vector3(-16.0, 0.0, 0.0)
			and bounds.size == Vector3(32.0, 32.0, 32.0),
			"get_bounds() returns the assigned bounds snapped to data blocks (got %s)" % bounds
		)

		# 6. Collision/material properties round-trip.
		terrain.set_generate_collision(true)
		_ok(bool(terrain.get_generate_collision()) == true, "generate_collision round-trips true")
		var mat := StandardMaterial3D.new()
		terrain.set_material_override(mat)
		_ok(terrain.get_material_override() == mat, "material_override round-trips resource")

		terrain.queue_free()

	# 7. A pure-data resource: VoxelBuffer allocate + write/read a voxel.
	var buf: RefCounted = ClassDB.instantiate("VoxelBuffer")
	_ok(buf != null, "VoxelBuffer instantiated")
	if buf:
		buf.create(16, 16, 16)
		# Canonical order: value first, channel last and optional.
		buf.set_voxel(7, 0, 0, 0)
		var iv = buf.get_voxel(0, 0, 0)
		_ok(int(iv) == 7, "VoxelBuffer set_voxel/get_voxel round-trips (got %d)" % int(iv))
		buf.set_block_metadata("chunk")
		_ok(str(buf.get_block_metadata()) == "chunk", "VoxelBuffer block metadata round-trips")
		buf.set_voxel_metadata(Vector3i(1, 2, 3), 42)
		_ok(int(buf.get_voxel_metadata(Vector3i(1, 2, 3))) == 42, "VoxelBuffer voxel metadata round-trips")
		buf.set_voxel_metadata(Vector3i(1, 2, 3), null)
		_ok(buf.get_voxel_metadata(Vector3i(1, 2, 3)) == null, "VoxelBuffer set_voxel_metadata(null) drops the entry")
		buf.set_voxel_metadata(Vector3i(4, 5, 6), "kept")
		buf.clear_voxel_metadata()
		_ok(
			buf.get_voxel_metadata(Vector3i(4, 5, 6)) == null and str(buf.get_block_metadata()) == "chunk",
			"VoxelBuffer clear_voxel_metadata erases voxel values and keeps the block value"
		)

	# 8. Name-like properties: `VoxelInstanceLibraryItem.name` is the
	# upstream property (with `set_item_name`/`get_item_name` accessors) and
	# `VoxelBlockyType.unique_name` its canonical counterpart. A
	# `VoxelGraphFunction` has no name of its own upstream; its nodes have.
	var graph_function: Resource = ClassDB.instantiate("VoxelGraphFunction")
	_ok(graph_function != null, "VoxelGraphFunction instantiated")
	if graph_function:
		var graph_node: int = graph_function.create_node(graph_function.NODE_INPUT_X, Vector2.ZERO, 0)
		graph_function.set_node_name(graph_node, "smoke_node")
		_ok(
			graph_node == 1 and graph_function.get_node_name(graph_node) == "smoke_node",
			"VoxelGraphFunction names a node it created"
		)
		_ok(
			graph_function.has_method("get_main_function") == false and graph_function.has_signal("node_name_changed"),
			"VoxelGraphFunction registers its signal, and no method of the generator"
		)
	var instance_item: Resource = ClassDB.instantiate("VoxelInstanceLibraryItem")
	_ok(instance_item != null, "VoxelInstanceLibraryItem instantiated")
	if instance_item:
		instance_item.set_item_name("smoke_item")
		_ok(
			instance_item.get_item_name() == "smoke_item" and instance_item.name == "smoke_item",
			"VoxelInstanceLibraryItem name round-trips via its property and accessors"
		)
	var blocky_type: Resource = ClassDB.instantiate("VoxelBlockyType")
	_ok(blocky_type != null, "VoxelBlockyType instantiated")
	if blocky_type:
		blocky_type.set_unique_name(&"smoke_type")
		_ok(blocky_type.get_unique_name() == &"smoke_type", "VoxelBlockyType unique name round-trips via class accessors")

	# 9. Canonical property names are visible to GDScript on every class that
	#    had them registered under a Rust-specific name.
	var expected := {
		"VoxelTerrain": [
			"area_edit_notification_enabled", "block_enter_notification_enabled",
			"debug_draw_enabled", "debug_draw_shadow_occluders",
			"debug_draw_visual_and_collision_blocks", "debug_draw_volume_bounds",
			"debug_draw_voxel_metadata", "use_gpu_generation",
			"generate_collisions", "material_override",
		],
		"VoxelLodTerrain": [
			"lod_count", "lod_distance", "material", "debug_draw_enabled",
			"debug_draw_octree_nodes", "debug_draw_voxel_metadata",
			"debug_draw_viewer_clipboxes",
		],
		"VoxelRaycastResult": ["normal", "position", "previous_position"],
		"VoxelBlockyLibrary": ["models"],
		"VoxelBlockyTypeLibrary": ["_id_map_data"],
		"VoxelColorPalette": ["colors", "data"],
		"VoxelFormat": ["_data"],
		"VoxelStreamMemory": ["compression_mode", "save_generator_output"],
		"VoxelToolBuffer": ["value", "channel", "mode", "eraser_value", "sdf_scale"],
	}
	for voxel_class in expected:
		var instance: Object = ClassDB.instantiate(voxel_class)
		if instance == null:
			_ok(false, "%s instantiated for property checks" % voxel_class)
			continue
		var registered := {}
		for property in instance.get_property_list():
			registered[property.name] = true
		var absent: Array[String] = []
		for property_name in expected[voxel_class]:
			if not registered.has(property_name):
				absent.append(property_name)
		_ok(
			absent.is_empty(),
			"%s registers its canonical properties%s" % [voxel_class, "" if absent.is_empty() else " (absent %s)" % ", ".join(absent)]
		)
		if instance is Node:
			instance.free()

	# 10. Scene-item instancing: a scene-typed item spawns real Node3D children
	#    per instance (R5), with type flipping and root validation.
	var instancer := ClassDB.instantiate("VoxelInstancer") as Node
	_ok(instancer != null, "VoxelInstancer instantiated")
	if instancer:
		add_child(instancer)
		var item_index := int(instancer.add_item("trees", 1.0, 1.0, 1.0))
		_ok(item_index == 0, "VoxelInstancer.add_item returns index 0")

		# Build a PackedScene whose root is a Node3D, and one whose root is a
		# plain Node (must be rejected).
		var good_root := Node3D.new()
		var good_scene := PackedScene.new()
		var pack_ok := good_scene.pack(good_root)
		good_root.free()
		_ok(pack_ok == OK, "Node3D-rooted helper scene packs")
		var bad_root := Node.new()
		var bad_scene := PackedScene.new()
		bad_scene.pack(bad_root)
		bad_root.free()

		instancer.set_item_scene(item_index, bad_scene)
		_ok(instancer.get_item_scene(item_index) == null,
			"set_item_scene rejects a non-Node3D scene root")
		instancer.set_item_scene(item_index, good_scene)
		_ok(instancer.get_item_scene(item_index) == good_scene,
			"set_item_scene/get_item_scene round-trip")

		var count := int(instancer.scatter_test(4))
		_ok(count == 4, "scatter_test returns 4 (got %d)" % count)
		# Assert by class and transform, not node names (naming is an
		# implementation detail): scatter_test places instances at x = 0..3.
		var scene_children := 0
		var positions := {}
		for child in instancer.get_children():
			if child is Node3D:
				scene_children += 1
				positions[int(roundf(child.position.x))] = true
		_ok(scene_children == 4,
			"scene item spawns one real Node3D per instance (got %d)" % scene_children)
		_ok(
			positions.has(0) and positions.has(1) and positions.has(2) and positions.has(3),
			"scene instances are placed at their scatter positions (x set: %s)" % str(positions.keys())
		)

		# Assigning a mesh flips the item back to MultiMesh and clears the scene.
		var mesh := BoxMesh.new()
		instancer.set_item_mesh(item_index, mesh)
		_ok(instancer.get_item_scene(item_index) == null,
			"set_item_mesh clears the scene slot")
		_ok(int(instancer.scatter_test(2)) == 2, "MultiMesh path still scatters after the flip")

		instancer.queue_free()

	# 11. FastNoise2.generate_image fills an uncompressed Image with
	#     grayscale noise pixels (R9 smoke coverage).
	fastnoise2_generate_image_writes_pixels()

	# 12. VoxelBlockSerializer round-trips a VoxelBuffer through an
	#     LZ4-compressed PackedByteArray (R9 smoke coverage: pinned static API).
	block_serializer_round_trips_bytes()
	properties_reach_the_inspector_or_a_file()


	# 13. A property declares the setter and getter Godot calls for it. A
	#     script written against upstream calls them by name, so they must be
	#     the names upstream binds, whatever the Rust functions are called.
	#     (`api/compare_upstream.py` checks them all; these are the ones a
	#     port once named otherwise.)
	var upstream_accessors := [
		["VoxelTerrain", "is_automatic_loading_enabled"],
		["VoxelTerrain", "set_automatic_loading_enabled"],
		["VoxelTerrain", "set_mesh_block_size"],
		["VoxelTerrain", "get_generator_use_gpu"],
		["VoxelTerrain", "set_generator_use_gpu"],
		["VoxelLodTerrain", "debug_get_draw_shadow_occluders"],
		["VoxelLodTerrain", "debug_set_draw_shadow_occluders"],
		["VoxelBlockyModel", "get_color"],
		["VoxelBlockyModel", "set_color"],
		["VoxelInstanceLibraryMultiMeshItem", "_get_mesh_lod0"],
		["VoxelInstanceLibraryMultiMeshItem", "_set_mesh_lod3"],
		["VoxelInstanceLibraryMultiMeshItem", "_get_mesh_lod1_distance_ratio"],
		["VoxelInstanceLibraryMultiMeshItem", "_set_mesh_lod_distance_ratios"],
	]
	var unnamed := []
	for entry: Array in upstream_accessors:
		if not ClassDB.class_has_method(entry[0], entry[1], true):
			unnamed.append("%s.%s" % [entry[0], entry[1]])
	_ok(
		unnamed.is_empty(),
		"properties answer to the accessors upstream binds (%d checks)" % upstream_accessors.size()
		if unnamed.is_empty() else
		"accessors upstream binds are missing: %s" % str(unnamed))

	print("=== result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)

## FastNoise2.generate_image must write grayscale noise into an uncompressed
## image: pixels change from a sentinel fill and stay gray (r == g == b).
func fastnoise2_generate_image_writes_pixels() -> void:
	var noise := ClassDB.instantiate("FastNoise2") as Resource
	_ok(noise != null, "FastNoise2 instantiated")
	if noise == null:
		return
	noise.set_seed(20260819)
	var img := Image.create_empty(16, 16, false, Image.FORMAT_RGBA8)
	var sentinel := Color(1.0, 0.0, 1.0, 1.0)
	img.fill(sentinel)
	noise.generate_image(img, false)
	var c: Color = img.get_pixel(0, 0)
	_ok(c != sentinel, "generate_image wrote pixel (0,0) (got %s)" % str(c))
	_ok(c.r == c.g and c.g == c.b, "written pixel is grayscale (r==g==b)")

## VoxelBlockSerializer's pinned static API must round-trip a buffer through
## an LZ4-compressed PackedByteArray: serialize produces non-empty bytes and
## deserializing them into a fresh buffer restores the written voxel.
func block_serializer_round_trips_bytes() -> void:
	var buf: RefCounted = ClassDB.instantiate("VoxelBuffer")
	_ok(buf != null, "VoxelBuffer instantiated for serialization")
	if buf == null:
		return
	buf.create(8, 8, 8)
	# Canonical order: value first, channel last and optional.
	buf.set_voxel(5, 2, 3, 4)

	var data: PackedByteArray = VoxelBlockSerializer.serialize_to_byte_array(buf, 1)
	_ok(data.size() > 0,
		"serialize_to_byte_array(LZ4) returns non-empty bytes (got %d)" % data.size())

	var restored: RefCounted = ClassDB.instantiate("VoxelBuffer")
	VoxelBlockSerializer.deserialize_from_byte_array(data, restored, true)
	var value = restored.get_voxel(2, 3, 4, 0)
	_ok(int(value) == 5,
		"deserialize_from_byte_array restores the voxel (got %d)" % int(value))


## A property the extension declares reaches the inspector, a file, or
## both. A gdext `#[var]` alone has usage NONE: it does neither, which once
## hid every setting of every class from the editor and from saved scenes.
## Upstream's deliberate exceptions (saved-only data, editor-only debug
## switches) and its hints hold here too.
func properties_reach_the_inspector_or_a_file() -> void:
	var hidden := []
	var checked := 0
	var types: PackedStringArray = ClassDB.get_class_list()
	for type in types:
		if int(ClassDB.class_get_api_type(type)) != ClassDB.API_EXTENSION:
			continue
		for p in ClassDB.class_get_property_list(type, true):
			var usage := int(p.usage)
			if (usage & PROPERTY_USAGE_GROUP) != 0:
				continue # a heading, not a property
			checked += 1
			if (usage & (PROPERTY_USAGE_EDITOR | PROPERTY_USAGE_STORAGE)) == 0:
				hidden.append("%s.%s" % [type, p.name])
	_ok(hidden.is_empty(), "%d declared properties are shown in the inspector or saved (%s)" % [checked, hidden])
	_ok(checked > 400, "every class takes part (%d properties)" % checked)

	var viewer := ClassDB.class_get_property_list("VoxelViewer", true)
	_ok(_has_usage(viewer, "view_distance", PROPERTY_USAGE_EDITOR | PROPERTY_USAGE_STORAGE), "a viewer's view distance is both shown and saved")
	var terrain := ClassDB.class_get_property_list("VoxelTerrain", true)
	_ok(_hint(terrain, "collision_layer") == [PROPERTY_HINT_LAYERS_3D_PHYSICS, ""], "a terrain's collision layer is a 3D physics layers field")
	_ok(_hint(terrain, "gi_mode") == [PROPERTY_HINT_ENUM, "Disabled,Static (VoxelGI/SDFGI/LightmapGI),Dynamic (VoxelGI only)"], "its GI mode a dropdown with upstream's items")
	_ok(_hint(terrain, "generator") == [PROPERTY_HINT_RESOURCE_TYPE, "Resource"], "and its generator a resource field")
	_ok(_has_usage(terrain, "debug_draw_enabled", PROPERTY_USAGE_EDITOR), "debug drawing is shown but not saved, as upstream")
	_ok(not _has_usage(terrain, "debug_draw_enabled", PROPERTY_USAGE_STORAGE), "and stays out of scenes")
	var format := ClassDB.class_get_property_list("VoxelFormat", true)
	_ok(_has_usage(format, "_data", PROPERTY_USAGE_STORAGE), "a format is saved through its data")
	_ok(not _has_usage(format, "_data", PROPERTY_USAGE_EDITOR), "which the inspector leaves alone")
	_ok(_hint(format, "type_depth") == [PROPERTY_HINT_ENUM, "8bit,16bit,32bit"], "while its channel depths are dropdowns")
	# The headings sit where upstream puts its groups, ahead of the properties.
	var names := []
	for p in terrain:
		names.append(p.name)
	_ok(names.find("Bounds") != -1 and names.find("Bounds") < names.find("bounds") and names.find("Collisions") < names.find("generate_collisions"), "a terrain's properties are grouped as upstream groups them")
	# Dynamic properties are listed by the instance only.
	var cube: Resource = ClassDB.instantiate("VoxelBlockyModelCube")
	_ok(_is_saved(cube, "tile_top") and _is_saved(cube, "material_override_0"), "a cube's dynamic `tile_top` and `material_override_0` are saved with it")


func _has_usage(properties: Array, name: String, flag: int) -> bool:
	for p in properties:
		if p.name == name:
			return (int(p.usage) & flag) == flag
	return false


func _hint(properties: Array, name: String) -> Array:
	for p in properties:
		if p.name == name:
			return [int(p.hint), String(p.hint_string)]
	return []


func _is_saved(object: Object, name: String) -> bool:
	for p in object.get_property_list():
		if p.name == name:
			return (int(p.usage) & PROPERTY_USAGE_STORAGE) != 0
	return false
