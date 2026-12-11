extends SceneTree
## Standalone API test: exercises the voxel-gdext #[func] surface from GDScript.
## Runs headless:  godot --headless --script api_test.gd
## Exits with code 0 on success, 1 on any failure.

var failures := 0

func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("  PASS: ", msg)
	else:
		print("  FAIL: ", msg)
		failures += 1

func _init() -> void:
	print("=== voxel-gdext API test ===")

	# 1. Classes are registered under canonical names (matching upstream
	#    godot_voxel C++ names, no GD suffix): VoxelBuffer, VoxelMesherBlocky, etc.
	var classes := [
		"VoxelTerrain", "VoxelViewer",
		"VoxelGeneratorWaves", "VoxelGeneratorFlat",
		"VoxelBuffer", "VoxelMesherBlocky", "VoxelMesherTransvoxel",
		"VoxelStreamMemory", "VoxelColorPalette", "VoxelBoxMover",
		"VoxelGraphFunction", "VoxelInstanceLibraryItem", "VoxelBlockyType",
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
		#    the next idle frame, but this script exits in _init). So here we can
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

	# 8. Name-like properties are registered under their canonical names. gdext
	#    takes a property's name from its Rust field, so a suffixed field would
	#    silently expose the wrong name to GDScript.
	var instance_item: Resource = ClassDB.instantiate("VoxelInstanceLibraryItem")
	instance_item.name = "smoke_item"
	_ok(
		instance_item.get_item_name() == "smoke_item" and instance_item.name == "smoke_item",
		"VoxelInstanceLibraryItem.name round-trips"
	)
	var blocky_type: Resource = ClassDB.instantiate("VoxelBlockyType")
	blocky_type.name = "smoke_type"
	_ok(
		blocky_type.name == "smoke_type",
		"VoxelBlockyType.name round-trips"
	)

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

	print("=== result: %d failure(s) ===" % failures)
	quit(1 if failures > 0 else 0)
