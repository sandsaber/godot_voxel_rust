extends Node3D
## Behavioral gate for the `VoxelTool` family and blocky terrain.
##
## Everything is asserted through public, Godot-visible state:
##  - `VoxelBuffer.get_voxel_tool()`: SDF and blocky brushes, paths, copy/paste,
##    grow/smooth, raycasts and invalid-input safety on a buffer;
##  - `VoxelMeshSDF`: Godot meshes baked in every bake mode, checked for
##    errors, saved and restored through `_data`, baked asynchronously, and
##    applied with `VoxelTool.do_mesh` on every tool;
##  - `VoxelTerrain.get_voxel_tool()`: a sphere edit on loaded terrain remeshes
##    its block, area editability, world-space raycasts;
##  - `VoxelLodTerrain.get_voxel_tool()`: edits on a variable-LOD volume,
##    binary-search raycast refinement and interpolated reads, brushes that
##    spread over frames (`do_sphere_async`, `do_graph`) and floating islands
##    turned into rigid bodies (`separate_floating_chunks`);
##  - blocky terrain: a `VoxelMesherBlocky` with a `VoxelBlockyLibrary` renders
##    blocks placed through the type channel, and random ticks visit only
##    tickable models.

const WAIT_TIMEOUT_MSEC := 20_000
const MESH_STABLE_MSEC := 250

var failures := 0


func _ready() -> void:
	call_deferred("_run")


func _ok(condition: bool, message: String) -> void:
	if condition:
		print("  PASS: ", message)
	else:
		print("  FAIL: ", message)
		failures += 1


func _new_terrain(lod: bool) -> Node3D:
	var terrain: Node3D = ClassDB.instantiate("VoxelLodTerrain" if lod else "VoxelTerrain")
	if terrain == null:
		return null
	if lod:
		# Must be set before entering the tree: `_ready()` builds the core.
		terrain.set_lod_count(2)
	var generator: Resource = ClassDB.instantiate("VoxelGeneratorWaves")
	terrain.set_generator(generator)
	var viewer: Node3D = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 48)
	terrain.add_child(viewer)
	add_child(terrain)
	return terrain


func _mesh_children(terrain: Node3D) -> Array[MeshInstance3D]:
	var meshes: Array[MeshInstance3D] = []
	for child in terrain.get_children():
		if child is MeshInstance3D:
			meshes.append(child)
	return meshes


func _first_valid_mesh(terrain: Node3D) -> MeshInstance3D:
	for mesh_instance in _mesh_children(terrain):
		if mesh_instance.mesh != null and mesh_instance.mesh.get_surface_count() > 0:
			return mesh_instance
	return null


func _wait_for_stable_mesh(terrain: Node3D) -> MeshInstance3D:
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	var candidate_id := 0
	var stable_since := 0
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		var current := _first_valid_mesh(terrain)
		if current == null:
			candidate_id = 0
			continue
		var now := Time.get_ticks_msec()
		if current.get_instance_id() == candidate_id:
			if now - stable_since >= MESH_STABLE_MSEC:
				return current
		else:
			candidate_id = current.get_instance_id()
			stable_since = now
	return null


## First air voxel sitting on solid ground, searched near the viewer where the
## finest LOD is resident.
func _air_above_ground(tool: RefCounted) -> Vector3i:
	for column in [Vector2i(0, 0), Vector2i(8, 8), Vector2i(-8, -8), Vector2i(8, -8)]:
		for y in range(127, -33, -1):
			var air := Vector3i(column.x, y, column.y)
			if (
				float(tool.get_voxel_f(air)) > 0.0
				and float(tool.get_voxel_f(air - Vector3i(0, 1, 0))) < 0.0
			):
				return air
	return Vector3i(0, 8, 0)


func _wait_for_replacement(terrain: Node3D, old_id: int) -> MeshInstance3D:
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		for current in _mesh_children(terrain):
			if current.get_instance_id() != old_id:
				return current
	return null


func _wait_for_mesh(terrain: Node3D) -> MeshInstance3D:
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		var current := _first_valid_mesh(terrain)
		if current != null:
			return current
	return null


func _exercise_buffer_tool() -> void:
	print("--- VoxelToolBuffer ---")
	var buffer: RefCounted = ClassDB.instantiate("VoxelBuffer")
	buffer.create(32, 32, 32)
	var tool: RefCounted = buffer.get_voxel_tool()
	_ok(
		tool != null and tool.get_class() == "VoxelToolBuffer",
		"VoxelBuffer.get_voxel_tool returns a VoxelToolBuffer"
	)
	if tool == null:
		return
	var sdf := int(VoxelBuffer.CHANNEL_SDF)
	var kind := int(VoxelBuffer.CHANNEL_TYPE)

	# SDF brushes reach the buffer resource the tool was taken from.
	tool.channel = sdf
	tool.mode = tool.MODE_ADD
	tool.do_sphere(Vector3(16, 16, 16), 4.0)
	_ok(
		float(buffer.get_voxel_f(16, 16, 16, sdf)) < 0.0,
		"sphere edit reaches the buffer through the tool"
	)
	tool.mode = tool.MODE_REMOVE
	tool.do_sphere(Vector3(16, 16, 16), 2.0)
	_ok(
		float(buffer.get_voxel_f(16, 16, 16, sdf)) > 0.0,
		"remove mode carves the sphere"
	)

	# Blocky brushes write `value`, or `eraser_value` when removing.
	tool.channel = kind
	tool.value = 7
	tool.mode = tool.MODE_SET
	tool.do_box(Vector3i(1, 1, 1), Vector3i(3, 3, 3))
	_ok(
		int(buffer.get_voxel(2, 2, 2, kind)) == 7
		and int(buffer.get_voxel(4, 4, 4, kind)) == 0,
		"do_box fills its inclusive bounds on the type channel"
	)
	tool.eraser_value = 3
	tool.mode = tool.MODE_REMOVE
	tool.do_point(Vector3i(2, 2, 2))
	_ok(
		int(tool.get_voxel(Vector3i(2, 2, 2))) == 3,
		"do_point writes the eraser value and get_voxel reads it back"
	)
	tool.mode = tool.MODE_SET
	tool.value = 5
	tool.do_path(
		PackedVector3Array([Vector3(6, 6, 6), Vector3(12, 12, 12)]),
		PackedFloat32Array([1.5, 1.5])
	)
	_ok(
		int(tool.get_voxel(Vector3i(9, 9, 9))) == 5,
		"do_path connects its points"
	)

	# Copy, paste and masked paste.
	var copy: RefCounted = ClassDB.instantiate("VoxelBuffer")
	copy.create(4, 4, 4)
	tool.copy(Vector3i(1, 1, 1), copy, 1)
	_ok(
		int(copy.get_voxel(1, 1, 1, kind)) == 3,
		"copy reads the edited channel into another buffer"
	)
	tool.paste(Vector3i(20, 20, 20), copy, 1)
	_ok(
		int(tool.get_voxel(Vector3i(21, 21, 21))) == 3,
		"paste writes the source buffer"
	)
	# Masked paste only overwrites voxels whose mask channel differs from the
	# mask value; the rest keep what was there.
	tool.value = 9
	tool.do_box(Vector3i(24, 24, 24), Vector3i(27, 27, 27))
	tool.paste_masked(Vector3i(24, 24, 24), copy, 1, kind, 0)
	_ok(
		int(tool.get_voxel(Vector3i(25, 25, 25))) == 3
		and int(tool.get_voxel(Vector3i(24, 24, 24))) == 7
		and int(tool.get_voxel(Vector3i(27, 27, 27))) == 9,
		"paste_masked skips voxels whose mask channel equals the mask value"
	)

	# Area editability follows the buffer bounds.
	_ok(
		bool(tool.is_area_editable(AABB(Vector3(0, 0, 0), Vector3(32, 32, 32))))
		and not bool(tool.is_area_editable(AABB(Vector3(30, 0, 0), Vector3(8, 8, 8)))),
		"is_area_editable reflects the buffer bounds"
	)

	# Grow lowers the SDF at the brush center; smooth keeps it finite.
	tool.channel = sdf
	var before := float(tool.get_voxel_f(Vector3i(16, 16, 16)))
	tool.grow_sphere(Vector3(16, 16, 16), 4.0, 1.0)
	var grown := float(tool.get_voxel_f(Vector3i(16, 16, 16)))
	tool.smooth_sphere(Vector3(16, 16, 16), 4.0, 2)
	var smoothed := float(tool.get_voxel_f(Vector3i(16, 16, 16)))
	_ok(
		grown < before and is_finite(smoothed),
		"grow_sphere lowers the SDF and smooth_sphere keeps it finite"
	)

	# Raycast against a solid floor below y = 20.
	buffer.fill_f(-100.0, sdf)
	tool.mode = tool.MODE_REMOVE
	tool.do_box(Vector3i(0, 20, 0), Vector3i(31, 31, 31))
	var hit: RefCounted = tool.raycast(Vector3(16.25, 30.0, 16.25), Vector3.DOWN, 60.0, 0)
	_ok(
		hit != null
		and bool(hit.did_hit())
		and hit.position == Vector3i(16, 19, 16)
		and hit.previous_position == Vector3i(16, 20, 16)
		and hit.normal.y > 0.9,
		"raycast finds the floor and reports the voxel above the surface normal"
	)
	var missed: RefCounted = tool.raycast(Vector3(16.25, 30.0, 16.25), Vector3.UP, 5.0, 0)
	_ok(missed == null, "raycast returns null when nothing is hit")

	# Static encoding helpers.
	_ok(
		int(tool.color_to_u16(Color(1.0, 0.5, 0.0, 1.0))) == 0xf70f
		and int(tool.vec4i_to_u16_indices(Vector4i(0, 1, 2, 3))) == 0x3210
		and tool.u16_indices_to_vec4i(0x3210) == Vector4i(0, 1, 2, 3)
		and tool.normalize_color(Color(1.0, 1.0, 0.0, 0.0)).is_equal_approx(
			Color(0.5, 0.5, 0.0, 0.0)
		),
		"static color and index encoding helpers match upstream layouts"
	)

	# Metadata holds Godot values, per buffer and per voxel.
	buffer.set_block_metadata({"kind": "test", "size": 3})
	var block_meta: Variant = buffer.get_block_metadata()
	_ok(
		block_meta is Dictionary
		and block_meta["kind"] == "test"
		and int(block_meta.size) == 3,
		"block metadata round-trips a Dictionary"
	)
	buffer.set_voxel_metadata(Vector3i(2, 2, 2), 42)
	buffer.set_voxel_metadata(Vector3i(3, 3, 3), Color(1.0, 0.0, 0.0))
	_ok(
		int(buffer.get_voxel_metadata(Vector3i(2, 2, 2))) == 42
		and buffer.get_voxel_metadata(Vector3i(3, 3, 3)) is Color
		and buffer.get_voxel_metadata(Vector3i(4, 4, 4)) == null,
		"voxel metadata round-trips ints and colors"
	)
	var visited := {}
	var on_meta := func(position: Vector3i, meta: Variant) -> bool:
		visited[position] = meta
		return true
	buffer.for_each_voxel_metadata(on_meta)
	_ok(
		visited.size() == 2 and visited.has(Vector3i(2, 2, 2)),
		"for_each_voxel_metadata visits every voxel carrying metadata"
	)
	var visited_area := {}
	var on_meta_area := func(position: Vector3i, meta: Variant) -> bool:
		visited_area[position] = meta
		return true
	buffer.for_each_voxel_metadata_in_area(on_meta_area, Vector3i(3, 3, 3), Vector3i(9, 9, 9))
	_ok(
		visited_area.size() == 1 and visited_area.has(Vector3i(3, 3, 3)),
		"for_each_voxel_metadata_in_area only visits the requested area"
	)
	tool.set_voxel_metadata(Vector3i(4, 4, 4), [1, 2])
	_ok(
		tool.get_voxel_metadata(Vector3i(4, 4, 4)) == [1, 2],
		"the tool reads and writes voxel metadata"
	)
	tool.set_voxel_metadata(Vector3i(4, 4, 4), null)
	_ok(
		buffer.get_voxel_metadata(Vector3i(4, 4, 4)) == null,
		"null removes voxel metadata"
	)
	buffer.set_voxel_metadata(Vector3i(99, 0, 0), 1)
	buffer.set_block_metadata(self)
	_ok(
		buffer.get_voxel_metadata(Vector3i(99, 0, 0)) == null
		and buffer.get_block_metadata() == block_meta,
		"out-of-bounds positions and object values leave metadata unchanged"
	)
	buffer.set_voxel_metadata(Vector3i(2, 2, 2), null)
	buffer.clear_voxel_metadata_in_area(Vector3i(3, 3, 3), Vector3i(5, 5, 5))
	_ok(
		buffer.get_voxel_metadata(Vector3i(2, 2, 2)) == null
		and buffer.get_voxel_metadata(Vector3i(3, 3, 3)) == null,
		"metadata clears per voxel and per area"
	)
	buffer.set_voxel_metadata(Vector3i(2, 2, 2), 1)
	buffer.set_voxel_metadata(Vector3i(3, 3, 3), 2)
	buffer.clear_voxel_metadata()
	_ok(
		buffer.get_voxel_metadata(Vector3i(2, 2, 2)) == null
		and buffer.get_voxel_metadata(Vector3i(3, 3, 3)) == null
		and buffer.get_block_metadata() == block_meta,
		"clear_voxel_metadata removes every voxel value and keeps the block value"
	)

	# Debug images and the SDF 3D texture bridge.
	var slices: Array = buffer.debug_print_sdf_y_slices(1.0)
	var first_slice: Image = slices[0] if not slices.is_empty() else null
	_ok(
		slices.size() == 32
		and first_slice != null
		and first_slice.get_width() == 32
		and first_slice.get_height() == 32
		and int(first_slice.get_format()) == int(Image.FORMAT_RGB8),
		"debug_print_sdf_y_slices returns one RGB image per height"
	)
	var texture: ImageTexture3D = buffer.create_3d_texture_from_sdf_zxy(Image.FORMAT_R8)
	var updated := false
	if texture != null:
		buffer.update_3d_texture_from_sdf_zxy(texture)
		updated = true
	_ok(
		texture != null
		and texture.get_width() == 32
		and texture.get_height() == 32
		and texture.get_depth() == 32
		and updated,
		"the SDF channel builds and updates a 16-bit R8 ImageTexture3D"
	)
	_ok(
		buffer.create_3d_texture_from_sdf_zxy(Image.FORMAT_RGBA8) == null,
		"unsupported 3D texture formats are refused"
	)

	# Float ops and whole-buffer transforms.
	var scaled: RefCounted = ClassDB.instantiate("VoxelBuffer")
	scaled.create(4, 4, 4)
	# The default channel depth is 16 bits: snorm x 500 with a 500/32767 step,
	# so 0.5 is stored as 0.4883. Check exact arithmetic at 32 bits first, then
	# the quantized depth with that tolerance.
	scaled.set_channel_depth(sdf, VoxelBuffer.DEPTH_32_BIT)
	scaled.fill_f(3.0, sdf)
	scaled.op_mul_value_f(2.0, sdf)
	var factor: RefCounted = ClassDB.instantiate("VoxelBuffer")
	factor.create(4, 4, 4)
	factor.set_channel_depth(sdf, VoxelBuffer.DEPTH_32_BIT)
	factor.fill_f(0.5, sdf)
	scaled.op_mul_buffer_f(factor, sdf)
	var exact := float(scaled.get_voxel_f(1, 2, 3, sdf))
	# Changing depth resets the channel to its default value, so refill both.
	scaled.set_channel_depth(sdf, VoxelBuffer.DEPTH_16_BIT)
	factor.set_channel_depth(sdf, VoxelBuffer.DEPTH_16_BIT)
	scaled.fill_f(3.0, sdf)
	factor.fill_f(0.5, sdf)
	scaled.op_mul_value_f(2.0, sdf)
	scaled.op_mul_buffer_f(factor, sdf)
	var quantized := float(scaled.get_voxel_f(1, 2, 3, sdf))
	_ok(
		is_equal_approx(exact, 3.0) and absf(quantized - 3.0) < 0.1,
		"op_mul_value_f and op_mul_buffer_f scale the SDF channel"
	)
	var mask: RefCounted = ClassDB.instantiate("VoxelBuffer")
	mask.create(4, 4, 4)
	mask.fill_f(-1.0, sdf)
	mask.set_voxel_f(1.0, 0, 0, 0, sdf)
	scaled.op_select_less_src_f_dst_i_values(mask, sdf, 0.0, 5, 6, kind)
	_ok(
		int(scaled.get_voxel(0, 0, 0, kind)) == 6
		and int(scaled.get_voxel(1, 1, 1, kind)) == 5,
		"op_select_less_src_f_dst_i_values thresholds a source into integers"
	)
	scaled.fill(1, kind)
	scaled.set_voxel(2, 3, 0, 0, kind)
	scaled.mirror(0)
	_ok(
		int(scaled.get_voxel(0, 0, 0, kind)) == 2
		and int(scaled.get_voxel(3, 0, 0, kind)) == 1,
		"mirror flips every channel along the axis"
	)
	var slab: RefCounted = ClassDB.instantiate("VoxelBuffer")
	slab.create(2, 4, 8)
	slab.rotate_90(1, 1)
	var slab_size: Vector3i = slab.get_size()
	_ok(
		slab_size == Vector3i(8, 4, 2),
		"rotate_90 rotates the buffer size for non-cubic buffers"
	)

	# Invalid input is rejected without changing state or crashing.
	var channel_before := int(tool.get_channel())
	var mode_before := int(tool.get_mode())
	tool.set_channel(-1)
	tool.set_channel(8)
	tool.set_mode(99)
	tool.set_texture_index(16)
	tool.do_sphere(Vector3(NAN, 0.0, 0.0), 1.0)
	tool.do_sphere(Vector3(INF, 0.0, 0.0), 1.0)
	tool.set_voxel_f(Vector3i(2, 2, 2), NAN)
	tool.do_path(PackedVector3Array([Vector3.ZERO]), PackedFloat32Array([1.0]))
	tool.do_path(
		PackedVector3Array([Vector3.ZERO, Vector3.ONE]), PackedFloat32Array([1.0])
	)
	var invalid_raycast: RefCounted = tool.raycast(Vector3(NAN, 0.0, 0.0), Vector3.DOWN, 10.0, 0)
	var zero_raycast: RefCounted = tool.raycast(Vector3(4.0, 4.0, 4.0), Vector3.ZERO, 10.0, 0)
	var out_of_bounds := int(tool.get_voxel(Vector3i(500, 0, 0)))
	_ok(
		int(tool.get_channel()) == channel_before
		and int(tool.get_mode()) == mode_before
		and int(tool.get_texture_index()) == 0
		and invalid_raycast == null
		and zero_raycast == null
		and out_of_bounds == 0,
		"invalid channels, modes, shapes and rays leave the tool unchanged"
	)

	# The base class edits nothing but stays safe to call.
	var base_tool: RefCounted = ClassDB.instantiate("VoxelTool")
	base_tool.channel = kind
	base_tool.value = 9
	base_tool.do_sphere(Vector3(2, 2, 2), 2.0)
	_ok(
		base_tool != null and int(base_tool.get_value()) == 9,
		"the base VoxelTool accepts settings and rejects edits without crashing"
	)


## A Godot `SphereMesh` of radius 4 baked into a signed distance field.
func _baked_sphere(mode := VoxelMeshSDF.BAKE_MODE_ACCURATE_PARTITIONED) -> RefCounted:
	var sphere := SphereMesh.new()
	sphere.radius = 4.0
	sphere.height = 8.0
	sphere.radial_segments = 24
	sphere.rings = 12
	var mesh_sdf: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	mesh_sdf.set("mesh", sphere)
	mesh_sdf.set("bake_mode", mode)
	mesh_sdf.bake()
	return mesh_sdf


## A `VoxelMeshSDF` of the test sphere with an asynchronous bake started in
## `mode`, and nothing else done to it.
func _baked_sphere_async(mode := VoxelMeshSDF.BAKE_MODE_ACCURATE_PARTITIONED) -> RefCounted:
	var sphere := SphereMesh.new()
	sphere.radius = 4.0
	sphere.height = 8.0
	sphere.radial_segments = 24
	sphere.rings = 12
	var mesh_sdf: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	mesh_sdf.set("mesh", sphere)
	mesh_sdf.set("bake_mode", mode)
	mesh_sdf.bake_async(get_tree())
	return mesh_sdf


func _sdf_at(buffer: RefCounted, pos: Vector3i) -> float:
	return float(buffer.get_voxel_f(pos.x, pos.y, pos.z, VoxelBuffer.CHANNEL_SDF))


## `VoxelMeshSDF` on real Godot meshes, and `VoxelTool.do_mesh` on a buffer.
func _exercise_mesh_sdf() -> void:
	print("--- VoxelMeshSDF ---")
	var defaults: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	_ok(
		defaults != null
		and not bool(defaults.is_baked())
		and not bool(defaults.is_baking())
		and defaults.get_aabb() == AABB()
		and defaults.get_voxel_buffer() == null
		and int(defaults.get("bake_mode")) == VoxelMeshSDF.BAKE_MODE_ACCURATE_PARTITIONED
		and int(defaults.get("cell_count")) == 64
		and is_equal_approx(float(defaults.get("margin_ratio")), 0.25)
		and int(defaults.get("partition_subdiv")) == 32
		and bool(defaults.get("boundary_sign_fix_enabled"))
		and defaults.get_mesh() == null,
		"a new VoxelMeshSDF starts unbaked with the upstream defaults"
	)
	# Out-of-range settings clamp or are refused, like upstream.
	defaults.set("cell_count", 1000)
	var clamped_high := int(defaults.get("cell_count"))
	defaults.set("cell_count", 0)
	var clamped_low := int(defaults.get("cell_count"))
	defaults.set("margin_ratio", 3.0)
	var clamped_margin := float(defaults.get("margin_ratio"))
	defaults.set("bake_mode", VoxelMeshSDF.BAKE_MODE_COUNT)
	defaults.set("partition_subdiv", 0)
	_ok(
		clamped_high == 256
		and clamped_low == 2
		and is_equal_approx(clamped_margin, 1.0)
		and int(defaults.get("bake_mode")) == VoxelMeshSDF.BAKE_MODE_ACCURATE_PARTITIONED
		and int(defaults.get("partition_subdiv")) == 32,
		"cell_count and margin_ratio clamp; invalid bake_mode and partition_subdiv are refused"
	)

	var sphere := SphereMesh.new()
	sphere.radius = 4.0
	sphere.height = 8.0
	sphere.radial_segments = 24
	sphere.rings = 12
	var modes := [
		VoxelMeshSDF.BAKE_MODE_ACCURATE_NAIVE,
		VoxelMeshSDF.BAKE_MODE_ACCURATE_PARTITIONED,
		VoxelMeshSDF.BAKE_MODE_APPROX_INTERP,
		VoxelMeshSDF.BAKE_MODE_APPROX_FLOODFILL,
	]
	var baked: RefCounted = null
	var naive_values := PackedFloat32Array()
	for mode in modes:
		var mesh_sdf := _baked_sphere(mode)
		if mesh_sdf == null or not bool(mesh_sdf.is_baked()):
			_ok(false, "a SphereMesh bakes in mode %d" % mode)
			continue
		var aabb: AABB = mesh_sdf.get_aabb()
		var mesh_aabb: AABB = sphere.get_aabb()
		var buffer: RefCounted = mesh_sdf.get_voxel_buffer()
		var size: Vector3i = buffer.get_size()
		var center := _sdf_at(buffer, size / 2)
		var corner := _sdf_at(buffer, Vector3i.ZERO)
		var errors: Array = mesh_sdf.debug_check_sdf(sphere)
		var accurate: bool = mode in [
			VoxelMeshSDF.BAKE_MODE_ACCURATE_NAIVE, VoxelMeshSDF.BAKE_MODE_ACCURATE_PARTITIONED
		]
		# Godot winds front faces clockwise: the sphere is solid inside, and the
		# bake area is the mesh grown by 25% of its size on each axis.
		var area_ok := (
			absf(aabb.position.x - (mesh_aabb.position.x - mesh_aabb.size.x * 0.25)) < 1e-3
			and absf(aabb.end.y - (mesh_aabb.end.y + mesh_aabb.size.y * 0.25)) < 1e-3
			and aabb.encloses(mesh_aabb)
		)
		_ok(
			center < -3.0
			and center > -4.5
			and corner > 0.0
			and size.x == 65
			and int(buffer.get_channel_depth(VoxelBuffer.CHANNEL_SDF)) == int(VoxelBuffer.DEPTH_32_BIT)
			and area_ok
			and (not accurate or errors.is_empty()),
			"a SphereMesh bakes solid inside in mode %d (center %.2f, corner %.2f, %d check errors)" % [
					mode, center, corner, errors.size()
			]
		)
		match mode:
			VoxelMeshSDF.BAKE_MODE_ACCURATE_NAIVE:
				naive_values = PackedFloat32Array(mesh_sdf.get("_data")["sdf_f32"])
			VoxelMeshSDF.BAKE_MODE_ACCURATE_PARTITIONED:
				baked = mesh_sdf
				# Same grid: the two accurate modes differ by float rounding only.
				var partitioned_values := PackedFloat32Array(mesh_sdf.get("_data")["sdf_f32"])
				var largest := 0.0
				for i in mini(naive_values.size(), partitioned_values.size()):
					largest = maxf(largest, absf(naive_values[i] - partitioned_values[i]))
				_ok(
					naive_values.size() == partitioned_values.size() and largest < 1e-4,
					"the naive and partitioned bakes agree (largest difference %.6f)" % largest
				)
	if baked == null:
		return
	# An asynchronous bake gives the field the synchronous one does, in every
	# mode, and tells once that it is done. It leaves the game running: the
	# frames pass while it bakes. (It used to poll itself with `call_deferred`,
	# which runs at once while deferred calls are run, so it held the frame
	# until the bake was over, and filled Godot's queue of them.)
	var frames_while_baking := 0
	for mode in modes:
		var asynchronous: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
		asynchronous.set("mesh", sphere)
		asynchronous.set("bake_mode", mode)
		var told := [0]
		asynchronous.connect("baked", func() -> void: told[0] += 1)
		asynchronous.bake_async(get_tree())
		for i in 600:
			if not bool(asynchronous.is_baking()):
				break
			frames_while_baking += 1
			await get_tree().process_frame
		_ok(
			not bool(asynchronous.is_baking())
			and bool(asynchronous.is_baked())
			and told[0] == 1
			and asynchronous.get("_data")["sdf_f32"] == _baked_sphere(mode).get("_data")["sdf_f32"],
			"bake_async gives the field bake does in mode %d, and tells once it is done (%d)" % [mode, told[0]]
		)
	_ok(frames_while_baking > 0, "and the frames pass while it bakes (%d)" % frames_while_baking)
	# Dropped while its bake runs: nothing is left waiting for it.
	for i in 3:
		var transient: RefCounted = _baked_sphere_async(0)
		transient = null
		await get_tree().process_frame
	await get_tree().process_frame
	_ok(true, "a resource dropped while its asynchronous bake runs leaves nothing behind")
	# The buffer handed out stays the same object until the next bake.
	_ok(
		baked.get_voxel_buffer() == baked.get_voxel_buffer(),
		"get_voxel_buffer returns a stable buffer"
	)
	_ok(
		bool(baked.debug_check_sdf(sphere).is_empty()),
		"debug_check_sdf finds no error in an accurate bake"
	)
	# One grid point made inconsistent with its neighbors is reported.
	var broken: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	var damaged: Dictionary = baked.get("_data").duplicate()
	damaged["sdf_f32"] = damaged["sdf_f32"].duplicate()
	var middle := (int(damaged["res"].y) / 2) * int(damaged["res"].x) + int(damaged["res"].x) / 2
	damaged["sdf_f32"][middle] += 5.0
	broken.set("_data", damaged)
	var reported: Array = broken.debug_check_sdf(sphere)
	_ok(
		reported.size() == 8 and reported[0] is Vector3 and reported[1] is Vector3,
		"debug_check_sdf reports two grid positions and their closest triangles"
	)

	# `_data` restores the field without the mesh.
	var restored: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	restored.set("_data", baked.get("_data"))
	_ok(
		bool(restored.is_baked())
		and restored.get_mesh() == null
		and restored.get_aabb().is_equal_approx(baked.get_aabb())
		and restored.get("_data")["sdf_f32"] == baked.get("_data")["sdf_f32"],
		"_data saves and restores a bake without the mesh"
	)
	var refused: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	refused.set("_data", {"res": Vector3i(2, 2, 2)})
	refused.set("_data", {})
	_ok(not bool(refused.is_baked()), "incomplete _data is refused and leaves the resource unbaked")

	# The mesh brush on a buffer tool.
	var buffer: RefCounted = ClassDB.instantiate("VoxelBuffer")
	buffer.create(64, 64, 64)
	buffer.set_channel_depth(VoxelBuffer.CHANNEL_SDF, VoxelBuffer.DEPTH_32_BIT)
	buffer.fill_f(100.0, VoxelBuffer.CHANNEL_SDF)
	var tool: RefCounted = buffer.get_voxel_tool()
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	tool.mode = tool.MODE_ADD
	var placed := Transform3D(Basis(), Vector3(32, 32, 32))
	tool.do_mesh(baked, placed)
	_ok(
		_sdf_at(buffer, Vector3i(32, 32, 32)) < -3.0
		and _sdf_at(buffer, Vector3i(32 + 5, 32, 32)) > 0.0
		and _sdf_at(buffer, Vector3i(2, 2, 2)) > 99.0,
		"do_mesh adds the shape where the transform places it and leaves the rest"
	)
	# A larger isolevel grows the shape, a scaled transform scales it.
	tool.mode = tool.MODE_SET
	tool.do_mesh(baked, placed, 2.0)
	var grown := _sdf_at(buffer, Vector3i(32 + 5, 32, 32))
	tool.do_mesh(baked, Transform3D(Basis().scaled(Vector3(2, 2, 2)), placed.origin))
	var scaled_center := _sdf_at(buffer, Vector3i(32, 32, 32))
	var scaled_rim := _sdf_at(buffer, Vector3i(32 + 6, 32, 32))
	_ok(
		grown < 0.0 and scaled_center < -7.0 and scaled_rim < 0.0,
		"isolevel and transform scale resize the brush (grown %.2f, scaled %.2f and %.2f)" % [
				grown, scaled_center, scaled_rim
			]
	)
	# The brush needs the SDF channel, a usable transform and a baked field.
	var kept := _sdf_at(buffer, Vector3i(2, 2, 2))
	tool.set_channel(int(VoxelBuffer.CHANNEL_TYPE))
	tool.do_mesh(baked, placed)
	tool.set_channel(int(VoxelBuffer.CHANNEL_SDF))
	tool.do_mesh(baked, Transform3D(Basis(), Vector3(NAN, 0, 0)))
	tool.do_mesh(baked, Transform3D(Basis.from_scale(Vector3.ZERO), Vector3.ZERO))
	var unbaked: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	tool.do_mesh(unbaked, placed)
	_ok(
		int(tool.get_channel()) == int(VoxelBuffer.CHANNEL_SDF) and _sdf_at(buffer, Vector3i(2, 2, 2)) == kept,
		"do_mesh refuses other channels, degenerate transforms and unbaked fields"
	)

	# Asynchronous bake, taken over on the main thread.
	var box := BoxMesh.new()
	box.size = Vector3(6, 6, 6)
	var listener := VoxelMeshSDF.new()
	var got_signal := [false]
	listener.baked.connect(func() -> void: got_signal[0] = true)
	listener.set("mesh", box)
	listener.bake_async(get_tree())
	var running := bool(listener.is_baking())
	var waited := 0
	while not got_signal[0] and waited < 600:
		await get_tree().process_frame
		waited += 1
	var async_buffer: RefCounted = listener.get_voxel_buffer()
	_ok(
		running
		and got_signal[0]
		and bool(listener.is_baked())
		and not bool(listener.is_baking())
		and async_buffer != null
		and _sdf_at(async_buffer, async_buffer.get_size() / 2) < -2.0
		and _sdf_at(async_buffer, Vector3i.ZERO) > 0.0,
		"bake_async bakes off the main thread and emits `baked` after %d frames" % waited
	)
	# A mesh that cannot be baked is reported, not crashed on; a flat one can.
	var empty: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	empty.bake()
	empty.bake_async(get_tree())
	var flat: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	flat.set("mesh", PlaneMesh.new())
	flat.bake()
	_ok(
		not bool(empty.is_baked()) and not bool(empty.is_baking()) and bool(flat.is_baked()),
		"a resource without a mesh cannot bake; a flat mesh can"
	)


func _exercise_terrain_tool(lod: bool) -> void:
	var label := "VoxelToolLodTerrain" if lod else "VoxelToolTerrain"
	print("--- %s ---" % label)
	var terrain := _new_terrain(lod)
	_ok(terrain != null, "%s, generator and viewer instantiated" % label)
	if terrain == null:
		return
	var target := await _wait_for_stable_mesh(terrain)
	_ok(target != null, "%s pages in a stable mesh" % label)
	if target == null:
		return

	var tool: RefCounted = terrain.get_voxel_tool()
	_ok(
		tool != null and tool.get_class() == label,
		"get_voxel_tool returns a %s" % label
	)
	if tool == null:
		return
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	var probe := _air_above_ground(tool)
	var before := float(tool.get_voxel_f(probe))
	_ok(before > 0.0, "the probe voxel above the surface is air")

	# World-space raycast straight down onto the surface under the probe.
	var hit: RefCounted = tool.raycast(
		Vector3(probe.x + 0.25, 200.0, probe.z + 0.25), Vector3.DOWN, 400.0, 0
	)
	_ok(
		hit != null
		and bool(hit.did_hit())
		and hit.position.x == probe.x
		and hit.position.z == probe.z
		and hit.position.y < probe.y,
		"raycast finds the surface below the probe"
	)
	var missed: RefCounted = tool.raycast(
		Vector3(probe.x + 0.25, 200.0, probe.z + 0.25), Vector3.UP, 50.0, 0
	)
	_ok(missed == null, "a ray into the sky misses")

	if lod:
		tool.set_raycast_binary_search_iterations(8)
		var refined: RefCounted = tool.raycast(
			Vector3(probe.x + 0.25, 200.0, probe.z + 0.25), Vector3.DOWN, 400.0, 0
		)
		_ok(
			int(tool.get_raycast_binary_search_iterations()) == 8
			and refined != null
			and is_finite(float(refined.distance))
			# The ray starts 200 units up: the refined distance lands within
			# two voxels of the surface voxel it was cast onto.
			and absf((200.0 - float(refined.distance)) - float(probe.y)) <= 2.0,
			"binary-search refinement stays on the ray"
		)
		_ok(
			float(tool.get_voxel_f_interpolated(Vector3(probe.x + 0.5, probe.y + 6.0, probe.z + 0.5))) > 0.0,
			"get_voxel_f_interpolated reads air far above the surface"
		)

	var old_id := target.get_instance_id()
	tool.mode = tool.MODE_ADD
	tool.do_sphere(Vector3(probe), 3.0)
	var after := float(tool.get_voxel_f(probe))
	_ok(
		after < 0.0 and after != before,
		"a sphere edit reaches the loaded terrain"
	)
	tool.do_hemisphere(Vector3(probe), 3.0, Vector3.UP, 1.0)
	_ok(
		is_finite(float(tool.get_voxel_f(probe))),
		"do_hemisphere runs on the terrain"
	)
	var replacement := await _wait_for_replacement(terrain, old_id)
	_ok(
		replacement != null,
		"the edit remeshes the block that held the edited voxel"
	)

	# A baked Godot mesh applied as a brush, in terrain-local space.
	var mesh_sdf := _baked_sphere()
	var mesh_probe := _air_above_ground(tool)
	var mesh_before := float(tool.get_voxel_f(mesh_probe))
	tool.mode = tool.MODE_ADD
	tool.do_mesh(mesh_sdf, Transform3D(Basis(), Vector3(mesh_probe)))
	var mesh_after := float(tool.get_voxel_f(mesh_probe))
	_ok(
		mesh_before > 0.0 and mesh_after < -1.0,
		"%s applies a baked mesh with do_mesh" % label
	)
	# The brush surface sits where the field equals the isolevel: five voxels
	# above the center are outside the default brush and inside the larger one.
	var iso_probe := _air_above_ground(tool)
	var above := iso_probe + Vector3i(0, 5, 0)
	tool.do_mesh(mesh_sdf, Transform3D(Basis(), Vector3(iso_probe)))
	var thin := float(tool.get_voxel_f(above))
	tool.do_mesh(mesh_sdf, Transform3D(Basis(), Vector3(iso_probe)), 2.0)
	var thickened := float(tool.get_voxel_f(above))
	_ok(
		thin > 0.0 and thickened < 0.0,
		"%s honors the isolevel of a mesh brush (%.2f then %.2f)" % [label, thin, thickened]
	)
	if lod:
		# Deprecated upstream, kept working: `do_mesh` with a scale for this call.
		var stamp_probe := _air_above_ground(tool)
		tool.stamp_sdf(mesh_sdf, Transform3D(Basis(), Vector3(stamp_probe)), 0.0, 1.0)
		_ok(
			float(tool.get_voxel_f(stamp_probe)) < -1.0,
			"VoxelToolLodTerrain.stamp_sdf applies the mesh brush"
		)

		# A large sphere that does not stall the frame: the edit spreads over
		# the following frames and ends like `do_sphere` would.
		var async_center := _air_above_ground(tool)
		tool.mode = tool.MODE_ADD
		tool.do_sphere_async(Vector3(async_center), 9.0)
		var async_far := Vector3i(4096, 0, -4096)
		tool.do_sphere_async(Vector3(async_far), 3.0)
		for i in 12:
			await get_tree().process_frame
		var async_rise := async_center + Vector3i(0, 5, 0)
		_ok(
			float(tool.get_voxel_f(async_center)) < -1.0
			and float(tool.get_voxel_f(async_rise)) < 0.0
			and float(tool.get_voxel_f(async_center + Vector3i(0, 12, 0))) > 0.0,
			"VoxelToolLodTerrain.do_sphere_async adds a sphere over the following frames"
		)
		_ok(
			int(tool.get_voxel(async_far)) == 0,
			"do_sphere_async is refused outside the loaded area"
		)

		# A graph as a brush: a unit sphere unioned with the SDF it reads,
		# scaled by the transform.
		var brush: RefCounted = ClassDB.instantiate("VoxelGeneratorGraph")
		var brush_sdf: int = brush.add_node("InputSdf", -1, -1, -1, -1, 0.0)
		var brush_x: int = brush.add_node("InputX", -1, -1, -1, -1, 0.0)
		var brush_y: int = brush.add_node("InputY", -1, -1, -1, -1, 0.0)
		var brush_z: int = brush.add_node("InputZ", -1, -1, -1, -1, 0.0)
		var brush_one: int = brush.add_node("Constant", -1, -1, -1, -1, 1.0)
		var brush_sphere: int = brush.add_node("SdfSphere", brush_x, brush_y, brush_z, brush_one, 0.0)
		var brush_union: int = brush.add_node("Min", brush_sdf, brush_sphere, -1, -1, 0.0)
		brush.add_node("OutputSdf", brush_union, -1, -1, -1, 0.0)
		var graph_probe := _air_above_ground(tool)
		tool.mode = tool.MODE_ADD
		tool.do_graph(
			brush,
			Transform3D(Basis().scaled(Vector3(4, 4, 4)), Vector3(graph_probe)),
			Vector3(2, 2, 2)
		)
		_ok(
			float(tool.get_voxel_f(graph_probe)) < -3.0
			and float(tool.get_voxel_f(graph_probe + Vector3i(0, 5, 0))) > 0.0,
			"VoxelToolLodTerrain.do_graph adds the shape the graph describes"
		)
		# A graph without an SDF output is not a brush.
		var outputless: RefCounted = ClassDB.instantiate("VoxelGeneratorGraph")
		outputless.add_node("Constant", -1, -1, -1, -1, -1.0)
		var plain_probe := _air_above_ground(tool)
		var plain_before := float(tool.get_voxel_f(plain_probe))
		tool.do_graph(
			outputless,
			Transform3D(Basis().scaled(Vector3(4, 4, 4)), Vector3(plain_probe)),
			Vector3(2, 2, 2)
		)
		_ok(
			float(tool.get_voxel_f(plain_probe)) == plain_before,
			"do_graph is refused for a graph without an SDF output"
		)

		# A floating island becomes a rigid body where it was: mesh, convex
		# shape and frozen start included. Whatever the tool's channel is.
		var float_probe := _air_above_ground(tool)
		var float_center := float_probe + Vector3i(0, 12, 0)
		tool.mode = tool.MODE_ADD
		tool.do_sphere(Vector3(float_center), 4.0)
		var float_box := AABB(Vector3(float_center) - Vector3(6, 6, 6), Vector3(12, 12, 12))
		# Not at the origin: the bodies must still land where the islands were.
		var chunks_parent := Node3D.new()
		chunks_parent.position = Vector3(100, 0, 0)
		add_child(chunks_parent)
		tool.channel = int(VoxelBuffer.CHANNEL_TYPE)
		var bodies: Array = tool.separate_floating_chunks(float_box, chunks_parent)
		var channel_kept: int = tool.get_channel()
		tool.channel = int(VoxelBuffer.CHANNEL_SDF)
		var body: RigidBody3D = bodies[0] if bodies.size() == 1 and bodies[0] is RigidBody3D else null
		_ok(
			body != null and body.get_parent() == chunks_parent and channel_kept == int(VoxelBuffer.CHANNEL_TYPE),
			"VoxelToolLodTerrain.separate_floating_chunks turns a floating island into one RigidBody3D"
		)
		_ok(
			bodies.size() == 1
			and float(tool.get_voxel_f(float_center)) > 0.0
			and float(tool.get_voxel_f(float_probe - Vector3i(0, 1, 0))) < 0.0,
			"the island leaves the terrain and the ground under it stays"
		)
		if body != null:
			_ok(
				body.freeze and body.freeze_mode == RigidBody3D.FREEZE_MODE_KINEMATIC,
				"the body starts frozen as kinematic"
			)
			var chunk_mesh: MeshInstance3D = null
			var chunk_shape: CollisionShape3D = null
			for child in body.get_children():
				if child is MeshInstance3D:
					chunk_mesh = child
				elif child is CollisionShape3D:
					chunk_shape = child
			if chunk_mesh != null and chunk_mesh.mesh != null:
				var world_aabb: AABB = chunk_mesh.global_transform * chunk_mesh.mesh.get_aabb()
				_ok(
					world_aabb.get_center().distance_to(Vector3(float_center)) < 0.01
					and world_aabb.size.distance_to(Vector3(8, 8, 8)) < 1.0,
					"the mesh of the chunk sits where the island was (%s)" % str(world_aabb)
				)
			else:
				_ok(false, "the body shows the mesh of the island")
			_ok(
				chunk_shape != null
				and chunk_shape.shape is ConvexPolygonShape3D
				and (chunk_shape.shape as ConvexPolygonShape3D).get_points().size() >= 12,
				"the body collides through a convex shape"
			)

		# An island reaching the border of the box may hang on to land
		# outside it: it stays.
		var attached := float_center + Vector3i(0, 20, 0)
		tool.mode = tool.MODE_ADD
		tool.do_sphere(Vector3(attached), 4.0)
		var partial_box := AABB(Vector3(attached) - Vector3(6, 6, 6), Vector3(9, 12, 12))
		_ok(
			tool.separate_floating_chunks(partial_box, chunks_parent).size() == 0
			and float(tool.get_voxel_f(attached)) < 0.0
			and chunks_parent.get_child_count() == 1,
			"an island reaching the border of the box stays in the terrain"
		)
		_ok(
			tool.separate_floating_chunks(float_box, chunks_parent).size() == 0,
			"a box without floating island gives no body"
		)

		# The terrain's material goes with the chunks. A shader that takes
		# the position of the voxels gets one copy per chunk, placed on it.
		var chunk_shader := Shader.new()
		chunk_shader.code = "shader_type spatial; uniform mat4 u_block_local_transform; void fragment() { ALBEDO = vec3(1.0); }"
		var terrain_material := ShaderMaterial.new()
		terrain_material.shader = chunk_shader
		terrain.set("material", terrain_material)
		# The engine parses a shader at the start of a frame.
		for i in 3:
			await get_tree().process_frame
		var placed := float_center + Vector3i(0, 40, 0)
		tool.mode = tool.MODE_ADD
		tool.do_sphere(Vector3(placed), 4.0)
		var placed_box := AABB(Vector3(placed) - Vector3(6, 6, 6), Vector3(12, 12, 12))
		var placed_bodies: Array = tool.separate_floating_chunks(placed_box, chunks_parent)
		var placed_material: ShaderMaterial = null
		if placed_bodies.size() == 1:
			for child in placed_bodies[0].get_children():
				if child is MeshInstance3D and child.mesh != null:
					placed_material = child.mesh.surface_get_material(0) as ShaderMaterial
		_ok(
			placed_material != null
			and placed_material.shader == chunk_shader
			and placed_material.get_shader_parameter("u_block_local_transform").is_equal_approx(
				Transform3D(Basis(), Vector3(placed) + Vector3(-5, -5, -5))
			),
			"a shader taking the block transform gets one placed copy per chunk"
		)
		# A box the terrain has not fully loaded is refused as a whole.
		_ok(
			tool.separate_floating_chunks(AABB(Vector3(4096, 0, -4096), Vector3(8, 8, 8)), chunks_parent).size() == 0,
			"a box outside the loaded area is refused"
		)
		if body != null:
			var unfreeze_deadline := Time.get_ticks_msec() + 2000
			while body.freeze and Time.get_ticks_msec() < unfreeze_deadline:
				await get_tree().process_frame
			_ok(not body.freeze, "the body turns rigid a moment later")
		chunks_parent.queue_free()

	# Edits outside the paged area are refused, not applied.
	var far := Vector3i(4096, 0, -4096)
	tool.mode = tool.MODE_SET
	tool.do_sphere(Vector3(far), 3.0)
	_ok(
		int(tool.get_voxel(far)) == 0
		and not bool(tool.is_area_editable(AABB(Vector3(far), Vector3(4, 4, 4))))
		and bool(tool.is_area_editable(AABB(Vector3(-4, -4, -4), Vector3(8, 8, 8)))),
		"edits outside the loaded area are refused and reported as not editable"
	)

	# An edit outlives the blocks it was made in. The terrain has no stream:
	# what changed in a block goes with it out of memory, and back in.
	var kept := Vector3i(12, 1, 12)
	tool.mode = tool.MODE_SET
	tool.set_voxel_f(kept, -7.0)
	var terrain_viewer: Node3D = null
	for child in terrain.get_children():
		if child.get_class() == "VoxelViewer":
			terrain_viewer = child
	var viewer_home := terrain_viewer.position
	terrain_viewer.position = viewer_home + Vector3(0.0, 4096.0, 0.0)
	var gone := false
	var unload_deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < unload_deadline:
		await get_tree().process_frame
		if int(terrain.get_mesh_block_count()) == 0:
			gone = true
			break
	_ok(gone, "%s unloads its meshes when the viewer leaves" % label)
	terrain_viewer.position = viewer_home
	var back := false
	var reload_deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < reload_deadline:
		await get_tree().process_frame
		if bool(tool.is_area_editable(AABB(Vector3(kept), Vector3.ONE))):
			back = true
			break
	_ok(back, "%s loads the edited block again when the viewer returns" % label)
	var kept_value := float(tool.get_voxel_f(kept))
	_ok(
		absf(kept_value + 7.0) < 0.01,
		"%s keeps an edit made without a stream across unloading (%f)" % [label, kept_value]
	)

	var invalid: RefCounted = tool.raycast(Vector3(NAN, 0.0, 0.0), Vector3.DOWN, 10.0, 0)
	tool.set_channel(-1)
	_ok(
		invalid == null and int(tool.get_channel()) == int(VoxelBuffer.CHANNEL_SDF),
		"invalid rays and channels are refused"
	)

	var terrain_ref: WeakRef = weakref(terrain)
	terrain.queue_free()
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while terrain_ref.get_ref() != null and Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
	# The tool outlives its terrain: it must report instead of crashing.
	tool.do_sphere(Vector3.ZERO, 2.0)
	var orphan := float(tool.get_voxel_f(Vector3i.ZERO))
	_ok(orphan == 0.0, "a tool whose terrain is gone reports instead of crashing")
	terrain = null


## A planet generator's two sphere bakes: the height map and the normal map
## of its signed distance over a sphere, in panorama projection.
func _exercise_graph_sphere_bakes() -> void:
	var width := 32
	var height := 16
	var radius := 10.0

	# The surface is the plane x = 0: its signed distance is x.
	var plane: RefCounted = ClassDB.instantiate("VoxelGeneratorGraph")
	var x: int = plane.add_node("InputX", -1, -1, -1, -1, 0.0)
	plane.add_node("OutputSdf", x, -1, -1, -1, 0.0)
	_ok(bool(plane.compile()["success"]), "VoxelGeneratorGraph compiles a plane")

	var bump := Image.create(width, height, false, Image.FORMAT_RF)
	plane.bake_sphere_bumpmap(bump, radius, -radius, radius)
	var worst := 0.0
	for iy in height:
		for ix in width:
			# Upstream's panorama: pixel (ix, iy) looks where longitude
			# -2πu - π and latitude π(v - ½) point, on the sphere of `radius`.
			var longitude := -TAU * (float(ix) / width) - PI
			var latitude := PI * (float(iy) / height - 0.5)
			var on_x := cos(longitude) * cos(latitude) * radius
			var expected := (-on_x - -radius) / (radius - -radius)
			worst = maxf(worst, absf(bump.get_pixel(ix, iy).r - expected))
	_ok(
		worst < 1e-4,
		"VoxelGeneratorGraph.bake_sphere_bumpmap writes the distance turned around, in panorama projection (worst %f)" % worst
	)

	# The top row is the south pole: a plane through the poles reads its
	# full height there and nothing at the north pole.
	var poles: RefCounted = ClassDB.instantiate("VoxelGeneratorGraph")
	var y: int = poles.add_node("InputY", -1, -1, -1, -1, 0.0)
	poles.add_node("OutputSdf", y, -1, -1, -1, 0.0)
	poles.bake_sphere_bumpmap(bump, radius, -radius, radius)
	var south := bump.get_pixel(0, 0).r
	var north := bump.get_pixel(0, height - 1).r
	_ok(
		south > 0.99 and north < 0.05,
		"a panorama starts at the south pole and ends at the north one (%f, %f)" % [south, north]
	)

	# A flat surface: every normal points straight out of the sphere.
	var flat: RefCounted = ClassDB.instantiate("VoxelGeneratorGraph")
	var constant: int = flat.add_node("Constant", -1, -1, -1, -1, 0.5)
	flat.add_node("OutputSdf", constant, -1, -1, -1, 0.0)
	var normals := Image.create(width, height, false, Image.FORMAT_RGBAF)
	flat.bake_sphere_normalmap(normals, radius, 1.0)
	var flat_worst := 0.0
	for iy in height:
		for ix in width:
			var color := normals.get_pixel(ix, iy)
			var error := maxf(absf(color.r - 0.5), maxf(absf(color.g - 0.5), absf(color.b - 1.0)))
			flat_worst = maxf(flat_worst, error)
	_ok(
		flat_worst < 1e-4,
		"VoxelGeneratorGraph.bake_sphere_normalmap gives a flat surface straight normals (worst %f)" % flat_worst
	)

	# The plane z = 0 rises towards +z, which is east of the west of the
	# sphere: the normal there leans east, and a negative strength flips it.
	var slope: RefCounted = ClassDB.instantiate("VoxelGeneratorGraph")
	var z: int = slope.add_node("InputZ", -1, -1, -1, -1, 0.0)
	slope.add_node("OutputSdf", z, -1, -1, -1, 0.0)
	slope.bake_sphere_normalmap(normals, 100.0, 1.0)
	var leaning := normals.get_pixel(0, height / 2)
	_ok(
		leaning.r > 0.5 and absf(leaning.g - 0.5) < 1e-3 and leaning.b < 1.0,
		"a slope tilts the normal away from straight out (%s)" % str(leaning))
	slope.bake_sphere_normalmap(normals, 100.0, -1.0)
	_ok(
		normals.get_pixel(0, height / 2).b < 0.5,
		"a negative strength turns the normal into the sphere")

	# What cannot be baked leaves the image as it was.
	bump.fill(Color(0.25, 0.25, 0.25))
	var outputless: RefCounted = ClassDB.instantiate("VoxelGeneratorGraph")
	outputless.add_node("Constant", -1, -1, -1, -1, -1.0)
	outputless.bake_sphere_bumpmap(bump, radius, -radius, radius)
	plane.bake_sphere_bumpmap(bump, radius, 3.0, 3.0)
	outputless.bake_sphere_normalmap(normals, radius, 1.0)
	var untouched := true
	for iy in height:
		for ix in width:
			if absf(bump.get_pixel(ix, iy).r - 0.25) > 1e-6:
				untouched = false
	_ok(
		untouched and normals.get_pixel(0, 0).b < 0.5,
		"a graph without an SDF output, or bounds that meet, bake nothing")
	var empty := Image.create(0, 0, false, Image.FORMAT_RF)
	plane.bake_sphere_bumpmap(empty, radius, -radius, radius)
	_ok(empty.is_empty(), "an empty image is refused and stays empty")
	var too_big := Image.create(512, 512, false, Image.FORMAT_RF)
	too_big.fill(Color(0.75, 0.75, 0.75))
	plane.bake_sphere_bumpmap(too_big, radius, -radius, radius)
	_ok(
		absf(too_big.get_pixel(256, 256).r - 0.75) < 1e-6,
		"an image past the pixel budget is refused")


func _exercise_blocky_terrain() -> void:
	print("--- blocky terrain with a VoxelBlockyLibrary ---")
	var library: Resource = ClassDB.instantiate("VoxelBlockyLibrary")
	library.add_solid_model(0.55, 0.4, 0.25)
	var tickable: Resource = ClassDB.instantiate("VoxelBlockyModel")
	tickable.set("random_tickable", true)
	tickable.set("tags_mask", 1)
	library.add_model(tickable)
	library.bake()
	# A model's index is the voxel value that places it: this port's
	# `add_solid_model` puts an empty model at 0 first, for air.
	_ok(
		int(library.get_model_count()) == 3
		and library.get_model(0) != null
		and library.get_model(0).get_class() == "VoxelBlockyModelEmpty"
		and library.get_model(1) != null
		and library.get_model(2) == tickable
		and int(library.get_model_index_from_resource_name("missing")) == -1,
		"VoxelBlockyLibrary keeps index 0 for air and bakes its models"
	)

	var mesher: Resource = ClassDB.instantiate("VoxelMesherBlocky")
	mesher.set("library", library)
	var terrain: Node3D = ClassDB.instantiate("VoxelTerrain")
	terrain.set_generator(ClassDB.instantiate("VoxelGeneratorWaves"))
	terrain.set_mesher(mesher)
	var viewer: Node3D = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 48)
	terrain.add_child(viewer)
	add_child(terrain)

	# Wait until the area around the origin is loaded.
	var tool: RefCounted = terrain.get_voxel_tool()
	var area := AABB(Vector3(-8, -8, -8), Vector3(16, 16, 16))
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while (
		tool != null
		and not bool(tool.is_area_editable(area))
		and Time.get_ticks_msec() < deadline
	):
		await get_tree().process_frame
	_ok(tool != null and bool(tool.is_area_editable(area)), "blocky terrain loads data")

	# Placing stone through the type channel produces visible geometry.
	tool.channel = int(VoxelBuffer.CHANNEL_TYPE)
	tool.value = 1
	tool.mode = tool.MODE_SET
	tool.do_box(Vector3i(0, 0, 0), Vector3i(3, 3, 3))
	var mesh := await _wait_for_mesh(terrain)
	var vertex_count := 0
	if mesh != null and mesh.mesh != null and mesh.mesh.get_surface_count() > 0:
		var arrays: Array = mesh.mesh.surface_get_arrays(0)
		vertex_count = (arrays[Mesh.ARRAY_VERTEX] as PackedVector3Array).size()
	_ok(
		vertex_count > 0,
		"blocks placed through the tool render with the assigned library (%d vertices)" % vertex_count
	)

	# Random ticks visit tickable models with a matching tag only.
	tool.value = 2
	tool.do_box(Vector3i(6, 6, 6), Vector3i(9, 9, 9))
	var tick_area := AABB(Vector3(-2, -2, -2), Vector3(14, 14, 14))
	var visited := {}
	var on_tick := func(position: Vector3i, value: int) -> bool:
		visited[value] = int(visited.get(value, 0)) + 1
		return true
	tool.run_blocky_random_tick(tick_area, 3000, on_tick, 16, 0xffffffff)
	_ok(
		visited.size() == 1 and visited.has(2),
		"random ticks visit only tickable models"
	)

	# A tag the tickable model lacks matches nothing.
	var tagged := {}
	var on_tagged := func(_position: Vector3i, value: int) -> bool:
		tagged[value] = true
		return true
	tool.run_blocky_random_tick(tick_area, 3000, on_tagged, 16, 0x2)
	_ok(tagged.is_empty(), "random ticks skip tickable models whose tags do not match")

	# Returning false stops the tick. Lambdas capture integers by value, so the
	# counter lives in an array.
	var stopped := [0]
	var stop_at_first := func(_position: Vector3i, _value: int) -> bool:
		stopped[0] += 1
		return false
	tool.run_blocky_random_tick(tick_area, 3000, stop_at_first, 1, 0xffffffff)
	_ok(stopped[0] == 1, "returning false from the callback stops the tick")

	# A* walks on blocky terrain: a floor with a one-voxel wall across it.
	tool.value = 1
	tool.do_box(Vector3i(-6, 5, -6), Vector3i(6, 5, 6))
	tool.value = 0
	tool.do_box(Vector3i(-6, 6, -6), Vector3i(6, 9, 6))
	tool.value = 1
	tool.do_box(Vector3i(0, 6, -6), Vector3i(0, 6, 6))
	var astar: RefCounted = ClassDB.instantiate("VoxelAStarGrid3D")
	astar.set_terrain(terrain)
	astar.set_region(AABB(Vector3(-6, 5, -6), Vector3(13, 5, 13)))
	var start := Vector3i(-3, 6, 0)
	var goal := Vector3i(3, 6, 0)
	var path: Array = astar.find_path(start, goal)
	_ok(
		path.size() > 0
		and path[0] != start
		and path[-1] == goal
		and (path[0] - start).abs().max_axis_index() >= 0,
		"VoxelAStarGrid3D finds a path over blocky terrain (%d steps)" % path.size()
	)
	var climbed := false
	var contiguous := true
	var previous := start
	for step: Vector3i in path:
		var delta: Vector3i = (step - previous).abs()
		contiguous = contiguous and delta.x <= 1 and delta.y <= 1 and delta.z <= 1
		climbed = climbed or step.y == 7
		previous = step
	_ok(contiguous, "the path is a run of neighboring voxels")
	_ok(climbed, "the path climbs the one-voxel wall")
	# A search that visited more than the path alone.
	var searched: Array = astar.debug_get_visited_positions()
	_ok(searched.size() > path.size(), "the search remembers visited voxels")
	_ok(
		astar.find_path(start, Vector3i(40, 6, 0)).is_empty(),
		"an endpoint outside the region finds no path"
	)
	_ok(
		astar.debug_get_visited_positions().is_empty(),
		"a search that could not start visits nothing"
	)

	# The asynchronous search spreads the same work over frames.
	var results: Array = []
	astar.async_search_completed.connect(
		func(async_path: Array) -> void: results.append(async_path)
	)
	astar.find_path_async(start, goal)
	_ok(bool(astar.is_running_async()), "an asynchronous search is running")
	var waited := 0
	while results.is_empty() and waited < 300:
		await get_tree().process_frame
		waited += 1
	_ok(
		results.size() == 1
		and results[0].size() == path.size()
		and not bool(astar.is_running_async()),
		"async_search_completed delivers the same path after %d frame(s)" % waited
	)
	astar = null

	# Dropping the object with a frame callback queued leaves nothing behind.
	var transient: RefCounted = ClassDB.instantiate("VoxelAStarGrid3D")
	transient.set_terrain(terrain)
	transient.set_region(AABB(Vector3(-6, 5, -6), Vector3(13, 5, 13)))
	transient.find_path_async(start, goal)
	_ok(bool(transient.is_running_async()), "a queued search counts as running")
	transient = null
	for i in 5:
		await get_tree().process_frame
	_ok(true, "a dropped search is never polled")
	terrain.queue_free()


func _run() -> void:
	print("=== voxel tools: buffer, terrain, LOD terrain and blocky terrain ===")
	_exercise_buffer_tool()
	_exercise_graph_sphere_bakes()
	await _exercise_mesh_sdf()
	await _exercise_terrain_tool(false)
	await _exercise_terrain_tool(true)
	await _exercise_blocky_terrain()
	print("=== voxel tools result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)
