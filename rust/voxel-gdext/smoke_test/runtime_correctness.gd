extends Node3D
## Behavioral integration gate for terrain rendering, invalid script inputs,
## and RegionFiles persistence. All assertions use public Godot-visible state.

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


func _new_terrain(stream_directory := "") -> Node3D:
	var terrain := ClassDB.instantiate("VoxelTerrain") as Node3D
	if terrain == null:
		return null

	var generator := ClassDB.instantiate("VoxelGeneratorWaves") as Resource
	if generator == null:
		terrain.free()
		return null
	terrain.set_generator(generator)

	if not stream_directory.is_empty():
		var stream := ClassDB.instantiate("VoxelStreamRegionFiles") as Resource
		if stream == null:
			terrain.free()
			return null
		stream.set("directory", stream_directory)
		terrain.set_stream(stream)

	var viewer := ClassDB.instantiate("VoxelViewer") as Node3D
	if viewer == null:
		terrain.free()
		return null
	viewer.set("view_distance", 48)
	terrain.add_child(viewer)
	add_child(terrain)
	return terrain


func _viewer(terrain: Node3D) -> Node3D:
	for child in terrain.get_children():
		if child.is_class("VoxelViewer"):
			return child as Node3D
	return null


func _mesh_children(terrain: Node3D) -> Array[MeshInstance3D]:
	var meshes: Array[MeshInstance3D] = []
	for child in terrain.get_children():
		if child is MeshInstance3D:
			meshes.append(child)
	return meshes


func _first_valid_mesh(terrain: Node3D) -> MeshInstance3D:
	if int(terrain.get_mesh_block_count()) <= 0:
		return null
	for mesh_instance in _mesh_children(terrain):
		if mesh_instance.mesh != null and mesh_instance.mesh.get_surface_count() > 0:
			return mesh_instance
	return null


func _mesh_has_transvoxel_custom0(mesh_instance: MeshInstance3D) -> bool:
	if mesh_instance == null or mesh_instance.mesh == null:
		return false
	for surface_index in mesh_instance.mesh.get_surface_count():
		var arrays: Array = mesh_instance.mesh.surface_get_arrays(surface_index)
		if arrays.size() != Mesh.ARRAY_MAX:
			continue
		var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
		var custom0: PackedFloat32Array = arrays[Mesh.ARRAY_CUSTOM0]
		if not vertices.is_empty() and custom0.size() == vertices.size() * 4:
			var format := int(mesh_instance.mesh.surface_get_format(surface_index))
			var custom0_format := (
				format >> int(Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT)
			) & int(Mesh.ARRAY_FORMAT_CUSTOM_MASK)
			if custom0_format == int(Mesh.ARRAY_CUSTOM_RGBA_FLOAT):
				return true
	return false


func _wait_for_mesh(terrain: Node3D) -> MeshInstance3D:
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		var mesh_instance := _first_valid_mesh(terrain)
		if mesh_instance != null:
			return mesh_instance
	return null


func _wait_for_stable_mesh(terrain: Node3D) -> MeshInstance3D:
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	var candidate_id := 0
	var candidate_position := Vector3.ZERO
	var stable_since := 0
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		var current := _first_valid_mesh(terrain)
		if current == null:
			candidate_id = 0
			stable_since = 0
			continue
		var now := Time.get_ticks_msec()
		if (
			current.get_instance_id() == candidate_id
			and current.position.is_equal_approx(candidate_position)
		):
			if now - stable_since >= MESH_STABLE_MSEC:
				return current
		else:
			candidate_id = current.get_instance_id()
			candidate_position = current.position
			stable_since = now
	return null


func _edit_voxel_for_mesh(mesh_instance: MeshInstance3D) -> Vector3i:
	# Renderer names are part of the normal scene-tree representation, not a
	# debug API: mesh_lod{lod}_{block_x}_{block_y}_{block_z}. Pick an interior
	# voxel so the edit unambiguously invalidates this exact rendered block.
	var parts := String(mesh_instance.name).split("_")
	if parts.size() == 5 and parts[1] == "lod0":
		return Vector3i(
			int(parts[2]) * 16 + 8,
			int(parts[3]) * 16 + 8,
			int(parts[4]) * 16 + 8
		)
	return Vector3i(
		floori(mesh_instance.position.x) + 8,
		floori(mesh_instance.position.y) + 8,
		floori(mesh_instance.position.z) + 8
	)


func _wait_for_remesh(
	terrain: Node3D,
	instance_id: int,
	old_mesh_id: int
) -> bool:
	# Remesh uploads a fresh ArrayMesh onto the SAME MeshInstance3D; the node
	# is intentionally reused (upstream parity). Wait for the mesh resource to
	# change identity while the node stays alive.
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		for current in _mesh_children(terrain):
			if (
				current.get_instance_id() == instance_id
				and current.mesh != null
				and current.mesh.get_surface_count() > 0
				and current.mesh.get_instance_id() != old_mesh_id
			):
				return true
	return false


func _wait_for_replacement(
	terrain: Node3D,
	mesh_position: Vector3,
	old_instance_id: int
) -> MeshInstance3D:
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		for current in _mesh_children(terrain):
			if (
				current.position.is_equal_approx(mesh_position)
				and current.get_instance_id() != old_instance_id
			):
				return current
	return null


func _wait_for_removal(
	terrain: Node3D,
	mesh_position: Vector3,
	instance_weakref: WeakRef
) -> bool:
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		var position_still_rendered := false
		for current in _mesh_children(terrain):
			if current.position.is_equal_approx(mesh_position):
				position_still_rendered = true
				break
		if instance_weakref.get_ref() == null and not position_still_rendered:
			return true
	return false


func _queue_free_and_wait(node: Node) -> bool:
	var node_ref: WeakRef = weakref(node)
	node.queue_free()
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while node_ref.get_ref() != null and Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
	return node_ref.get_ref() == null


func _remove_directory_tree(path: String, validated_root: String) -> bool:
	if path != validated_root and not path.begins_with(validated_root + "/"):
		return false
	for file_name in DirAccess.get_files_at(path):
		var file_path := path.path_join(file_name)
		if not file_path.begins_with(validated_root + "/"):
			return false
		if DirAccess.remove_absolute(file_path) != OK:
			return false
	for directory_name in DirAccess.get_directories_at(path):
		var child_path := path.path_join(directory_name)
		if not _remove_directory_tree(child_path, validated_root):
			return false
	return DirAccess.remove_absolute(path) == OK


func _remove_generated_directory(directory: String) -> bool:
	var absolute_path := ProjectSettings.globalize_path(directory).simplify_path()
	var user_root := ProjectSettings.globalize_path("user://").simplify_path().trim_suffix("/")
	if (
		absolute_path.get_base_dir() != user_root
		or not absolute_path.get_file().begins_with("runtime_correctness_")
	):
		return false
	if not DirAccess.dir_exists_absolute(absolute_path):
		return true
	return _remove_directory_tree(absolute_path, absolute_path)


func _snapshot_buffer_values(buffer: RefCounted) -> Array[int]:
	var values: Array[int] = []
	for channel in range(8):
		for z in range(4):
			for y in range(4):
				for x in range(4):
					values.append(int(buffer.get_voxel(x, y, z, channel)))
	return values


func _exercise_invalid_calls(terrain: Node3D, edited_voxel: Vector3i) -> void:
	var buffer: RefCounted = ClassDB.instantiate("VoxelBuffer")
	_ok(buffer != null, "VoxelBuffer exists for invalid-input checks")
	if buffer == null:
		return

	buffer.create(4, 4, 4)
	for channel in range(8):
		for z in range(4):
			for y in range(4):
				for x in range(4):
					var cell_index := x + y * 4 + z * 16
					var seeded_value := 1 + ((cell_index + channel * 17) % 127)
					buffer.set_voxel(seeded_value, x, y, z, channel)
	var values_before := _snapshot_buffer_values(buffer)

	buffer.create(-1, 4, 4)
	buffer.create(2147483647, 4, 4)
	buffer.set_voxel(255, 1, 1, 1, -1)
	buffer.set_voxel(255, 1, 1, 1, 8)
	buffer.set_voxel(255, -1, 0, 0)
	buffer.set_voxel(255, 4, 3, 3)
	buffer.set_voxel(255, 0, -1, 1, 7)
	buffer.set_voxel(255, 3, 4, 2, 7)
	buffer.fill_channel(8, 255)
	buffer.clear_channel(-1, 255)
	var values_after := _snapshot_buffer_values(buffer)
	_ok(
		buffer.get_size_x() == 4
		and buffer.get_size_y() == 4
		and buffer.get_size_z() == 4
		and values_before.size() == 4 * 4 * 4 * 8
		and values_after == values_before,
		"invalid calls preserve dimensions and all 512 seeded voxel values"
	)
	_ok(
		int(buffer.get_voxel(0, 0, 0, -1)) == 0
		and int(buffer.get_voxel(0, 0, 0, 8)) == 0
		and int(buffer.get_voxel(-1, 0, 0, 0)) == 0
		and int(buffer.get_voxel(4, 3, 3, 0)) == 0
		and int(buffer.get_voxel(0, -1, 1, 7)) == 0
		and int(buffer.get_voxel(3, 4, 2, 7)) == 0,
		"invalid channel and position getters return the neutral sentinel"
	)

	var multipass: Resource = ClassDB.instantiate("VoxelGeneratorMultipass")
	_ok(multipass != null, "VoxelGeneratorMultipass exists for invalid-count checks")
	if multipass != null:
		multipass.set_pass_count(2)
		multipass.set_pass_count(-1)
		multipass.set_pass_count(257)
		_ok(
			int(multipass.get_pass_count()) == 2,
			"invalid negative and oversized counts preserve generator state"
		)

	var mesh_count_before := int(terrain.get_mesh_block_count())
	var baseline_value := float(terrain.get_voxel_sdf(
		edited_voxel.x, edited_voxel.y, edited_voxel.z
	))
	var invalid_negative = terrain.raycast(0.0, 100.0, 0.0, 0.0, -1.0, 0.0, -1.0)
	var invalid_infinite = terrain.raycast(
		0.0, 100.0, 0.0, 0.0, -1.0, 0.0, INF
	)
	var invalid_oversized = terrain.raycast(
		0.0, 100.0, 0.0, 0.0, -1.0, 0.0, 65537.0
	)
	var invalid_edit_ok := bool(terrain.set_voxel_sdf(
		edited_voxel.x, edited_voxel.y, edited_voxel.z, NAN
	))
	var value_after := float(terrain.get_voxel_sdf(
		edited_voxel.x, edited_voxel.y, edited_voxel.z
	))
	_ok(
		invalid_negative.is_empty()
		and invalid_infinite.is_empty()
		and invalid_oversized.is_empty()
		and not invalid_edit_ok
		and int(terrain.get_mesh_block_count()) == mesh_count_before
		and is_equal_approx(value_after, baseline_value),
		"invalid raycast and SDF calls return safely without changing terrain state"
	)


func _run_lifecycle_checks() -> void:
	print("=== runtime correctness: mesh lifecycle and invalid inputs ===")
	var terrain := _new_terrain()
	_ok(terrain != null, "terrain, generator, and viewer instantiated")
	if terrain == null:
		return

	var target := await _wait_for_stable_mesh(terrain)
	_ok(
		target != null and int(terrain.get_mesh_block_count()) > 0,
		"at least one nonzero terrain mesh uploads and remains stable before edit"
	)
	_ok(
		_mesh_has_transvoxel_custom0(target),
		"Transvoxel mesh uploads four CUSTOM0 floats per vertex with RGBA_FLOAT format"
	)
	if target == null:
		_ok(
			await _queue_free_and_wait(terrain),
			"terrain fully frees after a mesh-upload timeout"
		)
		return

	var target_id := target.get_instance_id()
	var target_position := target.position
	var old_target_ref: WeakRef = weakref(target)
	var target_mesh_id := (
		target.mesh.get_instance_id() if target.mesh != null else 0
	)
	var edit_voxel := _edit_voxel_for_mesh(target)
	var old_value := float(terrain.get_voxel_sdf(edit_voxel.x, edit_voxel.y, edit_voxel.z))
	var edited_value := -1.0 if old_value >= 0.0 else 1.0
	# NOTE: do_sphere below may rewrite the same voxel; edited_value is
	# re-snapshotted afterwards so later assertions compare against reality.
	var edit_ok := bool(terrain.set_voxel_sdf(
		edit_voxel.x, edit_voxel.y, edit_voxel.z, edited_value
	))
	_ok(
		edit_ok
		and is_equal_approx(
			float(terrain.get_voxel_sdf(edit_voxel.x, edit_voxel.y, edit_voxel.z)),
			edited_value
		),
		"SDF edit succeeds and reads back while the target block is viewed"
	)
	var tool = terrain.get_voxel_tool()
	_ok(tool != null, "get_voxel_tool returns a live VoxelToolTerrain")
	if tool != null:
		# Force the strong branch: an Add sphere centered on an air voxel
		# (SDF +1) must solidify it, regardless of which mesh uploaded first
		# (the old `after != before or after < 0.0` form passed vacuously
		# whenever the pre-edit voxel was already solid).
		assert(bool(terrain.set_voxel_sdf(edit_voxel.x, edit_voxel.y, edit_voxel.z, 1.0)))
		# The canonical tool starts on the TYPE channel: an SDF brush must
		# select it first.
		tool.set_channel(int(VoxelBuffer.CHANNEL_SDF))
		tool.do_sphere(Vector3(edit_voxel.x, edit_voxel.y, edit_voxel.z), 1.5)
		var after := float(terrain.get_voxel_sdf(edit_voxel.x, edit_voxel.y, edit_voxel.z))
		_ok(after < 0.0, "VoxelToolTerrain.do_sphere solidifies a +1 SDF voxel (after=%f)" % after)
		edited_value = after
	_ok(
		bool(terrain.flush_pending_saves())
		and terrain.is_inside_tree()
		and is_equal_approx(
			float(terrain.get_voxel_sdf(edit_voxel.x, edit_voxel.y, edit_voxel.z)),
			edited_value
		),
		"explicit save flush succeeds without deactivating the viewed terrain"
	)

	var remeshed := await _wait_for_remesh(terrain, target_id, target_mesh_id)
	_ok(
		remeshed
		and old_target_ref.get_ref() != null,
		"SDF edit swaps the ArrayMesh on the same MeshInstance3D (node identity preserved)"
	)

	_exercise_invalid_calls(terrain, edit_voxel)

	if remeshed:
		var replacement_ref: WeakRef = weakref(target)
		var viewer := _viewer(terrain)
		_ok(viewer != null, "terrain viewer remains available for unload check")
		if viewer != null:
			viewer.position = Vector3(4096.0, 4096.0, 4096.0)
			var removed := await _wait_for_removal(
				terrain, target_position, replacement_ref
			)
			_ok(
				removed,
				"moving the viewer removes the old object and every mesh at its block position"
			)
			viewer.position = Vector3.ZERO
			remove_child(terrain)
			_ok(
				not terrain.is_inside_tree(),
				"successfully flushed terrain can leave the scene tree"
			)
			add_child(terrain)
			var reentered_mesh := await _wait_for_mesh(terrain)
			_ok(
				reentered_mesh != null and int(terrain.get_mesh_block_count()) > 0,
				"successfully torn-down terrain reinitializes after scene-tree re-entry"
			)

	_ok(await _queue_free_and_wait(terrain), "lifecycle terrain fully frees")


func _run_persistence_checks() -> void:
	print("=== runtime correctness: RegionFiles persistence ===")
	var directory := "user://runtime_correctness_%d_%d" % [
		OS.get_process_id(), Time.get_ticks_usec()
	]
	var terrain := _new_terrain(directory)
	_ok(terrain != null, "RegionFiles terrain and viewer instantiated")
	if terrain == null:
		_ok(
			_remove_generated_directory(directory),
			"temporary RegionFiles directory is safely removed"
		)
		return

	var target := await _wait_for_mesh(terrain)
	_ok(target != null, "RegionFiles terrain uploads a mesh")
	if target == null:
		var terrain_freed := await _queue_free_and_wait(terrain)
		_ok(terrain_freed, "RegionFiles terrain fully frees after a mesh timeout")
		if terrain_freed:
			_ok(
				_remove_generated_directory(directory),
				"temporary RegionFiles directory is safely removed"
			)
		return

	var edit_voxel := _edit_voxel_for_mesh(target)
	var old_value := float(terrain.get_voxel_sdf(edit_voxel.x, edit_voxel.y, edit_voxel.z))
	var persisted_value := -0.375 if old_value >= 0.0 else 0.375
	var edit_ok := bool(terrain.set_voxel_sdf(
		edit_voxel.x, edit_voxel.y, edit_voxel.z, persisted_value
	))
	_ok(
		edit_ok
		and is_equal_approx(
			float(terrain.get_voxel_sdf(edit_voxel.x, edit_voxel.y, edit_voxel.z)),
			persisted_value
		),
		"RegionFiles edit succeeds while its block remains viewed"
	)

	# Free without moving the viewer. VoxelTerrain._exit_tree must flush the
	# still-resident edit before the terrain core is destroyed.
	var terrain_freed := await _queue_free_and_wait(terrain)
	_ok(
		terrain_freed,
		"viewed RegionFiles terrain and stream fully free before recreation"
	)
	if not terrain_freed:
		return

	var recreated := _new_terrain(directory)
	_ok(recreated != null, "terrain recreates against the same RegionFiles directory")
	if recreated == null:
		_ok(
			_remove_generated_directory(directory),
			"temporary RegionFiles directory is safely removed"
		)
		return

	var persisted := false
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		var loaded_value := float(recreated.get_voxel_sdf(
			edit_voxel.x, edit_voxel.y, edit_voxel.z
		))
		if is_equal_approx(loaded_value, persisted_value):
			persisted = true
			break
	_ok(
		persisted,
		"edited voxel persists across terrain free and recreation while still viewed"
	)

	var recreated_freed := await _queue_free_and_wait(recreated)
	_ok(
		recreated_freed,
		"recreated RegionFiles terrain and stream fully free before cleanup"
	)
	if recreated_freed:
		_ok(
			_remove_generated_directory(directory),
			"temporary RegionFiles directory is safely removed"
		)


func _run_stream_block_checks() -> void:
	print("=== runtime correctness: stream block I/O ===")
	var directory := "user://runtime_correctness_stream_%d_%d" % [
		OS.get_process_id(), Time.get_ticks_usec()
	]
	var found := int(ClassDB.class_get_integer_constant("VoxelStream", "RESULT_BLOCK_FOUND"))
	var not_found := int(ClassDB.class_get_integer_constant("VoxelStream", "RESULT_BLOCK_NOT_FOUND"))

	# Direct block saves and loads, the way a script would back up a world.
	var stream: Resource = ClassDB.instantiate("VoxelStreamRegionFiles")
	_ok(stream != null, "VoxelStreamRegionFiles instantiates")
	if stream == null:
		return
	stream.set("directory", directory)
	_ok(
		stream.get_region_size().is_equal_approx(Vector3(32.0, 32.0, 32.0)),
		"default region edge is 32 blocks, the layout earlier builds wrote"
	)

	var saved: RefCounted = ClassDB.instantiate("VoxelBuffer")
	saved.create(16, 16, 16)
	saved.set_voxel(777, 5, 6, 7, 0)
	stream.save_voxel_block(saved, Vector3i(-3, 2, 9), 0)
	stream.flush()

	var loaded: RefCounted = ClassDB.instantiate("VoxelBuffer")
	var result := int(stream.load_voxel_block(loaded, Vector3i(-3, 2, 9), 0))
	_ok(result == found, "a saved block is found")
	_ok(loaded.get_size() == Vector3i(16, 16, 16), "an uncreated buffer takes the stored size")
	_ok(int(loaded.get_voxel(5, 6, 7, 0)) == 777, "the loaded block keeps its voxels")

	var never_saved: RefCounted = ClassDB.instantiate("VoxelBuffer")
	_ok(
		int(stream.load_voxel_block(never_saved, Vector3i(400, 0, 0), 0)) == not_found,
		"a block that was never saved is reported not found"
	)
	_ok(
		FileAccess.file_exists(directory.path_join("lod0/r.-1.0.0.vxr")),
		"the region file lands under the configured region size"
	)

	# The layout properties are enforced, not just stored.
	var too_small: RefCounted = ClassDB.instantiate("VoxelBuffer")
	too_small.create(8, 8, 8)
	stream.set("block_size_po2", 4)
	stream.save_voxel_block(too_small, Vector3i(0, 0, 0), 0)
	var still_there: RefCounted = ClassDB.instantiate("VoxelBuffer")
	_ok(
		int(stream.load_voxel_block(still_there, Vector3i(0, 0, 0), 0)) == not_found,
		"a block of another size than block_size_po2 is not saved"
	)
	_ok(_remove_generated_directory(directory), "temporary stream directory is safely removed")

	var memory: Resource = ClassDB.instantiate("VoxelStreamMemory")
	memory.save_voxel_block(saved, Vector3i(1, -2, 3), 1)
	var from_memory: RefCounted = ClassDB.instantiate("VoxelBuffer")
	_ok(
		int(memory.load_voxel_block(from_memory, Vector3i(1, -2, 3), 1)) == found,
		"VoxelStreamMemory returns a saved block"
	)
	_ok(int(from_memory.get_voxel(5, 6, 7, 0)) == 777, "the memory block keeps its voxels")
	_ok(int(memory.get_block_count()) == 1, "VoxelStreamMemory counts its blocks")
	_ok(
		int(memory.load_voxel_block(ClassDB.instantiate("VoxelBuffer"), Vector3i(1, -2, 3), 0))
			== not_found,
		"VoxelStreamMemory keeps block positions separate across LODs"
	)


## Terrain subclass recording the data blocks the core reports as entered.
class EnterRecorder extends VoxelTerrain:
	var entered: Array = []
	var edited: Array = []

	func _on_data_block_entered(info: RefCounted) -> void:
		entered.append(info)

	func _on_area_edited(area_origin: Vector3i, area_size: Vector3i) -> void:
		edited.append([area_origin, area_size])


func _run_mesher_checks() -> void:
	print("=== runtime correctness: standalone meshing ===")
	# A 20³ block: 16 voxels plus the transvoxel padding on both sides.
	var buffer: RefCounted = ClassDB.instantiate("VoxelBuffer")
	buffer.create(20, 20, 20)
	var sdf := int(VoxelBuffer.CHANNEL_SDF)
	for x in range(20):
		for y in range(20):
			for z in range(20):
				var distance := Vector3(x - 9.5, y - 9.5, z - 9.5).length() - 6.0
				buffer.set_voxel_f(distance, x, y, z, sdf)

	var transvoxel: Resource = ClassDB.instantiate("VoxelMesherTransvoxel")
	_ok(transvoxel != null, "VoxelMesherTransvoxel instantiates")
	if transvoxel == null:
		return
	var mesh: Mesh = transvoxel.build_mesh(buffer, [], {})
	_ok(mesh != null and mesh.get_surface_count() == 1, "transvoxel build_mesh returns a one-surface mesh")
	if mesh == null:
		return
	var vertices: PackedVector3Array = mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	_ok(vertices.size() > 0 and vertices.size() == int(transvoxel.build_vertex_count(buffer, false)),
		"build_mesh emits the vertices build_vertex_count announces")
	_ok(transvoxel.build_triangle_count(buffer, false) == mesh.surface_get_arrays(0)[Mesh.ARRAY_INDEX].size() / 3,
		"build_triangle_count matches the mesh")
	var bounds := mesh.get_aabb()
	_ok(bounds.position.x >= 0.0 and bounds.end.x <= 20.0 and bounds.position.y >= 0.0 and bounds.end.y <= 20.0,
		"transvoxel vertices stay inside the padded buffer")

	var material := StandardMaterial3D.new()
	var with_material: Mesh = transvoxel.build_mesh(buffer, [null, material], {})
	_ok(with_material != null and with_material.surface_get_material(0) == null,
		"a null material slot leaves the surface without a material")
	var material_first := StandardMaterial3D.new()
	var with_first: Mesh = transvoxel.build_mesh(buffer, [material_first], {})
	_ok(with_first != null and with_first.surface_get_material(0) == material_first,
		"build_mesh assigns the material of a surface's material index")

	# Transition cells need the surface to cross the block's border. The
	# sphere above ends before it, so use one reaching every face.
	var crossing: RefCounted = ClassDB.instantiate("VoxelBuffer")
	crossing.create(20, 20, 20)
	for x in range(20):
		for y in range(20):
			for z in range(20):
				var distance := Vector3(x - 9.5, y - 9.5, z - 9.5).length() - 10.5
				crossing.set_voxel_f(distance, x, y, z, sdf)
	var transition: Mesh = transvoxel.build_transition_mesh(crossing, 0)
	_ok(transition != null and transition.get_class() == "ArrayMesh" and transition.get_surface_count() == 1,
		"build_transition_mesh returns an ArrayMesh of the face's transition cells")
	if transition != null:
		_ok(transition.surface_get_arrays(0)[Mesh.ARRAY_VERTEX].size() > 0,
			"the transition mesh has vertices where the surface crosses the face")
	_ok(transvoxel.build_transition_mesh(crossing, 6) == null, "an invalid transition direction gives no mesh")
	_ok(transvoxel.build_transition_mesh(buffer, 0) == null,
		"a surface that stays inside the block gives no transition mesh")

	# An untyped array holding nulls is what scripts usually pass.
	var untyped: Mesh = transvoxel.build_mesh(buffer, [null], {})
	_ok(untyped != null and untyped.get_surface_count() == 1, "build_mesh accepts an untyped materials array")

	var empty: Mesh = transvoxel.build_mesh(ClassDB.instantiate("VoxelBuffer"), [], {})
	_ok(empty == null, "build_mesh of an uncreated buffer gives no mesh")

	var blocky: Resource = ClassDB.instantiate("VoxelMesherBlocky")
	_ok(blocky != null, "VoxelMesherBlocky instantiates")
	if blocky != null:
		var library: Resource = ClassDB.instantiate("VoxelBlockyLibrary")
		library.add_solid_model(1.0, 0.0, 0.0)
		blocky.set_library(library)
		var cube: RefCounted = ClassDB.instantiate("VoxelBuffer")
		cube.create(18, 18, 18)
		cube.set_voxel(1, 9, 9, 9, int(VoxelBuffer.CHANNEL_TYPE))
		var cube_mesh: Mesh = blocky.build_mesh(cube, [], {})
		_ok(cube_mesh != null and cube_mesh.get_surface_count() == 1, "blocky build_mesh meshes a placed model")
		_ok(cube_mesh != null and cube_mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX].size() == 24,
			"the placed model is one cube: 24 vertices")
		_ok(int(blocky.build_vertex_count(cube)) == 24, "blocky build_vertex_count uses the assigned library")

	var cubes: Resource = ClassDB.instantiate("VoxelMesherCubes")
	_ok(cubes != null, "VoxelMesherCubes instantiates")
	if cubes != null:
		var image := Image.create(4, 4, false, Image.FORMAT_RGBA8)
		for y in range(4):
			for x in range(4):
				var opaque := (x + y) % 2 == 0
				image.set_pixel(x, y, Color(1.0, 0.0, 0.0, 1.0 if opaque else 0.0))
		var from_image: Mesh = cubes.generate_mesh_from_image(image, 1.0)
		_ok(from_image != null and from_image.get_surface_count() >= 1, "generate_mesh_from_image builds a mesh")
		if from_image != null:
			var image_bounds := from_image.get_aabb()
			_ok(image_bounds.position.x >= -2.5 and image_bounds.end.x <= 2.5,
				"the image mesh is centered on the X axis")
			_ok(cubes.generate_mesh_from_image(image, 0.0) == null, "a zero voxel size is refused")

		var palette: Resource = ClassDB.instantiate("VoxelColorPalette")
		palette.set_color(1, Color(0.25, 0.5, 0.75, 1.0))
		cubes.set_color_mode(int(VoxelMesherCubes.COLOR_MESHER_PALETTE))
		cubes.set_palette(palette)
		var colored: RefCounted = ClassDB.instantiate("VoxelBuffer")
		colored.create(6, 6, 6)
		colored.set_voxel(1, 3, 3, 3, int(VoxelBuffer.CHANNEL_COLOR))
		var colored_mesh: Mesh = cubes.build_mesh(colored, [], {})
		_ok(colored_mesh != null and colored_mesh.get_surface_count() == 1, "cubes build_mesh meshes a colored voxel")
		if colored_mesh != null:
			# The palette stores 8-bit colors, like upstream.
			var color: Color = colored_mesh.surface_get_arrays(0)[Mesh.ARRAY_COLOR][0]
			var expected := Color(0.25, 0.5, 0.75, 1.0)
			_ok(
				absf(color.r - expected.r) < 1.0 / 255.0
				and absf(color.g - expected.g) < 1.0 / 255.0
				and absf(color.b - expected.b) < 1.0 / 255.0
				and color.a == 1.0,
				"the palette color reaches the mesh"
			)
		var cubes_material := StandardMaterial3D.new()
		cubes.set_material_by_index(int(VoxelMesherCubes.MATERIAL_OPAQUE), cubes_material)
		var opaque_mesh: Mesh = cubes.build_mesh(colored, [], {})
		_ok(opaque_mesh != null and opaque_mesh.surface_get_material(0) == cubes_material,
			"set_material_by_index reaches the opaque surface")

	var base: Resource = ClassDB.instantiate("VoxelMesher")
	_ok(base.build_mesh(buffer, [], {}) == null, "the abstract VoxelMesher has no mesher")


func _run_terrain_api_checks() -> void:
	print("=== runtime correctness: terrain API ===")
	var directory := "user://runtime_correctness_api_%d_%d" % [
		OS.get_process_id(), Time.get_ticks_usec()
	]
	var terrain := EnterRecorder.new()
	terrain.set("block_enter_notification_enabled", true)
	terrain.set("area_edit_notification_enabled", true)
	terrain.set("bounds", AABB(Vector3(-100.5, -200.5, -300.5), Vector3(400.0, 201.0, 300.0)))
	# Rounded to voxels, then outwards to whole data blocks of 16 voxels.
	var snapped_bounds := AABB(Vector3(-112.0, -208.0, -304.0), Vector3(416.0, 208.0, 304.0))
	_ok(
		terrain.get_bounds().is_equal_approx(snapped_bounds),
		"bounds snaps to data blocks before the terrain is ready"
	)
	var generator: Resource = ClassDB.instantiate("VoxelGeneratorWaves")
	terrain.set_generator(generator)
	var stream: Resource = ClassDB.instantiate("VoxelStreamRegionFiles")
	stream.set("directory", directory)
	terrain.set_stream(stream)
	var loaded: Array = []
	terrain.connect("block_loaded", func(position: Vector3i) -> void: loaded.append(position))
	var viewer: Node3D = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 48)
	terrain.add_child(viewer)
	add_child(terrain)
	_ok(
		terrain.get_bounds().is_equal_approx(snapped_bounds),
		"the ready terrain streams within the assigned bounds"
	)
	_ok(terrain.voxel_to_data_block(Vector3(31.9, -0.1, 5.0)) == Vector3i(1, -1, 0),
		"voxel_to_data_block rounds voxel positions down into blocks")

	var target := await _wait_for_mesh(terrain)
	_ok(target != null, "terrain with an assigned stream uploads a mesh")
	if target == null:
		await _queue_free_and_wait(terrain)
		_remove_generated_directory(directory)
		return

	_ok(loaded.size() > 0, "block_loaded is emitted while the terrain loads")
	var block_coordinates := true
	for position in loaded:
		if not terrain.has_data_block(position):
			block_coordinates = false
	_ok(block_coordinates, "block_loaded reports block positions")
	_ok(terrain.entered.size() == loaded.size(), "_on_data_block_entered runs once per loaded block")
	if not terrain.entered.is_empty():
		var info: RefCounted = terrain.entered[0]
		var entered_voxels: RefCounted = info.get_voxels()
		_ok(
			info.get_class() == "VoxelDataBlockEnterInfo" and info.get_lod_index() == 0
			and entered_voxels != null and entered_voxels.get_size() == Vector3i(16, 16, 16),
			"the enter info carries the block position and a copy of its voxels"
		)

	var statistics: Dictionary = terrain.get_statistics()
	_ok(
		statistics.has("updated_blocks") and statistics.has("dropped_block_meshs")
		and int(statistics["updated_blocks"]) >= 1 and statistics["unmeasured"] is PackedStringArray,
		"get_statistics returns the upstream keys with measured mesh counts"
	)

	# A data block can load before its meshes are in range: pick the block of
	# a mesh the terrain uploaded.
	var block_position: Vector3i = terrain.voxel_to_data_block(target.position)
	var block_origin: Vector3i = block_position * int(terrain.get_data_block_size())
	var area := AABB(Vector3(block_origin), Vector3(16.0, 16.0, 16.0))
	_ok(terrain.is_area_meshed(area), "a loaded block's area is meshed, mesh or not")
	_ok(not terrain.is_area_meshed(AABB(Vector3(5000.0, 5000.0, 5000.0), Vector3(16.0, 16.0, 16.0))),
		"an area outside the viewers' range is not meshed")
	_ok(terrain.is_area_meshed(AABB(Vector3.ZERO, Vector3.ZERO)), "an empty area counts as meshed")

	# Replace a resident block by a uniform value: its meshes are invalidated,
	# then rebuilt.
	var sdf_channel := int(VoxelBuffer.CHANNEL_SDF)
	var replacement: RefCounted = ClassDB.instantiate("VoxelBuffer")
	replacement.create(16, 16, 16)
	replacement.fill_channel(sdf_channel, 100)
	var replacement_sdf := float(replacement.get_voxel_f(0, 0, 0, sdf_channel))
	_ok(terrain.try_set_block_data(block_position, replacement), "a resident block accepts new data")
	_ok(
		is_equal_approx(float(terrain.get_voxel_sdf(block_origin.x, block_origin.y, block_origin.z)), replacement_sdf),
		"the replaced block holds the new voxels"
	)
	_ok(not terrain.try_set_block_data(Vector3i(5000, 5000, 5000), replacement),
		"a block that never loaded is refused")
	var too_small: RefCounted = ClassDB.instantiate("VoxelBuffer")
	too_small.create(8, 8, 8)
	_ok(not terrain.try_set_block_data(block_position, too_small), "a buffer of another block size is refused")
	# A buffer of other channel depths is converted to the terrain's: the
	# distances keep their value.
	var shallow: RefCounted = ClassDB.instantiate("VoxelBuffer")
	shallow.create(16, 16, 16)
	shallow.set_channel_depth(sdf_channel, int(VoxelBuffer.DEPTH_8_BIT))
	shallow.fill_channel(sdf_channel, 100)
	var shallow_sdf := float(shallow.get_voxel_f(0, 0, 0, sdf_channel))
	_ok(shallow_sdf != replacement_sdf, "the shallower buffer reads another distance for the same raw value")
	_ok(terrain.try_set_block_data(block_position, shallow), "a buffer of another channel depth is accepted")
	_ok(
		absf(float(terrain.get_voxel_sdf(block_origin.x, block_origin.y, block_origin.z)) - shallow_sdf) < 0.02,
		"the distances of a converted buffer keep their value"
	)
	var remeshed := false
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		if terrain.is_area_meshed(area):
			remeshed = true
			break
	_ok(remeshed, "the replaced block is meshed again")

	var metadata_seen: Array = []
	var tool: RefCounted = terrain.get_voxel_tool()
	tool.set_voxel_metadata(block_origin, {"kind": "test"})
	tool.for_each_voxel_metadata_in_area(
		AABB(Vector3(block_origin), Vector3(16.0, 16.0, 16.0)),
		func(position: Vector3i, meta: Variant) -> void: metadata_seen.append([position, meta])
	)
	_ok(
		metadata_seen.size() == 1 and metadata_seen[0][0] == block_origin
		and metadata_seen[0][1] == {"kind": "test"},
		"for_each_voxel_metadata_in_area visits the voxels holding metadata"
	)

	# Saving hands the modified block to the stream the terrain was given.
	var edit_voxel := block_origin + Vector3i(3, 4, 5)
	_ok(terrain.set_voxel_sdf(edit_voxel.x, edit_voxel.y, edit_voxel.z, 0.375), "an edit is accepted")
	await get_tree().process_frame
	await get_tree().process_frame
	# Two replacements, one metadata edit and the voxel edit: each is an edit
	# of that block, and each is reported once.
	var reported_edits_only_this_block := true
	for edited_area in terrain.edited:
		if edited_area[0] != block_origin or edited_area[1] != Vector3i(16, 16, 16):
			reported_edits_only_this_block = false
	_ok(
		terrain.edited.size() == 4 and reported_edits_only_this_block,
		"_on_area_edited reports the block of every edit once"
	)
	var edited_sdf := float(terrain.get_voxel_sdf(edit_voxel.x, edit_voxel.y, edit_voxel.z))
	_ok(absf(edited_sdf - 0.375) < 0.01, "the edit is stored within the SDF quantization step")
	var tracker: RefCounted = terrain.save_modified_blocks()
	_ok(
		tracker != null and tracker.get_class() == "VoxelSaveCompletionTracker" and tracker.is_complete()
		and tracker.get_total_tasks() == 1,
		"save_modified_blocks returns a completed tracker"
	)
	terrain.save_block(block_position)
	var saved_block: RefCounted = ClassDB.instantiate("VoxelBuffer")
	var found := int(ClassDB.class_get_integer_constant("VoxelStream", "RESULT_BLOCK_FOUND"))
	_ok(stream.load_voxel_block(saved_block, block_position, 0) == found, "the edited block reaches its stream")
	_ok(
		is_equal_approx(float(saved_block.get_voxel_f(3, 4, 5, sdf_channel)), edited_sdf),
		"the saved block holds the edit"
	)
	# A node is not reference-counted: free it once checked.
	var abstract_node: Node = ClassDB.instantiate("VoxelNode")
	_ok(abstract_node.get_voxel_tool() == null, "the abstract VoxelNode has no voxel tool")
	abstract_node.free()

	var terrain_freed := await _queue_free_and_wait(terrain)
	_ok(terrain_freed, "terrain with an assigned stream fully frees")
	if terrain_freed:
		_ok(_remove_generated_directory(directory), "temporary terrain API directory is safely removed")


## Generators registered under their canonical name feed the terrain the same
## way: `VoxelGeneratorNoise2D` takes its sampler from a noise resource.
func _run_generator_checks() -> void:
	print("=== runtime correctness: noise 2D generator ===")
	var sdf := int(VoxelBuffer.CHANNEL_SDF)
	var generator: Resource = ClassDB.instantiate("VoxelGeneratorNoise2D")
	_ok(generator != null, "VoxelGeneratorNoise2D instantiates")
	if generator == null:
		return
	_ok(
		is_equal_approx(float(generator.get("height_range")), 200.0)
		and generator.get("noise") == null
		and generator.get("curve") == null,
		"VoxelGeneratorNoise2D starts with the upstream defaults"
	)

	# Without a noise resource the generator refuses to write.
	var buffer: RefCounted = ClassDB.instantiate("VoxelBuffer")
	buffer.create(8, 8, 8)
	buffer.fill_channel(sdf, 100)
	generator.generate_block(buffer, Vector3(0, 0, 0), 0)
	_ok(
		int(buffer.get_voxel(0, 0, 0, sdf)) == 100,
		"VoxelGeneratorNoise2D leaves the buffer untouched without a noise resource"
	)

	# With one, a column holds air above a solid surface.
	var noise: Resource = ClassDB.instantiate("ZN_FastNoiseLite")
	noise.set("frequency", 0.02)
	generator.set("noise", noise)
	var block: RefCounted = ClassDB.instantiate("VoxelBuffer")
	block.create(2, 192, 2)
	block.set_channel_depth(sdf, int(VoxelBuffer.DEPTH_32_BIT))
	generator.generate_block(block, Vector3(0, -64, 0), 0)
	var solid := -1
	var air := -1
	for y in 192:
		var value := float(block.get_voxel_f(0, y, 0, sdf))
		if value < 0.0 and solid == -1:
			solid = y
		if value > 0.0:
			air = y
	_ok(
		solid != -1 and air != -1 and solid < air,
		"VoxelGeneratorNoise2D carves a surface inside its height range (solid y=%d, air y=%d)" % [
			solid - 64, air - 64]
	)

	# The generator gives what its resource gives: the column above `(x, z)`
	# is `y - height` for `height_start + height_range * (noise + 1) / 2`, with
	# Godot's own noise resource. Every setting is set on both sides: the two
	# resources do not start with the same octaves. Then the same noise with a
	# domain warp on it, a fractal one whose lacunarity and gain are not the
	# library's: the generator follows where Godot's warp samples.
	var godot_noise := FastNoiseLite.new()
	godot_noise.seed = 4
	godot_noise.frequency = 0.03
	godot_noise.noise_type = FastNoiseLite.TYPE_VALUE
	godot_noise.fractal_type = FastNoiseLite.FRACTAL_RIDGED
	godot_noise.fractal_octaves = 3
	var warped := godot_noise.duplicate()
	warped.domain_warp_enabled = true
	warped.domain_warp_type = FastNoiseLite.DOMAIN_WARP_SIMPLEX_REDUCED
	warped.domain_warp_frequency = 0.11
	warped.domain_warp_amplitude = 18.0
	warped.domain_warp_fractal_type = FastNoiseLite.DOMAIN_WARP_FRACTAL_PROGRESSIVE
	warped.domain_warp_fractal_octaves = 3
	warped.domain_warp_fractal_lacunarity = 3.5
	warped.domain_warp_fractal_gain = 0.6
	var origin := Vector3i(7, -32, -9)
	var exact: RefCounted = null
	for resource in [godot_noise, warped]:
		generator.set("noise", resource)
		var made: RefCounted = ClassDB.instantiate("VoxelBuffer")
		made.create(2, 64, 2)
		made.set_channel_depth(sdf, int(VoxelBuffer.DEPTH_32_BIT))
		generator.generate_block(made, origin, 0)
		var worst := 0.0
		for x in 2:
			for z in 2:
				var n: float = resource.get_noise_2d(x + origin.x, z + origin.z)
				var height: float = -50.0 + 200.0 * (0.5 + 0.5 * n)
				for y in 64:
					worst = maxf(worst, absf(float(made.get_voxel_f(x, y, z, sdf)) - ((y + origin.y) - height)))
		_ok(
			worst < 1e-4,
			"a column is y - (height_start + height_range * (noise + 1) / 2) of Godot's noise%s (%s)"
				% [", its domain warp included" if resource == warped else "", String.num_scientific(worst)]
		)
		if resource == godot_noise:
			exact = made
	# The port's own resource, set the same, gives the same block.
	var port_noise: Resource = ClassDB.instantiate("ZN_FastNoiseLite")
	port_noise.set("seed", 4)
	port_noise.set("frequency", 0.03)
	port_noise.set("noise_type", ZN_FastNoiseLite.TYPE_VALUE)
	port_noise.set("fractal_type", ZN_FastNoiseLite.FRACTAL_RIDGED)
	port_noise.set("fractal_octaves", 3)
	generator.set("noise", port_noise)
	var again: RefCounted = ClassDB.instantiate("VoxelBuffer")
	again.create(2, 64, 2)
	again.set_channel_depth(sdf, int(VoxelBuffer.DEPTH_32_BIT))
	generator.generate_block(again, origin, 0)
	var worst := 0.0
	for i in 2 * 64 * 2:
		worst = maxf(
			worst,
			absf(float(again.get_voxel_f(i % 2, (i / 2) % 64, i / 128, sdf)) - float(exact.get_voxel_f(i % 2, (i / 2) % 64, i / 128, sdf)))
		)
	_ok(worst == 0.0, "the port's noise resource gives the same block (%s)" % String.num_scientific(worst))

	# The 3D generator gives `(noise + bias) / frequency` of its resource, the
	# bias a ramp from -1 to 1 across the generator's height range. The noise
	# has an independent fractal domain warp, which the 3D formula follows too.
	var noise3: Resource = ClassDB.instantiate("VoxelGeneratorNoise")
	var fast3 := FastNoiseLite.new()
	fast3.frequency = 0.02
	fast3.seed = 9
	fast3.domain_warp_enabled = true
	fast3.domain_warp_type = FastNoiseLite.DOMAIN_WARP_BASIC_GRID
	fast3.domain_warp_frequency = 0.07
	fast3.domain_warp_amplitude = 12.0
	fast3.domain_warp_fractal_type = FastNoiseLite.DOMAIN_WARP_FRACTAL_INDEPENDENT
	fast3.domain_warp_fractal_octaves = 3
	fast3.domain_warp_fractal_lacunarity = 4.5
	fast3.domain_warp_fractal_gain = 0.35
	noise3.set("noise", fast3)
	var block3: RefCounted = ClassDB.instantiate("VoxelBuffer")
	block3.create(2, 8, 2)
	block3.set_channel_depth(sdf, int(VoxelBuffer.DEPTH_32_BIT))
	var origin3 := Vector3i(5, 10, -3)
	noise3.generate_block(block3, origin3, 0)
	var start: float = noise3.get("height_start")
	var span: float = noise3.get("height_range")
	worst = 0.0
	for x in 2:
		for z in 2:
			for y in 8:
				var at := Vector3i(x, y, z) + origin3
				var expected: float = (fast3.get_noise_3d(at.x, at.y, at.z) + 2.0 * (at.y - start) / span - 1.0) * 50.0
				worst = maxf(worst, absf(float(block3.get_voxel_f(x, y, z, sdf)) - expected))
	_ok(
		worst < 1e-3,
		"VoxelGeneratorNoise gives (noise + bias) / frequency of its resource's 3D noise, its domain warp included (%s)"
			% String.num_scientific(worst)
	)

	# A constant Godot `Curve` flattens the terrain: two far apart columns
	# share their surface height.
	var flat_curve := Curve.new()
	flat_curve.add_point(Vector2(0.0, 0.5))
	flat_curve.add_point(Vector2(1.0, 0.5))
	generator.set("curve", flat_curve)
	var surface_of := func(x: int, z: int) -> int:
		var column: RefCounted = ClassDB.instantiate("VoxelBuffer")
		column.create(1, 192, 1)
		column.set_channel_depth(sdf, int(VoxelBuffer.DEPTH_32_BIT))
		generator.generate_block(column, Vector3(x, -64, z), 0)
		for y in range(191, -1, -1):
			if float(column.get_voxel_f(0, y, 0, sdf)) < 0.0:
				return y
		return -1
	_ok(
		surface_of.call(0, 0) == surface_of.call(37, -11),
		"a constant Curve gives every column the same surface"
	)

	# The terrain resolves the generator and pages its meshes.
	var terrain := ClassDB.instantiate("VoxelTerrain") as Node3D
	var terrain_generator: Resource = ClassDB.instantiate("VoxelGeneratorNoise2D")
	terrain_generator.set("noise", ClassDB.instantiate("ZN_FastNoiseLite"))
	terrain_generator.set("curve", null)
	terrain.set_generator(terrain_generator)
	var viewer := ClassDB.instantiate("VoxelViewer") as Node3D
	viewer.set("view_distance", 48)
	terrain.add_child(viewer)
	add_child(terrain)
	var mesh := await _wait_for_mesh(terrain)
	_ok(mesh != null, "terrain pages meshes with a VoxelGeneratorNoise2D generator")
	_ok(await _queue_free_and_wait(terrain), "noise 2D terrain fully frees")


func _run_collision_only_checks() -> void:
	print("=== runtime correctness: collision-only demand ===")
	var terrain := ClassDB.instantiate("VoxelTerrain") as Node3D
	var viewer := ClassDB.instantiate("VoxelViewer") as Node3D
	var generator := ClassDB.instantiate("VoxelGeneratorWaves") as Resource
	if terrain == null or viewer == null or generator == null:
		_ok(false, "collision-only terrain dependencies exist")
		return
	terrain.set_generator(generator)
	terrain.set_generate_collision(true)
	viewer.set_view_distance(48)
	viewer.set_requires_visuals(false)
	viewer.set_requires_collisions(true)
	terrain.add_child(viewer)
	add_child(terrain)
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	var has_collider := false
	while Time.get_ticks_msec() < deadline and not has_collider:
		await get_tree().process_frame
		for child in terrain.get_children():
			if child is MeshInstance3D:
				for body in child.get_children():
					if body is StaticBody3D and body.collision_layer != 0:
						has_collider = true
	_ok(has_collider, "collision-only viewer receives active physics bodies")
	var has_visual := false
	for child in terrain.get_children():
		if child is MeshInstance3D and child.visible:
			has_visual = true
	_ok(not has_visual, "collision-only viewer does not activate visual meshes")
	viewer.set_requires_visuals(true)
	deadline = Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline and not has_visual:
		await get_tree().process_frame
		for child in terrain.get_children():
			if child is MeshInstance3D and child.visible and child.mesh != null:
				has_visual = true
	_ok(has_visual, "visual demand activates the retained terrain")
	_ok(await _queue_free_and_wait(terrain), "collision-only terrain fully frees")


## The look upstream `VoxelNode` gives a terrain reaches its meshes, the debug
## draw follows its flags, viewers tell their network peers, and the memory
## stream can fake a slow save.
func _run_node_checks() -> void:
	print("=== runtime correctness: node look, debug draw, peers, save latency ===")
	var terrain := ClassDB.instantiate("VoxelTerrain") as Node3D
	var generator := ClassDB.instantiate("VoxelGeneratorWaves") as Resource
	var viewer := ClassDB.instantiate("VoxelViewer") as Node3D
	if terrain == null or generator == null or viewer == null:
		_ok(false, "node look terrain dependencies exist")
		return
	terrain.set_generator(generator)
	_ok(
		bool(terrain.get_generate_collisions()),
		"a terrain generates colliders by default, as upstream does")
	terrain.render_layers_mask = 5
	terrain.gi_mode = 2
	terrain.cast_shadow = 0
	viewer.set("view_distance", 48)
	terrain.add_child(viewer)
	add_child(terrain)
	var mesh := await _wait_for_stable_mesh(terrain)
	var born_with := true
	for node in _mesh_children(terrain):
		if node.layers != 5 or node.gi_mode != 2 or node.cast_shadow != 0:
			born_with = false
	_ok(mesh != null and born_with, "meshes are born with the look of their terrain")
	terrain.render_layers_mask = 3
	terrain.gi_mode = 1
	terrain.cast_shadow = 3
	var changed := true
	for node in _mesh_children(terrain):
		if node.layers != 3 or node.gi_mode != 1 or node.cast_shadow != 3:
			changed = false
	_ok(changed, "a change of the look reaches every mesh at once")
	terrain.set_gi_mode(9)
	terrain.set_cast_shadow(-1)
	_ok(
		terrain.gi_mode == 1 and terrain.cast_shadow == 3,
		"an unknown GI mode or shadow setting is refused")

	# The conversion upstream `VoxelNode` gives the terrain: its shown blocks
	# as plain nodes.
	var shown := 0
	for node in _mesh_children(terrain):
		if node.visible and node.mesh != null:
			shown += 1
	var nodes: Node3D = terrain.convert_to_nodes(0)
	var converted := 0
	var hidden := 0
	var named := true
	for block in nodes.get_children():
		if block is MeshInstance3D:
			converted += 1
			if not block.visible:
				hidden += 1
			if not String(block.name).begins_with("Block_"):
				named = false
	_ok(
		shown > 0 and converted == shown and hidden == 0 and named,
		"the terrain converts to nodes holding its shown blocks (%d)" % converted)
	nodes.free()

	# The debug draw: a box per block with a mesh or a collider.
	_ok(terrain.get_node_or_null("__voxel_debug_draw") == null, "the debug draw is off by default")
	terrain.debug_set_draw_enabled(true)
	_ok(_debug_vertices(terrain) == 0, "on, without a flag, it draws nothing")
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS, true)
	var blocks := 0
	for node in _mesh_children(terrain):
		if String(node.name).begins_with("mesh_lod") and (node.mesh != null or node.get_child_count() > 0):
			blocks += 1
	_ok(
		blocks > 0 and _debug_vertices(terrain) == 24 * blocks,
		"a box per block with a mesh or a collider (%d of %d)" % [_debug_vertices(terrain) / 24, blocks])
	var colors: PackedColorArray = terrain.get_node("__voxel_debug_draw").mesh.surface_get_arrays(0)[Mesh.ARRAY_COLOR]
	_ok(
		colors.size() == 24 * blocks and colors[0].is_equal_approx(Color(1, 1, 0)),
		"yellow for a block with its mesh and its collider")
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_VOLUME_BOUNDS, true)
	_ok(_debug_vertices(terrain) == 24 * (blocks + 1), "the bounds of the volume add one box")
	var tool = terrain.get_voxel_tool()
	tool.set_voxel_metadata(Vector3i(3, 33, 3), "gold")
	tool.set_voxel_metadata(Vector3i(7, 31, 9), 42)
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS, false)
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_VOLUME_BOUNDS, false)
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_VOXEL_METADATA, true)
	_ok(_debug_vertices(terrain) == 48, "a box per voxel with metadata")
	terrain.debug_set_draw_enabled(false)
	_ok(terrain.get_node_or_null("__voxel_debug_draw") == null, "off takes the lines away")

	# Viewers tell which network peer they stand for.
	var near_peer: int = int(viewer.get("network_peer_id"))
	var far := ClassDB.instantiate("VoxelViewer") as Node3D
	far.set("view_distance", 16)
	far.set("network_peer_id", 9)
	far.position = Vector3(400.0, 0.0, 0.0)
	terrain.add_child(far)
	_ok(int(far.get("network_peer_id")) == 9, "a viewer keeps its network peer id")
	var near: PackedInt32Array = terrain.get_viewer_network_peer_ids_in_area(Vector3i.ZERO, Vector3i(16, 16, 16))
	var far_ids: PackedInt32Array = terrain.get_viewer_network_peer_ids_in_area(Vector3i(396, -4, -4), Vector3i(8, 8, 8))
	_ok(
		near.size() == 1 and near[0] == near_peer,
		"the box by the first viewer reaches that viewer alone (%s)" % str(near))
	_ok(far_ids.size() == 1 and far_ids[0] == 9, "the box by the far one reaches it alone (%s)" % str(far_ids))

	# The vertical ratio turns what a viewer loads from a cube into a flat
	# slice. The waves surface lies some 40 to 80 voxels below zero, where a
	# viewer reaching 48 voxels up and down loads three rows of blocks. At a
	# ratio of 0.15 it reaches 7 voxels each way: the two rows of its height.
	far.queue_free()
	await get_tree().process_frame
	viewer.position = Vector3(1200.0, -48.0, 0.0)
	var cube: Array = await _settled_mesh_rows(terrain)
	viewer.set("view_distance_vertical_ratio", 0.15)
	var slice: Array = await _settled_mesh_rows(terrain)
	_ok(
		cube.size() == 3 and slice == [-4, -3],
		"a vertical ratio of 0.15 keeps the meshes to two rows (%s of %s)" % [str(slice), str(cube)])
	viewer.set("view_distance_vertical_ratio", 1.0)
	_ok(await _settled_mesh_rows(terrain) == cube, "and the full ratio loads the three rows again")
	_ok(await _queue_free_and_wait(terrain), "terrain frees after its node checks")

	var stream := ClassDB.instantiate("VoxelStreamMemory") as Resource
	stream.set("artificial_save_latency_usec", 60_000)
	var buffer = ClassDB.instantiate("VoxelBuffer")
	buffer.create(16, 16, 16)
	var start := Time.get_ticks_usec()
	stream.save_voxel_block(buffer, Vector3i(1, 2, 3), 0)
	var elapsed := Time.get_ticks_usec() - start
	_ok(elapsed >= 55_000, "a save of the memory stream takes its latency (%d usec)" % elapsed)
	stream.set("artificial_save_latency_usec", 0)
	start = Time.get_ticks_usec()
	stream.save_voxel_block(buffer, Vector3i(1, 2, 4), 0)
	_ok(Time.get_ticks_usec() - start < 30_000, "and none without it")


## A viewer that asks for data block notifications is told of the blocks
## entering its reach, with its network peer, while the terrain asks for none
## and another viewer gets nothing.
func _run_viewer_notification_checks() -> void:
	print("=== runtime correctness: viewer notifications ===")
	var terrain := EnterRecorder.new()
	terrain.set_generator(ClassDB.instantiate("VoxelGeneratorWaves") as Resource)
	var asking := ClassDB.instantiate("VoxelViewer") as Node3D
	asking.set("view_distance", 32)
	asking.set("requires_data_block_notifications", true)
	asking.set("network_peer_id", 7)
	terrain.add_child(asking)
	var silent := ClassDB.instantiate("VoxelViewer") as Node3D
	silent.set("view_distance", 32)
	silent.position = Vector3(400.0, 0.0, 0.0)
	terrain.add_child(silent)
	var loaded: Array = []
	terrain.connect("block_loaded", func(position: Vector3i) -> void: loaded.append(position))
	add_child(terrain)
	var mesh := await _wait_for_stable_mesh(terrain)
	_ok(mesh != null and not loaded.is_empty(), "blocks load around both viewers")
	# The reach of a viewer 32 voxels away is the blocks from -2 to 2 on each axis.
	var in_reach := true
	var with_peer := true
	for info in terrain.entered:
		var block := Vector3i(info.block_x, info.block_y, info.block_z)
		if absi(block.x) > 2 or absi(block.y) > 2 or absi(block.z) > 2:
			in_reach = false
		if int(info.get_network_peer_id()) != 7:
			with_peer = false
	var in_reach_loaded := 0
	for position: Vector3i in loaded:
		if absi(position.x) <= 2 and absi(position.y) <= 2 and absi(position.z) <= 2:
			in_reach_loaded += 1
	_ok(
		not terrain.entered.is_empty() and in_reach and terrain.entered.size() == in_reach_loaded,
		"the asking viewer is told of every block entering its reach, and only those (%d of %d)" % [terrain.entered.size(), in_reach_loaded])
	_ok(with_peer, "each with the network peer of that viewer")
	_ok(
		terrain.entered.size() < loaded.size(),
		"and nothing of the blocks by the other viewer (%d of %d loaded)" % [terrain.entered.size(), loaded.size()])
	_ok(await _queue_free_and_wait(terrain), "terrain frees after its viewer notifications")


## Rows of blocks in which the terrain shows a mesh, once they have stopped
## changing for a while.
func _settled_mesh_rows(terrain: Node3D) -> Array:
	var previous: Array = []
	var stable := 0
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while stable < 20 and Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		var seen := {}
		for node in _mesh_children(terrain):
			if node.mesh != null:
				# mesh_lod0_{x}_{y}_{z}
				seen[int(String(node.name).split("_")[3])] = true
		var rows: Array = seen.keys()
		rows.sort()
		if rows == previous and not rows.is_empty():
			stable += 1
		else:
			stable = 0
			previous = rows
	return previous


## Vertices of the lines of the debug draw: a box of 12 edges holds 24.
func _debug_vertices(terrain: Node3D) -> int:
	var overlay := terrain.get_node_or_null("__voxel_debug_draw")
	if overlay == null:
		return 0
	return overlay.mesh.surface_get_array_len(0)


## A stream that saves generator output keeps the blocks a generator fills as
## the terrain loads them. Off, as by default, it keeps only edits.
func _run_generator_output_checks() -> void:
	print("=== runtime correctness: generator output in the stream ===")
	for enabled: bool in [false, true]:
		var stream: Resource = ClassDB.instantiate("VoxelStreamMemory")
		stream.set_save_generator_output(enabled)
		var terrain := ClassDB.instantiate("VoxelTerrain") as Node3D
		terrain.set_generator(ClassDB.instantiate("VoxelGeneratorFlat") as Resource)
		terrain.set("stream", stream)
		var viewer := ClassDB.instantiate("VoxelViewer") as Node3D
		viewer.set_view_distance(32)
		terrain.add_child(viewer)
		add_child(terrain)
		var mesh := await _wait_for_stable_mesh(terrain)
		var kept := int(stream.get_block_count())
		if enabled:
			_ok(
				mesh != null and kept > 0,
				"with save_generator_output, the stream keeps what the generator fills (%d blocks)" % kept)
		else:
			_ok(mesh != null and kept == 0, "and without it, none of it (%d blocks)" % kept)
		_ok(await _queue_free_and_wait(terrain), "terrain frees after its generator output check")


func _run() -> void:
	await _run_lifecycle_checks()
	await _run_collision_only_checks()
	await _run_generator_checks()
	await _run_persistence_checks()
	await _run_generator_output_checks()
	_run_stream_block_checks()
	_run_mesher_checks()
	await _run_terrain_api_checks()
	await _run_node_checks()
	await _run_viewer_notification_checks()
	print("=== runtime correctness result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)
