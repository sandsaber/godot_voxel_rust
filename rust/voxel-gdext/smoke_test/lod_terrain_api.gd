extends Node3D
## `VoxelLodTerrain` members that read or save what the terrain shows: the
## region extent around a viewer, the look upstream `VoxelNode` gives it,
## collision by level of detail, the debug draw of voxels with metadata and
## of edited blocks, the debug flags that linger, the collider update delay,
## the process callback, the settings this port refuses, the scene dump, and
## that nothing loads until a viewer is there.
## Exits with code 0 on success, 1 on any failure.

const SETTLE_FRAMES := 120
const WAIT_TIMEOUT_MSEC := 10_000
const OVERLAY := "__voxel_debug_draw"

var failures := 0
var terrain: Node3D
var viewer: Node3D


func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("  PASS: ", msg)
	else:
		print("  FAIL: ", msg)
		failures += 1


func settle(frames: int = SETTLE_FRAMES) -> void:
	for i in frames:
		await get_tree().process_frame


## The children that draw a mesh block of the terrain.
func mesh_blocks() -> Array[Node]:
	var out: Array[Node] = []
	for child in terrain.get_children():
		if child is MeshInstance3D and String(child.name).begins_with("mesh_lod"):
			out.append(child)
	return out


func is_finest(node: Node) -> bool:
	return String(node.name).begins_with("mesh_lod0")


## Whether a block draws an active collider.
func has_collider(node: Node) -> bool:
	for child in node.get_children():
		if child is StaticBody3D and child.collision_layer != 0:
			return true
	return false


func count_colliders(finest: bool) -> int:
	var count := 0
	for node in mesh_blocks():
		if is_finest(node) == finest and has_collider(node):
			count += 1
	return count


## Vertices of the lines of the debug draw: a box of 12 edges holds 24.
func overlay_vertices() -> int:
	var overlay := terrain.get_node_or_null(OVERLAY)
	if overlay == null:
		return 0
	return overlay.mesh.surface_get_array_len(0)


## Of the nodes a terrain converted to: its blocks, those of them that are
## hidden, and whether they all carry a material.
func _converted(nodes: Node3D) -> Array:
	var blocks := 0
	var hidden := 0
	var with_material := true
	for level in nodes.get_children():
		for block in level.get_children():
			if block is MeshInstance3D:
				blocks += 1
				if not block.visible:
					hidden += 1
				if block.material_override == null:
					with_material = false
	return [blocks, hidden, with_material]


## A flat terrain of `lod_count` levels with its ground at y = 10 and a
## viewer reaching 96 voxels.
func flat_terrain(lod_count: int) -> Node3D:
	var flat := ClassDB.instantiate("VoxelLodTerrain") as Node3D
	var generator := ClassDB.instantiate("VoxelGeneratorFlat") as Resource
	generator.set("height", 10)
	flat.set_lod_count(lod_count)
	flat.set_generator(generator)
	var flat_viewer := ClassDB.instantiate("VoxelViewer") as Node3D
	flat_viewer.set_view_distance(96)
	flat.add_child(flat_viewer)
	return flat


func block_instance(of: Node3D, block: Vector3i) -> MeshInstance3D:
	for child in of.get_children():
		if child is MeshInstance3D and String(child.name) == "mesh_lod0_%d_%d_%d" % [block.x, block.y, block.z]:
			return child
	return null


## Corners of the collider of a block.
func collider_faces(block: MeshInstance3D) -> PackedVector3Array:
	if block == null:
		return PackedVector3Array()
	for child in block.get_children():
		if child is StaticBody3D:
			for shape in child.get_children():
				if shape is CollisionShape3D and shape.shape != null:
					return shape.shape.get_faces()
	return PackedVector3Array()


func _ready() -> void:
	print("=== voxel-gdext LOD terrain API test ===")
	terrain = ClassDB.instantiate("VoxelLodTerrain") as Node3D
	viewer = ClassDB.instantiate("VoxelViewer") as Node3D
	var generator := ClassDB.instantiate("VoxelGeneratorFlat") as Resource
	if terrain == null or viewer == null or generator == null:
		_ok(false, "the LOD terrain, a viewer and a flat generator exist")
		get_tree().quit(1)
		return
	terrain.name = "LodTerrain"
	terrain.set_lod_count(2)
	terrain.set_generator(generator)
	terrain.render_layers_mask = 3
	terrain.gi_mode = 2
	terrain.cast_shadow = 2
	viewer.set_view_distance(96)
	viewer.position = Vector3(0.0, 34.0, 0.0)
	terrain.add_child(viewer)
	terrain.add_child(ClassDB.instantiate("VoxelInstancer") as Node3D)
	add_child(terrain)
	await settle()

	# The look: set before the terrain was in the tree, so every block is born with it.
	var with_look := true
	for node in mesh_blocks():
		if node.layers != 3 or node.gi_mode != 2 or node.cast_shadow != 2:
			with_look = false
	_ok(not mesh_blocks().is_empty() and with_look, "every mesh is born with the look of the terrain")
	terrain.render_layers_mask = 5
	var layers_follow := true
	for node in mesh_blocks():
		if node.layers != 5:
			layers_follow = false
	_ok(layers_follow, "a change of the look reaches every mesh at once")

	# Collision by level: every level by default, then the finest one only.
	var finest_before := count_colliders(true)
	var coarse_before := count_colliders(false)
	_ok(
		finest_before > 0 and coarse_before > 0,
		"every level gets colliders by default (%d and %d)" % [finest_before, coarse_before])
	terrain.set_collision_lod_count(1)
	_ok(
		count_colliders(true) == finest_before and count_colliders(false) == 0,
		"the other levels lose their colliders at once")
	viewer.position = Vector3(512.0, 34.0, 0.0)
	await settle()
	var coarse_bodies := 0
	for node in mesh_blocks():
		if not is_finest(node):
			for child in node.get_children():
				if child is StaticBody3D:
					coarse_bodies += 1
	_ok(
		count_colliders(true) > 0 and coarse_bodies == 0,
		"blocks loaded since get a collider on the finest level only")

	# How far around a viewer the terrain loads its finest blocks.
	var extent: int = terrain.get_data_block_region_extent()
	var packed: PackedInt32Array = terrain.get_mesh_block_locations()
	var viewer_block := Vector3i(32, 2, 0)
	var finest := 0
	var outside := 0
	for i in range(0, packed.size(), 4):
		if packed[i + 3] != 0:
			continue
		finest += 1
		for axis in 3:
			if absi(packed[i + axis] - viewer_block[axis]) > extent:
				outside += 1
				break
	_ok(extent > 0, "the region extent is set once the terrain is ready (%d)" % extent)
	_ok(
		finest > 0 and outside == 0,
		"the finest blocks all lie within that extent of the viewer (%d blocks)" % finest)

	# A top-down slice of the signed distance, one image per level: 9 by 9
	# for extents of 4, opaque where the block is loaded, at every level.
	var slices: Array = terrain.debug_print_sdf_top_down(Vector3i(520, 20, 5), Vector3i(4, 4, 4))
	var slices_right := slices.size() == 2
	var opaque := 0
	for image: Image in slices:
		if image.get_width() != 9 or image.get_height() != 9 or image.get_format() != Image.FORMAT_LA8:
			slices_right = false
		for y in 9:
			for x in 9:
				if image.get_pixel(x, y).a8 > 0:
					opaque += 1
	_ok(slices_right and opaque > 0, "a slice of the distance per level, opaque where loaded (%d pixels)" % opaque)

	# The debug draw: voxels with metadata, and edited blocks, each with its flag.
	var tool = terrain.get_voxel_tool()
	tool.set_voxel_metadata(Vector3i(520, 20, 5), 7)
	await settle(10)
	terrain.debug_set_draw_enabled(true)
	_ok(overlay_vertices() == 0, "on, without a flag, the debug draw shows nothing")
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_VOXEL_METADATA, true)
	_ok(overlay_vertices() == 24, "a box per voxel with metadata")
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_VOXEL_METADATA, false)
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_VIEWER_CLIPBOXES, true)
	_ok(overlay_vertices() == 48, "a box per level around the viewer")
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_VIEWER_CLIPBOXES, false)
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_EDITED_BLOCKS, true)
	_ok(overlay_vertices() == 24, "the edited flag draws the edited block alone")
	terrain.debug_set_draw_enabled(false)
	_ok(terrain.get_node_or_null(OVERLAY) == null, "off takes the lines away")
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_EDITED_BLOCKS, false)

	# The bounds of a modifier, and the two flags that linger ten frames: an
	# edited area and the meshes its edit rebuilt. The modifier stands far
	# above the ground so it rebuilds nothing.
	var modifier := ClassDB.instantiate("VoxelModifierSphere") as Node3D
	modifier.position = Vector3(520.0, 300.0, 5.0)
	terrain.add_child(modifier)
	terrain.debug_set_draw_enabled(true)
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_MODIFIER_BOUNDS, true)
	_ok(overlay_vertices() == 24, "the bounds of a modifier")
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_MODIFIER_BOUNDS, false)
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_EDIT_BOXES, true)
	terrain.debug_set_draw_flag(terrain.DEBUG_DRAW_MESH_UPDATES, true)
	_ok(overlay_vertices() == 0, "nothing lingers before an edit")
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	tool.set_voxel(Vector3i(520, 9, 5), 1)
	await settle(4)
	var lingered := overlay_vertices()
	_ok(lingered >= 48, "the edited area and the meshes it rebuilt (%d vertices)" % lingered)
	await settle(15)
	_ok(overlay_vertices() == 0, "and gone after their ten frames")
	terrain.debug_set_draw_enabled(false)

	# The conversion upstream `VoxelNode` gives the terrain: the shown blocks
	# as plain nodes, and what each flag brings. One shown block is hidden by
	# hand so there is one the flags must bring.
	var material := StandardMaterial3D.new()
	terrain.material = material
	var hide_me: Node3D = null
	for node in mesh_blocks():
		if node.visible and node.mesh != null:
			hide_me = node
			break
	hide_me.visible = false
	var shown := 0
	var hidden := 0
	for node in mesh_blocks():
		if node.mesh != null:
			if node.visible:
				shown += 1
			else:
				hidden += 1
	var nodes: Node3D = terrain.convert_to_nodes(0)
	var counts := _converted(nodes)
	_ok(
		String(nodes.name) == "LodTerrain" and counts[0] == shown and counts[1] == 0
		and nodes.get_node_or_null("VoxelInstancerRoot") == null,
		"the terrain converts to nodes holding its shown blocks alone (%d)" % counts[0])
	nodes.free()
	nodes = terrain.convert_to_nodes(
		terrain.NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS
		| terrain.NODE_CONVERSION_INCLUDE_INSTANCER
		| terrain.NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES)
	counts = _converted(nodes)
	_ok(
		counts[0] == shown + hidden and counts[1] == hidden and counts[2]
		and nodes.get_node_or_null("VoxelInstancerRoot") != null,
		"the flags bring the %d hidden blocks, the material and the instancer (%d blocks)" % [counts[1], counts[0]])
	nodes.free()
	hide_me.visible = true

	# The dump.
	var path := ProjectSettings.globalize_path("user://lod_terrain_dump.tscn")
	if FileAccess.file_exists(path):
		DirAccess.remove_absolute(path)
	_ok(
		terrain.debug_dump_as_scene("", false) != 0 and not FileAccess.file_exists(path),
		"a dump needs a file path")
	var code: int = terrain.debug_dump_as_scene(path, true)
	_ok(code == 0 and FileAccess.file_exists(path), "the terrain is saved as a scene")
	if FileAccess.file_exists(path):
		var scene: Node = (load(path) as PackedScene).instantiate()
		var levels := []
		var blocks := 0
		for child in scene.get_children():
			if String(child.name).begins_with("LOD"):
				levels.append(String(child.name))
				for block in child.get_children():
					if block is MeshInstance3D and block.mesh != null:
						blocks += 1
		_ok(
			String(scene.name) == "LodTerrain" and levels.has("LOD0") and levels.has("LOD1") and blocks > 0,
			"the scene holds the blocks of each level under the terrain's name")
		_ok(scene.get_node_or_null("VoxelInstancerRoot") != null, "with what the instancer shows")
		scene.free()
		DirAccess.remove_absolute(path)

	# What this port refuses, it says, and keeps what it does.
	print("=== LOD terrain: settings refused ===")
	_ok(
		int(terrain.get_streaming_system()) == terrain.STREAMING_SYSTEM_CLIPBOX,
		"it streams with clipboxes, and says so")
	terrain.set_streaming_system(terrain.STREAMING_SYSTEM_LEGACY_OCTREE)
	_ok(
		int(terrain.get_streaming_system()) == terrain.STREAMING_SYSTEM_CLIPBOX,
		"the legacy octree system is refused")
	terrain.set_threaded_update_enabled(true)
	_ok(not terrain.is_threaded_update_enabled(), "the threaded update is refused")
	terrain.set_full_load_mode_enabled(true)
	_ok(not terrain.is_full_load_mode_enabled(), "full load mode is refused")
	terrain.set_lod_fade_duration(1.5)
	_ok(is_zero_approx(terrain.get_lod_fade_duration()), "fading is refused")

	await check_collider_update_delay()
	await check_process_callback()
	await check_late_viewer()

	print("=== result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)


## A LOD terrain loads nothing while there is no viewer. One that comes long
## after the terrain began processing brings the blocks of every level, with
## none stuck coarse, and its leaving takes them (upstream 5c13111d, #917).
func check_late_viewer() -> void:
	print("=== LOD terrain: a viewer that comes late ===")
	var late := ClassDB.instantiate("VoxelLodTerrain") as Node3D
	var generator := ClassDB.instantiate("VoxelGeneratorFlat") as Resource
	generator.set("height", 10)
	late.set_lod_count(3)
	late.set_generator(generator)
	add_child(late)
	await settle()
	_ok(
		int(late.get_mesh_block_count()) == 0 and late.get_child_count() == 0,
		"nothing loads while there is no viewer"
	)
	var late_viewer := ClassDB.instantiate("VoxelViewer") as Node3D
	late_viewer.set_view_distance(96)
	late_viewer.position = Vector3(100.0, 34.0, 100.0)
	late.add_child(late_viewer)
	# Until the meshes stop coming: a quarter of a second without a new one.
	var started := Time.get_ticks_msec()
	var changed_at := started
	var count := -1
	while Time.get_ticks_msec() - started < WAIT_TIMEOUT_MSEC + 5_000:
		await get_tree().process_frame
		var now := int(late.get_mesh_block_count())
		if now != count:
			count = now
			changed_at = Time.get_ticks_msec()
		elif now > 0 and Time.get_ticks_msec() - changed_at >= 250:
			break
	# The block of ground under the viewer, 16 voxels a mesh block: the flat
	# ground is at y = 10, in the first row of blocks.
	var home := block_instance(late, Vector3i(6, 0, 6))
	_ok(
		count > 0 and home != null,
		"a viewer that comes late brings %d blocks, the finest under it" % count
	)
	late_viewer.queue_free()
	await settle()
	_ok(int(late.get_mesh_block_count()) == 0, "and they go when the viewer leaves")
	late.queue_free()
	await settle(10)


## A collider changes at once the first time a block is meshed after an edit,
## then waits for `collision_update_delay` while the mesh shows at once.
func check_collider_update_delay() -> void:
	print("=== LOD terrain: collider update delay ===")
	var delayed := flat_terrain(2)
	delayed.set_collision_update_delay(400)
	add_child(delayed)
	await settle()
	delayed.set_collision_update_delay(5000)
	_ok(int(delayed.get_collision_update_delay()) == 4000, "the delay is capped at 4000 ms, as upstream")
	delayed.set_collision_update_delay(400)
	var tool = delayed.get_voxel_tool()
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	var block := block_instance(delayed, Vector3i.ZERO)
	var faces0 := collider_faces(block)
	tool.set_voxel(Vector3i(8, 9, 8), 1)
	var deadline := Time.get_ticks_msec() + WAIT_TIMEOUT_MSEC
	while Time.get_ticks_msec() < deadline and collider_faces(block) == faces0:
		await get_tree().process_frame
	var faces1 := collider_faces(block)
	_ok(faces1 != faces0, "the first edit reaches the collider")
	var mesh1: Mesh = block.mesh
	tool.set_voxel(Vector3i(9, 9, 9), 1)
	var start := Time.get_ticks_msec()
	while block.mesh == mesh1 and Time.get_ticks_msec() - start < WAIT_TIMEOUT_MSEC:
		await get_tree().process_frame
	_ok(block.mesh != mesh1, "the second edit shows in the mesh at once")
	_ok(collider_faces(block) == faces1, "while the collider keeps the first edit")
	while collider_faces(block) == faces1 and Time.get_ticks_msec() - start < WAIT_TIMEOUT_MSEC:
		await get_tree().process_frame
	var waited := Time.get_ticks_msec() - start
	_ok(
		collider_faces(block) != faces1 and waited >= 200,
		"and gets the second edit once the delay passed (%d ms)" % waited)
	delayed.free()


## The terrain updates on the callback it is given: physics, or none.
func check_process_callback() -> void:
	print("=== LOD terrain: process callback ===")
	var physics := flat_terrain(2)
	physics.set_process_callback(physics.PROCESS_CALLBACK_PHYSICS)
	add_child(physics)
	for i in 150:
		await get_tree().physics_frame
	_ok(int(physics.debug_get_mesh_block_count()) > 0, "the terrain streams on the physics callback")
	physics.free()
	var still := flat_terrain(2)
	still.set_process_callback(still.PROCESS_CALLBACK_DISABLED)
	add_child(still)
	await settle()
	_ok(int(still.debug_get_mesh_block_count()) == 0, "a disabled terrain loads nothing")
	still.set_process_callback(still.PROCESS_CALLBACK_IDLE)
	await settle()
	_ok(int(still.debug_get_mesh_block_count()) > 0, "and loads again once back on idle")
	still.free()
