extends Node3D
## `VoxelLodTerrain` members that read or save what the terrain shows: the
## region extent around a viewer, the look upstream `VoxelNode` gives it,
## collision by level of detail, the debug draw of voxels with metadata and
## of edited blocks, and the scene dump.
## Exits with code 0 on success, 1 on any failure.

const SETTLE_FRAMES := 120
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

	print("=== result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)
