extends Node3D
## A VoxelInstancer takes its items from a VoxelInstanceLibrary: what a
## MultiMesh item shows, what a scene item spawns, the levels of detail of
## its meshes by the distance to the viewer, what happens to removed
## instances, and how instances survive an edit of the terrain.
##
## The terrain is flat at y = 32, so every surface point is known: one per
## column of the block, a 16 x 16 grid. The viewer stands at the center of
## block (0, 0), two voxels above the ground.

const SETTLE_FRAMES := 40

var failures := 0
var terrain: Node3D
var viewer: Node3D
var instancer: Node3D
var library: Resource
var mesh_item: Resource


func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("[instancer_library] PASS: ", msg)
	else:
		print("[instancer_library] FAIL: ", msg)
		failures += 1


func settle(frames: int = SETTLE_FRAMES) -> void:
	for i in frames:
		await get_tree().process_frame


func multimesh_children() -> Array[MultiMeshInstance3D]:
	var out: Array[MultiMeshInstance3D] = []
	for child in instancer.get_children():
		if child is MultiMeshInstance3D:
			out.append(child)
	return out


## The MultiMesh of an item over the block at `x`, `z`, or null.
func block_multimesh(x: int, z: int) -> MultiMeshInstance3D:
	for node in multimesh_children():
		var parts := String(node.name).split("_")
		if int(parts[2]) == x and int(parts[4]) == z:
			return node
	return null


## How many children of the instancer come from the scene `kind` says.
func spawned(kind: String) -> int:
	var count := 0
	for child in instancer.get_children():
		if child.has_meta("kind") and child.get_meta("kind") == kind:
			count += 1
	return count


func _ready() -> void:
	terrain = ClassDB.instantiate("VoxelTerrain")
	var generator: Resource = ClassDB.instantiate("VoxelGeneratorFlat")
	generator.set("height", 32.0)
	terrain.set_generator(generator)
	viewer = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 48)
	viewer.position = Vector3(8.0, 34.0, 8.0)
	terrain.add_child(viewer)
	instancer = ClassDB.instantiate("VoxelInstancer")
	terrain.add_child(instancer)
	add_child(terrain)
	await settle(30)

	library = ClassDB.instantiate("VoxelInstanceLibrary")
	mesh_item = ClassDB.instantiate("VoxelInstanceLibraryMultiMeshItem")
	mesh_item.mesh = BoxMesh.new()
	mesh_item.material_override = StandardMaterial3D.new()
	mesh_item.render_layer = 3
	mesh_item.cast_shadow = 0
	mesh_item.gi_mode = 2
	mesh_item.density = 1.0
	mesh_item.name = "boxes"
	var scene_item: Resource = ClassDB.instantiate("VoxelInstanceLibrarySceneItem")
	var scene_root := Node3D.new()
	scene_root.set_meta("kind", "tree")
	var packed := PackedScene.new()
	packed.pack(scene_root)
	scene_root.free()
	scene_item.scene = packed
	scene_item.density = 0.1
	scene_item.name = "scenes"
	library.add_item(4, mesh_item)
	library.add_item(9, scene_item)

	await _check_library_items()
	await _check_scatter_settings()
	await _check_mesh_levels()
	await _check_removals()
	await _check_edits()
	await _check_debug_draw_and_dump()
	_check_template_and_callback()

	print("=== instancer library result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)


## The items of the library are scattered with what they show, a change in
## an item is picked up, and the node's own items give way to the library.
func _check_library_items() -> void:
	_ok(
		int(library.get_item_count()) == 2
			and int(library.find_item_by_name("scenes")) == 9
			and library.get_item(4) == mesh_item,
		"the library holds both kinds of item, by id and by name")
	_ok(
		library.get_item(4) is VoxelInstanceLibraryMultiMeshItem
			and library.get_item(9) is VoxelInstanceLibrarySceneItem,
		"the items come back with their class")
	instancer.library = library
	await settle()
	var counts: Dictionary = instancer.debug_get_instance_counts()
	_ok(
		counts.has(4) and counts.has(9) and int(counts[4]) > 0 and int(counts[9]) > 0,
		"both items scatter, counted by id (%s)" % str(counts))
	_ok(multimesh_children().size() > 0, "the MultiMesh item draws MultiMeshes")
	_ok(
		spawned("tree") == int(counts[9]),
		"the scene item spawns one node per instance (%d)" % spawned("tree"))
	var look_ok := true
	for node in multimesh_children():
		if node.material_override == null or node.layers != 3 or node.cast_shadow != 0 or node.gi_mode != 2:
			look_ok = false
	_ok(look_ok, "the MultiMeshes take the look of their item: material, render layer, shadows, GI")
	_ok(
		int(instancer.add_item("x", 1.0, 1.0, 1.0)) == -1,
		"add_item is refused while the node has a library")

	mesh_item.density = 0.25
	await settle()
	var after: Dictionary = instancer.debug_get_instance_counts()
	_ok(
		int(after[4]) < int(counts[4]) and int(after[4]) > 0,
		"a change of density in the library scatters again (%d -> %d)" % [int(counts[4]), int(after[4])])


## The density multiplier and the seed of the node decide every scatter: a
## change of either scatters again at once, not when a block reloads.
func _check_scatter_settings() -> void:
	mesh_item.density = 1.0
	await settle()
	var full: int = instancer.get_streamed_instance_count()
	var first_block: Array = instancer.debug_get_block_infos(Vector3(8, 40, 8), 4)["instances"]
	instancer.density_multiplier = 0.5
	await settle()
	var halved: int = instancer.get_streamed_instance_count()
	# About half, give or take what the draws decide.
	_ok(
		halved * 10 > full * 4 and halved * 10 < full * 6,
		"a density multiplier of 0.5 scatters about half again (%d -> %d)" % [full, halved])
	instancer.set_seed(77)
	await settle()
	var reseeded: Array = instancer.debug_get_block_infos(Vector3(8, 40, 8), 4)["instances"]
	var same := 0
	for transform in reseeded:
		if first_block.has(transform):
			same += 1
	_ok(
		reseeded.size() != first_block.size() or same < reseeded.size() / 2,
		"a new seed scatters again, with other draws (%d of %d as before)" % [same, reseeded.size()])
	instancer.density_multiplier = 1.0
	instancer.set_seed(0)
	await settle(60)
	_ok(
		instancer.get_streamed_instance_count() == full,
		"back at 1.0 with the first seed, every point has its instance again")


## Levels of detail follow the distance from the viewer to a block: the
## finest mesh up to 0.3 of the view distance, the next up to 0.6, and
## nothing beyond the last mesh when the item hides there.
func _check_mesh_levels() -> void:
	mesh_item.density = 1.0
	mesh_item.mesh_lod1 = BoxMesh.new()
	mesh_item.mesh_lod0_distance_ratio = 0.3
	mesh_item.mesh_lod1_distance_ratio = 0.6
	await settle(60)
	var center_lod: int = instancer.debug_get_block_infos(Vector3(8, 40, 8), 4)["mesh_lod"]
	var ring_lod: int = instancer.debug_get_block_infos(Vector3(24, 40, 8), 4)["mesh_lod"]
	var far_lod: int = instancer.debug_get_block_infos(Vector3(40, 40, 8), 4)["mesh_lod"]
	_ok(
		center_lod == 0 and ring_lod == 1 and far_lod == 1,
		"blocks show the fine mesh near the viewer and the coarse one from the first ring out (%d, %d, %d)" % [center_lod, ring_lod, far_lod])
	var far_node := block_multimesh(2, 0)
	_ok(
		far_node != null and far_node.multimesh.mesh == mesh_item.mesh_lod1,
		"a far block draws the coarse mesh")
	mesh_item.hide_beyond_max_lod = true
	await settle()
	far_node = block_multimesh(2, 0)
	_ok(far_node != null and not far_node.visible, "beyond the coarsest mesh, the item hides its instances")
	_ok(
		int(instancer.debug_get_block_infos(Vector3(40, 40, 8), 4)["mesh_lod"]) == 2,
		"a hidden block reports one level past the last mesh")
	_ok(
		int(instancer.debug_get_block_infos(Vector3(8, 40, 8), 4)["mesh_lod"]) == 0,
		"the nearest block still shows its finest mesh")
	mesh_item.hide_beyond_max_lod = false
	await settle()
	far_node = block_multimesh(2, 0)
	_ok(far_node != null and far_node.visible, "back within range, the instances show again")
	viewer.position = Vector3(40.0, 34.0, 8.0)
	await settle()
	_ok(
		int(instancer.debug_get_block_infos(Vector3(40, 40, 8), 4)["mesh_lod"]) == 0,
		"when the viewer comes near, the block shows the fine mesh again")
	viewer.position = Vector3(8.0, 34.0, 8.0)
	await settle(60)


## A removal scene takes the place of an instance removed in a sphere, and
## of one an edit takes the ground from. The viewer leaving is no removal.
func _check_removals() -> void:
	mesh_item.removal_behavior = VoxelInstanceLibraryMultiMeshItem.REMOVAL_BEHAVIOR_INSTANTIATE
	var stump_template := Node3D.new()
	stump_template.set_meta("kind", "stump")
	var stump := PackedScene.new()
	stump.pack(stump_template)
	stump_template.free()
	mesh_item.removal_scene = stump
	await settle(20)
	# The world has no bounds, so the viewer leaves by rising far above the
	# ground: nothing is in view there, while off to the side other ground is.
	viewer.position = Vector3(8.0, 4096.0, 8.0)
	await settle(60)
	_ok(
		spawned("stump") == 0 and instancer.get_streamed_block_count() == 0,
		"when the viewer leaves, no removal scene takes the place of the instances (%d stumps, %d blocks)" % [
			spawned("stump"), int(instancer.get_streamed_block_count())])
	viewer.position = Vector3(8.0, 34.0, 8.0)
	await settle(60)

	var before: int = (instancer.debug_get_block_infos(Vector3(8, 40, 8), 4)["instances"] as Array).size()
	instancer.remove_instances_in_sphere(Vector3(8.5, 32.0, 8.5), 6.0)
	var kept: int = (instancer.debug_get_block_infos(Vector3(8, 40, 8), 4)["instances"] as Array).size()
	_ok(
		kept < before and kept > 0,
		"the sphere removes the instances inside it (%d -> %d)" % [before, kept])
	_ok(spawned("stump") == before - kept, "each removed instance gets its removal scene")
	var placed_well := true
	for stump_node in instancer.get_children():
		if stump_node.has_meta("kind") and stump_node.get_meta("kind") == "stump":
			var reach := Vector2(stump_node.position.x - 8.5, stump_node.position.z - 8.5).length()
			if reach >= 6.0 or absf(stump_node.position.y - 32.0) > 0.01:
				placed_well = false
	_ok(placed_well, "a removal scene stands where its instance stood")


## A bump in the corner of a block: what was removed on purpose stays
## removed, the instances away from it do not move, the ones it covers give
## way to instances of its own, and no other block is built again.
func _check_edits() -> void:
	var before_edit: Array = instancer.debug_get_block_infos(Vector3(8, 40, 8), 4)["instances"].duplicate()
	var before_nodes := {}
	for node in multimesh_children():
		before_nodes[String(node.name)] = node.get_instance_id()

	var tool = terrain.get_voxel_tool()
	tool.channel = VoxelBuffer.CHANNEL_SDF
	tool.mode = 0
	tool.do_sphere(Vector3(0.5, 35.0, 0.5), 2.5)
	await settle()

	var after_edit: Array = instancer.debug_get_block_infos(Vector3(8, 40, 8), 4)["instances"]
	var still_removed := true
	for transform in after_edit:
		if Vector2(transform.origin.x - 8.5, transform.origin.z - 8.5).length() < 6.0:
			still_removed = false
	_ok(still_removed, "an edit of the terrain does not bring back what was removed on purpose")
	var away_kept := true
	for transform in before_edit:
		if Vector2(transform.origin.x - 0.5, transform.origin.z - 0.5).length() > 4.0 and not after_edit.has(transform):
			away_kept = false
	_ok(away_kept, "the instances away from the edit stay exactly as they were")
	var on_top := false
	for transform in after_edit:
		if transform.origin.x < 4.0 and transform.origin.z < 4.0 and transform.origin.y > 32.5:
			on_top = true
	_ok(on_top, "the bump gets instances of its own on top of it")
	# The brush overlaps the four blocks around the corner.
	var rebuilt_elsewhere := 0
	for node in multimesh_children():
		var parts := String(node.name).split("_")
		var x := int(parts[2])
		var z := int(parts[4])
		var in_brush := (x == 0 or x == -1) and (z == 0 or z == -1)
		if not in_brush and before_nodes.has(String(node.name)):
			if before_nodes[String(node.name)] != node.get_instance_id():
				rebuilt_elsewhere += 1
	_ok(
		rebuilt_elsewhere == 0,
		"an edit builds again the blocks the brush overlaps, and no other (%d elsewhere)" % rebuilt_elsewhere)
	_ok(
		instancer.get_streamed_instance_count() > 0 and instancer.get_streamed_block_count() > 1,
		"the rest of the terrain keeps its instances")


## Vertices of the lines of the debug draw: a box of 12 edges holds 24.
func debug_vertices() -> int:
	var node = instancer.get_node_or_null("debug_blocks")
	if node == null:
		return 0
	return node.mesh.surface_get_array_len(0)


## How many vertices of the debug draw are yellow, and how many green.
func debug_colors() -> Vector2i:
	var node = instancer.get_node_or_null("debug_blocks")
	if node == null:
		return Vector2i.ZERO
	var colors: PackedColorArray = node.mesh.surface_get_arrays(0)[Mesh.ARRAY_COLOR]
	var yellow := 0
	var green := 0
	for color in colors:
		if color.r > 0.9 and color.g > 0.9:
			yellow += 1
		elif color.g > 0.9 and color.r < 0.1:
			green += 1
	return Vector2i(green, yellow)


## The debug draw shows a box per block the node holds, and, of those, the
## blocks an edit of the terrain built again (green) and the ones holding a
## removal nothing saved (yellow). The dump saves what the node shows.
func _check_debug_draw_and_dump() -> void:
	var blocks: int = instancer.get_streamed_block_count()
	_ok(
		not instancer.debug_is_draw_enabled()
			and not instancer.debug_get_draw_flag(instancer.DEBUG_DRAW_ALL_BLOCKS)
			and instancer.get_node_or_null("debug_blocks") == null,
		"the debug draw is off by default")
	instancer.debug_set_draw_enabled(true)
	_ok(
		instancer.debug_is_draw_enabled() and debug_vertices() == 0,
		"on, without a flag, the debug draw shows nothing")
	instancer.debug_set_draw_flag(instancer.DEBUG_DRAW_ALL_BLOCKS, true)
	_ok(
		debug_vertices() == 24 * blocks,
		"a box per block of the node (%d of %d)" % [debug_vertices() / 24, blocks])
	instancer.debug_set_draw_flag(instancer.DEBUG_DRAW_ALL_BLOCKS, false)
	_ok(debug_vertices() == 0, "a flag taken back takes its boxes away")
	instancer.debug_set_draw_flag(instancer.DEBUG_DRAW_EDITED_BLOCKS, true)
	# The brush of the last check reached the four blocks around its corner,
	# one of which also holds the removals of the one before.
	var colors := debug_colors()
	_ok(
		debug_vertices() == 24 * 4 and colors == Vector2i(3 * 24, 1 * 24),
		"the four blocks an edit built again, the one with a removal in yellow (%s)" % str(colors))
	instancer.debug_set_draw_flag(instancer.DEBUG_DRAW_ALL_BLOCKS, true)
	_ok(
		debug_vertices() == 24 * (blocks + 4),
		"both flags draw both sets (%d)" % debug_vertices())
	instancer.debug_set_draw_flag(7, true)
	_ok(
		not instancer.debug_get_draw_flag(7) and debug_vertices() == 24 * (blocks + 4),
		"an unknown flag is refused")
	instancer.debug_set_draw_enabled(false)
	_ok(
		not instancer.debug_is_draw_enabled() and instancer.get_node_or_null("debug_blocks") == null,
		"off takes the lines away")

	var path := ProjectSettings.globalize_path("user://instancer_dump.tscn")
	if FileAccess.file_exists(path):
		DirAccess.remove_absolute(path)
	instancer.debug_dump_as_scene("")
	_ok(not FileAccess.file_exists(path), "a dump needs a file path")
	instancer.debug_dump_as_scene(path)
	var saved := FileAccess.file_exists(path)
	_ok(saved, "the dump is saved")
	if saved:
		var dumped: Node = (load(path) as PackedScene).instantiate()
		var multimeshes := 0
		var instances := 0
		var of_the_item := true
		for layer in dumped.get_children():
			for child in layer.get_children():
				if child is MultiMeshInstance3D:
					multimeshes += 1
					instances += child.multimesh.instance_count
					if not (child.multimesh.mesh is BoxMesh) or child.layers != 3 \
							or child.cast_shadow != 0 or child.gi_mode != 2 \
							or child.material_override == null:
						of_the_item = false
		var live: Dictionary = instancer.debug_get_instance_counts()
		_ok(
			String(dumped.name) == "VoxelInstancerRoot"
				and multimeshes == instancer.get_streamed_block_count()
				and of_the_item,
			"the dump holds one MultiMesh per block of the item, with its mesh and look (%d)" % multimeshes)
		_ok(
			instances == int(live[4]),
			"with every instance of the item (%d of %d)" % [instances, live[4]])
		dumped.free()
		DirAccess.remove_absolute(path)


## The scene of a MultiMesh item gives it its meshes, by the names of the
## template's parts. An item whose removal behavior is a callback is told of
## each instance it loses, with the instancer and where the instance stood.
func _check_template_and_callback() -> void:
	var template := Node3D.new()
	for i in 4:
		var part := MeshInstance3D.new()
		part.mesh = BoxMesh.new()
		part.name = "PartLOD%d" % i if i < 3 else "Part"
		template.add_child(part)
		part.owner = template
	var template_scene := PackedScene.new()
	template_scene.pack(template)
	template.free()
	var template_item: Resource = ClassDB.instantiate("VoxelInstanceLibraryMultiMeshItem")
	template_item.scene = template_scene
	_ok(
		template_item.get_mesh(0) != null
			and template_item.get_mesh(1) != null
			and template_item.get_mesh(2) != null
			and template_item.get_mesh(3) == null,
		"the scene property takes the meshes of a template by their names")
	_ok(
		template_item._get_mesh_lod1() == template_item.get_mesh(1)
			and template_item.get_scene() == template_scene,
		"the item keeps its scene and its levels side by side")

	var callback_script := GDScript.new()
	callback_script.source_code = "\n".join([
		"extends VoxelInstanceLibraryMultiMeshItem",
		"var removed: Array = []",
		"var removed_from: Node = null",
		"func _on_instance_removed(instancer, transform):",
		"\tremoved.append(transform)",
		"\tremoved_from = instancer",
	])
	callback_script.reload()
	var callback_item: Resource = ClassDB.instantiate("VoxelInstanceLibraryMultiMeshItem")
	callback_item.set_script(callback_script)
	callback_item.mesh = BoxMesh.new()
	callback_item.density = 1.0
	callback_item.removal_behavior = VoxelInstanceLibraryMultiMeshItem.REMOVAL_BEHAVIOR_CALLBACK
	callback_item.name = "callback"
	library.add_item(20, callback_item)
	await settle()
	var lost_before: int = (instancer.debug_get_block_infos(Vector3(24, 40, 24), 20)["instances"] as Array).size()
	instancer.remove_instances_in_sphere(Vector3(24.5, 32.0, 24.5), 4.0)
	var lost_after: int = (instancer.debug_get_block_infos(Vector3(24, 40, 24), 20)["instances"] as Array).size()
	var told: Array = callback_item.get("removed")
	_ok(
		lost_before > lost_after and told.size() == lost_before - lost_after,
		"the item is told of each instance it lost (%d)" % told.size())
	_ok(
		callback_item.get("removed_from") == instancer
			and not told.is_empty()
			and told[0] is Transform3D,
		"with the instancer, and where the instance stood")
	var all_inside := true
	for transform in told:
		if Vector2(transform.origin.x - 24.5, transform.origin.z - 24.5).length() >= 4.0:
			all_inside = false
	_ok(all_inside, "every instance it is told of stood inside the sphere")
