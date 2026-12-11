extends Node3D
## Modifiers smoke test: `VoxelModifierSphere` and `VoxelModifierMesh` change
## the terrain their parent `VoxelLodTerrain` generates, when they are added,
## moved, changed and removed; hand edits survive them; blocks loaded while a
## modifier exists get it; a large one is applied over several frames.
## Exits with code 0 on success, 1 on any failure.

var failures := 0


func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("  PASS: ", msg)
	else:
		print("  FAIL: ", msg)
		failures += 1


func _ready() -> void:
	print("=== voxel-gdext modifiers test ===")
	await modifier_base_class()
	await sphere_modifiers()
	await mesh_modifier()
	await modifier_present_when_blocks_load()
	await large_modifier_spreads_over_frames()
	print("=== result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)


func settle(frames: int) -> void:
	for i in frames:
		await get_tree().process_frame


## A flat terrain of two levels, not in the tree yet. The ground surface is
## at y = `GROUND`.
const GROUND := 10.0


func make_terrain() -> Node3D:
	var generator: RefCounted = ClassDB.instantiate("VoxelGeneratorFlat")
	generator.set("height", GROUND)
	var terrain: Node3D = ClassDB.instantiate("VoxelLodTerrain")
	terrain.set_lod_count(2)
	terrain.set_generator(generator)
	var viewer: Node3D = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 96)
	terrain.add_child(viewer)
	return terrain


func sdf(tool: RefCounted, x: int, y: int, z: int) -> float:
	return float(tool.get_voxel_f(Vector3i(x, y, z)))


## First voxel of column (x, z) that is not solid, from y = 64 downwards.
func surface(tool: RefCounted, x: int, z: int) -> int:
	for y in range(64, -65, -1):
		if sdf(tool, x, y, z) >= 0.0 and sdf(tool, x, y - 1, z) < 0.0:
			return y
	return -1000


## The base class stores its two settings and does nothing by itself. gdext
## cannot make one extension class inherit another, so the concrete modifiers
## are its siblings: each re-declares both settings and the constants.
func modifier_base_class() -> void:
	var base: Node = ClassDB.instantiate("VoxelModifier")
	_ok(base != null, "VoxelModifier base instantiated")
	if base == null:
		return
	_ok(int(base.get("operation")) == 0 and base.get("smoothness") == 0.0, "base defaults: OPERATION_ADD and smoothness 0")
	var add := ClassDB.class_get_integer_constant("VoxelModifier", "OPERATION_ADD")
	var remove := ClassDB.class_get_integer_constant("VoxelModifier", "OPERATION_REMOVE")
	_ok(int(add) == 0 and int(remove) == 1, "base constants OPERATION_ADD = 0 and OPERATION_REMOVE = 1")
	base.set("operation", remove)
	base.set("smoothness", 0.5)
	_ok(int(base.get("operation")) == 1 and base.get("smoothness") == 0.5, "base stores operation and smoothness")
	_ok(String(base.call("get_category")) == "modifier", "base category is 'modifier'")
	base.free()
	for name in ["VoxelModifierSphere", "VoxelModifierMesh"]:
		var concrete: Node = ClassDB.instantiate(name)
		_ok(
			ClassDB.class_has_integer_constant(name, "OPERATION_ADD")
			and ClassDB.class_has_integer_constant(name, "OPERATION_REMOVE")
			and concrete.get("operation") != null
			and concrete.get("smoothness") != null,
			"%s re-declares the base settings and constants" % name
		)
		concrete.free()


func sphere_modifiers() -> void:
	var terrain := make_terrain()
	add_child(terrain)
	await settle(120)
	var tool: RefCounted = terrain.get_voxel_tool()
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	var h := surface(tool, 0, 0)
	_ok(h == int(GROUND), "flat ground surface found at y=%d" % h)
	_ok(sdf(tool, 40, h + 1, 0) > 0.0 and sdf(tool, 40, h - 1, 0) < 0.0, "ground is loaded 40 voxels away")
	var above_before := sdf(tool, 40, h + 6, 0)

	var modifier: Node3D = ClassDB.instantiate("VoxelModifierSphere")
	_ok(modifier.get("radius") == 10.0 and modifier.get("operation") == 0, "a sphere modifier defaults to radius 10 and OPERATION_ADD")
	modifier.set("radius", 5.0)
	modifier.set("operation", modifier.OPERATION_REMOVE)
	terrain.add_child(modifier)
	modifier.position = Vector3(0.5, h - 1.5, 0.5)
	_ok(sdf(tool, 0, h - 1, 0) > 0.0, "a removing sphere carves the ground as soon as it is placed (%f)" % sdf(tool, 0, h - 1, 0))
	_ok(sdf(tool, 0, h + 4, 0) > 0.0, "air above a removing sphere stays air")

	# Moving it restores the old place and carves the new one.
	modifier.position = Vector3(40.5, h - 1.5, 0.5)
	_ok(sdf(tool, 0, h - 1, 0) < 0.0, "the old place is whole again after the move (%f)" % sdf(tool, 0, h - 1, 0))
	_ok(sdf(tool, 40, h - 1, 0) > 0.0, "the new place is carved after the move (%f)" % sdf(tool, 40, h - 1, 0))
	_ok(sdf(tool, 40, h + 6, 0) > 0.0, "out of reach before the radius grows")

	modifier.set("radius", 12.0)
	_ok(sdf(tool, 49, h - 1, 0) > 0.0, "a larger radius reaches further (%f)" % sdf(tool, 49, h - 1, 0))
	modifier.set("operation", modifier.OPERATION_ADD)
	_ok(sdf(tool, 40, h + 6, 0) < 0.0, "OPERATION_ADD adds matter above the ground (%f)" % sdf(tool, 40, h + 6, 0))
	_ok(sdf(tool, 49, h - 1, 0) < 0.0, "adding keeps the ground solid (%f)" % sdf(tool, 49, h - 1, 0))

	# Values with no meaning are refused, and change nothing.
	modifier.set("radius", -1.0)
	modifier.set("smoothness", NAN)
	_ok(modifier.get("radius") == 12.0 and modifier.get("smoothness") == 0.0, "a negative radius and a non-finite smoothness are refused")
	_ok(sdf(tool, 49, h - 1, 0) < 0.0, "the terrain does not change on a refused value")

	# A hand edit inside the sphere's reach survives the modifier going away.
	var edited := Vector3i(49, h + 6, 0)
	tool.set_voxel_f(edited, -0.25)
	terrain.remove_child(modifier)
	modifier.free()
	_ok(sdf(tool, 40, h - 1, 0) < 0.0 and sdf(tool, 40, h + 6, 0) == above_before, "the terrain is restored after the modifier is removed (%f, %f)" % [sdf(tool, 40, h - 1, 0), sdf(tool, 40, h + 6, 0)])
	_ok(absf(sdf(tool, 49, h + 6, 0) - (-0.25)) < 0.03, "a hand edit inside the sphere's reach is kept (%f)" % sdf(tool, 49, h + 6, 0))

	# A modifier under another node does nothing and stays valid.
	var stray: Node3D = ClassDB.instantiate("VoxelModifierSphere")
	add_child(stray)
	stray.position = Vector3.ONE
	_ok(stray.get_parent() == self and sdf(tool, 1, h - 1, 1) < 0.0, "a modifier that is not a child of a terrain changes nothing")
	stray.free()
	terrain.queue_free()
	await settle(2)


func mesh_modifier() -> void:
	var terrain := make_terrain()
	add_child(terrain)
	await settle(120)
	var tool: RefCounted = terrain.get_voxel_tool()
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	var h := surface(tool, 24, 0)
	var beyond_before := sdf(tool, 24, h + 14, 0)

	var mesh_sdf: RefCounted = ClassDB.instantiate("VoxelMeshSDF")
	var sphere := SphereMesh.new()
	sphere.radius = 4.0
	sphere.height = 8.0
	mesh_sdf.set("mesh", sphere)
	mesh_sdf.bake()
	var modifier: Node3D = ClassDB.instantiate("VoxelModifierMesh")
	_ok(modifier.get("isolevel") == 0.0 and modifier.get("mesh_sdf") == null, "a mesh modifier starts unbaked with isolevel 0")
	modifier.set("mesh_sdf", mesh_sdf)
	modifier.set("operation", modifier.OPERATION_ADD)
	terrain.add_child(modifier)
	modifier.position = Vector3(24.5, h + 4.5, 0.5)
	_ok(sdf(tool, 24, h + 4, 0) < 0.0, "a mesh modifier adds its shape above the ground (%f)" % sdf(tool, 24, h + 4, 0))
	_ok(sdf(tool, 24, h + 10, 0) > 0.0, "just beyond the shape stays air (%f)" % sdf(tool, 24, h + 10, 0))
	_ok(sdf(tool, 24, h + 14, 0) == beyond_before, "beyond the bake area nothing changes (%f)" % sdf(tool, 24, h + 14, 0))

	modifier.set("isolevel", 3.0)
	_ok(sdf(tool, 24, h + 10, 0) < 0.0, "a positive isolevel thickens the shape (%f)" % sdf(tool, 24, h + 10, 0))
	_ok(sdf(tool, 24, h + 14, 0) == beyond_before, "the thickened shape still ends inside its bake area (%f)" % sdf(tool, 24, h + 14, 0))
	modifier.set("isolevel", INF)
	_ok(modifier.get("isolevel") == 3.0, "a non-finite isolevel is refused")

	terrain.remove_child(modifier)
	modifier.free()
	_ok(sdf(tool, 24, h + 4, 0) > 0.0 and sdf(tool, 24, h + 10, 0) > 0.0, "the terrain is restored after the mesh modifier is removed")
	terrain.queue_free()
	await settle(2)


## Blocks loaded while a modifier exists come out with it, at every level.
func modifier_present_when_blocks_load() -> void:
	var terrain := make_terrain()
	var modifier: Node3D = ClassDB.instantiate("VoxelModifierSphere")
	modifier.set("radius", 5.0)
	modifier.set("operation", modifier.OPERATION_REMOVE)
	terrain.add_child(modifier)
	modifier.position = Vector3(0.5, GROUND - 1.5, 0.5)
	add_child(terrain)
	await settle(120)
	var tool: RefCounted = terrain.get_voxel_tool()
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	var h := surface(tool, 40, 0)
	_ok(h == int(GROUND), "the terrain loaded with its modifier")
	_ok(sdf(tool, 0, h - 1, 0) > 0.0, "blocks loaded under the modifier are carved (%f)" % sdf(tool, 0, h - 1, 0))
	_ok(sdf(tool, 40, h - 1, 0) < 0.0, "blocks loaded away from it are not (%f)" % sdf(tool, 40, h - 1, 0))
	terrain.queue_free()
	await settle(2)


## A modifier too big for one frame is applied over several of them.
func large_modifier_spreads_over_frames() -> void:
	var terrain := make_terrain()
	add_child(terrain)
	await settle(120)
	var tool: RefCounted = terrain.get_voxel_tool()
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	var h := surface(tool, 0, 0)
	var points: Array[Vector3i] = [Vector3i(0, h - 1, 0), Vector3i(30, h - 1, 0), Vector3i(0, h - 1, -30), Vector3i(-26, h - 1, 26)]

	var modifier: Node3D = ClassDB.instantiate("VoxelModifierSphere")
	modifier.set("radius", 40.0)
	modifier.set("operation", modifier.OPERATION_REMOVE)
	terrain.add_child(modifier)
	modifier.position = Vector3(0.5, h - 1.5, 0.5)
	await settle(90)
	var carved := 0
	for point in points:
		if sdf(tool, point.x, point.y, point.z) > 0.0:
			carved += 1
	_ok(carved == points.size(), "a radius-40 sphere carved %d of %d probed places over the following frames" % [carved, points.size()])
	_ok(sdf(tool, 70, h - 1, 0) < 0.0, "outside a large sphere the ground stays (%f)" % sdf(tool, 70, h - 1, 0))

	terrain.remove_child(modifier)
	modifier.free()
	await settle(90)
	var whole := 0
	for point in points:
		if sdf(tool, point.x, point.y, point.z) < 0.0:
			whole += 1
	_ok(whole == points.size(), "the ground is whole again under %d of %d probed places after the removal" % [whole, points.size()])
	terrain.queue_free()
	await settle(2)
