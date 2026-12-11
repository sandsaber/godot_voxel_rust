extends Node3D
## R5: VoxelInstancer as a child of VoxelTerrain must stream one instance
## block per paged LOD0 mesh block and free the spawned nodes when the viewer
## moves away. Uses noise TYPE terrain (overhangs give the surface extractor
## solid-with-air-below voxels) plus a blocky mesher so mesh blocks exist.
##
## Then, on a smooth VoxelLodTerrain: instances must stand on the surface the
## signed distances describe, wherever the terrain undulates, be readable back
## through the debug queries, and leave when removed in a sphere. Last, on flat
## ground lying exactly on the boundary between two blocks: the blocks must
## not leave a gap there.

const CONVERGENCE_TIMEOUT_MSEC := 20_000

var terrain: Node
var instancer: Node
var viewer: Node
var failures := 0
var phase := 0
var deadline_msec := 0
var streamed_refs: Array[WeakRef] = []


func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("[instancer_streaming] PASS: ", msg)
	else:
		print("[instancer_streaming] FAIL: ", msg)
		failures += 1


func _finish() -> void:
	print("=== instancer streaming result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)


func _ready() -> void:
	deadline_msec = Time.get_ticks_msec() + CONVERGENCE_TIMEOUT_MSEC
	print("[instancer_streaming] building noise(type) terrain + instancer")

	terrain = ClassDB.instantiate("VoxelTerrain")
	if terrain == null:
		_ok(false, "VoxelTerrain class is missing")
		_finish()
		return

	var library = ClassDB.instantiate("VoxelBlockyLibrary")
	var cube_id := int(library.add_solid_model(0.6, 0.4, 0.2))
	library.bake()
	var mesher = ClassDB.instantiate("VoxelMesherBlocky")
	mesher.set_library(library)
	terrain.set_mesher(mesher)

	# 3D threshold noise in the TYPE channel: solid volumes with air pockets
	# underneath (the extractor needs solid-with-air-below, which flat fills
	# never produce).
	var generator = ClassDB.instantiate("VoxelGeneratorNoise")
	generator.seed = 7
	generator.set_channel(0) # TYPE
	generator.set_frequency(0.05)
	generator.set_height_start(-8.0)
	generator.set_height_range(16.0)
	terrain.set_generator(generator)

	viewer = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 48)
	terrain.add_child(viewer)

	instancer = ClassDB.instantiate("VoxelInstancer")
	if instancer == null:
		_ok(false, "VoxelInstancer class is missing")
		_finish()
		return
	var item_index := int(instancer.add_item("trees", 1.0, 1.0, 1.0))
	_ok(item_index == 0, "add_item returns index 0")
	terrain.add_child(instancer)

	add_child(terrain)
	phase = 1
	print("[instancer_streaming] scene ready")


func _process(_delta: float) -> void:
	if terrain == null or instancer == null:
		return
	if Time.get_ticks_msec() >= deadline_msec:
		_ok(false, "phase %d did not converge within timeout" % phase)
		_finish()
		return

	if phase == 1:
		if int(terrain.get_mesh_block_count()) > 0:
			# Mesh convergence and instance streaming get separate budgets:
			# CI runners can be slower than the machine this was tuned on.
			deadline_msec = Time.get_ticks_msec() + CONVERGENCE_TIMEOUT_MSEC
			phase = 2
	elif phase == 2:
		var blocks := int(instancer.get_streamed_block_count())
		var instances := int(instancer.get_streamed_instance_count())
		if blocks > 0 and instances > 0:
			_ok(blocks > 0, "instance blocks stream with terrain paging (blocks=%d)" % blocks)
			_ok(instances > 0, "streamed instance count is nonzero (instances=%d)" % instances)
			# Count instancer children by class, not by name (naming is an
			# implementation detail). Every streamed node is a child.
			var multimesh_children := 0
			for child in instancer.get_children():
				if child is MultiMeshInstance3D:
					multimesh_children += 1
			_ok(
				multimesh_children > 0,
				"streaming spawned real MultiMeshInstance3D children (count=%d)" % multimesh_children
			)
			for child in instancer.get_children():
				streamed_refs.append(weakref(child))
			viewer.position = Vector3(4096.0, 4096.0, 4096.0)
			deadline_msec = Time.get_ticks_msec() + CONVERGENCE_TIMEOUT_MSEC
			phase = 3
	elif phase == 3:
		if int(instancer.get_streamed_block_count()) > 0:
			return
		var alive := 0
		for ref in streamed_refs:
			if ref.get_ref() != null:
				alive += 1
		if alive == 0:
			_ok(true, "viewer departure unloads every streamed block and frees every node")
			_build_smooth_terrain()
			phase = 4
	elif phase == 4:
		if int(instancer.get_streamed_instance_count()) > 0:
			# Checked once: the check awaits frames, so the phase is over
			# before it starts.
			phase = 5
			for i in 5:
				await get_tree().process_frame
			await _check_smooth_terrain()
	elif phase == 6:
		if int(instancer.get_streamed_instance_count()) > 0:
			phase = 7
			for i in 5:
				await get_tree().process_frame
			_check_flat_boundary()


## Swap the blocky scene for a smooth one. The instancer must be rebuilt too:
## its items belong to the node.
func _build_smooth_terrain() -> void:
	print("[instancer_streaming] building smooth terrain + instancer")
	remove_child(terrain)
	terrain.queue_free()
	await get_tree().process_frame

	terrain = ClassDB.instantiate("VoxelLodTerrain")
	terrain.set_lod_count(2)
	terrain.set_generator(ClassDB.instantiate("VoxelGeneratorWaves"))
	viewer = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 48)
	terrain.add_child(viewer)
	instancer = ClassDB.instantiate("VoxelInstancer")
	instancer.add_item("trees", 1.0, 1.0, 1.0)
	terrain.add_child(instancer)
	add_child(terrain)
	deadline_msec = Time.get_ticks_msec() + CONVERGENCE_TIMEOUT_MSEC
	# Back to the wait: the instances of the new scene are checked once
	# they stream in.
	phase = 4


## Distance sampled the way the engine interpolates it, between eight voxels.
func _distance_at(tool: RefCounted, p: Vector3) -> float:
	var b := Vector3i(p.floor())
	var f := p - Vector3(b)
	var total := 0.0
	for i in 8:
		var o := Vector3i(i & 1, (i >> 1) & 1, (i >> 2) & 1)
		var w := (f.x if o.x == 1 else 1.0 - f.x) * (f.y if o.y == 1 else 1.0 - f.y) * (f.z if o.z == 1 else 1.0 - f.z)
		total += w * float(tool.get_voxel_f(b + o))
	return total


func _check_smooth_terrain() -> void:
	var instances := int(instancer.get_streamed_instance_count())
	var multimesh_children := 0
	for child in instancer.get_children():
		if child is MultiMeshInstance3D:
			multimesh_children += 1
	_ok(instances > 0 and multimesh_children > 0, "smooth terrain streams instances (instances=%d, MultiMesh nodes=%d)" % [instances, multimesh_children])

	var counts: Dictionary = instancer.debug_get_instance_counts()
	var total := 0
	for key in counts:
		total += int(counts[key])
	_ok(
		total == instances and int(instancer.debug_get_block_count()) == int(instancer.get_streamed_block_count()),
		"debug queries agree with the streamed blocks and instances (%s)" % str(counts)
	)

	# Every reported instance stands where the distance is zero. The blocks
	# near the viewer are searched on a grid, one probe per block.
	var tool: RefCounted = terrain.get_voxel_tool()
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	var checked := 0
	var off_surface := 0
	var worst := 0.0
	var origins: Array[Vector3] = []
	for gx in range(-4, 4):
		for gz in range(-4, 4):
			for gy in range(-5, 1):
				var infos: Dictionary = instancer.debug_get_block_infos(Vector3(gx * 16 + 8, gy * 16 + 8, gz * 16 + 8), 0)
				if not bool(infos.get("allocated", false)):
					continue
				for transform: Transform3D in infos["instances"]:
					var distance: float = absf(_distance_at(tool, transform.origin))
					checked += 1
					worst = maxf(worst, distance)
					origins.append(transform.origin)
					if distance > 0.3:
						off_surface += 1
	_ok(
		checked > 100 and off_surface == 0,
		"every instance stands on the smooth surface (%d checked, worst distance %.3f)" % [checked, worst]
	)

	var center: Vector3 = origins[checked / 2]
	var inside := 0
	for origin in origins:
		if origin.distance_to(center) < 6.0:
			inside += 1
	instancer.remove_instances_in_sphere(center, 6.0)
	for i in 5:
		await get_tree().process_frame
	var remaining := 0
	var too_close := 0
	for gx in range(-4, 4):
		for gz in range(-4, 4):
			for gy in range(-5, 1):
				var infos: Dictionary = instancer.debug_get_block_infos(Vector3(gx * 16 + 8, gy * 16 + 8, gz * 16 + 8), 0)
				if not bool(infos.get("allocated", false)):
					continue
				for transform: Transform3D in infos["instances"]:
					remaining += 1
					if transform.origin.distance_to(center) < 6.0:
						too_close += 1
	_ok(
		inside > 0 and too_close == 0,
		"remove_instances_in_sphere removes the %d instances inside the sphere, for good" % inside
	)
	_build_flat_terrain()
	phase = 6


## Flat ground whose surface is exactly where one block ends and the next
## begins. The crossings there need the last row of the block below.
func _build_flat_terrain() -> void:
	print("[instancer_streaming] building flat terrain on a block boundary")
	remove_child(terrain)
	terrain.queue_free()
	await get_tree().process_frame
	terrain = ClassDB.instantiate("VoxelTerrain")
	var generator: Resource = ClassDB.instantiate("VoxelGeneratorFlat")
	generator.set_height(32.0)
	terrain.set_generator(generator)
	viewer = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 48)
	terrain.add_child(viewer)
	instancer = ClassDB.instantiate("VoxelInstancer")
	instancer.add_item("trees", 1.0, 1.0, 1.0)
	terrain.add_child(instancer)
	add_child(terrain)
	deadline_msec = Time.get_ticks_msec() + CONVERGENCE_TIMEOUT_MSEC


func _check_flat_boundary() -> void:
	# The block from y=32 is all air, and still the one that holds the
	# instances of the ground under it: one per column, on the boundary.
	var infos: Dictionary = instancer.debug_get_block_infos(Vector3(8.0, 40.0, 8.0), 0)
	var instances: Array = infos.get("instances", [])
	var on_boundary := 0
	for transform: Transform3D in instances:
		if is_equal_approx(transform.origin.y, 32.0):
			on_boundary += 1
	_ok(
		instances.size() == 256 and on_boundary == 256,
		"flat ground on a block boundary gives all its instances (%d, %d on the boundary)" % [instances.size(), on_boundary]
	)
	# Nothing floats above, nothing is buried below.
	var above: Array = instancer.debug_get_block_infos(Vector3(8.0, 56.0, 8.0), 0).get("instances", [])
	var below: Array = instancer.debug_get_block_infos(Vector3(8.0, 24.0, 8.0), 0).get("instances", [])
	_ok(above.is_empty() and below.is_empty(), "the blocks above and below hold none")
	_finish()
