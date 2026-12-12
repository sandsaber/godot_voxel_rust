extends Node3D
## A VoxelInstancer gives its instances colliders: the collision shapes,
## layers and groups an item declares, the body node made per instance, what
## freeing one does, and the colliders limited to a distance from the viewer.
## Also where "up" is on the terrain, fading, and the typed normalmap
## generator override of a VoxelLodTerrain.
##
## The terrain is flat at y = 32, so every surface point is known: one per
## column of the block, a 16 x 16 grid. The viewer stands at the center of
## block (0, 0), two voxels above the ground.

const SETTLE_FRAMES := 40
const ITEM_ID := 4

var failures := 0
var terrain: Node3D
var viewer: Node3D
var instancer: Node3D
var item: Resource
var shape: BoxShape3D
var local := Transform3D(Basis(), Vector3(0.0, 0.5, 0.0))


func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("[instancer_collision] PASS: ", msg)
	else:
		print("[instancer_collision] FAIL: ", msg)
		failures += 1


func settle(frames: int = SETTLE_FRAMES) -> void:
	for i in frames:
		await get_tree().process_frame


## The collider nodes of the item in the block under `at`, none while the
## block is not loaded.
func bodies_at(at: Vector3) -> Array:
	return instancer.debug_get_block_infos(at, ITEM_ID).get("bodies", [])


func all_bodies() -> Array:
	var out := []
	for child in instancer.get_children():
		if child is VoxelInstancerRigidBody:
			out.append(child)
	return out


func multimeshes() -> Array:
	var out := []
	for child in instancer.get_children():
		if child is MultiMeshInstance3D:
			out.append(child)
	return out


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
	await settle()

	var library: Resource = ClassDB.instantiate("VoxelInstanceLibrary")
	item = ClassDB.instantiate("VoxelInstanceLibraryMultiMeshItem")
	item.mesh = BoxMesh.new()
	item.density = 1.0
	item.name = "boxes"
	library.add_item(ITEM_ID, item)

	_check_defaults()
	_check_shape_list()
	instancer.library = library
	await settle()
	await _check_colliders()
	await _check_distance()
	_check_template()
	await _check_up_mode()
	await _check_fading()
	_check_normalmap_override()

	print("=== instancer collision result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)


func _check_defaults() -> void:
	_ok(
		instancer.get("up_mode") == 0 and instancer.get_up_mode() == 0,
		"up_mode defaults to UP_MODE_POSITIVE_Y")
	instancer.set_up_mode(7)
	_ok(instancer.get_up_mode() == 0, "an unknown up_mode is refused")
	_ok(
		instancer.get("collision_update_budget_microseconds") == 500
			and instancer.get_collision_update_budget_microseconds() == 500,
		"collision_update_budget_microseconds defaults to 500")
	instancer.set_collision_update_budget_microseconds(-5)
	_ok(
		instancer.get_collision_update_budget_microseconds() == 0,
		"a negative collision update budget is 0")
	instancer.set_collision_update_budget_microseconds(500)
	_ok(instancer.get("fading_enabled") == false, "fading_enabled defaults to false")
	_ok(
		is_equal_approx(instancer.get("fading_duration"), 0.3),
		"fading_duration defaults to 0.3")
	instancer.set_fading_duration(9.0)
	_ok(is_equal_approx(instancer.get_fading_duration(), 5.0), "fading_duration is capped at 5")
	instancer.set_fading_duration(-1.0)
	_ok(instancer.get_fading_duration() == 0.0, "a negative fading_duration is 0")
	instancer.set_fading_duration(NAN)
	_ok(instancer.get_fading_duration() == 0.0, "a NaN fading_duration is refused")
	instancer.set_fading_duration(0.3)

	_ok(
		is_equal_approx(item.collision_distance, -1.0)
			and item.collision_layer == 1
			and item.collision_mask == 1
			and item.get_collision_shapes().is_empty()
			and item.get_collider_group_names().is_empty(),
		"item collision defaults: distance -1, layer 1, mask 1, no shapes, no groups")
	item.collision_distance = 40.0
	_ok(
		is_equal_approx(item.get_collision_distance(), 40.0),
		"collision_distance round trips")
	item.collision_distance = -1.0


## The list alternates a shape and its transform on the instance. Anything
## else is refused as a whole, so a half-taken list never remains.
func _check_shape_list() -> void:
	shape = BoxShape3D.new()
	item.set_collision_shapes([shape, local])
	var got: Array = item.get_collision_shapes()
	_ok(
		got.size() == 2 and got[0] == shape and got[1] == local,
		"collision shapes come back as shape and transform")
	item.set_collision_shapes([shape])
	_ok(item.get_collision_shapes().size() == 2, "an odd list is refused")
	var node := Node.new()
	item.set_collision_shapes([node, local])
	node.free()
	_ok(item.get_collision_shapes().size() == 2, "a node is not a shape")
	item.set_collision_shapes([shape, 5])
	_ok(item.get_collision_shapes().size() == 2, "a number is not a transform")
	item.set_collision_shapes([])
	_ok(item.get_collision_shapes().is_empty(), "an empty list clears the shapes")
	item.collision_shapes = [shape, local]
	_ok(item.get_collision_shapes().size() == 2, "the property takes the list")
	item.set_collider_group_names(["trees", "choppable"])
	_ok(
		item.get_collider_group_names() == Array(["trees", "choppable"], TYPE_STRING_NAME, "", null),
		"collider group names round trip: %s" % str(item.get_collider_group_names()))
	item.set_collider_group_names([StringName("rocks"), "", 7])
	_ok(
		item.get_collider_group_names() == Array(["rocks"], TYPE_STRING_NAME, "", null),
		"an empty name or another type is left out")
	item.collision_layer = 5
	item.collision_mask = 9
	item.set_collider_group_names(["trees", "choppable"])


## With a negative collision distance every instance has a collider: a still
## rigid body with the shapes, layers and groups of its item, standing where
## the instance does. Freeing one removes the instance, for good.
func _check_colliders() -> void:
	var at := Vector3(8.0, 40.0, 8.0)
	var infos: Dictionary = instancer.debug_get_block_infos(at, ITEM_ID)
	var instances: Array = infos["instances"]
	var bodies := bodies_at(at)
	_ok(instances.size() == 256, "the block has an instance per point (%d)" % instances.size())
	_ok(
		bodies.size() == instances.size(),
		"one collider per instance (%d bodies, %d instances)" % [bodies.size(), instances.size()])
	_ok(
		all_bodies().size() == int(instancer.get_streamed_instance_count()),
		"a collider for every streamed instance (%d, %d)" % [all_bodies().size(), instancer.get_streamed_instance_count()])
	if bodies.is_empty():
		return
	# The body farthest from where the block is dug below: its point stays.
	var body: RigidBody3D = bodies[0]
	for other in bodies:
		if other.position.distance_to(Vector3(4.0, 32.0, 4.0)) > body.position.distance_to(Vector3(4.0, 32.0, 4.0)):
			body = other
	_ok(body is VoxelInstancerRigidBody, "the collider is a VoxelInstancerRigidBody")
	_ok(
		body.freeze and body.freeze_mode == RigidBody3D.FREEZE_MODE_STATIC,
		"the body is held still, static")
	_ok(body.collision_layer == 5 and body.collision_mask == 9, "the body has the layers of its item")
	_ok(
		body.is_in_group("trees") and body.is_in_group("choppable"),
		"the body joins the groups of its item")
	_ok(
		body.get_child_count() == 1 and body.get_child(0) is CollisionShape3D
			and body.get_child(0).shape == shape and body.get_child(0).transform == local,
		"the body carries a CollisionShape3D per shape, where the item says")
	_ok(body.get_library_item_id() == ITEM_ID, "the body tells the id of its item")
	_ok(body.get_parent() == instancer, "the body is a child of the instancer")
	var stands := false
	for transform in instances:
		if transform.origin.is_equal_approx(body.position):
			stands = true
	_ok(stands, "the body stands where an instance does")

	# A ray from above comes down on it: the instance is solid.
	await settle(5)
	var query := PhysicsRayQueryParameters3D.create(body.position + Vector3(0, 5, 0), body.position + Vector3(0, -5, 0))
	var hit: Dictionary = get_world_3d().direct_space_state.intersect_ray(query)
	_ok(not hit.is_empty() and hit.get("collider") == body, "a ray from above hits the collider")

	# Freeing a body removes its instance with it.
	var before: int = instances.size()
	var streamed_before: int = instancer.get_streamed_instance_count()
	var released: Vector3 = body.position
	body.queue_free_and_notify_instancer()
	await settle(5)
	var after: Dictionary = instancer.debug_get_block_infos(at, ITEM_ID)
	_ok(
		after["instances"].size() == before - 1 and after["bodies"].size() == before - 1,
		"queue_free_and_notify_instancer removes the instance and its collider (%d -> %d)" % [before, after["instances"].size()])
	_ok(
		instancer.get_streamed_instance_count() == streamed_before - 1,
		"the streamed count follows")
	_ok(not is_instance_valid(body), "the body was freed")
	# Plain queue_free works too.
	var second: RigidBody3D = after["bodies"][0]
	second.queue_free()
	await settle(5)
	_ok(
		instancer.debug_get_block_infos(at, ITEM_ID)["instances"].size() == before - 2,
		"a plain queue_free removes the instance too")
	var flat_ground := 0
	for transform in instancer.debug_get_block_infos(at, ITEM_ID)["instances"]:
		var origin: Vector3 = transform.origin
		if origin.y >= 31.9 and Vector2(origin.x - 4.0, origin.z - 4.0).length() < 2.0:
			flat_ground += 1
	# A body made by hand belongs to no instancer.
	var loose: RigidBody3D = ClassDB.instantiate("VoxelInstancerRigidBody")
	_ok(loose.get_library_item_id() == -1, "a body no instancer made tells no item")
	loose.queue_free()
	# An edit of the block scatters it again: the freed instances stay freed.
	var tool: VoxelToolTerrain = terrain.get_voxel_tool()
	tool.channel = VoxelBuffer.CHANNEL_SDF
	tool.mode = VoxelTool.MODE_REMOVE
	tool.do_sphere(Vector3(4.0, 34.0, 4.0), 3.0)
	await settle(20)
	var rescattered: Array = instancer.debug_get_block_infos(at, ITEM_ID)["instances"]
	var still_there := 0
	var dug := 0
	for transform in rescattered:
		var origin: Vector3 = transform.origin
		if origin.y >= 31.9 and Vector2(origin.x - 4.0, origin.z - 4.0).length() < 2.0:
			dug += 1
		if origin.is_equal_approx(released):
			still_there += 1
	_ok(flat_ground > 0 and dug == 0, "the edit moved the instances over the dug ground (%d went)" % flat_ground)
	_ok(still_there == 0, "the freed instance does not come back when its block is scattered again")


## A positive collision distance gives a block colliders only while its box
## is within that distance of the viewer, and takes them back a little
## further out.
func _check_distance() -> void:
	item.collision_distance = 20.0
	await settle(60)
	var near := bodies_at(Vector3(8.0, 40.0, 8.0))
	var far_at := Vector3(8.0, 40.0, 56.0)
	_ok(not near.is_empty(), "near the viewer, a distance-limited item has colliders (%d)" % near.size())
	_ok(bodies_at(far_at).is_empty(), "far from the viewer it has none")
	# The nine blocks whose box is within 20 of the viewer.
	var blocks_with_bodies := {}
	for other in all_bodies():
		blocks_with_bodies[Vector2i(floori(other.position.x / 16.0), floori(other.position.z / 16.0))] = true
	_ok(
		blocks_with_bodies.size() == 9,
		"only the nine blocks within the distance have colliders (%d bodies in %d blocks)" % [all_bodies().size(), blocks_with_bodies.size()])
	viewer.position = Vector3(8.0, 34.0, 56.0)
	await settle(60)
	_ok(
		bodies_at(Vector3(8.0, 40.0, 8.0)).is_empty() and not bodies_at(far_at).is_empty(),
		"the viewer moving takes the colliders from where it left and gives them where it stands")
	viewer.position = Vector3(8.0, 34.0, 8.0)
	await settle(60)
	item.collision_distance = 0.0
	await settle(60)
	_ok(all_bodies().is_empty(), "a distance of 0 gives no colliders")
	item.collision_distance = -1.0
	item.collision_shapes = []
	await settle(60)
	_ok(all_bodies().is_empty(), "an item without shapes gives no colliders")


## A scene whose root is a physics body gives the item what its colliders
## need: the layers of the body, a shape per `CollisionShape3D` child of it,
## and its groups. The meshes come as before.
func _check_template() -> void:
	var scene_root := StaticBody3D.new()
	var mesh_instance := MeshInstance3D.new()
	mesh_instance.mesh = BoxMesh.new()
	scene_root.add_child(mesh_instance)
	mesh_instance.owner = scene_root
	var collision := CollisionShape3D.new()
	collision.shape = shape
	collision.position = Vector3(1, 2, 3)
	scene_root.add_child(collision)
	collision.owner = scene_root
	scene_root.add_to_group("rocks", true)
	scene_root.collision_layer = 6
	var packed := PackedScene.new()
	packed.pack(scene_root)
	scene_root.free()
	var instantiated: Node = packed.instantiate()
	item.setup_from_template(instantiated)
	instantiated.free()
	var shapes: Array = item.get_collision_shapes()
	_ok(
		shapes.size() == 2 and shapes[0] == shape and shapes[1].origin == Vector3(1, 2, 3),
		"a physics body for a template root gives a shape per CollisionShape3D child")
	_ok(item.collision_layer == 6, "and its layers")
	_ok(
		item.get_collider_group_names() == Array(["rocks"], TYPE_STRING_NAME, "", null),
		"and its groups")
	_ok(item.get_mesh(0) is BoxMesh, "while its meshes still come from the MeshInstance3Ds")
	item.set_collision_shapes([])
	item.set_collider_group_names([])


## Where "up" is on the terrain turns the instances that do not snap to the
## normal of their surface: upright towards +Y on a plane, away from the
## origin on a planet.
func _check_up_mode() -> void:
	item.snap_to_normal = false
	await settle(60)
	var at := Vector3(8.0, 40.0, 8.0)
	var plane: Array = instancer.debug_get_block_infos(at, ITEM_ID)["instances"]
	_ok(not plane.is_empty(), "the block scatters without snapping")
	# Instances removed on purpose stay removed through the change.
	var hole := Vector3(8.0, 33.0, 8.0)
	instancer.remove_instances_in_sphere(hole, 3.0)
	await settle(5)
	var kept: Array = instancer.debug_get_block_infos(at, ITEM_ID)["instances"]
	var cleared := kept.size() < plane.size()
	for transform in kept:
		if transform.origin.distance_to(hole) < 3.0:
			cleared = false
	_ok(cleared, "instances removed in a sphere are gone (%d -> %d)" % [plane.size(), kept.size()])
	instancer.up_mode = VoxelInstancer.UP_MODE_SPHERE
	_ok(
		instancer.get_up_mode() == VoxelInstancer.UP_MODE_SPHERE,
		"up_mode takes UP_MODE_SPHERE")
	await settle(60)
	var sphere: Array = instancer.debug_get_block_infos(at, ITEM_ID)["instances"]
	var upright := true
	var radial := not sphere.is_empty()
	for transform in plane:
		if not transform.basis.y.normalized().is_equal_approx(Vector3.UP):
			upright = false
	for transform in sphere:
		if not transform.basis.y.normalized().is_equal_approx(transform.origin.normalized()):
			radial = false
	_ok(upright, "UP_MODE_POSITIVE_Y keeps instances upright towards +Y")
	_ok(radial, "UP_MODE_SPHERE turns them upright away from the origin")
	# The same instances, turned: where they stand did not change, and the
	# ones removed in the sphere did not come back.
	var stood := 0
	var returned := 0
	for transform in sphere:
		if plane.has(transform):
			stood += 1
		if transform.origin.distance_to(hole) < 3.0:
			returned += 1
	_ok(
		sphere.size() == kept.size() and stood < sphere.size() / 10,
		"a change of up_mode turns the instances where they stand (%d of %d unchanged)" % [stood, sphere.size()])
	_ok(returned == 0, "and the instances removed on purpose stay removed")
	instancer.up_mode = VoxelInstancer.UP_MODE_POSITIVE_Y
	item.snap_to_normal = true
	await settle(60)
	var snapped: Array = instancer.debug_get_block_infos(at, ITEM_ID)["instances"]
	var on_the_ground := not snapped.is_empty()
	for transform in snapped:
		if not transform.basis.y.normalized().is_equal_approx(Vector3.UP):
			on_the_ground = false
	_ok(on_the_ground, "instances snapped to the normal of flat ground stand upright")


## With fading on, a MultiMesh fades in when its block loads and out when it
## unloads, through `u_lod_fade`: X goes from 0 to 1 over the fade, and Y
## says whether the instances appear or vanish. A fade-out node leaves the
## tree when it is done.
func _check_fading() -> void:
	viewer.position = Vector3(8.0, 3000.0, 8.0)
	await settle()
	_ok(multimeshes().is_empty(), "the viewer leaving unloads the blocks")
	instancer.fading_enabled = true
	instancer.set_fading_duration(5.0)
	viewer.position = Vector3(8.0, 34.0, 8.0)
	await settle()
	var nodes := multimeshes()
	var fading_in := not nodes.is_empty()
	for node in nodes:
		var fade: Variant = node.get_instance_shader_parameter("u_lod_fade")
		if not (typeof(fade) == TYPE_VECTOR2 and fade.y == 1.0 and fade.x < 0.5):
			fading_in = false
	_ok(fading_in, "a block that loads fades in (u_lod_fade x < 0.5, y = 1) in %d nodes" % nodes.size())
	instancer.set_fading_duration(0.0)
	await settle(5)
	var faded := true
	for node in multimeshes():
		var fade: Variant = node.get_instance_shader_parameter("u_lod_fade")
		if not (typeof(fade) == TYPE_VECTOR2 and fade.y == 1.0 and is_equal_approx(fade.x, 1.0)):
			faded = false
	_ok(faded, "the fade in ends at x = 1")
	# Leaving: the MultiMesh stays while it fades out, then goes.
	instancer.set_fading_duration(5.0)
	viewer.position = Vector3(8.0, 3000.0, 8.0)
	await settle(5)
	nodes = multimeshes()
	var fading_out := not nodes.is_empty()
	for node in nodes:
		var fade: Variant = node.get_instance_shader_parameter("u_lod_fade")
		if not (typeof(fade) == TYPE_VECTOR2 and fade.y == 0.0):
			fading_out = false
	_ok(
		fading_out,
		"the blocks the viewer left fade out (y = 0) instead of going at once (%d fading)" % nodes.size())
	instancer.set_fading_duration(0.0)
	await settle(5)
	_ok(multimeshes().is_empty(), "when the fade out ends the MultiMeshes leave")
	# Without fading they go at once.
	instancer.fading_enabled = false
	instancer.set_fading_duration(5.0)
	viewer.position = Vector3(8.0, 34.0, 8.0)
	await settle()
	_ok(not multimeshes().is_empty(), "the blocks load again")
	var plain := true
	for node in multimeshes():
		if node.get_instance_shader_parameter("u_lod_fade") != null:
			plain = false
	_ok(plain, "without fading no u_lod_fade is written")
	viewer.position = Vector3(8.0, 3000.0, 8.0)
	await settle(5)
	_ok(multimeshes().is_empty(), "and the MultiMeshes go at once")


## The normalmap generator override of a LOD terrain comes back typed, takes
## only a generator, and clears with null.
func _check_normalmap_override() -> void:
	var lod_terrain: Node3D = ClassDB.instantiate("VoxelLodTerrain")
	var generator: Resource = ClassDB.instantiate("VoxelGeneratorFlat")
	_ok(lod_terrain.get_normalmap_generator_override() == null, "the normalmap override is null by default")
	lod_terrain.set_normalmap_generator_override(generator)
	_ok(
		lod_terrain.get_normalmap_generator_override() == generator,
		"the normalmap override comes back typed")
	lod_terrain.set_normalmap_generator_override(ClassDB.instantiate("VoxelInstanceLibrary"))
	_ok(
		lod_terrain.get_normalmap_generator_override() == generator,
		"a resource that is no generator is refused")
	lod_terrain.set_normalmap_generator_override(null)
	_ok(lod_terrain.get_normalmap_generator_override() == null, "null clears the normalmap override")
	lod_terrain.free()
