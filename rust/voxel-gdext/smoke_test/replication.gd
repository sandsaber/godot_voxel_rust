extends Node
## A VoxelTerrainReplicator takes the edited blocks of an authoritative
## terrain to other terrains as byte frames, over whatever a script moves
## them with: only edited blocks, only to the peer whose area covers them,
## each revision once, and garbage refused. A server without a player of its
## own loads the areas of its peers to send them, and meshes none of it; a
## client keeps what comes for blocks it does not hold yet, and writes it
## when they load. A terrain without a viewer holds nothing. Every terrain
## shuts down cleanly.
##
## The terrains are flat at y = 20.


const SETTLE_FRAMES := 30

var failures := 0


func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("[replication] PASS: ", msg)
	else:
		print("[replication] FAIL: ", msg)
		failures += 1


func settle(frames: int = SETTLE_FRAMES) -> void:
	for i in frames:
		await get_tree().process_frame


## Waits until the tool's terrain holds the blocks of `area`.
func wait_editable(tool, area: AABB) -> bool:
	for i in 600:
		if tool.is_area_editable(area):
			return true
		await get_tree().process_frame
	return false


## A flat terrain with a viewer at `viewer_position`, unless it is NAN.
func make_terrain(height: float, viewer_position: Vector3) -> Node3D:
	var terrain: Node3D = ClassDB.instantiate("VoxelTerrain")
	var generator: Resource = ClassDB.instantiate("VoxelGeneratorFlat")
	generator.set("height", height)
	terrain.set_generator(generator)
	if not is_nan(viewer_position.x):
		terrain.add_child(make_viewer(viewer_position))
	return terrain


func make_viewer(position: Vector3) -> Node3D:
	var viewer: Node3D = ClassDB.instantiate("VoxelViewer")
	viewer.set("view_distance", 32)
	viewer.position = position
	return viewer


func make_replicator(role: int) -> Node:
	var replicator: Node = ClassDB.instantiate("VoxelTerrainReplicator")
	replicator.set("role", role)
	return replicator


## The first viewer among the children of a terrain.
func first_viewer(terrain: Node) -> Node3D:
	for child in terrain.get_children():
		if child is VoxelViewer:
			return child
	return null


func mesh_node_count(terrain: Node) -> int:
	var count := 0
	for child in terrain.get_children():
		if child is MeshInstance3D:
			count += 1
	return count


## The blocks of the frames, as text.
func describe(frames: Array) -> String:
	var out: Array[String] = []
	for frame in frames:
		var bytes: PackedByteArray = frame
		out.append("(%d, %d, %d)" % [bytes.decode_s32(3), bytes.decode_s32(7), bytes.decode_s32(11)])
	return ", ".join(out)


func _ready() -> void:
	# --- a server and a client, each with its player at the same place
	var server: Node3D = make_terrain(20.0, Vector3(8.0, 24.0, 8.0))
	var server_replicator: Node = make_replicator(0)
	server.add_child(server_replicator)
	var client: Node3D = make_terrain(20.0, Vector3(8.0, 24.0, 8.0))
	var client_replicator: Node = make_replicator(1)
	client.add_child(client_replicator)
	add_child(server)
	add_child(client)
	await settle()
	_ok(server_replicator.get("role") == 0 and server_replicator.get_role() == 0, "a replicator is a server by default")
	_ok(client_replicator.get("role") == 1 and client_replicator.get_role() == 1, "and a client by its role")
	_ok(server_replicator.ROLE_SERVER == 0 and server_replicator.ROLE_CLIENT == 1, "the role constants")
	client_replicator.set_role(5)
	_ok(client_replicator.get_role() == 1, "a role that is neither of the two is refused")
	var server_tool: VoxelToolTerrain = server.get_voxel_tool()
	var client_tool: VoxelToolTerrain = client.get_voxel_tool()
	server_tool.channel = VoxelBuffer.CHANNEL_SDF
	client_tool.channel = VoxelBuffer.CHANNEL_SDF
	var area := AABB(Vector3(4, 8, 4), Vector3(8, 8, 8))
	var editable := await wait_editable(server_tool, area)
	_ok(editable, "the server terrain loads around its viewer")
	editable = await wait_editable(client_tool, area)
	_ok(editable, "the client terrain loads around its viewer")
	server_replicator.set_peer_area(7, Vector3(8.0, 12.0, 8.0), 1)
	var peer_viewer: Node = server.get_node_or_null("ReplicatorPeer7")
	_ok(peer_viewer is VoxelViewer, "setting a peer area puts a viewer on the server terrain")
	if peer_viewer:
		_ok(
			not peer_viewer.requires_visuals and not peer_viewer.requires_collisions,
			"which asks for no mesh")
		_ok(peer_viewer.network_peer_id == 7, "and stands for the peer")
	# Nothing edited yet: nothing to send.
	var frames: Array = server_replicator.poll_outbound(7)
	_ok(frames.is_empty(), "an unedited terrain sends nothing (%d)" % frames.size())

	server_tool.mode = VoxelToolTerrain.MODE_REMOVE
	server_tool.do_sphere(Vector3(8.0, 12.0, 8.0), 3.0)
	await settle(10)
	# The brush reaches one voxel into the block above: two blocks are edited.
	var at := Vector3i(8, 12, 8)
	var server_value: float = server_tool.get_voxel_f(at)
	var client_value: float = client_tool.get_voxel_f(at)
	_ok(server_value > 0.0 and client_value < 0.0, "the server dug where the client is still solid (%f, %f)" % [server_value, client_value])

	frames = server_replicator.poll_outbound(7)
	_ok(frames.size() == 2, "the poll returns the edited blocks as frames (%d: %s)" % [frames.size(), describe(frames)])
	var applied := 0
	for frame in frames:
		if client_replicator.receive_frame(frame):
			applied += 1
	_ok(applied == frames.size(), "every frame is taken on the client (%d of %d)" % [applied, frames.size()])
	await settle(10)
	client_value = client_tool.get_voxel_f(at)
	_ok(is_equal_approx(client_value, server_value), "the client now holds what the server wrote (%f, %f)" % [client_value, server_value])
	var same := true
	for offset in [Vector3i(0, 0, 0), Vector3i(1, 0, 0), Vector3i(-2, 3, 1), Vector3i(5, -5, 5)]:
		if not is_equal_approx(server_tool.get_voxel_f(at + offset), client_tool.get_voxel_f(at + offset)):
			same = false
	_ok(same, "and the rest of the block around it")

	# The same frames again are ones the client has: dropped.
	var again := 0
	for frame in frames:
		if client_replicator.receive_frame(frame):
			again += 1
	_ok(again == 0, "a frame the client already has is dropped (%d)" % again)
	# Nothing changed since: the poll sends nothing more.
	frames = server_replicator.poll_outbound(7)
	_ok(frames.is_empty(), "a second poll without an edit sends nothing (%d)" % frames.size())

	# A new edit replicates again.
	server_tool.do_sphere(Vector3(5.0, 24.0, 5.0), 2.0)
	await settle(10)
	frames = server_replicator.poll_outbound(7)
	_ok(not frames.is_empty(), "a new edit is sent again (%d)" % frames.size())
	for frame in frames:
		client_replicator.receive_frame(frame)
	await settle(10)
	_ok(
		is_equal_approx(server_tool.get_voxel_f(Vector3i(5, 24, 5)), client_tool.get_voxel_f(Vector3i(5, 24, 5))),
		"the client follows the second edit")

	# Garbage is refused.
	_ok(not client_replicator.receive_frame(PackedByteArray()), "an empty frame is refused")
	_ok(not client_replicator.receive_frame(PackedByteArray([1, 2, 3])), "a truncated frame is refused")
	# A peer outside the area gets nothing.
	server_replicator.set_peer_area(9, Vector3(500.0, 22.0, 500.0), 1)
	server_tool.do_sphere(Vector3(11.0, 24.0, 11.0), 1.5)
	await settle(10)
	_ok(server_replicator.poll_outbound(9).is_empty(), "a peer whose area is elsewhere gets nothing")
	frames = server_replicator.poll_outbound(7)
	_ok(not frames.is_empty(), "while the peer in the area does")
	for frame in frames:
		client_replicator.receive_frame(frame)
	server_replicator.remove_peer(9)
	await settle(2)
	_ok(server.get_node_or_null("ReplicatorPeer9") == null, "remove_peer takes the viewer of the peer with it")
	# The peer leaves the edited blocks and comes back: both are sent again,
	# and a client that keeps them takes nothing from that.
	server_replicator.set_peer_area(7, Vector3(500.0, 22.0, 500.0), 1)
	_ok(server_replicator.poll_outbound(7).is_empty(), "a peer that left the edited blocks is sent nothing")
	server_replicator.set_peer_area(7, Vector3(8.0, 12.0, 8.0), 1)
	var resent: Array = server_replicator.poll_outbound(7)
	_ok(resent.size() == 2, "and they are sent again when it comes back (%d: %s)" % [resent.size(), describe(resent)])
	again = 0
	for frame in resent:
		if client_replicator.receive_frame(frame):
			again += 1
	_ok(again == 0, "which the client that keeps them ignores (%d)" % again)
	# After a reset the client takes its frames again.
	client_replicator.reset_client()
	again = 0
	for frame in resent:
		if client_replicator.receive_frame(frame):
			again += 1
	_ok(again == resent.size(), "after reset_client the frames are taken again (%d)" % again)
	# The roles hold.
	_ok(not server_replicator.receive_frame(PackedByteArray()), "a server does not take frames")
	_ok(client_replicator.poll_outbound(7).is_empty(), "a client does not give frames")
	client_replicator.set_peer_area(3, Vector3.ZERO, 1)
	_ok(client.get_node_or_null("ReplicatorPeer3") == null, "a client makes no viewer for a peer")
	# An area wider than the terrain loads stops where the terrain does.
	server_replicator.set_peer_area(4, Vector3(8.0, 12.0, 8.0), 400)
	var wide_viewer: Node = server.get_node_or_null("ReplicatorPeer4")
	_ok(
		wide_viewer != null and wide_viewer.view_distance == server.max_view_distance,
		"a wide area stops at max_view_distance (%s)" % (str(wide_viewer.view_distance) if wide_viewer else "none"))

	# --- a server with no player of its own, and a client whose player is elsewhere
	var dedicated: Node3D = make_terrain(20.0, Vector3(NAN, 0, 0))
	var dedicated_replicator: Node = make_replicator(0)
	dedicated.add_child(dedicated_replicator)
	# An edit made while a player was there.
	var passerby := make_viewer(Vector3(8.0, 24.0, 8.0))
	dedicated.add_child(passerby)
	var late_client: Node3D = make_terrain(20.0, Vector3(5000.0, 24.0, 5000.0))
	var late_replicator: Node = make_replicator(1)
	late_client.add_child(late_replicator)
	add_child(dedicated)
	add_child(late_client)
	await settle()
	var dedicated_tool: VoxelToolTerrain = dedicated.get_voxel_tool()
	dedicated_tool.channel = VoxelBuffer.CHANNEL_SDF
	editable = await wait_editable(dedicated_tool, area)
	_ok(editable, "the server terrain loads around the player passing by")
	dedicated_tool.mode = VoxelToolTerrain.MODE_REMOVE
	dedicated_tool.do_sphere(Vector3(8.0, 12.0, 8.0), 3.0)
	await settle(10)
	var dug: float = dedicated_tool.get_voxel_f(at)
	passerby.queue_free()
	await settle()
	_ok(dedicated.get_child_count() == 1, "the player is gone, and the server has no viewer left")
	# With no viewer the server holds nothing, not around the origin.
	var released := false
	for i in 300:
		if dedicated.get_mesh_block_count() == 0 and not dedicated_tool.is_area_editable(area):
			released = true
			break
		await get_tree().process_frame
	_ok(released, "without a viewer the server loads nothing, not around the origin")
	dedicated_replicator.set_peer_area(7, Vector3(8.0, 12.0, 8.0), 1)
	await settle()
	frames = dedicated_replicator.poll_outbound(7)
	_ok(frames.size() == 2, "a server without a player sends the edited blocks of the area (%d: %s)" % [frames.size(), describe(frames)])
	_ok(mesh_node_count(dedicated) == 0, "and builds no mesh for them")
	# The client's player is far away: the blocks are kept for when they load.
	applied = 0
	for frame in frames:
		if late_replicator.receive_frame(frame):
			applied += 1
	_ok(applied == frames.size(), "the client takes the frames of blocks it does not hold (%d)" % applied)
	_ok(late_client.get_node_or_null("ReplicatorPeer7") == null, "a client makes no viewer for them")
	var late_tool: VoxelToolTerrain = late_client.get_voxel_tool()
	late_tool.channel = VoxelBuffer.CHANNEL_SDF
	var late_viewer: Node3D = first_viewer(late_client)
	late_viewer.position = Vector3(8.0, 24.0, 8.0)
	await settle(60)
	_ok(
		is_equal_approx(late_tool.get_voxel_f(at), dug),
		"the blocks are edited when the player gets there (%f, %f)" % [late_tool.get_voxel_f(at), dug])
	# The player leaves, and comes back: still edited, with nothing more sent.
	late_viewer.position = Vector3(5000.0, 24.0, 5000.0)
	await settle(60)
	late_viewer.position = Vector3(8.0, 24.0, 8.0)
	await settle(60)
	_ok(is_equal_approx(late_tool.get_voxel_f(at), dug), "and after the player left and came back (%f)" % late_tool.get_voxel_f(at))
	_ok(dedicated_replicator.poll_outbound(7).is_empty(), "with nothing more from the server")
	again = 0
	for frame in frames:
		if late_replicator.receive_frame(frame):
			again += 1
	_ok(again == 0, "and the same frames again change nothing")

	# --- without a terrain for a parent
	var loose_server: Node = make_replicator(0)
	add_child(loose_server)
	_ok(loose_server.poll_outbound(1).is_empty(), "a server without a terrain for a parent sends nothing")
	loose_server.set_peer_area(1, Vector3.ZERO, 1)
	var loose_client: Node = make_replicator(1)
	add_child(loose_client)
	_ok(not loose_client.receive_frame(PackedByteArray()), "a client without a terrain for a parent refuses frames")
	loose_client.reset_client()
	loose_server.queue_free()
	loose_client.queue_free()

	# --- under a terrain that is not in the tree
	var outside: Node3D = make_terrain(20.0, Vector3(NAN, 0, 0))
	var early: Node = make_replicator(0)
	outside.add_child(early)
	early.set_peer_area(7, Vector3(8.0, 12.0, 8.0), 1)
	_ok(outside.get_node_or_null("ReplicatorPeer7") == null, "a peer area is refused while the terrain is out of the tree, and makes no viewer")
	add_child(outside)
	await settle()
	early.set_peer_area(7, Vector3(8.0, 12.0, 8.0), 1)
	_ok(outside.get_node_or_null("ReplicatorPeer7") != null, "and taken once the terrain is in the tree")

	print("=== replication result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)
