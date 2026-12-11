extends Node
## Script classes check: a generator and a stream written in GDScript. The
## two base classes are registered with upstream's callbacks, which the engine
## calls on its paging threads; a terrain shows what the generator writes and
## hands its edits to the stream, which another terrain reads back. The
## streams built into the extension answer the base surface too. Exits with
## code 0 on success, 1 on any failure.
## (The two classes were absent: a GDScript could not fill a terrain or store
## its blocks.)

const WAIT_MSEC := 20_000
const SDF := VoxelBuffer.CHANNEL_SDF

var failures := 0


func _ok(condition: bool, message: String) -> void:
	if condition:
		print("  PASS: ", message)
	else:
		print("  FAIL: ", message)
		failures += 1


func _ready() -> void:
	print("=== voxel-gdext script classes test ===")
	registration()
	await generator_through_terrain()
	await generator_through_lod_terrain()
	stream_surface()
	streams_built_in()
	await stream_through_terrains()
	await stream_keeps_generator_output()
	print("=== result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)


func settle(frames: int) -> void:
	for i in frames:
		await get_tree().process_frame


## A terrain of `generator` and `stream` (either may be null) with a viewer
## seeing 32 voxels around it, in the tree.
func new_terrain(generator: Resource, stream: Resource) -> Node3D:
	var terrain := ClassDB.instantiate("VoxelTerrain") as Node3D
	if generator != null:
		terrain.set_generator(generator)
	if stream != null:
		terrain.set_stream(stream)
	add_viewer(terrain, 32)
	add_child(terrain)
	return terrain


func add_viewer(terrain: Node3D, view_distance: int) -> void:
	var viewer := ClassDB.instantiate("VoxelViewer") as Node3D
	viewer.set_view_distance(view_distance)
	terrain.add_child(viewer)


## Wait until `terrain` shows at least `count` mesh blocks, or too long.
func wait_for_meshes(terrain: Node3D, count: int) -> bool:
	var deadline := Time.get_ticks_msec() + WAIT_MSEC
	while Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
		if int(terrain.get_mesh_block_count()) >= count:
			return true
	return false


## Take `node` out of the tree and wait until it is gone.
func free_and_wait(node: Node) -> void:
	var reference: WeakRef = weakref(node)
	var label: String = node.name
	node.queue_free()
	var deadline := Time.get_ticks_msec() + WAIT_MSEC
	while reference.get_ref() != null and Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
	_ok(reference.get_ref() == null, "the terrain %s is gone once freed" % label)


## Whether `class_name_` declares `callback` as a method a script may override.
func is_virtual(class_name_: String, callback: String) -> bool:
	for method in ClassDB.class_get_method_list(class_name_, true):
		if String(method["name"]) == callback:
			return (int(method["flags"]) & METHOD_FLAG_VIRTUAL) != 0
	return false


func registration() -> void:
	_ok(ClassDB.class_exists("VoxelGeneratorScript"), "VoxelGeneratorScript is registered")
	_ok(ClassDB.class_exists("VoxelStreamScript"), "VoxelStreamScript is registered")
	# A script overriding a method the engine does not flag as overridable
	# gets a warning from GDScript, so the flags are part of the contract.
	_ok(is_virtual("VoxelGeneratorScript", "_generate_block"), "_generate_block is a method a script overrides")
	_ok(is_virtual("VoxelGeneratorScript", "_get_used_channels_mask"), "_get_used_channels_mask is a method a script overrides")
	for callback in ["_load_voxel_block", "_save_voxel_block", "_get_used_channels_mask"]:
		_ok(is_virtual("VoxelStreamScript", callback), "%s is a method a script overrides" % callback)
	var bare_generator: Resource = VoxelGeneratorScript.new()
	_ok(bare_generator is VoxelGeneratorScript, "the generator class instantiates without a script")
	var bare_stream: Resource = VoxelStreamScript.new()
	_ok(bare_stream is VoxelStreamScript, "the stream class instantiates without a script")


func generator_through_terrain() -> void:
	var generator: Resource = load("res://script_generator_fixture.gd").new()
	_ok(generator is VoxelGeneratorScript, "a script extending VoxelGeneratorScript is one")
	# Called from GDScript, the script's own function answers.
	var buffer := VoxelBuffer.new()
	buffer.create(16, 16, 16)
	generator._generate_block(buffer, Vector3i(16, 32, 0), 0)
	_ok(
		absf(buffer.get_voxel_f(3, 5, 7, SDF) - 33.0) < 0.05,
		"called from GDScript, _generate_block writes what the script says (%f)" % buffer.get_voxel_f(3, 5, 7, SDF)
	)
	_ok(int(generator._get_used_channels_mask()) == 2, "_get_used_channels_mask answers the script")
	generator.reset()

	var terrain := new_terrain(generator, null)
	_ok(terrain.get_generator() == generator, "the terrain takes the script generator")
	var meshed: bool = await wait_for_meshes(terrain, 8)
	_ok(meshed, "a terrain pages through the script generator (%d mesh blocks)" % int(terrain.get_mesh_block_count()))
	await settle(20)
	var ground := float(terrain.get_voxel_sdf(8, 0, 8))
	var air := float(terrain.get_voxel_sdf(8, 9, 8))
	_ok(absf(ground + 4.0) < 0.01, "voxel (8,0,8) holds the script's value -4 (%f)" % ground)
	_ok(absf(air - 5.0) < 0.01, "voxel (8,9,8) holds the script's value 5 (%f)" % air)
	var hit: PackedFloat32Array = terrain.raycast(8.5, 30.0, 8.5, 0.0, -1.0, 0.0, 64.0)
	_ok(
		hit.size() == 4 and hit[3] > 0.0 and absf(hit[1] - 4.0) < 0.1,
		"a ray from above meets the script's ground at y=4 (%s)" % [hit]
	)
	_ok(generator.blocks > 0, "the script filled %d blocks" % generator.blocks)
	_ok(generator.off_main > 0, "%d of those calls came off the main thread" % generator.off_main)
	_ok(generator.bad_arguments == 0, "every block came as a 16³ buffer at a block corner")
	_ok(generator.non_empty_starts == 0, "every buffer was empty when handed to the script")
	_ok(generator.lods == {0: true}, "a VoxelTerrain asks every block at lod 0")
	_ok(
		generator.last_buffer != null and generator.last_buffer.get_ref() == null,
		"the buffer of a call is gone once the engine is done with it"
	)
	await free_and_wait(terrain)
	# Nothing holds the resource but the engine: it has to let it go.
	var generator_reference: WeakRef = weakref(generator)
	generator = null
	await settle(3)
	_ok(
		generator_reference.get_ref() == null,
		"the engine lets go of a script generator nothing uses any more"
	)

	# A resource of the class that has no script generates nothing.
	var empty: Resource = VoxelGeneratorScript.new()
	var bare_terrain := new_terrain(empty, null)
	await settle(30)
	_ok(
		int(bare_terrain.get_mesh_block_count()) == 0,
		"a VoxelGeneratorScript without a script generates nothing"
	)
	await free_and_wait(bare_terrain)


func generator_through_lod_terrain() -> void:
	var generator: Resource = load("res://script_generator_fixture.gd").new()
	var terrain := ClassDB.instantiate("VoxelLodTerrain") as Node3D
	terrain.set_generator(generator)
	add_viewer(terrain, 96)
	add_child(terrain)
	await settle(180)
	_ok(
		generator.lods.has(0) and generator.lods.size() > 1,
		"a VoxelLodTerrain asks blocks at several levels of detail (%s)" % [generator.lods.keys()]
	)
	_ok(generator.bad_arguments == 0, "every level came as a 16³ buffer at a block corner")
	var tool: Object = terrain.get_voxel_tool()
	tool.channel = int(VoxelBuffer.CHANNEL_SDF)
	var ground := float(tool.get_voxel_f(Vector3i(8, 0, 8)))
	_ok(absf(ground + 4.0) < 0.01, "the LOD terrain holds the script's voxels too (%f)" % ground)
	await free_and_wait(terrain)


func stream_surface() -> void:
	var stream: Resource = load("res://script_stream_fixture.gd").new()
	_ok(stream is VoxelStreamScript, "a script extending VoxelStreamScript is one")
	var missing := VoxelBuffer.new()
	missing.create(16, 16, 16)
	_ok(
		int(stream._load_voxel_block(missing, Vector3i(1, 0, 0), 0)) == VoxelStreamScript.RESULT_BLOCK_NOT_FOUND,
		"a block never saved is not found"
	)
	_ok(
		VoxelStreamScript.RESULT_ERROR == 0
		and VoxelStreamScript.RESULT_BLOCK_NOT_FOUND == 1
		and VoxelStreamScript.RESULT_BLOCK_FOUND == 2,
		"the result codes are upstream's"
	)
	var saved := VoxelBuffer.new()
	saved.create(16, 16, 16)
	saved.set_voxel_f(-3.0, 2, 1, 0, SDF)
	stream._save_voxel_block(saved, Vector3i(2, 0, 0), 0)
	var loaded := VoxelBuffer.new()
	loaded.create(16, 16, 16)
	_ok(
		int(stream._load_voxel_block(loaded, Vector3i(2, 0, 0), 0)) == VoxelStreamScript.RESULT_BLOCK_FOUND,
		"a saved block is found"
	)
	_ok(absf(loaded.get_voxel_f(2, 1, 0, SDF) + 3.0) < 0.01, "the loaded block keeps its voxels")
	_ok(int(stream._get_used_channels_mask()) == 3, "_get_used_channels_mask answers the script")
	_ok(stream.get_block_size() == Vector3(16, 16, 16), "get_block_size answers 16³")
	# The values are upstream's enum: 1 is LZ4 and 2 ZSTD, which this build does not have.
	_ok(int(stream.get_compression_mode()) == 1 and stream.compression_mode == 1, "compression_mode defaults to LZ4")
	stream.set_compression_mode(2)
	_ok(int(stream.get_compression_mode()) == 1, "ZSTD is refused, since this build has no zstd")
	stream.set_compression_mode(5)
	_ok(int(stream.get_compression_mode()) == 1, "an unknown compression mode is refused")
	stream.set_compression_mode(0)
	_ok(stream.compression_mode == 0, "compression_mode follows the setter")
	stream.save_generator_output = true
	_ok(bool(stream.get_save_generator_output()), "save_generator_output round-trips")
	stream.flush()


func streams_built_in() -> void:
	# The surface upstream gives VoxelStream belongs to every stream.
	var memory: Resource = VoxelStreamMemory.new()
	var files: Resource = VoxelStreamRegionFiles.new()
	for stream in [memory, files]:
		var label: String = stream.get_class()
		_ok(stream.get_block_size() == Vector3(16, 16, 16), "%s answers get_block_size" % label)
		_ok(int(stream.get_used_channels_mask()) == 255, "%s stores every channel" % label)
		_ok(stream.RESULT_ERROR == 0 and stream.RESULT_BLOCK_FOUND == 2, "%s carries the result codes" % label)
	files.set_block_size_po2(5)
	_ok(files.get_block_size() == Vector3(32, 32, 32), "a region files stream answers its block_size_po2")
	for stream in [memory, files, VoxelStream.new(), VoxelStreamScript.new()]:
		var label: String = stream.get_class()
		_ok(int(stream.get_compression_mode()) == 1, "%s defaults to LZ4, as upstream" % label)
		stream.set_compression_mode(2)
		_ok(int(stream.get_compression_mode()) == 1, "%s refuses ZSTD" % label)
	_ok(String(files.get_directory()).is_empty(), "a region files stream starts without a directory, as upstream")
	# A memory stream keeps its blocks compressed with the mode it has.
	var block := VoxelBuffer.new()
	block.create(16, 16, 16)
	block.set_voxel_f(-3.0, 2, 1, 0, SDF)
	block.set_voxel(5, 4, 4, 4, VoxelBuffer.CHANNEL_TYPE)
	var position := Vector3i(3, -2, 5)
	for mode: int in [0, 1]:
		memory.set_compression_mode(mode)
		memory.save_voxel_block(block, position, 0)
		var loaded := VoxelBuffer.new()
		loaded.create(16, 16, 16)
		_ok(
			int(memory.load_voxel_block(loaded, position, 0)) == VoxelStreamMemory.RESULT_BLOCK_FOUND
			and absf(loaded.get_voxel_f(2, 1, 0, SDF) + 3.0) < 0.01
			and int(loaded.get_voxel(4, 4, 4, VoxelBuffer.CHANNEL_TYPE)) == 5,
			"VoxelStreamMemory round-trips a block kept with compression mode %d" % mode
		)
	# A block compressed as LZ4 starts with the tag upstream reads as LZ4.
	var envelope: RefCounted = VoxelCompressedData.new()
	_ok(int(envelope.get_compression_mode()) == 1, "VoxelCompressedData defaults to LZ4")
	var plain := PackedByteArray()
	for i in 64:
		plain.append(i)
	var packed: PackedByteArray = envelope.compress_bytes(plain)
	_ok(packed.size() > 5 and packed[0] == 2, "LZ4 writes upstream's LZ4 tag (got %s)" % [packed.slice(0, 1)])
	_ok(envelope.decompress_bytes(packed) == plain, "and reads the bytes back")
	envelope.set_compression_mode(2)
	_ok(
		int(envelope.get_compression_mode()) == 1 and envelope.decompress_bytes(envelope.compress_bytes(plain)) == plain,
		"VoxelCompressedData refuses ZSTD too, and keeps compressing"
	)
	_ok(int(VoxelStream.new().get_used_channels_mask()) == 0, "the abstract VoxelStream stores no channel")
	_ok(VoxelStream.new().get_block_size() == Vector3(16, 16, 16), "the abstract VoxelStream answers 16³")


func stream_through_terrains() -> void:
	var stream: Resource = load("res://script_stream_fixture.gd").new()
	# Without a script the class is a stream that finds nothing.
	var bare: Resource = VoxelStreamScript.new()
	var bare_terrain := new_terrain(ClassDB.instantiate("VoxelGeneratorFlat"), bare)
	var generated: bool = await wait_for_meshes(bare_terrain, 4)
	_ok(generated, "a VoxelStreamScript without a script lets the terrain generate")
	await free_and_wait(bare_terrain)

	var terrain := new_terrain(ClassDB.instantiate("VoxelGeneratorFlat"), stream)
	var meshed: bool = await wait_for_meshes(terrain, 4)
	_ok(meshed, "a terrain pages through a script stream")
	await settle(10)
	var edit := -1.25
	_ok(bool(terrain.set_voxel_sdf(20, 12, 20, edit)), "an edit is accepted")
	terrain.save_modified_blocks()
	await settle(10)
	_ok(stream.saves >= 1, "the terrain handed the edited block to the script (%d saves)" % stream.saves)
	var kept: VoxelBuffer = stream.kept(Vector3i(1, 0, 1))
	_ok(
		kept != null and absf(kept.get_voxel_f(4, 12, 4, SDF) - edit) < 0.01,
		"the buffer the script kept holds the edit"
	)
	await free_and_wait(terrain)

	var loads_before: int = stream.loads
	var again := new_terrain(ClassDB.instantiate("VoxelGeneratorFlat"), stream)
	var meshed_again: bool = await wait_for_meshes(again, 4)
	_ok(meshed_again, "another terrain pages through the same script stream")
	await settle(30)
	var value := float(again.get_voxel_sdf(20, 12, 20))
	_ok(absf(value - edit) < 0.01, "it loads the edit through the script (%f)" % value)
	_ok(stream.loads > loads_before, "its loads went through the script")
	_ok(stream.off_main > 0, "%d of those calls came off the main thread" % stream.off_main)
	await free_and_wait(again)
	var stream_reference: WeakRef = weakref(stream)
	stream = null
	kept = null
	await settle(3)
	_ok(
		stream_reference.get_ref() == null,
		"the engine lets go of a script stream nothing uses any more"
	)


func stream_keeps_generator_output() -> void:
	for enabled: bool in [true, false]:
		var stream: Resource = load("res://script_stream_fixture.gd").new()
		stream.save_generator_output = enabled
		var terrain := new_terrain(ClassDB.instantiate("VoxelGeneratorFlat"), stream)
		var meshed: bool = await wait_for_meshes(terrain, 4)
		if enabled:
			_ok(meshed and stream.saves > 0, "with save_generator_output the generator's blocks reach the script")
		else:
			_ok(meshed and stream.saves == 0, "and without it, none does")
		await free_and_wait(terrain)
