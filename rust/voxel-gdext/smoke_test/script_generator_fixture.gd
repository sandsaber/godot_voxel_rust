extends VoxelGeneratorScript
## A generator written in GDScript, for `script_classes.tscn`: a flat ground
## at y=4, and a record of how the engine called it.
##
## The record is kept under a mutex because the engine calls `_generate_block`
## on several threads at once.

const GROUND_HEIGHT := 4
const BLOCK_EDGE := 16

var mutex := Mutex.new()
## Blocks the engine asked for, through a terrain.
var blocks := 0
## Of those, the calls made off the main thread.
var off_main := 0
## Calls whose buffer was not empty to begin with.
var non_empty_starts := 0
## Calls whose buffer or origin was not that of a block request.
var bad_arguments := 0
## The levels of detail the blocks were asked at.
var lods := {}
## The buffer of the last call. The engine empties it once the call is over.
var last_buffer: WeakRef


func _generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3i, lod: int) -> void:
	mutex.lock()
	blocks += 1
	if OS.get_thread_caller_id() != OS.get_main_thread_id():
		off_main += 1
	lods[lod] = true
	last_buffer = weakref(out_buffer)
	mutex.unlock()
	if (
		out_buffer.get_size() != Vector3i(BLOCK_EDGE, BLOCK_EDGE, BLOCK_EDGE)
		or origin_in_voxels.x % BLOCK_EDGE != 0
		or origin_in_voxels.y % BLOCK_EDGE != 0
		or origin_in_voxels.z % BLOCK_EDGE != 0
	):
		mutex.lock()
		bad_arguments += 1
		mutex.unlock()
	# Air is the largest value a depth stores; anything smaller was written.
	if out_buffer.get_voxel_f(0, 0, 0, VoxelBuffer.CHANNEL_SDF) < 100.0:
		mutex.lock()
		non_empty_starts += 1
		mutex.unlock()
	for y in BLOCK_EDGE:
		var sdf := float(origin_in_voxels.y + y) - GROUND_HEIGHT
		for z in BLOCK_EDGE:
			for x in BLOCK_EDGE:
				out_buffer.set_voxel_f(sdf, x, y, z, VoxelBuffer.CHANNEL_SDF)


func _get_used_channels_mask() -> int:
	return 1 << VoxelBuffer.CHANNEL_SDF


## Forget what was recorded so far.
func reset() -> void:
	mutex.lock()
	blocks = 0
	off_main = 0
	non_empty_starts = 0
	bad_arguments = 0
	lods = {}
	last_buffer = null
	mutex.unlock()
