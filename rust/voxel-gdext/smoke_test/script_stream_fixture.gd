extends VoxelStreamScript
## A stream written in GDScript, for `script_classes.tscn`: the blocks a
## terrain saves, kept in a dictionary by position.
##
## The dictionary is read and written under a mutex, because the engine calls
## the two callbacks on several threads at once. The buffer of a save is kept
## as it is handed over: a copy the stream owns from then on.

var mutex := Mutex.new()
var blocks := {}
var loads := 0
var saves := 0
## Of the loads, the calls made off the main thread.
var off_main := 0


func _load_voxel_block(out_buffer: VoxelBuffer, position_in_blocks: Vector3i, lod: int) -> int:
	mutex.lock()
	loads += 1
	if OS.get_thread_caller_id() != OS.get_main_thread_id():
		off_main += 1
	var stored: VoxelBuffer = blocks.get(position_in_blocks)
	mutex.unlock()
	if stored == null or stored.get_size() != out_buffer.get_size():
		return RESULT_BLOCK_NOT_FOUND
	out_buffer.copy_channel_from(stored, VoxelBuffer.CHANNEL_SDF)
	out_buffer.copy_channel_from(stored, VoxelBuffer.CHANNEL_TYPE)
	return RESULT_BLOCK_FOUND


func _save_voxel_block(buffer: VoxelBuffer, position_in_blocks: Vector3i, lod: int) -> void:
	mutex.lock()
	saves += 1
	blocks[position_in_blocks] = buffer
	mutex.unlock()


func _get_used_channels_mask() -> int:
	return 0b11


## The buffer kept for `position`, if the stream has one.
func kept(position: Vector3i) -> VoxelBuffer:
	mutex.lock()
	var stored: VoxelBuffer = blocks.get(position)
	mutex.unlock()
	return stored
