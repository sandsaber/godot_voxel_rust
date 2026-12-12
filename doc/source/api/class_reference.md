# Class reference

Every class the extension registers (81), with the members Godot
sees. This page is rendered from the registered API, so it cannot drift from the
code. Against upstream `44ef4bf1`: 42 classes are complete,
24 partial, 1 deferred, and 14 exist
only in this port.

Classes have the names upstream gives them. Classes of the port cannot inherit
each other: where upstream has a base class, the classes that extend it are its
siblings here and each carries its members itself, and a node registers what
upstream's gets from `GeometryInstance3D`.

`VoxelGeneratorScript` and `VoxelStreamScript` are only in a build with the cargo
feature `script-callbacks` (`cargo build -p voxel-gdext --features script-callbacks`),
which guards every call from a script; this page is rendered from such a build.

`rust/voxel-gdext/api/port_status.json` says per class what works and what does
not, and names the test that shows it. `rust/voxel-gdext/api/render_class_reference.py`
renders this page; its docstring has the commands.

## Voxels and data

### VoxelBuffer

Inherits `RefCounted`. **Partial**: some of what upstream gives it is not here yet.

A cube of voxels in up to eight channels: what a generator fills, a mesher reads and a tool edits.

**Methods**

- `clear()`
- `clear_channel(channel: int, value: int)`
- `clear_voxel_metadata()`
- `clear_voxel_metadata_in_area(min_pos: Vector3i, max_pos: Vector3i)`
- `compress_uniform_channels()`
- `copy_channel_from(other: VoxelBuffer, channel: int)`
- `copy_channel_from_area(other: VoxelBuffer, src_min: Vector3i, src_max: Vector3i, dst_min: Vector3i, channel: int)`
- `copy_voxel_metadata_in_area(src_buffer: VoxelBuffer, src_min_pos: Vector3i, src_max_pos: Vector3i, dst_min_pos: Vector3i)`
- `create(sx: int, sy: int, sz: int)`
- `create_3d_texture_from_sdf_zxy(output_format: int) -> ImageTexture3D`
- `debug_print_sdf_y_slices(scale: float) -> Array`
- `decompress_channel(channel: int)`
- `downscale_to(dst: VoxelBuffer, src_min: Vector3i, src_max: Vector3i, dst_min: Vector3i)`
- `fill(value: int, channel: int)`
- `fill_area(value: int, min: Vector3i, max: Vector3i, channel: int)`
- `fill_area_f(value: float, min: Vector3i, max: Vector3i, channel: int)`
- `fill_channel(channel: int, value: int)`
- `fill_f(value: float, channel: int)`
- `for_each_voxel_metadata(callback: Callable)`
- `for_each_voxel_metadata_in_area(callback: Callable, min_pos: Vector3i, max_pos: Vector3i)`
- `get_allocator() -> int`
- `get_block_metadata()`
- `get_channel_as_byte_array(channel_index: int) -> PackedByteArray`
- `get_channel_compression(channel: int) -> int`
- `get_channel_depth(channel: int) -> int`
- `get_size() -> Vector3i`
- `get_size_x() -> int`
- `get_size_y() -> int`
- `get_size_z() -> int`
- `get_voxel(x: int, y: int, z: int, channel: int) -> int`
- `get_voxel_f(x: int, y: int, z: int, channel: int) -> float`
- `get_voxel_metadata(pos: Vector3i)`
- `get_voxel_tool() -> VoxelToolBuffer`
- `get_voxel_v(pos: Vector3i, channel: int) -> int`
- `is_uniform(channel: int) -> bool`
- `mirror(axis: int)`
- `op_add_buffer_f(other: VoxelBuffer, channel: int)`
- `op_difference(other: VoxelBuffer, channel: int, other_channel: int)`
- `op_intersection(other: VoxelBuffer, channel: int, other_channel: int)`
- `op_max_buffer_f(other: VoxelBuffer, channel: int)`
- `op_min_buffer_f(other: VoxelBuffer, channel: int)`
- `op_mul_buffer_f(other: VoxelBuffer, channel: int)`
- `op_mul_value_f(other: float, channel: int)`
- `op_select_less_src_f_dst_i_values(src: VoxelBuffer, src_channel: int, threshold: float, value_if_less: int, value_if_more: int, dst_channel: int)`
- `op_sub_buffer_f(other: VoxelBuffer, channel: int)`
- `op_union(other: VoxelBuffer, channel: int, other_channel: int)`
- `paste(other: VoxelBuffer, min: Vector3i, channel_mask: int)`
- `remap_values(channel: int, map: PackedInt32Array)`
- `rotate_90(axis: int, turns: int)`
- `set_block_metadata(meta: Variant)`
- `set_channel_depth(channel: int, depth: int)`
- `set_channel_from_byte_array(channel_index: int, data: PackedByteArray) -> bool`
- `set_voxel(value: int, x: int, y: int, z: int, channel: int)`
- `set_voxel_f(value: float, x: int, y: int, z: int, channel: int)`
- `set_voxel_metadata(pos: Vector3i, value: Variant)`
- `set_voxel_v(value: int, pos: Vector3i, channel: int)`
- `update_3d_texture_from_sdf_zxy(existing_texture: ImageTexture3D)`

**Constants**

`ALLOCATOR_COUNT = 2`, `ALLOCATOR_DEFAULT = 0`, `ALLOCATOR_POOL = 1`, `ALL_CHANNELS_MASK = 255`, `CHANNEL_COLOR = 2`, `CHANNEL_COLOR_BIT = 4`, `CHANNEL_DATA5 = 5`, `CHANNEL_DATA5_BIT = 32`, `CHANNEL_DATA6 = 6`, `CHANNEL_DATA6_BIT = 64`, `CHANNEL_DATA7 = 7`, `CHANNEL_DATA7_BIT = 128`, `CHANNEL_INDICES = 3`, `CHANNEL_INDICES_BIT = 8`, `CHANNEL_SDF = 1`, `CHANNEL_SDF_BIT = 2`, `CHANNEL_TYPE = 0`, `CHANNEL_TYPE_BIT = 1`, `CHANNEL_WEIGHTS = 4`, `CHANNEL_WEIGHTS_BIT = 16`, `COMPRESSION_COUNT = 2`, `COMPRESSION_NONE = 0`, `COMPRESSION_UNIFORM = 1`, `DEPTH_16_BIT = 1`, `DEPTH_32_BIT = 2`, `DEPTH_64_BIT = 3`, `DEPTH_8_BIT = 0`, `DEPTH_COUNT = 4`, `MAX_CHANNELS = 8`, `MAX_SIZE = 65535`

**This port's own:** `clear_channel(channel: int, value: int)`, `fill_channel(channel: int, value: int)`, `get_size_x() -> int`, `get_size_y() -> int`, `get_size_z() -> int`, `op_difference(other: VoxelBuffer, channel: int, other_channel: int)`, `op_intersection(other: VoxelBuffer, channel: int, other_channel: int)`, `op_union(other: VoxelBuffer, channel: int, other_channel: int)`, `paste(other: VoxelBuffer, min: Vector3i, channel_mask: int)`


### VoxelFormat

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

The bit depth of each of the eight channels. `configure_buffer` and `create_buffer` give a buffer those depths.

**Methods**

- `_get_data() -> Array`
- `_set_data(data: Array)`
- `configure_buffer(buffer: VoxelBuffer)`
- `create_buffer(size: Vector3i) -> VoxelBuffer`
- `get_channel_depth(channel_index: int) -> int`
- `get_color_depth() -> int`
- `get_indices_depth() -> int`
- `get_sdf_depth() -> int`
- `get_type_depth() -> int`
- `set_channel_depth(channel_index: int, depth: int)`
- `set_color_depth(depth: int)`
- `set_indices_depth(depth: int)`
- `set_sdf_depth(depth: int)`
- `set_type_depth(depth: int)`

**Properties**

- `_data: Array` = `[1, 1, 0, 1, 1, 0, 0, 0]` *(saved, not in the inspector)*
- `color_depth: int` = 0 *(inspector only, not saved)*
- `indices_depth: int` = 1 *(inspector only, not saved)*
- `sdf_depth: int` = 1 *(inspector only, not saved)*
- `type_depth: int` = 1 *(inspector only, not saved)*

**This port's own:** `get_color_depth() -> int`, `get_indices_depth() -> int`, `get_sdf_depth() -> int`, `get_type_depth() -> int`, `set_color_depth(depth: int)`, `set_indices_depth(depth: int)`, `set_sdf_depth(depth: int)`, `set_type_depth(depth: int)`


### VoxelColorPalette

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The 256 colors the cubes mesher maps channel values to.

**Methods**

- `clear()`
- `get_color(index: int) -> Color`
- `get_colors() -> PackedColorArray`
- `get_data() -> PackedInt32Array`
- `set_color(index: int, color: Color)`
- `set_colors(colors: PackedColorArray)`
- `set_data(data: PackedInt32Array)`

**Properties**

- `colors: PackedColorArray` = PackedColorArray(0, 0, 0, 0, 1, 1, 1, 1, 0, 0... *(inspector only, not saved)*
- `data: PackedInt32Array` = PackedInt32Array(0, -1, 255, 255, 255, 255, 2... *(saved, not in the inspector)*

**Constants**

`MAX_COLORS = 256`

**This port's own:** `clear()`


### VoxelCompressedData

Inherits `RefCounted`. This port's own class, with no counterpart upstream.

A byte string and the compression it is stored with; `compress_bytes` and `decompress_bytes` convert between them.

**Methods**

- `compress_bytes(data: PackedByteArray) -> PackedByteArray`
- `decompress_bytes(data: PackedByteArray) -> PackedByteArray`
- `get_compression_mode() -> int`
- `set_compression_mode(mode: int)`


### VoxelBlockSerializer

Inherits `RefCounted`. **Complete**: it has every member upstream gives it.

Writes the voxels of a `VoxelBuffer` to bytes and reads them back, compressed or not.

**Methods**

- `create_buffer(sx: int, sy: int, sz: int)`
- `decompress_and_deserialize(data: PackedByteArray) -> bool`
- `deserialize(data: PackedByteArray) -> bool`
- `deserialize_from_byte_array(bytes: PackedByteArray, voxel_buffer: VoxelBuffer, decompress: bool)`
- `deserialize_from_stream_peer(peer: StreamPeer, voxel_buffer: VoxelBuffer, size: int, decompress: bool)`
- `get_voxel(x: int, y: int, z: int, channel: int) -> int`
- `serialize() -> PackedByteArray`
- `serialize_compressed() -> PackedByteArray`
- `serialize_to_byte_array(voxel_buffer: VoxelBuffer, compress: int) -> PackedByteArray`
- `serialize_to_stream_peer(peer: StreamPeer, voxel_buffer: VoxelBuffer, compress: int) -> int`
- `set_voxel(x: int, y: int, z: int, channel: int, value: int)`

**Constants**

`COMPRESSION_LZ4 = 1`, `COMPRESSION_NONE = 0`, `COMPRESSION_ZSTD = 2`

**This port's own:** `create_buffer(sx: int, sy: int, sz: int)`, `decompress_and_deserialize(data: PackedByteArray) -> bool`, `deserialize(data: PackedByteArray) -> bool`, `get_voxel(x: int, y: int, z: int, channel: int) -> int`, `serialize() -> PackedByteArray`, `serialize_compressed() -> PackedByteArray`, `set_voxel(x: int, y: int, z: int, channel: int, value: int)`


### VoxelRaycastResult

Inherits `RefCounted`. **Complete**: it has every member upstream gives it.

What the `raycast` of a tool answers: the voxel hit, the one before it, the distance to the surface and the normal of the face entered. Read-only.

**Methods**

- `did_hit() -> bool`
- `get_distance() -> float`
- `get_normal() -> Vector3`
- `get_position() -> Vector3i`
- `get_previous_position() -> Vector3i`

**Properties**

- `distance: float` = 0.0
- `normal: Vector3` = Vector3(0, 0, 0)
- `position: Vector3i` = Vector3i(0, 0, 0)
- `previous_position: Vector3i` = Vector3i(0, 0, 0)

**This port's own:** `did_hit() -> bool`


### VoxelBlockRaycastResult

Inherits `RefCounted`. This port's own class, with no counterpart upstream.

A raycast hit that also keeps the id of the voxel. No tool answers it yet.

**Methods**

- `did_hit() -> bool`
- `get_hit_position() -> PackedInt32Array`
- `get_hit_x() -> int`
- `get_hit_y() -> int`
- `get_hit_z() -> int`
- `get_voxel_id() -> int`
- `set_hit_x(hit_x: int)`
- `set_hit_y(hit_y: int)`
- `set_hit_z(hit_z: int)`
- `set_voxel_id(voxel_id: int)`

**Properties**

- `hit_x: int` = 0
- `hit_y: int` = 0
- `hit_z: int` = 0
- `voxel_id: int` = 0


### VoxelDataBlockEnterInfo

Inherits `RefCounted`. **Partial**: some of what upstream gives it is not here yet.

What `_on_data_block_entered` gives: the position and level of the block, whether its voxels were edited, the voxels, and the peer of the viewer that asked.

**Methods**

- `are_voxels_edited() -> bool`
- `get_block_x() -> int`
- `get_block_y() -> int`
- `get_block_z() -> int`
- `get_lod() -> int`
- `get_lod_index() -> int`
- `get_lod_level() -> int`
- `get_network_peer_id() -> int`
- `get_original_position() -> bool`
- `get_position() -> Vector3i`
- `get_voxels() -> VoxelBuffer`
- `is_at_origin() -> bool`
- `set_block_x(block_x: int)`
- `set_block_y(block_y: int)`
- `set_block_z(block_z: int)`
- `set_lod(lod: int)`
- `set_original_position(original_position: bool)`

**Properties**

- `block_x: int` = 0
- `block_y: int` = 0
- `block_z: int` = 0
- `lod: int` = 0
- `original_position: bool` = false

**This port's own:** `get_block_x() -> int`, `get_block_y() -> int`, `get_block_z() -> int`, `get_lod() -> int`, `get_lod_level() -> int`, `get_original_position() -> bool`, `is_at_origin() -> bool`, `set_block_x(block_x: int)`, `set_block_y(block_y: int)`, `set_block_z(block_z: int)`, `set_lod(lod: int)`, `set_original_position(original_position: bool)`, `block_x`, `block_y`, `block_z`, `lod`, `original_position`


### VoxelSaveCompletionTracker

Inherits `RefCounted`. **Partial**: some of what upstream gives it is not here yet.

Tells when the modified blocks a save is writing are all written.

**Methods**

- `get_is_done() -> bool`
- `get_pending_count() -> int`
- `get_remaining_tasks() -> int`
- `get_total_tasks() -> int`
- `is_aborted() -> bool`
- `is_complete() -> bool`
- `mark_done()`
- `mark_pending()`

**This port's own:** `get_is_done() -> bool`, `get_pending_count() -> int`, `mark_done()`, `mark_pending()`


### VoxelTaskIndicator

Inherits `RefCounted`. This port's own class, with no counterpart upstream.

Counts the tasks in flight; `is_busy()` is true while there are any.

**Methods**

- `add_task()`
- `get_task_count() -> int`
- `is_busy() -> bool`
- `remove_task()`
- `set_task_count(task_count: int)`

**Properties**

- `task_count: int` = 0


## Terrains

### VoxelTerrain

Inherits `Node3D`. **Partial**: some of what upstream gives it is not here yet.

A terrain of one level of detail. It loads, generates, meshes and unloads the blocks around each viewer, and an edit remeshes the blocks it touches.

**Methods**

- `_on_area_edited(area_origin: Vector3i, area_size: Vector3i)`
- `_on_data_block_entered(info: VoxelDataBlockEnterInfo)`
- `convert_to_nodes(flags: int) -> Node3D`
- `data_block_to_voxel(block_pos: Vector3i) -> Vector3i`
- `debug_get_draw_flag(flag_index: int) -> bool`
- `debug_get_draw_shadow_occluders() -> bool`
- `debug_is_draw_enabled() -> bool`
- `debug_set_draw_enabled(enabled: bool)`
- `debug_set_draw_flag(flag_index: int, enabled: bool)`
- `debug_set_draw_shadow_occluders(enabled: bool)`
- `flush_pending_saves() -> bool`
- `get_area_edit_notification_enabled() -> bool`
- `get_block_enter_notification_enabled() -> bool`
- `get_bounds() -> AABB`
- `get_cast_shadow() -> int`
- `get_collision_layer() -> int`
- `get_collision_margin() -> float`
- `get_collision_mask() -> int`
- `get_data_block_size() -> int`
- `get_debug_draw_enabled() -> bool`
- `get_debug_draw_shadow_occluders() -> bool`
- `get_debug_draw_visual_and_collision_blocks() -> bool`
- `get_debug_draw_volume_bounds() -> bool`
- `get_debug_draw_voxel_metadata() -> bool`
- `get_format() -> Resource`
- `get_generate_collision() -> bool`
- `get_generate_collisions() -> bool`
- `get_generator() -> Resource`
- `get_generator_use_gpu() -> bool`
- `get_gi_mode() -> int`
- `get_lod_count() -> int`
- `get_material_override() -> Material`
- `get_max_view_distance() -> int`
- `get_mesh_block_count() -> int`
- `get_mesh_block_locations() -> PackedInt32Array`
- `get_mesh_block_size() -> int`
- `get_mesh_revision() -> int`
- `get_mesher() -> Resource`
- `get_render_layers_mask() -> int`
- `get_statistics() -> Dictionary`
- `get_stream() -> Resource`
- `get_version() -> String`
- `get_viewer_network_peer_ids_in_area(area_origin: Vector3i, area_size: Vector3i) -> PackedInt32Array`
- `get_voxel_sdf(world_x: int, world_y: int, world_z: int) -> float`
- `get_voxel_tool() -> VoxelToolTerrain`
- `has_data_block(block_position: Vector3i) -> bool`
- `is_area_edit_notification_enabled() -> bool`
- `is_area_meshed(area_in_voxels: AABB) -> bool`
- `is_automatic_loading_enabled() -> bool`
- `is_block_enter_notification_enabled() -> bool`
- `raycast(origin_x: float, origin_y: float, origin_z: float, dir_x: float, dir_y: float, dir_z: float, max_distance: float) -> PackedFloat32Array`
- `save_block(position: Vector3i)`
- `save_modified_blocks() -> VoxelSaveCompletionTracker`
- `set_area_edit_notification_enabled(enabled: bool)`
- `set_automatic_loading_enabled(enabled: bool)`
- `set_block_enter_notification_enabled(enabled: bool)`
- `set_bounds(bounds: AABB)`
- `set_cast_shadow(mode: int)`
- `set_collision_layer(layer: int)`
- `set_collision_margin(margin: float)`
- `set_collision_mask(mask: int)`
- `set_debug_draw_enabled(enabled: bool)`
- `set_debug_draw_shadow_occluders(enabled: bool)`
- `set_debug_draw_visual_and_collision_blocks(enabled: bool)`
- `set_debug_draw_volume_bounds(enabled: bool)`
- `set_debug_draw_voxel_metadata(enabled: bool)`
- `set_format(value: Resource)`
- `set_generate_collision(enabled: bool)`
- `set_generate_collisions(enabled: bool)`
- `set_generator(value: Resource)`
- `set_generator_use_gpu(enabled: bool)`
- `set_gi_mode(mode: int)`
- `set_lod_count(count: int)`
- `set_material_override(value: Material)`
- `set_max_view_distance(distance: int)`
- `set_mesh_block_size(size: int)`
- `set_mesher(value: Resource)`
- `set_render_layers_mask(mask: int)`
- `set_stream(value: Resource)`
- `set_voxel_sdf(world_x: int, world_y: int, world_z: int, value: float) -> bool`
- `try_set_block_data(position: Vector3i, voxels: VoxelBuffer) -> bool`
- `voxel_to_data_block(voxel_pos: Vector3) -> Vector3i`

**Properties**

- `area_edit_notification_enabled: bool` = false
- `automatic_loading_enabled: bool` = true
- `block_enter_notification_enabled: bool` = false
- `bounds: AABB` = AABB(-536870900, -536870900, -536870900, 1073...
- `cast_shadow: int` = 1
- `collision_layer: int` = 1
- `collision_margin: float` = 0.04
- `collision_mask: int` = 1
- `debug_draw_enabled: bool` = false *(inspector only, not saved)*
- `debug_draw_shadow_occluders: bool` = false *(inspector only, not saved)*
- `debug_draw_visual_and_collision_blocks: bool` = false *(inspector only, not saved)*
- `debug_draw_volume_bounds: bool` = false *(inspector only, not saved)*
- `debug_draw_voxel_metadata: bool` = false *(inspector only, not saved)*
- `format: Resource` = null
- `generate_collisions: bool` = true
- `generator: Resource` = null
- `gi_mode: int` = 0
- `material_override: Material` = null
- `max_view_distance: int` = 128
- `mesh_block_size: int` = 16
- `mesher: Resource` = null
- `render_layers_mask: int` = 1
- `stream: Resource` = null
- `use_gpu_generation: bool` = false

**Signals**

- `block_loaded(position: Vector3i)`
- `block_unloaded(position: Vector3i)`
- `mesh_block_entered(position: Vector3i)`
- `mesh_block_exited(position: Vector3i)`

**Constants**

`DEBUG_DRAW_FLAGS_COUNT = 3`, `DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS = 1`, `DEBUG_DRAW_VOLUME_BOUNDS = 0`, `DEBUG_DRAW_VOXEL_METADATA = 2`, `NODE_CONVERSION_INCLUDE_INSTANCER = 1`, `NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS = 2`, `NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES = 4`

**This port's own:** `flush_pending_saves() -> bool`, `get_area_edit_notification_enabled() -> bool`, `get_block_enter_notification_enabled() -> bool`, `get_debug_draw_enabled() -> bool`, `get_debug_draw_shadow_occluders() -> bool`, `get_debug_draw_visual_and_collision_blocks() -> bool`, `get_debug_draw_volume_bounds() -> bool`, `get_debug_draw_voxel_metadata() -> bool`, `get_generate_collision() -> bool`, `get_lod_count() -> int`, `get_mesh_block_count() -> int`, `get_mesh_block_locations() -> PackedInt32Array`, `get_mesh_revision() -> int`, `get_version() -> String`, `get_voxel_sdf(world_x: int, world_y: int, world_z: int) -> float`, `raycast(origin_x: float, origin_y: float, origin_z: float, dir_x: float, dir_y: float, dir_z: float, max_distance: float) -> PackedFloat32Array`, `set_debug_draw_enabled(enabled: bool)`, `set_debug_draw_shadow_occluders(enabled: bool)`, `set_debug_draw_visual_and_collision_blocks(enabled: bool)`, `set_debug_draw_volume_bounds(enabled: bool)`, `set_debug_draw_voxel_metadata(enabled: bool)`, `set_generate_collision(enabled: bool)`, `set_lod_count(count: int)`, `set_voxel_sdf(world_x: int, world_y: int, world_z: int, value: float) -> bool`


### VoxelLodTerrain

Inherits `Node3D`. **Partial**: some of what upstream gives it is not here yet.

A terrain of several levels of detail, split and joined as viewers move.

**Methods**

- `convert_to_nodes(flags: int) -> Node3D`
- `debug_dump_as_scene(path: String, include_instancer: bool) -> int`
- `debug_get_data_block_count() -> int`
- `debug_get_data_block_info(block_pos: Vector3, lod: int) -> Dictionary`
- `debug_get_draw_flag(flag_index: int) -> bool`
- `debug_get_draw_shadow_occluders() -> bool`
- `debug_get_mesh_block_count() -> int`
- `debug_get_mesh_block_info(block_pos: Vector3, lod: int) -> Dictionary`
- `debug_get_octrees_detailed() -> Array`
- `debug_is_draw_enabled() -> bool`
- `debug_print_sdf_top_down(center: Vector3i, extents: Vector3i) -> Array`
- `debug_raycast_mesh_block(origin: Vector3, dir: Vector3) -> Array`
- `debug_set_draw_enabled(enabled: bool)`
- `debug_set_draw_flag(flag_index: int, enabled: bool)`
- `debug_set_draw_shadow_occluders(enabled: bool)`
- `flush_pending_saves() -> bool`
- `get_cache_generated_blocks() -> bool`
- `get_cast_shadow() -> int`
- `get_collision_layer() -> int`
- `get_collision_lod_count() -> int`
- `get_collision_margin() -> float`
- `get_collision_mask() -> int`
- `get_collision_update_delay() -> int`
- `get_data_block_region_extent() -> int`
- `get_data_block_size() -> int`
- `get_debug_draw_active_mesh_blocks() -> bool`
- `get_debug_draw_active_visual_and_collision_blocks() -> bool`
- `get_debug_draw_edit_boxes() -> bool`
- `get_debug_draw_edited_blocks() -> bool`
- `get_debug_draw_loaded_visual_and_collision_blocks() -> bool`
- `get_debug_draw_mesh_updates() -> bool`
- `get_debug_draw_modifier_bounds() -> bool`
- `get_debug_draw_octree_bounds() -> bool`
- `get_debug_draw_octree_nodes() -> bool`
- `get_debug_draw_viewer_clipboxes() -> bool`
- `get_debug_draw_volume_bounds() -> bool`
- `get_debug_draw_voxel_metadata() -> bool`
- `get_format() -> Resource`
- `get_generate_collision() -> bool`
- `get_generate_collisions() -> bool`
- `get_generator() -> Resource`
- `get_generator_use_gpu() -> bool`
- `get_gi_mode() -> int`
- `get_lod_count() -> int`
- `get_lod_distance() -> float`
- `get_lod_fade_duration() -> float`
- `get_material() -> Material`
- `get_material_override()`
- `get_mesh_block_count() -> int`
- `get_mesh_block_locations() -> PackedInt32Array`
- `get_mesh_block_size() -> int`
- `get_mesh_revision() -> int`
- `get_mesher() -> Resource`
- `get_normalmap_begin_lod_index() -> int`
- `get_normalmap_generator_override() -> Resource`
- `get_normalmap_generator_override_begin_lod_index() -> int`
- `get_normalmap_max_deviation_degrees() -> int`
- `get_normalmap_tile_resolution_max() -> int`
- `get_normalmap_tile_resolution_min() -> int`
- `get_normalmap_use_gpu() -> bool`
- `get_octahedral_normal_encoding() -> bool`
- `get_octree_node_count() -> int`
- `get_process_callback() -> int`
- `get_render_layers_mask() -> int`
- `get_secondary_lod_distance() -> float`
- `get_statistics() -> Dictionary`
- `get_stream() -> Resource`
- `get_streaming_system() -> int`
- `get_version() -> String`
- `get_view_distance() -> int`
- `get_voxel_bounds() -> AABB`
- `get_voxel_tool() -> VoxelToolLodTerrain`
- `is_area_meshed(area_in_voxels: AABB, lod_index: int) -> bool`
- `is_full_load_mode_enabled() -> bool`
- `is_normalmap_enabled() -> bool`
- `is_threaded_update_enabled() -> bool`
- `save_modified_blocks() -> VoxelSaveCompletionTracker`
- `set_cache_generated_blocks(enabled: bool)`
- `set_cast_shadow(mode: int)`
- `set_collision_layer(layer: int)`
- `set_collision_lod_count(count: int)`
- `set_collision_margin(margin: float)`
- `set_collision_mask(mask: int)`
- `set_collision_update_delay(delay: int)`
- `set_debug_draw_active_mesh_blocks(enabled: bool)`
- `set_debug_draw_active_visual_and_collision_blocks(enabled: bool)`
- `set_debug_draw_edit_boxes(enabled: bool)`
- `set_debug_draw_edited_blocks(enabled: bool)`
- `set_debug_draw_loaded_visual_and_collision_blocks(enabled: bool)`
- `set_debug_draw_mesh_updates(enabled: bool)`
- `set_debug_draw_modifier_bounds(enabled: bool)`
- `set_debug_draw_octree_bounds(enabled: bool)`
- `set_debug_draw_octree_nodes(enabled: bool)`
- `set_debug_draw_viewer_clipboxes(enabled: bool)`
- `set_debug_draw_volume_bounds(enabled: bool)`
- `set_debug_draw_voxel_metadata(enabled: bool)`
- `set_format(value: Resource)`
- `set_full_load_mode_enabled(enabled: bool)`
- `set_generate_collision(enabled: bool)`
- `set_generate_collisions(enabled: bool)`
- `set_generator(value: Resource)`
- `set_generator_use_gpu(enabled: bool)`
- `set_gi_mode(mode: int)`
- `set_lod_count(count: int)`
- `set_lod_distance(distance: float)`
- `set_lod_fade_duration(duration: float)`
- `set_material(value: Material)`
- `set_material_override(value: Material)`
- `set_mesh_block_size(size: int)`
- `set_mesher(value: Resource)`
- `set_normalmap_begin_lod_index(index: int)`
- `set_normalmap_enabled(enabled: bool)`
- `set_normalmap_generator_override(generator_override: Resource)`
- `set_normalmap_generator_override_begin_lod_index(lod_index: int)`
- `set_normalmap_max_deviation_degrees(degrees: int)`
- `set_normalmap_tile_resolution_max(resolution: int)`
- `set_normalmap_tile_resolution_min(resolution: int)`
- `set_normalmap_use_gpu(enabled: bool)`
- `set_octahedral_normal_encoding(enabled: bool)`
- `set_process_callback(mode: int)`
- `set_render_layers_mask(mask: int)`
- `set_secondary_lod_distance(distance: float)`
- `set_stream(value: Resource)`
- `set_streaming_system(system: int)`
- `set_threaded_update_enabled(enabled: bool)`
- `set_view_distance(distance: int)`
- `set_voxel_bounds(bounds: AABB)`
- `voxel_to_data_block_position(voxel_position: Vector3, lod_index: int) -> Vector3i`
- `voxel_to_mesh_block_position(voxel_position: Vector3, lod_index: int) -> Vector3i`

**Properties**

- `cache_generated_blocks: bool` = false
- `cast_shadow: int` = 1
- `collision_layer: int` = 1
- `collision_lod_count: int` = 0
- `collision_margin: float` = 0.04
- `collision_mask: int` = 1
- `collision_update_delay: int` = 0
- `debug_draw_active_mesh_blocks: bool` = false *(inspector only, not saved)*
- `debug_draw_active_visual_and_collision_blocks: bool` = false *(inspector only, not saved)*
- `debug_draw_edit_boxes: bool` = false *(inspector only, not saved)*
- `debug_draw_edited_blocks: bool` = false *(inspector only, not saved)*
- `debug_draw_enabled: bool` = false *(inspector only, not saved)*
- `debug_draw_loaded_visual_and_collision_blocks: bool` = false *(inspector only, not saved)*
- `debug_draw_mesh_updates: bool` = false *(inspector only, not saved)*
- `debug_draw_modifier_bounds: bool` = false *(inspector only, not saved)*
- `debug_draw_octree_bounds: bool` = false *(inspector only, not saved)*
- `debug_draw_octree_nodes: bool` = false *(inspector only, not saved)*
- `debug_draw_shadow_occluders: bool` = false *(inspector only, not saved)*
- `debug_draw_viewer_clipboxes: bool` = false *(inspector only, not saved)*
- `debug_draw_volume_bounds: bool` = false *(inspector only, not saved)*
- `debug_draw_voxel_metadata: bool` = false *(inspector only, not saved)*
- `format: Resource` = null
- `full_load_mode_enabled: bool` = false
- `generate_collisions: bool` = true
- `generator: Resource` = null
- `gi_mode: int` = 0
- `lod_count: int` = 4
- `lod_distance: float` = 48.0
- `lod_fade_duration: float` = 0.0
- `material: Material` = null
- `mesh_block_size: int` = 16
- `mesher: Resource` = null
- `normalmap_begin_lod_index: int` = 2
- `normalmap_enabled: bool` = false
- `normalmap_max_deviation_degrees: int` = 60
- `normalmap_octahedral_encoding_enabled: bool` = false
- `normalmap_tile_resolution_max: int` = 8
- `normalmap_tile_resolution_min: int` = 4
- `normalmap_use_gpu: bool` = false
- `render_layers_mask: int` = 1
- `secondary_lod_distance: float` = 48.0
- `stream: Resource` = null
- `streaming_system: int` = 1
- `threaded_update_enabled: bool` = false
- `use_gpu_generation: bool` = false
- `view_distance: int` = 512
- `voxel_bounds: AABB` = AABB(-536870900, -536870900, -536870900, 1073...

**Signals**

- `block_loaded(position: Vector3i)`
- `block_unloaded(position: Vector3i)`
- `mesh_block_entered(position: Vector3i)`
- `mesh_block_exited(position: Vector3i)`

**Constants**

`DEBUG_DRAW_ACTIVE_MESH_BLOCKS = 7`, `DEBUG_DRAW_ACTIVE_VISUAL_AND_COLLISION_BLOCKS = 10`, `DEBUG_DRAW_EDITED_BLOCKS = 5`, `DEBUG_DRAW_EDIT_BOXES = 3`, `DEBUG_DRAW_FLAGS_COUNT = 12`, `DEBUG_DRAW_LOADED_VISUAL_AND_COLLISION_BLOCKS = 9`, `DEBUG_DRAW_MESH_UPDATES = 2`, `DEBUG_DRAW_MODIFIER_BOUNDS = 6`, `DEBUG_DRAW_OCTREE_BOUNDS = 1`, `DEBUG_DRAW_OCTREE_NODES = 0`, `DEBUG_DRAW_VIEWER_CLIPBOXES = 8`, `DEBUG_DRAW_VOLUME_BOUNDS = 4`, `DEBUG_DRAW_VOXEL_METADATA = 11`, `NODE_CONVERSION_INCLUDE_INSTANCER = 1`, `NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS = 2`, `NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES = 4`, `PROCESS_CALLBACK_DISABLED = 2`, `PROCESS_CALLBACK_IDLE = 0`, `PROCESS_CALLBACK_PHYSICS = 1`, `STREAMING_SYSTEM_CLIPBOX = 1`, `STREAMING_SYSTEM_LEGACY_OCTREE = 0`

**This port's own:** `flush_pending_saves() -> bool`, `get_debug_draw_active_mesh_blocks() -> bool`, `get_debug_draw_active_visual_and_collision_blocks() -> bool`, `get_debug_draw_edit_boxes() -> bool`, `get_debug_draw_edited_blocks() -> bool`, `get_debug_draw_loaded_visual_and_collision_blocks() -> bool`, `get_debug_draw_mesh_updates() -> bool`, `get_debug_draw_modifier_bounds() -> bool`, `get_debug_draw_octree_bounds() -> bool`, `get_debug_draw_octree_nodes() -> bool`, `get_debug_draw_viewer_clipboxes() -> bool`, `get_debug_draw_volume_bounds() -> bool`, `get_debug_draw_voxel_metadata() -> bool`, `get_generate_collision() -> bool`, `get_material_override()`, `get_mesh_block_count() -> int`, `get_mesh_block_locations() -> PackedInt32Array`, `get_mesh_revision() -> int`, `get_octree_node_count() -> int`, `get_version() -> String`, `set_debug_draw_active_mesh_blocks(enabled: bool)`, `set_debug_draw_active_visual_and_collision_blocks(enabled: bool)`, `set_debug_draw_edit_boxes(enabled: bool)`, `set_debug_draw_edited_blocks(enabled: bool)`, `set_debug_draw_loaded_visual_and_collision_blocks(enabled: bool)`, `set_debug_draw_mesh_updates(enabled: bool)`, `set_debug_draw_modifier_bounds(enabled: bool)`, `set_debug_draw_octree_bounds(enabled: bool)`, `set_debug_draw_octree_nodes(enabled: bool)`, `set_debug_draw_viewer_clipboxes(enabled: bool)`, `set_debug_draw_volume_bounds(enabled: bool)`, `set_debug_draw_voxel_metadata(enabled: bool)`, `set_generate_collision(enabled: bool)`, `set_material_override(value: Material)`, `block_loaded(...)`, `block_unloaded(...)`, `mesh_block_entered(...)`, `mesh_block_exited(...)`, `DEBUG_DRAW_VOXEL_METADATA`


### VoxelViewer

Inherits `Node3D`. **Complete**: it has every member upstream gives it.

What a terrain loads around: its distances set the box, and it says whether it wants meshes and colliders there. A viewer that asks for neither only keeps the data of its box loaded, as a server wants around each of its players.

**Methods**

- `get_network_peer_id() -> int`
- `get_view_distance() -> int`
- `get_view_distance_vertical_ratio() -> float`
- `is_enabled_in_editor() -> bool`
- `is_requiring_collisions() -> bool`
- `is_requiring_data_block_notifications() -> bool`
- `is_requiring_visuals() -> bool`
- `set_enabled_in_editor(enabled: bool)`
- `set_network_peer_id(id: int)`
- `set_requires_collisions(enabled: bool)`
- `set_requires_data_block_notifications(enabled: bool)`
- `set_requires_visuals(enabled: bool)`
- `set_view_distance(distance: int)`
- `set_view_distance_vertical_ratio(ratio: float)`

**Properties**

- `enabled_in_editor: bool` = false
- `network_peer_id: int` = 0
- `requires_collisions: bool` = true
- `requires_data_block_notifications: bool` = false
- `requires_visuals: bool` = true
- `view_distance: int` = 128
- `view_distance_vertical_ratio: float` = 1.0

**This port's own:** `network_peer_id`


### VoxelNode

Inherits `Node3D`. **Partial**: some of what upstream gives it is not here yet.

The base upstream gives its terrain nodes. The terrains are its siblings here and carry its members themselves; on a `VoxelNode` of its own they are kept but do nothing.

**Methods**

- `convert_to_nodes(flags: int) -> Node3D`
- `get_auto_load() -> bool`
- `get_format() -> VoxelFormat`
- `get_generator() -> Resource`
- `get_gi_mode() -> int`
- `get_max_view_distance() -> int`
- `get_mesher() -> Resource`
- `get_render_layers_mask() -> int`
- `get_shadow_casting() -> int`
- `get_stream() -> Resource`
- `get_view_distance_blocks() -> int`
- `get_voxel_tool() -> VoxelTool`
- `is_streaming() -> bool`
- `save_modified_blocks() -> VoxelSaveCompletionTracker`
- `set_auto_load(auto_load: bool)`
- `set_format(format: VoxelFormat)`
- `set_generator(generator: Resource)`
- `set_gi_mode(mode: int)`
- `set_max_view_distance(max_view_distance: int)`
- `set_mesher(mesher: Resource)`
- `set_render_layers_mask(mask: int)`
- `set_shadow_casting(mode: int)`
- `set_stream(stream: Resource)`

**Properties**

- `auto_load: bool` = true
- `cast_shadow: int` = 1
- `format: VoxelFormat` = null
- `generator: Resource` = null
- `gi_mode: int` = 0
- `max_view_distance: int` = 192
- `mesher: Resource` = null
- `render_layers_mask: int` = 1
- `stream: Resource` = null

**Constants**

`NODE_CONVERSION_INCLUDE_INSTANCER = 1`, `NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS = 2`, `NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES = 4`

**This port's own:** `get_auto_load() -> bool`, `get_max_view_distance() -> int`, `get_view_distance_blocks() -> int`, `is_streaming() -> bool`, `set_auto_load(auto_load: bool)`, `set_max_view_distance(max_view_distance: int)`, `auto_load`, `max_view_distance`


### VoxelEngine

Inherits `Object`. **Partial**: some of what upstream gives it is not here yet.

The foundation under the terrains: the threads tasks run on, with their count, stats and pending work, and the version of the module. A plain `Object`.

**Methods**

- `get_pending_count() -> int`
- `get_stats() -> Dictionary`
- `get_thread_count() -> int`
- `get_threaded_graphics_resource_building_enabled() -> bool`
- `get_version_edition() -> String`
- `get_version_git_hash() -> String`
- `get_version_major() -> int`
- `get_version_minor() -> int`
- `get_version_patch() -> int`
- `get_version_status() -> String`
- `get_version_v() -> Vector3i`
- `process() -> int`
- `run_tests(options: Dictionary)`
- `set_thread_count(count: int)`
- `start()`
- `stop()`
- `wait_for_all()`

**Constants**

`VOXEL_VERSION_MAJOR = 1`, `VOXEL_VERSION_MINOR = 2`, `VOXEL_VERSION_PATCH = 0`

**This port's own:** `get_pending_count() -> int`, `process() -> int`, `start()`, `stop()`, `wait_for_all()`, `VOXEL_VERSION_MAJOR`, `VOXEL_VERSION_MINOR`, `VOXEL_VERSION_PATCH`


### VoxelTerrainReplicator

Inherits `Node`. This port's own class, with no counterpart upstream.

Carries the edited blocks of a server's terrain to the terrains of its players, as byte frames over a transport a script provides. A server says where each peer watches and polls for its frames; a client takes them.

**Methods**

- `get_role() -> int`
- `poll_outbound(peer_id: int) -> Array`
- `receive_frame(frame: PackedByteArray) -> bool`
- `remove_peer(peer_id: int)`
- `reset_client()`
- `set_peer_area(peer_id: int, center: Vector3, radius_blocks: int)`
- `set_role(role: int)`

**Properties**

- `role: int` = 0

**Constants**

`ROLE_CLIENT = 1`, `ROLE_SERVER = 0`


## Generators

### VoxelGenerator

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The base of the generators: `generate_block` on it does nothing.

**Methods**

- `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`
- `get_category() -> String`

**This port's own:** `get_category() -> String`


### VoxelGeneratorFlat

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A flat ground: every voxel below `height` is solid.

**Methods**

- `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`
- `get_channel() -> int`
- `get_height() -> float`
- `get_height_int() -> int`
- `get_voxel_type() -> int`
- `set_channel(value: int)`
- `set_height(value: float)`
- `set_height_int(value: int)`
- `set_voxel_type(value: int)`

**Properties**

- `channel: int` = 1
- `height: float` = 0.0
- `height_int: int` = 0
- `voxel_type: int` = 1

**This port's own:** `get_height_int() -> int`, `set_height_int(value: int)`, `height_int`


### VoxelGeneratorWaves

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A ground of waves, by `pattern_size` and `pattern_offset`.

**Methods**

- `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`
- `get_amplitude() -> float`
- `get_channel() -> int`
- `get_frequency() -> float`
- `get_height_range() -> float`
- `get_height_start() -> float`
- `get_iso_scale() -> float`
- `get_offset() -> Vector2i`
- `get_pattern_offset() -> Vector2`
- `get_pattern_size() -> Vector2`
- `get_period() -> float`
- `set_amplitude(value: float)`
- `set_channel(value: int)`
- `set_frequency(value: float)`
- `set_height_range(value: float)`
- `set_height_start(value: float)`
- `set_iso_scale(value: float)`
- `set_offset(value: Vector2i)`
- `set_pattern_offset(value: Vector2)`
- `set_pattern_size(value: Vector2)`
- `set_period(value: float)`

**Properties**

- `amplitude: float` = 30.0
- `channel: int` = 1
- `frequency: float` = 0.02
- `height_range: float` = 30.0
- `height_start: float` = -50.0
- `iso_scale: float` = 1.0
- `offset: Vector2i` = Vector2i(0, 0)
- `pattern_offset: Vector2` = Vector2(0, 0)
- `pattern_size: Vector2` = Vector2(30, 30)
- `period: float` = 30.0

**This port's own:** `get_amplitude() -> float`, `get_frequency() -> float`, `get_period() -> float`, `set_amplitude(value: float)`, `set_frequency(value: float)`, `set_period(value: float)`, `amplitude`, `frequency`, `period`


### VoxelGeneratorNoise2D

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A heightmap terrain from a 2D noise, shaped by a curve.

**Methods**

- `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`
- `get_channel() -> int`
- `get_curve() -> Resource`
- `get_height_range() -> float`
- `get_height_start() -> float`
- `get_iso_scale() -> float`
- `get_noise() -> Resource`
- `get_offset() -> Vector2i`
- `set_channel(value: int)`
- `set_curve(value: Resource)`
- `set_height_range(value: float)`
- `set_height_start(value: float)`
- `set_iso_scale(value: float)`
- `set_noise(value: Resource)`
- `set_offset(value: Vector2i)`

**Properties**

- `channel: int` = 1
- `curve: Resource` = null
- `height_range: float` = 200.0
- `height_start: float` = -50.0
- `iso_scale: float` = 1.0
- `noise: Resource` = null
- `offset: Vector2i` = Vector2i(0, 0)


### VoxelGeneratorNoise

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A terrain from a 3D noise: `height_start` and `height_range` pick an isosurface of it.

**Methods**

- `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`
- `get_channel() -> int`
- `get_frequency() -> float`
- `get_height_range() -> float`
- `get_height_start() -> float`
- `get_noise() -> Resource`
- `get_seed() -> int`
- `set_channel(value: int)`
- `set_frequency(value: float)`
- `set_height_range(value: float)`
- `set_height_start(value: float)`
- `set_noise(value: Resource)`
- `set_seed(seed: int)`

**Properties**

- `channel: int` = 1
- `frequency: float` = 0.05
- `height_range: float` = 200.0
- `height_start: float` = -100.0
- `noise: Resource` = null
- `seed: int` = 0

**This port's own:** `get_frequency() -> float`, `get_seed() -> int`, `set_frequency(value: float)`, `set_seed(seed: int)`, `frequency`, `seed`


### VoxelGeneratorImage

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A terrain whose heights are the red channel of an image.

**Methods**

- `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`
- `get_channel() -> int`
- `get_height_range() -> float`
- `get_height_start() -> float`
- `get_image() -> Image`
- `get_iso_scale() -> float`
- `get_offset() -> Vector2i`
- `get_repeat() -> bool`
- `has_image() -> bool`
- `is_blur_enabled() -> bool`
- `set_blur_enabled(value: bool)`
- `set_channel(channel: int)`
- `set_height_range(height_range: float)`
- `set_height_start(height_start: float)`
- `set_heights(data: PackedByteArray, width: int, height: int) -> bool`
- `set_image(image: Image)`
- `set_image_checked(image: Image) -> bool`
- `set_iso_scale(value: float)`
- `set_offset(offset: Vector2i)`
- `set_repeat(repeat: bool)`

**Properties**

- `blur_enabled: bool` = false
- `channel: int` = 1
- `height_range: float` = 200.0
- `height_start: float` = -50.0
- `image: Image` = null
- `iso_scale: float` = 1.0
- `offset: Vector2i` = Vector2i(0, 0)
- `repeat: bool` = true

**This port's own:** `get_repeat() -> bool`, `has_image() -> bool`, `set_heights(data: PackedByteArray, width: int, height: int) -> bool`, `set_image_checked(image: Image) -> bool`, `set_repeat(repeat: bool)`, `repeat`


### VoxelGeneratorHeightmap

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A terrain from a heightmap a script provides.

**Methods**

- `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`
- `get_channel() -> int`
- `get_frequency() -> float`
- `get_height_range() -> float`
- `get_height_start() -> float`
- `get_iso_scale() -> float`
- `get_offset() -> Vector2i`
- `get_seed() -> int`
- `sample_height(x: float, z: float) -> float`
- `set_channel(value: int)`
- `set_frequency(value: float)`
- `set_height_range(value: float)`
- `set_height_start(value: float)`
- `set_iso_scale(value: float)`
- `set_offset(value: Vector2i)`
- `set_seed(seed: int)`

**Properties**

- `channel: int` = 1
- `frequency: float` = 0.02
- `height_range: float` = 30.0
- `height_start: float` = -50.0
- `iso_scale: float` = 1.0
- `offset: Vector2i` = Vector2i(0, 0)
- `seed: int` = 0

**This port's own:** `get_frequency() -> float`, `get_seed() -> int`, `sample_height(x: float, z: float) -> float`, `set_frequency(value: float)`, `set_seed(seed: int)`, `frequency`, `seed`


### VoxelGeneratorGraph

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

A terrain from a graph of nodes: the main function `get_main_function` hands out, built node by node, or with the port's first model of a graph (`add_node`, `get_graph_json`).

**Methods**

- `_get_graph_data() -> Dictionary`
- `_set_graph_data(data: Dictionary)`
- `add_expression_node(expression: String, x: int, y: int, z: int) -> int`
- `add_image2d_node(width: int, height: int, fill: float, x: int, y: int) -> int`
- `add_node(kind: String, a: int, b: int, c: int, d: int, value: float) -> int`
- `bake_sphere_bumpmap(im: Image, ref_radius: float, sdf_min: float, sdf_max: float)`
- `bake_sphere_normalmap(im: Image, ref_radius: float, strength: float)`
- `clear()`
- `clear_graph()`
- `compile() -> Dictionary`
- `compile_and_sample(x: float, y: float, z: float) -> float`
- `compile_graph() -> bool`
- `debug_analyze_range(min_pos: Vector3, max_pos: Vector3) -> Vector2`
- `debug_load_waves_preset()`
- `debug_measure_microseconds_per_voxel(use_singular_queries: bool) -> float`
- `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`
- `generate_image_from_sdf(im: Image, transform: Transform3D, size: Vector2)`
- `get_graph_json() -> String`
- `get_graph_node_count() -> int`
- `get_main_function() -> VoxelGraphFunction`
- `get_node_count() -> int`
- `get_sdf_clip_threshold() -> float`
- `get_subdivision_size() -> int`
- `get_texture_mode() -> int`
- `is_debug_clipped_blocks() -> bool`
- `is_using_optimized_execution_map() -> bool`
- `is_using_subdivision() -> bool`
- `is_using_xz_caching() -> bool`
- `raycast_sdf_approx(ray_origin: Vector3, ray_end: Vector3, stride: float) -> float`
- `sample_sphere_sdf(cx: float, cy: float, cz: float, r: float, px: float, py: float, pz: float) -> float`
- `set_debug_clipped_blocks(enabled: bool)`
- `set_graph_json(json: String)`
- `set_sdf_clip_threshold(threshold: float)`
- `set_subdivision_size(size: int)`
- `set_texture_mode(mode: int)`
- `set_use_optimized_execution_map(enabled: bool)`
- `set_use_subdivision(enabled: bool)`
- `set_use_xz_caching(enabled: bool)`

**Properties**

- `debug_block_clipping: bool` = false
- `graph_data: Dictionary` = `{
"connections": [],
"nodes": {},
"version": 2
}` *(saved, not in the inspector)*
- `sdf_clip_threshold: float` = 1.5
- `subdivision_size: int` = 16
- `texture_mode: int` = 0
- `use_optimized_execution_map: bool` = true
- `use_subdivision: bool` = true
- `use_xz_caching: bool` = true

**Signals**

- `node_name_changed(node_id: int)`

**Constants**

`TEXTURE_MODE_MIXEL4 = 0`, `TEXTURE_MODE_SINGLE = 1`

**This port's own:** `add_expression_node(expression: String, x: int, y: int, z: int) -> int`, `add_image2d_node(width: int, height: int, fill: float, x: int, y: int) -> int`, `add_node(kind: String, a: int, b: int, c: int, d: int, value: float) -> int`, `clear_graph()`, `compile_and_sample(x: float, y: float, z: float) -> float`, `compile_graph() -> bool`, `get_graph_json() -> String`, `get_graph_node_count() -> int`, `get_node_count() -> int`, `sample_sphere_sdf(cx: float, cy: float, cz: float, r: float, px: float, py: float, pz: float) -> float`, `set_graph_json(json: String)`


### VoxelGraphFunction

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The graph a script edits, node by node and wire by wire: typed nodes, their parameters, and function nodes calling other functions. A generator generates from its main one.

**Methods**

- `_get_graph_data() -> Dictionary`
- `_get_input_definitions() -> Array`
- `_get_output_definitions() -> Array`
- `_set_graph_data(data: Dictionary)`
- `_set_input_definitions(data: Array)`
- `_set_output_definitions(data: Array)`
- `add_connection(src_node_id: int, src_port_index: int, dst_node_id: int, dst_port_index: int)`
- `can_connect(src_node_id: int, src_port_index: int, dst_node_id: int, dst_port_index: int) -> bool`
- `clear()`
- `compile_and_sample(x: float, y: float, z: float) -> float`
- `create_function_node(function: VoxelGraphFunction, position: Vector2, id: int) -> int`
- `create_node(type_id: int, position: Vector2, id: int) -> int`
- `find_node_by_name(name: StringName) -> int`
- `get_connections() -> Array`
- `get_node_default_input(node_id: int, input_index: int)`
- `get_node_default_inputs_autoconnect(node_id: int) -> bool`
- `get_node_gui_position(node_id: int) -> Vector2`
- `get_node_gui_size(node_id: int) -> Vector2`
- `get_node_ids() -> PackedInt32Array`
- `get_node_input_index(node_id: int, input_name: String) -> int`
- `get_node_name(node_id: int) -> StringName`
- `get_node_output_index(node_id: int, output_name: String) -> int`
- `get_node_param(node_id: int, param_index: int)`
- `get_node_type_count() -> int`
- `get_node_type_id(node_id: int) -> int`
- `get_node_type_info(type_id: int) -> Dictionary`
- `paste_graph_with_pre_generated_ids(graph: VoxelGraphFunction, node_ids: PackedInt32Array, gui_offset: Vector2)`
- `remove_connection(src_node_id: int, src_port_index: int, dst_node_id: int, dst_port_index: int)`
- `remove_node(node_id: int)`
- `set_expression_node_inputs(node_id: int, names: PackedStringArray)`
- `set_node_default_input(node_id: int, input_index: int, value: Variant)`
- `set_node_default_input_by_name(node_id: int, input_name: String, value: Variant)`
- `set_node_default_inputs_autoconnect(node_id: int, enabled: bool)`
- `set_node_gui_position(node_id: int, position: Vector2)`
- `set_node_gui_size(node_id: int, size: Vector2)`
- `set_node_name(node_id: int, name: StringName)`
- `set_node_param(node_id: int, param_index: int, value: Variant)`
- `set_node_param_by_name(node_id: int, param_name: String, value: Variant)`
- `set_node_param_null(node_id: int, param_index: int)`

**Properties**

- `graph_data: Dictionary` = `{
"connections": [],
"nodes": {},
"version": 2
}` *(saved, not in the inspector)*
- `input_definitions: Array` = `[]`
- `output_definitions: Array` = `[]`

**Signals**

- `compiled()`
- `node_name_changed(node_id: int)`

**Constants**

`NODE_ABS = 11`, `NODE_ADD = 5`, `NODE_CLAMP = 20`, `NODE_CLAMP_C = 21`, `NODE_COMMENT = 50`, `NODE_CONSTANT = 0`, `NODE_CURVE = 25`, `NODE_CUSTOM_INPUT = 52`, `NODE_CUSTOM_OUTPUT = 53`, `NODE_DISTANCE_2D = 18`, `NODE_DISTANCE_3D = 19`, `NODE_DIVIDE = 8`, `NODE_EXPRESSION = 46`, `NODE_FAST_NOISE_2D = 39`, `NODE_FAST_NOISE_2_2D = 57`, `NODE_FAST_NOISE_2_3D = 58`, `NODE_FAST_NOISE_3D = 40`, `NODE_FAST_NOISE_GRADIENT_2D = 41`, `NODE_FAST_NOISE_GRADIENT_3D = 42`, `NODE_FLOOR = 10`, `NODE_FRACT = 13`, `NODE_FUNCTION = 51`, `NODE_IMAGE_2D = 29`, `NODE_INPUT_SDF = 49`, `NODE_INPUT_X = 1`, `NODE_INPUT_Y = 2`, `NODE_INPUT_Z = 3`, `NODE_MAX = 17`, `NODE_MIN = 16`, `NODE_MIX = 22`, `NODE_MULTIPLY = 7`, `NODE_NOISE_2D = 27`, `NODE_NOISE_3D = 28`, `NODE_NORMALIZE_3D = 38`, `NODE_OUTPUT_SDF = 4`, `NODE_OUTPUT_SINGLE_TEXTURE = 45`, `NODE_OUTPUT_TYPE = 44`, `NODE_OUTPUT_WEIGHT = 43`, `NODE_POW = 48`, `NODE_POWI = 47`, `NODE_RELAY = 54`, `NODE_REMAP = 23`, `NODE_SDF_BOX = 31`, `NODE_SDF_PLANE = 30`, `NODE_SDF_PREVIEW = 34`, `NODE_SDF_SMOOTH_SUBTRACT = 37`, `NODE_SDF_SMOOTH_UNION = 36`, `NODE_SDF_SPHERE = 32`, `NODE_SDF_SPHERE_HEIGHTMAP = 35`, `NODE_SDF_TORUS = 33`, `NODE_SELECT = 26`, `NODE_SIN = 9`, `NODE_SMOOTHSTEP = 24`, `NODE_SPOTS_2D = 55`, `NODE_SPOTS_3D = 56`, `NODE_SQRT = 12`, `NODE_STEPIFY = 14`, `NODE_SUBTRACT = 6`, `NODE_TYPE_COUNT = 59`, `NODE_WRAP = 15`

**This port's own:** `compile_and_sample(x: float, y: float, z: float) -> float`, `NODE_CLAMP_C`, `NODE_OUTPUT_TYPE`


### VoxelGeneratorMultipass

Inherits `Resource`. This port's own class, with no counterpart upstream.

Generators applied one after the other in passes. It is not the deferred `VoxelGeneratorMultipassCB` of upstream.

**Methods**

- `generate_layers(buffer: RefCounted, layer_height: int) -> int`
- `get_pass_count() -> int`
- `set_pass_count(count: int)`


### FastNoise2

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

The noise of FastNoise2, sampled in 2D and 3D and as an image.

**Methods**

- `generate_image(image: Image, tileable: bool)`
- `get_cellular_distance_function() -> int`
- `get_cellular_index0() -> int`
- `get_cellular_index1() -> int`
- `get_cellular_jitter() -> float`
- `get_cellular_return_type() -> int`
- `get_encoded_node_tree() -> String`
- `get_fractal_gain() -> float`
- `get_fractal_lacunarity() -> float`
- `get_fractal_octaves() -> int`
- `get_fractal_ping_pong_strength() -> float`
- `get_fractal_type() -> int`
- `get_frequency() -> float`
- `get_noise_2d_single(pos: Vector2) -> float`
- `get_noise_3d_single(pos: Vector3) -> float`
- `get_noise_type() -> int`
- `get_period() -> float`
- `get_remap_input_max() -> float`
- `get_remap_input_min() -> float`
- `get_remap_output_max() -> float`
- `get_remap_output_min() -> float`
- `get_seed() -> int`
- `get_simd_level() -> int`
- `get_simd_level_name(level: int) -> String`
- `get_terrace_multiplier() -> float`
- `get_terrace_smoothness() -> float`
- `is_remap_enabled() -> bool`
- `is_terrace_enabled() -> bool`
- `sample_2d(x: float, y: float) -> float`
- `sample_3d(x: float, y: float, z: float) -> float`
- `set_cellular_distance_function(value: int)`
- `set_cellular_index0(value: int)`
- `set_cellular_index1(value: int)`
- `set_cellular_jitter(value: float)`
- `set_cellular_return_type(value: int)`
- `set_encoded_node_tree(value: String)`
- `set_fractal_gain(value: float)`
- `set_fractal_lacunarity(value: float)`
- `set_fractal_octaves(value: int)`
- `set_fractal_ping_pong_strength(value: float)`
- `set_fractal_type(value: int)`
- `set_frequency(value: float)`
- `set_noise_type(value: int)`
- `set_period(value: float)`
- `set_remap_enabled(enabled: bool)`
- `set_remap_input_max(value: float)`
- `set_remap_input_min(value: float)`
- `set_remap_output_max(value: float)`
- `set_remap_output_min(value: float)`
- `set_seed(seed: int)`
- `set_terrace_enabled(enabled: bool)`
- `set_terrace_multiplier(value: float)`
- `set_terrace_smoothness(value: float)`
- `update_generator()`

**Properties**

- `cellular_distance_function: int` = 0
- `cellular_index0: int` = 0
- `cellular_index1: int` = 1
- `cellular_jitter: float` = 1.0
- `cellular_return_type: int` = 0
- `encoded_node_tree: String` = ""
- `fractal_gain: float` = 0.5
- `fractal_lacunarity: float` = 2.0
- `fractal_octaves: int` = 3
- `fractal_ping_pong_strength: float` = 2.0
- `fractal_type: int` = 0
- `frequency: float` = 0.015625
- `noise_type: int` = 0
- `period: float` = 64.0
- `remap_enabled: bool` = false
- `remap_input_max: float` = 1.0
- `remap_input_min: float` = -1.0
- `remap_output_max: float` = 1.0
- `remap_output_min: float` = -1.0
- `seed: int` = 1337
- `terrace_enabled: bool` = false
- `terrace_multiplier: float` = 1.0
- `terrace_smoothness: float` = 0.0

**Constants**

`CELLULAR_DISTANCE_EUCLIDEAN = 0`, `CELLULAR_DISTANCE_EUCLIDEAN_SQ = 1`, `CELLULAR_DISTANCE_HYBRID = 3`, `CELLULAR_DISTANCE_MANHATTAN = 2`, `CELLULAR_DISTANCE_MAX_AXIS = 4`, `CELLULAR_RETURN_INDEX_0 = 0`, `CELLULAR_RETURN_INDEX_0_ADD_1 = 1`, `CELLULAR_RETURN_INDEX_0_DIV_1 = 4`, `CELLULAR_RETURN_INDEX_0_MUL_1 = 3`, `CELLULAR_RETURN_INDEX_0_SUB_1 = 2`, `FRACTAL_FBM = 1`, `FRACTAL_NONE = 0`, `FRACTAL_PING_PONG = 3`, `FRACTAL_RIDGED = 2`, `SIMD_AVX = 128`, `SIMD_AVX2 = 256`, `SIMD_AVX512 = 512`, `SIMD_NEON = 65536`, `SIMD_NULL = 0`, `SIMD_SCALAR = 1`, `SIMD_SSE = 2`, `SIMD_SSE2 = 4`, `SIMD_SSE3 = 8`, `SIMD_SSE41 = 32`, `SIMD_SSE42 = 64`, `SIMD_SSSE3 = 16`, `TYPE_CELLULAR = 4`, `TYPE_CELLULAR_VALUE = 6`, `TYPE_ENCODED_NODE_TREE = 5`, `TYPE_OPEN_SIMPLEX_2 = 0`, `TYPE_PERLIN = 2`, `TYPE_SIMPLEX = 1`, `TYPE_VALUE = 3`

**This port's own:** `get_frequency() -> float`, `sample_2d(x: float, y: float) -> float`, `sample_3d(x: float, y: float, z: float) -> float`, `set_frequency(value: float)`, `frequency`


### ZN_FastNoiseLite

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The noise of FastNoiseLite, with the settings of upstream's own copy of it.

**Methods**

- `get_cellular_distance_function() -> int`
- `get_cellular_jitter() -> float`
- `get_cellular_return_type() -> int`
- `get_fractal_gain() -> float`
- `get_fractal_lacunarity() -> float`
- `get_fractal_octaves() -> int`
- `get_fractal_ping_pong_strength() -> float`
- `get_fractal_type() -> int`
- `get_fractal_weighted_strength() -> float`
- `get_frequency() -> float`
- `get_noise_2d(x: float, y: float) -> float`
- `get_noise_2dv(position: Vector2) -> float`
- `get_noise_3d(x: float, y: float, z: float) -> float`
- `get_noise_3dv(position: Vector3) -> float`
- `get_noise_type() -> int`
- `get_period() -> float`
- `get_rotation_type_3d() -> int`
- `get_seed() -> int`
- `get_warp_noise() -> ZN_FastNoiseLiteGradient`
- `sample_2d(x: float, y: float) -> float`
- `sample_3d(x: float, y: float, z: float) -> float`
- `set_cellular_distance_function(value: int)`
- `set_cellular_jitter(value: float)`
- `set_cellular_return_type(value: int)`
- `set_fractal_gain(value: float)`
- `set_fractal_lacunarity(value: float)`
- `set_fractal_octaves(value: int)`
- `set_fractal_ping_pong_strength(value: float)`
- `set_fractal_type(value: int)`
- `set_fractal_weighted_strength(value: float)`
- `set_frequency(value: float)`
- `set_noise_type(value: int)`
- `set_period(value: float)`
- `set_rotation_type_3d(value: int)`
- `set_seed(seed: int)`
- `set_warp_noise(warp_noise: ZN_FastNoiseLiteGradient)`

**Properties**

- `cellular_distance_function: int` = 1
- `cellular_jitter: float` = 1.0
- `cellular_return_type: int` = 1
- `fractal_gain: float` = 0.5
- `fractal_lacunarity: float` = 2.0
- `fractal_octaves: int` = 3
- `fractal_ping_pong_strength: float` = 2.0
- `fractal_type: int` = 1
- `fractal_weighted_strength: float` = 0.0
- `frequency: float` = 0.015625
- `noise_type: int` = 0
- `period: float` = 64.0
- `rotation_type_3d: int` = 0
- `seed: int` = 0
- `warp_noise: ZN_FastNoiseLiteGradient` = null

**Constants**

`CELLULAR_DISTANCE_EUCLIDEAN = 0`, `CELLULAR_DISTANCE_EUCLIDEAN_SQ = 1`, `CELLULAR_DISTANCE_HYBRID = 3`, `CELLULAR_DISTANCE_MANHATTAN = 2`, `CELLULAR_RETURN_CELL_VALUE = 0`, `CELLULAR_RETURN_DISTANCE = 1`, `CELLULAR_RETURN_DISTANCE_2 = 2`, `CELLULAR_RETURN_DISTANCE_2_ADD = 3`, `CELLULAR_RETURN_DISTANCE_2_DIV = 6`, `CELLULAR_RETURN_DISTANCE_2_MUL = 5`, `CELLULAR_RETURN_DISTANCE_2_SUB = 4`, `FRACTAL_FBM = 1`, `FRACTAL_NONE = 0`, `FRACTAL_PING_PONG = 3`, `FRACTAL_RIDGED = 2`, `ROTATION_3D_IMPROVE_XY_PLANES = 1`, `ROTATION_3D_IMPROVE_XZ_PLANES = 2`, `ROTATION_3D_NONE = 0`, `TYPE_CELLULAR = 2`, `TYPE_OPEN_SIMPLEX_2 = 0`, `TYPE_OPEN_SIMPLEX_2S = 1`, `TYPE_PERLIN = 3`, `TYPE_VALUE = 5`, `TYPE_VALUE_CUBIC = 4`

**This port's own:** `get_frequency() -> float`, `sample_2d(x: float, y: float) -> float`, `sample_3d(x: float, y: float, z: float) -> float`, `set_frequency(value: float)`, `frequency`


### ZN_FastNoiseLiteGradient

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The gradient of a `ZN_FastNoiseLite`, for domain warp.

**Methods**

- `get_amplitude() -> float`
- `get_fractal_gain() -> float`
- `get_fractal_lacunarity() -> float`
- `get_fractal_octaves() -> int`
- `get_fractal_type() -> int`
- `get_noise_type() -> int`
- `get_period() -> float`
- `get_rotation_type_3d() -> int`
- `get_seed() -> int`
- `set_amplitude(amplitude: float)`
- `set_fractal_gain(fractal_gain: float)`
- `set_fractal_lacunarity(fractal_lacunarity: float)`
- `set_fractal_octaves(fractal_octaves: int)`
- `set_fractal_type(fractal_type: int)`
- `set_noise_type(noise_type: int)`
- `set_period(period: float)`
- `set_rotation_type_3d(rotation_type_3d: int)`
- `set_seed(seed: int)`
- `warp_2d(position: Vector2) -> Vector2`
- `warp_3d(position: Vector3) -> Vector3`

**Properties**

- `amplitude: float` = 30.0
- `fractal_gain: float` = 0.5
- `fractal_lacunarity: float` = 2.0
- `fractal_octaves: int` = 3
- `fractal_type: int` = 0
- `noise_type: int` = 2
- `period: float` = 64.0
- `rotation_type_3d: int` = 0
- `seed: int` = 0

**Constants**

`FRACTAL_DOMAIN_WARP_INDEPENDENT = 2`, `FRACTAL_DOMAIN_WARP_PROGRESSIVE = 1`, `FRACTAL_NONE = 0`, `ROTATION_3D_IMPROVE_XY_PLANES = 1`, `ROTATION_3D_IMPROVE_XZ_PLANES = 2`, `ROTATION_3D_NONE = 0`, `TYPE_OPEN_SIMPLEX_2 = 0`, `TYPE_OPEN_SIMPLEX_2_REDUCED = 1`, `TYPE_VALUE = 2`


### ZN_SpotNoise

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A noise of scattered spots: cells with a jittered point each, nearest to a position or within an area.

**Methods**

- `count_spots(grid_size: int) -> int`
- `get_cell_size() -> float`
- `get_density() -> float`
- `get_jitter() -> float`
- `get_noise_2d(x: float, y: float) -> float`
- `get_noise_2dv(pos: Vector2) -> float`
- `get_noise_3d(x: float, y: float, z: float) -> float`
- `get_noise_3dv(pos: Vector3) -> float`
- `get_radius() -> float`
- `get_seed() -> int`
- `get_spot_positions_in_area_2d(rect: Rect2) -> PackedVector2Array`
- `get_spot_positions_in_area_3d(aabb: AABB) -> PackedVector3Array`
- `get_spot_radius() -> float`
- `set_cell_size(value: float)`
- `set_density(value: float)`
- `set_jitter(value: float)`
- `set_radius(value: float)`
- `set_seed(seed: int)`
- `set_spot_radius(value: float)`

**Properties**

- `cell_size: float` = 32.0
- `density: float` = 0.5
- `jitter: float` = 0.9
- `radius: float` = 2.0
- `seed: int` = 1337
- `spot_radius: float` = 3.0

**This port's own:** `count_spots(grid_size: int) -> int`, `get_density() -> float`, `get_radius() -> float`, `set_density(value: float)`, `set_radius(value: float)`, `density`, `radius`


### NoisePattern2D

Inherits `Resource`. This port's own class, with no counterpart upstream.

A 2D noise pattern of a seed and a scale.

**Methods**

- `get_scale() -> float`
- `get_seed() -> int`
- `sample_2d(x: float, z: float) -> float`
- `set_scale(value: float)`
- `set_seed(seed: int)`

**Properties**

- `scale: float` = 1.0
- `seed: int` = 0


## Meshers

### VoxelMesher

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The base of the meshers. `build_mesh` on it answers `null`, as upstream's does.

**Methods**

- `build_mesh(voxel_buffer: VoxelBuffer, materials: Array, additional_data: Dictionary) -> Mesh`
- `get_category() -> String`
- `get_maximum_padding() -> int`
- `get_minimum_padding() -> int`
- `get_padding() -> int`
- `set_padding(padding: int)`

**Properties**

- `padding: int` = 1

**This port's own:** `get_category() -> String`, `get_padding() -> int`, `set_padding(padding: int)`, `padding`


### VoxelMesherTransvoxel

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

The smooth mesher: triangles between the voxels an SDF surface separates, with transitions between levels.

**Methods**

- `build_mesh(voxel_buffer: VoxelBuffer, materials: Array, additional_data: Dictionary) -> Mesh`
- `build_transition_mesh(voxel_buffer: VoxelBuffer, direction: int) -> ArrayMesh`
- `build_triangle_count(buffer: VoxelBuffer, lod_hint: bool) -> int`
- `build_vertex_count(buffer: VoxelBuffer, lod_hint: bool) -> int`
- `get_edge_clamp_margin() -> float`
- `get_maximum_padding() -> int`
- `get_mesh_optimization_error_threshold() -> float`
- `get_mesh_optimization_target_ratio() -> float`
- `get_minimum_padding() -> int`
- `get_sdf_channel() -> int`
- `get_textures_ignore_air_voxels() -> bool`
- `get_texturing_mode() -> int`
- `get_transitions_enabled() -> bool`
- `is_mesh_optimization_enabled() -> bool`
- `set_edge_clamp_margin(value: float)`
- `set_mesh_optimization_enabled(enabled: bool)`
- `set_mesh_optimization_error_threshold(value: float)`
- `set_mesh_optimization_target_ratio(value: float)`
- `set_sdf_channel(sdf_channel: int)`
- `set_textures_ignore_air_voxels(enabled: bool)`
- `set_texturing_mode(mode: int)`
- `set_transitions_enabled(enabled: bool)`

**Properties**

- `edge_clamp_margin: float` = 0.02
- `mesh_optimization_enabled: bool` = false
- `mesh_optimization_error_threshold: float` = 0.005
- `mesh_optimization_target_ratio: float` = 0.0
- `sdf_channel: int` = 1
- `textures_ignore_air_voxels: bool` = false
- `texturing_mode: int` = 0
- `transitions_enabled: bool` = true

**Constants**

`TEXTURES_BLEND_4_OVER_16 = 1`, `TEXTURES_MIXEL4_S4 = 1`, `TEXTURES_NONE = 0`, `TEXTURES_SINGLE_S4 = 2`

**This port's own:** `build_triangle_count(buffer: VoxelBuffer, lod_hint: bool) -> int`, `build_vertex_count(buffer: VoxelBuffer, lod_hint: bool) -> int`, `get_sdf_channel() -> int`, `set_sdf_channel(sdf_channel: int)`, `sdf_channel`


### VoxelMesherCubes

Inherits `Resource`. **Complete**: it has every member upstream gives it.

Cubes, one per voxel: greedily merged, or colored from a palette.

**Methods**

- `_get_opaque_material() -> Material`
- `_get_transparent_material() -> Material`
- `_set_opaque_material(material: Material)`
- `_set_transparent_material(material: Material)`
- `build_mesh(voxel_buffer: VoxelBuffer, materials: Array, additional_data: Dictionary) -> Mesh`
- `build_vertex_count(buffer: VoxelBuffer) -> int`
- `color_channel_index() -> int`
- `generate_mesh_from_image(image: Image, voxel_size: float) -> Mesh`
- `get_color_channel() -> int`
- `get_color_mode() -> int`
- `get_greedy() -> bool`
- `get_maximum_padding() -> int`
- `get_minimum_padding() -> int`
- `get_palette() -> VoxelColorPalette`
- `is_greedy() -> bool`
- `is_greedy_meshing_enabled() -> bool`
- `set_color_channel(color_channel: int)`
- `set_color_mode(mode: int)`
- `set_greedy(greedy: bool)`
- `set_greedy_meshing_enabled(enabled: bool)`
- `set_material_by_index(id: int, material: Material)`
- `set_palette(palette: VoxelColorPalette)`

**Properties**

- `color_channel: int` = 2
- `color_mode: int` = 0
- `greedy: bool` = true
- `greedy_meshing_enabled: bool` = true
- `opaque_material: Material` = null
- `palette: VoxelColorPalette` = null
- `transparent_material: Material` = null

**Constants**

`COLOR_MESHER_PALETTE = 1`, `COLOR_RAW = 0`, `COLOR_SHADER_PALETTE = 2`, `MATERIAL_COUNT = 2`, `MATERIAL_OPAQUE = 0`, `MATERIAL_TRANSPARENT = 1`

**This port's own:** `build_vertex_count(buffer: VoxelBuffer) -> int`, `color_channel_index() -> int`, `get_color_channel() -> int`, `get_greedy() -> bool`, `is_greedy() -> bool`, `set_color_channel(color_channel: int)`, `set_greedy(greedy: bool)`, `color_channel`, `greedy`


### VoxelMesherBlocky

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

The mesher of blocky terrain: the model of a library for each voxel value.

**Methods**

- `build_mesh(voxel_buffer: VoxelBuffer, materials: Array, additional_data: Dictionary) -> Mesh`
- `build_vertex_count(buffer: VoxelBuffer) -> int`
- `get_bake_occlusion() -> bool`
- `get_library() -> Resource`
- `get_maximum_padding() -> int`
- `get_minimum_padding() -> int`
- `get_occlusion_darkness() -> float`
- `get_occlusion_enabled() -> bool`
- `get_shadow_occluder_negative_x() -> bool`
- `get_shadow_occluder_negative_y() -> bool`
- `get_shadow_occluder_negative_z() -> bool`
- `get_shadow_occluder_positive_x() -> bool`
- `get_shadow_occluder_positive_y() -> bool`
- `get_shadow_occluder_positive_z() -> bool`
- `get_shadow_occluder_side(side: int) -> bool`
- `get_tint_mode() -> int`
- `get_type_channel() -> int`
- `is_baking_occlusion() -> bool`
- `set_bake_occlusion(bake_occlusion: bool)`
- `set_library(library: Resource)`
- `set_occlusion_darkness(value: float)`
- `set_occlusion_enabled(enabled: bool)`
- `set_shadow_occluder_negative_x(enabled: bool)`
- `set_shadow_occluder_negative_y(enabled: bool)`
- `set_shadow_occluder_negative_z(enabled: bool)`
- `set_shadow_occluder_positive_x(enabled: bool)`
- `set_shadow_occluder_positive_y(enabled: bool)`
- `set_shadow_occluder_positive_z(enabled: bool)`
- `set_shadow_occluder_side(side: int, enabled: bool)`
- `set_tint_mode(mode: int)`
- `set_type_channel(type_channel: int)`
- `type_channel_index() -> int`

**Properties**

- `bake_occlusion: bool` = true
- `library: Resource` = null
- `occlusion_darkness: float` = 0.8
- `occlusion_enabled: bool` = true
- `shadow_occluder_negative_x: bool` = false
- `shadow_occluder_negative_y: bool` = false
- `shadow_occluder_negative_z: bool` = false
- `shadow_occluder_positive_x: bool` = false
- `shadow_occluder_positive_y: bool` = false
- `shadow_occluder_positive_z: bool` = false
- `tint_mode: int` = 0
- `type_channel: int` = 0

**Constants**

`SIDE_NEGATIVE_X = 0`, `SIDE_NEGATIVE_Y = 2`, `SIDE_NEGATIVE_Z = 4`, `SIDE_POSITIVE_X = 1`, `SIDE_POSITIVE_Y = 3`, `SIDE_POSITIVE_Z = 5`, `TINT_NONE = 0`, `TINT_RAW_COLOR = 1`

**This port's own:** `build_vertex_count(buffer: VoxelBuffer) -> int`, `get_bake_occlusion() -> bool`, `get_shadow_occluder_negative_x() -> bool`, `get_shadow_occluder_negative_y() -> bool`, `get_shadow_occluder_negative_z() -> bool`, `get_shadow_occluder_positive_x() -> bool`, `get_shadow_occluder_positive_y() -> bool`, `get_shadow_occluder_positive_z() -> bool`, `get_type_channel() -> int`, `is_baking_occlusion() -> bool`, `set_bake_occlusion(bake_occlusion: bool)`, `set_shadow_occluder_negative_x(enabled: bool)`, `set_shadow_occluder_negative_y(enabled: bool)`, `set_shadow_occluder_negative_z(enabled: bool)`, `set_shadow_occluder_positive_x(enabled: bool)`, `set_shadow_occluder_positive_y(enabled: bool)`, `set_shadow_occluder_positive_z(enabled: bool)`, `set_type_channel(type_channel: int)`, `type_channel_index() -> int`, `bake_occlusion`, `type_channel`


## Blocky models and types

### VoxelBlockyLibrary

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

A library of blocky models, one per voxel value: the first should be empty, so that 0 is air.

**Methods**

- `_on_model_changed()`
- `add_model(model: Resource) -> int`
- `add_solid_model(r: float, g: float, b: float) -> int`
- `bake()`
- `clear()`
- `get_bake_tangents() -> bool`
- `get_materials() -> Array`
- `get_model(index: int) -> Resource`
- `get_model_count() -> int`
- `get_model_index_from_resource_name(name: String) -> int`
- `get_models() -> Array`
- `is_empty() -> bool`
- `set_bake_tangents(enabled: bool)`
- `set_models(models: Array)`

**Properties**

- `bake_tangents: bool` = true
- `models: Array` = `[]`

**Constants**

`MAX_MATERIALS = 65536`, `MAX_MODELS = 65536`

**This port's own:** `_on_model_changed()`, `add_solid_model(r: float, g: float, b: float) -> int`, `clear()`, `get_model_count() -> int`, `is_empty() -> bool`


### VoxelBlockyTypeLibrary

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A library of blocky types. A type has a model and attributes; each combination of their values is one model, and the library gives each a model index in an id map that is saved with it. Index 0 is kept for `air`.

**Methods**

- `_get_id_map_data() -> PackedStringArray`
- `_on_dependency_changed()`
- `_set_id_map_data(data: PackedStringArray)`
- `add_color_type(r: float, g: float, b: float, a: float) -> int`
- `bake()`
- `get_bake_tangents() -> bool`
- `get_materials() -> Array`
- `get_model_index_default(type_name: StringName) -> int`
- `get_model_index_single_attribute(type_name: StringName, attrib_value: Variant) -> int`
- `get_model_index_with_attributes(type_name: StringName, attribs_dict: Dictionary) -> int`
- `get_type_count() -> int`
- `get_type_from_name(type_name: StringName) -> VoxelBlockyType`
- `get_type_name_and_attributes_from_model_index(model_index: int) -> Array`
- `get_types() -> Array`
- `has_type(id: int) -> bool`
- `load_id_map_from_json(json: String) -> bool`
- `load_id_map_from_string_array(str_array: PackedStringArray) -> bool`
- `serialize_id_map_to_json() -> String`
- `serialize_id_map_to_string_array() -> PackedStringArray`
- `set_bake_tangents(enabled: bool)`
- `set_types(types: Array)`

**Properties**

- `_id_map_data: PackedStringArray` = PackedStringArray() *(saved, not in the inspector)*
- `bake_tangents: bool` = true
- `types: Array` = `[]`

**Constants**

`MAX_MATERIALS = 65536`, `MAX_MODELS = 65536`

**This port's own:** `_on_dependency_changed()`, `add_color_type(r: float, g: float, b: float, a: float) -> int`, `get_type_count() -> int`, `has_type(id: int) -> bool`


### VoxelBlockyType

Inherits `Resource`. **Complete**: it has every member upstream gives it.

One blocky type: a base model, the attributes that give it variants, and a model for each variant that has one of its own. A variant without one is the base model, turned when the attribute is a rotation.

**Methods**

- `_get_variant_models_data() -> Array`
- `_on_dependency_changed()`
- `_set_variant_models_data(data: Array)`
- `get_attributes() -> Array`
- `get_base_model() -> Resource`
- `get_rotation_attribute() -> Resource`
- `get_unique_name() -> StringName`
- `set_attributes(attributes: Array)`
- `set_base_model(model: Resource)`
- `set_unique_name(name: StringName)`
- `set_variant_model(key: Array, model: Resource)`

**Properties**

- `_variant_models_data: Array` = `[]`
- `attributes: Array` = `[]`
- `base_model: Resource` = null
- `unique_name: StringName` = &"unnamed"

**Constants**

`MAX_ATTRIBUTES = 4`

**This port's own:** `_on_dependency_changed()`


### VoxelBlockyModel

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The base of the blocky models: color, transparency, collision boxes and mask, and a material and a collision switch per surface. The kinds of models are its siblings here and each carries all of it.

**Methods**

- `get_collision_aabbs() -> Array`
- `get_collision_mask() -> int`
- `get_color() -> Color`
- `get_culls_neighbors() -> bool`
- `get_lod_skirts_enabled() -> bool`
- `get_material_override(index: int) -> Material`
- `get_mesh_ortho_rotation_index() -> int`
- `get_tags_mask() -> int`
- `get_transparency_index() -> int`
- `is_mesh_collision_enabled(surface_index: int) -> bool`
- `is_random_tickable() -> bool`
- `rotate_90(axis: int, clockwise: bool)`
- `set_collision_aabbs(aabbs: Array)`
- `set_collision_mask(mask: int)`
- `set_color(color: Color)`
- `set_culls_neighbors(enabled: bool)`
- `set_lod_skirts_enabled(enabled: bool)`
- `set_material_override(index: int, material: Material)`
- `set_mesh_collision_enabled(surface_index: int, enabled: bool)`
- `set_mesh_ortho_rotation_index(i: int)`
- `set_random_tickable(enabled: bool)`
- `set_tags_mask(mask: int)`
- `set_transparency_index(index: int)`

**Properties**

- `collision_aabbs: Array` = `Array[AABB]([])`
- `collision_mask: int` = 1
- `color: Color` = Color(1, 1, 1, 1)
- `culls_neighbors: bool` = true
- `lod_skirts_enabled: bool` = true
- `random_tickable: bool` = false
- `tags_mask: int` = 1
- `transparency_index: int` = 0

**Constants**

`SIDE_COUNT = 6`, `SIDE_NEGATIVE_X = 1`, `SIDE_NEGATIVE_Y = 2`, `SIDE_NEGATIVE_Z = 4`, `SIDE_POSITIVE_X = 0`, `SIDE_POSITIVE_Y = 3`, `SIDE_POSITIVE_Z = 5`


### VoxelBlockyModelCube

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A cube with a tile per face. `height` makes it shorter; the six tiles are also the dynamic properties `tile_left`, `tile_right`, `tile_bottom`, `tile_top`, `tile_back` and `tile_front`.

**Methods**

- `get_atlas_size_in_tiles() -> Vector2i`
- `get_collision_aabbs() -> Array`
- `get_collision_mask() -> int`
- `get_color() -> Color`
- `get_culls_neighbors() -> bool`
- `get_height() -> float`
- `get_lod_skirts_enabled() -> bool`
- `get_material_override(index: int) -> Material`
- `get_mesh_ortho_rotation_index() -> int`
- `get_tags_mask() -> int`
- `get_tile(side: int) -> Vector2i`
- `get_transparency_index() -> int`
- `is_mesh_collision_enabled(surface_index: int) -> bool`
- `is_random_tickable() -> bool`
- `rotate_90(axis: int, clockwise: bool)`
- `set_atlas_size_in_tiles(size: Vector2i)`
- `set_collision_aabbs(aabbs: Array)`
- `set_collision_mask(mask: int)`
- `set_color(color: Color)`
- `set_culls_neighbors(enabled: bool)`
- `set_height(height: float)`
- `set_lod_skirts_enabled(enabled: bool)`
- `set_material_override(index: int, material: Material)`
- `set_mesh_collision_enabled(surface_index: int, enabled: bool)`
- `set_mesh_ortho_rotation_index(i: int)`
- `set_random_tickable(enabled: bool)`
- `set_tags_mask(mask: int)`
- `set_tile(side: int, position: Vector2i)`
- `set_transparency_index(index: int)`

**Properties**

- `atlas_size_in_tiles: Vector2i` = Vector2i(16, 16)
- `collision_aabbs: Array` = `Array[AABB]([AABB(0, 0, 0, 1, 1, 1)])`
- `collision_mask: int` = 1
- `color: Color` = Color(1, 1, 1, 1)
- `culls_neighbors: bool` = true
- `height: float` = 1.0
- `lod_skirts_enabled: bool` = true
- `mesh_ortho_rotation_index: int` = 0
- `random_tickable: bool` = false
- `tags_mask: int` = 1
- `transparency_index: int` = 0

**Constants**

`SIDE_COUNT = 6`, `SIDE_NEGATIVE_X = 1`, `SIDE_NEGATIVE_Y = 2`, `SIDE_NEGATIVE_Z = 4`, `SIDE_POSITIVE_X = 0`, `SIDE_POSITIVE_Y = 3`, `SIDE_POSITIVE_Z = 5`


### VoxelBlockyModelEmpty

Inherits `Resource`. **Complete**: it has every member upstream gives it.

An empty model: no block.

**Methods**

- `get_collision_aabbs() -> Array`
- `get_collision_mask() -> int`
- `get_color() -> Color`
- `get_culls_neighbors() -> bool`
- `get_lod_skirts_enabled() -> bool`
- `get_material_override(index: int) -> Material`
- `get_mesh_ortho_rotation_index() -> int`
- `get_tags_mask() -> int`
- `get_transparency_index() -> int`
- `is_mesh_collision_enabled(surface_index: int) -> bool`
- `is_random_tickable() -> bool`
- `rotate_90(axis: int, clockwise: bool)`
- `set_collision_aabbs(aabbs: Array)`
- `set_collision_mask(mask: int)`
- `set_color(color: Color)`
- `set_culls_neighbors(enabled: bool)`
- `set_lod_skirts_enabled(enabled: bool)`
- `set_material_override(index: int, material: Material)`
- `set_mesh_collision_enabled(surface_index: int, enabled: bool)`
- `set_mesh_ortho_rotation_index(i: int)`
- `set_random_tickable(enabled: bool)`
- `set_tags_mask(mask: int)`
- `set_transparency_index(index: int)`

**Properties**

- `collision_aabbs: Array` = `Array[AABB]([])`
- `collision_mask: int` = 1
- `color: Color` = Color(1, 1, 1, 1)
- `culls_neighbors: bool` = true
- `lod_skirts_enabled: bool` = true
- `random_tickable: bool` = false
- `tags_mask: int` = 1
- `transparency_index: int` = 0

**Constants**

`SIDE_COUNT = 6`, `SIDE_NEGATIVE_X = 1`, `SIDE_NEGATIVE_Y = 2`, `SIDE_NEGATIVE_Z = 4`, `SIDE_POSITIVE_X = 0`, `SIDE_POSITIVE_Y = 3`, `SIDE_POSITIVE_Z = 5`


### VoxelBlockyModelMesh

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A model baked from a mesh. Build the mesh in the 0..1 box of its voxel, as upstream asks: a mesh centered on the origin is drawn half a voxel off.

**Methods**

- `get_collision_aabbs() -> Array`
- `get_collision_mask() -> int`
- `get_color() -> Color`
- `get_culls_neighbors() -> bool`
- `get_lod_skirts_enabled() -> bool`
- `get_material_override(index: int) -> Material`
- `get_mesh() -> Mesh`
- `get_mesh_ortho_rotation_index() -> int`
- `get_side_vertex_tolerance() -> float`
- `get_tags_mask() -> int`
- `get_transparency_index() -> int`
- `is_mesh_collision_enabled(surface_index: int) -> bool`
- `is_random_tickable() -> bool`
- `is_side_cutout_enabled() -> bool`
- `rotate_90(axis: int, clockwise: bool)`
- `set_collision_aabbs(aabbs: Array)`
- `set_collision_mask(mask: int)`
- `set_color(color: Color)`
- `set_culls_neighbors(enabled: bool)`
- `set_lod_skirts_enabled(enabled: bool)`
- `set_material_override(index: int, material: Material)`
- `set_mesh(mesh: Mesh)`
- `set_mesh_collision_enabled(surface_index: int, enabled: bool)`
- `set_mesh_ortho_rotation_index(i: int)`
- `set_random_tickable(enabled: bool)`
- `set_side_cutout_enabled(enabled: bool)`
- `set_side_vertex_tolerance(tolerance: float)`
- `set_tags_mask(mask: int)`
- `set_transparency_index(index: int)`

**Properties**

- `collision_aabbs: Array` = `Array[AABB]([])`
- `collision_mask: int` = 1
- `color: Color` = Color(1, 1, 1, 1)
- `culls_neighbors: bool` = true
- `lod_skirts_enabled: bool` = true
- `mesh: Mesh` = null
- `mesh_ortho_rotation_index: int` = 0
- `random_tickable: bool` = false
- `side_cutout_enabled: bool` = false
- `side_vertex_tolerance: float` = 0.001
- `tags_mask: int` = 1
- `transparency_index: int` = 0

**Constants**

`SIDE_COUNT = 6`, `SIDE_NEGATIVE_X = 1`, `SIDE_NEGATIVE_Y = 2`, `SIDE_NEGATIVE_Z = 4`, `SIDE_POSITIVE_X = 0`, `SIDE_POSITIVE_Y = 3`, `SIDE_POSITIVE_Z = 5`


### VoxelBlockyModelFluid

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

A fluid at a level. Fluids are not meshed in this port, so it draws nothing yet.

**Methods**

- `get_collision_aabbs() -> Array`
- `get_collision_mask() -> int`
- `get_color() -> Color`
- `get_culls_neighbors() -> bool`
- `get_fluid() -> VoxelBlockyFluid`
- `get_level() -> int`
- `get_lod_skirts_enabled() -> bool`
- `get_material_override(index: int) -> Material`
- `get_mesh_ortho_rotation_index() -> int`
- `get_tags_mask() -> int`
- `get_transparency_index() -> int`
- `is_mesh_collision_enabled(surface_index: int) -> bool`
- `is_random_tickable() -> bool`
- `rotate_90(axis: int, clockwise: bool)`
- `set_collision_aabbs(aabbs: Array)`
- `set_collision_mask(mask: int)`
- `set_color(color: Color)`
- `set_culls_neighbors(enabled: bool)`
- `set_fluid(fluid: VoxelBlockyFluid)`
- `set_level(level: int)`
- `set_lod_skirts_enabled(enabled: bool)`
- `set_material_override(index: int, material: Material)`
- `set_mesh_collision_enabled(surface_index: int, enabled: bool)`
- `set_mesh_ortho_rotation_index(i: int)`
- `set_random_tickable(enabled: bool)`
- `set_tags_mask(mask: int)`
- `set_transparency_index(index: int)`

**Properties**

- `collision_aabbs: Array` = `Array[AABB]([])`
- `collision_mask: int` = 1
- `color: Color` = Color(1, 1, 1, 1)
- `culls_neighbors: bool` = true
- `fluid: VoxelBlockyFluid` = null
- `level: int` = 0
- `lod_skirts_enabled: bool` = true
- `random_tickable: bool` = false
- `tags_mask: int` = 1
- `transparency_index: int` = 0

**Constants**

`MAX_LEVELS = 256`, `SIDE_COUNT = 6`, `SIDE_NEGATIVE_X = 1`, `SIDE_NEGATIVE_Y = 2`, `SIDE_NEGATIVE_Z = 4`, `SIDE_POSITIVE_X = 0`, `SIDE_POSITIVE_Y = 3`, `SIDE_POSITIVE_Z = 5`


### VoxelBlockyFluid

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

A fluid: the material its models share and how they flow. Not meshed in this port yet.

**Methods**

- `get_dip_when_flowing_down() -> bool`
- `get_material() -> Material`
- `set_dip_when_flowing_down(enabled: bool)`
- `set_material(material: Material)`

**Properties**

- `dip_when_flowing_down: bool` = false
- `material: Material` = null


### VoxelBlockyAttribute

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The base of the attributes of a type. The kinds are its siblings here and each answers its four questions itself; a bare one is a one-valued attribute named `base`.

**Methods**

- `get_attribute_name() -> StringName`
- `get_default_value() -> int`
- `get_value_count() -> int`
- `is_rotation() -> bool`

**Constants**

`MAX_VALUES = 256`


### VoxelBlockyAttributeAxis

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The axis a block lies along: `x`, `y` or `z`, Z by default. A rotation: the variants without a model of their own are the base model turned onto the axis.

**Methods**

- `from_vec3(v: Vector3) -> int`
- `get_attribute_name() -> StringName`
- `get_default_value() -> int`
- `get_value_count() -> int`
- `is_horizontal_only() -> bool`
- `is_rotation() -> bool`
- `set_horizontal_only(enabled: bool)`

**Properties**

- `horizontal_only: bool` = false

**Constants**

`AXIS_COUNT = 3`, `AXIS_X = 0`, `AXIS_Y = 1`, `AXIS_Z = 2`, `MAX_VALUES = 256`


### VoxelBlockyAttributeRotation

Inherits `Resource`. **Complete**: it has every member upstream gives it.

How a block is turned: 12 of the 24 rotations of 90° that keep `up` up, all 24 with `horizontal_only`.

**Methods**

- `get_attribute_name() -> StringName`
- `get_default_value() -> int`
- `get_value_count() -> int`
- `is_horizontal_roll_enabled() -> bool`
- `is_rotation() -> bool`
- `set_horizontal_roll_enabled(enabled: bool)`

**Properties**

- `horizontal_only: bool` = false

**Constants**

`MAX_VALUES = 256`


### VoxelBlockyAttributeDirection

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The way a block faces, on six sides; `-z` by default. A rotation.

**Methods**

- `from_vec3(v: Vector3) -> int`
- `get_attribute_name() -> StringName`
- `get_default_value() -> int`
- `get_value_count() -> int`
- `is_horizontal_only() -> bool`
- `is_rotation() -> bool`
- `set_horizontal_only(enabled: bool)`

**Properties**

- `horizontal_only: bool` = false

**Constants**

`DIR_COUNT = 6`, `DIR_NEGATIVE_X = 0`, `DIR_NEGATIVE_Y = 2`, `DIR_NEGATIVE_Z = 4`, `DIR_POSITIVE_X = 1`, `DIR_POSITIVE_Y = 3`, `DIR_POSITIVE_Z = 5`, `MAX_VALUES = 256`


### VoxelBlockyAttributeCustom

Inherits `Resource`. **Complete**: it has every member upstream gives it.

An attribute of your own: `value_count` named values, each a variant of the type.

**Methods**

- `get_attribute_name() -> StringName`
- `get_default_value() -> int`
- `get_value_count() -> int`
- `is_rotation() -> bool`
- `set_attribute_name(name: StringName)`
- `set_default_value(value: int)`
- `set_value_count(count: int)`
- `set_value_name(value: int, value_name: StringName)`

**Properties**

- `attribute_name: StringName` = &""
- `default_value: int` = 0
- `value_count: int` = 2

**Constants**

`MAX_VALUES = 256`


## Streams

### VoxelStream

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

The base of the streams. On a `VoxelStream` of its own loading finds no block and saving does nothing.

**Methods**

- `flush()`
- `get_block_size() -> Vector3`
- `get_category() -> String`
- `get_compression_mode() -> int`
- `get_save_generator_output() -> bool`
- `get_used_channels_mask() -> int`
- `load_voxel_block(out_buffer: VoxelBuffer, block_position: Vector3i, lod_index: int) -> int`
- `save_voxel_block(buffer: VoxelBuffer, block_position: Vector3i, lod_index: int)`
- `set_compression_mode(mode: int)`
- `set_save_generator_output(enabled: bool)`

**Properties**

- `compression_mode: int` = 1
- `save_generator_output: bool` = false

**Constants**

`RESULT_BLOCK_FOUND = 2`, `RESULT_BLOCK_NOT_FOUND = 1`, `RESULT_ERROR = 0`

**This port's own:** `get_category() -> String`


### VoxelStreamMemory

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

A stream that keeps its blocks in memory.

**Methods**

- `clear()`
- `flush()`
- `get_artificial_save_latency_usec() -> int`
- `get_block_count() -> int`
- `get_block_size() -> Vector3`
- `get_compression_mode() -> int`
- `get_save_generator_output() -> bool`
- `get_used_channels_mask() -> int`
- `load_voxel_block(out_buffer: VoxelBuffer, block_position: Vector3i, lod_index: int) -> int`
- `save_voxel_block(buffer: VoxelBuffer, block_position: Vector3i, lod_index: int)`
- `set_artificial_save_latency_usec(latency_usec: int)`
- `set_compression_mode(mode: int)`
- `set_save_generator_output(enabled: bool)`

**Properties**

- `artificial_save_latency_usec: int` = 0
- `compression_mode: int` = 1
- `save_generator_output: bool` = false

**Constants**

`RESULT_BLOCK_FOUND = 2`, `RESULT_BLOCK_NOT_FOUND = 1`, `RESULT_ERROR = 0`

**This port's own:** `clear()`, `get_block_count() -> int`


### VoxelStreamRegionFiles

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

A stream that keeps its blocks in region files on disk.

**Methods**

- `convert_files(new_settings: Dictionary)`
- `flush()`
- `get_block_size() -> Vector3`
- `get_block_size_po2() -> int`
- `get_compression_mode() -> int`
- `get_directory() -> String`
- `get_region_size() -> Vector3`
- `get_region_size_po2() -> int`
- `get_save_generator_output() -> bool`
- `get_sector_size() -> int`
- `get_used_channels_mask() -> int`
- `load_voxel_block(out_buffer: VoxelBuffer, block_position: Vector3i, lod_index: int) -> int`
- `save_voxel_block(buffer: VoxelBuffer, block_position: Vector3i, lod_index: int)`
- `set_block_size_po2(po2: int)`
- `set_compression_mode(mode: int)`
- `set_directory(directory: String)`
- `set_region_size_po2(po2: int)`
- `set_save_generator_output(enabled: bool)`
- `set_sector_size(size: int)`

**Properties**

- `block_size_po2: int` = 4
- `compression_mode: int` = 1
- `directory: String` = ""
- `region_size_po2: int` = 5
- `save_generator_output: bool` = false
- `sector_size: int` = 512

**Constants**

`RESULT_BLOCK_FOUND = 2`, `RESULT_BLOCK_NOT_FOUND = 1`, `RESULT_ERROR = 0`


### VoxelStreamSQLite

Inherits `Resource`. **Deferred**: upstream's class is intentionally not available here.

Registered, but SQLite streams are deferred in this port: the path is kept and nothing is read or written.

**Methods**

- `get_database_path() -> String`
- `has_valid_extension() -> bool`
- `set_database_path(database_path: String)`

**Properties**

- `database_path: String` = ""

**This port's own:** `has_valid_extension() -> bool`

**Not in this port yet:** `flush()`, `get_block_size() -> Vector3`, `get_used_channels_mask() -> int`, `load_voxel_block(out_buffer: VoxelBuffer, block_position: Vector3i, lod_index: int) -> int`, `save_voxel_block(buffer: VoxelBuffer, block_position: Vector3i, lod_index: int)`, `is_key_cache_enabled() -> bool`, `set_key_cache_enabled(enabled: bool)`, `compression_mode: int`, `save_generator_output: bool`, `preferred_coordinate_format: int`, `RESULT_ERROR`, `RESULT_BLOCK_FOUND`, `RESULT_BLOCK_NOT_FOUND`, `COORDINATE_FORMAT_INT64_X16_Y16_Z16_L16`, `COORDINATE_FORMAT_INT64_X19_Y19_Z19_L7`, `COORDINATE_FORMAT_STRING_CSD`, `COORDINATE_FORMAT_BLOB80_X25_Y25_Z25_L5`, `COORDINATE_FORMAT_COUNT`


## Instancing

### VoxelInstancer

Inherits `Node3D`. **Complete**: it has every member upstream gives it.

Scatters the items of a `VoxelInstanceLibrary` over the meshes of a terrain: one `MultiMeshInstance3D` per block for a mesh item, a scene per instance for a scene item, and a collider per instance of an item with collision shapes.

**Methods**

- `_body_released(block: Vector3i, lod: int, item_index: int, position: Vector3)`
- `add_item(name: String, density: float, min_scale: float, max_scale: float) -> int`
- `debug_dump_as_scene(fpath: String)`
- `debug_get_block_count() -> int`
- `debug_get_block_infos(world_position: Vector3, item_id: int) -> Dictionary`
- `debug_get_draw_flag(flag: int) -> bool`
- `debug_get_instance_counts() -> Dictionary`
- `debug_is_draw_enabled() -> bool`
- `debug_set_draw_enabled(enabled: bool)`
- `debug_set_draw_flag(flag: int, enabled: bool)`
- `get_collision_update_budget_microseconds() -> int`
- `get_density_multiplier() -> float`
- `get_fading_duration() -> float`
- `get_fading_enabled() -> bool`
- `get_item_count() -> int`
- `get_item_scene(index: int) -> PackedScene`
- `get_library() -> VoxelInstanceLibrary`
- `get_mesh_lod_update_budget_microseconds() -> int`
- `get_streamed_block_count() -> int`
- `get_streamed_instance_count() -> int`
- `get_up_mode() -> int`
- `remove_instances_in_sphere(center: Vector3, radius: float)`
- `scatter_from_buffer(buffer: VoxelBuffer) -> int`
- `scatter_test(count: int) -> int`
- `set_collision_update_budget_microseconds(micros: int)`
- `set_density_multiplier(density_multiplier: float)`
- `set_fading_duration(duration: float)`
- `set_fading_enabled(enabled: bool)`
- `set_item_mesh(index: int, mesh: Mesh)`
- `set_item_scene(index: int, scene: PackedScene)`
- `set_library(library: VoxelInstanceLibrary)`
- `set_mesh_lod_update_budget_microseconds(micros: int)`
- `set_seed(seed: int)`
- `set_up_mode(mode: int)`
- `sync_stream() -> int`

**Properties**

- `collision_update_budget_microseconds: int` = 500
- `density_multiplier: float` = 1.0
- `fading_duration: float` = 0.3
- `fading_enabled: bool` = false
- `library: VoxelInstanceLibrary` = null
- `mesh_lod_update_budget_microseconds: int` = 500
- `up_mode: int` = 0

**Constants**

`DEBUG_DRAW_ALL_BLOCKS = 0`, `DEBUG_DRAW_EDITED_BLOCKS = 1`, `DEBUG_DRAW_FLAGS_COUNT = 2`, `MAX_LOD = 8`, `UP_MODE_POSITIVE_Y = 0`, `UP_MODE_SPHERE = 1`

**This port's own:** `_body_released(block: Vector3i, lod: int, item_index: int, position: Vector3)`, `add_item(name: String, density: float, min_scale: float, max_scale: float) -> int`, `get_density_multiplier() -> float`, `get_item_count() -> int`, `get_item_scene(index: int) -> PackedScene`, `get_streamed_block_count() -> int`, `get_streamed_instance_count() -> int`, `scatter_from_buffer(buffer: VoxelBuffer) -> int`, `scatter_test(count: int) -> int`, `set_density_multiplier(density_multiplier: float)`, `set_item_mesh(index: int, mesh: Mesh)`, `set_item_scene(index: int, scene: PackedScene)`, `set_seed(seed: int)`, `sync_stream() -> int`, `density_multiplier`


### VoxelInstanceLibrary

Inherits `Resource`. **Complete**: it has every member upstream gives it.

The items an instancer places, by id.

**Methods**

- `_get_data() -> Array`
- `_get_selected_item() -> Resource`
- `_set_data(data: Array)`
- `_set_selected_item(item: Resource)`
- `add_item(id: int, item: Resource)`
- `add_named_item(name: String, density: float, min_scale: float, max_scale: float, snap_to_normal: bool) -> int`
- `clear()`
- `find_item_by_name(name: String) -> int`
- `get_all_item_ids() -> PackedInt32Array`
- `get_item(id: int) -> Resource`
- `get_item_count() -> int`
- `is_empty() -> bool`
- `remove_item(id: int)`

**Properties**

- `_data: Array` = `[0]` *(saved, not in the inspector)*
- `_selected_item: Resource` = null *(inspector only, not saved)*

**Constants**

`MAX_ID = 65535`

**This port's own:** `add_named_item(name: String, density: float, min_scale: float, max_scale: float, snap_to_normal: bool) -> int`, `get_item_count() -> int`, `is_empty() -> bool`


### VoxelInstanceLibraryItem

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

The settings every item of a library has: how dense, how large, how it sits on the ground.

**Methods**

- `get_average_scale() -> float`
- `get_density() -> float`
- `get_floating_sdf_offset_along_normal() -> float`
- `get_floating_sdf_threshold() -> float`
- `get_generator() -> Resource`
- `get_item_name() -> String`
- `get_lod_index() -> int`
- `get_max_scale() -> float`
- `get_min_scale() -> float`
- `get_scale_range() -> float`
- `get_snap_to_normal() -> bool`
- `is_disabled() -> bool`
- `is_persistent() -> bool`
- `set_density(density: float)`
- `set_floating_sdf_offset_along_normal(offset: float)`
- `set_floating_sdf_threshold(threshold: float)`
- `set_generator(generator: Resource)`
- `set_item_name(name: String)`
- `set_lod_index(index: int)`
- `set_max_scale(scale: float)`
- `set_min_scale(scale: float)`
- `set_persistent(persistent: bool)`
- `set_snap_to_normal(enabled: bool)`

**Properties**

- `density: float` = 0.1
- `floating_sdf_offset_along_normal: float` = -0.1
- `floating_sdf_threshold: float` = 0.0
- `generator: Resource` = null
- `lod_index: int` = 0
- `max_scale: float` = 1.2
- `min_scale: float` = 0.8
- `name: String` = ""
- `persistent: bool` = false
- `snap_to_normal: bool` = true

**This port's own:** `get_average_scale() -> float`, `get_density() -> float`, `get_max_scale() -> float`, `get_min_scale() -> float`, `get_scale_range() -> float`, `get_snap_to_normal() -> bool`, `is_disabled() -> bool`, `set_density(density: float)`, `set_max_scale(scale: float)`, `set_min_scale(scale: float)`, `set_snap_to_normal(enabled: bool)`, `density`, `max_scale`, `min_scale`, `snap_to_normal`


### VoxelInstanceLibraryMultiMeshItem

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

An item drawn as a `MultiMesh`, with meshes of several levels of detail and the colliders of its instances.

**Methods**

- `_get_mesh_lod0() -> Mesh`
- `_get_mesh_lod0_distance_ratio() -> float`
- `_get_mesh_lod1() -> Mesh`
- `_get_mesh_lod1_distance_ratio() -> float`
- `_get_mesh_lod2() -> Mesh`
- `_get_mesh_lod2_distance_ratio() -> float`
- `_get_mesh_lod3() -> Mesh`
- `_get_mesh_lod3_distance_ratio() -> float`
- `_get_mesh_lod_distance_ratios() -> PackedFloat32Array`
- `_on_instance_removed(instancer: VoxelInstancer, transform: Transform3D)`
- `_set_mesh_lod0(mesh: Mesh)`
- `_set_mesh_lod0_distance_ratio(ratio: float)`
- `_set_mesh_lod1(mesh: Mesh)`
- `_set_mesh_lod1_distance_ratio(ratio: float)`
- `_set_mesh_lod2(mesh: Mesh)`
- `_set_mesh_lod2_distance_ratio(ratio: float)`
- `_set_mesh_lod3(mesh: Mesh)`
- `_set_mesh_lod3_distance_ratio(ratio: float)`
- `_set_mesh_lod_distance_ratios(ratios: PackedFloat32Array)`
- `get_average_scale() -> float`
- `get_cast_shadows_setting() -> int`
- `get_collider_group_names() -> Array`
- `get_collision_distance() -> float`
- `get_collision_layer() -> int`
- `get_collision_mask() -> int`
- `get_collision_shapes() -> Array`
- `get_density() -> float`
- `get_floating_sdf_offset_along_normal() -> float`
- `get_floating_sdf_threshold() -> float`
- `get_generator() -> Resource`
- `get_gi_mode() -> int`
- `get_hide_beyond_max_lod() -> bool`
- `get_item_name() -> String`
- `get_lod_index() -> int`
- `get_material_override() -> Material`
- `get_max_scale() -> float`
- `get_mesh(mesh_lod_index: int) -> Mesh`
- `get_mesh_lod_distance_ratio(mesh_lod_index: int) -> float`
- `get_min_scale() -> float`
- `get_removal_behavior() -> int`
- `get_removal_scene() -> PackedScene`
- `get_render_layer() -> int`
- `get_scale_range() -> float`
- `get_scene() -> PackedScene`
- `get_snap_to_normal() -> bool`
- `is_disabled() -> bool`
- `is_persistent() -> bool`
- `set_cast_shadows_setting(mode: int)`
- `set_collider_group_names(names: Array)`
- `set_collision_distance(distance: float)`
- `set_collision_layer(collision_layer: int)`
- `set_collision_mask(collision_mask: int)`
- `set_collision_shapes(shape_infos: Array)`
- `set_density(density: float)`
- `set_floating_sdf_offset_along_normal(offset: float)`
- `set_floating_sdf_threshold(threshold: float)`
- `set_generator(generator: Resource)`
- `set_gi_mode(mode: int)`
- `set_hide_beyond_max_lod(enabled: bool)`
- `set_item_name(name: String)`
- `set_lod_index(index: int)`
- `set_material_override(material: Material)`
- `set_max_scale(scale: float)`
- `set_mesh(mesh: Mesh, mesh_lod_index: int)`
- `set_mesh_lod_distance_ratio(mesh_lod_index: int, ratio: float)`
- `set_min_scale(scale: float)`
- `set_persistent(persistent: bool)`
- `set_removal_behavior(behavior: int)`
- `set_removal_scene(scene: PackedScene)`
- `set_render_layer(render_layer: int)`
- `set_scene(scene: PackedScene)`
- `set_snap_to_normal(enabled: bool)`
- `setup_from_template(node: Node)`

**Properties**

- `_mesh_lod_distance_ratios: PackedFloat32Array` = PackedFloat32Array(0.2, 0.35, 0.6, 1) *(saved, not in the inspector)*
- `cast_shadow: int` = 1
- `collision_distance: float` = -1.0
- `collision_layer: int` = 1
- `collision_mask: int` = 1
- `collision_shapes: Array` = `[]`
- `density: float` = 0.1
- `floating_sdf_offset_along_normal: float` = -0.1
- `floating_sdf_threshold: float` = 0.0
- `generator: Resource` = null
- `gi_mode: int` = 1
- `hide_beyond_max_lod: bool` = false
- `lod_index: int` = 0
- `material_override: Material` = null
- `max_scale: float` = 1.2
- `mesh: Mesh` = null
- `mesh_lod0_distance_ratio: float` = 0.2 *(inspector only, not saved)*
- `mesh_lod1: Mesh` = null
- `mesh_lod1_distance_ratio: float` = 0.35 *(inspector only, not saved)*
- `mesh_lod2: Mesh` = null
- `mesh_lod2_distance_ratio: float` = 0.6 *(inspector only, not saved)*
- `mesh_lod3: Mesh` = null
- `mesh_lod3_distance_ratio: float` = 1.0 *(inspector only, not saved)*
- `min_scale: float` = 0.8
- `name: String` = ""
- `persistent: bool` = false
- `removal_behavior: int` = 0
- `removal_scene: PackedScene` = null
- `render_layer: int` = 1
- `scene: PackedScene` = null
- `snap_to_normal: bool` = true

**Constants**

`MAX_MESH_LODS = 4`, `REMOVAL_BEHAVIOR_CALLBACK = 2`, `REMOVAL_BEHAVIOR_INSTANTIATE = 1`, `REMOVAL_BEHAVIOR_NONE = 0`

**This port's own:** `get_average_scale() -> float`, `get_density() -> float`, `get_max_scale() -> float`, `get_mesh_lod_distance_ratio(mesh_lod_index: int) -> float`, `get_min_scale() -> float`, `get_scale_range() -> float`, `get_snap_to_normal() -> bool`, `is_disabled() -> bool`, `set_density(density: float)`, `set_max_scale(scale: float)`, `set_mesh_lod_distance_ratio(mesh_lod_index: int, ratio: float)`, `set_min_scale(scale: float)`, `set_snap_to_normal(enabled: bool)`, `density`, `max_scale`, `min_scale`, `snap_to_normal`


### VoxelInstanceLibrarySceneItem

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

An item that is a scene, instantiated once per instance.

**Methods**

- `get_average_scale() -> float`
- `get_density() -> float`
- `get_floating_sdf_offset_along_normal() -> float`
- `get_floating_sdf_threshold() -> float`
- `get_generator() -> Resource`
- `get_item_name() -> String`
- `get_lod_index() -> int`
- `get_max_scale() -> float`
- `get_min_scale() -> float`
- `get_scale_range() -> float`
- `get_scene() -> PackedScene`
- `get_snap_to_normal() -> bool`
- `is_disabled() -> bool`
- `is_persistent() -> bool`
- `set_density(density: float)`
- `set_floating_sdf_offset_along_normal(offset: float)`
- `set_floating_sdf_threshold(threshold: float)`
- `set_generator(generator: Resource)`
- `set_item_name(name: String)`
- `set_lod_index(index: int)`
- `set_max_scale(scale: float)`
- `set_min_scale(scale: float)`
- `set_persistent(persistent: bool)`
- `set_scene(scene: PackedScene)`
- `set_snap_to_normal(enabled: bool)`

**Properties**

- `density: float` = 0.1
- `floating_sdf_offset_along_normal: float` = -0.1
- `floating_sdf_threshold: float` = 0.0
- `generator: Resource` = null
- `lod_index: int` = 0
- `max_scale: float` = 1.2
- `min_scale: float` = 0.8
- `name: String` = ""
- `persistent: bool` = false
- `scene: PackedScene` = null
- `snap_to_normal: bool` = true

**This port's own:** `get_average_scale() -> float`, `get_density() -> float`, `get_max_scale() -> float`, `get_min_scale() -> float`, `get_scale_range() -> float`, `get_snap_to_normal() -> bool`, `is_disabled() -> bool`, `set_density(density: float)`, `set_max_scale(scale: float)`, `set_min_scale(scale: float)`, `set_snap_to_normal(enabled: bool)`, `density`, `max_scale`, `min_scale`, `snap_to_normal`


### VoxelInstancerRigidBody

Inherits `RigidBody3D`. **Complete**: it has every member upstream gives it.

The collider a `VoxelInstancer` makes for an instance whose item has collision shapes: a rigid body held still, with a `CollisionShape3D` per shape. Freeing it removes the instance.

**Methods**

- `get_library_item_id() -> int`
- `queue_free_and_notify_instancer()`


### VoxelInstanceComponent

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A component of a spawned instance. Upstream gives it no members; here it keeps whether the instance is visible.

**Methods**

- `is_visible() -> bool`
- `set_visible(v: bool)`

**This port's own:** `is_visible() -> bool`, `set_visible(v: bool)`


## Modifiers

### VoxelModifier

Inherits `Node3D`. **Complete**: it has every member upstream gives it.

The base of the modifiers: `operation` and `smoothness`. The kinds are its siblings here and carry both themselves.

**Methods**

- `get_category() -> String`
- `get_operation() -> int`
- `get_smoothness() -> float`
- `set_operation(operation: int)`
- `set_smoothness(smoothness: float)`

**Properties**

- `operation: int` = 0
- `smoothness: float` = 0.0

**Constants**

`OPERATION_ADD = 0`, `OPERATION_REMOVE = 1`

**This port's own:** `get_category() -> String`


### VoxelModifierSphere

Inherits `Node3D`. **Complete**: it has every member upstream gives it.

Adds or removes a sphere where it is placed, as a child of a `VoxelLodTerrain`.

**Methods**

- `apply_to_buffer(buffer: RefCounted, origin_x: float, origin_y: float, origin_z: float) -> int`
- `get_operation() -> int`
- `get_radius() -> float`
- `get_smoothness() -> float`
- `set_operation(operation: int)`
- `set_radius(radius: float)`
- `set_smoothness(smoothness: float)`

**Properties**

- `operation: int` = 0
- `radius: float` = 10.0
- `smoothness: float` = 0.0

**Constants**

`OPERATION_ADD = 0`, `OPERATION_REMOVE = 1`

**This port's own:** `apply_to_buffer(buffer: RefCounted, origin_x: float, origin_y: float, origin_z: float) -> int`


### VoxelModifierMesh

Inherits `Node3D`. **Complete**: it has every member upstream gives it.

Adds or removes the shape of a mesh baked with `VoxelMeshSDF`.

**Methods**

- `apply_to_buffer(buffer: RefCounted, origin_x: float, origin_y: float, origin_z: float) -> int`
- `get_isolevel() -> float`
- `get_mesh_sdf() -> VoxelMeshSDF`
- `get_operation() -> int`
- `get_smoothness() -> float`
- `set_isolevel(isolevel: float)`
- `set_mesh_sdf(mesh_sdf: VoxelMeshSDF)`
- `set_operation(operation: int)`
- `set_smoothness(smoothness: float)`

**Properties**

- `isolevel: float` = 0.0
- `mesh_sdf: VoxelMeshSDF` = null
- `operation: int` = 0
- `smoothness: float` = 0.0

**Constants**

`OPERATION_ADD = 0`, `OPERATION_REMOVE = 1`

**This port's own:** `apply_to_buffer(buffer: RefCounted, origin_x: float, origin_y: float, origin_z: float) -> int`


### VoxelMeshSDF

Inherits `Resource`. **Complete**: it has every member upstream gives it.

A mesh baked into a signed distance field, for `VoxelModifierMesh` and the `do_mesh` of a tool.

**Methods**

- `_get_data() -> Dictionary`
- `_poll_bake()`
- `_set_data(data: Dictionary)`
- `bake()`
- `bake_async(scene_tree: SceneTree)`
- `debug_check_sdf(mesh: Mesh) -> Array`
- `get_aabb() -> AABB`
- `get_bake_mode() -> int`
- `get_cell_count() -> int`
- `get_margin_ratio() -> float`
- `get_mesh() -> Mesh`
- `get_partition_subdiv() -> int`
- `get_voxel_buffer() -> VoxelBuffer`
- `is_baked() -> bool`
- `is_baking() -> bool`
- `is_boundary_sign_fix_enabled() -> bool`
- `set_bake_mode(mode: int)`
- `set_boundary_sign_fix_enabled(enabled: bool)`
- `set_cell_count(count: int)`
- `set_margin_ratio(ratio: float)`
- `set_mesh(mesh: Mesh)`
- `set_partition_subdiv(subdiv: int)`

**Properties**

- `_data: Dictionary` = {} *(saved, not in the inspector)*
- `bake_mode: int` = 1
- `boundary_sign_fix_enabled: bool` = true
- `cell_count: int` = 64
- `margin_ratio: float` = 0.25
- `mesh: Mesh` = null
- `partition_subdiv: int` = 32

**Signals**

- `baked()`

**Constants**

`BAKE_MODE_ACCURATE_NAIVE = 0`, `BAKE_MODE_ACCURATE_PARTITIONED = 1`, `BAKE_MODE_APPROX_FLOODFILL = 3`, `BAKE_MODE_APPROX_INTERP = 2`, `BAKE_MODE_COUNT = 4`

**This port's own:** `_poll_bake()`


## Editing tools and physics

### VoxelTool

Inherits `RefCounted`. **Complete**: it has every member upstream gives it.

The base of the tools. It edits nothing by itself: every brush reports an error when called on it.

**Methods**

- `color_to_u16(color: Color) -> int`
- `color_to_u16_weights(color: Color) -> int`
- `color_to_u32(color: Color) -> int`
- `copy(src_pos: Vector3i, dst_buffer: VoxelBuffer, channels_mask: int, with_metadata: bool)`
- `do_box(begin: Vector3i, end: Vector3i)`
- `do_mesh(mesh_sdf: VoxelMeshSDF, transform: Transform3D, isolevel: float)`
- `do_path(points: PackedVector3Array, radii: PackedFloat32Array)`
- `do_point(pos: Vector3i)`
- `do_sphere(center: Vector3, radius: float)`
- `for_each_voxel_metadata_in_area(voxel_area: AABB, callback: Callable)`
- `get_channel() -> int`
- `get_eraser_value() -> int`
- `get_mode() -> int`
- `get_sdf_scale() -> float`
- `get_sdf_strength() -> float`
- `get_texture_falloff() -> float`
- `get_texture_index() -> int`
- `get_texture_opacity() -> float`
- `get_value() -> int`
- `get_voxel(pos: Vector3i) -> int`
- `get_voxel_f(pos: Vector3i) -> float`
- `get_voxel_metadata(pos: Vector3i)`
- `grow_sphere(sphere_center: Vector3, sphere_radius: float, strength: float)`
- `is_area_editable(box_: AABB) -> bool`
- `normalize_color(color: Color) -> Color`
- `paste(dst_pos: Vector3i, src_buffer: VoxelBuffer, channels_mask: int)`
- `paste_masked(dst_pos: Vector3i, src_buffer: VoxelBuffer, channels_mask: int, mask_channel: int, mask_value: int)`
- `paste_masked_writable_list(position: Vector3i, voxels: VoxelBuffer, channels_mask: int, src_mask_channel: int, src_mask_value: int, dst_mask_channel: int, dst_writable_list: PackedInt32Array)`
- `raycast(origin: Vector3, direction: Vector3, max_distance: float, collision_mask: int) -> VoxelRaycastResult`
- `set_channel(v: int)`
- `set_eraser_value(v: int)`
- `set_mode(m: int)`
- `set_raycast_normal_enabled(enabled: bool)`
- `set_sdf_scale(scale: float)`
- `set_sdf_strength(strength: float)`
- `set_texture_falloff(falloff: float)`
- `set_texture_index(index: int)`
- `set_texture_opacity(opacity: float)`
- `set_value(v: int)`
- `set_voxel(pos: Vector3i, v: int)`
- `set_voxel_f(pos: Vector3i, v: float)`
- `set_voxel_metadata(pos: Vector3i, meta: Variant)`
- `smooth_sphere(sphere_center: Vector3, sphere_radius: float, blur_radius: int)`
- `u16_indices_to_vec4i(e: int) -> Vector4i`
- `u16_weights_to_color(e: int) -> Color`
- `vec4i_to_u16_indices(v: Vector4i) -> int`

**Properties**

- `channel: int` = 0
- `eraser_value: int` = 0
- `mode: int` = 0
- `sdf_scale: float` = 1.0
- `sdf_strength: float` = 1.0
- `texture_falloff: float` = 0.5
- `texture_index: int` = 0
- `texture_opacity: float` = 1.0
- `value: int` = 0

**Constants**

`MODE_ADD = 0`, `MODE_REMOVE = 1`, `MODE_SET = 2`, `MODE_TEXTURE_PAINT = 3`

**This port's own:** `for_each_voxel_metadata_in_area(voxel_area: AABB, callback: Callable)`


### VoxelToolBuffer

Inherits `RefCounted`. **Complete**: it has every member upstream gives it.

The tool of a `VoxelBuffer`, editing it in place.

**Methods**

- `color_to_u16(color: Color) -> int`
- `color_to_u16_weights(color: Color) -> int`
- `color_to_u32(color: Color) -> int`
- `copy(src_pos: Vector3i, dst_buffer: VoxelBuffer, channels_mask: int, with_metadata: bool)`
- `do_box(begin: Vector3i, end: Vector3i)`
- `do_mesh(mesh_sdf: VoxelMeshSDF, transform: Transform3D, isolevel: float)`
- `do_path(points: PackedVector3Array, radii: PackedFloat32Array)`
- `do_point(pos: Vector3i)`
- `do_sphere(center: Vector3, radius: float)`
- `for_each_voxel_metadata_in_area(voxel_area: AABB, callback: Callable)`
- `get_channel() -> int`
- `get_eraser_value() -> int`
- `get_mode() -> int`
- `get_sdf_scale() -> float`
- `get_sdf_strength() -> float`
- `get_texture_falloff() -> float`
- `get_texture_index() -> int`
- `get_texture_opacity() -> float`
- `get_value() -> int`
- `get_voxel(pos: Vector3i) -> int`
- `get_voxel_f(pos: Vector3i) -> float`
- `get_voxel_metadata(pos: Vector3i)`
- `grow_sphere(sphere_center: Vector3, sphere_radius: float, strength: float)`
- `is_area_editable(box_: AABB) -> bool`
- `normalize_color(color: Color) -> Color`
- `paste(dst_pos: Vector3i, src_buffer: VoxelBuffer, channels_mask: int)`
- `paste_masked(dst_pos: Vector3i, src_buffer: VoxelBuffer, channels_mask: int, mask_channel: int, mask_value: int)`
- `paste_masked_writable_list(position: Vector3i, voxels: VoxelBuffer, channels_mask: int, src_mask_channel: int, src_mask_value: int, dst_mask_channel: int, dst_writable_list: PackedInt32Array)`
- `raycast(origin: Vector3, direction: Vector3, max_distance: float, collision_mask: int) -> VoxelRaycastResult`
- `set_channel(v: int)`
- `set_eraser_value(v: int)`
- `set_mode(m: int)`
- `set_raycast_normal_enabled(enabled: bool)`
- `set_sdf_scale(scale: float)`
- `set_sdf_strength(strength: float)`
- `set_texture_falloff(falloff: float)`
- `set_texture_index(index: int)`
- `set_texture_opacity(opacity: float)`
- `set_value(v: int)`
- `set_voxel(pos: Vector3i, v: int)`
- `set_voxel_f(pos: Vector3i, v: float)`
- `set_voxel_metadata(pos: Vector3i, meta: Variant)`
- `smooth_sphere(sphere_center: Vector3, sphere_radius: float, blur_radius: int)`
- `u16_indices_to_vec4i(e: int) -> Vector4i`
- `u16_weights_to_color(e: int) -> Color`
- `vec4i_to_u16_indices(v: Vector4i) -> int`

**Properties**

- `channel: int` = 0
- `eraser_value: int` = 0
- `mode: int` = 0
- `sdf_scale: float` = 1.0
- `sdf_strength: float` = 1.0
- `texture_falloff: float` = 0.5
- `texture_index: int` = 0
- `texture_opacity: float` = 1.0
- `value: int` = 0

**Constants**

`MODE_ADD = 0`, `MODE_REMOVE = 1`, `MODE_SET = 2`, `MODE_TEXTURE_PAINT = 3`

**This port's own:** `for_each_voxel_metadata_in_area(voxel_area: AABB, callback: Callable)`


### VoxelToolTerrain

Inherits `RefCounted`. **Complete**: it has every member upstream gives it.

The tool of a `VoxelTerrain`: every voxel it writes is an edit of the terrain.

**Methods**

- `color_to_u16(color: Color) -> int`
- `color_to_u16_weights(color: Color) -> int`
- `color_to_u32(color: Color) -> int`
- `copy(src_pos: Vector3i, dst_buffer: VoxelBuffer, channels_mask: int, with_metadata: bool)`
- `do_box(begin: Vector3i, end: Vector3i)`
- `do_hemisphere(center: Vector3, radius: float, flat_direction: Vector3, smoothness: float)`
- `do_mesh(mesh_sdf: VoxelMeshSDF, transform: Transform3D, isolevel: float)`
- `do_path(points: PackedVector3Array, radii: PackedFloat32Array)`
- `do_point(pos: Vector3i)`
- `do_sphere(center: Vector3, radius: float)`
- `for_each_voxel_metadata_in_area(voxel_area: AABB, callback: Callable)`
- `get_channel() -> int`
- `get_eraser_value() -> int`
- `get_mode() -> int`
- `get_sdf_scale() -> float`
- `get_sdf_strength() -> float`
- `get_texture_falloff() -> float`
- `get_texture_index() -> int`
- `get_texture_opacity() -> float`
- `get_value() -> int`
- `get_voxel(pos: Vector3i) -> int`
- `get_voxel_f(pos: Vector3i) -> float`
- `get_voxel_metadata(pos: Vector3i)`
- `grow_sphere(sphere_center: Vector3, sphere_radius: float, strength: float)`
- `is_area_editable(box_: AABB) -> bool`
- `normalize_color(color: Color) -> Color`
- `paste(dst_pos: Vector3i, src_buffer: VoxelBuffer, channels_mask: int)`
- `paste_masked(dst_pos: Vector3i, src_buffer: VoxelBuffer, channels_mask: int, mask_channel: int, mask_value: int)`
- `paste_masked_writable_list(position: Vector3i, voxels: VoxelBuffer, channels_mask: int, src_mask_channel: int, src_mask_value: int, dst_mask_channel: int, dst_writable_list: PackedInt32Array)`
- `raycast(origin: Vector3, direction: Vector3, max_distance: float, collision_mask: int) -> VoxelRaycastResult`
- `run_blocky_random_tick(area: AABB, voxel_count: int, callback: Callable, batch_count: int, tags_mask: int)`
- `set_channel(v: int)`
- `set_eraser_value(v: int)`
- `set_mode(m: int)`
- `set_raycast_normal_enabled(enabled: bool)`
- `set_sdf_scale(scale: float)`
- `set_sdf_strength(strength: float)`
- `set_texture_falloff(falloff: float)`
- `set_texture_index(index: int)`
- `set_texture_opacity(opacity: float)`
- `set_value(v: int)`
- `set_voxel(pos: Vector3i, v: int)`
- `set_voxel_f(pos: Vector3i, v: float)`
- `set_voxel_metadata(pos: Vector3i, meta: Variant)`
- `smooth_sphere(sphere_center: Vector3, sphere_radius: float, blur_radius: int)`
- `u16_indices_to_vec4i(e: int) -> Vector4i`
- `u16_weights_to_color(e: int) -> Color`
- `vec4i_to_u16_indices(v: Vector4i) -> int`

**Properties**

- `channel: int` = 0
- `eraser_value: int` = 0
- `mode: int` = 0
- `sdf_scale: float` = 1.0
- `sdf_strength: float` = 1.0
- `texture_falloff: float` = 0.5
- `texture_index: int` = 0
- `texture_opacity: float` = 1.0
- `value: int` = 0

**Constants**

`MODE_ADD = 0`, `MODE_REMOVE = 1`, `MODE_SET = 2`, `MODE_TEXTURE_PAINT = 3`


### VoxelToolLodTerrain

Inherits `RefCounted`. **Complete**: it has every member upstream gives it.

The tool of a `VoxelLodTerrain`.

**Methods**

- `color_to_u16(color: Color) -> int`
- `color_to_u16_weights(color: Color) -> int`
- `color_to_u32(color: Color) -> int`
- `copy(src_pos: Vector3i, dst_buffer: VoxelBuffer, channels_mask: int, with_metadata: bool)`
- `do_box(begin: Vector3i, end: Vector3i)`
- `do_graph(graph: VoxelGeneratorGraph, transform: Transform3D, area_size: Vector3)`
- `do_hemisphere(center: Vector3, radius: float, flat_direction: Vector3, smoothness: float)`
- `do_mesh(mesh_sdf: VoxelMeshSDF, transform: Transform3D, isolevel: float)`
- `do_path(points: PackedVector3Array, radii: PackedFloat32Array)`
- `do_point(pos: Vector3i)`
- `do_sphere(center: Vector3, radius: float)`
- `do_sphere_async(center: Vector3, radius: float)`
- `for_each_voxel_metadata_in_area(voxel_area: AABB, callback: Callable)`
- `get_channel() -> int`
- `get_eraser_value() -> int`
- `get_mode() -> int`
- `get_raycast_binary_search_iterations() -> int`
- `get_sdf_scale() -> float`
- `get_sdf_strength() -> float`
- `get_texture_falloff() -> float`
- `get_texture_index() -> int`
- `get_texture_opacity() -> float`
- `get_value() -> int`
- `get_voxel(pos: Vector3i) -> int`
- `get_voxel_f(pos: Vector3i) -> float`
- `get_voxel_f_interpolated(position: Vector3) -> float`
- `get_voxel_metadata(pos: Vector3i)`
- `grow_sphere(sphere_center: Vector3, sphere_radius: float, strength: float)`
- `is_area_editable(box_: AABB) -> bool`
- `normalize_color(color: Color) -> Color`
- `paste(dst_pos: Vector3i, src_buffer: VoxelBuffer, channels_mask: int)`
- `paste_masked(dst_pos: Vector3i, src_buffer: VoxelBuffer, channels_mask: int, mask_channel: int, mask_value: int)`
- `paste_masked_writable_list(position: Vector3i, voxels: VoxelBuffer, channels_mask: int, src_mask_channel: int, src_mask_value: int, dst_mask_channel: int, dst_writable_list: PackedInt32Array)`
- `raycast(origin: Vector3, direction: Vector3, max_distance: float, collision_mask: int) -> VoxelRaycastResult`
- `run_blocky_random_tick(area: AABB, voxel_count: int, callback: Callable, batch_count: int, tags_mask: int)`
- `separate_floating_chunks(box_: AABB, parent_node: Node) -> Array`
- `set_channel(v: int)`
- `set_eraser_value(v: int)`
- `set_mode(m: int)`
- `set_raycast_binary_search_iterations(iterations: int)`
- `set_raycast_normal_enabled(enabled: bool)`
- `set_sdf_scale(scale: float)`
- `set_sdf_strength(strength: float)`
- `set_texture_falloff(falloff: float)`
- `set_texture_index(index: int)`
- `set_texture_opacity(opacity: float)`
- `set_value(v: int)`
- `set_voxel(pos: Vector3i, v: int)`
- `set_voxel_f(pos: Vector3i, v: float)`
- `set_voxel_metadata(pos: Vector3i, meta: Variant)`
- `smooth_sphere(sphere_center: Vector3, sphere_radius: float, blur_radius: int)`
- `stamp_sdf(mesh_sdf: VoxelMeshSDF, transform: Transform3D, isolevel: float, sdf_scale: float)`
- `u16_indices_to_vec4i(e: int) -> Vector4i`
- `u16_weights_to_color(e: int) -> Color`
- `vec4i_to_u16_indices(v: Vector4i) -> int`

**Properties**

- `channel: int` = 0
- `eraser_value: int` = 0
- `mode: int` = 0
- `sdf_scale: float` = 1.0
- `sdf_strength: float` = 1.0
- `texture_falloff: float` = 0.5
- `texture_index: int` = 0
- `texture_opacity: float` = 1.0
- `value: int` = 0

**Constants**

`MODE_ADD = 0`, `MODE_REMOVE = 1`, `MODE_SET = 2`, `MODE_TEXTURE_PAINT = 3`

**This port's own:** `for_each_voxel_metadata_in_area(voxel_area: AABB, callback: Callable)`


### VoxelBoxMover

Inherits `RefCounted`. **Complete**: it has every member upstream gives it.

Tells how far a box-shaped character may move without crossing a voxel box.

**Methods**

- `get_collision_mask() -> int`
- `get_max_step_height() -> float`
- `get_motion(pos: Vector3, motion: Vector3, aabb: AABB, terrain: Node) -> Vector3`
- `has_stepped_up() -> bool`
- `intersects(aabb: AABB, terrain: Object) -> bool`
- `is_step_climbing_enabled() -> bool`
- `set_collision_mask(mask: int)`
- `set_max_step_height(height: float)`
- `set_step_climbing_enabled(enabled: bool)`


### VoxelAStarGrid3D

Inherits `RefCounted`. **Complete**: it has every member upstream gives it.

A* pathfinding for agents walking on blocky terrain.

**Methods**

- `_poll_async_search()`
- `debug_get_visited_positions() -> Array`
- `find_path(from_position: Vector3i, to_position: Vector3i) -> Array`
- `find_path_async(from_position: Vector3i, to_position: Vector3i)`
- `get_region() -> AABB`
- `is_running_async() -> bool`
- `set_region(box_: AABB)`
- `set_terrain(terrain: VoxelTerrain)`

**Signals**

- `async_search_completed(path: Array)`

**This port's own:** `_poll_async_search()`


## Graph and editor helpers

### VoxelGraphNode

Inherits `Resource`. This port's own class, with no counterpart upstream.

The type of a node of a graph.

**Methods**

- `get_node_type() -> String`
- `is_valid_category() -> bool`
- `set_node_type(node_type: String)`

**Properties**

- `node_type: String` = "InputX"


### VoxelGraphConnection

Inherits `Resource`. This port's own class, with no counterpart upstream.

A connection between two ports of a graph.

**Methods**

- `is_self_loop() -> bool`
- `set_connection(src: int, dst: int, src_p: int, dst_p: int)`


### VoxelGraphPreview

Inherits `Resource`. This port's own class, with no counterpart upstream.

The resolution of a preview of a graph.

**Methods**

- `get_resolution() -> int`
- `is_resolution_valid() -> bool`
- `set_resolution(resolution: int)`

**Properties**

- `resolution: int` = 64


### VoxelGraphNodesDocData

Inherits `Resource`. This port's own class, with no counterpart upstream.

A list of documentation entries for the kinds of graph nodes.

**Methods**

- `add_doc() -> int`
- `get_doc_count() -> int`


### VoxelGraphEditorWindow

Inherits `Resource`. This port's own class, with no counterpart upstream.

Whether the window of a graph is open, and whether the graph has unsaved changes.

**Methods**

- `close()`
- `get_is_dirty() -> bool`
- `get_is_open() -> bool`
- `mark_dirty()`
- `mark_saved()`
- `open()`


### ZN_Curve

Inherits `Resource`. This port's own class, with no counterpart upstream.

A curve through points, sampled by `VoxelGeneratorNoise2D` and by graph nodes.

**Methods**

- `get_point_count() -> int`
- `sample(t: float) -> float`
- `set_identity(count: int)`
- `set_points(values: PackedFloat32Array)`


### VoxelVoxLoader

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet.

Loads a `.vox` model of MagicaVoxel.

**Methods**

- `load_from_file(fpath: String, voxels: VoxelBuffer, palette: VoxelColorPalette, dst_channel: int) -> int`
- `supports_extension(ext: String) -> bool`

**This port's own:** `supports_extension(ext: String) -> bool`


### VoxelAboutWindow

Inherits `Resource`. This port's own class, with no counterpart upstream.

The version the about window shows.

**Methods**

- `get_version() -> String`


### VoxelEditorCameraCache

Inherits `RefCounted`. This port's own class, with no counterpart upstream.

Remembers one camera position for the editor.

**Methods**

- `get_x() -> float`
- `get_y() -> float`
- `get_z() -> float`
- `has_cached() -> bool`
- `store(x: float, y: float, z: float)`


## Other

### VoxelGeneratorScript

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet. Only in a build with the cargo feature `script-callbacks`, `cargo build -p voxel-gdext --features script-callbacks`: the feature guards every call from a script, so a plain build leaves it out.

(No description yet: `VoxelGeneratorScript`.)

**Methods**

- `_generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3i, lod: int)`
- `_get_used_channels_mask() -> int`

**Not in this port yet:** `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`


### VoxelStreamScript

Inherits `Resource`. **Partial**: some of what upstream gives it is not here yet. Only in a build with the cargo feature `script-callbacks`, `cargo build -p voxel-gdext --features script-callbacks`: the feature guards every call from a script, so a plain build leaves it out.

(No description yet: `VoxelStreamScript`.)

**Methods**

- `_get_used_channels_mask() -> int`
- `_load_voxel_block(out_buffer: VoxelBuffer, position_in_blocks: Vector3i, lod: int) -> int`
- `_save_voxel_block(buffer: VoxelBuffer, position_in_blocks: Vector3i, lod: int)`
- `flush()`
- `get_block_size() -> Vector3`
- `get_compression_mode() -> int`
- `get_save_generator_output() -> bool`
- `set_compression_mode(mode: int)`
- `set_save_generator_output(enabled: bool)`

**Properties**

- `compression_mode: int` = 1
- `save_generator_output: bool` = false

**Constants**

`RESULT_BLOCK_FOUND = 2`, `RESULT_BLOCK_NOT_FOUND = 1`, `RESULT_ERROR = 0`

**Not in this port yet:** `get_used_channels_mask() -> int`, `load_voxel_block(out_buffer: VoxelBuffer, block_position: Vector3i, lod_index: int) -> int`, `save_voxel_block(buffer: VoxelBuffer, block_position: Vector3i, lod_index: int)`
