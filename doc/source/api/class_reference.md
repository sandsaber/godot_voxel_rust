# Class reference

This page lists every Godot class exposed by the Rust port's GDExtension (`voxel-gdext`, 79 classes). Class names are the canonical upstream names: where a Rust binding struct carries `rename = X` in its `#[class(...)]` attribute, the Godot-visible name is `X`. The `GD` suffix seen in the Rust source (e.g. `VoxelBufferGD`) is internal to the binding crate only and never appears in GDScript or the editor. Structs without a `rename` (e.g. `VoxelTerrain`) keep their struct name as-is. Properties are `#[var]` fields plus `get_*`/`set_*` `#[func]` pairs; methods are the remaining `#[func]`s. Types use the binding's signatures (`i32`, `i64`, `f32`, `f64`, `bool`, `GString`, `PackedByteArray`, `Gd<...>`, etc.). Classes marked "*Stub: not equivalent to the upstream C++ class.*" are minimal facades with an invented functional API, not full ports.

## Core storage & tools

### VoxelBuffer

Inherits: `RefCounted`

A buffer of voxel data exposing basic per-channel voxel read/write, fill and clear to GDScript.

**Methods**

- `create(size_x: i32, size_y: i32, size_z: i32)`
- `set_voxel(x: i32, y: i32, z: i32, channel: i32, value: i64)`
- `get_voxel(x: i32, y: i32, z: i32, channel: i32) -> i64`
- `get_size_x() -> i32`
- `get_size_y() -> i32`
- `get_size_z() -> i32`
- `fill_channel(channel: i32, value: i64)`
- `clear_channel(channel: i32, value: i64)`

### VoxelFormat

Inherits: `Resource`

Channel depth configuration for a `VoxelBuffer`; maps each of the 8 channels to a bit depth (8/16/32/64).

**Methods**

- `set_channel_depth(index: i32, depth: i32)` — `depth`: 0 = Bit8, 1 = Bit16, 2 = Bit32, 3 = Bit64
- `get_channel_depth(index: i32) -> i32` — returns 0–3, or -1 for an invalid index

### VoxelToolBuffer

Inherits: `RefCounted`

A voxel editing tool over an owned `VoxelBuffer`, providing sphere, box and single-voxel edits on a selected channel.

**Methods**

- `create_buffer(size_x: i32, size_y: i32, size_z: i32)`
- `set_channel(channel: i32)`
- `do_sphere(cx: f64, cy: f64, cz: f64, radius: f64, mode: i32, value: i64)` — `mode`: 0 = Add, 1 = Remove, 2 = Set
- `do_box(min_x: i32, min_y: i32, min_z: i32, max_x: i32, max_y: i32, max_z: i32, mode: i32, value: i64)`
- `set_voxel(x: i32, y: i32, z: i32, value: i64)`
- `get_voxel(x: i32, y: i32, z: i32) -> i64`

### VoxelToolTerrain

Returned by `VoxelTerrain.get_voxel_tool()` / `VoxelLodTerrain.get_voxel_tool()`. Live editing tool bound to the terrain core; edits are batched per overlapping data block.

- `do_sphere(center: Vector3, radius: f32, mode: i32)` — use `VoxelToolTerrain.MODE_ADD` / `MODE_REMOVE` constants (upstream is `do_sphere(position, radius)` with a `mode` property; ours takes the mode inline)
- `do_box(min: Vector3i, max: Vector3i, mode: i32)`
- `do_hemisphere(center: Vector3, radius: f32, flat_direction: Vector3, smoothness: f32, mode: i32)`
- `do_smooth(center: Vector3, radius: f32, blur_radius: i32)`
- `do_paste(position: Vector3i, buffer: VoxelBuffer, channel_mask: i32)` — pastes channels and per-voxel metadata (upstream argument order)
- `set_voxel(position: Vector3i, value: i64)`
- `get_value() -> i64` — value used by Set-mode operations
- `set_seed(seed: i64)` / `get_seed()` — random-tick draw seed
- `set_voxel_metadata(position: Vector3i, value: Variant)` / `get_voxel_metadata(position: Vector3i) -> Variant`
- `for_each_voxel_metadata_in_area(aabb: Aabb, callback: Callable)`
- `run_blocky_random_tick(aabb: Aabb, count: i32, callback: Callable, batch_count: i32, tags_mask: i32)`

### VoxelBlockSerializer

Inherits: `RefCounted`

Utility for serializing/deserializing voxel blocks to/from bytes, plain (block format v4) and LZ4-compressed.

**Methods**

- `create_buffer(sx: i32, sy: i32, sz: i32)`
- `set_voxel(x: i32, y: i32, z: i32, channel: i32, value: i64)`
- `get_voxel(x: i32, y: i32, z: i32, channel: i32) -> i64`
- `serialize() -> PackedByteArray`
- `deserialize(data: PackedByteArray) -> bool`
- `serialize_compressed() -> PackedByteArray`
- `decompress_and_deserialize(data: PackedByteArray) -> bool`

### VoxelCompressedData

Inherits: `RefCounted`

Compressed voxel data envelope (None / LZ4 big-endian / LZ4), as used by region files.

**Properties**

- `compression_mode: i32` — 0 = None, 1 = Lz4Be, 2 = Lz4

**Methods**

- `compress_bytes(data: PackedByteArray) -> PackedByteArray`
- `decompress_bytes(data: PackedByteArray) -> PackedByteArray`

## Terrain & viewers

### VoxelNode

Inherits: `Node3D`

The base upstream gives its terrain nodes. gdext classes cannot inherit each other, so `VoxelTerrain` and `VoxelLodTerrain` are registered as its siblings, each carrying these members itself, and there they work. A `VoxelNode` of its own holds no voxels: it keeps its properties, `get_voxel_tool` answers `null`, and `convert_to_nodes` answers `null` with an error, as upstream does.

**Properties**

- `generator: Resource`, `mesher: Resource`, `stream: Resource`, `format: VoxelFormat`
- `render_layers_mask: int` (default 1), `gi_mode: int` (a `GeometryInstance3D.GIMode`, disabled by default), `cast_shadow: int` (a `ShadowCastingSetting`, on by default): the look of the meshes. Their accessors are `get_render_layers_mask`/`set_render_layers_mask`, `get_gi_mode`/`set_gi_mode` and `get_shadow_casting`/`set_shadow_casting`.
- `auto_load: bool`, `max_view_distance: int`

**Methods**

- `get_voxel_tool() -> VoxelTool`: `null` here
- `save_modified_blocks() -> VoxelSaveCompletionTracker`: complete at once, there is nothing to save
- `convert_to_nodes(flags) -> Node3D`: `null` here. The terrains build the nodes.
- `is_streaming() -> bool`, `get_view_distance_blocks() -> int`

**Constants**

- `NODE_CONVERSION_INCLUDE_INSTANCER = 1`, `NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS = 2`, `NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES = 4`: what `convert_to_nodes` brings beyond the shown blocks. The terrains bind them too.

### VoxelTerrain

Inherits: `Node3D`

The terrain of one level of detail. Around each `VoxelViewer` child it loads data blocks of 16³ voxels, meshes them with its mesher (transvoxel by default), and shows one `MeshInstance3D` per mesh block, with a `StaticBody3D` for its collider. In the editor a viewer makes it stream only with `enabled_in_editor`.

**Properties**

- `generator: Resource`, `mesher: Resource`, `stream: Resource`
- `bounds: AABB`: the volume it streams within
- `max_view_distance: int`: the limit of its viewers
- `lod_count: int`: 1
- `mesh_block_size: int`: 16. `set_mesh_block_size` keeps it: this port meshes blocks of the data block size, where upstream also takes 32.
- `material_override: Material`
- `generate_collisions: bool`: on by default. `collision_layer`, `collision_mask` and `collision_margin` go to every collider.
- `render_layers_mask: int`, `gi_mode: int`, `cast_shadow: int`: the look of every mesh block, as it is created and when changed.
- `automatic_loading_enabled: bool`
- `area_edit_notification_enabled: bool`, `block_enter_notification_enabled: bool`: see the virtual methods
- `debug_draw_enabled`, `debug_draw_volume_bounds`, `debug_draw_visual_and_collision_blocks`, `debug_draw_voxel_metadata`: the debug draw, below
- `debug_draw_shadow_occluders`: kept, not honored, as no shadow occluders are generated
- `use_gpu_generation`: refused with an error, the GPU path being deferred

**Debug draw**

With `debug_draw_enabled` (or `debug_set_draw_enabled`), a child `__voxel_debug_draw` draws lines, and turning it off takes them away. Each flag adds its boxes, with `debug_set_draw_flag(flag, enabled)` and `debug_get_draw_flag(flag)`: the bounds of the volume, one box per block that has a mesh or a collider (yellow when it has both, green for the mesh alone, red for the collider alone, black for a block loaded with neither), and one unit box per voxel that has metadata.

**Methods**

- `get_voxel_tool() -> VoxelToolTerrain`
- `get_statistics() -> Dictionary`: the upstream keys, among them `updated_blocks`, `blocks_loaded`, `blocks_unloaded`, `meshes_built`, `meshes_dropped`
- `get_mesh_block_count() -> int`, `get_mesh_block_locations() -> PackedInt32Array` (`[x, y, z, lod]` per block), `get_mesh_revision() -> int`
- `get_data_block_size() -> int`, `voxel_to_data_block(voxel_pos) -> Vector3i`, `data_block_to_voxel(block_pos) -> Vector3i`
- `has_data_block(block_position) -> bool`, `try_set_block_data(position, voxels) -> bool`
- `is_area_meshed(area_in_voxels) -> bool`: whether meshing went through every block of the area. An empty area counts as meshed.
- `save_block(position)`, `save_modified_blocks() -> VoxelSaveCompletionTracker`, `flush_pending_saves() -> bool`
- `get_viewer_network_peer_ids_in_area(area_origin, area_size) -> PackedInt32Array`: the `network_peer_id` of each viewer whose reach meets the area, in the terrain's voxel space
- `convert_to_nodes(flags) -> Node3D`: the terrain as plain nodes, not in any tree. A `Node3D` with the name and transform of the terrain holds a `MeshInstance3D` per shown block, named `Block_{x}_{y}_{z}`, with the look of the terrain. The `NODE_CONVERSION_INCLUDE_*` flags bring the hidden blocks, the material, and what a child `VoxelInstancer` shows.
- `set_voxel_sdf(world_x, world_y, world_z, value) -> bool`, `get_voxel_sdf(world_x, world_y, world_z) -> float`
- `raycast(origin_x, origin_y, origin_z, dir_x, dir_y, dir_z, max_distance) -> PackedFloat32Array`: `[x, y, z, hit]` in the terrain's voxel space, with `hit` 1.0 on a hit
- `get_bounds() -> AABB`, `set_bounds(bounds)`
- `_on_area_edited(area_origin, area_size)`, `_on_data_block_entered(info: VoxelDataBlockEnterInfo)`: virtual. The first runs for each edit when `area_edit_notification_enabled`. The second runs for each data block the terrain loads when `block_enter_notification_enabled`, and otherwise for each block entering the reach of a viewer with `requires_data_block_notifications`.

**Signals**

- `block_loaded(position: Vector3i)`, `block_unloaded(position: Vector3i)`, `mesh_block_entered(position: Vector3i)`, `mesh_block_exited(position: Vector3i)`

**Constants**

- `DEBUG_DRAW_VOLUME_BOUNDS = 0`, `DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS = 1`, `DEBUG_DRAW_VOXEL_METADATA = 2`, `DEBUG_DRAW_FLAGS_COUNT = 3`
- `NODE_CONVERSION_INCLUDE_INSTANCER = 1`, `NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS = 2`, `NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES = 4`

### VoxelLodTerrain

Inherits: `Node3D`

The terrain of several levels of detail: `lod_count` of them, each twice as coarse as the one before, out to `lod_distance` voxels of the last level around each `VoxelViewer` child. Blocks of a level cover 16³ voxels of that level. It meshes with transvoxel by default and shows one `MeshInstance3D` per mesh block, with a `StaticBody3D` for its collider.

**Properties**

- `generator: Resource`, `mesher: Resource`, `stream: Resource`, `material: Material`
- `lod_count: int`, `lod_distance: float`, `secondary_lod_distance: float`, `view_distance: int`, `voxel_bounds: AABB`
- `mesh_block_size: int`: 16
- `generate_collisions: bool`: on by default. `collision_lod_count: int` picks the levels that get colliders, from level 0: 0 for all of them, and a change reaches the blocks shown. `collision_layer`, `collision_mask`, `collision_margin` go to every collider.
- `render_layers_mask: int`, `gi_mode: int`, `cast_shadow: int`: the look of every mesh block.
- `collision_update_delay: int`: how long a block's collider waits, in milliseconds, between two updates, at most 4000. Its meshes still show at once; the collider takes the newest when the delay passed.
- `process_callback: int`: `PROCESS_CALLBACK_IDLE` (default), `PROCESS_CALLBACK_PHYSICS` or `PROCESS_CALLBACK_DISABLED`.
- `debug_draw_enabled` and the `debug_draw_*` flags, below.
- `streaming_system: int`: always `STREAMING_SYSTEM_CLIPBOX`, the only system ported. The legacy octree system is refused with an error.
- `threaded_update_enabled`, `full_load_mode_enabled`, `lod_fade_duration`: refused with an error and kept off, as is `use_gpu_generation`. This port already loads, generates and meshes on threads, and has no shaders.
- `cache_generated_blocks`: kept. Upstream stores it too at the pinned commit, where nothing reads it.
- Kept, not honored, as they need the GPU path: `debug_draw_shadow_occluders` and the `normalmap_*` properties.

**Debug draw**

With `debug_draw_enabled` (or `debug_set_draw_enabled`), a child `__voxel_debug_draw` draws lines, and turning it off takes them away. Each flag adds its boxes, with `debug_set_draw_flag(flag, enabled)` and `debug_get_draw_flag(flag)`: the resident blocks as octree nodes, the bounds of the volume, one box per level of detail around each viewer, one box per edited block, one unit box per voxel with metadata, the bounds of each modifier in blue, and one box per block by what it does, loaded or active. Blocks are yellow when they show a mesh and a collider, green for the mesh alone, red for the collider alone, black when loaded for neither. Two flags linger ten frames and fade to black: `DEBUG_DRAW_MESH_UPDATES` draws a cyan box per mesh an edit rebuilt, `DEBUG_DRAW_EDIT_BOXES` a yellow box per area edited. At most 4096 boxes are drawn.

**Methods**

- `get_voxel_tool() -> VoxelToolLodTerrain`
- `get_statistics() -> Dictionary`, `get_mesh_block_count() -> int`, `get_mesh_block_locations() -> PackedInt32Array` (`[x, y, z, lod]` per block)
- `get_data_block_size() -> int`, `get_data_block_region_extent() -> int`: how far in data blocks, on each side of a viewer, the finest blocks may load
- `is_area_meshed(area_in_voxels, lod_index) -> bool`, `voxel_to_data_block_position(voxel_position, lod_index) -> Vector3i`, `voxel_to_mesh_block_position(voxel_position, lod_index) -> Vector3i`
- `save_modified_blocks() -> VoxelSaveCompletionTracker`, `flush_pending_saves() -> bool`
- `get_process_callback() -> int`, `set_process_callback(mode)`
- `get_collision_update_delay() -> int`, `set_collision_update_delay(delay)`
- `convert_to_nodes(flags) -> Node3D`: as `VoxelTerrain.convert_to_nodes` builds them, with a child `LOD{i}` per level and blocks named `Block_{x}_{y}_{z}_LOD{i}`
- `debug_dump_as_scene(path, include_instancer) -> int`: saves every block of every level, shown or not, as a scene at `path`. `OK` when saved, an `Error` otherwise.
- `debug_get_data_block_count() -> int`, `debug_get_data_block_info(block_pos, lod) -> Dictionary` (`loading_state`)
- `debug_get_mesh_block_count() -> int`, `debug_get_mesh_block_info(block_pos, lod) -> Dictionary` (`loaded`, `meshed`, `visible`, `visual_active`, `collision_active`, `mesh_state`, `transition_mask`, `recomputed_transition_mask`)
- `debug_get_octrees_detailed() -> Array`: `{ "position": Vector3i, "lod": int, "size": int, "visual_active": bool, "collision_active": bool }` per octree node. `get_octree_node_count() -> int`
- `debug_print_sdf_top_down(center, extents) -> Array`: one LA8 image per level, a slice of the signed distance through `center`, `extents.x` by `extents.z` voxels around it, at most 64 per side. Transparent where the block is not loaded.
- `debug_raycast_mesh_block(origin, dir) -> Array`: `{ "position": Vector3i, "lod": int }` per meshed block the world-space ray meets first at its level

**Signals**

- `block_loaded(position: Vector3i)`, `block_unloaded(position: Vector3i)`, `mesh_block_entered(position: Vector3i)`, `mesh_block_exited(position: Vector3i)`

**Constants**

- `DEBUG_DRAW_OCTREE_NODES = 0`, `DEBUG_DRAW_OCTREE_BOUNDS = 1`, `DEBUG_DRAW_MESH_UPDATES = 2`, `DEBUG_DRAW_EDIT_BOXES = 3`, `DEBUG_DRAW_VOLUME_BOUNDS = 4`, `DEBUG_DRAW_EDITED_BLOCKS = 5`, `DEBUG_DRAW_MODIFIER_BOUNDS = 6`, `DEBUG_DRAW_ACTIVE_MESH_BLOCKS = 7`, `DEBUG_DRAW_VIEWER_CLIPBOXES = 8`, `DEBUG_DRAW_LOADED_VISUAL_AND_COLLISION_BLOCKS = 9`, `DEBUG_DRAW_ACTIVE_VISUAL_AND_COLLISION_BLOCKS = 10`, `DEBUG_DRAW_VOXEL_METADATA = 11`, `DEBUG_DRAW_FLAGS_COUNT = 12`
- `PROCESS_CALLBACK_IDLE = 0`, `PROCESS_CALLBACK_PHYSICS = 1`, `PROCESS_CALLBACK_DISABLED = 2`
- `STREAMING_SYSTEM_LEGACY_OCTREE = 0`, `STREAMING_SYSTEM_CLIPBOX = 1`
- `NODE_CONVERSION_INCLUDE_INSTANCER = 1`, `NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS = 2`, `NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES = 4`

### VoxelViewer

Inherits: `Node3D`

Makes the terrain it is a child of load around it: `view_distance` voxels on each side, within the terrain's maximum, `view_distance_vertical_ratio` times that upwards and downwards, and only what it asks for with `requires_visuals` and `requires_collisions`. `network_peer_id` is the network peer it stands for, 0 when it is not networked, told by `VoxelTerrain.get_viewer_network_peer_ids_in_area`. With `requires_data_block_notifications`, the terrain's `_on_data_block_entered` runs for each block entering its reach, with that peer. In the editor it streams the terrain only with `enabled_in_editor`.

**Properties**

- `view_distance: int` (default 128), `view_distance_vertical_ratio: float` (default 1.0)
- `requires_visuals: bool` (default true), `requires_collisions: bool` (default true), `requires_data_block_notifications: bool` (default false)
- `network_peer_id: int` (default 0), `enabled_in_editor: bool` (default false)

**Methods**

- `get_view_distance() -> int`, `set_view_distance(distance)`
- `get_view_distance_vertical_ratio() -> float`, `set_view_distance_vertical_ratio(ratio)`
- `is_requiring_visuals() -> bool`, `set_requires_visuals(enabled)`
- `is_requiring_collisions() -> bool`, `set_requires_collisions(enabled)`
- `is_requiring_data_block_notifications() -> bool`, `set_requires_data_block_notifications(enabled)`
- `get_network_peer_id() -> int`, `set_network_peer_id(id)`
- `is_enabled_in_editor() -> bool`, `set_enabled_in_editor(enabled)`

### VoxelTerrainStats

Inherits: `RefCounted`

Cumulative terrain statistics snapshot emitted by `VoxelTerrain` for debug display.

**Properties**

- `blocks_loaded: i64`
- `blocks_unloaded: i64`
- `meshes_built: i64`
- `meshes_dropped: i64`

### VoxelDataBlockEnterInfo

Inherits: `RefCounted`

What `_on_data_block_entered` receives when a data block enters the area of a `VoxelViewer` or the terrain loads it: the block, its level, whether its voxels were edited, the voxels, and the network peer of the viewer that asked for the notification, 0 when the terrain asks for every block. A block a generator filled does not count as edited.

**Methods**

- `get_position() -> Vector3i`, `get_lod_index() -> int`
- `are_voxels_edited() -> bool`
- `get_voxels() -> VoxelBuffer`
- `get_network_peer_id() -> int`

### VoxelSaveCompletionTracker

Inherits: `RefCounted`

Tracks completion of save operations so scripts can await terrain persistence.

**Methods**

- `mark_pending()`
- `mark_done()`
- `get_pending_count() -> i32`
- `get_is_done() -> bool`

### VoxelRaycastResult

Inherits: `RefCounted`

Result of an SDF voxel raycast: hit position, previous position, distance along the ray and hit normal.

**Properties**

- `hit_x: i32`
- `hit_y: i32`
- `hit_z: i32`
- `prev_x: i32`
- `prev_y: i32`
- `prev_z: i32`
- `distance: f32`
- `normal_x: i32`
- `normal_y: i32`
- `normal_z: i32`

**Methods**

- `did_hit() -> bool`
- `get_hit_position() -> PackedInt32Array`

### VoxelBlockRaycastResult

Inherits: `RefCounted`

Result of a blocky (non-SDF) voxel raycast.

**Properties**

- `voxel_id: i64`
- `hit_x: i32`
- `hit_y: i32`
- `hit_z: i32`

**Methods**

- `did_hit() -> bool`
- `get_hit_position() -> PackedInt32Array`

### VoxelBoxMover

Inherits: `Node3D`

Moves a box through terrain, stamping box edits into a `VoxelBuffer`'s Type channel along the path.

*Stub: not equivalent to the upstream C++ class.* Invented carving-path API; the upstream class is a box-vs-terrain movement utility.

**Properties**

- `box_size: f32` — half-size of the stamping box in voxel units

**Methods**

- `carve_path(buffer: Gd<RefCounted>, origin_x: i32, target_x: i32, target_y: i32, target_z: i32) -> i64` — returns the number of steps stamped, or -1 if `buffer` is not a `VoxelBuffer`

### VoxelAStarGrid3D

Inherits: `RefCounted`

Walkability queries over voxel terrain data.

*Stub: not equivalent to the upstream C++ class.* The pathfinding engine is not ported; only ground-walking walkability checks over a `VoxelBuffer` are provided.

**Methods**

- `is_walkable(buffer: Gd<RefCounted>, x: i32, y: i32, z: i32) -> bool`
- `count_walkable(buffer: Gd<RefCounted>) -> i64`

## Generators

### VoxelGenerator

Inherits: `Resource`

Abstract base resource for voxel generators (subclasses: Waves, Flat, Noise, Heightmap, Graph).

*Stub: not equivalent to the upstream C++ class.* Marker base with a single category getter; no generation API.

**Methods**

- `get_category() -> GString`

### VoxelGeneratorWaves

Inherits: `Resource`

A simple SDF terrain generator producing rolling waves along the X axis.

**Properties**

- `amplitude: f32`
- `frequency: f32`
- `period: f32`

### VoxelGeneratorFlat

Inherits: `Resource`

A flat terrain generator filling the SDF as a horizontal plane at a given height.

**Properties**

- `height: i64`

### VoxelGeneratorNoise

- `seed: int` — generation seed
- `set_frequency(f)` / `set_height_start(f)` / `set_height_range(f)`
- `set_channel(i)` — 0 = TYPE, 1 = SDF (default)
- `noise` — stored but not consumed; configure `seed`/`frequency` directly

Inherits: `Resource`

A 3D noise terrain generator producing caves and overhangs via 3D FastNoiseLite.

**Properties**

- `seed: i64`
- `frequency: f32`
- `height_start: f32`
- `height_range: f32`

### VoxelGeneratorHeightmap

Inherits: `Resource`

A heightmap terrain generator driven by 2D noise, producing rolling hills with controllable seed, frequency and height range.

**Properties**

- `seed: i64`
- `frequency: f32`
- `height_range: f32`

**Methods**

- `sample_height(x: f32, z: f32) -> f32`

### VoxelGeneratorImage

Inherits: `Resource`

A heightmap terrain generator driven by an image: pixel luminance becomes terrain height (`height_start + luminance * height_range`). Writes SDF (smooth) or Type (blocky) data depending on `channel`, so it can drive both transvoxel and cubes terrain.

**Properties**

- `height_range: f32`
- `height_start: f32`
- `channel: i32` — `0` = Type (blocky), `1` = Sdf (smooth)
- `repeat: bool` — tile the image instead of clamping at its edges

**Methods**

- `set_image(image: Gd<Image>) -> bool` — loads heights from a Godot `Image` (Rec. 709 luminance)
- `set_heights(data: PackedByteArray, width: i32, height: i32) -> bool` — loads heights from raw bytes (`0..255`), row-major
- `has_image() -> bool`

### VoxelGeneratorGraph

Inherits: `Resource`

A graph-based terrain generator: build a node graph programmatically, compile it, and let it drive terrain (or sample it standalone).

**Methods**

- `clear_graph()` — remove all nodes from the graph under construction
- `add_node(kind: GString, a: i64, b: i64, c: i64, d: i64, value: f32) -> i64` — append a node (`InputX/Y/Z`, `Constant`, arithmetic, SDF ops, `Noise2D/3D`, `OutputSdf`, …); port arguments are node ids, `-1` = unconnected; returns the new node id or `-1` for an unknown kind
- `get_graph_node_count() -> i32`
- `compile_graph() -> bool` — whether the graph compiles (no cycles / dangling ports)
- `get_graph_json() -> GString`
- `set_graph_json(json: GString)` — parses a compact `{"nodes":[...]}` list (`kind`/`a`/`b`/`c`/`d`/`value`/`expr`); invalid JSON logs an error and keeps the previous graph
- `compile_and_sample(x: f32, y: f32, z: f32) -> f32` — compile the current graph and sample SDF at a world point (`NaN` on failure)
- `sample_sphere_sdf(cx: f32, cy: f32, cz: f32, r: f32, px: f32, py: f32, pz: f32) -> f32` — standalone helper; returns the signed distance (negative = inside), or `NaN` if the graph fails to compile
- `get_node_count() -> i32`
- `compile() -> Dictionary` — `{success, node_id, message}`
- `clear()` — the canonical name of `clear_graph`
- `generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3, lod: int)`
- `debug_analyze_range(min_pos: Vector3, max_pos: Vector3) -> Vector2`
- `raycast_sdf_approx(ray_origin: Vector3, ray_end: Vector3, stride: f64) -> f32`
- `generate_image_from_sdf(im: Image, transform: Transform3D, size: Vector2)`
- `bake_sphere_bumpmap(im: Image, ref_radius: f32, sdf_min: f32, sdf_max: f32)` — height map of the SDF over a sphere, in panorama projection
- `bake_sphere_normalmap(im: Image, ref_radius: f32, strength: f32)` — normal map of the same surface
- `debug_load_waves_preset()`
- `debug_measure_microseconds_per_voxel(use_singular_queries: bool) -> f32`

**Properties**

`debug_block_clipping`, `sdf_clip_threshold`, `subdivision_size`,
`texture_mode`, `use_optimized_execution_map`, `use_subdivision`,
`use_xz_caching` — each with its `get_`/`set_` or `is_`/`set_` pair.

**Constants**

`TEXTURE_MODE_MIXEL4 = 0`, `TEXTURE_MODE_SINGLE = 1`.

**Signals**

`node_name_changed(node_id)` — declared, not emitted yet.

Still missing: `get_main_function()`, which needs `VoxelGraphFunction`.

### VoxelGeneratorMultipass

Inherits: `Resource`

Multipass terrain generator (layered generation with caching).

**Properties**

- `pass_count: i32`

**Methods**

- `generate_layers(buffer: Gd<RefCounted>, layer_height: i32) -> i64` — returns the total voxels set solid, or -1 if `buffer` is not a `VoxelBuffer`

### VoxelGraphFunction

Inherits: `Resource`

A reusable function within the voxel graph editor; compiles a sub-graph and samples it.

**Properties**

- `name: GString` — accessed explicitly through `get_function_name` / `set_function_name`

**Methods**

- `compile_and_sample(px: f32, py: f32, pz: f32) -> f32` — samples a cached unit-sphere SDF function; `NaN` if compile fails

## Streams

### VoxelStream

Inherits: `Resource`

The base upstream gives its streams, with the methods and properties they answer. gdext classes cannot inherit each other, so `VoxelStreamMemory` and `VoxelStreamRegionFiles` are registered as its siblings and carry them themselves. A `VoxelStream` of its own holds no blocks: loading answers `RESULT_BLOCK_NOT_FOUND`, and saving does nothing.

**Properties**

- `compression_mode: int`, `save_generator_output: bool`: kept only here. The streams honor them where they apply.

**Methods**

- `load_voxel_block(out_buffer, block_position, lod_index) -> int`: `RESULT_BLOCK_NOT_FOUND`, as the base holds no blocks
- `save_voxel_block(buffer, block_position, lod_index)`: does nothing
- `get_used_channels_mask() -> int`, `get_block_size() -> Vector3`, `get_category() -> String`, `flush()`

**Constants**

- `RESULT_ERROR = 0`, `RESULT_BLOCK_NOT_FOUND = 1`, `RESULT_BLOCK_FOUND = 2`

### VoxelStreamMemory

Inherits: `Resource`

A stream that keeps voxel blocks in memory, by position and level. `artificial_save_latency_usec` makes every save take that long, to fake a slow drive. With `save_generator_output`, a terrain keeps in the stream each block a generator fills as it loads it, so that it is loaded, not generated again. `compression_mode` is registered, as upstream inherits it, but not honored: this stream keeps its blocks uncompressed.

**Properties**

- `artificial_save_latency_usec: int` (default 0)
- `save_generator_output: bool` (default false)
- `compression_mode: int`: kept, not honored

**Methods**

- `get_block_count() -> int`, `clear()`
- `get_artificial_save_latency_usec() -> int`, `set_artificial_save_latency_usec(latency_usec)`
- `load_voxel_block(out_buffer, block_position, lod_index) -> int`, `save_voxel_block(buffer, block_position, lod_index)`, `flush()`

### VoxelStreamRegionFiles

Inherits: `Resource`

Saves/loads voxel data to `.vxr` region files on disk; assign to `VoxelTerrain.stream` to enable persistence.

**Properties**

- `directory: GString`

### VoxelStreamSQLite

Inherits: `Resource`

SQLite stream configuration.

*Stub: not equivalent to the upstream C++ class.* Only validates the database path extension; no SQLite I/O is implemented.

**Properties**

- `database_path: GString`

**Methods**

- `has_valid_extension() -> bool`

### VoxelVoxLoader

Inherits: `Resource`

MagicaVoxel `.vox` loader support class.

*Stub: not equivalent to the upstream C++ class.* Only reports extension support; actual `.vox` parsing is exposed by `VoxImporterPlugin` instead.

**Methods**

- `supports_extension(ext: GString) -> bool`

## Meshers & models

### VoxelMesher

Inherits: `Resource`

Abstract base resource for voxel meshers (subclasses: Transvoxel, Blocky, Cubes).

*Stub: not equivalent to the upstream C++ class.* Marker base with a padding property and a category getter; no meshing API.

**Properties**

- `padding: i32`

**Methods**

- `get_category() -> GString`

### VoxelMesherTransvoxel

Inherits: `Resource`

Configuration for the transvoxel smooth terrain mesher.

**Properties**

- `sdf_channel: i32`

**Methods**

- `build_vertex_count(buffer: Gd<RefCounted>, lod_hint: bool) -> i64` — returns -1 if `buffer` is not a `VoxelBuffer`
- `build_triangle_count(buffer: Gd<RefCounted>, lod_hint: bool) -> i64`

### VoxelMesherBlocky

Inherits: `Resource`

Configuration for the blocky (Minecraft-style) terrain mesher.

**Properties**

- `bake_occlusion: bool`
- `occlusion_darkness: f32`
- `type_channel: i32`

**Methods**

- `is_baking_occlusion() -> bool`
- `type_channel_index() -> i32`
- `build_vertex_count(buffer: Gd<RefCounted>) -> i64`

### VoxelMesherCubes

Inherits: `Resource`

Configuration for the cubes (greedy mesh) terrain mesher.

**Properties**

- `greedy: bool`
- `color_channel: i32`

**Methods**

- `is_greedy() -> bool`
- `color_channel_index() -> i32`
- `build_vertex_count(buffer: Gd<RefCounted>) -> i64`

### VoxelColorPalette

Inherits: `Resource`

A 256-entry RGBA color palette used by the cubes mesher (8 bits per channel).

**Methods**

- `set_color(index: i32, r: i32, g: i32, b: i32, a: i32)`
- `get_color(index: i32) -> PackedInt32Array` — `[r, g, b, a]`
- `clear()`

### VoxelBlockyLibrary

Inherits: `Resource`

A library of baked blocky models, maintaining the real model table consumed by the blocky mesher.

**Methods**

- `add_solid_model(r: f32, g: f32, b: f32) -> i32`
- `add_model(model: Resource) -> i32` — stores the resource; `get_model` returns the same instance
- `get_model(index: i32) -> Variant`
- `get_model_count() -> i32`
- `is_empty() -> bool`

### VoxelBlockyTypeLibrary

Inherits: `Resource`

A library of blocky types (vs models), used by the type-based blocky mesher.

**Methods**

- `add_color_type(r: f32, g: f32, b: f32, a: f32) -> i32`
- `get_type_count() -> i32`
- `has_type(id: i32) -> bool`

### VoxelBlockyType

Inherits: `Resource`

Defines a single blocky voxel type (model + attributes).

**Properties**

- `name: GString` — accessed explicitly through `get_type_name` / `set_type_name`
- `transparent: bool`
- `solid: bool`

**Methods**

- `is_passable() -> bool`
- `is_opaque_solid() -> bool`

### VoxelBlockyModel

Inherits: `Resource`

A baked blocky model (geometry + AO), part of a blocky library.

**Properties**

- `material_index: i32`

**Methods**

- `has_material() -> bool`

### VoxelBlockyModelCube

Inherits: `Resource`

A cube-shaped blocky model with a solid color.

**Properties**

- `r: f32`
- `g: f32`
- `b: f32`
- `a: f32`

**Methods**

- `is_solid() -> bool`
- `set_color(r: f32, g: f32, b: f32, a: f32)`

### VoxelBlockyModelEmpty

Inherits: `Resource`

An empty (air) blocky model, the sentinel for passable cells.

**Methods**

- `is_air() -> bool`

### VoxelBlockyModelMesh

Inherits: `Resource`

A mesh-based blocky model with optional transparency.

**Properties**

- `r: f32`
- `g: f32`
- `b: f32`
- `transparent: bool`

**Methods**

- `is_transparent() -> bool`
- `set_color(r: f32, g: f32, b: f32)`

### VoxelBlockyModelFluid

Inherits: `Resource`

A fluid blocky model (water/lava) with a fluid level.

**Properties**

- `fluid_level: i32` — 0–8

**Methods**

- `is_fluid() -> bool`

### VoxelBlockyFluid

Inherits: `Resource`

A fluid type for blocky terrain, reporting flow state.

**Properties**

- `flowing: bool`
- `flow_level: i32` — 0–8, 8 = full block

### VoxelBlockyAttribute

Inherits: `Resource`

Base for blocky type attributes (axis, rotation, direction, custom).

**Methods**

- `get_attribute_name() -> GString`

### VoxelBlockyAttributeAxis

Inherits: `Resource`

Axis attribute for blocky types (X/Y/Z).

**Properties**

- `axis: i32` — 0 = X, 1 = Y, 2 = Z

### VoxelBlockyAttributeRotation

Inherits: `Resource`

Rotation attribute for blocky types (degrees, normalized to [0, 360) on read).

**Properties**

- `rotation: i32`

### VoxelBlockyAttributeDirection

Inherits: `Resource`

Direction attribute for blocky types (cardinal direction).

**Methods**

- `get_direction_name() -> GString` — 0 = North, 1 = East, 2 = South, 3 = West

### VoxelBlockyAttributeCustom

Inherits: `Resource`

Custom attribute for blocky types (user-defined data).

**Properties**

- `custom_value: i64`

### VoxelMeshSDF

Inherits: `Resource`

A mesh baked into an SDF volume, for use by mesh-based modifiers.

*Stub: not equivalent to the upstream C++ class.* No mesh baking exists; `sample_sdf` evaluates an axis-aligned box SDF stand-in derived from `extents`.

**Properties**

- `extents: f32`
- `resolution: i32`

**Methods**

- `sample_sdf(x: f32, y: f32, z: f32) -> f32`

## Instancing

### VoxelInstancer

Inherits: `Node3D`

Scatters the items of a `VoxelInstanceLibrary` over a parent `VoxelTerrain` or `VoxelLodTerrain`. See [instancing](../instancing.md) for the behaviour.

**Properties**

- `library: VoxelInstanceLibrary` — the items; without one, the items are those `add_item` made
- `density_multiplier: f32`
- `mesh_lod_update_budget_microseconds: int`

**Methods**

- `get_library() -> VoxelInstanceLibrary`, `set_library(library)`
- `get_density_multiplier() -> f32`, `set_density_multiplier(density_multiplier)`
- `get_mesh_lod_update_budget_microseconds() -> int`, `set_mesh_lod_update_budget_microseconds(micros)`
- `add_item(name: String, density: f64, min_scale: f64, max_scale: f64) -> int` — refused while the node has a library
- `get_item_count() -> int`
- `set_seed(seed: int)`
- `set_item_mesh(index: int, mesh: Mesh)` — for an item made by `add_item`; clears its scene
- `set_item_scene(index: int, scene: PackedScene)` — the scene's `Node3D` root is instantiated per instance; clears the mesh
- `get_item_scene(index: int) -> PackedScene?`
- `scatter_from_buffer(buffer: VoxelBuffer) -> int` — scatters over the buffer's surface and replaces the node's children
- `scatter_test(count: int) -> int`
- `sync_stream() -> int` — brings the instance blocks in step with the parent's mesh blocks; returns the instance count
- `get_streamed_block_count() -> int`
- `get_streamed_instance_count() -> int`
- `debug_get_block_count() -> int`
- `debug_get_instance_counts() -> Dictionary` — `{item id: count}`
- `debug_get_block_infos(world_position: Vector3, item_id: int) -> Dictionary`
- `remove_instances_in_sphere(center: Vector3, radius: f64)`
- `debug_set_draw_enabled(enabled: bool)`, `debug_is_draw_enabled() -> bool` — show or hide the debug draw, a child `MeshInstance3D` of lines drawn through the terrain; off by default
- `debug_set_draw_flag(flag: int, enabled: bool)`, `debug_get_draw_flag(flag: int) -> bool` — `DEBUG_DRAW_ALL_BLOCKS` draws a box around every block the node holds (orange-red when it holds no instance), `DEBUG_DRAW_EDITED_BLOCKS` a box around each block an edit of the terrain built again (green) and each block holding a removal nothing saved (yellow). An unknown flag is refused with an error.
- `debug_dump_as_scene(fpath: String)` — saves what the node shows as a scene: a root named `VoxelInstancerRoot`, one child per MultiMesh item holding a `MultiMeshInstance3D` per block, with the item's mesh, look and instances. Scene items are left out, as upstream does.

**Constants**

`MAX_LOD = 8`, `UP_MODE_POSITIVE_Y = 0`, `UP_MODE_SPHERE = 1`,
`DEBUG_DRAW_ALL_BLOCKS = 0`, `DEBUG_DRAW_EDITED_BLOCKS = 1`,
`DEBUG_DRAW_FLAGS_COUNT = 2`. The `UP_MODE_*` constants are the upstream
ones, kept for scripts; `up_mode` is not implemented.

### VoxelInstanceLibrary

Inherits: `Resource`

A library of items for instancing, kept by id from `0` to `MAX_ID` (`65535`).

**Methods**

- `add_item(id: int, item: Resource)` — the item must be a `VoxelInstanceLibraryItem`, `VoxelInstanceLibraryMultiMeshItem` or `VoxelInstanceLibrarySceneItem`
- `add_named_item(name: String, density: f32, min_scale: f32, max_scale: f32, snap_to_normal: bool) -> int` — makes an item at the lowest free id
- `remove_item(id: int)`, `clear()`
- `get_item(id: int) -> Resource?`, `find_item_by_name(name: String) -> int` — `-1` when not found
- `get_all_item_ids() -> PackedInt32Array`
- `get_item_count() -> int`, `is_empty() -> bool`

gdext cannot make one extension class inherit another, so the kinds of item
are siblings here and the library takes and returns them as `Resource`.

### VoxelInstanceLibraryItem

Inherits: `Resource`

The base of the three kinds of item, and a usable item on its own, drawn as
a MultiMesh of boxes.

**Properties**

- `name: String`
- `density: f32` — probability that a surface point gets an instance, `0..=1`
- `min_scale: f32`, `max_scale: f32`
- `snap_to_normal: bool`
- `floating_sdf_offset_along_normal: f32`, `floating_sdf_threshold: f32`
- `lod_index: int`
- `generator: Resource` — kept; no generator runs in this port yet
- `persistent: bool` — kept; instances are not saved in the stream yet

**Methods**

- `get_item_name() -> String`, `set_item_name(name)`
- `get_density() -> f32`, `set_density(density)`
- `get_min_scale() -> f32`, `set_min_scale(scale)`, `get_max_scale() -> f32`, `set_max_scale(scale)`
- `get_snap_to_normal() -> bool`, `set_snap_to_normal(enabled)`
- `get_floating_sdf_offset_along_normal() -> f32`, `set_floating_sdf_offset_along_normal(offset)`
- `get_floating_sdf_threshold() -> f32`, `set_floating_sdf_threshold(threshold)`
- `get_lod_index() -> int`, `set_lod_index(index)`
- `get_generator() -> Resource`, `set_generator(generator)`
- `is_persistent() -> bool`, `set_persistent(persistent)`
- `get_average_scale() -> f32`, `get_scale_range() -> f32`
- `is_disabled() -> bool`

### VoxelInstanceLibraryMultiMeshItem

Inherits: `Resource`

An item drawn with `MultiMeshInstance3D` nodes, with up to four meshes as
levels of detail. Everything of `VoxelInstanceLibraryItem`, and:

**Properties**

- `mesh: Mesh`, `mesh_lod1: Mesh`, `mesh_lod2: Mesh`, `mesh_lod3: Mesh`
- `mesh_lod0_distance_ratio: f32` … `mesh_lod3_distance_ratio: f32` — defaults `0.2`, `0.35`, `0.6`, `1`
- `material_override: Material`, `render_layer: int`, `cast_shadow: int`, `gi_mode: int`
- `hide_beyond_max_lod: bool`
- `removal_behavior: int`, `removal_scene: PackedScene`
- `scene: PackedScene` — when assigned, the item takes its meshes and look from it

**Methods**

- `get_mesh(mesh_lod_index: int) -> Mesh`, `set_mesh(mesh, mesh_lod_index)`
- `_get_mesh_lod0() -> Mesh` … `_get_mesh_lod3() -> Mesh`, and `_set_mesh_lod0(mesh)` … `_set_mesh_lod3(mesh)`: the accessors of `mesh`, `mesh_lod1`…, under the names upstream binds
- `get_mesh_lod_distance_ratio(mesh_lod_index: int) -> f32`, `set_mesh_lod_distance_ratio(mesh_lod_index, ratio)`
- `_get_mesh_lod0_distance_ratio() -> f32` … and `_set_mesh_lod0_distance_ratio(ratio)` …
- `_get_mesh_lod_distance_ratios() -> PackedFloat32Array`, `_set_mesh_lod_distance_ratios(ratios)`
- `get_material_override() -> Material`, `set_material_override(material)`
- `get_render_layer() -> int`, `set_render_layer(render_layer)`
- `get_cast_shadows_setting() -> int`, `set_cast_shadows_setting(mode)`
- `get_gi_mode() -> int`, `set_gi_mode(mode)`
- `get_hide_beyond_max_lod() -> bool`, `set_hide_beyond_max_lod(enabled)`
- `get_removal_behavior() -> int`, `set_removal_behavior(behavior)`
- `get_removal_scene() -> PackedScene`, `set_removal_scene(scene)`
- `get_scene() -> PackedScene`, `set_scene(scene)`
- `setup_from_template(node: Node)` — takes the meshes and look from the `MeshInstance3D` children of `node`
- `_on_instance_removed(instancer: VoxelInstancer, transform: Transform3D)` — override in a script

**Constants**

`MAX_MESH_LODS = 4`, `REMOVAL_BEHAVIOR_NONE = 0`,
`REMOVAL_BEHAVIOR_INSTANTIATE = 1`, `REMOVAL_BEHAVIOR_CALLBACK = 2`.

The collision members of the upstream class are not registered: they need
the physics path.

### VoxelInstanceLibrarySceneItem

Inherits: `Resource`

An item that instantiates a scene once per instance. Everything of
`VoxelInstanceLibraryItem`, and:

- `scene: PackedScene`
- `get_scene() -> PackedScene`, `set_scene(scene)`

### VoxelInstanceComponent

Inherits: `Resource`

An instance component attached to a node for scatter rendering.

*Stub: not equivalent to the upstream C++ class.* Only a visibility flag; no rendering integration.

**Properties**

- `visible: bool`

## Modifiers

### VoxelModifier

Inherits: `Node3D`

Base Node3D for SDF modifiers; children modify terrain SDF data.

*Stub: not equivalent to the upstream C++ class.* Base marker with shared properties only; no modifier application API.

**Properties**

- `operation: i32`
- `smoothness: f32`

**Methods**

- `get_category() -> GString`

### VoxelModifierSphere

Inherits: `Node3D`

A sphere-shaped SDF modifier node; carve (subtract) or merge (union) a sphere into generated terrain.

**Properties**

- `radius: f32`
- `operation: i32` — 0 = add (union), 1 = subtract
- `smoothness: f32` — 0 = hard blend, larger = smoother

**Methods**

- `apply_to_buffer(buffer: Gd<RefCounted>, origin_x: f32, origin_y: f32, origin_z: f32) -> i64` — returns the number of voxels whose SDF changed, or -1 if `buffer` is not a `VoxelBuffer`

### VoxelModifierMesh

Inherits: `Node3D`

A mesh-based SDF modifier node whose shape is an oriented box centered on the node's position.

**Properties**

- `operation: i32` — 0 = add (union), 1 = subtract
- `extents: f32` — half-extents of the box shape in voxel units

**Methods**

- `apply_to_buffer(buffer: Gd<RefCounted>, origin_x: f32, origin_y: f32, origin_z: f32) -> i64` — returns the number of voxels whose SDF changed, or -1 if `buffer` is not a `VoxelBuffer`

## Noise & curves

### ZN_FastNoiseLite

Inherits: `Resource`

FastNoiseLite noise resource; samples raw 3D noise configured from the resource's seed/frequency/noise type.

**Properties**

- `seed: i32`
- `frequency: f32`
- `noise_type: i32` — 0 = OpenSimplex2, 1 = OpenSimplex2S, 2 = Cellular, 3 = Perlin, 4 = ValueCubic, 5 = Value

**Methods**

- `sample_3d(x: f32, y: f32, z: f32) -> f32`

### FastNoise2

Inherits: `Resource`

FastNoise2-style noise resource; the upstream FastNoise2 C++ library is not ported, so sampling delegates to the fastnoise-lite sampler.

**Properties**

- `seed: i32`
- `frequency: f32`

**Methods**

- `sample_3d(x: f32, y: f32, z: f32) -> f32`
- `sample_2d(x: f32, z: f32) -> f32`

### ZN_SpotNoise

Inherits: `Resource`

Spot noise resource generating discrete spot points via a deterministic noise-threshold acceptance test.

**Properties**

- `density: f32`
- `radius: f32`
- `seed: i32`

**Methods**

- `count_spots(grid_size: i32) -> i32`

### NoisePattern2D

Inherits: `Resource`

A 2D noise pattern resource scaled by a configurable factor.

**Properties**

- `scale: f32`
- `seed: i32`

**Methods**

- `sample_2d(x: f32, z: f32) -> f32`

### ZN_Curve

Inherits: `Resource`

A baked curve resource with linearly-interpolated sampling.

**Methods**

- `sample(t: f32) -> f32`
- `set_identity(count: i32)`
- `get_point_count() -> i32`
- `set_points(values: PackedFloat32Array)`

## Editor plugins

### VoxImporterPlugin

Inherits: `EditorPlugin`

Editor plugin for importing `.vox` (MagicaVoxel) files; parses the binary format and converts the first model into voxel data or an `ArrayMesh`.

**Methods**

- `parse_vox_bytes(bytes: PackedByteArray) -> PackedFloat32Array` — flat `[x, y, z, r, g, b]` per voxel (6 floats each)
- `parse_vox_to_mesh(bytes: PackedByteArray) -> Gd<ArrayMesh>`

### VoxelGraphEditorPlugin

Inherits: `EditorPlugin`

Editor plugin hosting the procedural voxel graph editor as a bottom panel.

**Methods**

- `compile_sample_sphere(radius: f32, px: f32, py: f32, pz: f32) -> f32` — builds and compiles a sphere-SDF graph and samples it; `NaN` if compile fails
- `get_node_count() -> i32` — node count of the default demo graph (constant 6)

### VoxelInstancerEditorPlugin

Inherits: `EditorPlugin`

Editor plugin for the voxel instancer (scatter placement), adding a bottom-panel view.

**Methods**

- `count_surface_points(buffer: Gd<RefCounted>) -> i64` — returns -1 if `buffer` is not a `VoxelBuffer`

### VoxelTerrainEditorPlugin

Inherits: `EditorPlugin`

Editor plugin for editing voxel terrain, adding a bottom-panel view.

**Methods**

- `carve_sphere_into(buffer: Gd<RefCounted>, cx: f32, cy: f32, cz: f32, radius: f32) -> i64` — returns the number of voxels set solid, or -1 if `buffer` is not a `VoxelBuffer`

### VoxelLodTerrainEditorPlugin

Inherits: `EditorPlugin`

Editor plugin for multi-LOD terrain editing, adding a bottom-panel view.

**Methods**

- `carve_box_into(buffer: Gd<RefCounted>, min_x: i32, min_y: i32, min_z: i32, max_x: i32, max_y: i32, max_z: i32) -> i64` — returns the number of voxels set solid, or -1 if `buffer` is not a `VoxelBuffer`

### VoxelGraphNode

Inherits: `Resource`

A graph node descriptor for the graph editor.

*Stub: not equivalent to the upstream C++ class.* Only validates the node type name prefix; no ports or parameters.

**Properties**

- `node_type: GString`

**Methods**

- `is_valid_category() -> bool`

### VoxelGraphConnection

Inherits: `Resource`

A connection between two graph nodes, storing source/target node ids and ports.

*Stub: not equivalent to the upstream C++ class.* Plain endpoint storage with no graph integration.

**Methods**

- `set_connection(src: i32, dst: i32, src_p: i32, dst_p: i32)`
- `is_self_loop() -> bool`

### VoxelGraphPreview

Inherits: `Resource`

Graph preview configuration for the graph editor.

*Stub: not equivalent to the upstream C++ class.* Only validates the resolution; no preview rendering.

**Properties**

- `resolution: i32`

**Methods**

- `is_resolution_valid() -> bool`

### VoxelGraphNodesDocData

Inherits: `Resource`

Documentation data for graph nodes.

*Stub: not equivalent to the upstream C++ class.* A bare doc-entry counter.

**Methods**

- `add_doc() -> i32`
- `get_doc_count() -> i32`

### VoxelGraphEditorWindow

Inherits: `Resource`

The graph editor window state (open/dirty tracking).

*Stub: not equivalent to the upstream C++ class.* Only flag bookkeeping; no window or graph content.

**Methods**

- `open()`
- `close()`
- `get_is_open() -> bool`
- `get_is_dirty() -> bool`
- `mark_dirty()`
- `mark_saved()`

## Utilities/misc

### VoxelEngine

Inherits: `Object`

The voxel engine singleton; wraps a threaded task runner for background task processing.

**Properties**

- `thread_count: i32`

**Methods**

- `start()`
- `stop()`
- `process() -> i32` — drains completed tasks and returns the count drained
- `get_pending_count() -> i32`
- `wait_for_all()`

### VoxelTaskIndicator

Inherits: `RefCounted`

Indicates whether background tasks are pending.

*Stub: not equivalent to the upstream C++ class.* A bare pending-task counter with no task-runner integration.

**Properties**

- `task_count: i32`

**Methods**

- `is_busy() -> bool`
- `add_task()`
- `remove_task()`

### VoxelEditorCameraCache

Inherits: `RefCounted`

Caches the editor camera position so plugins can restore it.

*Stub: not equivalent to the upstream C++ class.* Stores a single position instead of a full camera transform.

**Methods**

- `store(x: f32, y: f32, z: f32)`
- `has_cached() -> bool`
- `get_x() -> f32`
- `get_y() -> f32`
- `get_z() -> f32`

### VoxelAboutWindow

Inherits: `Resource`

The "About" window resource, reporting the voxel-core version string for display.

*Stub: not equivalent to the upstream C++ class.* Only exposes the version string; no window UI.

**Methods**

- `get_version() -> GString`
