# Instancing

The instancer scatters items (trees, rocks, grass) over voxel surfaces.

!!! note "Status: MultiMesh + scene items + per-block streaming"
    `scatter_from_buffer` / `scatter_test` replace this node's children:
    MultiMesh items upload one `MultiMeshInstance3D` each, scene items
    (see `set_item_scene`) spawn one real `Node3D` per instance. As a child
    of `VoxelTerrain` / `VoxelLodTerrain`, the node also streams one instance
    block per paged LOD0 mesh block (`sync_stream`,
    `get_streamed_block_count`), spawning and freeing both node kinds in
    lockstep with paging. It works on smooth and on blocky terrain.

## VoxelInstancer

A `Node3D` with its own internal item library and scatter configuration.

!!! warning "State lifetime"
    Items, meshes, scenes, and the seed are runtime-only: they do **not**
    survive scene save/reload and have no inspector surface (only
    `density_multiplier` is a serialized property). Build the library in
    `_ready` from script. A serialized `VoxelInstanceLibrary` resource is the
    planned upstream-parity path.

| Member | Kind | Notes |
|---|---|---|
| `density_multiplier` | property | Global multiplier applied to every item's density. Default `1.0`. |
| `add_item(name, density, min_scale, max_scale)` | method | Register a scatter item, returns its index. `density` is a probability per surface cell in `0..=1` — upstream's per-square-meter density is a different unit; values above `1` are clamped with a warning. |
| `get_item_count()` | method | Number of registered items. |
| `set_seed(seed)` | method | Seed for the scatter random generator. |
| `scatter_from_buffer(buffer)` | method | Extracts surface points from a `VoxelBuffer`'s Type channel (channel 0) and runs every item's scatter generator over them. Returns the total instance count. |
| `scatter_test(count)` | method | Debug helper: scatters over `count` dummy points using item 0. Returns the instance count. |
| `set_item_mesh(index, mesh)` | method | Mesh used when uploading that item as a MultiMesh. Switches the item back to MultiMesh mode and clears its scene. |
| `set_item_scene(index, scene)` | method | `PackedScene` instantiated once per instance of the item (scene mode); the scene root must be a `Node3D` (rejected otherwise). Clears the item's mesh. |
| `get_item_scene(index)` | method | The scene assigned to an item, or `null` when it has none. |
| `sync_stream()` | method | Diff parent terrain mesh blocks and load/unload instance blocks. Also runs from `_process`. |
| `get_streamed_block_count()` | method | Resident streamed instance blocks. |
| `get_streamed_instance_count()` | method | Instances across streamed blocks. |
| `debug_get_block_count()` | method | Number of instance blocks the node holds. |
| `debug_get_instance_counts()` | method | `{item index: count}` over the blocks the node holds. |
| `debug_get_block_infos(world_position, item_id)` | method | What the node holds in the block under `world_position` for an item: `lod_index`, `aabb`, `grid_position`, `allocated`, then `mesh_lod`, `instances` (transforms), `bodies` and `scenes`. The transforms come from the node's data, so they read the same with and without a renderer. |
| `remove_instances_in_sphere(center, radius)` | method | Removes every instance whose origin is inside the sphere. `center` is in the node's own coordinates. The removal lasts while the blocks stay loaded. |

Surface extraction follows the kind of terrain. On smooth terrain (every
mesher but the blocky one, the default included), a surface point is where
the signed distance crosses zero between a voxel and the one above it, along
each column of cells: the point sits on the crossing and its normal comes
from the slope of the distance, so instances follow the shape of the ground
and lean on slopes. Each block also gets the last row of the block below it,
so a surface lying exactly on the boundary between two blocks leaves no gap.
On blocky terrain, a surface point is an air cell (`== 0`) resting directly
on solid ground (`!= 0` below it), on the ground plane with a +Y normal.
In both cases a wall facing sideways gives no point, as the scan only looks
up; upstream samples mesh triangles instead. `scatter_from_buffer` makes the
same choice from the buffer itself: distances in its SDF channel make it a
smooth one. The instancer prints a one-time warning when a block of models
yields no point at all.

```gdscript
var instancer := VoxelInstancer.new()
add_child(instancer)
instancer.add_item("tree", 0.2, 0.8, 1.4)
instancer.set_seed(2026)

# Build a buffer with a floating solid slab: solid voxels with air below.
var buffer := VoxelBuffer.new()
buffer.create(32, 16, 32)
for x in 32:
    for z in 32:
        buffer.set_voxel(x, 5, z, 0, 1)   # channel 0 = Type

print(instancer.scatter_from_buffer(buffer))  # ~20% of 1024 surface points
print(instancer.scatter_test(100))

# Clear what stands within reach, for good while the blocks stay loaded.
instancer.remove_instances_in_sphere(Vector3(8, 6, 8), 4.0)
print(instancer.debug_get_instance_counts())  # { 0: <what is left> }
```

## VoxelInstanceLibrary

A standalone `Resource` library of scatter items.

!!! note "Not consumed by the instancer node yet"
    `VoxelInstancer` maintains its own internal library via `add_item()`.
    There is no method to attach a `VoxelInstanceLibrary` resource to the
    node — this resource is usable standalone only.

| Method | Notes |
|---|---|
| `add_item(name, density, min_scale, max_scale, snap_to_normal)` | Register an item, returns its index. |
| `get_item_count()` | Number of items. |
| `is_empty()` | Whether the library has no items. |

## VoxelInstanceLibraryItem

One scatter item definition.

| Property | Type | Default | Notes |
|---|---|---|---|
| `name` | string | `"Item"` | Item name (`get_item_name` / `set_item_name`). |
| `density` | float | `0.1` | Placement density. |
| `min_scale` | float | `0.8` | Minimum random scale. |
| `max_scale` | float | `1.2` | Maximum random scale. |
| `snap_to_normal` | bool | `true` | Align instances to the surface normal. |

| Method | Notes |
|---|---|
| `get_average_scale()` | Midpoint of the scale range. |
| `get_scale_range()` | `max_scale - min_scale`. |
| `is_disabled()` | `true` when density is `<= 0` (no instances produced). |

## Related stubs

!!! warning "Status: stub"
    These classes exist for API parity but carry no real behavior:

    - `VoxelInstanceLibraryMultiMeshItem` — property `mesh_instance_count`,
      method `has_instances()`. No MultiMesh creation.
    - `VoxelInstanceLibrarySceneItem` — holds a real `PackedScene` slot
      (`get_scene`/`set_scene`), paralleling the instancer's scene mode, but
      is not yet attachable to the node's internal library.
    - `VoxelInstanceComponent` — `is_visible()` / `set_visible(v)` flags only.

The editor plugin `VoxelInstancerEditorPlugin` adds an empty "Voxel Instancer"
bottom panel and exposes `count_surface_points(buffer)`, which counts the same
surface points `scatter_from_buffer` uses.
