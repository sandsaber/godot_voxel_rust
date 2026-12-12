# Editing voxels

!!! note "Status"
    - **Works:** single-voxel SDF edits on `VoxelTerrain`
      (`set_voxel_sdf` / `get_voxel_sdf`) with automatic re-meshing; the
      standalone `VoxelToolBuffer` (sphere/box/set/get on a buffer); and a
      live `VoxelToolTerrain` or `VoxelToolLodTerrain` (obtained via
      `get_voxel_tool()`) with sphere/box/hemisphere/smooth/paste, paths,
      per-voxel metadata, and tags-aware blocky random-tick — all batched per
      overlapping data block.
    - Modifier nodes (`VoxelModifierSphere`, `VoxelModifierMesh`) change the
      terrain a `VoxelLodTerrain` generates, and can be applied to a buffer by
      hand. The single-LOD `VoxelTerrain` does not apply them.
    - A mesh baked with `VoxelMeshSDF` is a brush for every `VoxelTool`
      (`do_mesh`).

## Editing the live terrain

`VoxelTerrain` exposes direct SDF voxel access. SDF semantics: negative =
solid, positive = empty. Writes mark the containing block dirty, and the block
is re-meshed on the next process tick.

```gdscript
# Raise a solid bump around world position (100, 40, 100).
for x in range(-4, 5):
    for z in range(-4, 5):
        $Terrain.set_voxel_sdf(100 + x, 40, 100 + z, -2.0)

# Read back.
print($Terrain.get_voxel_sdf(100, 40, 100))   # ≈ -2.0
```

`set_voxel_sdf()` returns `true` when the write landed, `false` if the terrain
core is not initialised or the block is not loaded. For picking/selection use
`raycast()` — see [physics & collision](physics_collision.md).

## What a tool is

Every tool answers the surface of `VoxelTool`, with these properties:

| Property | Default | Notes |
|---|---|---|
| `channel` | `0` | The channel every operation reads and writes: `VoxelBuffer.CHANNEL_TYPE` (0), `CHANNEL_SDF` (1), ... |
| `mode` | `0` | How a brush blends: `MODE_ADD` (0), `MODE_REMOVE` (1), `MODE_SET` (2) or `MODE_TEXTURE_PAINT` (3). |
| `value` / `eraser_value` | `0` | What a Set, or a Remove, writes on a channel other than SDF. |
| `sdf_scale` / `sdf_strength` | `1.0` | Scale of a brush's distance, and how much of it an Add or a Remove blends in. |

| Method | Notes |
|---|---|
| `do_sphere(center, radius)` / `do_box(begin, end)` / `do_point(pos)` | Brushes: a sphere, a box whose two corners are included, one voxel. |
| `do_path(points, radii)` | A tube along a polyline: one radius per point, and both arrays the same length. |
| `grow_sphere(sphere_center, sphere_radius, strength)` / `smooth_sphere(sphere_center, sphere_radius, blur_radius)` | Grows the surface outward; blurs the SDF over a box, across block boundaries. |
| `do_mesh(mesh_sdf, transform, isolevel = 0.0)` | Paints a mesh baked with `VoxelMeshSDF` (see below). |
| `paste(dst_pos, src_buffer, channels_mask)` / `paste_masked(...)` / `copy(src_pos, dst_buffer, channels_mask, with_metadata)` | Move blocks of voxels between buffers and the target. |
| `get_voxel(pos)` / `get_voxel_f(pos)` / `set_voxel(pos, v)` / `set_voxel_f(pos, value)` | Single voxels on the tool's channel. |
| `set_voxel_metadata(pos, value)` / `get_voxel_metadata(pos)` / `for_each_voxel_metadata_in_area(voxel_area, callback)` | Per-voxel metadata: nil/int/float/String/PackedByteArray and the usual Variants; nil clears. |
| `is_area_editable(box)` | Whether an edit over the whole `box` will go through. |
| `raycast(origin, direction, max_distance, collision_mask)` | A `VoxelRaycastResult` — see [physics & collision](physics_collision.md). |

A brush over an area that is not editable is refused with a warning and
changes nothing.

## VoxelToolBuffer

A tool over its own `VoxelBuffer`, obtained from the buffer: it does not edit a
live terrain. What lies outside the buffer is left alone.

```gdscript
var buffer := VoxelBuffer.new()
buffer.create(32, 32, 32)
var tool := buffer.get_voxel_tool()
tool.channel = VoxelBuffer.CHANNEL_SDF
tool.do_sphere(Vector3(16, 16, 16), 8.0)        # MODE_ADD: a blob
tool.mode = tool.MODE_REMOVE
tool.do_sphere(Vector3(16, 20, 16), 4.0)        # take part of it away
tool.mode = tool.MODE_SET
tool.do_box(Vector3i(0, 0, 0), Vector3i(31, 2, 31))   # a slab
print(tool.get_voxel_f(Vector3i(16, 16, 16)))
```

Use it for precomputing volumes or tests. To apply a prepared buffer to a
live terrain, use `paste` (below).

## VoxelToolTerrain and VoxelToolLodTerrain

Obtained from a terrain via `get_voxel_tool()`; edits the live terrain,
batched into one storage transaction per overlapping data block.

A terrain streams, so an edit needs the blocks it touches to be loaded. On a
`VoxelLodTerrain` the edit also reaches the parent levels, so those blocks
must be loaded too: a block that just arrived answers `false` to
`is_area_editable` until they have. Wait for `true` before editing an area a
viewer has just come into view of.

```gdscript
var tool := terrain.get_voxel_tool()
tool.channel = VoxelBuffer.CHANNEL_SDF
var area := AABB(Vector3(100, 40, 100) - Vector3(8, 8, 8), Vector3(16, 16, 16))
if tool.is_area_editable(area):
    tool.mode = tool.MODE_ADD
    tool.do_sphere(Vector3(100, 40, 100), 8.0)
```

An edit made on a terrain that has no stream is kept in memory for as long as
the terrain lives: it is still there when its block is loaded again.

| Method | Notes |
|---|---|
| `do_hemisphere(center, radius, flat_direction, smoothness = 0.0)` | A sphere cut by the plane through `center` normal to `flat_direction`. |
| `set_voxel_metadata(position, value)` / `get_voxel_metadata(position)` | Per-voxel metadata (nil/int/float/String/PackedByteArray; nil clears). |
| `for_each_voxel_metadata_in_area(aabb, callback)` | Visit metadata in a `[min, max)` box (inverted boxes are empty). |
| `run_blocky_random_tick(aabb, count, callback, batch, tags_mask)` | Tick random-tickable blocky voxels matching `tags_mask`; the scan budget bounds candidates. |

Smoothing reads the brush area and its `blur_radius` border before writing.
That whole area must be loaded; otherwise the operation makes no changes. The
source snapshot is limited to 16,777,216 voxels;
oversized requests report an error. Only voxels inside the brush sphere are
changed, including when the sphere crosses a data-block boundary.

After a brush, only the meshes around the voxels whose value changed are
built again, at every level of detail, whatever the size of the data blocks
the brush overlaps: a small brush costs a handful of meshes, where one mesh
per block it touches can be dozens. A brush that writes the values already
there builds none.

## Brushes that do not stall: `do_sphere_async` and `do_graph`

Both are only on `VoxelToolLodTerrain`.

`do_sphere_async(center, radius)` applies the brush within a sphere without
stalling the frame. It returns once a first share is applied, and the rest
follows over the terrain's next updates, rows of at most 8 blocks per share
inside a time budget, so a large sphere is carved or added over several
frames. Each share blends the brush over the values found when it applies.
Upstream runs the edit on a thread instead. The area is refused like
`do_sphere` when it is not editable.

`do_graph(graph, transform, area_size)` uses a `VoxelGeneratorGraph` as a
brush, which lets a brush be programmed. The graph reads the terrain's signed
distance at each voxel through its `InputSdf` node, and what its `OutputSdf`
returns replaces it, blended by `sdf_strength`. Describe a shape of
`area_size` voxels (a unit one by default): `transform` places, turns and
scales it in the terrain's coordinates. For example, an additive sphere
brush is an `SdfSphere` of radius 1 combined with the input by a `Min`.

```gdscript
var graph := VoxelGeneratorGraph.new()
var sdf := graph.add_node("InputSdf", -1, -1, -1, -1, 0.0)
var x := graph.add_node("InputX", -1, -1, -1, -1, 0.0)
var y := graph.add_node("InputY", -1, -1, -1, -1, 0.0)
var z := graph.add_node("InputZ", -1, -1, -1, -1, 0.0)
var one := graph.add_node("Constant", -1, -1, -1, -1, 1.0)
var sphere := graph.add_node("SdfSphere", x, y, z, one, 0.0)
var union := graph.add_node("Min", sdf, sphere, -1, -1, 0.0)
graph.add_node("OutputSdf", union, -1, -1, -1, 0.0)

# A sphere 8 voxels wide, as a brush.
tool.mode = tool.MODE_ADD
tool.do_graph(graph, Transform3D(Basis().scaled(Vector3(4, 4, 4)), Vector3(100, 40, 100)), Vector3(2, 2, 2))
```

The brush may be built the other way too, through `get_main_function()` with
`create_node` and `add_connection`: both ways edit the same nodes (see
[VoxelGeneratorGraph](generators.md#voxelgeneratorgraph)). An `InputSdf`
node reads the terrain's signed distance only through `do_graph`; a graph
sampled on its own reads 0 there.

## Floating chunks: `separate_floating_chunks`

Only on `VoxelToolLodTerrain`. It turns the floating pieces of terrain inside
a box into objects of their own:

```gdscript
# The box is in the terrain's own coordinates.
var bodies: Array = tool.separate_floating_chunks(AABB(Vector3(94, 34, 94), Vector3(12, 12, 12)), self)
```

Every group of solid voxels inside the box that touches none of its borders is
taken out of the terrain, and comes back as a `RigidBody3D` child of
`parent_node`, where the island was: with the mesh the terrain's mesher
builds, a convex collision shape and the terrain's material. A group reaching
a border stays in the terrain, as it may hang on to land outside the box. The
bodies start frozen, so they do not catch on the colliders the terrain is
still updating, and turn rigid 0.2 seconds later.

The terrain must have the box loaded, and it is meant for small ones: one
covering more than 64³ voxels is refused. The SDF channel is read and edited
whatever `channel` is. A refused box, or one without a floating island, gives
an empty array and changes nothing.

When the terrain's material is a `ShaderMaterial` whose shader declares
`u_block_local_transform`, each chunk gets its own copy of it, with the
parameter set to the position of the chunk in the terrain.

## SDF modifier nodes

A modifier blends a shape into the SDF terrain. Add one as a child of a
`VoxelLodTerrain`: every block that terrain generates comes out with the shape
added or removed. The terrain must be smooth (SDF).

When the node is added, moved or changed, the loaded blocks it covers are
regenerated through the generator, at every level of detail. Where the shape
moves away, the terrain returns to what the generator produces. A hand edit
always wins: edited blocks, and blocks a stream holds, are not regenerated.

A small modifier is applied at once. A large one is applied over several
frames, a bounded share per frame, so moving it does not stall the game.

**`VoxelModifierSphere`** — a sphere centered on the node:

| Member | Kind | Notes |
|---|---|---|
| `radius` | property | Sphere radius in voxels. Default `10.0`. Negative and non-finite values are refused. |
| `operation` | property | `OPERATION_ADD` (0) = union, `OPERATION_REMOVE` (1) = subtract. |
| `smoothness` | property | Blend smoothing; `0` = hard edge. |
| `apply_to_buffer(buffer, origin_x, origin_y, origin_z)` | method | Port extension. Blends the sphere, centered at the node's position, into the SDF channel of `buffer`; `origin_*` is the voxel position of the buffer's first voxel. Returns the number of voxels changed, or `-1` when `buffer` is not a `VoxelBuffer`. |

**`VoxelModifierMesh`** — a mesh baked with `VoxelMeshSDF` (see below), placed
by the node's transform, scale included:

| Member | Kind | Notes |
|---|---|---|
| `mesh_sdf` | property | The baked `VoxelMeshSDF`. The terrain only changes inside its bake area. |
| `isolevel` | property | Offsets the surface of the shape: positive makes it thicker and smoother, negative thinner. Default `0.0`. |
| `operation`, `smoothness` | properties | Same as the sphere. |
| `apply_to_buffer(...)` | method | Same contract; `-1` when the resource is not baked. |

A resource assigned before it is baked is picked up once its bake exists.

gdext cannot make one extension class inherit another, so the two nodes are
siblings of `VoxelModifier` rather than its subclasses, and each declares
`operation` and `smoothness` itself.

```gdscript
var terrain := VoxelLodTerrain.new()

# A hole in the ground, carved where the node stands.
var hole := VoxelModifierSphere.new()
hole.radius = 8.0
hole.operation = VoxelModifierSphere.OPERATION_REMOVE
hole.position = Vector3(100.5, 39.5, 100.5)
terrain.add_child(hole)
```

```gdscript
# Port extension: the same shape, blended into a buffer by hand.
var buffer := VoxelBuffer.new()
buffer.create(32, 16, 32)
buffer.set_channel_depth(VoxelBuffer.CHANNEL_SDF, VoxelBuffer.DEPTH_32_BIT)

var sphere := VoxelModifierSphere.new()
sphere.radius = 8.0
sphere.position = Vector3(16, 8, 16)
print(sphere.apply_to_buffer(buffer, 0.0, 0.0, 0.0))
sphere.free()
```

## Baking a mesh into an SDF

`VoxelMeshSDF` bakes a closed mesh into a signed distance field, stored in a
`VoxelBuffer`. Assign a `mesh`, then call `bake()` (on the calling thread) or
`bake_async(scene_tree)`, which bakes on another thread, is checked once a
frame of that tree so the game keeps running, and emits `baked` when done.
`is_baked()` and
`is_baking()` tell the state, `get_aabb()` the baked area and
`get_voxel_buffer()` the distances, in the SDF channel.

| Member | Default | Notes |
|---|---|---|
| `mesh` | | The mesh to bake. Only its first surface is used. Clearing it keeps the baked result. |
| `cell_count` | `64` | Resolution along the longest axis. Clamped to 2..256. |
| `margin_ratio` | `0.25` | Extra space around the mesh, as a ratio of each axis extent. Clamped to 0..1. |
| `bake_mode` | `BAKE_MODE_ACCURATE_PARTITIONED` | One of `BAKE_MODE_ACCURATE_NAIVE`, `BAKE_MODE_ACCURATE_PARTITIONED`, `BAKE_MODE_APPROX_INTERP`, `BAKE_MODE_APPROX_FLOODFILL`. |
| `partition_subdiv` | `32` | Partitions across the bake area, for the partitioned and floodfill modes. Clamped to 2..255. |
| `boundary_sign_fix_enabled` | `true` | Assumes the border of the bake area is outside, and keeps wrong inside signs from leaking out. |

`debug_check_sdf(mesh)` returns up to two cells whose distance disagrees with
the mesh, as a flat array of positions and triangles, or an empty array.

Every `VoxelTool` paints the baked mesh with `do_mesh(mesh_sdf, transform,
isolevel = 0.0)`: where the mesh is inside, the terrain becomes solid, and the
rest of the buffer is left alone. `VoxelModifierMesh` does the same on the
terrain a node generates.

```gdscript
var mesh_sdf := VoxelMeshSDF.new()
mesh_sdf.mesh = load("res://rock.tscn").mesh  # any closed Mesh resource
mesh_sdf.bake()

var tool: VoxelToolLodTerrain = lod_terrain.get_voxel_tool()
tool.channel = VoxelBuffer.CHANNEL_SDF
tool.do_mesh(mesh_sdf, Transform3D(Basis(), Vector3(100, 40, 100)))
```
