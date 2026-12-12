# Terrain quickstart

This page shows how to get visible voxel terrain into a scene using the two
core nodes of the Rust port:

- **`VoxelTerrain`** — a `Node3D` that pages in voxel data, meshes it and
  uploads the meshes as child `MeshInstance3D` nodes.
- **`VoxelViewer`** — a `Node3D` that marks a position the terrain streams
  blocks around.

Both are `tool` classes. A viewer streams in the editor only with
`enabled_in_editor` on, which is off by default, as upstream's is.

!!! note "Status: partially implemented"
    What works today:

    - Paging around `VoxelViewer` children, with one level of detail.
      `VoxelLodTerrain` pages with several.
    - Generators: `VoxelGeneratorWaves`, `VoxelGeneratorFlat`,
      `VoxelGeneratorNoise`, `VoxelGeneratorHeightmap`, `VoxelGeneratorImage`,
      `VoxelGeneratorGraph`, and one written in GDScript with
      `VoxelGeneratorScript` (only in a build with the `script-callbacks`
      feature; see [generators](generators.md)).
    - Mesher selection via the `mesher` property: transvoxel (default),
      cubes, blocky (see [meshers](meshers.md)).
    - Streams: `VoxelStreamMemory`, `VoxelStreamRegionFiles`, and one written
      in GDScript with `VoxelStreamScript` (the same feature; see
      [streams](streams.md)).
    - Per-block trimesh collision, voxel SDF editing, SDF raycasts
      (see [physics & collision](physics_collision.md)).

    To know:

    - `VoxelTerrain` has one level of detail: `set_lod_count` accepts `1` only.
    - The bounds are infinite by default, as upstream's are. `bounds` limits
      the terrain to a box, in voxels.
    - Only **direct children** of `VoxelTerrain` are picked up as viewers.
    - Nothing loads while there is no viewer. A viewer added later starts
      the streaming, and the blocks go when it leaves.
    - The terrain streams: an edit needs blocks the terrain has loaded.
      `get_voxel_tool().is_area_editable(box)` tells whether one will go
      through.

## Minimal setup in GDScript

The terrain builds its paging core in `_ready()`, so the generator, stream and
LOD count must be assigned **before the node enters the tree**:

```gdscript
extends Node3D

func _ready() -> void:
    var terrain := VoxelTerrain.new()
    terrain.name = "Terrain"

    var generator := VoxelGeneratorHeightmap.new()
    var noise := ZN_FastNoiseLite.new()
    noise.seed = 1234
    noise.frequency = 0.01
    generator.noise = noise            # the noise resource owns its settings
    generator.height_range = 80.0
    terrain.set_generator(generator)

    var viewer := VoxelViewer.new()
    viewer.view_distance = 128          # voxels, and the default
    viewer.position = Vector3(0, 100, 0)
    terrain.add_child(viewer)           # must be a direct child

    add_child(terrain)
```

If no generator is assigned, the terrain defaults to a waves generator
(pattern size 128, height range 60). If no stream is assigned, the terrain is
generated on the fly: edits are kept in memory for as long as the terrain
lives, and reach no file.

## VoxelTerrain API

| Member | Kind | Notes |
|---|---|---|
| `stream` | exported property | `VoxelStreamMemory`, `VoxelStreamRegionFiles` or `VoxelStreamScript` (only in a build with the `script-callbacks` feature); also settable via `set_stream()` / `get_stream()`. Any other resource is rejected with an error. |
| `set_generator(res)` / `get_generator()` | method | Generator resource; assign before `_ready`. |
| `set_lod_count(n)` / `get_lod_count()` | method | Always `1`. `VoxelTerrain` has one level of detail; `VoxelLodTerrain` has several. |
| `set_material_override(mat)` / `get_material_override()` | method | Material applied to every mesh block. |
| `set_generate_collision(b)` / `get_generate_collision()` | method | Enables per-block trimesh collision (see [physics](physics_collision.md)). |
| `set_voxel_sdf(x, y, z, value)` / `get_voxel_sdf(x, y, z)` | method | Read/write single SDF voxels. A write returns `false` and does nothing unless the block is loaded; one that goes through re-meshes the block (see [editing](editing.md)). |
| `get_voxel_tool()` | method | A `VoxelToolTerrain` for brushes, paste, smooth, rays and metadata. |
| `raycast(ox, oy, oz, dx, dy, dz, max_distance)` | method | This port's own: returns `[x, y, z, hit]`. |
| `get_mesh_block_count()` | method | Number of uploaded mesh blocks. |
| `bounds` / `set_bounds(aabb)` / `get_bounds()` | property, methods | The box the terrain loads in, an `AABB` in voxels. Infinite by default. |
| `get_statistics()` | method | A dictionary (`blocks_loaded`, `blocks_unloaded`, `meshes_built`, `meshes_dropped`, `updated_blocks`...), empty before `_ready`. |
| `get_version()` | method | voxel-core version string. |

Blocks are 16³ voxels. Each mesh block becomes a child `MeshInstance3D` named
`mesh_lod0_X_Y_Z`, positioned at the block's world origin.

## VoxelViewer API

| Member | Kind | Notes |
|---|---|---|
| `view_distance` | property | View radius in voxels, within the terrain's `max_view_distance`. Default `128`, as upstream. |
| `view_distance_vertical_ratio` | property | Vertical reach as a fraction of `view_distance`. Default `1.0`. |
| `requires_visuals` / `requires_collisions` | property | What the viewer asks for around it: meshes, colliders. Both `true` by default. A viewer with both off only keeps the data of its box loaded. |
| `network_peer_id` | property | The network peer the viewer stands for, `0` for none. For a server that keeps a viewer per player. |
| `requires_data_block_notifications` | property | Off by default. On, the terrain reports each data block entering the viewer's reach, for a server that sends them (see [multiplayer](multiplayer.md)). |
| `enabled_in_editor` | property | Off by default: a viewer streams in the editor only with it on. |

Add one viewer per camera/player. The terrain re-reads viewer positions every
frame, so viewers can move freely. Attaching the viewer to the player node is
the typical setup:

```gdscript
# Inside your player script:
func _ready() -> void:
    var viewer := VoxelViewer.new()
    viewer.view_distance = 160
    add_child(viewer)
```

## Diagnostics

```gdscript
func _process(_delta: float) -> void:
    var stats = $Terrain.get_statistics()
    if not stats.is_empty():
        print("blocks: %d loaded, meshes: %d built, visible: %d" % [
            stats.blocks_loaded, stats.meshes_built,
            $Terrain.get_mesh_block_count()])
```
