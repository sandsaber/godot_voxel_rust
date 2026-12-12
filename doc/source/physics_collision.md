# Physics & collision

!!! note "Status: what upstream gives, on voxels"
    - **Works:** a trimesh collider for every mesh block of `VoxelTerrain`
      and `VoxelLodTerrain`, voxel raycasts on every terrain, the
      `VoxelBoxMover` of upstream and `VoxelAStarGrid3D` pathfinding.
    - No dedicated physics integration (e.g. Rapier) exists; collision relies
      on Godot's own physics bodies and shapes.

## Generating collision shapes

Collision is on by default on both terrains (`generate_collisions`, as
upstream): every mesh block gets a trimesh collision shape when its mesh is
uploaded, as a `StaticBody3D` child of the block's `MeshInstance3D`, with a
concave polygon shape built from the same surface the block renders. A viewer
only gets colliders around it when it asks for them with `requires_collisions`,
which it does by default. A viewer that asks for neither meshes nor colliders
only keeps the data of its box loaded, and no mesh is built for it.

```gdscript
var terrain := VoxelTerrain.new()
terrain.generate_collisions = false           # a terrain seen, not walked on
terrain.set_generator(VoxelGeneratorFlat.new())
add_child(terrain)
```

Notes:

- `collision_layer`, `collision_mask` and `collision_margin` go to every
  collider, and a change reaches the colliders already built.
- Turning collision off disables the colliders shown at once. Turning it back
  on enables them again; a block meshed while it was off gets its collider
  when it is next meshed.
- `VoxelLodTerrain` gives colliders to every level by default.
  `collision_lod_count` limits them to the first levels, from level 0, and the
  change reaches the blocks already shown.
- `get_generate_collision()` reports the current flag.

## Raycasting against terrain

The canonical raycast is the one of the terrain's tool. It takes a ray in
world space and returns a `VoxelRaycastResult`, or `null` when the ray misses:

```gdscript
var tool: VoxelToolTerrain = $Terrain.get_voxel_tool()
var hit := tool.raycast(Vector3(8.5, 30.0, 8.5), Vector3.DOWN, 100.0)
if hit != null:
    print("voxel ", hit.position, " entered from ", hit.previous_position,
        " at ", hit.distance, " through its ", hit.normal, " face")
```

`raycast(origin, direction, max_distance = 10.0, collision_mask = 0xFFFFFFFF)`

- `position` is the voxel the ray entered, `previous_position` the one it came
  from, `distance` how far from `origin` the ray meets the surface, and
  `normal` the face it entered through. All four are read-only. The members
  are the same on every terrain's tool: `VoxelToolBuffer` casts in the
  buffer's own space, the terrain tools in world space.
- What counts as solid follows the mesher the terrain uses. A smooth terrain
  is hit where its surface is; blocky terrain where the ray meets a model's
  **collision boxes**, so a half-height cube is hit half a voxel up and a
  model with custom boxes where they are; a cubes terrain at its first voxel
  with a value.
- `collision_mask` selects models: a model is hit when its `collision_mask`
  shares a bit with it. The default matches every model.
- A non-finite argument or a zero direction is refused with an error.

`VoxelTerrain.raycast()` is an older form of this port, kept for scripts that
use it. It answers with the point where the ray meets the terrain, from the
same boxes:

```gdscript
# raycast(origin_x, origin_y, origin_z, dir_x, dir_y, dir_z, max_distance)
var r := $Terrain.raycast(0.0, 200.0, 0.0, 0.0, -1.0, 0.0, 512.0)
if r.size() == 4 and r[3] > 0.0:
    print("The ground is at ", Vector3(r[0], r[1], r[2]))
```

It returns `[x, y, z, hit]` in the terrain's own space, `hit` being `1.0` on a
hit and `0.0` otherwise, and an empty array for an invalid ray or a terrain
that is not ready. The direction is normalised and `max_distance` is in
voxels.

`VoxelBlockRaycastResult` is a second container a script can fill itself:
`hit_x`, `hit_y`, `hit_z` and `voxel_id`, with `did_hit()` and
`get_hit_position()`. No tool answers it yet.

## VoxelBoxMover

`VoxelBoxMover` tells how far a box-shaped character may move this frame
without crossing a voxel box. Keep one per character and ask it every frame:

```gdscript
var mover := VoxelBoxMover.new()
mover.set_step_climbing_enabled(true)

# In _physics_process:
var motion := velocity * delta
motion = mover.get_motion(character.position, motion, character_aabb, $Terrain)
character.position += motion
velocity = motion / delta
```

- `get_motion(pos, motion, aabb, terrain)` returns the part of `motion` that
  is free: the box slides along what blocks it, vertically first, then along
  X and Z, and stops a hair short of it so the two never interpenetrate by
  floating-point error. `aabb` is the character's box around its own origin
  and `pos` places it in the world. On an invalid input nothing moves.
- `intersects(aabb, terrain)` tells whether a world-space box overlaps any
  voxel box. Boxes that merely touch do not overlap.
- `set_collision_mask(mask)`: a model blocks the box when its `collision_mask`
  shares a bit with this one. Every bit is set by default.
- `set_max_step_height(height)` and `set_step_climbing_enabled(enabled)`: with
  climbing on, the box mounts steps no taller than the height (0.5 by
  default). Climbing is off by default. `has_stepped_up()` tells whether the
  last move climbed.
- Like upstream, the mover knows only axis-aligned voxel boxes: the collision
  boxes of blocky models, or a full cube for every non-empty voxel of a cubes
  terrain. A smooth terrain has none to give and is refused with an error.

## VoxelAStarGrid3D

A* pathfinding for agents walking on blocky terrain. A voxel whose Type
channel is non-zero is solid. Agents are one voxel wide and two tall, climb
one voxel at a time and may step down up to three. Positions are in voxels,
in the terrain's own space.

```gdscript
var grid := VoxelAStarGrid3D.new()
grid.set_terrain($Terrain)                    # the terrain must be ready
grid.set_region(AABB(Vector3(-64, 0, -64), Vector3(128, 64, 128)))

var path: Array[Vector3i] = grid.find_path(start, goal)   # blocking
for position in path:
    move_agent_to(position)

grid.async_search_completed.connect(func(path): print("path: ", path))
grid.find_path_async(start, goal)             # the same, over several frames
```

- `find_path(from, to)` lists the voxels to walk through from `from` to `to`,
  starting with the step after `from`. It is empty when there is no path,
  when an endpoint is outside the region or when no terrain was set. Both
  endpoints should be air with room for the agent.
- `set_region(box)` bounds the search; searches get more expensive with the
  cube of its size. Upstream starts with an empty region, here it is a 50³
  box so that a first search works. `get_region()` reads it.
- `find_path_async` spreads the same search over frames of the main thread
  and emits the result as `async_search_completed(path)`; `is_running_async()`
  tells whether it is still going. One search at a time: another request is
  refused while one runs.
- `debug_get_visited_positions()` lists the voxels the last search looked at.
