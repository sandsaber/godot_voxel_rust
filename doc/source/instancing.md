# Instancing

The instancer scatters items (trees, rocks, grass) over voxel surfaces.

!!! note "Status: implemented, without collisions and fading"
    A `VoxelInstancer` takes its items from a `VoxelInstanceLibrary`, a
    resource that survives scene save/reload: a
    `VoxelInstanceLibraryMultiMeshItem` draws one `MultiMeshInstance3D` per
    block, a `VoxelInstanceLibrarySceneItem` one tree of nodes per instance.
    As a child of `VoxelTerrain` or `VoxelLodTerrain` the node streams one
    instance block per paged LOD0 mesh block, with levels of detail for the
    meshes, and follows edits of the terrain. It works on smooth and on
    blocky terrain. Its debug draw shows the blocks as boxes, and
    `debug_dump_as_scene` saves what it shows as a scene. Still missing from
    the upstream class: the collision properties and bodies (they need the
    deferred physics path), fading and `up_mode` for planet-shaped terrain
    (they need the deferred GPU path).

## VoxelInstancer

A `Node3D`. Its items come from its `library`, or from `add_item` when it
has none.

| Member | Kind | Notes |
|---|---|---|
| `library` | property | The `VoxelInstanceLibrary` the items come from. With none, the items are those `add_item` made. A change in the library or in one of its items is picked up by the next update. |
| `density_multiplier` | property | Multiplier of every item's density. Default `1.0`. A change scatters again. |
| `mesh_lod_update_budget_microseconds` | property | How long one update of the mesh levels may take. Default `500`. |
| `add_item(name, density, min_scale, max_scale)` | method | Makes an item of the node itself and returns its index. Refused, with an error, while the node has a library. |
| `get_item_count()` | method | Number of items. |
| `set_seed(seed)` | method | Seed of the scatter. A change scatters again. |
| `set_item_mesh(index, mesh)` | method | For an item made by `add_item`: the mesh it shows as a MultiMesh. Clears its scene. |
| `set_item_scene(index, scene)` | method | For an item made by `add_item`: a `PackedScene` instantiated once per instance. Its root must be a `Node3D`. Clears its mesh. |
| `get_item_scene(index)` | method | The scene of an item, or `null`. |
| `scatter_from_buffer(buffer)` | method | Scatters every item over the surface of a `VoxelBuffer` and replaces the node's children with the result. Returns the instance count. |
| `scatter_test(count)` | method | Scatters item 0 over `count` dummy points. |
| `sync_stream()` | method | Brings the instance blocks in step with the parent terrain's mesh blocks. Also runs from `_process`. |
| `get_streamed_block_count()` | method | Number of instance blocks the node holds. |
| `get_streamed_instance_count()` | method | Instances over all the blocks. |
| `debug_get_block_count()` | method | Same as `get_streamed_block_count`. |
| `debug_get_instance_counts()` | method | `{item id: count}` over the blocks. The id is the item's index, or its id in the library. |
| `debug_get_block_infos(world_position, item_id)` | method | What the node holds in the block under `world_position` for an item: `lod_index`, `aabb`, `grid_position` and `allocated`; then `mesh_lod`, `instances` as transforms, `bodies` and `scenes`. The transforms come from what the node generated, so they read the same with and without a renderer. |
| `remove_instances_in_sphere(center, radius)` | method | Removes every instance whose origin is in the sphere. `center` is in the node's own coordinates. |
| `debug_set_draw_enabled(enabled)` | method | Shows or hides the debug draw: a child `MeshInstance3D` of lines drawn through the terrain. Off by default. |
| `debug_is_draw_enabled()` | method | Whether the debug draw shows. |
| `debug_set_draw_flag(flag, enabled)` | method | `DEBUG_DRAW_ALL_BLOCKS` draws a box around every block the node holds, orange-red when it holds no instance. `DEBUG_DRAW_EDITED_BLOCKS` draws a box around each block an edit built again (green) and each block holding a removal nothing saved (yellow). An unknown flag is refused with an error. |
| `debug_get_draw_flag(flag)` | method | Whether a draw flag is set. |
| `debug_dump_as_scene(fpath)` | method | Saves what the node shows as a scene: a root named `VoxelInstancerRoot`, one child per MultiMesh item with a `MultiMeshInstance3D` per block, with the item's mesh, look and instances. Scene items are left out. |

```gdscript
# A library, in a script or saved as a resource.
var library := VoxelInstanceLibrary.new()
var tree := VoxelInstanceLibraryMultiMeshItem.new()
tree.mesh = preload("res://tree_lod0.mesh")
tree.mesh_lod1 = preload("res://tree_lod1.mesh")
tree.density = 0.2
library.add_item(1, tree)

var rock := VoxelInstanceLibrarySceneItem.new()
rock.scene = preload("res://rock.tscn")
library.add_item(2, rock)

$Terrain/VoxelInstancer.library = library
```

### Surface points

Surface extraction follows the kind of terrain. On smooth terrain (every
mesher but the blocky one, the default included), a surface point is where
the signed distance crosses zero between a voxel and the one above it, along
each column of cells: the point sits on the crossing and its normal comes
from the slope of the distance, so instances follow the shape of the ground
and lean on slopes. Each block also gets the last row of the block below it,
so a surface lying exactly on the boundary between two blocks leaves no gap.
On blocky terrain, a surface point is an air cell resting directly on solid
ground, on the ground plane with a +Y normal. In both cases a wall facing
sideways gives no point, as the scan only looks up; upstream samples mesh
triangles instead.

What an instance gets — whether it exists, its scale, its yaw — is drawn
from its point's position, not from its place in a list. An edit of the
terrain therefore leaves alone every instance whose point did not move.

### Mesh levels of detail

A `VoxelInstanceLibraryMultiMeshItem` has up to four meshes (`mesh`,
`mesh_lod1`…`mesh_lod3`). Each block shows the mesh whose distance ratio the
block's distance to the nearest viewer falls in: the finest up to
`mesh_lod0_distance_ratio` (default `0.2`) of the view distance, the next up
to `mesh_lod1_distance_ratio` (`0.35`), and so on. The view distance is the
one the terrain loads its finest blocks at. The coarser mesh takes over a
little further out than it gives way, so a viewer standing on a threshold
does not see it flicker. With `hide_beyond_max_lod`, a block beyond the last
mesh shows nothing.

The look of a MultiMesh item goes to its `MultiMeshInstance3D` nodes:
`material_override`, `render_layer`, `cast_shadow` and `gi_mode`. A scene
with `MeshInstance3D` children in it sets all of that at once: assigned to
`scene`, or passed to `setup_from_template`, it gives the item its meshes by
the names of its parts (what follows `LOD` is the level; a part without it
is of the finest mesh) and the look of its last part.

### Removed instances

When an edit of the terrain takes the ground from under an instance, or
`remove_instances_in_sphere` removes one, the item's `removal_behavior`
says what happens:

| Value | What happens |
|---|---|
| `REMOVAL_BEHAVIOR_NONE` | The instance goes, nothing else. |
| `REMOVAL_BEHAVIOR_INSTANTIATE` | `removal_scene` is instantiated in its place, as a child of the instancer. |
| `REMOVAL_BEHAVIOR_CALLBACK` | The item's `_on_instance_removed(instancer, transform)` is called. A script on the item overrides it. |

The scenes and the calls are yours to clean up. The viewer walking away is
no removal: the instances come back when it returns. A removal in a sphere
lasts while the block stays loaded, edits of the terrain included.

An edit does not remove an instance whose point moved while the ground is
still under it. Whether it is, the item decides with two properties:
`floating_sdf_offset_along_normal` (default `-0.1`) is how far along the
instance's up axis the signed distance is read, and `floating_sdf_threshold`
(default `0`) how far from the surface counts as air.

## VoxelInstanceLibrary

A `Resource` that holds the items, by id. It survives scene save/reload.

| Member | Kind | Notes |
|---|---|---|
| `add_item(id, item)` | method | Puts an item at `id`, from 0 to `MAX_ID`. The item must be a `VoxelInstanceLibraryItem`, `VoxelInstanceLibraryMultiMeshItem` or `VoxelInstanceLibrarySceneItem`. |
| `add_named_item(name, density, min_scale, max_scale, snap_to_normal)` | method | Makes an item at the lowest free id and returns the id. |
| `remove_item(id)` | method | Takes the item at `id` out. |
| `get_item(id)` | method | The item at `id`, or `null`. |
| `find_item_by_name(name)` | method | The id of the first item with that name, in id order, or `-1`. |
| `get_all_item_ids()` | method | Every id in use, from the lowest. |
| `get_item_count()` | method | Number of items. |
| `is_empty()` | method | Whether there is none. |
| `clear()` | method | Takes every item out. |

gdext cannot make one extension class inherit another, so the three kinds
of item are siblings in the class database, and the library takes and
returns them as `Resource`. `add_item` checks what it is given.

## VoxelInstanceLibraryItem

The base of the three kinds of item, and a usable item on its own, drawn as
a MultiMesh of boxes.

| Property | Default | Notes |
|---|---|---|
| `name` | `"Item"` | What `find_item_by_name` looks for. |
| `density` | `0.1` | Probability that a surface point gets an instance, in `0..=1`. Upstream's is per square meter. |
| `min_scale`, `max_scale` | `0.8`, `1.2` | Range of the random scale. |
| `snap_to_normal` | `true` | Lean instances on the slope they stand on. |
| `lod_index` | `0` | The level of terrain blocks the item spawns in. The instancer spawns in the finest ones only, so an item of another level gets none. |
| `floating_sdf_offset_along_normal`, `floating_sdf_threshold` | `-0.1`, `0` | See [removed instances](#removed-instances). |
| `generator` | | Kept, but this port has no instance generators: the item goes on scattering at random, and assigning one prints a warning. |
| `persistent` | `false` | Kept, but instances are not saved in the stream yet; turning it on prints a warning. |

`get_average_scale()` is the midpoint of the scale range,
`get_scale_range()` its width, and `is_disabled()` is `true` when the density
is not above zero.

## VoxelInstanceLibraryMultiMeshItem

An item drawn with `MultiMeshInstance3D` nodes. Everything of
`VoxelInstanceLibraryItem`, and:

| Member | Kind | Notes |
|---|---|---|
| `mesh`, `mesh_lod1`, `mesh_lod2`, `mesh_lod3` | property | The meshes, the finest first. `get_mesh(level)` and `set_mesh(mesh, level)` reach them by level. |
| `mesh_lod0_distance_ratio` … `mesh_lod3_distance_ratio` | property | How far each level reaches, as a ratio of the view distance. Defaults `0.2`, `0.35`, `0.6`, `1`. |
| `material_override`, `render_layer`, `cast_shadow`, `gi_mode` | property | The look of the nodes. |
| `hide_beyond_max_lod` | property | Show nothing past the last mesh. Default `false`. |
| `removal_behavior`, `removal_scene` | property | What takes the place of a removed instance. |
| `scene` | property | A scene the item takes its meshes and look from when it is assigned. `setup_from_template(node)` does the same with a node. |
| `_on_instance_removed(instancer, transform)` | method | Called for each removed instance while the behavior is `REMOVAL_BEHAVIOR_CALLBACK`. |

The collision members of the upstream class (`collision_distance`,
`collision_layer`, `collision_mask`, `collision_shapes`,
`get_collider_group_names`, `set_collider_group_names`) are not here yet:
they need the physics path.

## VoxelInstanceLibrarySceneItem

An item that instantiates a scene once per instance: every instance is a
real tree of nodes, for what a MultiMesh cannot do. Everything of
`VoxelInstanceLibraryItem`, and `scene`, the `PackedScene` to instantiate.
Its root must be a `Node3D`.

## Related classes

`VoxelInstanceComponent` is the upstream attachment of an instance to a node;
here it has `is_visible()` and `set_visible(v)` and nothing uses it yet.

The editor plugin `VoxelInstancerEditorPlugin` adds an empty "Voxel Instancer"
bottom panel and exposes `count_surface_points(buffer)`, which counts the same
surface points `scatter_from_buffer` uses.
