# Meshers

Meshers turn voxel data into triangle meshes. Three mesher resources exist:

- **`VoxelMesherTransvoxel`** — smooth SDF terrain (transvoxel algorithm).
- **`VoxelMesherBlocky`** — Minecraft-style cube models with baked AO.
- **`VoxelMesherCubes`** — color-cube mesher with optional greedy merging.

They share a common base `VoxelMesher` (exposed for parity: property `padding`,
method `get_category()`).

Assign one to `VoxelTerrain` with `set_mesher()` **before `_ready`** to
choose how the terrain renders (transvoxel is the default when unset):

```gdscript
var terrain := VoxelTerrain.new()
terrain.set_mesher(VoxelMesherCubes.new())          # Minecraft-style
terrain.set_generator(image_gen_with_type_channel)  # must feed the right channel
add_child(terrain)
```

The mesher must match what the generator writes: transvoxel reads the SDF
channel, cubes and blocky read the type/color channels (e.g. a
`VoxelGeneratorImage` with `channel = 0`). The same resources also mesh a
`VoxelBuffer` standalone via the `build_vertex_count` / `build_triangle_count`
methods below.

!!! note "Blocky on terrain"
    `VoxelMesherBlocky` wires through to the terrain, but the binding cannot
    attach a baked model library yet — with an empty library it produces no
    geometry (same as upstream with an unconfigured library).

## VoxelMesherTransvoxel

| Property | Type | Default | Notes |
|---|---|---|---|
| `sdf_channel` | int | `1` | Channel read as SDF. Channel 1 matches the terrain's SDF channel. |

| Method | Notes |
|---|---|
| `build_vertex_count(buffer, lod_hint)` | Runs transvoxel extraction over a `VoxelBuffer` and returns the vertex count. `lod_hint` toggles transition cells on the +X/+Z seam faces. Returns `-1` if `buffer` is not a `VoxelBuffer`. |
| `build_triangle_count(buffer, lod_hint)` | Same build, returns the triangle count. |

```gdscript
var buffer := VoxelBuffer.new()
buffer.create(16, 16, 16)

# The SDF channel (1) starts as empty space. Stamp a sphere into it:
var sphere := VoxelModifierSphere.new()
sphere.radius = 6.0
sphere.position = Vector3(8, 8, 8)
sphere.apply_to_buffer(buffer, 0.0, 0.0, 0.0)
sphere.free()

var mesher := VoxelMesherTransvoxel.new()
print(mesher.build_vertex_count(buffer, false))
print(mesher.build_triangle_count(buffer, false))
```

## VoxelMesherBlocky

!!! note "Status: partially implemented"
    Configuration is stored and the mesher runs, but `build_vertex_count`
    builds against an **empty internal model library**, so it always returns 0
    vertices. There is no way to attach a `VoxelBlockyLibrary` to it yet.

| Property | Type | Default | Notes |
|---|---|---|---|
| `bake_occlusion` | bool | `true` | Whether ambient occlusion is baked. |
| `occlusion_darkness` | float | `0.8` | AO darkness factor (0..1). |
| `type_channel` | int | `0` | Channel read as voxel type ids. |

| Method | Notes |
|---|---|
| `is_baking_occlusion()` | Reports `bake_occlusion`. |
| `type_channel_index()` | Reports `type_channel`. |
| `build_vertex_count(buffer)` | Runs the blocky mesher (see status note). |

## VoxelMesherCubes

When assigned to a terrain, `greedy` and `color_channel` are applied. (The
standalone `build_vertex_count` helper still builds with defaults.)

| Property | Type | Default | Notes |
|---|---|---|---|
| `greedy` | bool | `true` | Greedy rectangle merging. |
| `color_channel` | int | `4` | Channel read as palette colors. |

| Method | Notes |
|---|---|
| `is_greedy()` | Reports `greedy`. |
| `color_channel_index()` | Reports `color_channel`. |
| `build_vertex_count(buffer)` | Runs the cubes mesher over a `VoxelBuffer`. |

## Supporting resources

The members of each class are in the [class reference](api/class_reference.md).

**`VoxelColorPalette`** — the 256 colors the cubes mesher maps channel
values to. `set_color(index, color)` and `get_color(index)` take a `Color`;
`colors` and `data` hold all of them.

## Blocky models and types

`VoxelMesherBlocky.library` takes either kind of library. Both bake, on
first use and again after a change, into the model table the mesher reads.

**`VoxelBlockyLibrary`** holds models, one per voxel value. Put a
`VoxelBlockyModelEmpty` first, so that 0 is air:

```gdscript
var library := VoxelBlockyLibrary.new()
library.models = [VoxelBlockyModelEmpty.new(), VoxelBlockyModelCube.new()]
var mesher := VoxelMesherBlocky.new()
mesher.library = library
```

A model is a `VoxelBlockyModelCube` (a tile per face, shorter with
`height`), a `VoxelBlockyModelMesh` (a mesh you build in the 0..1 box of the
voxel: a mesh centered on the origin is drawn half a voxel off) or a
`VoxelBlockyModelEmpty`. Each carries a color, a transparency index, the
collision boxes a character and a ray meet, a collision mask, and a material
and a collision switch per surface.

**`VoxelBlockyTypeLibrary`** holds types. A type has a base model and
attributes, and each combination of their values is one model: the one
assigned to that variant, else the base model, turned when the attribute is
a rotation. The library gives each model an index, which is what a voxel
stores, and keeps them in an id map saved with the library:

```gdscript
var library := VoxelBlockyTypeLibrary.new()
var air := VoxelBlockyType.new()
air.unique_name = &"air"
var log := VoxelBlockyType.new()             # a log that may lie along any axis
log.unique_name = &"log"
log.base_model = my_log_model
log.attributes = [VoxelBlockyAttributeAxis.new()]
var lamp := VoxelBlockyType.new()            # a lamp that is off or on
lamp.unique_name = &"lamp"
lamp.base_model = VoxelBlockyModelCube.new()
var on := VoxelBlockyAttributeCustom.new()
on.attribute_name = &"on"
lamp.attributes = [on]
library.types = [air, log, lamp]

print(library._id_map_data)
# ["air", "log[axis=0]", "log[axis=1]", "log[axis=2]", "lamp[on=0]", "lamp[on=1]"]
var standing := library.get_model_index_with_attributes("log", {"axis": "y"})
```

- Index 0 is kept for `air`, whether or not a type of that name exists, so a
  voxel nobody wrote into stays empty. Upstream gives 0 to the first type.
- The attributes are `VoxelBlockyAttributeAxis` (x, y, z),
  `VoxelBlockyAttributeRotation` (the 24 rotations, 12 while `horizontal_only`
  keeps `up` up), `VoxelBlockyAttributeDirection` (six sides) and
  `VoxelBlockyAttributeCustom` (`value_count` values with names).
- A look finds a model by the type's name, with one attribute, or with a
  dictionary of them; a value is a number, a boolean or the name of a value.
- The id map loads from a string array or from JSON while it is empty, and
  is refreshed when read, so a library saves with its ids.
- Fluids (`VoxelBlockyModelFluid`, `VoxelBlockyFluid`) are not meshed yet.

A terrain reads its mesher, and through it the library, when it becomes
ready: assign them before it enters the tree. A model edited afterwards
shows in terrains created later and in what the mesher builds from then on,
not in meshes already built.
