# Meshers

Meshers turn voxel data into triangle meshes. Three mesher resources exist:

- **`VoxelMesherTransvoxel`** — smooth SDF terrain (transvoxel algorithm).
- **`VoxelMesherBlocky`** — cube models from a library, with baked ambient
  occlusion.
- **`VoxelMesherCubes`** — color cubes, optionally merged greedily.

They share the surface of upstream's base `VoxelMesher`, which is registered
too (gdext cannot make one class of the extension inherit another):
`build_mesh(voxel_buffer, materials, additional_data)` builds a mesh from a
`VoxelBuffer` on its own, `get_minimum_padding()` and `get_maximum_padding()`
say how many voxels around a block the mesher reads, and `get_category()`
names it. On the base itself `build_mesh` is an error that returns `null`,
the paddings are 0, and `padding` is kept without being used: each mesher
has the paddings of its own.

Assign a mesher to `VoxelTerrain` or `VoxelLodTerrain` with `set_mesher`
**before the terrain enters the tree**: a terrain reads its mesher once, when
it becomes ready, and without one it meshes with the transvoxel mesher. The
mesher must match what the generator writes: transvoxel reads the SDF
channel, cubes the color channel and blocky the type channel. The examples
below each mesh a `VoxelBuffer` on its own; the same mesher meshes a terrain.

## VoxelMesherTransvoxel

Smooth triangles where the signed distance crosses zero, with transitions
between two levels of detail.

| Property | Default | Applied | Notes |
|---|---|---|---|
| `sdf_channel` | `1` | yes | Channel read as signed distance. |
| `edge_clamp_margin` | `0.02` | yes | How far a vertex may move towards a voxel corner. |
| `transitions_enabled` | `true` | yes | Build the transition cells between levels. |
| `texturing_mode`, `textures_ignore_air_voxels` | `0`, `false` | stored only | `TEXTURES_NONE`, `TEXTURES_BLEND_4_OVER_16` and `TEXTURES_SINGLE_S4` are the modes; the texturing is not ported. |
| `mesh_optimization_enabled`, `mesh_optimization_error_threshold`, `mesh_optimization_target_ratio` | `false`, `0.005`, `0.0` | stored only | There is no mesh optimizer in the port. |

| Method | Notes |
|---|---|
| `build_mesh(voxel_buffer, materials, additional_data)` | Meshes a `VoxelBuffer` on its own and returns an `ArrayMesh`, or `null` when nothing is triangulated. The buffer must include the mesher's padding for a seamless terrain: one voxel before the block and two after it. `materials` is an `Array` with a `Material` per surface, which wins over the mesher's own. `additional_data` may hold `origin_in_voxels`, the block's position in the terrain. |
| `build_transition_mesh(voxel_buffer, direction)` | The transition mesh of one side of a block, or `null` when that face has no transition cell or `direction` is not 0 to 5. The buffer must include two voxels of padding on every side. The directions are the `SIDE_*` constants of `VoxelMesherBlocky`: -X, +X, -Y, +Y, -Z, +Z. |
| `build_vertex_count(buffer, lod_hint)`, `build_triangle_count(buffer, lod_hint)` | Count what the mesher would build over a `VoxelBuffer`. `lod_hint` adds the transition cells of all six faces. |
| `get_minimum_padding()`, `get_maximum_padding()` | 1 and 2: a block is meshed with one voxel before it and two after it. |

```gdscript
var buffer := VoxelBuffer.new()
buffer.create(18, 18, 18)
var tool := buffer.get_voxel_tool()
tool.channel = VoxelBuffer.CHANNEL_SDF
tool.mode = VoxelToolBuffer.MODE_REMOVE
tool.do_sphere(Vector3(9, 9, 9), 6.0)   # a cave: air inside

var mesher := VoxelMesherTransvoxel.new()
print(mesher.build_vertex_count(buffer, false))
var mesh := mesher.build_mesh(buffer, [], {})
```

## VoxelMesherBlocky

One cube model per voxel value, from a
[library](#blocky-models-and-types) assigned to `library`, which takes a
`VoxelBlockyLibrary` or a `VoxelBlockyTypeLibrary`. Without one, or with an
empty one, nothing is built.

| Property | Default | Applied | Notes |
|---|---|---|---|
| `library` | none | yes | The library of models or of types. It bakes on first use and again after it changes. |
| `type_channel` | `0` | yes | Channel read as voxel ids in the library. |
| `bake_occlusion`, `occlusion_enabled` | `true` | yes | Whether ambient occlusion is baked in the vertices. |
| `occlusion_darkness` | `0.8` | yes | How dark the darkest corner is. |
| `tint_mode` | `0` | stored only | `TINT_NONE` or `TINT_RAW_COLOR`; the color channel is not ported. |
| `shadow_occluder_positive_x` and the five other sides | `false` | stored only | Which sides cast a shadow on the neighbour; `get_shadow_occluder_side(side)` and `set_shadow_occluder_side(side, enabled)` reach them by `SIDE_*`. Not used by a build. |

| Method | Notes |
|---|---|
| `build_mesh(voxel_buffer, materials, additional_data)` | Meshes a `VoxelBuffer` with the library, as on a terrain: one surface per material of its models, which a `Material` at that index in `materials` overrides, or `null` when nothing is built. The buffer must include one voxel of padding on every side. |
| `build_vertex_count(buffer)` | Vertices the mesher builds over a `VoxelBuffer`. |
| `get_minimum_padding()`, `get_maximum_padding()` | Both 1: a block is meshed with one voxel around it. |
| `is_baking_occlusion()`, `type_channel_index()` | Report `bake_occlusion` and `type_channel`. |

```gdscript
var library := VoxelBlockyLibrary.new()
library.models = [VoxelBlockyModelEmpty.new(), VoxelBlockyModelCube.new()]
var mesher := VoxelMesherBlocky.new()
mesher.library = library
terrain.set_mesher(mesher)
```

## VoxelMesherCubes

One colored cube per voxel, or one box where neighbors share a color.

| Property | Default | Notes |
|---|---|---|
| `color_channel` | `2` | Channel read as a color, 0xRRGGBBAA. |
| `color_mode` | `COLOR_RAW` | `COLOR_RAW` uses the color as it is; `COLOR_MESHER_PALETTE` looks it up in `palette` while meshing; `COLOR_SHADER_PALETTE` writes the palette index for a shader to look up. Both palette modes need a `palette`. |
| `palette` | none | The `VoxelColorPalette` the palette modes read. |
| `greedy`, `greedy_meshing_enabled` | `true` | Two properties for one setting: merge neighboring cubes of one color into a box. |
| `opaque_material`, `transparent_material` | none | The materials of the opaque and the transparent surface. |

| Method | Notes |
|---|---|
| `build_mesh(voxel_buffer, materials, additional_data)` | Meshes a `VoxelBuffer` with the settings above into two surfaces, opaque and transparent, or `null` when nothing is built. A `Material` in `materials` wins for its surface; a surface without one uses `opaque_material` or `transparent_material`. A cube is drawn only where it borders an empty voxel, so the buffer must include one voxel of padding. |
| `set_material_by_index(id, material)` | Sets the material of a surface: `MATERIAL_OPAQUE` (0) or `MATERIAL_TRANSPARENT` (1). |
| `generate_mesh_from_image(image, voxel_size)` | Static: one cube per pixel of an uncompressed image of at most 65536 pixels, read as 0xRRGGBBAA, forming a slab centered on the X and Y axes, one voxel thick, each `voxel_size` wide (finite, above `0.001`). Another image or size gives `null`. |
| `build_vertex_count(buffer)` | Vertices the mesher builds over a `VoxelBuffer`. |
| `get_minimum_padding()`, `get_maximum_padding()` | Both 1: a block is meshed with one voxel around it. |
| `is_greedy()`, `color_channel_index()` | Report `greedy` and `color_channel`. |

```gdscript
var image := Image.create(16, 1, false, Image.FORMAT_RGBA8)
image.fill(Color8(200, 60, 40))
var mesh := VoxelMesherCubes.generate_mesh_from_image(image, 1.0)
```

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
