# Generators

Generators are `Resource`s that produce voxel data for `VoxelTerrain`. Assign
one with `set_generator()` before the terrain enters the tree
(see [terrain setup](terrain_setup.md)):

```gdscript
var terrain := VoxelTerrain.new()
terrain.set_generator(VoxelGeneratorFlat.new())
add_child(terrain)
```

If nothing is assigned, `VoxelTerrain` falls back to a waves generator with
pattern size 128 and height range 60.

All six generators drive `VoxelTerrain` through the `generator` property.
Flat/Waves/Noise/Heightmap write smooth SDF terrain (pairs with the
transvoxel mesher); Image can also write blocky `Type` data (pairs with the
cubes mesher); Graph produces SDF from a node graph you build in GDScript.
See [Meshers](meshers.md) for choosing the mesher.

Every generator answers the surface of `VoxelGenerator`: `generate_block(out_buffer,
origin_in_voxels, lod)`, `get_used_channels_mask()` and, where upstream gives
them to the generator, the properties `channel` (the channel written: `1` is
SDF, `0` is Type), `height_start` (world Y the heights start from), `height_range`
(vertical extent), `iso_scale` and `offset`. The defaults below are upstream's.

## VoxelGeneratorFlat

A horizontal plane at a fixed height.

| Property | Type | Default | Notes |
|---|---|---|---|
| `height` | float | `0.0` | Height of the flat surface, in voxels. |
| `height_int` | int | `0` | Integer alias of `height`. |
| `channel` | int | `1` | Output channel: `0` = Type (blocky), `1` = SDF (smooth). |
| `voxel_type` | int | `1` | Block type written into the Type channel. |

## VoxelGeneratorWaves

Rolling wave terrain. The height at `(x, z)` is a wave over a pattern of
`pattern_size` voxels.

| Property | Type | Default | Notes |
|---|---|---|---|
| `height_start` | float | `-50.0` | World Y the waves start from. |
| `height_range` | float | `30.0` | Amplitude, in voxels. |
| `channel` | int | `1` | Output channel. |
| `iso_scale` | float | `1.0` | Homothety applied to the signed distance. |
| `offset` | `Vector2i` | `Vector2i(0, 0)` | Offset of the block-aligned chunk origins. |
| `pattern_size` | `Vector2` | `Vector2(30, 30)` | Size of the wave pattern, in voxels. |
| `pattern_offset` | `Vector2` | `Vector2(0, 0)` | Where the pattern starts. |
| `amplitude` | float | `30.0` | Deprecated alias of `height_range`. |
| `period` | float | `30.0` | Deprecated alias of `pattern_size`, both components. |
| `frequency` | float | `0.02` | Deprecated. Kept for old scripts; it has to be positive and finite, and never influenced generation. |

## VoxelGeneratorNoise

3D noise terrain (caves and overhangs) over a vertical slab.

| Property | Type | Default | Notes |
|---|---|---|---|
| `seed` | int | `0` | Noise seed. |
| `frequency` | float | `0.05` | Higher = more detail. |
| `height_start` | float | `-100.0` | Bottom of the noise slab (world Y). |
| `height_range` | float | `200.0` | Vertical extent of the slab. |
| `channel` | int | `1` | Output channel. |
| `noise` | `Resource` | `null` | A noise resource, such as `ZN_FastNoiseLite`. When assigned, its settings drive the noise instead of `seed` and `frequency`. |

## VoxelGeneratorHeightmap

Rolling hills from 2D noise — the usual choice for outdoor terrain. It needs
a `noise` resource: that resource owns the seed, the frequency, the noise type
and the fractal settings. Without one, the generator makes nothing and says so.

| Property | Type | Default | Notes |
|---|---|---|---|
| `noise` | `Resource` | `null` | The noise sampled for the heights, a `ZN_FastNoiseLite`. Required. |
| `curve` | `Resource` | `null` | A `Curve` or `ZN_Curve` remapping the heights, sampled over `[0, 1]`. |
| `height_start` | float | `-50.0` | World Y the heights start from. |
| `height_range` | float | `200.0` | Terrain amplitude, in voxels. |
| `channel` | int | `1` | Output channel. |
| `iso_scale` | float | `1.0` | Homothety applied to the signed distance. |
| `offset` | `Vector2i` | `Vector2i(0, 0)` | Offset of the block-aligned chunk origins. |

| Method | Notes |
|---|---|
| `sample_height(x, z)` | Terrain height at world `(x, z)`, in `[0, height_range]`. Deterministic for a given noise. |

```gdscript
var gen := VoxelGeneratorHeightmap.new()
var noise := ZN_FastNoiseLite.new()
noise.seed = 42
noise.frequency = 0.008
gen.noise = noise
gen.height_range = 120.0
```

## VoxelGeneratorGraph

Builds terrain from a node graph: `InputX/Y/Z` provide the voxel coordinates,
math/SDF/noise nodes transform them, and `OutputSdf` writes the result into
the SDF channel. The graph is the generator's `VoxelGraphFunction`, which
`get_main_function()` hands out. A generator drives `VoxelTerrain` like any
other generator: the graph is lowered to the runtime once, then evaluated per
block on worker threads.

### The main function

A graph is built as upstream's editor builds one: nodes of a type, wires
between their ports, and a parameter list per node.

```gdscript
var graph := VoxelGeneratorGraph.new()
var function := graph.get_main_function()
var sphere: int = function.create_node(function.NODE_SDF_SPHERE, Vector2.ZERO, 0)
function.set_node_param_by_name(sphere, "radius", 8.0)
var output: int = function.create_node(function.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
function.add_connection(sphere, 0, output, 0)
assert(graph.compile()["success"])
terrain.set_generator(graph)   # a sphere of radius 8 at the origin
```

- Node ids start at 1; `0` is no node. `create_node(type_id, position, id)`
  takes the next free id when `id` is 0.
- An input nothing is wired to reads its default, 0, or the coordinate it
  names when its node auto-connects: `x`, `y` and `z` of a sphere, of a
  noise or an image node. `set_node_default_input_by_name(node, "radius", 2.0)`
  sets the default, `set_node_default_inputs_autoconnect(node, false)` turns
  the auto-connect off. `can_connect` says whether a wire may go in: an input
  takes one wire, a wire cannot loop, and an output node feeds nothing.
- `get_node_type_count()` and the `NODE_*` constants list the 59 node types
  in upstream's order. `get_node_type_info(type_id)` says what each takes:
  `{name, inputs: [{name}], outputs: [{name}], params: [{name, type,
  class_name, default_value}]}`.
- A parameter is set by index or by name: `set_node_param(node, index, value)`,
  `set_node_param_by_name(node, "radius", 2.0)`. A number is read from a
  float, an int or a bool, and a parameter set to nothing reads as zero. A
  curve, a noise resource, an `Image` or another `VoxelGraphFunction` is a
  resource the node holds. A node that takes a curve or a noise starts with
  an instance of it; one that takes an image starts with none, and a graph
  that reads it does not lower.
- An `Expression` node names its inputs first:
  `set_expression_node_inputs(node, PackedStringArray(["a", "b"]))`. Its
  `expression` parameter may then use them. Nothing may be wired to the node
  while its inputs are renamed.
- A function of its own is a `VoxelGraphFunction` that the main graph, or
  another function, calls:

  ```gdscript
  var twice := VoxelGraphFunction.new()
  twice.input_definitions = [["height", "CustomInput"]]
  var input: int = twice.create_node(twice.NODE_CUSTOM_INPUT, Vector2.ZERO, 0)
  var add: int = twice.create_node(twice.NODE_ADD, Vector2.ZERO, 0)
  twice.add_connection(input, 0, add, 0)
  twice.add_connection(input, 0, add, 1)
  var out: int = twice.create_node(twice.NODE_OUTPUT_SDF, Vector2.ZERO, 0)
  twice.add_connection(add, 0, out, 0)

  var call: int = function.create_function_node(twice, Vector2.ZERO, 0)
  function.set_node_default_input_by_name(call, "height", 3.0)
  ```

  The call has the inputs and outputs of the function, named as it names
  them, and an input of the call that nothing feeds is 0 inside. A function
  cannot call itself, directly or through others. A definition left empty is
  picked from what the graph has: `input_definitions` and `output_definitions`
  are `[[name, type name, sub_index], ...]`.
- `graph_data` holds the whole graph in upstream's format, version 2, and is
  saved with the resource; a function a node calls is saved with it as a
  sub-resource. `input_definitions` and `output_definitions` are saved too.
- `set_node_name` emits `node_name_changed` on the function, and on the
  generator whose main function it is. A handler may read both.
- An empty graph generates a sphere of radius 32 at the origin. A graph with
  a node that cannot be lowered generates nothing, and `compile()` names the
  node.

### Every node type is computed

The last node type the port listed without computing it is
`SdfSphereHeightmap`: the distance to a sphere whose surface a heightmap
lifts, read in panoramic projection, which is how a planet is made from an
equirectangular map. Its `image` is an `Image`; `radius` is 10 and `factor`
is 1 by default. Far enough from the surface the image is not read, as in
upstream. An image node's range over a box is what its pixels hold over the
area the box reaches, so a block over one flat part of a heightmap is filled
without a sample.

### The other outputs

A graph writes more than its SDF:

- `OutputType` writes its input, rounded, into the Type channel. A graph
  with a type output and no SDF output is valid, and with
  `VoxelMesherBlocky` it makes a blocky terrain from a graph.
- `OutputSingleTexture` writes the index of the voxel's only texture.
- Up to sixteen `OutputWeight` nodes write the weight of their `layer`.

`texture_mode` says how the texture outputs are stored.
`TEXTURE_MODE_MIXEL4`, the default, keeps four indices and four weights of 4
bits in the Indices and Weights channels; `TEXTURE_MODE_SINGLE` keeps the
layer of the highest weight. Where a block comes out air the texture outputs
are skipped: there is no matter to give a texture to. The rules are
upstream's: one SDF output, one type output, and either weight outputs, each
on its own layer, or one single texture. An SDF or a type output is
required, and `compile()` says so when there is none.

```gdscript
# A blocky planet: one type within 6 of the origin, another within 16, and
# air around. A select gives its first input where the value tested is
# below its threshold, and its second elsewhere.
var small: int = function.create_node(function.NODE_SDF_SPHERE, Vector2.ZERO, 0)
function.set_node_default_input_by_name(small, "radius", 6.0)
var big: int = function.create_node(function.NODE_SDF_SPHERE, Vector2.ZERO, 0)
function.set_node_default_input_by_name(big, "radius", 16.0)
var shell: int = function.create_node(function.NODE_SELECT, Vector2.ZERO, 0)
function.set_node_default_input(shell, 0, 2.0)
function.set_node_default_input(shell, 1, 0.0)
function.add_connection(big, 0, shell, 2)
var core: int = function.create_node(function.NODE_SELECT, Vector2.ZERO, 0)
function.set_node_default_input(core, 0, 1.0)
function.add_connection(small, 0, core, 2)
function.add_connection(shell, 0, core, 1)
var output: int = function.create_node(function.NODE_OUTPUT_TYPE, Vector2.ZERO, 0)
function.add_connection(core, 0, output, 0)
```

Two node type constants are bound that upstream's enum has but its binding
leaves out: `NODE_OUTPUT_TYPE`, without which a script could not name the
type output, and `NODE_CLAMP_C`.

### Performance tuning

The properties under "Performance Tuning" reach the generator, and one
changed while a terrain runs holds from the next block on:

- `sdf_clip_threshold` (1.5): a section of a block whose SDF range lies
  entirely beyond it, times the LOD stride, is filled with one value, 100 or
  -100, without a sample. The consequence is upstream's: a tool that assumes
  a coherent SDF misbehaves where the clipping starts. A high value turns it
  off.
- `use_subdivision` and `subdivision_size` (on, 16): a block whose size is a
  multiple of the size is analysed in sections of it, so that a block the
  surface crosses still has its far parts filled.
- `use_xz_caching` (on): the parts of the graph that read only X and Z are
  computed on the first slice of a section and kept for the next ones.
- `debug_block_clipping` (off): the clipped sections are filled the other
  way round, so that they show.
- `texture_mode`, above.

`use_optimized_execution_map` is stored and steers nothing: the port leaves
out the nodes no output reads, and skips none per area.

### The noise nodes

A node that takes a noise gives what its resource gives:

- `Noise2D` and `Noise3D` take Godot's `FastNoiseLite`; `FastNoise2D` and
  `FastNoise3D` take the port's `ZN_FastNoiseLite`. Both take either resource,
  and the two are the same noise, setting for setting: every kind, every
  fractal and every cellular return type agree to the last digits, and so does
  the domain warp each one may carry. `FastNoise2_2D` and `FastNoise2_3D` take
  a `FastNoise2`, its terrace and its remap included.
- `FastNoiseGradient2D` and `FastNoiseGradient3D` take a
  `ZN_FastNoiseLiteGradient` and give where the gradient moves the position,
  one output per axis. That is the domain warp of Godot's `FastNoiseLite`. The
  two start from different fractal settings: a gradient from 3 octaves, a
  lacunarity of 2 and a gain of 0.5, Godot's warp from 5 octaves and a
  lacunarity of 6. Set the same, they move a position to the same bits in 2D
  and within the last bits in 3D.
- `Spots2D` and `Spots3D` take a `ZN_SpotNoise`.

A node without its resource does not lower, and `compile()` names it. The
range a noise node has over a box is narrower than the whole range of the
noise near a block, and every value in the block lies in it, so a graph of
them tells a terrain which blocks are solid and which are air.

The engine under every noise is the FastNoiseLite of the original module, and
Godot wraps the same C++. The port gives every value of it in the same bits:
`voxel-core/tests/fastnoise_parity.rs` checks what the engine gives against
what the original header prints, every kind, fractal, cellular setting,
rotation and warp, in 2D and in 3D. The published Rust crate it was taken from
rounded three sums of 3D OpenSimplex2 another way, which that kernel's seams
turn into visible jumps, so the workspace carries a copy with them as the C++
has them (`rust/vendor/fastnoise-lite`).

### The port's first model

`add_node` and its methods build the same nodes, as the port did before it had
`VoxelGraphFunction`: a node is appended with the ids of the nodes that feed
it, and an input that nothing feeds reads 0. A graph made either way is one
graph.

!!! note "Status: editor is a GraphEdit addon"
    Enable `addons/voxel_graph_editor` in the smoke-test project, select a
    `VoxelGeneratorGraph`, and use the **Voxel Graph** bottom panel. Apply
    writes the canvas through `add_node`; Compile samples SDF at a point.
    `set_graph_json` / `get_graph_json` use the compact `{"nodes":[...]}`
    list, a lowered graph with its function nodes expanded. Assigning the
    resource to `VoxelTerrain.generator` uses `GraphGenerator` — it does not
    silently become Waves.

| Method | Notes |
|---|---|
| `get_main_function()` | The `VoxelGraphFunction` that is the graph. |
| `clear_graph()` | Remove all nodes. |
| `add_node(kind, a, b, c, d, value)` | Append a node; returns its id (pass ids as ports of later nodes, `-1` = unconnected). Kinds: `InputX`, `InputY`, `InputZ`, `Constant` (uses `value`), `Add`/`Subtract`/`Multiply`/`Divide`/`Min`/`Max`, `Sin`/`Cos`/`Abs`/`Sqrt`/`Floor`/`Fract`, `SdfPlane`, `SdfSphere` (`a`=x, `b`=y, `c`=z, `d`=radius), `SdfBox` (`value` = cube half-extent), `SdfUnion`/`SdfSubtract`, `SdfSmoothUnion`/`SdfSmoothSubtract` (`value` = smoothness), `Noise2D`/`Noise3D`, `OutputSdf`. Returns `-1` for unknown kinds. |
| `add_expression_node(expr, x, y, z)` | Expression node; variables `x`/`y`/`z` bind to the given port ids. |
| `add_image2d_node(width, height, fill, x, y)` | Image2D node filled with `fill`, sampled at ports `x`/`y`. |
| `get_graph_node_count()` | Nodes in the graph under construction. |
| `compile_graph()` | `true` if the graph compiles (no cycles / dangling ports). |
| `get_graph_json()` / `set_graph_json(json)` | Compact interchange. `set_graph_json` parses `{"nodes":[{"kind":...,"a":...,"value":...}]}`. |
| `sample_sphere_sdf(cx, cy, cz, r, px, py, pz)` | Standalone helper: builds a sphere-SDF graph and samples it. Negative = inside, `NaN` on compile failure. |
| `compile()` | Compiles and returns `{success, node_id, message}`. |
| `generate_block(out_buffer, origin_in_voxels, lod)` | Runs the graph into a `VoxelBuffer`. |
| `debug_analyze_range(min_pos, max_pos)` | Interval estimate of the SDF over a box, as `Vector2(min, max)`. |
| `raycast_sdf_approx(ray_origin, ray_end, stride)` | Distance along the ray where the SDF first turns negative, within `stride`; `-1.0` when it never does. |
| `generate_image_from_sdf(im, transform, size)` | Writes the SDF over a plane into a float image. |
| `bake_sphere_bumpmap(im, ref_radius, sdf_min, sdf_max)` | Height map of the SDF over a sphere, in panorama projection. |
| `bake_sphere_normalmap(im, ref_radius, strength)` | Normal map of the same surface. |
| `debug_load_waves_preset()` | Replaces the graph with a built-in sin-waves terrain. |
| `debug_measure_microseconds_per_voxel(use_singular_queries)` | Indicative timing of the graph. |

### Bakes over a sphere

A generator that makes a planet can bake two maps a shader uses to sharpen
it seen from far away. Both sample the graph's signed distance on the sphere
of `ref_radius` around the origin and write an image in panorama projection:
the image wraps the sphere once along its width, with the south pole on its
top row and the north pole on its bottom row.

`bake_sphere_bumpmap(im, ref_radius, sdf_min, sdf_max)` writes a height map:
each pixel is the distance brought from `sdf_min..sdf_max` to `0..1` and
turned around, so the brighter it is, the closer the surface.
`bake_sphere_normalmap(im, ref_radius, strength)` writes a normal map: each
normal comes from the distance at the pixel and half a pixel east and north
of it, and a normal pointing straight out of the sphere is `(0.5, 0.5, 1)`.
The greater `strength`, the more a slope tilts the normals; a negative value
turns them the other way.

```gdscript
# `graph` makes a planet: its signed distance is negative inside it.
var bump := Image.create(256, 256, false, Image.FORMAT_RF)
graph.bake_sphere_bumpmap(bump, 500.0, -30.0, 30.0)
var normals := Image.create(256, 256, false, Image.FORMAT_RGBAF)
graph.bake_sphere_normalmap(normals, 500.0, 1.0)
```

The image must not be compressed, and may have at most 65 536 pixels, as for
`generate_image_from_sdf`. A graph that does not compile or has no SDF
output writes nothing.

```gdscript
# Smooth-union of a plane at y=0 and a sphere of radius 10 at the origin.
var graph := VoxelGeneratorGraph.new()
var iy := graph.add_node("InputY", -1, -1, -1, -1, 0.0)
var plane := graph.add_node("SdfPlane", iy, -1, -1, -1, 0.0)   # y - 0
var ix := graph.add_node("InputX", -1, -1, -1, -1, 0.0)
var iz := graph.add_node("InputZ", -1, -1, -1, -1, 0.0)
var ten := graph.add_node("Constant", -1, -1, -1, -1, 10.0)
var sphere := graph.add_node("SdfSphere", ix, iy, iz, ten, 0.0)
var uni := graph.add_node("SdfSmoothUnion", plane, sphere, -1, -1, 4.0)
graph.add_node("OutputSdf", uni, -1, -1, -1, 0.0)
assert(graph.compile_graph())

terrain.set_generator(graph)   # drives VoxelTerrain
```

## VoxelGeneratorImage

Heightmap terrain from an image: the red channel of each pixel becomes
terrain height, `height = height_start + red * height_range`. With
`channel = 1` (SDF) it produces smooth terrain for the transvoxel mesher; with
`channel = 0` (Type) it fills blocky voxels for the [cubes
mesher](meshers.md) — a Minecraft-style world from any heightmap image.

| Property | Type | Default | Notes |
|---|---|---|---|
| `image` | `Image` | `null` | The heightmap. Assigned through the property, or `set_image`. |
| `height_range` | float | `200.0` | Vertical extent; pixel values `0..1` scale by this. |
| `height_start` | float | `-50.0` | World Y that a black pixel maps to. |
| `channel` | int | `1` | Output channel: `0` = Type (blocky), `1` = SDF (smooth). |
| `iso_scale` | float | `1.0` | Homothety applied to the signed distance. |
| `offset` | `Vector2i` | `Vector2i(0, 0)` | Offset of the block-aligned chunk origins. |
| `repeat` | bool | `true` | Tile the image beyond its edges instead of clamping to the last pixel. |
| `blur_enabled` | bool | `false` | Smooth the heights with a 5-tap plus-shaped kernel before generating. |

| Method | Notes |
|---|---|
| `set_image(image)` | Load heights from a Godot `Image`, its red channel per pixel. Returns `false` for empty or compressed images. |
| `set_heights(data, width, height)` | Load heights from raw bytes (`0..255`), row-major. Returns `false` if `data.size() != width * height`. |
| `has_image()` | Whether an image/heightmap is loaded. |

## VoxelGeneratorScript

A generator written in GDScript: extend the class and override what the
engine calls. It calls `_generate_block` on its paging threads, several at
once, so anything two calls share is guarded with a `Mutex`.

!!! note
    Only in a build with the cargo feature `script-callbacks`:
    `cargo build -p voxel-gdext --features script-callbacks`. Calling a script
    from the paging threads guards every call into the extension, so a plain
    build leaves the class out.

```gdscript
extends VoxelGeneratorScript

# A flat ground at y = 4.
func _generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3i, lod: int) -> void:
    for y in 16:
        var sdf := float(origin_in_voxels.y + y) - 4.0
        for z in 16:
            for x in 16:
                out_buffer.set_voxel_f(sdf, x, y, z, VoxelBuffer.CHANNEL_SDF)

func _get_used_channels_mask() -> int:
    return 1 << VoxelBuffer.CHANNEL_SDF
```

| Member | Kind | Notes |
|---|---|---|
| `_generate_block(out_buffer, origin_in_voxels, lod)` | virtual | Fills `out_buffer`, an empty 16³ buffer whose origin in voxels is `origin_in_voxels`. Without it the generator makes nothing, and says so once. |
| `_get_used_channels_mask()` | virtual | The channels the generator writes. |

The class cannot register the inherited `generate_block` and
`get_used_channels_mask` next to these callbacks, so a script calls the
callbacks by their names, as above.

A script is slower than the built-in generators, which run natively: filling
a 16³ block voxel by voxel takes a script about 0.7 ms in release, on the
paging threads. A world that must load fast is better generated by the
built-in generators or by `VoxelGeneratorGraph`.

## Base classes

`VoxelGenerator` and `VoxelStream`/`VoxelMesher` base resources exist for API
parity with the original C++ module (each exposes `get_category()`). In this
port the concrete generators are standalone `Resource` subclasses — they do
not inherit from `VoxelGenerator` in the class hierarchy — and each carries the
base's surface itself. A property typed with such a base (`VoxelTerrain.generator`,
for one) takes any `Resource` here, and the terrain checks what it is given.
