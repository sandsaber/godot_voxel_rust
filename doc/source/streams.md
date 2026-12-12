# Streams

Streams persist voxel data. Assign a stream resource to the `stream` property
of `VoxelTerrain` (exported to the inspector) or via `set_stream()`:

```gdscript
var stream := VoxelStreamRegionFiles.new()
stream.directory = "user://voxel_data"
$Terrain.stream = stream
```

`VoxelTerrain` and `VoxelLodTerrain` accept three stream types:
**`VoxelStreamMemory`**, **`VoxelStreamRegionFiles`** and
**`VoxelStreamScript`**. Assigning anything else is reported with an error and
the terrain runs generator-only.

When a stream is assigned, blocks are loaded from the stream first; blocks the
stream does not have (e.g. never saved) fall back to the terrain's generator,
so streamed and generated terrain blend seamlessly. Without a stream, all
terrain comes from the generator. Edits are then kept in memory for as long as
the terrain lives (they survive their blocks unloading and loading again), but
they reach no file.

Every stream answers the surface of `VoxelStream`:

| Member | Notes |
|---|---|
| `get_block_size()` | The size of the blocks the stream provides, `Vector3`. |
| `get_used_channels_mask()` | Bitmask of the channels the stream stores. |
| `flush()` | Write what is waiting. |
| `save_generator_output` | `false` by default. When on, the blocks a generator fills are saved as the terrain loads them, so they are loaded, not generated again, next time. |
| `compression_mode` | `COMPRESSION_NONE` (0), `COMPRESSION_LZ4` (1) or `COMPRESSION_ZSTD` (2). `1` by default, as upstream. `2` is refused with an error in this build, which has no zstd. |
| `RESULT_ERROR`, `RESULT_BLOCK_FOUND`, `RESULT_BLOCK_NOT_FOUND` | What `load_voxel_block` returns. |

## VoxelStreamMemory

An in-memory store. Blocks live only for the lifetime of the resource — no
disk persistence. Blocks are kept compressed with `compression_mode`, as
upstream does: LZ4 by default, which costs a little time and saves memory.

| Member | Kind | Notes |
|---|---|---|
| `get_block_count()` | method | Number of blocks currently stored. |
| `clear()` | method | Drop all stored blocks. |
| `save_voxel_block(buffer, position_in_blocks, lod_index)` | method | Store a block at a position. |
| `load_voxel_block(out_buffer, position_in_blocks, lod_index)` | method | Load one, answering a `RESULT_*` code. |
| `artificial_save_latency_usec` | property | `0`. Makes every save take that long, to fake a slow drive. |

```gdscript
var mem := VoxelStreamMemory.new()
$Terrain.stream = mem
# ... later
print(mem.get_block_count())
```

## VoxelStreamRegionFiles

!!! note "Status: partially implemented"
    Reading and writing `.vxr` region files works. `region_size_po2` and
    `sector_size` are applied when the stream is assigned to terrain, and
    `convert_files` rewrites an existing directory under new region/sector/
    block sizes (converted into a sibling directory; on success the old
    region trees are deleted and the converted trees are moved into place).

Disk persistence using region files, one file per region of
`(1 << region_size_po2)` blocks per axis.

!!! warning "C++ interop"
    This port writes `<dir>/lod{N}/r.*.vxr` while upstream godot_voxel writes
    `<dir>/regions/lod{N}/...`; forests are not interchangeable. The terrain
    also locks the SDF channel to 32-bit depth on first save, while upstream
    defaults to 16-bit — extending a C++-written forest with this port fails
    with a block format mismatch. Reading upstream saves needs an import
    path (`convert_files` on a copied directory can rewrite sizes, not the
    directory layout).

| Property | Type | Default | Notes |
|---|---|---|---|
| `directory` | string | `""` (upstream's default) | Folder where region files are stored. Created on first save. Assign it before use: a stream without one is reported once and saves nothing. Use `user://` for runtime saves — `res://` is read-only in exported games. |
| `region_size_po2` | int | `5` (32 blocks/axis) | Power-of-two region size in blocks. Upstream defaults to `4`; this port keeps `5`. |
| `sector_size` | int | `512` | On-disk sector size in bytes. |
| `block_size_po2` | int | `4` (16³ voxels) | Declared block size; actual saved blocks still follow the buffer. |
| `compression_mode` | int | `COMPRESSION_LZ4` (1) | How blocks are written. `COMPRESSION_ZSTD` (2) is refused in this build. |
| `save_generator_output` | bool | `false` | Inherited from `VoxelStream`. |

Implementation details:

- Files are named `lod<N>/r.<x>.<y>.<z>.vxr` using the region coordinates.
- Blocks are saved as `compression_mode` says, LZ4 by default, in the block
  format upstream reads.
- A missing file or missing block inside a file is treated as "no saved data"
  (the generator fills it in); corrupt files surface an error.

```gdscript
var stream := VoxelStreamRegionFiles.new()
stream.directory = "user://world1/voxels"

var terrain := VoxelTerrain.new()
terrain.stream = stream
var gen := VoxelGeneratorHeightmap.new()
gen.seed = 7
terrain.set_generator(gen)
add_child(terrain)
```

## VoxelStreamSQLite

!!! warning "Status: stub"
    Only the database path and an extension check exist. There is no schema,
    no reading, no writing, and `VoxelTerrain` does not accept this stream.

| Member | Kind | Notes |
|---|---|---|
| `database_path` | property | Default `""`. |
| `has_valid_extension()` | method | `true` if `database_path` ends with `.db`. |

## VoxelStreamScript

A stream written in GDScript: extend the class and override what it calls.
The engine calls the three callbacks on its paging threads, several at once,
so data they share is guarded with a `Mutex`.

!!! note
    Only in a build with the cargo feature `script-callbacks`:
    `cargo build -p voxel-gdext --features script-callbacks`. Calling a script
    from the paging threads guards every call into the extension, so a plain
    build leaves the class out.

```gdscript
extends VoxelStreamScript

var mutex := Mutex.new()
var blocks := {}

func _load_voxel_block(out_buffer: VoxelBuffer, position_in_blocks: Vector3i, lod_index: int) -> int:
    var stored: VoxelBuffer = blocks.get(position_in_blocks)
    if stored == null:
        return RESULT_BLOCK_NOT_FOUND
    out_buffer.copy_channel_from(stored, VoxelBuffer.CHANNEL_SDF)
    return RESULT_BLOCK_FOUND

func _save_voxel_block(buffer: VoxelBuffer, position_in_blocks: Vector3i, lod_index: int) -> void:
    mutex.lock()
    blocks[position_in_blocks] = buffer
    mutex.unlock()

func _get_used_channels_mask() -> int:
    return 1 << VoxelBuffer.CHANNEL_SDF
```

| Member | Kind | Notes |
|---|---|---|
| `_load_voxel_block(out_buffer, position_in_blocks, lod_index)` | virtual | Fills `out_buffer`, a 16³ buffer, and answers a `RESULT_*` code. Without it nothing is found. |
| `_save_voxel_block(buffer, position_in_blocks, lod_index)` | virtual | Stores the block. `buffer` is the engine's: keep a copy of it, or let it go when the call is over. |
| `_get_used_channels_mask()` | virtual | The channels the stream stores. |
| `flush()`, `get_block_size()` | methods | The surface of `VoxelStream`. |
| `save_generator_output`, `compression_mode` | properties | Those of `VoxelStream`. |

The class cannot register the inherited `load_voxel_block`, `save_voxel_block`
and `get_used_channels_mask` next to these callbacks, so a script calls the
callbacks by their names, as above.

## Related: MagicaVoxel `.vox` import

Not a stream, but the supported way to bring external voxel models in:

- `VoxelVoxLoader.supports_extension(ext)` — reports `.vox` support.
- `VoxImporterPlugin` (editor plugin) additionally exposes:
    - `parse_vox_bytes(bytes)` → `PackedFloat32Array` of
      `(x, y, z, r, g, b)` per voxel from the first model.
    - `parse_vox_to_mesh(bytes)` → `ArrayMesh` built from the voxel data.

```gdscript
var plugin := VoxImporterPlugin.new()
var file := FileAccess.open("res://models/house.vox", FileAccess.READ)
var mesh := plugin.parse_vox_to_mesh(file.get_buffer(file.get_length()))
```
