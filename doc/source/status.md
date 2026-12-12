# Status & roadmap

Honest, audited state of the C++ → Rust port. ✅ = works end-to-end,
🟡 = partially implemented (details noted), ⬜ = intentionally deferred or not
ported yet.

Track upcoming work as `R1`…`R9` in
[ROADMAP.md](https://github.com/sandsaber/godot_voxel_rust/blob/master/ROADMAP.md).
That file is the product queue; this page is the parity matrix.

## Engine core (`voxel-core`)

| Area | Status | Notes |
|---|---|---|
| Math / containers / threading | ✅ | Direct ports, heavily tested. |
| Voxel storage (`VoxelBuffer`, channels, compression, memory pool) | ✅ | In-memory block + per-voxel `MetadataValue` (int/float/string/bytes). Typed pool recycling deferred. |
| Block serializer v4 | ✅ | Voxel channels, `meta.vxrm` forest format, and the v4 metadata section persist: narrow `MetadataValue` (nil/int/float/string/bytes) + wide Godot Variants (Dictionary/Array/vectors/colors/packed arrays) via `streams::variant_wire` (R7 wide). Engine-only Variant types still skipped non-fatally. v2/v3 block payloads migrate in-memory on load (SDF remap + Variant conversion). |
| LZ4 / ZSTD compression | ✅ | LZ4 pure-Rust by default; ZSTD behind an optional feature (it bundles C). |
| Transvoxel mesher | ✅ | Regular + transition cells, texturing modes; verified against C++ goldens (bit-exact indices/masks, 1e-5 floats). Typed zero-copy SDF input (Wave 3 B1): monomorphized `build_regular_mesh` per channel depth, dyn-dispatch adapter only as fallback and for transition passes. |
| Cubes mesher | ✅ | Greedy + simple, palette; atlased mode deferred. Zero-copy typed-channel slice (`Cow<[u32]>` via `channel_typed_slice`) with per-voxel fallback (Wave 3 B5). |
| Blocky mesher | ✅ | Bake + AO + skirts + shadow occluders + mesh-face split + ortho-rotation + cutout sides. The variants of a type library (a model per combination of attribute values, the rotations turned from the base model) bake into the same model table. Inner-part AO is still a TODO; fluids are not meshed. |
| Simple generators (flat/waves/noise/heightmap/image) | ✅ | The noise of them is the FastNoiseLite C++ of the original module in the same bits: 15 872 values of every kind, fractal, cellular setting, rotation and warp are checked against what the pinned header prints (`fastnoise_parity`), and in Godot against Godot's own `FastNoiseLite`. A `FastNoiseLite` of Godot's with a domain warp is followed, and gives the same terrain. |
| Graph generator | ✅ | The graph is a `VoxelGraphFunction`: typed nodes in upstream's order, wires, parameters and function nodes calling sub-functions, lowered to the runtime graph. The noise nodes give what their resources give: the port's noise and Godot's, `FastNoise2` with its terrace and remap, a gradient and the spots. Every node type is computed, and a graph writes its type, single texture and weight outputs too. The range of each node over a box lets a generator fill the blocks far from the surface with one value, without a sample per voxel, by `sdf_clip_threshold`; the performance properties reach the generator while it runs, except `use_optimized_execution_map`, which is stored and steers nothing. |
| Region files (`.vxr` + `meta.vxrm`) | ✅ | Channel depths locked on first save. `convert_files` rewrites region/sector/block size. LRU eviction and cross-process file locking remain open. |
| Terrain paging (`VoxelTerrainCore`) | ✅ | Fixed-LOD and Variable-LOD clipbox planner, save-on-unload, viewer pairing, debug snapshot. |
| Rays, box movement, pathfinding | ✅ | Rays hit the collision boxes of blocky models or the first voxel with a value. The box mover is upstream's: it slides a box along Y, X and Z against the voxel boxes around it and climbs steps. A* walks agents two voxels tall on blocky terrain. |
| Multiplayer replication (R3) | 🟡 | Replication without a transport, checked in Godot: `VoxelTerrainReplicator` takes the edited LOD0 blocks of a server's terrain to each peer's area as whole-block frames ordered by revision. A server loads each peer's area with a viewer that asks for no mesh, walks its terrain once per change and gives at most 128 frames a poll; a client keeps the frames of blocks it does not hold yet and serves them when they load. The frames are bytes for the game to carry: there are no sockets. Edit deltas and the state of instancers remain open. |
| Edition (sphere/box/hemisphere/smooth/paste, DDA raycast, random-tick) | ✅ core | Tags-aware random-tick when a baked library is present. `MetadataValue` persists through save/load (narrow R7). |
| Instancing | ✅ core | Scatter math + per-mesh-block streaming. What an instance gets is drawn from its point's position, so an edit leaves alone every instance whose point did not move. `BlockInstanceData` drives MultiMesh or `PackedScene` roots. C++-only extras (per-instance persistence, instance generators, component bookkeeping, async tasks) remain out. |
| Modifiers | ✅ | Sphere and baked-mesh modifiers blend into every block a `VoxelLodTerrain` generates; the loaded blocks they cover are regenerated when they change, at every LOD, a bounded share per frame. Hand edits and stream-held blocks stay. Not applied by the single-LOD `VoxelTerrain`. |
| Mesh SDF (`VoxelMeshSDF`) | ✅ | A Godot mesh baked into a signed distance field in four modes, with a bounding hierarchy far from the mesh; `VoxelTool.do_mesh` paints it. Baked on the calling thread (`bake`) or on another (`bake_async`, checked once a frame so the game keeps running), the field is the same in every mode. |
| GPU compute / detail rendering / shaders | ⬜ | Deferred by design (keeps the core pure-Rust for Android/WASM). |
| SQLite streams | ⬜ | Deferred by design. |
| Rapier physics | ⬜ | Deferred by design. |

## Godot binding (`voxel-gdext`)

| Feature | Status | Notes |
|---|---|---|
| `VoxelTerrain` paging + rendering | ✅ | Viewer-driven, material override, colliders on by default with layer/mask/margin, the `VoxelNode` look on every mesh, debug draw, viewer network peers and block notifications, `convert_to_nodes`. Upstream's defaults: bounds infinite, a viewer sees 128 voxels. The terrain streams, as upstream's does: an edit needs loaded blocks. Nothing loads while there is no viewer, as upstream's since `5c13111d`. A viewer that asks for neither meshes nor colliders only keeps the data of its box loaded: no mesh is built for it. |
| Mesher selection (`mesher` property) | ✅ | Transvoxel, cubes, blocky. A blocky mesher takes a `VoxelBlockyLibrary` or a `VoxelBlockyTypeLibrary`; the mesher and its library are read when the terrain becomes ready, so assign them before it enters the tree. |
| Generators usable by terrain | ✅ | Flat / Waves / Noise / Heightmap / Image / Graph (Graph is never silent Waves). |
| Streams usable by terrain | ✅ | `VoxelStreamMemory`, `VoxelStreamRegionFiles` (inspector region/sector/`block_size_po2`, live `convert_files`, `meta.vxrm`) and a stream written in GDScript, `VoxelStreamScript`. Each carries the surface of `VoxelStream`, and saves LZ4-compressed by default, as `compression_mode` says; ZSTD is refused in this build, which has no zstd. A region files stream starts without a directory, as upstream's does, and says so once until one is given. |
| Generators and streams in GDScript | ✅ | `VoxelGeneratorScript` and `VoxelStreamScript` call `_generate_block`, `_load_voxel_block`, `_save_voxel_block` and `_get_used_channels_mask` on the paging threads. The inherited `generate_block`, `load_voxel_block`, `save_voxel_block` and `get_used_channels_mask` are not registered on them: gdext 0.5 cannot give a virtual and a plain method one name. |
| Editing terrain | ✅ tool | Live `VoxelToolTerrain` and `VoxelToolLodTerrain`: sphere/box/hemisphere/smooth/paste, batched per data block, tags-aware random-tick. An edit needs the blocks it touches to be loaded, and on a LOD terrain their parent levels: `is_area_editable` says whether one will go through. Metadata persists through save/load — including C++ Dictionary/Array payloads via the R7 wide codec; Object payloads stay unreadable by design (upstream `allow_objects = false`). |
| Raycast | ✅ | `VoxelTool.raycast` on every tool, in world space, with a `collision_mask`: it hits the surface of a smooth terrain, the collision boxes of blocky models (a shorter cube where the ray meets it) or the first voxel with a value of a cubes terrain, and answers a `VoxelRaycastResult` with the voxel, the one before, the distance and the normal of the face entered. `VoxelTerrain.raycast`, in floats, is this port's own. |
| Properties in the inspector and in files | ✅ | All 434 properties a plain build registers are shown in the inspector or saved with their resource, as upstream uses them, and 342 stored properties of 63 classes are checked to survive a save and a load (436 and 344 of 65 with the script classes built in). Their order, groups, hints and defaults are checked against upstream's registrations: of the properties upstream and the port share, three have another default on purpose (`VoxelFormat._data`, `VoxelLodTerrain.streaming_system` and `VoxelStreamRegionFiles.region_size_po2`). A property upstream types with a base class (`VoxelGenerator`, `VoxelMesher`, `VoxelStream`, `VoxelBlockyModel`...) takes any `Resource` here, since the port's classes cannot inherit each other. |
| Blocky models and types | 🟡 | `VoxelBlockyLibrary` bakes cube, mesh and empty models, with tiles per face, materials and collision boxes. `VoxelBlockyTypeLibrary` gives each combination of a type's attribute values a model index, kept in a saved id map; rotations are turned from the base model. Not yet: fluids are not meshed, `VoxelMesherBlocky` keeps `tint_mode` and its shadow occluders stored only. |
| `VoxelLodTerrain` | ✅ runtime | Production clipbox planner, 3-LOD smoke scene, upstream's defaults (`lod_distance` 48, bounds infinite), colliders by level, the `VoxelNode` look on every mesh, wireframe debug-draw (octree nodes, volume bounds, viewer clipboxes, edited blocks, voxels with metadata, loaded and active blocks), `convert_to_nodes`, scene dump, region extent, collider update delay, process callback, and nothing loaded until a viewer is there. Refused with an error and kept off: the legacy streaming system, threaded update, full-load mode, fading and GPU generation. Still stored only: the generated-block cache (as upstream keeps it) and the GPU/normalmap fields. |
| Instancer rendering | 🟡 | `VoxelInstancer` streams the items of a `VoxelInstanceLibrary` (or those of `add_item`) over the LOD0 mesh blocks of a terrain: MultiMesh items with up to four meshes as levels of detail by the distance to the viewer, scene items with a tree of nodes per instance. It stands on smooth and on blocky terrain, follows edits (only the blocks the brush remeshed are scattered again), and announces removed instances by the item's `removal_behavior`. An item with collision shapes gives each of its instances a collider, a `VoxelInstancerRigidBody` with the layers and groups of the item, everywhere or within `collision_distance` of the viewer; freeing the body removes the instance. Blocks fade in and out (`fading_enabled`, `fading_duration`) through the `u_lod_fade` instance shader parameter, and `up_mode` stands instances upright or away from the origin. Its debug draw shows the blocks as boxes and `debug_dump_as_scene` saves what it shows as a scene. Missing: `VoxelInstanceGenerator`, and persistence of the instances. |
| Editor plugins | 🟡 | `.vox` parsing real. Voxel Graph bottom panel is a working GraphEdit addon. Instancer plugin is still a stub host. |
| `VoxelStreamSQLite`, `VoxelVoxLoader` | 🟡 | Placeholders (path/extension validation only). SQLite is deferred by design. |

## What is left (and how big it is)

Tracked in ROADMAP; this is the honest size, not a new queue.

| Item | Size | Notes |
|---|---|---|
| **R9 — canonical API completion** (standing goal) | 8 staged cohorts | Machine-tracked in `rust/voxel-gdext/api/port_status.json`: `partial` → `complete` (pinned surface + behavioral test). See ROADMAP R9. |
| R3 network product — edit deltas, sockets/RPCs | Several stages | Replication of whole edited blocks is done and checked; the game carries the frames. |
| Graph editor polish, extra Image2D extras | Small–medium each | Not blocking generate→mesh→page→save. |

Intentionally **not** next: GPU, SQLite, multipass, Rapier, v2/v3 region migration, the R3 network product (sockets/RPCs/edit deltas).

## Performance & scaling

Wave 3 perf work (originally on the `rust/pilot` branch) lives here after an
explicit port; the pilot branch is retired.

- **`block_task_bench`** measures the pipeline the terrain actually drives
  (`MeshBlockTask::run_meshing` = generator gap-fill + 3×3×3 gather + mesher
  build, shared `MeshArraysPool`): a 16³ SDF sphere block meshes in **~58 µs**
  (~70 Melem/s) single-threaded on macOS arm64 (central block resident,
  26 neighbours gap-filled). The MT group meshes round-robin over positions
  inset from the volume faces (every gather queues the full 3×3×3) with no
  residency — 27 neighbours generated per block, ~280 µs per block
  single-threaded — and asserts every task is real work (never dropped,
  non-empty output): throughput scales **2.0× / 4.0× / 4.9×** on 2/4/8 scoped
  threads (16 blocks per thread, spawn included) — near-linear through 4
  threads, sublinear at 8 (shared pool, allocator, memory bandwidth).
  Sibling benches: `mesh_block_bench` (all-resident data through the real
  `ThreadedTaskRunner`), `transvoxel_bench` (kernel only).
- **`transvoxel_bench`** (kernel only): sphere_16 ~25 µs (~162 Melem/s),
  sphere_32 ~147 µs, sphere_64 ~909 µs on the same machine — within noise of
  the pre-port values. Since the Wave 3 genericization of
  `build_regular_mesh`, this bench measures the monomorphized typed path too;
  no measurable kernel-level win or regression from it.
- Port decisions: **B1** typed SDF input kept (hybrid: typed fast path for
  the regular mesh, adapter fallback + transition meshes); **B3** TLS
  free-list dropped as superseded — master's `MeshArraysPool` recycles via
  `Drop` on both `BlockMeshOutput` and `MeshUploadSnapshot`, which a
  thread-local cannot do once buffers cross threads; **B4** scratch-hoist
  was already on master, its regression test ported; **B5** kept for the
  cubes path (blocky half superseded by master's all-depths
  `ChannelData` dispatch).

## Test & verification status

- Workspace tests are the source of truth (do not treat a copied count in
  this file as current). Coverage: core unit tests, the parity suite,
  integration/stress, transvoxel C++ goldens, TSan (plain concurrency
  off-Linux), binding unit + `port_status` manifest, Godot smoke.
- **C++-golden parity** covers the transvoxel regular mesher + tables: the
  goldens are produced by compiling the *actual upstream C++* in
  `cpp-baseline`, and the comparator enforces bit-exact structural data. The
  same harness prints what upstream's FastNoiseLite header gives, and the
  noise engine of the port is checked to give every value in the same bits
  (the rest of the parity suite is Rust re-ports of upstream C++ unit tests,
  hand-computed values, and regression pins).
- Clippy/fmt enforced clean; release uses `panic = "unwind"` (so unit tests
  can `catch_unwind`) but FFI-facing code must still return errors instead of
  panicking — unwind across the Godot C ABI is undefined.
- Fuzz targets exist for `.vox` parsing and block/region payloads, with
  committed seed corpora (`rust/fuzz/seed_corpus/`).
- Godot smoke tests: a runnable 4.7 project with nineteen checks — class
  registration with property usage, hints and defaults, runtime paging, scene
  loading, runtime correctness (remesh/unload/safety/persistence), 3-LOD
  `VoxelLodTerrain`, blocky terrain, voxel tools (buffers, terrain, LOD
  tools, baked mesh SDF, A*), the graph function (typed nodes, wires,
  parameters, sub-functions, save and load), instancer streaming, the
  instancer library,
  instancer collision (bodies, distances, `up_mode`, fading), the mesher API,
  the modifiers, the LOD terrain's own members, blocky parity (tiles, models,
  rays, materials, the box mover), the type library, a generator and a stream
  written in GDScript (only in a build with the `script-callbacks` feature),
  replication, and the persistence of every stored property of every class. A
  check fails too on what only its log shows: a Rust panic, a GDScript error
  (it aborts the function it is in, so the assertions after it never run), a
  terrain that could not shut down, or instances left behind at exit.
- Not verified: a run on an Android device, and the iOS, macOS and Windows
  builds. The checks run headless on Linux, in Godot 4.7.2. The Android
  libraries build with NDK r30. CI on GitHub runs nothing: its four workflows
  (`Rust`, `Rust TSan`, `Rust Fuzz`, `Rust Audit`) are disabled there since
  2026-11-29, and a push starts none of them. What they would run is what was
  run here.
- Upstream's commits after the pin were reviewed on 2026-12-12. The one that
  changes the engine, `5c13111d` (nothing loads until a viewer is there; a
  task with no viewer is as far as one gets), is ported, and the first is
  checked in Godot for both terrains.
- The class reference is rendered from what the extension registers
  (`rust/voxel-gdext/api/render_class_reference.py`), and
  `rust/voxel-gdext/api/compare_upstream.py` checks the registered surface
  against the pinned upstream, usage, order, groups and hints included.
