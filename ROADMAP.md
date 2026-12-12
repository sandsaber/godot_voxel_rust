# Roadmap

Big features after the C++ → Rust migration. Reference items as `R1`…`R9`
in commits. Statuses: ⬜ not started · 🟡 in progress · ✅ done for the
agreed product slice. Detail and the parity matrix live in
[doc/source/status.md](doc/source/status.md).

GPU / SQLite / multipass / Rapier / v2/v3 region migration / the R3
network product (sockets, RPCs, edit deltas) are **not** next. They need an
explicit go-ahead.

## R1 — Blocky terrain end-to-end ✅

Baked cube/mesh library + `VoxelMesherBlocky` reach `VoxelTerrain`.

- [x] Expose `VoxelBlockyLibrary` baking through the binding (models →
      `BakedLibrary` + `bake_library`)
- [x] Let `VoxelMesherBlocky` carry a library resource into the terrain
      pipeline
- [x] Smoke test: type-channel generator + blocky mesher renders visible
      blocks
- [x] `add_model` keeps Godot resources; cube/mesh/empty/fluid bake into the
      library
- [x] Bake assigned Godot mesh triangles (interior + cube-face split)
- [x] Side-cutout / ortho-rotation on mesh bake (`side_vertex_tolerance`,
      24 ortho bases, `side_cutout_enabled` → `bake_library`)

Leftover (deliberate skip, revisit with a material-library slice): the
blocky mesher, surface buckets, and the ArrayMesh upload already carry a
per-material index end-to-end (`material_{index}` surface names), but no bake
assigns material_id > 0 today — everything renders under the single terrain
`material_override`, which matches upstream's own VoxelLodTerrain ("No
multi-material supported yet"). MAX_SURFACES = 2 truncates richer meshes
anyway; a real slice needs the upstream material indexer + library resource
surface. Richer inspector peers remain open with it.

## R2 — VoxelLodTerrain paging & rendering ✅

Production clipbox planner is live (`VoxelTerrainCore::new_variable_lod` +
`try_process`). The Godot node pages, meshes, splits/joins and uploads
`ArrayMesh`es. A 3-LOD smoke scene covers viewer movement.

- [x] Wire planner decisions to stream load/save in the node
- [x] Render LOD blocks through the shared mesh-lifecycle path
- [x] Viewer-driven split/join in `_process`
- [x] Consume `RenderTopologyChanged` / per-block transition masks in Godot
- [x] Collision surfaces + inspector layer/mask/margin on both terrain nodes
- [x] `block_loaded` / `mesh_block_entered` signals on `VoxelLodTerrain`
- [x] Debug-draw overlay (clipbox leaves, volume bounds, viewer clipboxes,
      edited/metadata boxes). There is no legacy octree; "octree nodes" are
      resident mesh-block leaves.

Leftover: GPU/normalmap inspector fields are stored stubs (deferred by
design with the GPU path).

## R3 — Multiplayer / areas ✅ (protocol slice)

The boundary, interest index, and a transport-agnostic snapshot protocol
are live in `voxel-core::terrain::replication`. The `VoxelTerrainReplicator`
node bridges byte frames to any Godot transport (scripts own sockets/RPCs
by design). See [multiplayer.md](doc/source/multiplayer.md) for what the
node does, the frame, and its limits.

- [x] Write the replication boundary: what is authoritative (edits vs whole
      blocks), how it meets `try_edit_*`, dirty flags, LOD, and stream save
- [x] Port `VoxelAreaFinder` (who cares about which box; what to load/send) —
      `voxel-core::terrain::area_finder` reimplements upstream's linear
      `get_viewers_in_area` query with a spatial hash, deterministic results,
      a hostile-box cell budget, and `box_subtraction` for entered/exited
      interest boxes
- [x] Transport-agnostic protocol + reference bridge: length-prefixed
      snapshot frames (kind + version + block + revision + v4 serializer
      payload), per-peer interest via `VoxelAreaFinder`, revision-ordered
      client install, `VoxelTerrainReplicator` node bridging frames to any
      Godot transport. Sockets, RPCs and reliability are game-owned by
      design.
- [x] Audited end to end in Godot: a snapshot of a block the client does
      not hold is kept by the client and served when the block loads (it
      used to go into the storage ahead of the terrain, which then failed
      paging that block); one that arrives while the block loads is written
      after it; the server walks its terrain once per change, not once per
      peer per poll, and gives at most 128 frames a poll; a peer's area is
      loaded by a viewer that asks for no mesh, which the fixed-LOD terrain
      now honours; a poll does not lose the first edit after an empty one; a
      terrain without a viewer holds nothing, and a peer area needs its
      terrain in the scene tree.
- [ ] Network product: edit *deltas* (edits replicate as whole-block
      snapshots today), rejoin/reconciliation beyond revision drop, LOD>0,
      and actual socket/RPC wiring. Needs an explicit go-ahead.

## R4 — Terrain editing tools ✅

`VoxelTerrain.get_voxel_tool()` and `VoxelLodTerrain.get_voxel_tool()` return
a live `VoxelToolTerrain`. Sphere/box/hemisphere/smooth/paste run as one
storage transaction per overlapping data block.

- [x] `VoxelToolTerrain` backed by `VoxelTerrainCore` edits (sphere/box)
- [x] Batch sphere/box path in `voxel-core` (`try_edit_sphere` / `try_edit_box`)
- [x] Tool bound to `VoxelLodTerrain`
- [x] Hemisphere brush (`do_hemisphere`) in core and `VoxelToolTerrain`
- [x] Smooth mode (`do_smooth` box-blur) in core and `VoxelToolTerrain`
- [x] Paste (`do_paste`) and tags-aware blocky random-tick
- [x] In-memory per-voxel / block metadata + `for_each_voxel_metadata_in_area`

Persistence of that metadata is R7, not a hole in the tool.

## R5 — Instancing rendering ✅

- [x] MultiMesh upload from `scatter_from_buffer` / `scatter_test`
- [x] `InstanceBlock` map + stream with terrain mesh-block paging
- [x] Scene-item instancer: `VoxelInstancer.set_item_scene` switches an item
      to scene mode; every scattered instance then spawns a real `Node3D`
      (the scene root at the instance transform), streamed per LOD0 mesh
      block and freed on block exit — alongside the MultiMesh path, not
      replacing it.
- [x] `VoxelInstanceLibrary` wired into the node (`library` property):
      `VoxelInstanceLibraryMultiMeshItem` with up to four meshes as levels
      of detail, the look of the item, `removal_behavior` and the
      `_on_instance_removed` callback; `VoxelInstanceLibrarySceneItem` with
      its scene. A stateless scatter and a per-block remesh check keep an
      edit from moving the instances it does not touch.
- [x] Colliders, fading and debug drawing: an item with collision shapes
      gives each of its instances a `VoxelInstancerRigidBody` with the item's
      layers and groups, within `collision_distance` of the viewer or
      everywhere, and freeing the body removes the instance; blocks fade in
      and out (`fading_enabled`, `fading_duration`); `up_mode` stands
      instances upright or away from the origin; the debug draw shows the
      blocks and `debug_dump_as_scene` saves what it shows.

Leftover (deferred with the C++ richness gap): per-instance persistence,
instance generators, `VoxelInstanceComponent` bookkeeping, async generation
tasks.

## R6 — Graph editor parity ✅

- [x] `add_node` / `clear_graph` / `compile_graph` programmatic API
- [x] Assigning `VoxelGeneratorGraph` to terrain uses `GraphGenerator` (never silent Waves)
- [x] Compact `set_graph_json` parse for the documented node list
- [x] Wire `ExpressionNode` / `Image2D` into the graph runtime (`add_expression_node`, `add_image2d_node`)
- [x] Visual GraphEdit addon: apply/compile against `add_node` / `compile_and_sample`
- [x] `VoxelGraphFunction` with upstream's 32 methods, 3 properties, 2 signals and 58 constants, and `get_main_function()`: the graph is the generator's main function, in upstream's `graph_data` format
- [x] Every node type is computed, the last being `SdfSphereHeightmap`; the outputs other than the SDF (type, single texture, weights by layer, in both texture modes); the performance tuning of the generator: a block far from the surface is filled without sampling, in sections, and the properties hold while a terrain runs
- [x] Two node type constants upstream's enum has but its binding leaves out are bound (`NODE_OUTPUT_TYPE`, `NODE_CLAMP_C`)

Leftover: `use_optimized_execution_map` is stored but steers nothing (the
compiled graph leaves out the nodes no output reads, and skips none per
area); the
generator lowers its graph again on every call of `generate_block`,
`compile_and_sample`, `raycast_sdf_approx`, `generate_image_from_sdf` and
the bakes (about 25 µs a block and 3 µs a sample in a debug build, for a
four-node graph; a terrain lowers it once), where a cache keyed on every
function involved would lower once per change; editor polish.

The noise nodes came: the spots, the gradients (where a warp moves a
position, an axis at a time) and `FastNoise2_2D`/`3D`, each giving what its
resource gives. The range a noise node has over a box is what the noise can
give there (upstream's analysis, with numbers taken from the engine, several
of upstream's being below what the library does). And the engine under every
noise of the port is the FastNoiseLite C++ of upstream in the same bits:
`voxel-core/tests/fastnoise_parity.rs` checks 15 872 values against what the
pinned header prints, which found three sums of the published Rust crate
rounded another way, in a kernel whose seams turn a last bit into a jump. The
workspace carries the crate with them as the C++ has them
(`rust/vendor/fastnoise-lite`).

## R7 — Streams & metadata ✅

Forest format is locked on disk. `MetadataValue` persists through the v4
block serializer metadata section — narrow types (nil/int/float/string/
bytes) under app-specific tags; wide Godot Variants (Dictionary/Array/
vectors/colors/packed arrays) under the C++ tag 32 with the exact upstream
wire format. Engine-only Variant types (objects, callables, node paths,
transforms) are skipped non-fatally, matching upstream's
`allow_objects = false`.

- [x] `VoxelStreamRegionFiles` region/sector size wired into the stream
- [x] `convert_files` rewrites region/sector size on disk
- [x] `meta.vxrm` locks forest format (block/region/sector size + 8 channel
      depths)
- [x] **Narrow:** persist our `MetadataValue` (`nil`/`int`/`float`/`string`/
      `bytes`) in the v4 metadata section. Byte-compatible with C++ when the
      section is empty; `nil`/`int` round-trip both ways. Our worlds survive
      save/load, including `convert_files` rewrites and memory-stream paging.
- [x] **Wide codec (landed):** `voxel-core::streams::variant_wire` — a
      pure-Rust encoder/decoder for Godot's Variant binary wire format,
      integrated into the v4 metadata section under tag 32. C++
      custom-metadata entries with supported payloads (scalars, strings,
      vectors/rects/plane/quaternion/AABB/color, Dictionary, Array, packed
      arrays) now round-trip; engine-only payloads are skipped non-fatally.
      `DecodeLimits`-guarded (depth + count budgets).
- [x] **v2/v3 block-payload migration:** old-format block payloads (inside
      v3 region containers) load transparently — v2→v3 remaps the SDF
      channel from legacy unsigned snorm; v3→v4 converts raw Variant
      metadata to tagged VoxelMetadata entries. Both migrations run
      in-memory on deserialization. Leftover: region CONTAINERS older than
      v3 are still rejected (`RegionError::UnsupportedVersion`); only the
      block payloads inside v3 containers migrate.

## R8 — CI rework ✅

- [x] Automatic Rust CI on pushes and PRs (`verify`: fmt, tests, clippy in
      both feature flavors, the release build, the manifest gate). The Godot
      smoke tests and the Android build are `workflow_dispatch`.
- [x] Scheduled TSan, bounded fuzz, and `cargo audit`
- [x] Delete leftover C++ scons workflows
- [x] Make `verify` a required status check on `master`

On GitHub the four workflows (`Rust`, `Rust TSan`, `Rust Fuzz`, `Rust
Audit`) are disabled since 2026-11-29: none of the above runs on a push or a
schedule there, and `master` still asks for `verify`, which only `Rust`
gives. Enabling them is the owner's call.

## R9 — Canonical API completion (machine-checked) 🟡

**The standing goal after the Wave 3 port.** The tracker is
[`rust/voxel-gdext/api/port_status.json`](rust/voxel-gdext/api/port_status.json):
raise every non-deferred upstream class from `partial` to `complete`, where
`complete` = the pinned upstream API surface is exposed **and** its runtime
behavior is proven by an executable behavioral test. Kickoff state: 3/73
`complete`, 56 `partial`, 14 `deferred` (deferred stays deferred — out of R9
without an explicit go-ahead). State on 2026-12-12: 41 `complete`, 25
`partial`, 7 `deferred`; the manifest is the source, not this line.

**Process — every stage passes multi-role review before it is pushed** to
the working branch of `origin` (commits only; the project makes no pull
requests): at least upstream-parity (pinned XML surface vs binding), runtime
correctness, test-quality/evidence, and a verification runner
(fmt/clippy/tests/smoke executed); findings of REQUEST CHANGES block the
push until resolved. Roles rotate per stage.

Stages are themed cohorts; the exact class list is resolved from
`port_status.json` at stage kickoff (it is the source of truth, this list is
the plan):

- [x] **Stage 1 — Generators & noise** ✅ (7 of 11 flipped `complete`:
      VoxelGenerator, Flat, Noise, Heightmap, Image, Waves, ZN_SpotNoise —
      the latter with upstream-identical spot math. The 4 remaining
      `partial` carried recorded structural blockers: VoxelGeneratorGraph (its
      performance properties were stored; its panorama bakes and
      `get_main_function` came since, then every property but
      `use_optimized_execution_map` reached the generator, and it writes
      every output of a graph), VoxelGraphFunction (node types were not
      computed; its typed node model, its noise nodes, the sphere heightmap
      and the other outputs came since, and it is `complete` now), FastNoise2 (the FastNoiseLite engine stands in for the C++
      FastNoise2, and encoded node trees are stored), ZN_FastNoiseLite
      (`warp_noise` needed ZN_FastNoiseLiteGradient; both came `complete`
      since, with VoxelGeneratorNoise2D, their engine giving the bits of the
      C++). Two multi-role review rounds preceded the merge.)
- [x] **Stage 2 — Meshers & serialization** ✅ (5 of 7 flipped `complete`:
      VoxelMesher, VoxelMesherCubes, VoxelColorPalette, VoxelRaycastResult,
      VoxelBlockSerializer — ZSTD round-trips behind the optional feature,
      loudly rejected in the default pure-Rust build. Transvoxel and Blocky
      stay strong partial: 100% pinned surface + honored knobs
      (edge_clamp_margin, transitions_enabled, materials fallback), with
      texturing modes / mesh optimizer / tint / shadow occluders recorded as
      deferred core fronts. Two multi-role review rounds preceded the merge.
      Follow-up found by round 2 for Stages 4/5: pre-existing PhantomVars
      registered under suffixed names (`*_var`/`*_prop`) mask the pinned
      properties on VoxelTerrain (9 fields) and VoxelBlockyTypeLibrary
      (`_id_map_data`) — fix with those cohorts.)
- [ ] **Stage 3 — Streams**: `VoxelStream`, `VoxelStreamMemory`,
      `VoxelStreamRegionFiles` and `VoxelStreamScript` are `partial`: ZSTD
      is refused in the pure-Rust build, and the script class cannot register
      the methods it inherits.
- [ ] **Stage 4 — Terrain nodes & engine**: `VoxelViewer` is `complete`.
      `VoxelTerrain` and `VoxelLodTerrain` are `partial` over what needs the
      GPU or the legacy streaming system, which they refuse or keep stored
      only; `VoxelNode`, `VoxelEngine` and `VoxelDataBlockEnterInfo` are
      `partial`.
- [x] **Stage 5 — Blocky library surface** (complete: the models except the
      fluid one, the five attributes, `VoxelBlockyType` and
      `VoxelBlockyTypeLibrary`. Recorded: fluids are not meshed, and
      `VoxelMesherBlocky` keeps `tint_mode` and its shadow occluders stored
      only.)
- [x] **Stage 6 — Tools** (`VoxelTool`, `VoxelToolBuffer`, `VoxelToolTerrain`
      and `VoxelToolLodTerrain` complete)
- [x] **Stage 7 — Instancing**: `VoxelInstancer`, `VoxelInstanceLibrary`,
      `VoxelInstanceComponent`, `VoxelInstancerRigidBody` and `VoxelMeshSDF`
      are `complete`, with colliders, fading and `up_mode`. The three library
      items stay `partial`: `generator` and `persistent` are kept but not
      acted on, as there are no instance generators and no instances in a
      stream.
- [ ] **Stage 8 — Aux**: `VoxelBoxMover`, `VoxelAStarGrid3D` and the two
      modifiers are `complete`. `VoxelVoxLoader` is a placeholder, although
      the editor plugin parses `.vox` for real; `VoxelSaveCompletionTracker`
      is `partial`.

Done for a stage = every cohort class is `complete` in `port_status.json`
with cited tests, or `partial`/`deferred` with a recorded reason and a
concrete follow-up (structural blockers beyond the stage's scope are
recorded in the class evidence, not silently dropped).

## Deferred by design (no ETA)

GPU compute path / detail rendering / shaders, SQLite streams, multipass
generator, Rapier physics — intentionally out of scope to keep `voxel-core`
pure-Rust and cross-compilable. The R7-wide Variant *codec* and the R3
transport-agnostic *protocol* have landed; what still sits here is the
v2/v3 region migration and the R3 *network product* (sockets, RPCs,
reliability, edit deltas), until given a go-ahead.
