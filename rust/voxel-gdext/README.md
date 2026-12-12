# `voxel-gdext` — Godot 4 GDExtension bindings

The thin binding layer: the only crate in the workspace that depends on the
[`godot`](https://godot-rust.github.io) crate (gdext) and exposes Rust symbols
to GDScript via `#[func]`/`#[base]`/`#[signal]`. All engine-agnostic logic lives
in [`voxel-core`](../voxel-core); this crate wraps it into Godot classes.

## Status

The **fixed-LOD and Variable LOD runtimes are functional**: the extension loads
in Godot 4.7+ and the paging/generation/meshing, editing, remeshing, RegionFiles
persistence, transition masks, topology events, collision_surface paths and
instancing run end-to-end. Canonical API compatibility is still partial: of the
73 documented classes, 38 are complete, 28 are partial and 7 are deferred, and
`api/compare_upstream.py` finds 57 methods, 38 properties, 3 signals and 22
constants missing against the pinned commit in a plain build (52 methods with
the two script classes built in), and no setter or getter missing of a
property that is there. No declaration differs in usage, order, hint or
default; 18 take or give any `Resource` where upstream names a base class,
since gdext cannot register an abstract base or make one extension class
inherit another. The numbers move with the work: `api/port_status.json` and
the compare script's output are the source, not this paragraph.

At upstream commit `44ef4bf1e9914fed7c02b5577c494ff11342d2d2`, the documented
API contains 73 public classes. The machine-readable
[`api/port_status.json`](api/port_status.json) manifest, enforced by
[`tests/port_status.rs`](tests/port_status.rs), tracks each class's status.
The extension also registers Rust-port/editor helpers which do not count as
upstream API coverage. Intentional deferrals include SQLite streams, multipass
generation and rigid-body physics integration.

### Class names

Documented classes that are exposed use **canonical names** matching the
upstream godot_voxel C++ module (`VoxelBuffer`, `VoxelMesherBlocky`,
`VoxelTerrain`, …), via the `#[class(rename = ...)]` attribute — the Rust
structs may keep a `GD` suffix (`VoxelBufferGD`) internally while ClassDB and
GDScript see `VoxelBuffer`.

Canonical upstream exceptions use the `ZN_` prefix to avoid Godot builtin
clashes: `ZN_FastNoiseLite` and `ZN_SpotNoise`. `ZN_Curve` is a Rust-port helper
listed separately in the status manifest and does not count toward the pinned
upstream class set.

Upstream's two commits after the pin were reviewed on 2026-12-12. The one
that changes the engine, `5c13111d` (nothing loads until a viewer is there; a
task with no viewer is as far as one gets), is ported.

## Build

```sh
cd rust
cargo build -p voxel-gdext              # debug .so/.dylib/.dll
cargo build -p voxel-gdext --release    # optimized
```

This is a `cdylib`; the artifact is `target/<profile>/libvoxel_gdext.so` (Linux),
`libvoxel_gdext.dylib` (macOS), or `voxel_gdext.dll` (Windows).

## Load in Godot 4.7

1. Copy `voxel_gdext.gdextension.in` → `voxel_gdext.gdextension` somewhere under
   `res://` (e.g. the crate dir). The template defaults to debug desktop
   artifacts (`cargo build -p voxel-gdext`) and release Android artifacts
   (`./scripts/android-build.sh`); switch the paths if you load a release desktop
   build.
2. (Re)open the Godot project — the editor scans for `.gdextension` files and
   loads the library on startup.
3. The classes are now available in GDScript:

```gdscript
var terrain = VoxelTerrain.new()
terrain.set_generator(VoxelGeneratorWaves.new())
add_child(terrain)
var viewer = VoxelViewer.new()
terrain.add_child(viewer)   # viewer must be a child of the terrain
```

### Verified

Tested headless against Godot 4.7.2.stable on Linux x86_64 (2026-12-12). Not
tested: an Android device, and the iOS, macOS and Windows builds.
The `smoke_test/` Godot project ships nineteen runnable checks plus a driver script.

**Reproducing on a clean checkout** — the compiled library is a git-ignored build
artifact, so build it first. The driver does everything:

```sh
cd rust
./voxel-gdext/smoke_test/run_smoke_test.sh          # debug build + all 19 checks
./voxel-gdext/smoke_test/run_smoke_test.sh --release
./voxel-gdext/smoke_test/run_smoke_test.sh --script-callbacks   # with the two script classes
```

A plain build leaves out `VoxelGeneratorScript` and `VoxelStreamScript`, a cargo
feature that makes every call from a script slower; the driver skips their check
there and runs all nineteen with `--script-callbacks`.

It (1) `cargo build`s `voxel-gdext`, (2) copies the `.so`/`.dylib` next to the
`.gdextension`, then runs:

- **`api_test.tscn`** — class
  registration, `VoxelTerrain` instantiate, `set_generator`, property round-trip,
  `VoxelBuffer` voxel read/write. The SDF edit is asserted **honestly**: before
  `_ready()` runs it reports the not-ready state (set=false, sdf=0.0) rather than
  a false positive.
- **`runtime_scene.tscn`** — builds a `VoxelTerrain` + `VoxelGeneratorWaves` +
  `VoxelViewer` in the tree, waits for a nonzero mesh upload and verifies the
  live SDF edition path.
- **`smoke_test.tscn`** — loads a scene containing a canonical `VoxelTerrain`
  node and verifies that the extension-backed scene starts successfully.
- **`runtime_correctness.tscn`** — verifies mesh replacement after edits,
  viewer-driven unload, invalid-input safety and RegionFiles persistence using
  public Godot-visible behavior.
- **`variable_lod_3.tscn`** — 3-LOD `VoxelLodTerrain` paging, split/join and
  negative coordinates.
- **`blocky_terrain.tscn`** — Type-channel Flat + baked blocky library
  rendering.
- **`instancer_streaming.tscn`** — `VoxelInstancer` streaming under a noise
  Type terrain: instance blocks follow mesh-block paging, spawn real nodes,
  and free them when the viewer leaves.
- **`mesher_api.tscn`** — canonical mesher API surface: base padding
  defaults, Transvoxel `build_mesh`/`build_transition_mesh`, Cubes
  materials/palette modes/`generate_mesh_from_image` (orientation pinned),
  Blocky `build_mesh` with a library, palette properties, and
  `VoxelRaycastResult` member composition.
- **`instancer_library.tscn`** — a `VoxelInstancer` taking its items from a
  `VoxelInstanceLibrary`: mesh levels of detail by distance, removal scenes
  and callbacks, instances under an edit, the debug draw and the scene dump.
- **`voxel_tool.tscn`** — the buffer, terrain and LOD-terrain tools
  (sphere/box/hemisphere/paste, rays, channels) and `VoxelMeshSDF` baking a
  Godot mesh in four modes, on the calling thread and on another with the
  same field, painted with `do_mesh`.
- **`graph_function.tscn`** — a graph built as upstream's editor builds one,
  through `VoxelGeneratorGraph.get_main_function()`: the node types and their
  ids, nodes, wires and the rules of wires, parameters and the resources a
  node takes, function nodes calling sub-functions, the graph saved with its
  resource, the signals a handler may answer by reading the function, a
  terrain generated from it, and the port's first model of a graph on the
  same nodes.
- **`lod_terrain_api.tscn`** — a `VoxelLodTerrain` with the look of its node,
  collision on the finest level only, its region extent, the debug draw of
  metadata and edited blocks, its scene dump, and that nothing loads until a
  viewer is there.
- **`modifiers.tscn`** — `VoxelModifierSphere` and `VoxelModifierMesh` as
  children of a `VoxelLodTerrain`: carving and adding on placement, restoring
  after a move or removal, hand edits kept, a modifier present while blocks
  load, and a large one applied over several frames.
- **`blocky_parity.tscn`** — cube tiles through the terrain mesh, the
  conventions of `VoxelBlockyLibrary`, a model's `.tres` round trip, rays
  against the collision boxes of blocky models, surface materials, and the
  `VoxelBoxMover`.
- **`type_library.tscn`** — blocky types: the attributes and their value
  tables, the ids and lookups of a `VoxelBlockyTypeLibrary`, the rotations
  baked from a base model, a save and a load, the id map as text and JSON,
  and a terrain meshed with the library.
- **`instancer_collision.tscn`** — the colliders a `VoxelInstancer` gives its
  instances: a `VoxelInstancerRigidBody` per instance with the shapes, layers
  and groups of its item, what freeing one does, the colliders an item limits
  to a distance from the viewer, `up_mode`, fading, and the typed normalmap
  generator override.
- **`script_classes.tscn`** — a generator and a stream written in GDScript:
  the engine calls `_generate_block`, `_load_voxel_block` and
  `_save_voxel_block` on its paging threads, a terrain meshes what the script
  writes and an edit saved by the script loads in another terrain; and every
  stream answers the surface of `VoxelStream`. The two classes are the cargo
  feature `script-callbacks`, which a plain build leaves out; the driver
  skips this check there and runs it with `--script-callbacks`.
- **`replication.tscn`** — the edited blocks of a server's terrain reaching a
  client as byte frames through a `VoxelTerrainReplicator`: only edited
  blocks, only to the peer whose area covers them, each revision once, garbage
  refused; a server with no player of its own sends the edits of a peer's area
  and builds no mesh, and holds nothing while it has no viewer; a peer area
  is refused while its terrain is out of the tree; a client keeps the frames
  of blocks it does not hold, and they are edited when its player gets
  there.
- **`persistence.tscn`** — every stored property of every registered
  `Resource` and `Node` class survives a save and a load: a `#[var]` on its
  own is neither shown in the inspector nor saved, so each property is
  exported and this check would notice one that is not.

## Android

`voxel-gdext` cross-compiles for Android arm64 (device) and x86_64 (emulator)
with the NDK. The build script works around the rustc↔NDK LLVM skew (the
NDK's `lld` is LLVM 21 in r29 as in r30, and can't parse the LLVM-22 objects
of `rustc` 1.96.1; the script forces rust's `lld` via `-fuse-ld=lld`) and
exports `CC`/`CXX` so that the link step, and any C a dependency builds, use
the NDK for the same target. The binding uses gdext and has no C++.

```sh
cd rust
./scripts/android-build.sh                                  # aarch64 .so (device)
./scripts/android-build.sh --target x86_64-linux-android    # x86_64 .so (emulator)
./scripts/android-build.sh --strip                          # drop the symbol table
```

Verified with NDK r30 (30.0.16248370), `ANDROID_API=21`, Godot `api-4-7`:
produces `target/<triple>/release/libvoxel_gdext.so` exporting
`gdext_rust_init`, 14.0 MB for arm64 and 14.7 MB for x86_64 unstripped, 11.4
MB and 13.1 MB stripped. The `.gdextension.in` carries matching `android.arm64`
and `android.x86_64` entries.

Loading the `.so` on a device is not verified: no Android run is part of the
checks, which are headless on Linux. The `[libraries]` keys an export needs
are Godot's to tell (its pages on the `.gdextension` file and on Android
plugins).
