# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository. Read this
first.

## What this project is

A voxel terrain engine for Godot 4 whose engine-agnostic runtime has been
substantially ported from the original C++ module
[Zylann/godot_voxel](https://github.com/Zylann/godot_voxel) to pure Rust. It
ships as a Godot GDExtension (`.so`/`.dylib`/`.dll`). The C++ runtime module is
gone and the Rust implementation is the source of truth, but the canonical
Godot API and production variable-LOD runtime are still being completed.

Do not use the number of registered classes as a completion metric. The pinned,
machine-checked API status lives in
[`rust/voxel-gdext/api/port_status.json`](rust/voxel-gdext/api/port_status.json).

The Rust code lives entirely under [`rust/`](rust/). The rest of the repo root
is legacy Godot-module scaffolding that is no longer used.

## Crate layout

A single Cargo workspace at `rust/`:

| Crate | Role | Knows about Godot? |
|---|---|---|
| [`voxel-core`](rust/voxel-core/) | The engine: math, storage, meshing, generation, terrain, streams, format. All hot paths. | **No** — pure Rust, `cargo test` without Godot. |
| [`voxel-gdext`](rust/voxel-gdext/) | Thin Godot 4 GDExtension binding. `#[func]`/`#[var]` wrappers delegate to `voxel-core`; canonical compatibility is partial. | Yes — only crate depending on the `godot` crate. |
| [`tsan`](rust/tsan/) | ThreadSanitizer tests (concurrency / paging / locks). | No. |
| [`fuzz`](rust/fuzz/) | `cargo-fuzz` / libFuzzer targets for byte-level parsers (vox, block_serializer, region_file). Separate workspace. | No. |
| [`cpp-baseline`](rust/cpp-baseline/) | C++ reference harnesses that regenerate parity golden data from the pinned upstream sources: the transvoxel tables, the transvoxel mesher and the FastNoiseLite engine. Not part of the runtime. | — |
| [`vendor/`](rust/vendor/) | Copies of crates the port needs to differ from what crates.io publishes, taken through `[patch.crates-io]`. Kept as published but for a listed patch. | — |

**The voxel-core ↔ voxel-gdext boundary is critical.** All logic and the entire
hot path live in `voxel-core` and never pay FFI cost per call. `voxel-gdext` only
converts types and forwards. Keep new logic in `voxel-core`, wrapped (if needed)
by a thin `#[func]` in `voxel-gdext`.

## Architecture: the data pipeline

The full pipeline runs end-to-end in pure Rust (no engine dependency), exercised
by `voxel-core`'s tests:

```
GraphGenerator (24+ node kinds: SDF/Curve/Noise/math/IO; uniform output compression)
   │  or  Waves / Flat / Noise / HeightmapNoise (simple generators; shared Arc curve)
   ▼
VoxelData  (SharedVoxelData worker handle: settings lock + per-LOD map RwLocks + SpatialLock3D)
   ▼
MeshBlockTask  (gather_voxels_cpu: 3×3×3 neighbours + generator gap-fill; SharedVoxelMesher = Arc<dyn VoxelMesher>)
   ▼
VoxelMesher  ◂── TransvoxelMesher (smooth SDF, regular cells, uniform fast-path)
            ◂── CubesMesher      (greedy/simple, palette)
            ◂── BlockyMesher     (voxel-model library + AO)
   ▼
MesherOutput { surfaces: Vec<Surface>, collision_surface }
   ▼
VoxelTerrainCore (paging orchestrator: paired viewers → data/mesh box diffing → load/mesh/unload)
   ▼
VoxelEngine foundation (generational volume/viewer registry, owns ThreadedTaskRunner)
```

Key modules in `voxel-core/src/`: `storage/` (VoxelBuffer, VoxelData, channels),
`meshers/` (transvoxel/blocky/cubes), `generators/` (graph, waves, flat, noise,
fast_noise2), `streams/` (region files, memory, compressed, save/load),
`terrain/` (VoxelTerrainCore paging), `tasks/` (threaded task runner),
`edition/`, `instancing/`, `modifiers/`, `format/vox/`.

## Class-naming scheme (important)

`voxel-gdext` registers Godot classes under **canonical names matching upstream
C++** (`VoxelBuffer`, `VoxelMesherBlocky`, `VoxelTerrain`, …) via the
`#[class(rename = ...)]` attribute. The Rust structs keep a `GD` suffix
internally (`VoxelBufferGD`); ClassDB and GDScript see the canonical name.

- When adding a class whose Rust struct ends in `GD`, add `rename = <Canonical>`
  to avoid leaking the suffix.
- Two canonical classes use a `ZN_` prefix because the bare name clashes with a
  Godot builtin (matching upstream): `ZN_FastNoiseLite` and `ZN_SpotNoise`.
  `ZN_Curve` is a Rust-port helper tracked separately from the pinned upstream
  class set.

## Build, test, verify

All commands run from `rust/` — from anywhere else, cargo does not see
`rust/rust-toolchain.toml` and builds with another compiler than the pinned
one:

```sh
cargo build --workspace                 # build everything
cargo test --workspace                  # run the current test inventory
cargo clippy --workspace --all-targets  # must be warning-clean
cargo fmt --check                       # must pass
cargo build -p voxel-core --target aarch64-linux-android   # cross-compile (pure-Rust core)
```

> For loading the built extension into a Godot project (desktop + Android + iOS,
> debug vs release, the `.gdextension` setup), see
> [`rust/docs/INTEGRATION.md`](rust/docs/INTEGRATION.md).

Toolchain is pinned in `rust/rust-toolchain.toml` (Rust 1.96.1).

### Test categories

- **voxel-core unit** (`src/`) — the bulk of correctness tests.
- **parity** (`tests/parity_suite.rs`) — Rust output against C++ golden data
  generated by `cpp-baseline`.
- **noise parity** (`tests/fastnoise_parity.rs`) — the noise engine against
  what upstream's own FastNoiseLite C++ prints, every value in the same bits.
- **integration** (`tests/end_to_end_pipeline.rs`) — the full pure-Rust pipeline.
- **transvoxel parity / sphere / tables** and the threaded edit/load/mesh stress
  test.
- **TSan** (`tsan/`) — data-race checks, on nightly with the standard library
  instrumented; the doctests are left out, which cannot take the flag:
  `RUSTFLAGS="-Zsanitizer=thread" cargo +nightly test -p tsan -Zbuild-std --target x86_64-unknown-linux-gnu --lib --tests`.
- **voxel-gdext unit/manifest tests** and Godot behavioral smoke scenes.

Test counts evolve during hardening. Trust current command output instead of a
copied count in documentation.

### Godot smoke tests

The Godot integration is verified with `rust/voxel-gdext/smoke_test/` (a real
Godot 4.7 project). The `.so` is a git-ignored build artifact, so on a clean
checkout build it first via the driver:

```sh
cd rust
./voxel-gdext/smoke_test/run_smoke_test.sh          # builds library + runs all 19 checks
# (api_test, runtime paging, smoke scene, runtime correctness,
#  3-LOD variable LOD, blocky terrain, voxel tools, graph function, instancer streaming,
#  instancer library, instancer collision, mesher API, modifiers,
#  LOD terrain API, blocky parity, type library, script classes,
#  replication, persistence)
./voxel-gdext/smoke_test/run_smoke_test.sh --script-callbacks   # the build with the two script classes
```

A plain build leaves out the script classes (a cargo feature, see the
conventions below) and the driver skips their check; `--script-callbacks`
builds with the feature and runs all nineteen. A check fails on the failures
the scene reports, and on what only its log shows: a Rust panic, a GDScript
error (it aborts the function it is in, so the assertions after it never
run), a terrain that could not shut down, or instances left behind at exit.

It runs `api_test.gd` (class registration, the `#[func]` surface, and that
every declared property is shown in the inspector or saved, with its hint),
`runtime_scene.tscn` (terrain + generator + viewer paging), `smoke_test.tscn`,
`runtime_correctness.tscn` (remesh, unload, invalid-input safety and
persistence), `voxel_tool.tscn` (buffer/terrain/LOD tools, the baked mesh SDF on either
thread and A*), `graph_function.tscn` (a graph built as upstream's editor
builds one, through `VoxelGeneratorGraph.get_main_function()`: the node types
and their ids, nodes, wires and the rules of wires, parameters and the
resources a node takes, function nodes calling sub-functions, the graph saved
with its resource, the signals a handler may answer by reading the function,
a terrain generated from it, the noise nodes giving what their resources
give (the port's noise and Godot's, which are the same bits, a gradient,
`FastNoise2` and the spots) with the range each has over a box, the sphere
heightmap, the outputs other than the SDF (a type, a single texture, weights
in both texture modes, and a blocky terrain from a graph), the performance
tuning on a generator and changed while a terrain runs, and the port's first
model of a graph on the same nodes), `mesher_api.tscn` (mesher build/material/palette behavior and
`VoxelRaycastResult` members), `instancer_library.tscn` (an instancer taking
its items from a `VoxelInstanceLibrary`: mesh levels of detail, removals,
edits under the instances, its debug draw and scene dump),
`instancer_collision.tscn` (the colliders an instancer gives its instances:
the body node per instance, its shapes, layers and groups, what freeing one
does, the colliders limited to a distance from the viewer, where "up" is on
the terrain, fading, and the typed normalmap generator override),
`modifiers.tscn` (sphere and mesh modifiers changing a `VoxelLodTerrain`),
`lod_terrain_api.tscn` (the look of a `VoxelLodTerrain`, collision by level,
its region extent, debug draw and scene dump, and that nothing loads until a
viewer is there), `blocky_parity.tscn` (cube
tiles through the terrain, the blocky library, a model's save and load,
rays against collision boxes, surface materials and the box mover),
`type_library.tscn` (blocky attributes, the ids and lookups of a
`VoxelBlockyTypeLibrary`, the rotations of its types, a save and a load, the
id map text and a terrain meshed with it), `script_classes.tscn` (a generator
and a stream written in GDScript, whose callbacks the engine calls on its
paging threads, and the base surface every stream answers; only in a build
with the `script-callbacks` feature), `replication.tscn` (the edited blocks
of a server's terrain reaching a client as byte frames through a
`VoxelTerrainReplicator`: only edited blocks, each revision once, a server
with no player of its own that holds nothing without a viewer, a client
keeping the frames of blocks it does not hold) and `persistence.tscn` (every stored property of every registered
Resource and Node class survives a save and a load). A permanent check is a
`.tscn` with its `.gd` in the smoke project, listed in `run_smoke_test.sh`; a
throwaway probe lives outside the repository.
Requires `godot` (4.7+) on `PATH`.

The registered surface is checked against the pinned upstream and renders
the documentation's class reference, both from dumps Godot makes of the
extension. Dump a build with `cargo build -p voxel-gdext --features
script-callbacks`, copied into the smoke project: the committed reference
lists the two script classes, which a plain build leaves out.

```sh
cd rust/voxel-gdext/smoke_test
godot --headless --path . --script api_dump.gd -- /tmp/api_dump.json
godot --headless --path . --script class_dump.gd -- /tmp/class_dump.json
cd ../..
python3 voxel-gdext/api/compare_upstream.py /tmp/api_dump.json   # what is missing or different
python3 voxel-gdext/api/render_class_reference.py /tmp/class_dump.json \
    > ../doc/source/api/class_reference.md                        # do not edit by hand
```

`compare_upstream.py` reads the properties upstream registers (usage, order,
groups, hints and the default each one is declared with) out of the git
history, so it needs the upstream objects; its lists of untyped arrays, of
base classes the port cannot stand in for and of defaults that differ on
purpose (`DEFAULT_DEVIATIONS`) are the documented deviations. A property the
port gives another default than upstream is a difference to fix or to list,
never to leave unmentioned. `port_status.json` is validated by
`voxel-gdext/tests/port_status.rs`: a class is `complete` only with every
pinned member and a behavioral test the test can find and that the smoke
driver runs.

## Conventions

- **Classes cannot inherit each other.** gdext 0.5 cannot make one class of
  the extension inherit another, so where upstream has a base class the
  classes that extend it are its siblings here (`VoxelTool` and its tools,
  `VoxelBlockyModel` and its kinds, `VoxelGenerator` and its generators), and
  each registers the base's surface itself. A property upstream types with
  such a base takes `Resource` here and checks the class.
- **A `#[var]` alone is saved nowhere.** It registers a property with no
  usage: no inspector shows it and no scene saves it. Every property also
  carries `#[export]`, and where upstream makes an exception,
  `#[var(usage_flags = [STORAGE])]` or `[EDITOR]` next to it.
- **No `#[func(rename = "…")]`.** In gdext 0.5.4 the quotes end up in the
  registered name, and on a virtual method also in the name it dispatches a
  script override by. A method keeps its Rust name; what Godot sees is that
  name without the `#[func(virtual)]` prefix `_`. So a virtual takes the Rust
  name of the inherited method it answers for (`generate_block` is
  `_generate_block`), and that inherited method cannot exist on the same
  class.
- **Both terrains stream.** `VoxelTerrain` and `VoxelLodTerrain` leave their
  `VoxelData` in the streaming mode `VoxelData::new()` picks, which is
  upstream's default: an edit needs loaded blocks, and on a LOD terrain the
  parent blocks the edit is downscaled into (that is what
  `is_area_editable` reports). Do not switch a paging terrain to the
  non-streaming flags in the binding: they make every block in bounds
  materializable, and the bounds are infinite by default.
- **The noise engine is vendored, and gives the bits of the C++.**
  `rust/vendor/fastnoise-lite` is the crates.io 1.1.1 with three sums of its
  3D OpenSimplex2 kernel as the C++ upstream and Godot wrap have them, taken
  through `[patch.crates-io]` in `rust/Cargo.toml`. That kernel has seams,
  where a last bit the other way becomes a jump, so a sum in it must stay
  written exactly as the C++ writes it, however equal another form looks.
  `voxel-core/tests/fastnoise_parity.rs` checks every value against what
  `cpp-baseline/dump_noise.cpp` prints from the pinned header: run it before
  changing the dependency or the copy. The copy stays as published but for
  what its `PATCH.md` lists, and is not formatted with the workspace.
- **Script callbacks are an opt-in cargo feature.** `VoxelGeneratorScript` and
  `VoxelStreamScript` (in `src/script_callbacks.rs`) need
  `godot/experimental-threads` to call GDScript on the paging threads. That
  guards every call into the extension with a mutex-guarded instance
  storage, so the two classes are not in a default build:
  `cargo build -p voxel-gdext --features script-callbacks` has them. Measured
  in release, the feature makes the smallest calls (`VoxelBuffer.get_voxel`,
  `set_voxel`) go from 0.04 µs to about 0.15 µs and a script filling a 16³
  block voxel by voxel from 0.13 ms to 0.7 ms, while the brushes and the
  array APIs, which do their work in Rust, stay within 15%. The CI workflow
  (`.github/workflows/rust.yml`) builds, lints and tests code under the
  feature with it on, and the smoke driver runs its scene with
  `--script-callbacks`. On GitHub the workflows are disabled (since
  2026-11-29), so a push starts none of them: run the commands of this file.
  A plain build also answers the main thread only: gdext hands the engine's
  interface to that thread, so a script calling the extension from another
  one panics there. The paging threads of a terrain are Rust and run core
  code; what they owe the main thread is deferred to it.

- **A signal a handler may answer by reading the emitter.** A `#[func]` that
  takes `&mut self` holds Godot's exclusive borrow of the object for the
  whole call, so every call back into it from a handler of a signal it emits
  fails, and in a build with the script callbacks waits forever.
  `VoxelGraphFunction` is read back that way (`node_name_changed`,
  `compiled`), so it keeps its state behind a `RwLock`, takes `&self` in
  every method, sends its signals through `self.to_gd().signals()`, and
  holds no lock while Godot is called back. Nor does it read another
  function under its own write lock: two functions each reading the other
  under their lock would wait forever.

- **No `unsafe`** in `voxel-core` production code (`#![deny(unsafe_op_in_unsafe_fn)]`;
  the only `unsafe` is in test helpers and `voxel-gdext`'s required
  `ExtensionLibrary` impl).
- Clippy clean, `cargo fmt` clean — enforced.
- Prefer returning `Result`/`Option` over `unwrap`/`expect` in production paths.
- New Godot-exposed methods: `#[func]` in `voxel-gdext`, delegating to logic in
  `voxel-core`.

## Known deferred / out-of-scope features

Not ported (tracked separately, intentionally omitted): GPU path (`gpu`,
`detail_rendering`, shaders), `sqlite` streams, `multipass` generator, physics
(Rapier). `voxel-core` deliberately stays pure-Rust (no C deps) so it
cross-compiles to Android/WASM cleanly.
