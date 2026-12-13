> [!IMPORTANT]
> **Development has moved to [sandsaber/Rivenfjord](https://github.com/sandsaber/Rivenfjord).**
> This repository is a read-only archive of the original Rust fork.
> Visit Rivenfjord for the current engine, [documentation](https://github.com/sandsaber/Rivenfjord/blob/master/doc/source/index.md)
> and [contribution guide](https://github.com/sandsaber/Rivenfjord/blob/master/CONTRIBUTING.md).

Voxel Tools for Godot
=========================

A voxel terrain engine for Godot Engine 4 whose engine-agnostic core has been
ported from C++ to Rust. The canonical Godot-facing API is still being ported.

This fork is a **pure Rust GDExtension** — no C++ module code remains. The
engine core (`voxel-core`) is engine-agnostic and fully unit-testable. The
Godot binding (`voxel-gdext`) provides a functional fixed-LOD runtime, a production Variable-LOD
`VoxelLodTerrain`, and a partial canonical API. It loads in Godot 4.7+.
See [Status](doc/source/status.md) and [Roadmap](ROADMAP.md).

> The checked-in verification commands cover workspace tests, Clippy,
> formatting, parity data and Godot smoke tests. Canonical API progress is
> tracked separately in
> [`rust/voxel-gdext/api/port_status.json`](rust/voxel-gdext/api/port_status.json).

![Blocky screenshot](doc/source/images/blocky_screenshot.webp)
![Smooth screenshot](doc/source/images/smooth_screenshot.webp)

Rivenfjord demo
---------------

Explore the [playable Godot project](rust/demo/README.md) on Linux with
Godot 4.7+, Vulkan and a Rust toolchain. The launcher builds the extension
if missing.

```bash
bash rust/demo/start.sh
```

Press **1** to visit the cabin, **2** for the jetty, **3** for the cave and
**4** for the summit. Press **Esc** for controls. The demo streams a seeded
coastline, voxelizes the cabin gables at startup and saves terrain, building
and vegetation edits. To create a native demo ZIP and check it in three
fresh Godot processes, run `python3 scripts/package-fjord.py` from `rust/`.
See [GPU measurements and verification](rust/docs/RIVENFJORD.md) for the
test route, measured frame times and limitations.

Features
---------------------------

- Realtime 3D terrain editable in-game (overhangs, tunnels, creation/destruction)
- Polygon-based: voxels are transformed into chunked meshes via the Transvoxel algorithm
- Fixed-LOD Godot terrain paging, editing, remeshing and collision generation
- `VoxelLodTerrain` with multi-viewer clipboxes or legacy octrees, optional
  threaded planning, transition masks and LOD fading
- Live mesh size changes between 16 and 32 voxels on both terrain nodes
- Voxel data streaming (memory, region files, generators)
- Minecraft-style blocky terrain with baked ambient occlusion
- Smooth terrain with level of detail (Transvoxel, Mixel4 and Single S4 texturing, optional mesh simplification)
- Procedural graph generator (24+ node types, expression nodes, image lookups)
- MultiMesh and scene instancing with collisions and persistent LOD0 layers
  in an explicit memory stream
- **Pure Rust core** — cross-compiles without Godot or C dependencies

Building
---------------

For a desktop project, build and test a native add-on with Rust, Python 3 and
Godot 4.7+ on your PATH.

```bash
cd rust
python3 scripts/package-desktop.py
```

Extract the ZIP from `rust/target/packages/` into the project directory
beside `project.godot`, then open the editor. The archive includes the native
library and its descriptor under `addons/voxel/`. Add `--script-callbacks`
for GDScript generators and streams or `--zstd` for the optional native codec.
To build just the library, run `cargo build --locked -p voxel-gdext --release`
from `rust/`.

For the full integration walkthrough (every platform: Linux/Windows/macOS,
Android, iOS; the `.gdextension` setup; debug vs release; verifying it loads),
see **[Integration guide](rust/docs/INTEGRATION.md)**.

Testing
---------------

```bash
cd rust
cargo test --workspace
cargo clippy --workspace --all-targets      # warning-clean
cargo fmt --check                           # clean
```

Project structure
---------------

```
rust/
├── voxel-core/          # Engine-agnostic Rust core (all logic)
│   ├── src/             # Core modules and unit tests
│   └── tests/           # C++ golden parity + integration/stress suites
├── voxel-gdext/         # Godot GDExtension binding (canonical API partial)
│   ├── src/             # Godot classes and voxel-core adapters
│   └── smoke_test/      # Godot 4.7 project + VoxelGeneratorGraph addon
├── cpp-baseline/        # C++ parity harness (reference data generation)
├── tsan/                # ThreadSanitizer tests
└── fuzz/                # cargo-fuzz targets
```

Status
---------------

The original C++ runtime module has been removed and `voxel-core` is the Rust
source of truth. The fixed-LOD and Variable-LOD GDExtension runtimes are
verified headless in Godot 4.7.2 on Linux. Canonical upstream compatibility
is still partial.

- Workspace tests, C++ golden parity suites and focused GDExtension tests cover
  the implemented paths; Clippy and formatting are enforced.
- Canonical API progress is tracked per class in
  [`rust/voxel-gdext/api/port_status.json`](rust/voxel-gdext/api/port_status.json).
- The headless Godot suite runs paging, generation, meshing, editing and
  persistence. On a Vulkan desktop, add `--render` to the
  [smoke driver](rust/docs/INTEGRATION.md#automated-smoke-tests-shipped)
  to check terrain coverage in Forward+ after camera movement.

What is still open (the rest of the canonical API, edit deltas for
multiplayer, the graph editor) is tracked in **[ROADMAP.md](ROADMAP.md)** and
in the status page. GPU, SQLite, multipass and Rapier are deferred until
explicitly designed; the port has no transport of its own for multiplayer.

Class names follow upstream godot_voxel (`#[class(rename=…)]`); see
[`AGENTS.md`](AGENTS.md) for the naming scheme.

Documentation
---------------

- [AGENTS.md](AGENTS.md) — repo guide for AI agents and contributors (architecture,
  crate layout, build/test/smoke commands, conventions).
- [MkDocs site](doc/source/index.md) — setup, architecture, class reference.
- [Status](doc/source/status.md) / [Roadmap](ROADMAP.md)
- [Integration guide](rust/docs/INTEGRATION.md) — how to build the extension and
  load it in a Godot project (Linux/Windows/macOS/Android/iOS).
- [Rust gdext binding](rust/voxel-gdext/README.md) — build, load, and verify in Godot.
- [Original upstream docs](https://voxel-tools.readthedocs.io/en/latest/)

Credits
---------------

Originally developed by [Zylann](https://github.com/Zylann/godot_voxel).
Rust port by the community. See the supporter list in the original project.
