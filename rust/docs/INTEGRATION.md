# Integrating the Rust voxel GDExtension into a Godot project

This is a **native GDExtension** (a compiled `.so` / `.dll` / `.dylib`), not pure
GDScript. So yes — you must **compile** the library for your platform, then point
a `.gdextension` file at it. This guide covers desktop (Linux/Windows/macOS),
mobile (Android), and iOS.

> Godot **4.7+** is required (`compatibility_minimum = 4.7`). The checks run
> on **Godot 4.7.2** on Linux. The binding uses the `godot` crate (godot-rust
> 0.5.4, `api-4-7`), which talks to Godot through its C interface: there is no
> C++ in the library, and no `godot-cpp`.

---

## TL;DR (Linux desktop, 60 seconds)

```sh
cd rust
cargo build -p voxel-gdext --release          # → rust/target/release/libvoxel_gdext.so
cp rust/voxel-gdext/voxel_gdext.gdextension.in ../your_godot_project/voxel_gdext.gdextension
# edit the .gdextension: set linux.x86_64 path to the built .so
```

Then open the Godot project — the editor loads the library on startup, and the
`VoxelTerrain`, `VoxelBuffer`, `VoxelGeneratorWaves`, … classes appear.

---

## Prerequisites

- **Rust toolchain** matching `rust/rust-toolchain.toml` (Rust 1.96.1). `rustup`
  auto-installs it on first `cargo` invocation in `rust/`.
- **Godot 4.7+** to run the project.
- A **linker** for each target: the platform's usual toolchain (GCC or Clang
  on Linux, the MSVC build tools on Windows, Xcode's command-line tools on
  macOS and iOS, the NDK on Android). The workspace has no C++ to compile: the
  `godot` crate is gdext, which declares Godot's C interface itself when it
  builds, and `voxel-core` is pure Rust in its default build.

> **What needs the toolchain?** Only the last step, linking the `.so`, `.dll`
> or `.dylib`. Everything else is `rustc`.

---

## Step 1 — build the library

### Debug vs release

| Profile | Command | Size (Linux x86_64) | When to use |
|---|---|---|---|
| debug | `cargo build -p voxel-gdext` | ~370 MB | Development (fast compile, has debug symbols, asserts on) |
| **release** | `cargo build -p voxel-gdext --release` | ~14 MB | **Production / actual use** (LTO=fat, opt-level 3, panic=unwind) |

For distribution or real gameplay, **always use `--release`** — debug builds are
huge and slow.

### Linux (x86_64)

```sh
cd rust
cargo build -p voxel-gdext --release
# → rust/target/release/libvoxel_gdext.so
```

No extra setup: the usual linker of the distribution links the library.

### Windows (x86_64)

Build **on Windows** with the `x86_64-pc-windows-msvc` (or `-gnu`) target:

```powershell
cd rust
cargo build -p voxel-gdext --release
# → rust\target\release\voxel_gdext.dll
```

Requires the **MSVC build tools** (Visual Studio Build Tools), which give the
linker. Cross-compiling *from* Linux is possible by installing the
`x86_64-pc-windows-gnu` target and a mingw-w64 toolchain, but building natively
on Windows is simplest.

### macOS (arm64 / Apple Silicon)

```sh
cd rust
cargo build -p voxel-gdext --release
# → rust/target/release/libvoxel_gdext.dylib
```

For an Intel (x86_64) build, add the `x86_64-apple-darwin` target. For a
universal binary, build both slices and `lipo` them together, then point the
`macos` key (below) at the result. Requires Xcode's command-line tools, for
the linker.

### Android (arm64 device / x86_64 emulator)

This needs the **Android NDK** and the bundled helper script, which works around
a known rustc/NDK LLVM-version skew:

```sh
cd rust
# Set ANDROID_NDK_HOME before running. Verified with NDK r30 (30.0.16248370).
export ANDROID_NDK_HOME="$ANDROID_SDK/ndk/30.0.16248370"
./scripts/android-build.sh                       # aarch64 .so (device)
./scripts/android-build.sh --target x86_64-linux-android   # x86_64 .so (emulator)
# → rust/target/aarch64-linux-android/release/libvoxel_gdext.so
./scripts/android-build.sh --strip               # drop the symbol table
```

The script forces rust's bundled `lld` (the NDK's own is LLVM 21, r29 as r30,
and cannot parse the LLVM-22 objects of `rustc` 1.96.1) and exports `CC`/`CXX`
at the NDK clang, so that any C the build needs and the link step use the NDK.
The release libraries are 14.0 MB for arm64 and 14.7 MB for x86_64, symbols
included, and 11.4 MB and 13.1 MB stripped.

> **Not verified on a device.** The cross-build is checked; loading the `.so`
> in a Godot Android export is not part of the checks, and the `[libraries]`
> keys the export needs are Godot's to tell (its page on the `.gdextension`
> file and on Android plugins).

### iOS (arm64)

Requires **Xcode** (macOS host). Add the target and build:

```sh
rustup target add aarch64-apple-ios
cd rust
cargo build -p voxel-gdext --target aarch64-apple-ios --release
# → rust/target/aarch64-apple-ios/release/libvoxel_gdext.a (static) or .dylib
```

Packaging into an iOS app needs Xcode and a Godot iOS export template that
loads the extension. Neither the iOS build nor the packaging is part of the
checks here, which run on Linux.

---

## Step 2 — create the `.gdextension` file

Copy the template into your Godot project (under `res://`) and rename it:

```sh
cp rust/voxel-gdext/voxel_gdext.gdextension.in  your_project/addons/voxel/voxel_gdext.gdextension
```

Then edit it so the `[libraries]` paths point at your built artifact. Paths are
**relative to the `.gdextension` file** (`res://`-prefixed):

```ini
[configuration]
entry_symbol = "gdext_rust_init"
compatibility_minimum = 4.7
reloadable = true              # hot-reload class changes on Linux/macOS without editor restart

[libraries]
# Point each platform key at the artifact you built for it. Use one or more.
linux.x86_64   = "res://addons/voxel/libvoxel_gdext.so"
windows.x86_64 = "res://addons/voxel/voxel_gdext.dll"
macos          = "res://addons/voxel/libvoxel_gdext.dylib"
android.arm64  = "res://addons/voxel/libvoxel_gdext.android.arm64.so"
ios            = "res://addons/voxel/libvoxel_gdext.ios.dylib"
```

> The `entry_symbol` must be exactly `gdext_rust_init` — it is generated by
> the `#[gdextension]` macro in `voxel-gdext/src/lib.rs`. Don't change it.

You only need the key(s) for the platform(s) you actually ship; Godot ignores the
others. Either copy the built binary into your project (recommended for
distribution) **or** point the path straight at `rust/target/...` (handy during
development).

---

## Step 3 — use it in Godot

1. (Re)open the Godot project. The editor scans for `.gdextension` files on
   startup and loads the library. Watch the **Output** log for the line gdext
   prints when it initializes:
   ```
   Initialize godot-rust (API v4.7.stable.official, runtime v4.7.2.stable...)
   ```
   The extension itself prints nothing when it loads: only errors.
2. The classes are now available. Add a `VoxelTerrain` node, give it a
   `VoxelGeneratorWaves` (or other generator) resource, and add a `VoxelViewer`
   child:

```gdscript
var terrain = VoxelTerrain.new()
terrain.set_generator(VoxelGeneratorWaves.new())
add_child(terrain)
var viewer = VoxelViewer.new()
terrain.add_child(viewer)   # viewer MUST be a child of the terrain
```

> **Class names:** classes are registered under **canonical upstream names**
> (`VoxelBuffer`, `VoxelMesherBlocky`, `VoxelTerrain`, …). Three noise/curve
> classes use a `ZN_` prefix to avoid clashing with Godot builtins:
> `ZN_FastNoiseLite`, `ZN_SpotNoise`, `ZN_Curve`.

---

## Verifying it works

### Automated smoke tests (shipped)

The repo includes a runnable Godot project that verifies the binding:

```sh
cd rust
./voxel-gdext/smoke_test/run_smoke_test.sh    # builds library + runs all 19 checks
./voxel-gdext/smoke_test/run_smoke_test.sh --script-callbacks   # with the two script classes
```

It builds the library, copies it next to the `.gdextension`, and runs the
nineteen checks: `api_test.gd` (class registration, the `#[func]` surface,
and that every declared property is shown in the inspector or saved),
`runtime_scene.tscn` (paging, generation and editing), `smoke_test.tscn`,
`runtime_correctness.tscn` (remesh, unload, invalid-input safety and
persistence), 3-LOD variable LOD, blocky terrain, the voxel tools (with the
baked mesh SDF and A*), the graph function (typed nodes, wires, parameters,
sub-functions, save and load), instancer streaming, the instancer library (items,
mesh levels of detail, removals, edits, debug draw and scene dump), instancer
collision (a body node per instance with the shapes, layers and groups of its
item, colliders limited to a distance, `up_mode`, fading), the
mesher API (canonical mesher surface: paddings, build paths, palette modes,
generate_mesh_from_image, raycast-result members), the modifier nodes, the
LOD terrain's own members (look, collision by level, region extent, debug
draw, scene dump), blocky parity (cube tiles through the terrain, the
blocky library, a model's save and load, rays against collision boxes,
surface materials, the box mover), the type library (blocky types, their
attributes and rotations, ids, lookups, a save and a load, a terrain meshed
with it), the script classes (a generator and a stream written in GDScript,
called on the paging threads, and the surface every stream answers; only in a
build with the `script-callbacks` feature), replication (the edited blocks of
a server's terrain reaching a client as byte frames, from a server with no
player of its own too, and kept by a client for blocks it does not hold yet)
and persistence (every stored
property of every registered class survives a save and a load). Requires
`godot` (4.7+) on `PATH`. A check fails, too, when a terrain of its scene
could not shut down.

`VoxelGeneratorScript` and `VoxelStreamScript` call GDScript from the paging
threads, which needs the `godot` crate's `experimental-threads`. That guards
every call into the extension, so a script that sets voxels one by one takes
2 to 5 times longer, while the brushes and the array APIs are not affected.
The two classes are therefore opt-in, a cargo feature of `voxel-gdext`:

```sh
cargo build -p voxel-gdext --features script-callbacks
```

A build without it has no script classes; the smoke driver skips their check
there and runs all nineteen with `--script-callbacks`.

Run cargo from `rust/`: from anywhere else it does not find
`rust-toolchain.toml` and builds with another compiler than the pinned one.

ThreadSanitizer runs on nightly with the standard library instrumented; the
doctests are left out, since they cannot take the flag:

```sh
cd rust
RUSTFLAGS="-Zsanitizer=thread" cargo +nightly test -p tsan -Zbuild-std \
    --target x86_64-unknown-linux-gnu --lib --tests
```

### Manual check

If Godot fails to load the extension, common causes:
- **Path wrong** in `.gdextension` — the `res://` path must resolve to an actual
  built file. Check the editor log for "Could not load GDExtension library".
- **`entry_symbol` typo** — must be `gdext_rust_init`.
- **Wrong architecture/profile** — e.g. a debug `.so` where release was expected,
  or an arm64 binary on x86_64. Rebuild for your platform.
- **Missing C runtime** (Windows) — ensure the MSVC redistributable matches the
  build.

---

## Distribution checklist

For shipping a game:
1. Build **release** for every target platform you ship.
2. Place each binary under your project (e.g. `addons/voxel/`).
3. Keep only the matching `[libraries]` key(s) per platform.
4. Do **not** commit the binaries to version control — they are build artifacts
   (already covered by `.gitignore`).

---

## See also

- [`AGENTS.md`](../../AGENTS.md) — architecture, crate layout, the
  voxel-core↔voxel-gdext boundary, build/test commands.
- [`voxel-gdext/README.md`](../voxel-gdext/README.md) — binding-specific build
  notes and the class-naming scheme.
- [`voxel-gdext/smoke_test/run_smoke_test.sh`](../voxel-gdext/smoke_test/run_smoke_test.sh)
  — a working reference for the desktop build+load+verify flow.
