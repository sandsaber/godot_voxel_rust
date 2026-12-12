# Building the extension

The engine ships as a **native GDExtension**: a compiled shared library
(`.so` / `.dll` / `.dylib`). You compile it with Cargo, then point a
`.gdextension` file at it (next page).

!!! note
    The full, platform-by-platform version of this guide — including Android
    NDK and iOS details — lives in the repository at
    [`rust/docs/INTEGRATION.md`](https://github.com/sandsaber/godot_voxel_rust/blob/master/rust/docs/INTEGRATION.md).

## Prerequisites

- **Rust toolchain** — the workspace pins Rust 1.96.1 in
  `rust/rust-toolchain.toml`; `rustup` installs it automatically on first
  `cargo` invocation.
- A **linker** for the target platform: the usual toolchain of the platform
  (GCC or Clang on Linux, the MSVC build tools on Windows, Xcode's command-line
  tools on macOS, the NDK on Android). There is no C++ to compile: the binding
  uses [gdext](https://godot-rust.github.io), which talks to Godot through its
  C interface and makes its own declarations from that interface header while
  it builds.
- **Godot 4.7+** to run the result (the binding is built against API 4.7).

## Desktop builds

All commands run from the `rust/` directory.

```sh
cargo build -p voxel-gdext --release
```

| Platform | Artifact |
|---|---|
| Linux x86_64 | `rust/target/release/libvoxel_gdext.so` |
| Windows x86_64 | `rust\target\release\voxel_gdext.dll` |
| macOS arm64 | `rust/target/release/libvoxel_gdext.dylib` |

Always use `--release` for real use: the release profile enables
`opt-level = 3`, fat LTO and `panic = "unwind"`, and gives a library of about
14 MB on Linux x86_64, symbols included. Debug builds are about 370 MB and
much slower.

## Mobile builds

- **Android**: requires the NDK (verified with r30, which like r29 ships
  LLVM 21). Use the bundled helper, which works around the LLVM-version skew
  with `rustc`:

  ```sh
  export ANDROID_NDK_HOME="$ANDROID_SDK/ndk/30.0.16248370"
  ./scripts/android-build.sh                         # aarch64 device .so
  ./scripts/android-build.sh --target x86_64-linux-android   # emulator
  ./scripts/android-build.sh --strip                 # 14 MB down to 11.4 MB
  ```

- **iOS**: `rustup target add aarch64-apple-ios`, then
  `cargo build -p voxel-gdext --target aarch64-apple-ios --release`
  (Xcode's linker is needed for the `.dylib`).

The engine core itself (`voxel-core`) is pure Rust and cross-compiles to
Android with `rustc` alone (`cargo build -p voxel-core --target
aarch64-linux-android` needs no NDK: a library is not linked). It has no C
dependency in its default build.

## Verifying the build

```sh
cargo test --workspace        # unit, parity and integration tests
cargo clippy --workspace --all-targets
cargo fmt --check
```

To verify the extension actually loads in Godot, run the shipped smoke tests
(requires `godot` 4.7+ on `PATH`):

```sh
cd rust
./voxel-gdext/smoke_test/run_smoke_test.sh
```

This builds the library, then runs a real Godot project with nineteen checks:
class registration, terrain paging, editing, the LOD terrain, blocky terrain,
the graph function, instancing with colliders, modifiers, replication and the
persistence of every stored property. It needs Godot 4.7 or later.
