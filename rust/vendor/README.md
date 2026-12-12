# Vendored crates

A crate is copied here when the port needs it to differ from what crates.io
publishes and nothing newer is published. A copy is the published package
exactly, but for what a `PATCH.md` inside it lists.

The workspace takes each through `[patch.crates-io]` in `rust/Cargo.toml`, so
`cargo fmt` and `cargo clippy` leave it alone, as they do any dependency. It is
not formatted: the difference from the published package is the patch and
nothing else, so it can be read whole.

| Crate | Published | Why it is here |
|---|---|---|
| `fastnoise-lite` | 1.1.1 | Three sums of its 3D OpenSimplex2 kernel rounded another way than the C++ they were ported from. |

The fuzz targets are another workspace and take the published crate: they
parse bytes and sample no noise.

To check a copy against what crates.io has: extract the published package (the
registry keeps it under `~/.cargo/registry/src/<index>/fastnoise-lite-1.1.1`)
and diff `src/lib.rs` with the copy here.
