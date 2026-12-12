# Patch of the vendored `fastnoise-lite` 1.1.1

`Cargo.toml` (the `Cargo.toml.orig` of the package), `README.md` and
`src/lib.rs` are the published package. `src/lib.rs` differs from it in three
sums of the 3D OpenSimplex2 kernel, each marked with a `// <godot_voxel>`
comment:

| Where | The published crate | The C++ |
|---|---|---|
| `single_open_simplex_2`, the second corner | `b = a + ax0 + ax0`, then `b > 1`, then `b - 1` | `b = a + 1`, then `b -= sign * 2 * x1`, then `b > 0` |
| `single_open_simplex_2`, between the two lattices | `a = a + (0.75 - ax0) - (ay0 + az0)` | `a += (0.75 - ax0) - (ay0 + az0)` |
| `single_domain_warp_open_simplex_2_gradient`, the second corner | as the first | as the first |

In exact arithmetic each pair is the same number. In floats each rounds
another way, by a last bit or a few. That is more than it sounds in this
kernel: 3D OpenSimplex2 has seams, where the term it adds along one axis
changes for another, and a last bit the other way anywhere before a seam lands
on the other side of it. A progressive warp of five octaves moved one position
0.0127 voxels apart over such a seam.

## Why the C++ is the reference

The C++ is `thirdparty/fast_noise/FastNoiseLite.h` of upstream godot_voxel at
its pinned commit (FastNoiseLite 1.1.1), the engine behind `ZN_FastNoiseLite`.
Godot's own `FastNoiseLite` wraps the same code (1.1.0, which differs in names
and visibility only: compiled from the same points, the two headers give the
same bits). So with these sums as the C++ has them, the port's noise is the
noise of the original module and of Godot's resource, bit for bit.

`voxel-core/tests/fastnoise_parity.rs` checks it against
`voxel-core/tests/golden/fastnoise_lite_cpp.txt`, which
`rust/cpp-baseline/dump_noise.cpp` prints from the real header: every value of
15 872 in the same bits. With the published sums, 130 of them differ.

## Dropping the patch

When a release of the crate computes these sums as the C++ does, delete this
directory, the `[patch.crates-io]` section of `rust/Cargo.toml` and this file's
row in `../README.md`, and run `cargo test -p voxel-core --test
fastnoise_parity`: it says whether the release is the same bits.

## Checksums of the published package

| File | SHA-256 |
|---|---|
| `Cargo.toml.orig` (here `Cargo.toml`) | `5f55b0738e798fee4cdcb9accb91ddf0b9a67b400cc3bac12f0d0f3df699f1dc` |
| `README.md` | `a2cf8e25a1eb47625852d3f669e975278acf7b26f99ecfc967d38531e6f83d58` |
| `src/lib.rs` (before the patch) | `9da0d9f8a820f4a10d8ffb59f6b4331c049d0c93d30e95f5b986f7ac2e562743` |

The package is MIT licensed (Jordan Peck and contributors); the license text
is at the top of `src/lib.rs`.
