//! Voxel modifiers: shapes blended into terrain after generation.
//!
//! Port of the engine-agnostic half of `modifiers/voxel_modifier*.{h,cpp}`.
//! A modifier covers a box of the terrain and blends the signed distance of
//! a shape (a sphere, or a mesh baked into a field) into the SDF of the
//! voxels generated there. `SharedModifierStack` shares them between the
//! threads generating blocks and the thread changing them, and
//! `ModifierGenerator` wraps a generator so its blocks come out modified.

pub mod stack;

pub use stack::{
    sdf_blend, MeshModifier, ModifierContext, ModifierGenerator, ModifierStack, SdfOperation,
    SharedModifierStack, SphereModifier, VoxelModifier,
};
