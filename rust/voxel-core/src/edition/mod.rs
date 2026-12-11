//! ## Status
//! `ops` holds the single-buffer shape operations ported first; `voxel_tool`
//! is the shared [`VoxelTool`](voxel_tool::VoxelToolOps) engine every tool
//! target runs on (with single-buffer and terrain accesses); `raycast` is the
//! DDA voxel traversal.

pub mod box_mover;
pub mod floating_chunks;
pub mod mesh_sdf;
pub mod ops;
pub mod raycast;
pub mod voxel_tool;
pub mod voxel_tool_terrain;

pub use ops::{
    blend_sdf, box_blur, do_box, do_hemisphere, do_smooth, do_sphere, hemisphere_sdf,
    run_blocky_random_tick, EditMode, SdfBlendMode, VoxelToolBuffer,
};
pub use raycast::{voxel_raycast, VoxelRaycastHit, VoxelRaycastState};
