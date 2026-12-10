//! ## Status
//! `ops` holds the single-buffer shape operations ported first; `voxel_tool`
//! is the shared [`VoxelTool`](voxel_tool::VoxelToolOps) engine every tool
//! target runs on (with single-buffer and terrain accesses); `raycast` is the
//! DDA voxel traversal.

pub mod ops;
pub mod raycast;
pub mod voxel_tool;
pub mod voxel_tool_terrain;

pub use ops::{box_blur, do_box, do_sphere, run_blocky_random_tick, EditMode, VoxelToolBuffer};
pub use raycast::{voxel_raycast, VoxelRaycastHit, VoxelRaycastState};
