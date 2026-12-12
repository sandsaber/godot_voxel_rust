//! High-level voxel editing interface shared by every `VoxelTool` implementation.
//!
//! Port of the engine-agnostic half of `edition/voxel_tool.cpp`,
//! `edition/voxel_tool_buffer.cpp` and `edition/funcs.h`: brush state, the
//! lower-level access contract each target implements, and the shape, blur and
//! paste operations expressed against that contract.
//!
//! Targets provide a [`VoxelToolAccess`] (a single [`VoxelBuffer`] through
//! [`BufferToolAccess`], or a paged terrain). Operations live in
//! [`VoxelToolOps`], which combines that access with a [`VoxelToolState`]. The
//! Godot-facing `VoxelTool` class hierarchy lives in `voxel-gdext`.

use crate::math::conv;
use crate::math::funcs::{self, interpolate_trilinear_f32};
use crate::math::sdf::{self, SdfRoundConePrecalc};
use crate::math::vector3::math as v3;

use super::mesh_sdf::MeshSdf;
use super::raycast::voxel_raycast;
use crate::generators::graph::{CompiledGraph, CompiledScratch, GraphInputs, GraphOutput};
use crate::math::{Box3i, Color, Color8, Transform3f, Vector3f, Vector3i, Vector4i};
use crate::storage::mixel4;
use crate::storage::voxel_buffer::{
    channel_id_from_index, get_default_raw_value, raw_voxel_to_real, real_to_raw_voxel,
    MAX_CHANNELS, SDF_FAR_INSIDE, SDF_FAR_OUTSIDE,
};
use crate::storage::{
    Allocator, ChannelDepth, ChannelId, MetadataValue, VoxelAreaEditor, VoxelBuffer,
};
use std::sync::Arc;

/// How a brush combines its shape with existing voxels. Matches upstream
/// `VoxelTool::Mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ToolMode {
    /// Union: voxels inside the shape become solid.
    Add = 0,
    /// Difference: voxels inside the shape become empty.
    Remove = 1,
    /// Replace: voxels inside the shape take the shape's value.
    Set = 2,
    /// Blend a material into the indices/weights channels where the shape is.
    TexturePaint = 3,
}

impl ToolMode {
    /// Mode from its GDScript enum value.
    pub fn from_index(index: i32) -> Option<Self> {
        match index {
            0 => Some(Self::Add),
            1 => Some(Self::Remove),
            2 => Some(Self::Set),
            3 => Some(Self::TexturePaint),
            _ => None,
        }
    }

    /// GDScript enum value of this mode.
    pub const fn index(self) -> i32 {
        self as i32
    }
}

/// Texture-paint brush parameters. Matches upstream `ops::TextureParams`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureParams {
    /// Maximum weight the painted material can reach, in `0.0..=1.0`.
    pub opacity: f32,
    /// How fast the weight ramps up below the shape surface.
    pub sharpness: f32,
    /// Material index to paint, in `0..16`.
    pub index: u32,
}

impl Default for TextureParams {
    fn default() -> Self {
        Self {
            opacity: 1.0,
            sharpness: 2.0,
            index: 0,
        }
    }
}

/// Rejected brush input. Each variant names what the caller passed wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolInputError {
    /// Channel index is not in `0..MAX_CHANNELS`.
    InvalidChannel,
    /// A float argument is NaN or infinite.
    NonFiniteInput,
    /// `set_texture_index` only accepts `0..16`.
    InvalidTextureIndex,
    /// `smooth_sphere` only accepts blur radii in `1..=64`.
    InvalidBlurRadius,
    /// Sphere radii must be at least `0.01`.
    InvalidSphereRadius,
    /// `do_path` needs at least two points.
    TooFewPathPoints,
    /// `do_path` needs one radius per point.
    MismatchedPathLengths,
    /// The operation only works when the edited channel is SDF.
    RequiresSdfChannel,
    /// A mask channel index is not in `0..MAX_CHANNELS`.
    InvalidMaskChannel,
    /// The target cannot hold voxel metadata.
    MetadataUnsupported,
    /// A writable-list value is negative.
    InvalidWritableValue,
    /// The edit would affect voxels the target cannot currently write.
    AreaNotEditable,
    /// The target area is smaller than `2 * blur_radius`.
    AreaSmallerThanBlurRadius,
    /// The stamp buffer has an empty size.
    EmptyStamp,
    /// `run_blocky_random_tick` needs a positive batch size.
    InvalidTickBatchCount,
    /// `run_blocky_random_tick` needs a non-negative voxel count.
    InvalidTickVoxelCount,
    /// The area has a negative extent.
    InvalidAreaSize,
    /// A work buffer could not be allocated.
    AllocationFailed,
    /// The target failed while publishing the edit.
    EditFailed,
    /// A mesh brush was placed with a singular or non-finite transform.
    InvalidTransform,
    /// A mesh brush covers more voxels than the port edits in one operation.
    BrushTooLarge,
    /// A graph brush has no SDF output node.
    GraphWithoutOutput,
}

/// Shared brush state of every `VoxelTool` implementation. Defaults match the
/// upstream `VoxelTool` constructor.
#[derive(Debug, Clone, PartialEq)]
pub struct VoxelToolState {
    /// Value written by blocky brushes (all non-SDF channels).
    pub value: u64,
    /// Value written by blocky brushes in [`ToolMode::Remove`] (air).
    pub eraser_value: u64,
    channel: u8,
    mode: ToolMode,
    sdf_scale: f32,
    sdf_strength: f32,
    /// Whether `raycast` computes the hit normal.
    pub raycast_normal_enabled: bool,
    texture: TextureParams,
    /// When true, operations are allowed even if the affected area is partially
    /// outside the bounds of editable voxels.
    pub allow_out_of_bounds: bool,
}

impl Default for VoxelToolState {
    fn default() -> Self {
        Self {
            value: 0,
            eraser_value: 0,
            channel: ChannelId::Type as u8,
            mode: ToolMode::Add,
            sdf_scale: 1.0,
            sdf_strength: 1.0,
            raycast_normal_enabled: true,
            texture: TextureParams::default(),
            allow_out_of_bounds: false,
        }
    }
}

impl VoxelToolState {
    /// Default state editing `channel`.
    pub fn with_channel(mut self, channel: ChannelId) -> Self {
        self.channel = channel as u8;
        self
    }

    /// Default state using `mode`.
    pub fn with_mode(mut self, mode: ToolMode) -> Self {
        self.mode = mode;
        self
    }

    /// Default state writing `value`.
    pub fn with_value(mut self, value: u64) -> Self {
        self.value = value;
        self
    }

    /// Default state with the given out-of-bounds policy.
    pub fn with_allow_out_of_bounds(mut self, allow: bool) -> Self {
        self.allow_out_of_bounds = allow;
        self
    }

    /// Edited channel index.
    #[inline]
    pub const fn channel_index(&self) -> usize {
        self.channel as usize
    }

    /// Select the edited channel. Matches `set_channel`.
    pub fn set_channel(&mut self, channel: usize) -> Result<(), ToolInputError> {
        if channel >= MAX_CHANNELS {
            return Err(ToolInputError::InvalidChannel);
        }
        self.channel = channel as u8;
        Ok(())
    }

    /// Current brush mode.
    #[inline]
    pub const fn mode(&self) -> ToolMode {
        self.mode
    }

    /// Select the brush mode. Matches `set_mode`.
    pub fn set_mode(&mut self, mode: ToolMode) {
        self.mode = mode;
    }

    /// Shape signed-distance multiplier.
    #[inline]
    pub fn sdf_scale(&self) -> f32 {
        self.sdf_scale
    }

    /// Set the shape signed-distance multiplier (clamped to at least
    /// `0.00001`). Matches `set_sdf_scale`.
    pub fn set_sdf_scale(&mut self, scale: f32) -> Result<(), ToolInputError> {
        if !scale.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        self.sdf_scale = scale.max(0.00001);
        Ok(())
    }

    /// SDF brush blend factor.
    #[inline]
    pub fn sdf_strength(&self) -> f32 {
        self.sdf_strength
    }

    /// Set the SDF brush blend factor, clamped to `0.0..=1.0`. Matches
    /// `set_sdf_strength`.
    pub fn set_sdf_strength(&mut self, strength: f32) -> Result<(), ToolInputError> {
        if !strength.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        self.sdf_strength = funcs::clamp(strength, 0.0, 1.0);
        Ok(())
    }

    /// Texture-paint parameters.
    #[inline]
    pub const fn texture_params(&self) -> TextureParams {
        self.texture
    }

    /// Painted material index. Matches `get_texture_index`.
    #[inline]
    pub const fn texture_index(&self) -> u32 {
        self.texture.index
    }

    /// Select the painted material, in `0..16`. Matches `set_texture_index`.
    pub fn set_texture_index(&mut self, index: i32) -> Result<(), ToolInputError> {
        if !(0..16).contains(&index) {
            return Err(ToolInputError::InvalidTextureIndex);
        }
        self.texture.index = index as u32;
        Ok(())
    }

    /// Painted material opacity. Matches `get_texture_opacity`.
    #[inline]
    pub const fn texture_opacity(&self) -> f32 {
        self.texture.opacity
    }

    /// Set the painted material opacity, clamped to `0.0..=1.0`. Matches
    /// `set_texture_opacity`.
    pub fn set_texture_opacity(&mut self, opacity: f32) -> Result<(), ToolInputError> {
        if !opacity.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        self.texture.opacity = funcs::clamp(opacity, 0.0, 1.0);
        Ok(())
    }

    /// Painted material falloff. Matches `get_texture_falloff`.
    #[inline]
    pub fn texture_falloff(&self) -> f32 {
        if self.texture.sharpness < 1.0 {
            return 1.0;
        }
        1.0 / self.texture.sharpness
    }

    /// Set how far the painted material fades below the surface, in
    /// `0.001..=1.0` (lower is sharper). Matches `set_texture_falloff`.
    pub fn set_texture_falloff(&mut self, falloff: f32) -> Result<(), ToolInputError> {
        if !falloff.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        self.texture.sharpness = 1.0 / funcs::clamp(falloff, 0.001, 1.0);
        Ok(())
    }
}

/// A block edit that can be kept and applied later, during the target's
/// updates.
pub trait DeferredBlockEditor: VoxelAreaEditor + Send + Sync {}
impl<T: VoxelAreaEditor + Send + Sync> DeferredBlockEditor for T {}

/// An edit queued with [`VoxelToolAccess::defer_edit`].
pub type BoxedBlockEditor = Box<dyn DeferredBlockEditor>;

/// Lower-level voxel access implemented by each tool target.
///
/// Positions are in the target's voxel space. Reads and writes outside the
/// target return `None` / `false` instead of failing.
pub trait VoxelToolAccess {
    /// Depth of a channel, or `None` when the target has no such channel.
    fn channel_depth(&self, channel: usize) -> Option<ChannelDepth>;

    /// Region inside which [`set_voxel`](Self::set_voxel) can succeed, if the
    /// target is bounded.
    fn editable_bounds(&self) -> Option<Box3i> {
        None
    }

    /// Read a voxel. `None` when `pos` is outside the target.
    fn get_voxel(&mut self, pos: Vector3i, channel: usize) -> Option<u64>;

    /// Write a voxel. Returns `false` when `pos` is not editable.
    fn set_voxel(&mut self, pos: Vector3i, channel: usize, value: u64) -> bool;

    /// Whether an edit affecting all of `area` can be applied.
    fn is_area_editable(&self, area: &Box3i) -> bool;

    /// Called once after an operation wrote `area`.
    fn post_edit(&mut self, area: &Box3i);

    /// Queue `editor` over `area`, to apply over the target's next updates,
    /// and return `true`. A target that only edits at once returns `false`,
    /// and the caller edits now.
    fn defer_edit(&mut self, area: &Box3i, editor: BoxedBlockEditor) -> bool {
        let _ = (area, editor);
        false
    }

    /// Value attached to the voxel at `pos`, or `None` when it carries none,
    /// lies outside the target, or the target has no metadata.
    fn get_voxel_metadata(&mut self, _pos: Vector3i) -> Option<MetadataValue> {
        None
    }

    /// Attach `value` to the voxel at `pos`, or remove it when `value` is
    /// `None`. Returns `false` when the target cannot hold metadata there.
    fn set_voxel_metadata(&mut self, _pos: Vector3i, _value: Option<MetadataValue>) -> bool {
        false
    }

    /// Remove the per-voxel metadata inside `area`.
    fn erase_voxel_metadata_in_area(&mut self, _area: &Box3i) {}

    /// Adopt the per-voxel metadata of `src` inside `src_box`, moved by
    /// `dst_origin`.
    fn copy_voxel_metadata_in_area(
        &mut self,
        _src: &VoxelBuffer,
        _src_box: Box3i,
        _dst_origin: Vector3i,
    ) {
    }

    /// Read a voxel as a float. Unreadable positions read as `0.0`.
    fn get_voxel_f(&mut self, pos: Vector3i, channel: usize) -> f32 {
        match (self.get_voxel(pos, channel), self.channel_depth(channel)) {
            (Some(raw), Some(depth)) => raw_voxel_to_real(raw, depth),
            _ => 0.0,
        }
    }

    /// Write a voxel from a float.
    fn set_voxel_f(&mut self, pos: Vector3i, channel: usize, value: f32) -> bool {
        let Some(depth) = self.channel_depth(channel) else {
            return false;
        };
        self.set_voxel(pos, channel, real_to_raw_voxel(value, depth))
    }

    /// Copy the channels selected by `channels_mask` at `pos` into `dst`.
    /// Positions the target cannot read get the channel's default value.
    fn copy(&mut self, pos: Vector3i, dst: &mut VoxelBuffer, channels_mask: u8) {
        let area = Box3i::new(Vector3i::zero(), dst.size());
        for channel in 0..MAX_CHANNELS {
            if channels_mask & (1 << channel) == 0 {
                continue;
            }
            let (depth, default) =
                match (self.channel_depth(channel), channel_id_from_index(channel)) {
                    (Some(depth), Some(id)) => (depth, get_default_raw_value(id, depth)),
                    // A target without this channel copies zeroed 8-bit values.
                    _ => (ChannelDepth::Bit8, 0),
                };
            dst.set_channel_depth(channel, depth);
            for dst_pos in area.iter_cells_zxy() {
                let value = self.get_voxel(pos + dst_pos, channel).unwrap_or(default);
                dst.set_voxel(value, dst_pos.x, dst_pos.y, dst_pos.z, channel);
            }
        }
    }

    /// Paste the channels selected by `channels_mask` of `src` at `pos`.
    fn paste(&mut self, pos: Vector3i, src: &VoxelBuffer, channels_mask: u8) {
        for src_pos in Box3i::new(Vector3i::zero(), src.size()).iter_cells_zxy() {
            let dst_pos = pos + src_pos;
            for channel in 0..MAX_CHANNELS {
                if channels_mask & (1 << channel) == 0 {
                    continue;
                }
                let value = src.get_voxel(src_pos.x, src_pos.y, src_pos.z, channel);
                self.set_voxel(dst_pos, channel, value);
            }
        }
    }

    /// Paste `src` at `pos` where `src`'s `mask_channel` differs from
    /// `mask_value`. Matches `paste_src_masked`.
    fn paste_masked(
        &mut self,
        pos: Vector3i,
        src: &VoxelBuffer,
        channels_mask: u8,
        mask_channel: u8,
        mask_value: u64,
    ) {
        self.paste_masked_if(pos, src, channels_mask, mask_channel, mask_value, None);
    }

    /// Paste `src` at `pos` where `src`'s `src_mask_channel` differs from
    /// `src_mask_value` and the destination's `dst_mask_channel` value is one
    /// of `dst_writable_list`. Matches `paste_src_masked_dst_predicate`.
    #[allow(clippy::too_many_arguments)]
    fn paste_masked_writable_list(
        &mut self,
        pos: Vector3i,
        src: &VoxelBuffer,
        channels_mask: u8,
        src_mask_channel: u8,
        src_mask_value: u64,
        dst_mask_channel: u8,
        dst_writable_list: &[i32],
    ) {
        let writable = |dst_value: u64| {
            dst_writable_list
                .iter()
                .any(|value| u64::try_from(*value) == Ok(dst_value))
        };
        self.paste_masked_if(
            pos,
            src,
            channels_mask,
            src_mask_channel,
            src_mask_value,
            Some((dst_mask_channel, &writable)),
        );
    }

    /// Shared masked-paste loop. The source mask decides which voxels are
    /// considered; the optional destination predicate decides which of them the
    /// source overwrites.
    fn paste_masked_if(
        &mut self,
        pos: Vector3i,
        src: &VoxelBuffer,
        channels_mask: u8,
        mask_channel: u8,
        mask_value: u64,
        dst_writable: Option<(u8, &dyn Fn(u64) -> bool)>,
    ) {
        for src_pos in Box3i::new(Vector3i::zero(), src.size()).iter_cells_zxy() {
            if src.get_voxel(src_pos.x, src_pos.y, src_pos.z, mask_channel as usize) == mask_value {
                continue;
            }
            let dst_pos = pos + src_pos;
            if let Some((dst_mask_channel, writable)) = &dst_writable {
                match self.get_voxel(dst_pos, usize::from(*dst_mask_channel)) {
                    Some(value) if writable(value) => {}
                    _ => continue,
                }
            }
            for channel in 0..MAX_CHANNELS {
                if channels_mask & (1 << channel) == 0 {
                    continue;
                }
                let value = src.get_voxel(src_pos.x, src_pos.y, src_pos.z, channel);
                self.set_voxel(dst_pos, channel, value);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------

/// Most voxels a single mesh brush may cover, before clipping to the target.
pub const MAX_MESH_BRUSH_VOXELS: u128 = 1 << 26;

/// Voxels of the bake area's box of a mesh brush, once placed in the world
/// and padded by two, or `None` when it is too large to edit.
fn mesh_voxel_bounds(mesh_sdf: &MeshSdf, local_to_world: &Transform3f) -> Option<Box3i> {
    // Far below `i32::MAX`, so padding and differences cannot overflow.
    const COORDINATE_LIMIT: f32 = 1.0e9;
    let (min, max) = mesh_sdf.aabb();
    let mut lo = local_to_world.xform(min);
    let mut hi = lo;
    for x in [min.x, max.x] {
        for y in [min.y, max.y] {
            for z in [min.z, max.z] {
                let corner = local_to_world.xform(Vector3f::new(x, y, z));
                lo = v3::min(lo, corner);
                hi = v3::max(hi, corner);
            }
        }
    }
    let within = |v: Vector3f| v3::length_squared(v) < COORDINATE_LIMIT * COORDINATE_LIMIT;
    if !within(lo) || !within(hi) {
        return None;
    }
    let bounds = Box3i::from_min_max(conv::floor_to_int(lo), conv::ceil_to_int(hi)).padded(2);
    let extent = |axis: i32| axis.max(0) as u128;
    let volume = extent(bounds.size.x) * extent(bounds.size.y) * extent(bounds.size.z);
    (volume <= MAX_MESH_BRUSH_VOXELS).then_some(bounds)
}

/// Voxels a graph brush covers at most: the distances of its whole area are
/// read before the graph runs.
pub const MAX_GRAPH_BRUSH_VOXELS: u64 = 1 << 24;

/// Scratch of [`evaluate_graph_brush`], reused from slice to slice.
#[derive(Default)]
struct GraphBrushScratch {
    x: Vec<f32>,
    z: Vec<f32>,
    outputs: Vec<(GraphOutput, Vec<f32>)>,
    graph: CompiledScratch,
}

/// First SDF output of `graph` at each position of `scratch`-reused slices.
fn first_sdf_output(outputs: &[(GraphOutput, Vec<f32>)]) -> &[f32] {
    outputs
        .iter()
        .find(|(kind, _)| matches!(kind, GraphOutput::Sdf))
        .map(|(_, values)| values.as_slice())
        .unwrap_or(&[])
}

/// Output SDF of `graph` at each position, given the distance `sdf` it reads
/// there. Positions are in the graph's own space: those sharing their Y are
/// evaluated in one slice, the others are split apart until they do.
fn evaluate_graph_brush(
    graph: &CompiledGraph,
    positions: &[Vector3f],
    sdf: &[f32],
    out: &mut [f32],
    scratch: &mut GraphBrushScratch,
) {
    let Some(&first) = positions.first() else {
        return;
    };
    if positions.iter().all(|position| position.y == first.y) {
        scratch.x.clear();
        scratch.z.clear();
        for position in positions {
            scratch.x.push(position.x);
            scratch.z.push(position.z);
        }
        graph.generate_slice_with_sdf_input(
            &GraphInputs {
                x: &scratch.x,
                y: first.y,
                z: &scratch.z,
            },
            sdf,
            positions.len(),
            &mut scratch.graph,
            &mut scratch.outputs,
        );
        let result = first_sdf_output(&scratch.outputs);
        out.copy_from_slice(result);
        return;
    }
    let (low, high) = positions.split_at(positions.len() / 2);
    let (sdf_low, sdf_high) = sdf.split_at(low.len());
    let (out_low, out_high) = out.split_at_mut(low.len());
    evaluate_graph_brush(graph, low, sdf_low, out_low, scratch);
    evaluate_graph_brush(graph, high, sdf_high, out_high, scratch);
}

/// A brush as a block editor: what `VoxelToolOps::rasterize` writes, into the
/// voxels of whichever block it is given. Lets a target apply one brush over
/// several updates.
struct BrushEdit {
    shape: BrushShape,
    state: VoxelToolState,
    /// Voxels the brush reaches, in the target's space.
    area: Box3i,
}

impl BrushEdit {
    /// Write the brush into the part of the block that it reaches. Returns
    /// whether any voxel changed.
    fn write(&self, voxels: &mut VoxelBuffer, origin_in_voxels: Vector3i) -> bool {
        let part = self
            .area
            .clipped(Box3i::new(origin_in_voxels, voxels.size()));
        if part.is_empty() {
            return false;
        }
        let channel = self.state.channel_index();
        let mode = self.state.mode;
        let sdf_scale = self.state.sdf_scale;
        let strength = self.state.sdf_strength;
        let mut written = false;
        for pos in part.iter_cells() {
            let local = pos - origin_in_voxels;
            let fpos = conv::vec3i_to_vec3f(pos);
            if channel == ChannelId::Sdf.index() {
                if mode == ToolMode::TexturePaint {
                    let depth = self.shape.paint_depth(fpos);
                    if self.shape.sdf(fpos, 1.0) <= 0.0 && self.paint(voxels, local, depth) {
                        written = true;
                    }
                    continue;
                }
                let depth = voxels.channel_depth(channel);
                let existing = voxels.get_voxel(local.x, local.y, local.z, channel);
                let blended = blend_sdf(
                    raw_voxel_to_real(existing, depth),
                    self.shape.sdf(fpos, sdf_scale),
                    mode,
                    strength,
                );
                if real_to_raw_voxel(blended, depth) == existing {
                    continue;
                }
                voxels.set_voxel_f(blended, local.x, local.y, local.z, channel);
            } else {
                if !self.shape.is_inside(fpos) {
                    continue;
                }
                let value = if mode == ToolMode::Remove {
                    self.state.eraser_value
                } else {
                    self.state.value
                };
                if value == voxels.get_voxel(local.x, local.y, local.z, channel) {
                    continue;
                }
                voxels.set_voxel(value, local.x, local.y, local.z, channel);
            }
            written = true;
        }
        written
    }

    /// `VoxelToolOps::paint` over a buffer. Returns whether the voxel changed.
    fn paint(&self, voxels: &mut VoxelBuffer, local: Vector3i, depth: f32) -> bool {
        let params = self.state.texture;
        let indices_channel = ChannelId::Indices.index();
        let weights_channel = ChannelId::Weights.index();
        let (before_indices, before_weights) = (
            voxels.get_voxel(local.x, local.y, local.z, indices_channel),
            voxels.get_voxel(local.x, local.y, local.z, weights_channel),
        );
        let target_weight = params.opacity * funcs::clamp(params.sharpness * depth, 0.0, 1.0);
        let (mut packed_indices, mut packed_weights) =
            (before_indices as u16, before_weights as u16);
        mixel4::blend_texture_packed_u16(
            params.index as u8,
            target_weight,
            &mut packed_indices,
            &mut packed_weights,
        );
        let indices = u64::from(packed_indices);
        let weights = u64::from(packed_weights);
        voxels.set_voxel(indices, local.x, local.y, local.z, indices_channel);
        voxels.set_voxel(weights, local.x, local.y, local.z, weights_channel);
        indices != before_indices || weights != before_weights
    }
}

impl VoxelAreaEditor for BrushEdit {
    fn wants_block(&mut self, _block_position: Vector3i) -> bool {
        true
    }

    fn edit_block(&mut self, voxels: &mut VoxelBuffer, origin_in_voxels: Vector3i) -> bool {
        self.write(voxels, origin_in_voxels)
    }
}

/// A brush shape: a signed distance plus an inside test, in voxel space.
#[derive(Debug, Clone)]
pub enum BrushShape {
    Sphere {
        center: Vector3f,
        radius: f32,
    },
    /// Sphere cut by the plane through its center; the half-space `flat_direction`
    /// points to is removed, so `flat_direction` is the outward normal of the flat
    /// face. Matches upstream `ops::SdfHemisphere`.
    Hemisphere {
        center: Vector3f,
        radius: f32,
        flat_direction: Vector3f,
        plane_d: f32,
        smoothness: f32,
    },
    /// Axis-aligned box given its center and half-size. Matches upstream
    /// `ops::SdfAxisAlignedBox`.
    Box {
        center: Vector3f,
        half_size: Vector3f,
    },
    /// Capsule with a different radius at each end. Matches upstream
    /// `ops::SdfRoundCone`.
    RoundCone {
        cone: SdfRoundConePrecalc,
        a: Vector3f,
        b: Vector3f,
        r1: f32,
        r2: f32,
    },
    /// A mesh baked with [`bake_mesh_sdf`](super::mesh_sdf::bake_mesh_sdf),
    /// moved into voxels by `local_to_world` and cut at `isolevel`. Matches
    /// upstream `ops::SdfMesh`.
    Mesh {
        mesh_sdf: Arc<MeshSdf>,
        local_to_world: Transform3f,
        world_to_local: Transform3f,
        isolevel: f32,
        /// Largest scale of `local_to_world`: making the model bigger makes
        /// its distances bigger too.
        size_scale: f32,
    },
}

impl BrushShape {
    /// Signed distance at `pos`, multiplied by `sdf_scale`.
    pub fn sdf(&self, pos: Vector3f, sdf_scale: f32) -> f32 {
        match self {
            BrushShape::Sphere { center, radius } => {
                sdf_scale * sdf::sdf_sphere(pos, *center, *radius)
            }
            BrushShape::Hemisphere {
                center,
                radius,
                flat_direction,
                plane_d,
                smoothness,
            } => {
                // The removed half-space is `dot(pos - center, flat_direction) > 0`.
                // Upstream keeps `plane_d` positive while negating the normal,
                // which only cuts through the center when the center is at the
                // origin; negating both gives the documented shape everywhere.
                sdf_scale
                    * sdf::sdf_smooth_subtract(
                        sdf::sdf_sphere(pos, *center, *radius),
                        sdf::sdf_plane(pos, -*flat_direction, -*plane_d),
                        *smoothness,
                    )
            }
            BrushShape::Box { center, half_size } => {
                sdf_scale * sdf::sdf_box(pos - *center, *half_size)
            }
            BrushShape::RoundCone { cone, .. } => sdf_scale * cone.eval(pos),
            BrushShape::Mesh {
                mesh_sdf,
                world_to_local,
                isolevel,
                size_scale,
                ..
            } => {
                // Outside the bake area the shape is far away. Under a
                // non-uniform scale this stops being a true distance.
                match mesh_sdf.sample_inside(world_to_local.xform(pos)) {
                    Some(distance) => distance * sdf_scale * *size_scale - *isolevel,
                    None => SDF_FAR_OUTSIDE,
                }
            }
        }
    }

    /// Whether the voxel at integer coordinates `pos` is part of the shape.
    pub fn is_inside(&self, pos: Vector3f) -> bool {
        match self {
            BrushShape::Sphere { center, radius } => {
                v3::distance_squared(pos, *center) < *radius * *radius
            }
            BrushShape::Box { center, half_size } => {
                let offset = pos - *center;
                offset.x.abs() <= half_size.x
                    && offset.y.abs() <= half_size.y
                    && offset.z.abs() <= half_size.z
            }
            BrushShape::Hemisphere { .. } => self.sdf(pos, 1.0) < 0.0,
            BrushShape::RoundCone { cone, .. } => cone.eval(pos) < 0.0,
            BrushShape::Mesh { .. } => self.sdf(pos, 1.0) < 0.0,
        }
    }

    /// How deep `pos` is below the surface, in the units texture paint uses:
    /// for a sphere, the distance to its surface divided by its radius.
    pub fn paint_depth(&self, pos: Vector3f) -> f32 {
        match self {
            BrushShape::Sphere { center, radius } => {
                let distance = v3::distance_squared(pos, *center).sqrt();
                (*radius - distance) / *radius
            }
            _ => -self.sdf(pos, 1.0),
        }
    }

    /// Voxel bounds where the shape's signed distance matters, with a
    /// two-voxel margin for SDF blending. Matches `get_box` of upstream
    /// shapes. A mesh too large to edit gives an empty box;
    /// [`do_mesh`](VoxelToolOps::do_mesh) reports it instead.
    pub fn bounds(&self) -> Box3i {
        match self {
            BrushShape::Sphere { center, radius }
            | BrushShape::Hemisphere { center, radius, .. } => get_sdf_sphere_box(*center, *radius),
            BrushShape::Box { center, half_size } => Box3i::from_min_max(
                conv::floor_to_int(*center - *half_size),
                conv::ceil_to_int(*center + *half_size),
            )
            .padded(2),
            BrushShape::RoundCone { a, b, r1, r2, .. } => {
                get_round_cone_int_bounds(*a, *b, *r1, *r2)
            }
            BrushShape::Mesh {
                mesh_sdf,
                local_to_world,
                ..
            } => mesh_voxel_bounds(mesh_sdf, local_to_world)
                .unwrap_or_else(|| Box3i::new(Vector3i::zero(), Vector3i::zero())),
        }
    }
}

/// Integer bounds of a sphere, padded by 2 so the SDF can blend around it.
/// Matches `ops::get_sdf_sphere_box`.
pub fn get_sdf_sphere_box(center: Vector3f, radius: f32) -> Box3i {
    let extent = Vector3f::splat(radius);
    Box3i::from_min_max(
        conv::floor_to_int(center - extent),
        conv::ceil_to_int(center + extent),
    )
    .padded(2)
}

/// Integer bounds of a round cone. Matches `ops::get_round_cone_int_bounds`.
pub fn get_round_cone_int_bounds(a: Vector3f, b: Vector3f, r1: f32, r2: f32) -> Box3i {
    let ra = Vector3f::splat(r1);
    let rb = Vector3f::splat(r2);
    Box3i::from_min_max(
        conv::floor_to_int(v3::min(a - ra, b - rb)),
        conv::ceil_to_int(v3::max(a + ra, b + rb)),
    )
}

/// Integer bounds of a path: every `position ± radius`, padded by one voxel.
/// Matches `get_path_aabb(...).grow(1)`.
fn get_path_bounds(positions: &[Vector3f], radii: &[f32]) -> Box3i {
    let mut min = positions[0] - Vector3f::splat(radii[0]);
    let mut max = positions[0] + Vector3f::splat(radii[0]);
    for (position, radius) in positions.iter().zip(radii) {
        let extent = Vector3f::splat(*radius);
        min = v3::min(min, *position - extent);
        max = v3::max(max, *position + extent);
    }
    Box3i::from_min_max(conv::floor_to_int(min), conv::ceil_to_int(max)).padded(1)
}

/// Trilinear interpolation of a sampled field at a fractional position.
/// Matches `get_sdf_interpolated`.
pub fn get_sdf_interpolated<F: FnMut(Vector3i) -> f32>(mut sample: F, pos: Vector3f) -> f32 {
    let c = conv::floor_to_int(pos);
    let mut at = |d: Vector3i| sample(c + d);
    interpolate_trilinear_f32(
        at(Vector3i::zero()),
        at(AXIS_X),
        at(AXIS_X + AXIS_Z),
        at(AXIS_Z),
        at(AXIS_Y),
        at(AXIS_X + AXIS_Y),
        at(AXIS_X + AXIS_Y + AXIS_Z),
        at(AXIS_Y + AXIS_Z),
        Vector3f::new(
            funcs::fract_f32(pos.x),
            funcs::fract_f32(pos.y),
            funcs::fract_f32(pos.z),
        ),
    )
}

const AXIS_X: Vector3i = Vector3i::new(1, 0, 0);
const AXIS_Y: Vector3i = Vector3i::new(0, 1, 0);
const AXIS_Z: Vector3i = Vector3i::new(0, 0, 1);

// ---------------------------------------------------------------------------
// Brush operations
// ---------------------------------------------------------------------------

/// Brush operations over one [`VoxelToolAccess`].
pub struct VoxelToolOps<'a> {
    state: &'a VoxelToolState,
    access: &'a mut dyn VoxelToolAccess,
}

fn validate_finite(v: Vector3f) -> Result<(), ToolInputError> {
    if v.x.is_finite() && v.y.is_finite() && v.z.is_finite() {
        Ok(())
    } else {
        Err(ToolInputError::NonFiniteInput)
    }
}

fn validate_sphere(center: Vector3f, radius: f32) -> Result<(), ToolInputError> {
    validate_finite(center)?;
    if !radius.is_finite() {
        return Err(ToolInputError::NonFiniteInput);
    }
    if radius < 0.01 {
        return Err(ToolInputError::InvalidSphereRadius);
    }
    Ok(())
}

impl<'a> VoxelToolOps<'a> {
    pub fn new(state: &'a VoxelToolState, access: &'a mut dyn VoxelToolAccess) -> Self {
        Self { state, access }
    }

    /// Brush state in use.
    pub fn state(&self) -> &VoxelToolState {
        self.state
    }

    /// Underlying access, for target-specific queries.
    pub fn access(&mut self) -> &mut dyn VoxelToolAccess {
        self.access
    }

    fn channel_index(&self) -> usize {
        self.state.channel_index()
    }

    /// Clip `area` to the target and apply the out-of-bounds policy.
    fn editable_area(&mut self, area: Box3i) -> Result<Box3i, ToolInputError> {
        let clipped = match self.access.editable_bounds() {
            Some(bounds) => area.clipped(bounds),
            None => area,
        };
        if clipped.is_empty() && !area.is_empty() {
            // Entirely outside the target: nothing of the brush fits.
            return if self.state.allow_out_of_bounds {
                Ok(clipped)
            } else {
                Err(ToolInputError::AreaNotEditable)
            };
        }
        if !self.state.allow_out_of_bounds && !self.access.is_area_editable(&clipped) {
            return Err(ToolInputError::AreaNotEditable);
        }
        Ok(clipped)
    }

    fn require_editable(&mut self, area: &Box3i) -> Result<(), ToolInputError> {
        if self.access.is_area_editable(area) {
            Ok(())
        } else {
            Err(ToolInputError::AreaNotEditable)
        }
    }

    /// Write the brush into every voxel of `area` without notifying the target.
    fn rasterize(&mut self, area: &Box3i, shape: &BrushShape) {
        let channel = self.channel_index();
        let mode = self.state.mode;
        let sdf_scale = self.state.sdf_scale;
        let strength = self.state.sdf_strength;
        for pos in area.iter_cells() {
            let fpos = conv::vec3i_to_vec3f(pos);
            if channel == ChannelId::Sdf.index() {
                if mode == ToolMode::TexturePaint {
                    let depth = shape.paint_depth(fpos);
                    if shape.sdf(fpos, 1.0) <= 0.0 {
                        self.paint(pos, depth);
                    }
                    continue;
                }
                let existing = self.access.get_voxel_f(pos, channel);
                let blended = blend_sdf(existing, shape.sdf(fpos, sdf_scale), mode, strength);
                self.access.set_voxel_f(pos, channel, blended);
            } else if shape.is_inside(fpos) {
                let value = if mode == ToolMode::Remove {
                    self.state.eraser_value
                } else {
                    self.state.value
                };
                self.access.set_voxel(pos, channel, value);
            }
        }
    }

    fn paint(&mut self, pos: Vector3i, depth: f32) {
        let params = self.state.texture;
        let indices_channel = ChannelId::Indices.index();
        let weights_channel = ChannelId::Weights.index();
        let (Some(mut indices), Some(mut weights)) = (
            self.access.get_voxel(pos, indices_channel),
            self.access.get_voxel(pos, weights_channel),
        ) else {
            return;
        };
        let target_weight = params.opacity * funcs::clamp(params.sharpness * depth, 0.0, 1.0);
        let (mut packed_indices, mut packed_weights) = (indices as u16, weights as u16);
        mixel4::blend_texture_packed_u16(
            params.index as u8,
            target_weight,
            &mut packed_indices,
            &mut packed_weights,
        );
        indices = u64::from(packed_indices);
        weights = u64::from(packed_weights);
        self.access.set_voxel(pos, indices_channel, indices);
        self.access.set_voxel(pos, weights_channel, weights);
    }

    /// Value of the edited channel at `pos`; `0` where the target cannot read.
    pub fn get_voxel(&mut self, pos: Vector3i) -> u64 {
        self.access
            .get_voxel(pos, self.channel_index())
            .unwrap_or(0)
    }

    /// Float value of the edited channel at `pos`.
    pub fn get_voxel_f(&mut self, pos: Vector3i) -> f32 {
        self.access.get_voxel_f(pos, self.channel_index())
    }

    /// Trilinearly interpolated value of the edited channel at a fractional
    /// position. Matches `get_voxel_f_interpolated`.
    pub fn get_voxel_f_interpolated(&mut self, pos: Vector3f) -> f32 {
        let channel = self.channel_index();
        get_sdf_interpolated(|p| self.access.get_voxel_f(p, channel), pos)
    }

    /// Whether an edit affecting all of `area` can be applied.
    pub fn is_area_editable(&mut self, area: &Box3i) -> bool {
        self.access.is_area_editable(area)
    }

    /// Write one voxel of the edited channel. Matches `set_voxel`.
    pub fn set_voxel(&mut self, pos: Vector3i, value: u64) -> Result<(), ToolInputError> {
        let area = Box3i::new(pos, Vector3i::splat(1));
        self.require_editable(&area)?;
        self.access.set_voxel(pos, self.channel_index(), value);
        self.access.post_edit(&area);
        Ok(())
    }

    /// Write one voxel of the edited channel from a float. Matches `set_voxel_f`.
    pub fn set_voxel_f(&mut self, pos: Vector3i, value: f32) -> Result<(), ToolInputError> {
        if !value.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        let area = Box3i::new(pos, Vector3i::splat(1));
        self.require_editable(&area)?;
        self.access.set_voxel_f(pos, self.channel_index(), value);
        self.access.post_edit(&area);
        Ok(())
    }

    /// Apply the brush mode at a single voxel. Matches `do_point`.
    pub fn do_point(&mut self, pos: Vector3i) -> Result<(), ToolInputError> {
        let area = Box3i::new(pos, Vector3i::splat(1));
        self.require_editable(&area)?;
        let channel = self.channel_index();
        let remove = self.state.mode == ToolMode::Remove;
        if channel == ChannelId::Sdf.index() {
            // Not a consistent SDF, but should work.
            let value = if remove {
                SDF_FAR_OUTSIDE
            } else {
                SDF_FAR_INSIDE
            };
            self.access.set_voxel_f(pos, channel, value);
        } else {
            let value = if remove {
                self.state.eraser_value
            } else {
                self.state.value
            };
            self.access.set_voxel(pos, channel, value);
        }
        self.access.post_edit(&area);
        Ok(())
    }

    /// Apply the brush within a sphere.
    pub fn do_sphere(&mut self, center: Vector3f, radius: f32) -> Result<(), ToolInputError> {
        validate_finite(center)?;
        if !radius.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        let shape = BrushShape::Sphere { center, radius };
        let area = self.editable_area(shape.bounds())?;
        self.rasterize(&area, &shape);
        self.access.post_edit(&area);
        Ok(())
    }

    /// Apply the brush within a sphere without stalling the caller: a target
    /// that can defer edits applies it over its next updates, a bounded share
    /// each, and any other applies it at once. Matches `do_sphere_async`.
    pub fn do_sphere_async(&mut self, center: Vector3f, radius: f32) -> Result<(), ToolInputError> {
        validate_finite(center)?;
        if !radius.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        let shape = BrushShape::Sphere { center, radius };
        let area = self.editable_area(shape.bounds())?;
        let edit = BrushEdit {
            shape,
            state: self.state.clone(),
            area,
        };
        if self.access.defer_edit(&area, Box::new(edit)) {
            return Ok(());
        }
        let shape = BrushShape::Sphere { center, radius };
        self.rasterize(&area, &shape);
        self.access.post_edit(&area);
        Ok(())
    }

    /// Use a compiled graph as a brush, which lets a brush be programmed:
    /// the graph reads the distance already stored at each voxel of the area
    /// through its `InputSdf` nodes, and what its SDF output returns replaces
    /// it, blended by `sdf_strength`. `transform` places, turns and scales
    /// `graph_base_size`, the size the shape was designed at: positions reach
    /// the graph in that local space, distances come back scaled like it.
    /// Matches `do_graph`.
    pub fn do_graph(
        &mut self,
        graph: &CompiledGraph,
        transform: Transform3f,
        graph_base_size: Vector3f,
    ) -> Result<(), ToolInputError> {
        validate_finite(transform.origin)?;
        validate_finite(graph_base_size)?;
        if !transform
            .basis
            .rows
            .iter()
            .all(|row| validate_finite(*row).is_ok())
        {
            return Err(ToolInputError::NonFiniteInput);
        }
        let Some(inverse) = transform.inverse() else {
            return Err(ToolInputError::InvalidTransform);
        };
        // The length of the scale vector, as upstream.
        let graph_scale = v3::length(transform.basis.get_scale_abs());
        if !graph_scale.is_finite() || graph_scale <= 0.0 {
            return Err(ToolInputError::InvalidTransform);
        }
        if self.channel_index() != ChannelId::Sdf.index() {
            return Err(ToolInputError::RequiresSdfChannel);
        }
        if !graph.nodes().iter().any(|node| node.kind.is_output()) {
            return Err(ToolInputError::GraphWithoutOutput);
        }
        // The box the shape covers once placed, however it is turned, and
        // the two voxels the SDF blends over.
        let [row_x, row_y, row_z] = transform.basis.rows;
        let extent = |row: Vector3f| {
            row.x.abs() * graph_base_size.x
                + row.y.abs() * graph_base_size.y
                + row.z.abs() * graph_base_size.z
        };
        let half = Vector3f::new(extent(row_x), extent(row_y), extent(row_z)) * 0.5;
        let shape = BrushShape::Box {
            center: transform.origin,
            half_size: half,
        };
        let area = self.editable_area(shape.bounds())?;
        if area.size.volume_u64() > MAX_GRAPH_BRUSH_VOXELS {
            return Err(ToolInputError::BrushTooLarge);
        }
        let channel = self.channel_index();
        let strength = self.state.sdf_strength;
        let inv_graph_scale = 1.0 / graph_scale;

        // Distances the graph reads, one per voxel, in the graph's scale.
        let mut positions = Vec::new();
        let mut sdf = Vec::new();
        for pos in area.iter_cells() {
            positions.push(inverse.xform(conv::vec3i_to_vec3f(pos)));
            sdf.push(self.access.get_voxel_f(pos, channel) * inv_graph_scale);
        }
        let mut output = vec![0.0; sdf.len()];
        evaluate_graph_brush(
            graph,
            &positions,
            &sdf,
            &mut output,
            &mut GraphBrushScratch::default(),
        );
        for ((pos, existing), result) in area.iter_cells().zip(&sdf).zip(&output) {
            let blended = funcs::lerp_f32(*existing, *result, strength) * graph_scale;
            if blended.is_finite() {
                self.access.set_voxel_f(pos, channel, blended);
            }
        }
        self.access.post_edit(&area);
        Ok(())
    }

    /// Take the islands of solid voxels out of `area`, whole, and return
    /// each with its surroundings, as
    /// [`separate_floating_chunks`](super::floating_chunks::separate_floating_chunks)
    /// does. Reads and edits the SDF channel whatever the tool's channel is,
    /// as upstream does. Matches `separate_floating_chunks`.
    pub fn separate_floating_chunks(
        &mut self,
        area: &Box3i,
    ) -> Result<Vec<super::floating_chunks::FloatingChunk>, ToolInputError> {
        super::floating_chunks::separate_floating_chunks(self.access, area)
    }

    /// Apply the brush within the box spanning `begin` to `end`, inclusive.
    pub fn do_box(&mut self, mut begin: Vector3i, mut end: Vector3i) -> Result<(), ToolInputError> {
        Vector3i::sort_min_max(&mut begin, &mut end);
        let shape = BrushShape::Box {
            center: conv::vec3i_to_vec3f(begin + end) * 0.5,
            half_size: conv::vec3i_to_vec3f(end - begin) * 0.5,
        };
        let area = self.editable_area(shape.bounds())?;
        self.rasterize(&area, &shape);
        self.access.post_edit(&area);
        Ok(())
    }

    /// Apply the brush within a mesh baked into a signed distance field.
    /// `transform` places the mesh in voxels. Only the SDF channel takes a
    /// mesh. Matches `do_mesh`.
    pub fn do_mesh(
        &mut self,
        mesh_sdf: Arc<MeshSdf>,
        transform: Transform3f,
        isolevel: f32,
    ) -> Result<(), ToolInputError> {
        if !isolevel.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        validate_finite(transform.origin)?;
        for row in transform.basis.rows {
            validate_finite(row)?;
        }
        if self.channel_index() != ChannelId::Sdf.index() {
            return Err(ToolInputError::RequiresSdfChannel);
        }
        let world_to_local = transform
            .inverse()
            .ok_or(ToolInputError::InvalidTransform)?;
        let scale = transform.basis.get_scale_abs();
        let size_scale = scale.x.max(scale.y).max(scale.z);
        if !size_scale.is_finite() {
            return Err(ToolInputError::InvalidTransform);
        }
        let bounds =
            mesh_voxel_bounds(&mesh_sdf, &transform).ok_or(ToolInputError::BrushTooLarge)?;
        let shape = BrushShape::Mesh {
            mesh_sdf,
            local_to_world: transform,
            world_to_local,
            isolevel,
            size_scale,
        };
        let area = self.editable_area(bounds)?;
        self.rasterize(&area, &shape);
        self.access.post_edit(&area);
        Ok(())
    }

    /// [`do_mesh`](Self::do_mesh) with `sdf_scale` for this operation only.
    /// Matches the deprecated `stamp_sdf`.
    pub fn stamp_sdf(
        &mut self,
        mesh_sdf: Arc<MeshSdf>,
        transform: Transform3f,
        isolevel: f32,
        sdf_scale: f32,
    ) -> Result<(), ToolInputError> {
        let mut state = self.state.clone();
        state.set_sdf_scale(sdf_scale)?;
        let mut stamped = VoxelToolOps::new(&state, &mut *self.access);
        stamped.do_mesh(mesh_sdf, transform, isolevel)
    }

    /// Apply the brush within a hemisphere. Matches `VoxelToolTerrain::do_hemisphere`.
    pub fn do_hemisphere(
        &mut self,
        center: Vector3f,
        radius: f32,
        flat_direction: Vector3f,
        smoothness: f32,
    ) -> Result<(), ToolInputError> {
        validate_finite(center)?;
        validate_finite(flat_direction)?;
        if !radius.is_finite() || !smoothness.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        let shape = BrushShape::Hemisphere {
            center,
            radius,
            plane_d: v3::dot(flat_direction, center),
            flat_direction,
            smoothness,
        };
        let area = self.editable_area(shape.bounds())?;
        self.rasterize(&area, &shape);
        self.access.post_edit(&area);
        Ok(())
    }

    /// Apply the brush along a polyline with a radius per point. Matches the
    /// default `VoxelTool::do_path` implementation.
    pub fn do_path(&mut self, positions: &[Vector3f], radii: &[f32]) -> Result<(), ToolInputError> {
        if positions.len() < 2 {
            return Err(ToolInputError::TooFewPathPoints);
        }
        if positions.len() != radii.len() {
            return Err(ToolInputError::MismatchedPathLengths);
        }
        for position in positions {
            validate_finite(*position)?;
        }
        if radii.iter().any(|radius| !radius.is_finite()) {
            return Err(ToolInputError::NonFiniteInput);
        }
        let area = self.editable_area(get_path_bounds(positions, radii))?;
        for segment in positions.windows(2).zip(radii.windows(2)) {
            let (a, b) = (segment.0[0], segment.0[1]);
            let (r1, r2) = (segment.1[0], segment.1[1]);
            // A zero-length segment degenerates to a sphere.
            let shape = if a == b {
                BrushShape::Sphere {
                    center: a,
                    radius: r1.max(r2),
                }
            } else {
                BrushShape::RoundCone {
                    cone: SdfRoundConePrecalc::new(a, b, r1, r2),
                    a,
                    b,
                    r1,
                    r2,
                }
            };
            let mut segment_area = shape.bounds().padded(1);
            segment_area.clip(area);
            self.rasterize(&segment_area, &shape);
        }
        self.access.post_edit(&area);
        Ok(())
    }

    /// Erase matter wherever `stamp` has an SDF at or below zero. Matches
    /// `sdf_stamp_erase`. Only valid on the SDF channel.
    pub fn sdf_stamp_erase(
        &mut self,
        stamp: &VoxelBuffer,
        pos: Vector3i,
    ) -> Result<(), ToolInputError> {
        if self.channel_index() != ChannelId::Sdf.index() {
            return Err(ToolInputError::RequiresSdfChannel);
        }
        let stamp_size = stamp.size();
        if stamp_size.x <= 0 || stamp_size.y <= 0 || stamp_size.z <= 0 {
            return Err(ToolInputError::EmptyStamp);
        }
        let area = self.editable_area(Box3i::new(pos, stamp_size))?;
        let sdf_channel = ChannelId::Sdf.index();
        for cell in area.iter_cells_zxy() {
            let local = cell - pos;
            if stamp.get_voxel_f(local.x, local.y, local.z, sdf_channel) <= 0.0 {
                // Not a consistent SDF, but should work ok.
                self.access.set_voxel_f(cell, sdf_channel, SDF_FAR_OUTSIDE);
            }
        }
        self.access.post_edit(&area);
        Ok(())
    }

    /// Copy the SDF around a sphere, blur it and blend it back with a
    /// falloff. Matches `smooth_sphere`. Only valid on the SDF channel.
    pub fn smooth_sphere(
        &mut self,
        sphere_center: Vector3f,
        sphere_radius: f32,
        blur_radius: i32,
    ) -> Result<(), ToolInputError> {
        if !(1..=64).contains(&blur_radius) {
            return Err(ToolInputError::InvalidBlurRadius);
        }
        validate_sphere(sphere_center, sphere_radius)?;
        let sdf_channel = ChannelId::Sdf.index();
        if self.channel_index() != sdf_channel {
            return Err(ToolInputError::RequiresSdfChannel);
        }
        let voxel_box = Box3i::from_min_max(
            conv::floor_to_int(sphere_center - Vector3f::splat(sphere_radius)),
            conv::ceil_to_int(sphere_center + Vector3f::splat(sphere_radius)),
        );
        // The blur reads a full radius around the edited box, so unlike other
        // brushes it needs the padded box to be editable in full.
        let padded_box = voxel_box.padded(blur_radius);
        self.require_editable(&padded_box)?;
        let depth = self
            .access
            .channel_depth(sdf_channel)
            .ok_or(ToolInputError::InvalidChannel)?;

        let mut buffer = VoxelBuffer::with_size(padded_box.size);
        buffer.set_channel_depth(sdf_channel, depth);
        self.access
            .copy(padded_box.position, &mut buffer, 1 << sdf_channel);

        let mut smooth_buffer = VoxelBuffer::new(Allocator::Default);
        // Note: this only applies to SDF, it won't blur voxel texture data.
        let relative_center = sphere_center - conv::vec3i_to_vec3f(voxel_box.position);
        box_blur(
            &buffer,
            &mut smooth_buffer,
            blur_radius,
            relative_center,
            sphere_radius,
        )?;

        self.access
            .paste(voxel_box.position, &smooth_buffer, 1 << sdf_channel);
        self.access.post_edit(&voxel_box);
        Ok(())
    }

    /// Offset the SDF within a sphere to grow or shrink its surface. Matches
    /// `grow_sphere`. Only valid on the SDF channel.
    pub fn grow_sphere(
        &mut self,
        sphere_center: Vector3f,
        sphere_radius: f32,
        strength: f32,
    ) -> Result<(), ToolInputError> {
        validate_sphere(sphere_center, sphere_radius)?;
        if !strength.is_finite() {
            return Err(ToolInputError::NonFiniteInput);
        }
        let sdf_channel = ChannelId::Sdf.index();
        if self.channel_index() != sdf_channel {
            return Err(ToolInputError::RequiresSdfChannel);
        }
        let voxel_box = Box3i::from_min_max(
            conv::floor_to_int(sphere_center - Vector3f::splat(sphere_radius)),
            conv::ceil_to_int(sphere_center + Vector3f::splat(sphere_radius)),
        );
        let area = self.editable_area(voxel_box)?;
        let depth = self
            .access
            .channel_depth(sdf_channel)
            .ok_or(ToolInputError::InvalidChannel)?;

        // Note: this only applies to SDF, it won't affect voxel texture data.
        let mut buffer = VoxelBuffer::with_size(voxel_box.size);
        buffer.set_channel_depth(sdf_channel, depth);
        self.access
            .copy(voxel_box.position, &mut buffer, 1 << sdf_channel);
        let relative_center = sphere_center - conv::vec3i_to_vec3f(voxel_box.position);
        let signed_strength = if self.state.mode == ToolMode::Remove {
            -strength
        } else {
            strength
        };
        grow_sphere_buffer(
            &mut buffer,
            self.state.sdf_scale * signed_strength,
            relative_center,
            sphere_radius,
        );

        self.access
            .paste(voxel_box.position, &buffer, 1 << sdf_channel);
        self.access.post_edit(&area);
        Ok(())
    }

    /// Value attached to the voxel at `pos`, or `None`.
    pub fn get_voxel_metadata(&mut self, pos: Vector3i) -> Option<MetadataValue> {
        self.access.get_voxel_metadata(pos)
    }

    /// Attach `value` to the voxel at `pos`, or remove it when `value` is
    /// `None`. Matches `set_voxel_metadata`: a single-voxel edit, so the
    /// target is notified of it.
    pub fn set_voxel_metadata(
        &mut self,
        pos: Vector3i,
        value: Option<MetadataValue>,
    ) -> Result<(), ToolInputError> {
        let area = Box3i::new(pos, Vector3i::splat(1));
        self.require_editable(&area)?;
        if !self.access.set_voxel_metadata(pos, value) {
            return Err(ToolInputError::MetadataUnsupported);
        }
        self.access.post_edit(&area);
        Ok(())
    }

    /// A zero `channels_mask` selects the edited channel only, like upstream
    /// terrain tools.
    fn resolved_mask(&self, channels_mask: u8) -> u8 {
        if channels_mask == 0 {
            1 << self.channel_index()
        } else {
            channels_mask
        }
    }

    /// Copy voxels at `pos` into `dst`. With `with_metadata`, `dst` also takes
    /// the value of every copied voxel: voxels the target has none for lose
    /// theirs.
    pub fn copy(
        &mut self,
        pos: Vector3i,
        dst: &mut VoxelBuffer,
        channels_mask: u8,
        with_metadata: bool,
    ) {
        let mask = self.resolved_mask(channels_mask);
        self.access.copy(pos, dst, mask);
        if with_metadata {
            for dst_pos in Box3i::new(Vector3i::zero(), dst.size()).iter_cells_zxy() {
                let value = add_checked(pos, dst_pos)
                    .and_then(|src_pos| self.access.get_voxel_metadata(src_pos))
                    .unwrap_or(MetadataValue::Nil);
                dst.set_voxel_metadata(dst_pos, value);
            }
        }
    }

    /// Paste `src` at `pos`. Voxels the source has metadata for replace the
    /// destination's metadata; the rest of the pasted area loses its own.
    pub fn paste(&mut self, pos: Vector3i, src: &VoxelBuffer, channels_mask: u8) {
        let mask = self.resolved_mask(channels_mask);
        let area = Box3i::new(pos, src.size());
        self.access.paste(pos, src, mask);
        self.access.erase_voxel_metadata_in_area(&area);
        self.access
            .copy_voxel_metadata_in_area(src, Box3i::new(Vector3i::zero(), src.size()), pos);
        self.access.post_edit(&area);
    }

    /// Paste `src` at `pos` where its `mask_channel` differs from `mask_value`.
    pub fn paste_masked(
        &mut self,
        pos: Vector3i,
        src: &VoxelBuffer,
        channels_mask: u8,
        mask_channel: u8,
        mask_value: u64,
    ) -> Result<(), ToolInputError> {
        if usize::from(mask_channel) >= MAX_CHANNELS {
            return Err(ToolInputError::InvalidMaskChannel);
        }
        let mask = self.resolved_mask(channels_mask);
        self.access
            .paste_masked(pos, src, mask, mask_channel, mask_value);
        self.access.post_edit(&Box3i::new(pos, src.size()));
        Ok(())
    }

    /// Paste `src` at `pos` where its `src_mask_channel` differs from
    /// `src_mask_value` and the destination's `dst_mask_channel` is writable.
    #[allow(clippy::too_many_arguments)]
    pub fn paste_masked_writable_list(
        &mut self,
        pos: Vector3i,
        src: &VoxelBuffer,
        channels_mask: u8,
        src_mask_channel: u8,
        src_mask_value: u64,
        dst_mask_channel: u8,
        dst_writable_list: &[i32],
    ) -> Result<(), ToolInputError> {
        if usize::from(src_mask_channel) >= MAX_CHANNELS
            || usize::from(dst_mask_channel) >= MAX_CHANNELS
        {
            return Err(ToolInputError::InvalidMaskChannel);
        }
        if dst_writable_list.iter().any(|&value| value < 0) {
            return Err(ToolInputError::InvalidWritableValue);
        }
        if dst_writable_list.is_empty() {
            return Ok(());
        }
        let mask = self.resolved_mask(channels_mask);
        self.access.paste_masked_writable_list(
            pos,
            src,
            mask,
            src_mask_channel,
            src_mask_value,
            dst_mask_channel,
            dst_writable_list,
        );
        self.access.post_edit(&Box3i::new(pos, src.size()));
        Ok(())
    }
}

/// Combine a shape's signed distance with an existing SDF value. With
/// `strength` below 1 the result is blended towards the original value.
/// Matches upstream `SdfUnion` / `SdfSubtract` / `SdfSet`.
pub fn blend_sdf(existing: f32, shape_sdf: f32, mode: ToolMode, strength: f32) -> f32 {
    match mode {
        ToolMode::Add => funcs::lerp_f32(existing, sdf::sdf_union(existing, shape_sdf), strength),
        ToolMode::Remove => {
            funcs::lerp_f32(existing, sdf::sdf_subtract(existing, shape_sdf), strength)
        }
        ToolMode::Set | ToolMode::TexturePaint => funcs::lerp_f32(existing, shape_sdf, strength),
    }
}

// ---------------------------------------------------------------------------
// Single-buffer access
// ---------------------------------------------------------------------------

/// Tool access to a single [`VoxelBuffer`]. This is the target of upstream
/// `VoxelToolBuffer`: every position inside the buffer is editable.
pub struct BufferToolAccess<'a> {
    buffer: &'a mut VoxelBuffer,
}

impl<'a> BufferToolAccess<'a> {
    pub fn new(buffer: &'a mut VoxelBuffer) -> Self {
        Self { buffer }
    }

    fn bounds(&self) -> Box3i {
        Box3i::new(Vector3i::zero(), self.buffer.size())
    }

    fn contains(&self, pos: Vector3i) -> bool {
        self.bounds().contains_point(pos)
    }
}

impl VoxelToolAccess for BufferToolAccess<'_> {
    fn channel_depth(&self, channel: usize) -> Option<ChannelDepth> {
        (channel < MAX_CHANNELS).then(|| self.buffer.channel_depth(channel))
    }

    fn editable_bounds(&self) -> Option<Box3i> {
        Some(self.bounds())
    }

    fn get_voxel(&mut self, pos: Vector3i, channel: usize) -> Option<u64> {
        if !self.contains(pos) {
            return None;
        }
        Some(self.buffer.get_voxel(pos.x, pos.y, pos.z, channel))
    }

    fn set_voxel(&mut self, pos: Vector3i, channel: usize, value: u64) -> bool {
        if !self.contains(pos) {
            return false;
        }
        self.buffer.set_voxel(value, pos.x, pos.y, pos.z, channel);
        true
    }

    fn is_area_editable(&self, area: &Box3i) -> bool {
        self.bounds().encloses(*area)
    }

    fn post_edit(&mut self, _area: &Box3i) {
        // Nothing special to do.
    }

    fn copy(&mut self, pos: Vector3i, dst: &mut VoxelBuffer, channels_mask: u8) {
        let Some(src_max) = add_checked(pos, dst.size()) else {
            // Extreme coordinates: fall back to the per-voxel generic path.
            return VoxelToolAccess::copy(self, pos, dst, channels_mask);
        };
        for channel in 0..MAX_CHANNELS {
            if channels_mask & (1 << channel) == 0 {
                continue;
            }
            dst.set_channel_depth(channel, self.buffer.channel_depth(channel));
            dst.copy_channel_from_area(self.buffer, pos, src_max, Vector3i::zero(), channel);
        }
    }

    fn paste(&mut self, pos: Vector3i, src: &VoxelBuffer, channels_mask: u8) {
        self.buffer.paste(src, Vector3i::zero(), pos, channels_mask);
    }

    fn get_voxel_metadata(&mut self, pos: Vector3i) -> Option<MetadataValue> {
        self.buffer.voxel_metadata(pos).cloned()
    }

    fn set_voxel_metadata(&mut self, pos: Vector3i, value: Option<MetadataValue>) -> bool {
        if !self.contains(pos) {
            return false;
        }
        self.buffer
            .set_voxel_metadata(pos, value.unwrap_or(MetadataValue::Nil));
        true
    }

    fn erase_voxel_metadata_in_area(&mut self, area: &Box3i) {
        self.buffer.clear_voxel_metadata_in_area(area);
    }

    fn copy_voxel_metadata_in_area(
        &mut self,
        src: &VoxelBuffer,
        src_box: Box3i,
        dst_origin: Vector3i,
    ) {
        self.buffer
            .copy_voxel_metadata_in_area(src, src_box, dst_origin);
    }
}

fn add_checked(a: Vector3i, b: Vector3i) -> Option<Vector3i> {
    Some(Vector3i::new(
        a.x.checked_add(b.x)?,
        a.y.checked_add(b.y)?,
        a.z.checked_add(b.z)?,
    ))
}

// ---------------------------------------------------------------------------
// Buffer-level brushes
// ---------------------------------------------------------------------------

/// Separable box blur of a padded SDF buffer, blended inside a sphere of
/// influence. Matches `ops::box_blur`.
///
/// `dst` is resized to `src.size() - 2 * radius` and receives the blurred
/// values of the inner region. `sphere_pos` is relative to the destination's
/// origin; voxels outside the sphere are copied unchanged.
pub fn box_blur(
    src: &VoxelBuffer,
    dst: &mut VoxelBuffer,
    radius: i32,
    sphere_pos: Vector3f,
    sphere_radius: f32,
) -> Result<(), ToolInputError> {
    if radius < 1 {
        return Err(ToolInputError::InvalidBlurRadius);
    }
    let src_size = src.size();
    let dst_size = src_size - Vector3i::splat(radius * 2);
    if dst_size.x < 0 || dst_size.y < 0 || dst_size.z < 0 {
        return Err(ToolInputError::AreaSmallerThanBlurRadius);
    }
    let sdf_channel = ChannelId::Sdf.index();
    let sdf_depth = src.channel_depth(sdf_channel);
    dst.create(dst_size);
    dst.set_channel_depth(sdf_channel, sdf_depth);
    if dst_size.volume_u64() == 0 {
        // Nothing to blur: the in-place passes below would read past the
        // work buffer, which only has room around a non-empty destination.
        return Ok(());
    }

    let box_size = radius * 2 + 1;
    let box_size_f = box_size as f32;
    let sphere_radius_s = sphere_radius * sphere_radius;

    // The blur is separable: one axis at a time, each pass sliding an averaging
    // window with a ring buffer so every step reads a single new sample.
    let ring_len = (box_size as usize).next_power_of_two();
    let ring_mask = ring_len - 1;
    let mut ring = vec![0.0f32; ring_len];
    // Extra length in X and Z to hold blurred samples the later passes need.
    let tmp_size = Vector3i::new(dst_size.x + 2 * radius, dst_size.y, dst_size.z + 2 * radius);
    let mut tmp = vec![0.0f32; tmp_size.volume_u64() as usize];
    let sample_src = |x: i32, y: i32, z: i32| src.get_voxel_f(x, y, z, sdf_channel);
    let ring_write = (box_size as usize) & ring_mask;

    // Y blur: reads the padded source, keeps padding in X and Z.
    let mut tmp_i = 0usize;
    for z in 0..tmp_size.z {
        for x in 0..tmp_size.x {
            let mut sum = 0.0f32;
            for y in 0..box_size {
                let sd = sample_src(x, y, z);
                ring[y as usize] = sd;
                sum += sd;
            }
            tmp[tmp_i] = sum / box_size_f;
            tmp_i += 1;
            let (mut rbr, mut rbw) = (0usize, ring_write);
            // Look 2*radius ahead: the source is also bigger in Y.
            for y in 1..tmp_size.y {
                let sd = sample_src(x, y + radius * 2, z);
                sum -= ring[rbr];
                sum += sd;
                ring[rbw] = sd;
                rbr = (rbr + 1) & ring_mask;
                rbw = (rbw + 1) & ring_mask;
                tmp[tmp_i] = sum / box_size_f;
                tmp_i += 1;
            }
        }
    }

    // X blur: reads and writes `tmp` in place, only for the final area.
    let stride = tmp_size.y as usize;
    for z in 0..tmp_size.z {
        for y in 0..tmp_size.y {
            let mut tmp_i = Vector3i::new(0, y, z).zxy_index(tmp_size) as usize;
            let mut sum = 0.0f32;
            for x in 0..box_size {
                let sd = tmp[tmp_i + x as usize * stride];
                ring[x as usize] = sd;
                sum += sd;
            }
            tmp_i += radius as usize * stride;
            tmp[tmp_i] = sum / box_size_f;
            let (mut rbr, mut rbw) = (0usize, ring_write);
            for _ in radius + 1..tmp_size.x - radius {
                tmp_i += stride;
                let sd = tmp[tmp_i + radius as usize * stride];
                sum -= ring[rbr];
                sum += sd;
                ring[rbw] = sd;
                rbr = (rbr + 1) & ring_mask;
                rbw = (rbw + 1) & ring_mask;
                tmp[tmp_i] = sum / box_size_f;
            }
        }
    }

    // Z blur, in place like the X pass.
    let stride = (tmp_size.y * tmp_size.x) as usize;
    for x in radius..tmp_size.x - radius {
        for y in 0..tmp_size.y {
            let mut tmp_i = Vector3i::new(x, y, 0).zxy_index(tmp_size) as usize;
            let mut sum = 0.0f32;
            for z in 0..box_size {
                let sd = tmp[tmp_i + z as usize * stride];
                ring[z as usize] = sd;
                sum += sd;
            }
            tmp_i += radius as usize * stride;
            tmp[tmp_i] = sum / box_size_f;
            let (mut rbr, mut rbw) = (0usize, ring_write);
            for _ in radius + 1..tmp_size.z - radius {
                tmp_i += stride;
                let sd = tmp[tmp_i + radius as usize * stride];
                sum -= ring[rbr];
                sum += sd;
                ring[rbw] = sd;
                rbr = (rbr + 1) & ring_mask;
                rbw = (rbw + 1) & ring_mask;
                tmp[tmp_i] = sum / box_size_f;
            }
        }
    }

    // Blend using shape.
    for z in 0..dst_size.z {
        for x in 0..dst_size.x {
            for y in 0..dst_size.y {
                let src_sd = sample_src(x + radius, y + radius, z + radius);
                let offset = Vector3f::new(
                    x as f32 - sphere_pos.x,
                    y as f32 - sphere_pos.y,
                    z as f32 - sphere_pos.z,
                );
                let sphere_ds = v3::length_squared(offset);
                if sphere_ds > sphere_radius_s {
                    // Outside of brush.
                    dst.set_voxel_f(src_sd, x, y, z, sdf_channel);
                    continue;
                }
                // Brush factor.
                let factor = funcs::clamp(1.0 - sphere_ds / sphere_radius_s, 0.0, 1.0);
                let tmp_pos = Vector3i::new(x + radius, y, z + radius);
                let tmp_sd = tmp[tmp_pos.zxy_index(tmp_size) as usize];
                dst.set_voxel_f(
                    funcs::lerp_f32(src_sd, tmp_sd, factor),
                    x,
                    y,
                    z,
                    sdf_channel,
                );
            }
        }
    }
    Ok(())
}

/// Offset the SDF inside a sphere of influence. Subtracting a distance "grows"
/// the shape; a negative `strength` shrinks it. `sphere_pos` is relative to
/// the buffer origin. Matches `ops::grow_sphere`.
pub fn grow_sphere_buffer(
    buffer: &mut VoxelBuffer,
    strength: f32,
    sphere_pos: Vector3f,
    sphere_radius: f32,
) {
    let size = buffer.size();
    let sdf_channel = ChannelId::Sdf.index();
    let sphere_radius_squared = sphere_radius * sphere_radius;
    let inv_sphere_radius = 1.0 / sphere_radius;
    for z in 0..size.z {
        for x in 0..size.x {
            for y in 0..size.y {
                let offset = Vector3f::new(
                    x as f32 - sphere_pos.x,
                    y as f32 - sphere_pos.y,
                    z as f32 - sphere_pos.z,
                );
                let sphere_ds = v3::length_squared(offset);
                if sphere_ds > sphere_radius_squared {
                    // Outside of brush.
                    continue;
                }
                let distance = sphere_ds.sqrt();
                let sd_offset = strength * (sphere_radius - distance) * inv_sphere_radius;
                let src_sd = buffer.get_voxel_f(x, y, z, sdf_channel);
                buffer.set_voxel_f(src_sd - sd_offset, x, y, z, sdf_channel);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SDF raycast
// ---------------------------------------------------------------------------

/// Result of [`raycast_sdf`], [`raycast_blocky`] and [`raycast_nonzero`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfRayHit {
    /// First voxel the ray found solid.
    pub position: Vector3i,
    /// Voxel the ray was in before that.
    pub previous_position: Vector3i,
    /// Distance along the ray of the approximated surface.
    pub distance: f32,
    /// Unit vector pointing away from the surface, or zero when normals were
    /// disabled or could not be computed.
    pub normal: Vector3f,
}

/// Bisect the segment `pos0 + dir * d` (`d` in a range around `0..=d1`) for the
/// SDF zero crossing and return the `d` whose sample is closest to zero. The
/// range is first widened by up to 2 units on either side when its ends do not
/// straddle the surface. Matches `approximate_distance_to_isosurface_binary_search`.
fn distance_to_isosurface_binary_search<S>(
    mut sample: S,
    pos0: Vector3f,
    dir: Vector3f,
    mut d1: f32,
    iterations: u8,
) -> f32
where
    S: FnMut(Vector3f) -> f32,
{
    let mut d0 = 0.0f32;
    let mut sdf0 = sample(pos0);
    // The start may be a rough approximation slightly below the surface.
    for _ in 0..4 {
        if sdf0 >= 0.0 {
            break;
        }
        d0 -= 0.5;
        sdf0 = sample(pos0 + dir * d0);
    }

    let mut sdf1 = sample(pos0 + dir * d1);
    for _ in 0..4 {
        if sdf1 <= 0.0 {
            break;
        }
        d1 += 0.5;
        sdf1 = sample(pos0 + dir * d1);
    }

    if (sdf0 > 0.0) != (sdf1 > 0.0) {
        for _ in 0..iterations {
            let dm = 0.5 * (d0 + d1);
            let sdf_mid = sample(pos0 + dir * dm);
            if (sdf_mid > 0.0) != (sdf0 > 0.0) {
                sdf1 = sdf_mid;
                d1 = dm;
            } else {
                sdf0 = sdf_mid;
                d0 = dm;
            }
        }
    }

    // Pick the distance closest to the surface.
    if sdf0.abs() < sdf1.abs() {
        d0
    } else {
        d1
    }
}

/// March a ray through the SDF channel and refine the hit to the surface.
/// Matches upstream `raycast_sdf`.
///
/// A voxel DDA finds the first solid voxel. Voxels are sampled half a unit
/// ahead of the ray, because marching cubes centers matter on the lower corner
/// of its voxel. `binary_search_iterations` then bisect the step that entered
/// the hit voxel, and `normal` is the gradient of the interpolated SDF there.
/// Positions the target cannot read count as far outside.
pub fn raycast_sdf(
    access: &mut dyn VoxelToolAccess,
    origin: Vector3f,
    direction: Vector3f,
    max_distance: f32,
    binary_search_iterations: u8,
    normal_enabled: bool,
) -> Option<SdfRayHit> {
    let channel = ChannelId::Sdf.index();
    let depth = access.channel_depth(channel);
    let (hit, previous_distance) = {
        let mut previous_distance = 0.0f32;
        let mut sample_voxel = |pos: Vector3i| -> f32 {
            match (access.get_voxel(pos, channel), depth) {
                (Some(raw), Some(depth)) => raw_voxel_to_real(raw, depth),
                _ => SDF_FAR_OUTSIDE,
            }
        };
        let hit = voxel_raycast(
            origin + Vector3f::splat(0.5),
            direction,
            max_distance,
            |state| {
                previous_distance = state.prev_distance;
                sample_voxel(state.position) < 0.0
            },
        )?;
        (hit, previous_distance)
    };

    let mut distance = hit.distance;
    if binary_search_iterations > 0 {
        let start = origin + direction * previous_distance;
        let length = hit.distance - previous_distance;
        distance = previous_distance
            + distance_to_isosurface_binary_search(
                |pos| {
                    get_sdf_interpolated(
                        |pos| match (access.get_voxel(pos, channel), depth) {
                            (Some(raw), Some(depth)) => raw_voxel_to_real(raw, depth),
                            _ => SDF_FAR_OUTSIDE,
                        },
                        pos,
                    )
                },
                start,
                direction,
                length,
                binary_search_iterations,
            );
    }

    let mut normal = Vector3f::zero();
    if normal_enabled {
        let at = origin + direction * distance;
        let mut interpolated = |offset: Vector3f| -> f32 {
            get_sdf_interpolated(
                |pos| match (access.get_voxel(pos, channel), depth) {
                    (Some(raw), Some(depth)) => raw_voxel_to_real(raw, depth),
                    _ => SDF_FAR_OUTSIDE,
                },
                at + offset,
            )
        };
        let gradient = Vector3f::new(
            interpolated(AXIS_X_F) - interpolated(-AXIS_X_F),
            interpolated(AXIS_Y_F) - interpolated(-AXIS_Y_F),
            interpolated(AXIS_Z_F) - interpolated(-AXIS_Z_F),
        );
        if v3::length_squared(gradient) > 1e-12 {
            normal = v3::normalized(gradient);
        }
    }

    Some(SdfRayHit {
        position: hit.position,
        previous_position: hit.previous_position,
        distance,
        normal,
    })
}

const AXIS_X_F: Vector3f = Vector3f::new(1.0, 0.0, 0.0);
const AXIS_Y_F: Vector3f = Vector3f::new(0.0, 1.0, 0.0);
const AXIS_Z_F: Vector3f = Vector3f::new(0.0, 0.0, 1.0);

// ---------------------------------------------------------------------------
// Blocky and nonzero raycasts
// ---------------------------------------------------------------------------

/// March a ray through blocky terrain and hit the first model collision box
/// it crosses. Matches upstream `raycast_blocky`.
///
/// A voxel DDA walks the cells the ray enters; in each, every collision box of
/// the voxel's model is tested against the whole segment, so a shorter cube
/// (or any custom box) is hit where the ray actually meets it. Only models
/// whose `box_collision_mask` shares a bit with `collision_mask` count, and
/// the hit's normal is that of the box face entered. `direction` must be
/// normalized; positions the target cannot read are air.
pub fn raycast_blocky(
    access: &mut dyn VoxelToolAccess,
    library: &crate::meshers::blocky::BakedLibrary,
    origin: Vector3f,
    direction: Vector3f,
    max_distance: f32,
    collision_mask: u32,
) -> Option<SdfRayHit> {
    let channel = ChannelId::Type.index();
    let segment_end = origin + direction * max_distance;
    let mut hit_point = Vector3f::zero();
    let mut hit_normal = Vector3f::zero();
    let hit = voxel_raycast(origin, direction, max_distance, |state| {
        let value = u32::try_from(access.get_voxel(state.position, channel).unwrap_or(0))
            .unwrap_or(u32::MAX);
        if !library.has_model(value) {
            return false;
        }
        let model = &library.models[value as usize];
        if model.box_collision_mask & collision_mask == 0 {
            return false;
        }
        for aabb in &model.box_collision_aabbs {
            let offset = Vector3f::new(
                state.position.x as f32,
                state.position.y as f32,
                state.position.z as f32,
            );
            if let Some((point, normal)) = aabb
                .translated(offset)
                .intersects_segment(origin, segment_end)
            {
                hit_point = point;
                hit_normal = normal;
                return true;
            }
        }
        false
    })?;
    Some(SdfRayHit {
        position: hit.position,
        previous_position: hit.previous_position,
        distance: v3::length(hit_point - origin),
        normal: hit_normal,
    })
}

/// March a ray and hit the first voxel whose `channel` is not zero. Matches
/// upstream `raycast_nonzero`, used where every non-empty voxel is a full
/// cube (the cubes mesher's color channel, or the type channel without a
/// mesher). The hit's distance is where the ray enters the voxel and its
/// normal the face stepped through. `direction` must be normalized.
pub fn raycast_nonzero(
    access: &mut dyn VoxelToolAccess,
    origin: Vector3f,
    direction: Vector3f,
    max_distance: f32,
    channel: usize,
) -> Option<SdfRayHit> {
    let hit = voxel_raycast(origin, direction, max_distance, |state| {
        access.get_voxel(state.position, channel).unwrap_or(0) != 0
    })?;
    let normal = hit.position - hit.previous_position;
    Some(SdfRayHit {
        position: hit.position,
        previous_position: hit.previous_position,
        distance: hit.distance,
        normal: Vector3f::new(normal.x as f32, normal.y as f32, normal.z as f32),
    })
}

// ---------------------------------------------------------------------------
// Generic raycast
// ---------------------------------------------------------------------------

/// How a target's voxels are hit by rays. Matches the choice upstream makes
/// from the mesher in use.
#[derive(Clone, Copy)]
pub enum RaycastTarget<'a> {
    /// Blocky models: their collision boxes, and only those matching the mask.
    Blocky(&'a crate::meshers::blocky::BakedLibrary),
    /// A full unit cube for every voxel whose `channel` is not zero.
    FullCubes { channel: usize },
    /// A signed distance field, refined onto its surface.
    Smooth,
}

/// March a ray through the target, each kind of voxel its own way. Matches
/// upstream `raycast_generic`. `direction` must be normalized.
#[allow(clippy::too_many_arguments)]
pub fn raycast_generic(
    access: &mut dyn VoxelToolAccess,
    target: RaycastTarget<'_>,
    origin: Vector3f,
    direction: Vector3f,
    max_distance: f32,
    collision_mask: u32,
    binary_search_iterations: u8,
    normal_enabled: bool,
) -> Option<SdfRayHit> {
    match target {
        RaycastTarget::Blocky(library) => raycast_blocky(
            access,
            library,
            origin,
            direction,
            max_distance,
            collision_mask,
        ),
        RaycastTarget::FullCubes { channel } => {
            raycast_nonzero(access, origin, direction, max_distance, channel)
        }
        RaycastTarget::Smooth => raycast_sdf(
            access,
            origin,
            direction,
            max_distance,
            binary_search_iterations,
            normal_enabled,
        ),
    }
}

/// [`raycast_generic`] for a ray given in the space of `to_world`, the
/// terrain's transform. Matches upstream `raycast_generic_world`: the ray is
/// taken into the terrain's space, and the distance and normal of the hit
/// come back in world space. A ray that has no length in the terrain's space,
/// or a transform that cannot be inverted, hits nothing.
#[allow(clippy::too_many_arguments)]
pub fn raycast_world(
    access: &mut dyn VoxelToolAccess,
    target: RaycastTarget<'_>,
    origin: Vector3f,
    direction: Vector3f,
    max_distance: f32,
    collision_mask: u32,
    binary_search_iterations: u8,
    normal_enabled: bool,
    to_world: &Transform3f,
) -> Option<SdfRayHit> {
    let to_local = to_world.inverse()?;
    let start = to_local.xform(origin);
    let end = to_local.xform(origin + direction * max_distance);
    let length = v3::length(end - start);
    if length * length < 0.000001 {
        return None;
    }
    let mut hit = raycast_generic(
        access,
        target,
        start,
        (end - start) * (1.0 / length),
        length,
        collision_mask,
        binary_search_iterations,
        normal_enabled,
    )?;
    hit.distance *= max_distance / length;
    hit.normal = if normal_enabled {
        // By the inverse-transpose of the basis, so the normal stays unit and
        // perpendicular however the terrain is scaled or stretched.
        let turned = match to_world.basis.inverse() {
            Some(inverse) => {
                inverse.get_column(0) * hit.normal.x
                    + inverse.get_column(1) * hit.normal.y
                    + inverse.get_column(2) * hit.normal.z
            }
            None => to_world.basis.xform(hit.normal),
        };
        if v3::length_squared(turned) > 1e-12 {
            v3::normalized(turned)
        } else {
            Vector3f::zero()
        }
    } else {
        Vector3f::zero()
    };
    Some(hit)
}

// ---------------------------------------------------------------------------
// Encoding helpers
// ---------------------------------------------------------------------------

/// Pack a float color lossily into `rrrrggggbbbbaaaa`. Matches
/// `VoxelTool::color_to_u16`.
pub fn color_to_u16(color: Color) -> u16 {
    Color8::from_color(color).to_u16()
}

/// Pack a float color into `rrrrrrrrggggggggbbbbbbbbaaaaaaaa`. Matches
/// `VoxelTool::color_to_u32`.
pub fn color_to_u32(color: Color) -> u32 {
    Color8::from_color(color).to_u32()
}

/// Pack a float color into four 4-bit weights. Matches
/// `VoxelTool::color_to_u16_weights`.
pub fn color_to_u16_weights(color: Color) -> u16 {
    let c = Color8::from_color(color);
    mixel4::encode_weights_to_packed_u16_lossy(c.r, c.g, c.b, c.a)
}

/// Pack four material indices. Matches `VoxelTool::vec4i_to_u16_indices`.
/// Components wrap like the C++ integer conversion.
pub fn vec4i_to_u16_indices(v: Vector4i) -> u16 {
    let wrap = |value: i32| (value as u32) as u8;
    mixel4::encode_indices_to_packed_u16(wrap(v.x), wrap(v.y), wrap(v.z), wrap(v.w))
}

/// Unpack four material indices. Matches `VoxelTool::u16_indices_to_vec4i`.
pub fn u16_indices_to_vec4i(encoded: u16) -> Vector4i {
    let indices = mixel4::decode_indices_from_packed_u16(encoded);
    Vector4i::new(
        i32::from(indices[0]),
        i32::from(indices[1]),
        i32::from(indices[2]),
        i32::from(indices[3]),
    )
}

/// Unpack four 4-bit weights into a float color. Matches
/// `VoxelTool::u16_weights_to_color`.
pub fn u16_weights_to_color(encoded: u16) -> Color {
    let weights = mixel4::decode_weights_from_packed_u16(encoded);
    Color::new(
        weights[0] as f32 / 255.0,
        weights[1] as f32 / 255.0,
        weights[2] as f32 / 255.0,
        weights[3] as f32 / 255.0,
    )
}

/// Divide a color by the sum of its components. Matches
/// `VoxelTool::normalize_color`.
pub fn normalize_color(color: Color) -> Color {
    let sum = color.r + color.g + color.b + color.a;
    if sum < 0.00001 {
        return Color::TRANSPARENT;
    }
    Color::new(color.r / sum, color.g / sum, color.b / sum, color.a / sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sdf_buffer(size: i32, depth: ChannelDepth, fill: f32) -> VoxelBuffer {
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(size));
        buffer.set_channel_depth(ChannelId::Sdf.index(), depth);
        buffer.clear_channel_f(ChannelId::Sdf.index(), fill);
        buffer
    }

    fn blocky_buffer(size: i32) -> VoxelBuffer {
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(size));
        buffer.set_channel_depth(ChannelId::Type.index(), ChannelDepth::Bit16);
        buffer
    }

    fn approximate(a: f32, b: f32, tolerance: f32) -> bool {
        (a - b).abs() <= tolerance
    }

    #[test]
    fn state_defaults_and_clamps_match_upstream() {
        let mut state = VoxelToolState::default();
        assert_eq!(state.channel_index(), ChannelId::Type.index());
        assert_eq!(state.mode(), ToolMode::Add);
        assert_eq!(state.sdf_scale(), 1.0);
        assert_eq!(state.sdf_strength(), 1.0);
        assert!(state.raycast_normal_enabled);
        assert_eq!(state.texture_params(), TextureParams::default());
        assert_eq!(state.texture_falloff(), 0.5);

        assert_eq!(
            state.set_channel(MAX_CHANNELS),
            Err(ToolInputError::InvalidChannel)
        );
        assert_eq!(state.set_channel(7), Ok(()));
        assert_eq!(state.channel_index(), 7);

        assert_eq!(state.set_sdf_scale(-5.0), Ok(()));
        assert_eq!(state.sdf_scale(), 0.00001);
        assert_eq!(
            state.set_sdf_scale(f32::NAN),
            Err(ToolInputError::NonFiniteInput)
        );

        assert_eq!(state.set_sdf_strength(3.0), Ok(()));
        assert_eq!(state.sdf_strength(), 1.0);
        assert_eq!(state.set_texture_opacity(-1.0), Ok(()));
        assert_eq!(state.texture_opacity(), 0.0);

        assert_eq!(
            state.set_texture_index(16),
            Err(ToolInputError::InvalidTextureIndex)
        );
        assert_eq!(state.set_texture_index(15), Ok(()));
        assert_eq!(state.texture_index(), 15);

        // Sharpness is the inverse of falloff, clamped to 0.001..1.
        assert_eq!(state.set_texture_falloff(0.25), Ok(()));
        assert_eq!(state.texture_params().sharpness, 4.0);
        assert_eq!(state.texture_falloff(), 0.25);
        assert_eq!(state.set_texture_falloff(0.0), Ok(()));
        assert_eq!(state.texture_falloff(), 0.001);
    }

    #[test]
    fn tool_mode_round_trips_indices() {
        for index in 0..4 {
            assert_eq!(
                ToolMode::from_index(index).map(ToolMode::index),
                Some(index)
            );
        }
        assert_eq!(ToolMode::from_index(4), None);
        assert_eq!(ToolMode::from_index(-1), None);
    }

    #[test]
    fn sphere_add_makes_center_solid_and_leaves_outside() {
        let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, SDF_FAR_OUTSIDE);
        let state = VoxelToolState {
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            ..state
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .do_sphere(Vector3f::splat(16.0), 4.0)
            .unwrap();

        let sdf = ChannelId::Sdf.index();
        assert!(access.buffer.get_voxel_f(16, 16, 16, sdf) < -3.0);
        assert!(approximate(
            access.buffer.get_voxel_f(0, 0, 0, sdf),
            SDF_FAR_OUTSIDE,
            1.0
        ));
        // One voxel outside the radius blends towards the sphere's distance.
        let outside = access.buffer.get_voxel_f(21, 16, 16, sdf);
        assert!(approximate(outside, 1.0, 0.1), "outside value {outside}");
    }

    #[test]
    fn sphere_remove_carves_and_strength_blends() {
        let sdf = ChannelId::Sdf.index();

        let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, SDF_FAR_INSIDE);
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            mode: ToolMode::Remove,
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .do_sphere(Vector3f::splat(16.0), 4.0)
            .unwrap();
        assert!(access.buffer.get_voxel_f(16, 16, 16, sdf) > 3.0);

        // Half strength keeps half of the original SDF.
        let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, SDF_FAR_INSIDE);
        let state = VoxelToolState {
            sdf_strength: 0.5,
            ..state
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .do_sphere(Vector3f::splat(16.0), 4.0)
            .unwrap();
        // `max(-100, -shape)` carves to +4; halfway to it from -100 is -48.
        let center = access.buffer.get_voxel_f(16, 16, 16, sdf);
        assert!(approximate(center, -48.0, 1.0), "center value {center}");
    }

    #[test]
    fn sdf_scale_stretches_the_gradient() {
        let sdf = ChannelId::Sdf.index();
        let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, SDF_FAR_OUTSIDE);
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            sdf_scale: 2.0,
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .do_sphere(Vector3f::splat(16.0), 4.0)
            .unwrap();
        // One voxel outside the surface: twice the unscaled distance of 1.
        let outside = access.buffer.get_voxel_f(21, 16, 16, sdf);
        assert!(approximate(outside, 2.0, 0.1), "scaled value {outside}");
    }

    /// Closed octahedron of "radius" `r` around the origin: 8 triangles.
    fn octahedron(r: f32) -> super::super::mesh_sdf::MeshGeometry {
        let vertices = vec![
            Vector3f::new(r, 0.0, 0.0),
            Vector3f::new(-r, 0.0, 0.0),
            Vector3f::new(0.0, r, 0.0),
            Vector3f::new(0.0, -r, 0.0),
            Vector3f::new(0.0, 0.0, r),
            Vector3f::new(0.0, 0.0, -r),
        ];
        let mut indices = Vec::new();
        for face in [
            [0usize, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ] {
            let [a, b, c] = face;
            // Godot's front-face normal, like the bake uses.
            let normal = v3::cross(vertices[a] - vertices[c], vertices[a] - vertices[b]);
            let facing = v3::dot(normal, vertices[a] + vertices[b] + vertices[c]);
            indices.extend_from_slice(&[a, b, c]);
            if facing < 0.0 {
                let n = indices.len();
                indices.swap(n - 2, n - 1);
            }
        }
        indices.shrink_to_fit();
        super::super::mesh_sdf::MeshGeometry {
            vertices,
            indices: indices.iter().map(|&i| i as u32).collect(),
        }
    }

    fn baked_octahedron() -> Arc<MeshSdf> {
        use super::super::mesh_sdf::{bake_mesh_sdf, BakeMode, MeshSdfBakeSettings};
        Arc::new(
            bake_mesh_sdf(
                &octahedron(2.0),
                MeshSdfBakeSettings {
                    mode: BakeMode::AccurateNaive,
                    cell_count: 32,
                    margin_ratio: 0.5,
                    boundary_sign_fix_enabled: false,
                    ..MeshSdfBakeSettings::default()
                },
            )
            .expect("octahedron bakes"),
        )
    }

    fn mesh_state() -> VoxelToolState {
        VoxelToolState {
            channel: ChannelId::Sdf as u8,
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        }
    }

    fn placed(offset: Vector3f) -> Transform3f {
        Transform3f::new(crate::math::Basis3f::identity(), offset)
    }

    #[test]
    fn mesh_brush_carves_a_baked_shape_where_it_is_placed() {
        let sdf_channel = ChannelId::Sdf.index();
        let mut buffer = sdf_buffer(40, ChannelDepth::Bit32, SDF_FAR_OUTSIDE);
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&mesh_state(), &mut access)
            .do_mesh(baked_octahedron(), placed(Vector3f::splat(20.0)), 0.0)
            .expect("mesh brush applies");
        let buffer = access.buffer;
        // The center of the octahedron is `2 / sqrt(3)` from its faces.
        let center = buffer.get_voxel_f(20, 20, 20, sdf_channel);
        assert!(
            approximate(center, -2.0 / 3.0f32.sqrt(), 0.05),
            "center {center}"
        );
        // Four voxels above the center: two past the tip.
        let tip = buffer.get_voxel_f(20, 24, 20, sdf_channel);
        assert!(approximate(tip, 2.0, 0.2), "past the tip {tip}");
        // Diagonally off the center, `(1, 1, 1)` is `1/sqrt(3)` outside the
        // faces of the octahedron `|x| + |y| + |z| = 2`.
        let near = buffer.get_voxel_f(21, 21, 21, sdf_channel);
        assert!(approximate(near, 1.0 / 3.0f32.sqrt(), 0.05), "near {near}");
        // Outside the brush bounds nothing is written.
        assert_eq!(buffer.get_voxel_f(0, 0, 0, sdf_channel), SDF_FAR_OUTSIDE);
    }

    #[test]
    fn mesh_brush_honors_isolevel_sdf_scale_and_rotation() {
        let sdf_channel = ChannelId::Sdf.index();
        let octahedron = baked_octahedron();
        // A positive isolevel grows the shape by that distance.
        let mut buffer = sdf_buffer(40, ChannelDepth::Bit32, SDF_FAR_OUTSIDE);
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&mesh_state(), &mut access)
            .do_mesh(octahedron.clone(), placed(Vector3f::splat(20.0)), 1.5)
            .expect("mesh brush applies");
        let center = access.buffer.get_voxel_f(20, 20, 20, sdf_channel);
        assert!(
            approximate(center, -2.0 / 3.0f32.sqrt() - 1.5, 0.05),
            "center {center}"
        );
        // `(1, 1, 1)` is air without the isolevel and solid with it.
        assert!(access.buffer.get_voxel_f(21, 21, 21, sdf_channel) < -0.8);

        // `stamp_sdf` scales the gradient for one operation.
        let mut buffer = sdf_buffer(40, ChannelDepth::Bit32, SDF_FAR_OUTSIDE);
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&mesh_state(), &mut access)
            .stamp_sdf(octahedron, placed(Vector3f::splat(20.0)), 0.0, 3.0)
            .expect("stamp applies");
        let center = access.buffer.get_voxel_f(20, 20, 20, sdf_channel);
        assert!(
            approximate(center, -6.0 / 3.0f32.sqrt(), 0.15),
            "stamped center {center}"
        );
    }

    #[test]
    fn mesh_brush_rejects_unusable_requests() {
        let octahedron = baked_octahedron();
        let sdf_channel = ChannelId::Sdf.index();
        let mut buffer = sdf_buffer(40, ChannelDepth::Bit32, SDF_FAR_OUTSIDE);
        let mut access = BufferToolAccess::new(&mut buffer);

        // Only the SDF channel takes a mesh.
        let blocky = VoxelToolState {
            channel: ChannelId::Type as u8,
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        assert_eq!(
            VoxelToolOps::new(&blocky, &mut access).do_mesh(
                octahedron.clone(),
                placed(Vector3f::splat(20.0)),
                0.0
            ),
            Err(ToolInputError::RequiresSdfChannel)
        );
        assert_eq!(
            VoxelToolOps::new(&mesh_state(), &mut access).do_mesh(
                octahedron.clone(),
                placed(Vector3f::splat(f32::NAN)),
                0.0
            ),
            Err(ToolInputError::NonFiniteInput)
        );
        assert_eq!(
            VoxelToolOps::new(&mesh_state(), &mut access).do_mesh(
                octahedron.clone(),
                placed(Vector3f::splat(20.0)),
                f32::INFINITY
            ),
            Err(ToolInputError::NonFiniteInput)
        );
        // A flat basis cannot place a volume.
        let flat = Transform3f::new(
            crate::math::Basis3f::from_axes(
                Vector3f::new(1.0, 0.0, 0.0),
                Vector3f::new(0.0, 1.0, 0.0),
                Vector3f::zero(),
            ),
            Vector3f::splat(20.0),
        );
        assert_eq!(
            VoxelToolOps::new(&mesh_state(), &mut access).do_mesh(octahedron.clone(), flat, 0.0),
            Err(ToolInputError::InvalidTransform)
        );
        // A giant placement is refused before any voxel is visited.
        let giant = Transform3f::new(
            crate::math::Basis3f::from_axes(
                Vector3f::new(1.0e9, 0.0, 0.0),
                Vector3f::new(0.0, 1.0e9, 0.0),
                Vector3f::new(0.0, 0.0, 1.0e9),
            ),
            Vector3f::zero(),
        );
        assert_eq!(
            VoxelToolOps::new(&mesh_state(), &mut access).do_mesh(octahedron, giant, 0.0),
            Err(ToolInputError::BrushTooLarge)
        );
        // Nothing above wrote.
        assert_eq!(
            access.buffer.get_voxel_f(20, 20, 20, sdf_channel),
            SDF_FAR_OUTSIDE
        );
    }

    #[test]
    fn blocky_sphere_writes_value_and_eraser_value() {
        let channel = ChannelId::Type.index();
        let mut buffer = blocky_buffer(32);
        buffer.fill_area(9, Vector3i::zero(), Vector3i::splat(32), channel);
        assert_eq!(buffer.get_voxel(0, 0, 0, channel), 9);

        let state = VoxelToolState {
            value: 5,
            eraser_value: 2,
            mode: ToolMode::Set,
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .do_sphere(Vector3f::splat(16.0), 4.0)
            .unwrap();
        assert_eq!(access.buffer.get_voxel(16, 16, 16, channel), 5);
        assert_eq!(access.buffer.get_voxel(0, 0, 0, channel), 9);

        let state = VoxelToolState {
            mode: ToolMode::Remove,
            ..state
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .do_sphere(Vector3f::splat(16.0), 2.0)
            .unwrap();
        assert_eq!(access.buffer.get_voxel(16, 16, 16, channel), 2);
        assert_eq!(access.buffer.get_voxel(19, 16, 16, channel), 5);
    }

    #[test]
    fn out_of_bounds_sphere_is_clipped_to_the_buffer() {
        let sdf = ChannelId::Sdf.index();
        let strict = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            ..VoxelToolState::default()
        };
        let mut buffer = sdf_buffer(16, ChannelDepth::Bit16, SDF_FAR_OUTSIDE);
        // The brush is clipped to the buffer first, so a sphere hanging over
        // the edge edits the part that fits and leaves the rest untouched.
        let lenient = VoxelToolState {
            allow_out_of_bounds: true,
            ..strict
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&lenient, &mut access)
            .do_sphere(Vector3f::new(1.0, 8.0, 8.0), 4.0)
            .unwrap();
        assert!(access.buffer.get_voxel_f(1, 8, 8, sdf) < 0.0);
        assert!(approximate(
            access.buffer.get_voxel_f(7, 8, 8, sdf),
            SDF_FAR_OUTSIDE,
            0.1
        ));

        // Single-voxel writes keep the strict check on the requested position.
        let mut access = BufferToolAccess::new(&mut buffer);
        assert_eq!(
            VoxelToolOps::new(&strict, &mut access).do_point(Vector3i::new(1, 8, 8)),
            Ok(())
        );
    }

    #[test]
    fn box_brush_covers_inclusive_bounds() {
        let channel = ChannelId::Type.index();
        let mut buffer = blocky_buffer(16);
        let state = VoxelToolState {
            value: 3,
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        let mut ops = VoxelToolOps::new(&state, &mut access);
        ops.do_box(Vector3i::new(6, 6, 6), Vector3i::new(2, 2, 2))
            .unwrap();
        assert_eq!(access.buffer.get_voxel(2, 2, 2, channel), 3);
        assert_eq!(access.buffer.get_voxel(6, 6, 6, channel), 3);
        assert_eq!(access.buffer.get_voxel(1, 4, 4, channel), 0);
        assert_eq!(access.buffer.get_voxel(7, 4, 4, channel), 0);
    }

    #[test]
    fn do_point_and_set_voxel_honor_editable_area() {
        let channel = ChannelId::Type.index();
        let mut buffer = blocky_buffer(8);
        let state = VoxelToolState {
            value: 4,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        let mut ops = VoxelToolOps::new(&state, &mut access);
        ops.do_point(Vector3i::new(1, 1, 1)).unwrap();
        assert_eq!(ops.get_voxel(Vector3i::new(1, 1, 1)), 4);
        assert_eq!(
            ops.do_point(Vector3i::new(8, 1, 1)),
            Err(ToolInputError::AreaNotEditable)
        );
        assert_eq!(
            ops.set_voxel(Vector3i::new(-1, 0, 0), 7),
            Err(ToolInputError::AreaNotEditable)
        );
        ops.set_voxel(Vector3i::new(2, 2, 2), 7).unwrap();
        assert_eq!(ops.get_voxel(Vector3i::new(2, 2, 2)), 7);
        assert_eq!(ops.get_voxel(Vector3i::new(99, 0, 0)), 0);
        assert_eq!(access.buffer.get_voxel(1, 1, 1, channel), 4);
    }

    #[test]
    fn do_point_on_sdf_channel_writes_far_values() {
        let sdf = ChannelId::Sdf.index();
        let mut buffer = sdf_buffer(8, ChannelDepth::Bit32, SDF_FAR_OUTSIDE);
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .do_point(Vector3i::new(2, 2, 2))
            .unwrap();
        assert_eq!(access.buffer.get_voxel_f(2, 2, 2, sdf), SDF_FAR_INSIDE);
    }

    #[test]
    fn sdf_stamp_erase_only_affects_sdf_channel() {
        let sdf = ChannelId::Sdf.index();
        let mut buffer = sdf_buffer(16, ChannelDepth::Bit16, SDF_FAR_INSIDE);
        let mut stamp = sdf_buffer(4, ChannelDepth::Bit16, -1.0);
        let state = VoxelToolState::default();
        let mut access = BufferToolAccess::new(&mut buffer);
        assert_eq!(
            VoxelToolOps::new(&state, &mut access).sdf_stamp_erase(&stamp, Vector3i::zero()),
            Err(ToolInputError::RequiresSdfChannel)
        );
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            ..state
        };
        stamp.set_voxel_f(1.0, 0, 0, 0, sdf);
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .sdf_stamp_erase(&stamp, Vector3i::new(4, 4, 4))
            .unwrap();
        assert!(approximate(
            access.buffer.get_voxel_f(4, 4, 4, sdf),
            SDF_FAR_INSIDE,
            0.1
        ));
        assert!(approximate(
            access.buffer.get_voxel_f(5, 4, 4, sdf),
            SDF_FAR_OUTSIDE,
            0.1
        ));
        assert!(approximate(
            access.buffer.get_voxel_f(9, 4, 4, sdf),
            SDF_FAR_INSIDE,
            0.1
        ));
    }

    #[test]
    fn do_path_connects_points_with_round_cones() {
        let sdf = ChannelId::Sdf.index();
        let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, SDF_FAR_OUTSIDE);
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        let mut ops = VoxelToolOps::new(&state, &mut access);
        assert_eq!(
            ops.do_path(&[Vector3f::splat(8.0)], &[2.0]),
            Err(ToolInputError::TooFewPathPoints)
        );
        assert_eq!(
            ops.do_path(&[Vector3f::splat(8.0), Vector3f::splat(24.0)], &[2.0]),
            Err(ToolInputError::MismatchedPathLengths)
        );
        ops.do_path(
            &[
                Vector3f::splat(8.0),
                conv::vec3i_to_vec3f(Vector3i::splat(24)),
            ],
            &[2.0, 2.0],
        )
        .unwrap();
        // Along the segment every point is inside the capsule.
        for step in 0..=16 {
            let t = step as f32 / 16.0;
            let probe = Vector3f::new(8.0 + 16.0 * t, 8.0 + 16.0 * t, 8.0 + 16.0 * t);
            let pos = conv::floor_to_int(probe);
            let value = access.buffer.get_voxel_f(pos.x, pos.y, pos.z, sdf);
            assert!(value < 1.0, "step {step} value {value}");
        }
        assert!(approximate(
            access.buffer.get_voxel_f(0, 0, 0, sdf),
            SDF_FAR_OUTSIDE,
            0.1
        ));
    }

    #[test]
    fn hemisphere_keeps_the_flat_side_empty() {
        let sdf = ChannelId::Sdf.index();
        let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, SDF_FAR_OUTSIDE);
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .do_hemisphere(
                Vector3f::splat(16.0),
                6.0,
                Vector3f::new(0.0, 1.0, 0.0),
                1.0,
            )
            .unwrap();
        // Below the flat plane the sphere is kept...
        assert!(access.buffer.get_voxel_f(16, 12, 16, sdf) < 0.0);
        // ...and above it the hemisphere is cut away.
        assert!(access.buffer.get_voxel_f(16, 20, 16, sdf) > 0.0);
    }

    #[test]
    fn interpolated_read_samples_trilinearly() {
        let sdf = ChannelId::Sdf.index();
        let mut buffer = sdf_buffer(8, ChannelDepth::Bit32, 0.0);
        for x in 0..8 {
            for y in 0..8 {
                for z in 0..8 {
                    buffer.set_voxel_f(x as f32, x, y, z, sdf);
                }
            }
        }
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        let mut ops = VoxelToolOps::new(&state, &mut access);
        assert_eq!(ops.get_voxel_f(Vector3i::new(3, 2, 2)), 3.0);
        assert_eq!(
            ops.get_voxel_f_interpolated(Vector3f::new(2.5, 2.0, 2.0)),
            2.5
        );
    }

    #[test]
    fn copy_and_paste_round_trip_through_the_tool() {
        let channel = ChannelId::Type.index();
        let mut source = blocky_buffer(8);
        for x in 0..8 {
            for y in 0..8 {
                for z in 0..8 {
                    source.set_voxel(u64::from((x + y + z) as u16), x, y, z, channel);
                }
            }
        }
        let state = VoxelToolState::default();
        let mut copied = VoxelBuffer::with_size(Vector3i::splat(4));
        {
            let mut access = BufferToolAccess::new(&mut source);
            VoxelToolOps::new(&state, &mut access).copy(
                Vector3i::new(2, 3, 4),
                &mut copied,
                1 << channel,
                false,
            );
        }
        assert_eq!(copied.channel_depth(channel), ChannelDepth::Bit16);
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    assert_eq!(
                        copied.get_voxel(x, y, z, channel),
                        u64::from((x + 2 + y + 3 + z + 4) as u16)
                    );
                }
            }
        }

        // Copying past the end of the source fills the remainder with defaults.
        let mut edge = VoxelBuffer::with_size(Vector3i::splat(4));
        {
            let mut access = BufferToolAccess::new(&mut source);
            VoxelToolOps::new(&state, &mut access).copy(
                Vector3i::new(6, 6, 6),
                &mut edge,
                1 << channel,
                false,
            );
        }

        // Voxel values come along only when asked for. Where the source has
        // none, the destination loses its own.
        source.set_voxel_metadata(Vector3i::new(6, 6, 6), MetadataValue::Int(4));
        let mut with_values = VoxelBuffer::with_size(Vector3i::splat(4));
        let mut without_values = VoxelBuffer::with_size(Vector3i::splat(4));
        with_values.set_voxel_metadata(Vector3i::new(1, 1, 1), MetadataValue::Int(1));
        without_values.set_voxel_metadata(Vector3i::new(1, 1, 1), MetadataValue::Int(1));
        {
            let mut access = BufferToolAccess::new(&mut source);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.copy(Vector3i::new(6, 6, 6), &mut with_values, 1 << channel, true);
            ops.copy(
                Vector3i::new(6, 6, 6),
                &mut without_values,
                1 << channel,
                false,
            );
        }
        assert_eq!(
            with_values.voxel_metadata(Vector3i::zero()),
            Some(&MetadataValue::Int(4))
        );
        assert_eq!(with_values.voxel_metadata(Vector3i::new(1, 1, 1)), None);
        assert_eq!(without_values.voxel_metadata(Vector3i::zero()), None);
        assert_eq!(
            without_values.voxel_metadata(Vector3i::new(1, 1, 1)),
            Some(&MetadataValue::Int(1))
        );

        // Pasting replaces the values of the pasted area with the source's.
        let mut values = VoxelBuffer::with_size(Vector3i::splat(4));
        values.set_voxel_metadata(Vector3i::new(2, 2, 2), MetadataValue::Int(6));
        {
            let mut access = BufferToolAccess::new(&mut values);
            VoxelToolOps::new(&state, &mut access).paste(Vector3i::splat(1), &copied, 0);
        }
        assert_eq!(values.voxel_metadata(Vector3i::new(2, 2, 2)), None);
        copied.set_voxel_metadata(Vector3i::new(1, 1, 1), MetadataValue::Int(7));
        {
            let mut access = BufferToolAccess::new(&mut values);
            VoxelToolOps::new(&state, &mut access).paste(Vector3i::splat(1), &copied, 0);
        }
        assert_eq!(
            values.voxel_metadata(Vector3i::new(2, 2, 2)),
            Some(&MetadataValue::Int(7))
        );
        assert_eq!(edge.get_voxel(0, 0, 0, channel), 18);
        assert_eq!(edge.get_voxel(1, 1, 1, channel), 21);
        assert_eq!(edge.get_voxel(2, 2, 2, channel), 0);

        // A zero mask pastes the edited channel only.
        let mut target = blocky_buffer(8);
        {
            let mut access = BufferToolAccess::new(&mut target);
            VoxelToolOps::new(&state, &mut access).paste(Vector3i::splat(1), &copied, 0);
        }
        assert_eq!(
            target.get_voxel(1, 1, 1, channel),
            copied.get_voxel(0, 0, 0, channel)
        );
        assert_eq!(target.get_voxel(0, 0, 0, channel), 0);
        assert_eq!(target.get_voxel(5, 5, 5, channel), 0);
    }

    #[test]
    fn masked_paste_respects_source_mask_and_destination_writable_list() {
        let channel = ChannelId::Type.index();
        let mut source = blocky_buffer(4);
        let mut target = blocky_buffer(4);
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    let mask_value = if x < 2 { 0 } else { 1 };
                    let payload = if x < 2 { 10 } else { 20 };
                    source.set_voxel(mask_value, x, y, z, channel);
                    source.set_voxel(payload, x, y, z, ChannelId::Data5.index());
                    target.set_voxel(u64::from((x % 2) as u16), x, y, z, channel);
                }
            }
        }
        let state = VoxelToolState::default();
        let data = ChannelId::Data5.index();
        {
            let mut access = BufferToolAccess::new(&mut target);
            VoxelToolOps::new(&state, &mut access)
                .paste_masked(Vector3i::zero(), &source, 1 << data, channel as u8, 1)
                .unwrap();
        }
        // Where the source mask equals 1 (x >= 2) the destination is kept.
        assert_eq!(target.get_voxel(0, 0, 0, data), 10);
        assert_eq!(target.get_voxel(2, 0, 0, data), 0);

        let mut target = blocky_buffer(4);
        target.fill_area(7, Vector3i::zero(), Vector3i::splat(4), channel);
        {
            let mut access = BufferToolAccess::new(&mut target);
            VoxelToolOps::new(&state, &mut access)
                .paste_masked_writable_list(
                    Vector3i::zero(),
                    &source,
                    1 << data,
                    channel as u8,
                    1,
                    channel as u8,
                    &[7],
                )
                .unwrap();
        }
        assert_eq!(target.get_voxel(0, 0, 0, data), 10);
        assert_eq!(target.get_voxel(2, 0, 0, data), 0);

        let mut access = BufferToolAccess::new(&mut target);
        let mut ops = VoxelToolOps::new(&state, &mut access);
        assert_eq!(
            ops.paste_masked(Vector3i::zero(), &source, 1, MAX_CHANNELS as u8, 0),
            Err(ToolInputError::InvalidMaskChannel)
        );
        assert_eq!(
            ops.paste_masked_writable_list(Vector3i::zero(), &source, 1, 0, 0, 0, &[-1]),
            Err(ToolInputError::InvalidWritableValue)
        );
    }

    /// Straightforward `k^3` averaging used to validate the separable blur.
    fn naive_blur(
        src: &VoxelBuffer,
        radius: i32,
        sphere_pos: Vector3f,
        sphere_radius: f32,
    ) -> VoxelBuffer {
        let sdf = ChannelId::Sdf.index();
        let size = src.size() - Vector3i::splat(radius * 2);
        let mut dst = VoxelBuffer::with_size(size);
        dst.set_channel_depth(sdf, src.channel_depth(sdf));
        let box_size = radius * 2 + 1;
        let sphere_radius_s = sphere_radius * sphere_radius;
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    let src_sd = src.get_voxel_f(x + radius, y + radius, z + radius, sdf);
                    let offset = Vector3f::new(
                        x as f32 - sphere_pos.x,
                        y as f32 - sphere_pos.y,
                        z as f32 - sphere_pos.z,
                    );
                    let ds = v3::length_squared(offset);
                    if ds > sphere_radius_s {
                        dst.set_voxel_f(src_sd, x, y, z, sdf);
                        continue;
                    }
                    let mut sum = 0.0;
                    for bz in 0..box_size {
                        for by in 0..box_size {
                            for bx in 0..box_size {
                                sum += src.get_voxel_f(x + bx, y + by, z + bz, sdf);
                            }
                        }
                    }
                    let average = sum / (box_size * box_size * box_size) as f32;
                    let factor = funcs::clamp(1.0 - ds / sphere_radius_s, 0.0, 1.0);
                    dst.set_voxel_f(funcs::lerp_f32(src_sd, average, factor), x, y, z, sdf);
                }
            }
        }
        dst
    }

    fn wavy_sdf_buffer(size: i32) -> VoxelBuffer {
        let sdf = ChannelId::Sdf.index();
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(size));
        buffer.set_channel_depth(sdf, ChannelDepth::Bit32);
        for z in 0..size {
            for y in 0..size {
                for x in 0..size {
                    let value = funcs::sin_f32(x as f32 * 0.9)
                        + funcs::cos_f32(y as f32 * 1.3)
                        + funcs::sin_f32(z as f32 * 0.7 + 1.0)
                        + ((x * 7 + y * 3 + z * 5) % 5) as f32;
                    buffer.set_voxel_f(value, x, y, z, sdf);
                }
            }
        }
        buffer
    }

    #[test]
    fn box_blur_matches_naive_box_average() {
        let src = wavy_sdf_buffer(12);
        let sphere_pos = Vector3f::new(4.0, 4.5, 3.0);
        let sphere_radius = 5.0;
        let mut dst = VoxelBuffer::new(Allocator::Default);
        box_blur(&src, &mut dst, 2, sphere_pos, sphere_radius).unwrap();
        let expected = naive_blur(&src, 2, sphere_pos, sphere_radius);
        assert_eq!(dst.size(), expected.size());
        let sdf = ChannelId::Sdf.index();
        for z in 0..dst.size().z {
            for y in 0..dst.size().y {
                for x in 0..dst.size().x {
                    let actual = dst.get_voxel_f(x, y, z, sdf);
                    let wanted = expected.get_voxel_f(x, y, z, sdf);
                    assert!(
                        approximate(actual, wanted, 0.005),
                        "({x},{y},{z}): {actual} vs {wanted}"
                    );
                }
            }
        }
    }

    #[test]
    fn box_blur_rejects_invalid_geometry() {
        let src = wavy_sdf_buffer(6);
        let mut dst = VoxelBuffer::new(Allocator::Default);
        assert_eq!(
            box_blur(&src, &mut dst, 0, Vector3f::zero(), 2.0),
            Err(ToolInputError::InvalidBlurRadius)
        );
        assert_eq!(
            box_blur(&src, &mut dst, 4, Vector3f::zero(), 2.0),
            Err(ToolInputError::AreaSmallerThanBlurRadius)
        );
        // A source exactly two radii wide leaves an empty destination, which
        // upstream accepts.
        let src = wavy_sdf_buffer(8);
        box_blur(&src, &mut dst, 4, Vector3f::zero(), 2.0).unwrap();
        assert_eq!(dst.size(), Vector3i::zero());
    }

    #[test]
    fn smooth_sphere_blends_the_average_inside_the_brush() {
        let sdf = ChannelId::Sdf.index();
        let center = Vector3f::splat(16.0);
        let mut buffer = wavy_sdf_buffer(32);
        let original = buffer.copy_to_owned();
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .smooth_sphere(center, 5.0, 2)
            .unwrap();

        let voxel_box_min = 11;
        let mut padded = VoxelBuffer::with_size(Vector3i::splat(14));
        padded.set_channel_depth(sdf, ChannelDepth::Bit32);
        for z in 0..14 {
            for y in 0..14 {
                for x in 0..14 {
                    let value = original.get_voxel_f(x + 9, y + 9, z + 9, sdf);
                    padded.set_voxel_f(value, x, y, z, sdf);
                }
            }
        }
        let blurred = naive_blur(
            &padded,
            2,
            center - Vector3f::splat(voxel_box_min as f32),
            5.0,
        );
        for z in 0..10 {
            for y in 0..10 {
                for x in 0..10 {
                    let actual = buffer.get_voxel_f(
                        x + voxel_box_min,
                        y + voxel_box_min,
                        z + voxel_box_min,
                        sdf,
                    );
                    let wanted = blurred.get_voxel_f(x, y, z, sdf);
                    assert!(
                        approximate(actual, wanted, 0.01),
                        "({x},{y},{z}): {actual} vs {wanted}"
                    );
                }
            }
        }
        // Outside the edited box nothing changes.
        assert_eq!(
            buffer.get_voxel_f(0, 0, 0, sdf),
            original.get_voxel_f(0, 0, 0, sdf)
        );
        assert_eq!(
            buffer.get_voxel_f(31, 16, 16, sdf),
            original.get_voxel_f(31, 16, 16, sdf)
        );

        let state = VoxelToolState::default();
        let mut access = BufferToolAccess::new(&mut buffer);
        let mut ops = VoxelToolOps::new(&state, &mut access);
        assert_eq!(
            ops.smooth_sphere(center, 5.0, 0),
            Err(ToolInputError::InvalidBlurRadius)
        );
        assert_eq!(
            ops.smooth_sphere(center, 5.0, 2),
            Err(ToolInputError::RequiresSdfChannel)
        );
    }

    #[test]
    fn smooth_sphere_needs_the_padded_area_editable() {
        let mut buffer = sdf_buffer(16, ChannelDepth::Bit32, 0.0);
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        assert_eq!(
            VoxelToolOps::new(&state, &mut access)
                .smooth_sphere(Vector3f::splat(2.0), 1.5, 2)
                .unwrap_err(),
            ToolInputError::AreaNotEditable
        );
    }

    #[test]
    fn grow_sphere_shifts_the_sdf_towards_or_away_from_the_surface() {
        let sdf = ChannelId::Sdf.index();
        // A planar surface at y = 8: negative below, positive above.
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(24));
        buffer.set_channel_depth(sdf, ChannelDepth::Bit32);
        for z in 0..24 {
            for y in 0..24 {
                for x in 0..24 {
                    buffer.set_voxel_f((y - 8) as f32, x, y, z, sdf);
                }
            }
        }
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            ..VoxelToolState::default()
        };
        let center = Vector3f::splat(12.0);
        {
            let mut access = BufferToolAccess::new(&mut buffer);
            VoxelToolOps::new(&state, &mut access)
                .grow_sphere(center, 4.0, 1.0)
                .unwrap();
        }
        // Growing subtracts from the SDF inside the brush only.
        assert!(buffer.get_voxel_f(12, 12, 12, sdf) < 4.0);
        assert!(buffer.get_voxel_f(12, 14, 12, sdf) < 6.0);
        assert_eq!(buffer.get_voxel_f(0, 0, 0, sdf), -8.0);
        assert_eq!(buffer.get_voxel_f(0, 20, 0, sdf), 12.0);

        let remove = VoxelToolState {
            mode: ToolMode::Remove,
            ..state
        };
        {
            let mut access = BufferToolAccess::new(&mut buffer);
            VoxelToolOps::new(&remove, &mut access)
                .grow_sphere(center, 4.0, 1.0)
                .unwrap();
        }
        // Shrinking then growing by the same amount restores the plane.
        assert!(approximate(buffer.get_voxel_f(12, 12, 12, sdf), 4.0, 1e-3));
        assert!(approximate(buffer.get_voxel_f(12, 14, 12, sdf), 6.0, 1e-3));

        let mut access = BufferToolAccess::new(&mut buffer);
        assert_eq!(
            VoxelToolOps::new(&state, &mut access).grow_sphere(center, 0.0, 1.0),
            Err(ToolInputError::InvalidSphereRadius)
        );
    }

    #[test]
    fn texture_paint_blends_material_inside_the_shape() {
        let indices = ChannelId::Indices.index();
        let weights = ChannelId::Weights.index();
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(32));
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            mode: ToolMode::TexturePaint,
            texture: TextureParams {
                opacity: 1.0,
                sharpness: 4.0,
                index: 3,
            },
            allow_out_of_bounds: true,
            ..VoxelToolState::default()
        };
        let mut access = BufferToolAccess::new(&mut buffer);
        VoxelToolOps::new(&state, &mut access)
            .do_sphere(Vector3f::splat(16.0), 4.0)
            .unwrap();

        let center_indices = mixel4::decode_indices_from_packed_u16(
            access.buffer.get_voxel(16, 16, 16, indices) as u16,
        );
        let center_weights = mixel4::decode_weights_from_packed_u16(
            access.buffer.get_voxel(16, 16, 16, weights) as u16,
        );
        let slot = center_indices.iter().position(|index| *index == 3).unwrap();
        assert_eq!(center_weights[slot], 240);

        // One voxel inside the surface the brush already reaches full weight.
        let near_weights = mixel4::decode_weights_from_packed_u16(
            access.buffer.get_voxel(19, 16, 16, weights) as u16,
        );
        assert_eq!(near_weights, [0, 0, 0, 240]);
        // On the surface itself (distance == radius) nothing is painted.
        assert_eq!(
            access.buffer.get_voxel(20, 16, 16, weights),
            crate::storage::voxel_buffer::MIXEL4_DEFAULT_WEIGHTS
        );

        // Outside the shape the defaults are untouched.
        assert_eq!(
            access.buffer.get_voxel(0, 0, 0, indices),
            crate::storage::voxel_buffer::MIXEL4_DEFAULT_INDICES
        );
        assert_eq!(
            access.buffer.get_voxel(0, 0, 0, weights),
            crate::storage::voxel_buffer::MIXEL4_DEFAULT_WEIGHTS
        );
    }

    #[test]
    fn encoding_helpers_match_packed_layouts() {
        let color = Color::new(1.0, 0.5, 0.0, 1.0);
        assert_eq!(color_to_u16(color), 0xf70f);
        assert_eq!(color_to_u32(color), 0xff7f00ff);
        assert_eq!(color_to_u16_weights(color), 0xf07f);
        assert_eq!(color_to_u16_weights(Color::TRANSPARENT), 0);

        assert_eq!(vec4i_to_u16_indices(Vector4i::new(0, 1, 2, 3)), 0x3210);
        // Negative components wrap like the C++ integer conversion.
        assert_eq!(vec4i_to_u16_indices(Vector4i::new(-1, 0, 0, 0)), 0x000f);
        assert_eq!(u16_indices_to_vec4i(0x3210), Vector4i::new(0, 1, 2, 3));
        assert_eq!(
            u16_indices_to_vec4i(vec4i_to_u16_indices(Vector4i::new(4, 5, 6, 7))),
            Vector4i::new(4, 5, 6, 7)
        );

        let decoded = u16_weights_to_color(0x000f);
        assert!(approximate(decoded.r, 240.0 / 255.0, 1e-6));
        assert_eq!(decoded.g, 0.0);

        let normalized = normalize_color(Color::new(0.25, 0.25, 0.25, 0.25));
        assert_eq!(normalized, Color::new(0.25, 0.25, 0.25, 0.25));
        assert_eq!(
            normalize_color(Color::new(1.0, 1.0, 0.0, 0.0)),
            Color::new(0.5, 0.5, 0.0, 0.0)
        );
        assert_eq!(normalize_color(Color::TRANSPARENT), Color::TRANSPARENT);
    }

    #[test]
    fn metadata_round_trips_and_follows_paste() {
        let kind = ChannelId::Type.index();
        let mut buffer = blocky_buffer(8);
        let state = VoxelToolState::default().with_allow_out_of_bounds(true);
        {
            let mut access = BufferToolAccess::new(&mut buffer);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            assert_eq!(ops.get_voxel_metadata(Vector3i::new(1, 1, 1)), None);
            ops.set_voxel_metadata(Vector3i::new(1, 1, 1), Some(MetadataValue::Int(77)))
                .unwrap();
            ops.set_voxel_metadata(Vector3i::new(2, 2, 2), Some(MetadataValue::Int(8)))
                .unwrap();
            assert_eq!(
                ops.get_voxel_metadata(Vector3i::new(1, 1, 1)),
                Some(MetadataValue::Int(77))
            );
            // Outside the buffer nothing can be attached.
            assert_eq!(
                ops.set_voxel_metadata(Vector3i::new(8, 0, 0), Some(MetadataValue::Int(1))),
                Err(ToolInputError::AreaNotEditable)
            );
            // Removing, then pasting over, drops metadata.
            ops.set_voxel_metadata(Vector3i::new(2, 2, 2), None)
                .unwrap();
            assert_eq!(ops.get_voxel_metadata(Vector3i::new(2, 2, 2)), None);
        }
        // Pasting an empty source clears the destination's metadata.
        let mut src = blocky_buffer(2);
        src.fill_area(5, Vector3i::zero(), Vector3i::splat(2), kind);
        let mut access = BufferToolAccess::new(&mut buffer);
        let mut ops = VoxelToolOps::new(&state, &mut access);
        ops.paste(Vector3i::new(1, 1, 1), &src, 0);
        assert_eq!(ops.get_voxel_metadata(Vector3i::new(1, 1, 1)), None);
        // Source metadata lands with a pasted buffer.
        src.set_voxel_metadata(Vector3i::new(1, 1, 1), MetadataValue::Int(9));
        ops.paste(Vector3i::new(3, 3, 3), &src, 0);
        assert_eq!(
            ops.get_voxel_metadata(Vector3i::new(4, 4, 4)),
            Some(MetadataValue::Int(9))
        );
    }

    #[test]
    fn sdf_raycast_finds_the_surface_of_a_plane() {
        // Planar surface at y = 8: solid below, air above.
        let sdf = ChannelId::Sdf.index();
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(32));
        buffer.set_channel_depth(sdf, ChannelDepth::Bit32);
        for y in 0..32 {
            for z in 0..32 {
                for x in 0..32 {
                    buffer.set_voxel_f((y - 8) as f32, x, y, z, sdf);
                }
            }
        }
        let down = Vector3f::new(0.0, -1.0, 0.0);
        let from = Vector3f::new(4.25, 20.0, 9.25);

        let mut access = BufferToolAccess::new(&mut buffer);
        let hit = raycast_sdf(&mut access, from, down, 100.0, 0, false).unwrap();
        assert_eq!(hit.position, Vector3i::new(4, 7, 9));
        assert_eq!(hit.previous_position, Vector3i::new(4, 8, 9));
        assert_eq!(hit.normal, Vector3f::zero());
        // The DDA is offset half a unit ahead, so it reports the entry of
        // the voxel half a unit below the surface.
        assert!(
            (hit.distance - 12.5).abs() < 1e-4,
            "distance {}",
            hit.distance
        );

        // Bisection moves the hit onto the interpolated zero crossing.
        let mut access = BufferToolAccess::new(&mut buffer);
        let refined = raycast_sdf(&mut access, from, down, 100.0, 8, true).unwrap();
        assert!(
            (refined.distance - 12.0).abs() < 0.01,
            "distance {}",
            refined.distance
        );
        let normal = refined.normal;
        assert!(
            (normal.y - 1.0).abs() < 1e-3 && normal.x.abs() < 1e-3,
            "normal {normal:?}"
        );

        // No hit when the ray stays in the air, and unreadable voxels are air.
        let mut access = BufferToolAccess::new(&mut buffer);
        assert!(raycast_sdf(
            &mut access,
            from,
            Vector3f::new(0.0, 1.0, 0.0),
            100.0,
            8,
            true
        )
        .is_none());
        assert!(raycast_sdf(
            &mut access,
            Vector3f::new(200.0, 20.0, 9.25),
            down,
            100.0,
            8,
            true
        )
        .is_none());
    }

    /// One cube model in a library: `box` in voxel units, matching `mask`.
    fn blocky_library(
        box_min: Vector3f,
        box_max: Vector3f,
        mask: u32,
    ) -> crate::meshers::blocky::BakedLibrary {
        let mut library = crate::meshers::blocky::BakedLibrary::default();
        let mut model = crate::meshers::blocky::make_cube_model(
            Color::WHITE,
            &[(0, 0); 6],
            (1, 1),
            (box_max.y - box_min.y).clamp(0.01, 1.0),
        );
        model.box_collision_mask = mask;
        model.box_collision_aabbs = vec![crate::meshers::blocky::Aabb::new(box_min, box_max)];
        library.models = vec![crate::meshers::blocky::BakedModel::default(), model];
        library
    }

    /// A 32³ buffer whose voxels of type `1` fill `solid`.
    fn blocky_ground(solid: Box3i) -> VoxelBuffer {
        let channel = ChannelId::Type.index();
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(32));
        buffer.set_channel_depth(channel, ChannelDepth::Bit16);
        buffer.clear_channel_f(channel, 0.0);
        for z in solid.position.z..solid.position.z + solid.size.z {
            for y in solid.position.y..solid.position.y + solid.size.y {
                for x in solid.position.x..solid.position.x + solid.size.x {
                    buffer.set_voxel(1, x, y, z, channel);
                }
            }
        }
        buffer
    }

    fn close_vector(a: Vector3f, b: Vector3f) -> bool {
        (a.x - b.x).abs() < 1e-4 && (a.y - b.y).abs() < 1e-4 && (a.z - b.z).abs() < 1e-4
    }

    #[test]
    fn blocky_raycast_hits_the_top_face_of_the_ground() {
        let mut buffer = blocky_ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        let library = blocky_library(Vector3f::zero(), Vector3f::splat(1.0), 1);
        let mut access = BufferToolAccess::new(&mut buffer);
        let hit = raycast_blocky(
            &mut access,
            &library,
            Vector3f::new(4.25, 20.0, 9.25),
            Vector3f::new(0.0, -1.0, 0.0),
            100.0,
            u32::MAX,
        )
        .unwrap();
        assert_eq!(hit.position, Vector3i::new(4, 7, 9));
        assert_eq!(hit.previous_position, Vector3i::new(4, 8, 9));
        // Where the ray meets the cube, not where it enters the voxel.
        assert!(
            (hit.distance - 12.0).abs() < 1e-4,
            "distance {}",
            hit.distance
        );
        assert!(
            close_vector(hit.normal, Vector3f::new(0.0, 1.0, 0.0)),
            "{:?}",
            hit.normal
        );
    }

    #[test]
    fn blocky_raycast_hits_the_side_face_of_a_wall() {
        let mut buffer = blocky_ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        for y in 8..12 {
            for z in 0..32 {
                buffer.set_voxel(1, 5, y, z, ChannelId::Type.index());
            }
        }
        let library = blocky_library(Vector3f::zero(), Vector3f::splat(1.0), 1);
        let mut access = BufferToolAccess::new(&mut buffer);
        let hit = raycast_blocky(
            &mut access,
            &library,
            Vector3f::new(20.5, 9.5, 4.5),
            Vector3f::new(-1.0, 0.0, 0.0),
            100.0,
            u32::MAX,
        )
        .unwrap();
        assert_eq!(hit.position, Vector3i::new(5, 9, 4));
        assert_eq!(hit.previous_position, Vector3i::new(6, 9, 4));
        assert!(
            (hit.distance - 14.5).abs() < 1e-4,
            "distance {}",
            hit.distance
        );
        assert!(
            close_vector(hit.normal, Vector3f::new(1.0, 0.0, 0.0)),
            "{:?}",
            hit.normal
        );
    }

    #[test]
    fn blocky_raycast_follows_shorter_model_boxes() {
        // Half-height cubes on the ground: their top is half a voxel up.
        let mut buffer =
            blocky_ground(Box3i::new(Vector3i::new(0, 8, 0), Vector3i::new(12, 1, 32)));
        let library = blocky_library(Vector3f::zero(), Vector3f::new(1.0, 0.5, 1.0), 1);
        let mut access = BufferToolAccess::new(&mut buffer);
        let hit = raycast_blocky(
            &mut access,
            &library,
            Vector3f::new(4.25, 20.0, 9.25),
            Vector3f::new(0.0, -1.0, 0.0),
            100.0,
            u32::MAX,
        )
        .unwrap();
        assert_eq!(hit.position, Vector3i::new(4, 8, 9));
        assert!(
            (hit.distance - 11.5).abs() < 1e-4,
            "distance {}",
            hit.distance
        );

        // A level ray through the upper half passes over them.
        let mut access = BufferToolAccess::new(&mut buffer);
        assert!(raycast_blocky(
            &mut access,
            &library,
            Vector3f::new(20.5, 8.75, 4.5),
            Vector3f::new(-1.0, 0.0, 0.0),
            100.0,
            u32::MAX,
        )
        .is_none());
        // One through the lower half is stopped at the side of the first.
        let hit = raycast_blocky(
            &mut access,
            &library,
            Vector3f::new(20.5, 8.25, 4.5),
            Vector3f::new(-1.0, 0.0, 0.0),
            100.0,
            u32::MAX,
        )
        .unwrap();
        assert_eq!(hit.position, Vector3i::new(11, 8, 4));
        assert_eq!(hit.previous_position, Vector3i::new(12, 8, 4));
        assert!(
            (hit.distance - 8.5).abs() < 1e-4,
            "distance {}",
            hit.distance
        );
        assert!(
            close_vector(hit.normal, Vector3f::new(1.0, 0.0, 0.0)),
            "{:?}",
            hit.normal
        );
    }

    #[test]
    fn blocky_raycast_honors_the_collision_mask() {
        let mut buffer = blocky_ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        // The model collides with bit 1 only.
        let library = blocky_library(Vector3f::zero(), Vector3f::splat(1.0), 1);
        let from = Vector3f::new(4.25, 20.0, 9.25);
        let down = Vector3f::new(0.0, -1.0, 0.0);
        let mut access = BufferToolAccess::new(&mut buffer);
        assert!(raycast_blocky(&mut access, &library, from, down, 100.0, 0).is_none());
        let mut access = BufferToolAccess::new(&mut buffer);
        assert!(raycast_blocky(&mut access, &library, from, down, 100.0, 2).is_none());
        let mut access = BufferToolAccess::new(&mut buffer);
        assert!(raycast_blocky(&mut access, &library, from, down, 100.0, 3).is_some());
        // Unreadable voxels are air.
        let mut access = BufferToolAccess::new(&mut buffer);
        assert!(raycast_blocky(
            &mut access,
            &library,
            Vector3f::new(200.25, 20.0, 9.25),
            down,
            100.0,
            u32::MAX
        )
        .is_none());
    }

    #[test]
    fn world_raycast_follows_the_terrain_transform() {
        use crate::math::{Basis3f, Transform3f};
        // The terrain sits 100 units up and is twice as large: world distances
        // are twice local ones.
        let mut buffer = blocky_ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        let library = blocky_library(Vector3f::zero(), Vector3f::splat(1.0), 1);
        let to_world = Transform3f::new(
            Basis3f::default().scaled(2.0),
            Vector3f::new(0.0, 100.0, 0.0),
        );
        let origin = Vector3f::new(8.5, 240.0, 18.5);
        let down = Vector3f::new(0.0, -1.0, 0.0);
        let mut access = BufferToolAccess::new(&mut buffer);
        let hit = raycast_world(
            &mut access,
            RaycastTarget::Blocky(&library),
            origin,
            down,
            200.0,
            u32::MAX,
            0,
            true,
            &to_world,
        )
        .unwrap();
        // Local start (4.25, 70, 9.25) and ground top at y = 8: 62 locally.
        assert_eq!(hit.position, Vector3i::new(4, 7, 9));
        assert!(
            (hit.distance - 124.0).abs() < 1e-3,
            "distance {}",
            hit.distance
        );
        assert!(
            close_vector(hit.normal, Vector3f::new(0.0, 1.0, 0.0)),
            "{:?}",
            hit.normal
        );

        // A ray of no length in the terrain's space hits nothing.
        let mut access = BufferToolAccess::new(&mut buffer);
        assert!(raycast_world(
            &mut access,
            RaycastTarget::Blocky(&library),
            origin,
            down,
            0.0,
            u32::MAX,
            0,
            true,
            &to_world
        )
        .is_none());
    }

    #[test]
    fn nonzero_raycast_hits_the_first_voxel_with_a_value() {
        let mut buffer =
            blocky_ground(Box3i::new(Vector3i::new(0, 0, 0), Vector3i::new(9, 32, 32)));
        let channel = ChannelId::Type.index();
        let mut access = BufferToolAccess::new(&mut buffer);
        let hit = raycast_nonzero(
            &mut access,
            Vector3f::new(20.5, 4.5, 4.5),
            Vector3f::new(-1.0, 0.0, 0.0),
            100.0,
            channel,
        )
        .unwrap();
        assert_eq!(hit.position, Vector3i::new(8, 4, 4));
        assert_eq!(hit.previous_position, Vector3i::new(9, 4, 4));
        assert!(
            (hit.distance - 11.5).abs() < 1e-4,
            "distance {}",
            hit.distance
        );
        assert!(
            close_vector(hit.normal, Vector3f::new(-1.0, 0.0, 0.0)),
            "{:?}",
            hit.normal
        );

        // The short way round stops before the solid, and the channel is the
        // caller's choice: the other channels are all empty here.
        let mut access = BufferToolAccess::new(&mut buffer);
        assert!(raycast_nonzero(
            &mut access,
            Vector3f::new(20.5, 4.5, 4.5),
            Vector3f::new(-1.0, 0.0, 0.0),
            10.0,
            channel
        )
        .is_none());
        let sdf = ChannelId::Sdf.index();
        buffer.clear_channel_f(sdf, 0.0);
        let mut access = BufferToolAccess::new(&mut buffer);
        assert!(raycast_nonzero(
            &mut access,
            Vector3f::new(4.5, 20.0, 4.5),
            Vector3f::new(0.0, -1.0, 0.0),
            100.0,
            sdf
        )
        .is_none());
    }

    #[test]
    fn shape_bounds_match_upstream_padding() {
        let sphere = BrushShape::Sphere {
            center: Vector3f::new(10.5, 10.5, 10.5),
            radius: 2.0,
        };
        // floor(8.5) = 8 ..= ceil(12.5) = 13 exclusive, padded by 2.
        assert_eq!(
            sphere.bounds(),
            Box3i::from_min_max(Vector3i::splat(6), Vector3i::splat(15))
        );
        let cone = BrushShape::RoundCone {
            cone: SdfRoundConePrecalc::new(
                Vector3f::zero(),
                Vector3f::new(4.0, 0.0, 0.0),
                1.0,
                1.0,
            ),
            a: Vector3f::zero(),
            b: Vector3f::new(4.0, 0.0, 0.0),
            r1: 1.0,
            r2: 1.0,
        };
        assert_eq!(
            cone.bounds(),
            Box3i::from_min_max(Vector3i::new(-1, -1, -1), Vector3i::new(5, 1, 1))
        );
        assert!(sphere.is_inside(Vector3f::new(10.0, 10.0, 10.0)));
        assert!(!sphere.is_inside(Vector3f::new(13.0, 10.0, 10.0)));
    }

    /// A buffer of every channel the brush writes, with values the brush
    /// changes.
    fn brush_buffer(sdf_fill: f32) -> VoxelBuffer {
        let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, sdf_fill);
        for (channel, depth, value) in [
            (ChannelId::Type, ChannelDepth::Bit16, 5),
            (ChannelId::Indices, ChannelDepth::Bit16, 0x2103),
            (ChannelId::Weights, ChannelDepth::Bit16, 0x4000),
        ] {
            buffer.set_channel_depth(channel.index(), depth);
            buffer.clear_channel(channel.index(), value);
        }
        buffer
    }

    /// `BrushEdit`, handed block by block the way a target that defers edits
    /// does, writes what the immediate brush writes, in every mode.
    #[test]
    fn brush_edit_over_blocks_matches_the_immediate_brush() {
        let center = Vector3f::splat(16.0);
        let radius = 4.0;
        // Adding only shows on empty ground; removing and setting on solid.
        let cases = [
            (ChannelId::Sdf, ToolMode::Add, SDF_FAR_OUTSIDE),
            (ChannelId::Sdf, ToolMode::Remove, SDF_FAR_INSIDE),
            (ChannelId::Sdf, ToolMode::Set, SDF_FAR_INSIDE),
            (ChannelId::Sdf, ToolMode::TexturePaint, SDF_FAR_INSIDE),
            (ChannelId::Type, ToolMode::Add, SDF_FAR_INSIDE),
            (ChannelId::Type, ToolMode::Remove, SDF_FAR_INSIDE),
        ];
        for (channel, mode, fill) in cases {
            let state = VoxelToolState {
                channel: channel as u8,
                mode,
                value: 7,
                eraser_value: 3,
                ..VoxelToolState::default()
            };
            let mut immediate = brush_buffer(fill);
            {
                let mut access = BufferToolAccess::new(&mut immediate);
                VoxelToolOps::new(&state, &mut access)
                    .do_sphere(center, radius)
                    .unwrap();
            }

            let mut deferred = brush_buffer(fill);
            let shape = BrushShape::Sphere { center, radius };
            let area = shape.bounds();
            let edit = BrushEdit {
                shape,
                state: state.clone(),
                area,
            };
            assert_eq!(area, Box3i::new(Vector3i::splat(10), Vector3i::splat(12)));
            let mut any_change = false;
            for z in [8, 16] {
                for y in [8, 16] {
                    for x in [8, 16] {
                        let origin = Vector3i::new(x, y, z);
                        let mut block = VoxelBuffer::with_size(Vector3i::splat(8));
                        for channel in 0..MAX_CHANNELS {
                            block.set_channel_depth(channel, deferred.channel_depth(channel));
                        }
                        for dz in 0..8 {
                            for dy in 0..8 {
                                for dx in 0..8 {
                                    for channel in 0..MAX_CHANNELS {
                                        let value = deferred.get_voxel(
                                            origin.x + dx,
                                            origin.y + dy,
                                            origin.z + dz,
                                            channel,
                                        );
                                        block.set_voxel(value, dx, dy, dz, channel);
                                    }
                                }
                            }
                        }
                        if edit.write(&mut block, origin) {
                            any_change = true;
                        }
                        for dz in 0..8 {
                            for dy in 0..8 {
                                for dx in 0..8 {
                                    for channel in 0..MAX_CHANNELS {
                                        let value = block.get_voxel(dx, dy, dz, channel);
                                        deferred.set_voxel(
                                            value,
                                            origin.x + dx,
                                            origin.y + dy,
                                            origin.z + dz,
                                            channel,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert!(any_change, "{channel:?} {mode:?} changes something");
            for z in 0..32 {
                for y in 0..32 {
                    for x in 0..32 {
                        for channel in 0..MAX_CHANNELS {
                            assert_eq!(
                                immediate.get_voxel(x, y, z, channel),
                                deferred.get_voxel(x, y, z, channel),
                                "{channel:?} {mode:?} at ({x}, {y}, {z})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A target that cannot defer edits gets the brush at once.
    #[test]
    fn sphere_async_on_a_buffer_edits_at_once() {
        let state = VoxelToolState {
            channel: ChannelId::Sdf as u8,
            ..VoxelToolState::default()
        };
        let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, SDF_FAR_OUTSIDE);
        {
            let mut access = BufferToolAccess::new(&mut buffer);
            VoxelToolOps::new(&state, &mut access)
                .do_sphere_async(Vector3f::splat(16.0), 4.0)
                .unwrap();
        }
        let sdf = ChannelId::Sdf.index();
        assert!(buffer.get_voxel_f(16, 16, 16, sdf) < -3.0);
        assert!(
            approximate(buffer.get_voxel_f(0, 0, 0, sdf), SDF_FAR_OUTSIDE, 1.0),
            "the far corner is left alone"
        );
    }

    /// A unit sphere unioned with the SDF the brush reads: an additive
    /// brush, designed for a shape of unit size.
    fn additive_sphere_graph() -> CompiledGraph {
        use crate::generators::graph::{Graph, NodeKind};
        let mut graph = Graph::new();
        let sdf = graph.push(NodeKind::InputSdf);
        let x = graph.push(NodeKind::InputX);
        let y = graph.push(NodeKind::InputY);
        let z = graph.push(NodeKind::InputZ);
        let radius = graph.push(NodeKind::Constant(1.0));
        let port = crate::generators::graph::GraphPort::new;
        let sphere = graph.push(NodeKind::SdfSphere {
            x: Some(port(x)),
            y: Some(port(y)),
            z: Some(port(z)),
            radius: Some(port(radius)),
        });
        let union = graph.push(NodeKind::Min {
            a: Some(port(sdf)),
            b: Some(port(sphere)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(port(union)),
        });
        CompiledGraph::compile(&graph).expect("the brush graph compiles")
    }

    #[test]
    fn sdf_input_feeds_the_graph_and_defaults_to_zero() {
        use crate::generators::graph::{Graph, NodeKind};
        let mut graph = Graph::new();
        let sdf = graph.push(NodeKind::InputSdf);
        graph.push(NodeKind::OutputSdf {
            a: Some(crate::generators::graph::GraphPort::new(sdf)),
        });
        let compiled = CompiledGraph::compile(&graph).unwrap();
        // The node spec round-trips, for the Godot binding and the editor.
        let spec = crate::generators::graph::node_kind_to_spec(&NodeKind::InputSdf);
        assert_eq!(spec.kind, "InputSdf");
        assert!(matches!(
            crate::generators::graph::node_kind_from_spec("InputSdf", -1, -1, -1, -1, 0.0, 0.0),
            Some(NodeKind::InputSdf)
        ));

        let x = [1.0, 2.0, 3.0];
        let z = [0.0, 0.0, 0.0];
        let inputs = GraphInputs {
            x: &x,
            y: 0.0,
            z: &z,
        };
        let mut scratch = CompiledScratch::new();
        let mut outputs = Vec::new();
        compiled.generate_slice_with_sdf_input(
            &inputs,
            &[5.0, 6.0, 7.0],
            3,
            &mut scratch,
            &mut outputs,
        );
        assert_eq!(outputs[0].1, vec![5.0, 6.0, 7.0]);
        // Generating terrain without an input reads zero, as upstream.
        compiled.generate_slice(&inputs, 3, &mut scratch, &mut outputs, false);
        assert_eq!(outputs[0].1, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn graph_brush_adds_a_unit_sphere_placed_by_the_transform() {
        use crate::generators::graph::GraphPort;
        let _ = GraphPort::new;
        let graph = additive_sphere_graph();
        let sdf = ChannelId::Sdf.index();
        let center = Vector3f::splat(16.0);
        // The brush was designed for a shape of size 1; the transform makes
        // it 4 voxels wide, turned or not.
        let run = |rows: [Vector3f; 3]| -> VoxelBuffer {
            let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, SDF_FAR_OUTSIDE);
            let state = VoxelToolState {
                channel: ChannelId::Sdf as u8,
                ..VoxelToolState::default()
            };
            let transform = Transform3f {
                basis: crate::math::Basis3f { rows },
                origin: center,
            };
            {
                let mut access = BufferToolAccess::new(&mut buffer);
                VoxelToolOps::new(&state, &mut access)
                    .do_graph(&graph, transform, Vector3f::splat(2.0))
                    .unwrap();
            }
            buffer
        };
        let scaled = run([
            Vector3f::new(4.0, 0.0, 0.0),
            Vector3f::new(0.0, 4.0, 0.0),
            Vector3f::new(0.0, 0.0, 4.0),
        ]);
        // A unit sphere is 4 voxels wide. Distances come back multiplied by
        // the length of the scale vector, as upstream does: `4 * sqrt(3)`.
        let graph_scale = 4.0 * 3f32.sqrt();
        assert!(
            approximate(scaled.get_voxel_f(16, 16, 16, sdf), -graph_scale, 0.2),
            "center {}",
            scaled.get_voxel_f(16, 16, 16, sdf)
        );
        assert!(
            scaled.get_voxel_f(20, 16, 16, sdf).abs() < 0.3,
            "surface {}",
            scaled.get_voxel_f(20, 16, 16, sdf)
        );
        // A quarter radius out, still inside the brush's area: a quarter of
        // a scaled radius.
        assert!(
            approximate(scaled.get_voxel_f(21, 16, 16, sdf), graph_scale * 0.25, 0.3),
            "{}",
            scaled.get_voxel_f(21, 16, 16, sdf)
        );
        assert!(
            approximate(scaled.get_voxel_f(0, 0, 0, sdf), SDF_FAR_OUTSIDE, 1.0),
            "outside the brush nothing changes"
        );

        // Turned by 30 degrees around Y: the same sphere. Its area is
        // larger, so the two agree over the smaller one.
        let (sin, cos) = (0.5, 3f32.sqrt() * 0.5);
        let turned = run([
            Vector3f::new(4.0 * cos, 0.0, 4.0 * sin),
            Vector3f::new(0.0, 4.0, 0.0),
            Vector3f::new(-4.0 * sin, 0.0, 4.0 * cos),
        ]);
        for z in 10..22 {
            for y in 10..22 {
                for x in 10..22 {
                    assert!(
                        approximate(
                            turned.get_voxel_f(x, y, z, sdf),
                            scaled.get_voxel_f(x, y, z, sdf),
                            0.02
                        ),
                        "({x}, {y}, {z}): {} vs {}",
                        turned.get_voxel_f(x, y, z, sdf),
                        scaled.get_voxel_f(x, y, z, sdf)
                    );
                }
            }
        }
        // Neither brush truncates the sphere: within three voxels of its
        // center every voxel is solid.
        for brush in [&scaled, &turned] {
            let mut solid = 0;
            for z in -3..=3 {
                for y in -3..=3 {
                    for x in -3..=3 {
                        if x * x + y * y + z * z <= 9 {
                            assert!(brush.get_voxel_f(16 + x, 16 + y, 16 + z, sdf) < 0.0);
                            solid += 1;
                        }
                    }
                }
            }
            assert!(solid > 100);
        }
    }

    #[test]
    fn graph_brush_reports_what_it_cannot_do() {
        use crate::generators::graph::{Graph, NodeKind};
        let graph = additive_sphere_graph();
        let center = Vector3f::splat(16.0);
        let size = Vector3f::splat(2.0);
        let transform = |rows: [Vector3f; 3]| Transform3f {
            basis: crate::math::Basis3f { rows },
            origin: center,
        };
        let unit = [
            Vector3f::new(1.0, 0.0, 0.0),
            Vector3f::new(0.0, 1.0, 0.0),
            Vector3f::new(0.0, 0.0, 1.0),
        ];
        let mut buffer = sdf_buffer(32, ChannelDepth::Bit16, SDF_FAR_OUTSIDE);
        let mut state = VoxelToolState::default();
        {
            let mut access = BufferToolAccess::new(&mut buffer);
            assert_eq!(
                VoxelToolOps::new(&state, &mut access).do_graph(&graph, transform(unit), size),
                Err(ToolInputError::RequiresSdfChannel)
            );
        }
        state.channel = ChannelId::Sdf as u8;
        {
            let mut access = BufferToolAccess::new(&mut buffer);
            assert_eq!(
                VoxelToolOps::new(&state, &mut access).do_graph(
                    &graph,
                    transform([Vector3f::zero(); 3]),
                    size
                ),
                Err(ToolInputError::InvalidTransform)
            );
            assert_eq!(
                VoxelToolOps::new(&state, &mut access).do_graph(
                    &graph,
                    transform(unit),
                    Vector3f::new(f32::NAN, 2.0, 2.0)
                ),
                Err(ToolInputError::NonFiniteInput)
            );
        }
        let mut outputless = Graph::new();
        outputless.push(NodeKind::Constant(1.0));
        let outputless = CompiledGraph::compile(&outputless).unwrap();
        let mut access = BufferToolAccess::new(&mut buffer);
        assert_eq!(
            VoxelToolOps::new(&state, &mut access).do_graph(&outputless, transform(unit), size),
            Err(ToolInputError::GraphWithoutOutput)
        );
    }
}
